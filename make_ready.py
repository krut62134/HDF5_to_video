#!/usr/bin/env python3
"""
make_ready.py
GPU-ready viewers: for every viewer in SRC (html_gpu/ and html_gpu/inbetween/: the final viewers of make_html.py and
make_inbetween.py), the same viewer with its data already in the exact form the GPU
uses, in OUT (html_ready/ and html_ready/inbetween/):
  OUT/<name>_cellcenter.html      the viewer exactly as in SRC (template, settings, lrat strands), only its data replaced
                                  by a short description; it reads the data below and puts it on the GPU (seconds, instead
                                  of decoding hundreds of MB of text and building the GPU data in the page)
  OUT/<name>_cellcenter_gpu/      atlas/0000.z ...  one file per layer of 18^3 bricks (each block's 16^3 cells + one ghost
                                                    cell around it; 16-bit codes, temp / dens / lrat)
                                  grid.z            lookup grid (cell = finest block size -> block number + 1)
                                  info.z            block table (corner, cell size, per-field min / max)
                                  SOURCE            what it was made from (file, size, modification time, VERSION)
Ghost cells: same-size neighbour = its value; coarser neighbour = trilinear between its cell centres; finer neighbour =
mean of its cells; where a value <= 0 (code 0) is involved, the cell's own value (the rule make_html.py had, byte for byte).

Only what is out of date is made: a ready viewer whose SOURCE matches its viewer in SRC (size, modification time) and this
VERSION is skipped; one whose viewer changed (make_inbetween.py, make_html.py rewrote it) is made
again; one whose viewer is gone is removed. Settings (colours, layers, opacity, fade, effects, strand looks, camera) are
never a reason: OUT/viewer_settings.js is a link to SRC's, so a settings change reaches both at once.
Every file is written under a .part name and renamed when complete: a stopped run leaves nothing that looks done.

One rank = one viewer, the whole process: rank 0 makes the to-do list (biggest first); each rank takes the next viewer of
it that no rank has started yet (claim.py), until none are left, and makes each itself, in its own memory (nothing shared
between ranks: runs across machines; each rank needs the memory of its biggest viewer). Rank 0 writes the log (the viewers' lines at the end; each rank prints them as it goes).
Usage (in plot/):  mpirun -n <num> python3 make_ready.py            (<num> = viewers at a time)
                   mpirun -n 1 python3 make_ready.py --dry      (only say what a run would make, change nothing)
                   mpirun -n <num> python3 make_ready.py --preview  (html_gpu_preview -> html_ready_preview)
Needs: numpy, mpi4py.  Log: LOG.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                     # one thread per rank: the ranks are the parallelism
import base64, glob, json, mmap, re, resource, shutil, sys, time, traceback, zlib
import numpy as np
import claim                                           # which rank does which viewer (.claims/)

SRC, OUT = "html_gpu", "html_ready"
if "--preview" in sys.argv:
    SRC, OUT = "html_gpu_preview", "html_ready_preview"
DRY = "--dry" in sys.argv
VERSION = "ready-1"                    # change it only when the ready format or the ghost rule changes (all made again)
LOG = "make_ready.log"
CLAIMS = "make_ready_preview" if "--preview" in sys.argv else "make_ready"   # (its claim folder)
MAX_3D = 2048                          # WebGL 3D texture size limit -> at most 113 blocks per atlas side
GCHUNK = 256                           # blocks handled at a time in an atlas layer
STREAM = 1 << 22                       # cells compressed at a time
FREE_MARGIN = 3.0                      # a viewer is made only with this x its size free on the disk


# ---------------------------------------------------------------- the viewer's data
def read_viewer(path):
    """D (the viewer's data description, fields without their codes) and the three code arrays (nb * 4096, uint16)"""
    with open(path, "rb") as fh:
        m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    i0 = m.find(b"const D=") + len(b"const D=")
    i1 = m.find(b", DEF=", i0)
    if i0 < len(b"const D=") or i1 < 0:
        raise ValueError("not a viewer (no const D=)")
    q = []                                             # the three fields' code text ("q"): [start, end)
    for k in re.compile(rb'"q":\s*"').finditer(m, i0, i1):
        if q and k.start() < q[-1][1]:
            continue
        q.append((k.end(), m.find(b'"', k.end())))
    if len(q) != 3:
        raise ValueError(f"{len(q)} fields")
    D = json.loads(b"".join([m[i0:q[0][0]], m[q[0][1]:q[1][0]], m[q[1][1]:q[2][0]], m[q[2][1]:i1]]))
    n = D["nb"] * 4096
    codes = []
    for s, e in q:                                     # low bytes, then high bytes (zlib, base64)
        r = zlib.decompress(base64.b64decode(m[s:e]))
        c = np.empty(n, "<u2")
        v = c.view(np.uint8).reshape(n, 2)
        v[:, 0], v[:, 1] = np.frombuffer(r, np.uint8, n), np.frombuffer(r, np.uint8, n, n)
        del r
        codes.append(c)
    return m, i0, i1, D, codes


# ---------------------------------------------------------------- lookup and ghost cells (as make_html.py, byte for byte)
# cells of an 18^3 brick: texel (i, j, k) holds cell (i-1, j-1, k-1); 0 and 17 are the neighbour (ghost) cells
_t = np.arange(18)
K3, J3, I3 = np.meshgrid(_t, _t, _t, indexing="ij")
GHOST = ((I3 == 0) | (I3 == 17) | (J3 == 0) | (J3 == 17) | (K3 == 0) | (K3 == 17)).ravel()
OFF = np.stack([I3.ravel() - 1, J3.ravel() - 1, K3.ravel() - 1], 1)[GHOST].astype(np.float64)   # (1736, 3) x, y, z
OWN = ((np.clip(K3 - 1, 0, 15) * 16 + np.clip(J3 - 1, 0, 15)) * 16 + np.clip(I3 - 1, 0, 15)).ravel()

Q = BLO = BDX = IX = None
RLO = S0 = 0.0
NI = 0


def look(P):
    """raw cell index (block*4096 + cell) containing each point P (..., 3); -1 outside the data"""
    g = np.floor((P - RLO) / S0).astype(np.int64)
    ok = np.all((g >= 0) & (g < NI), -1)
    g[~ok] = 0
    nb = IX[g[..., 2], g[..., 1], g[..., 0]].astype(np.int64) - 1
    ok &= nb >= 0
    nb[~ok] = 0
    c = np.clip(np.floor((P - BLO[nb]) / BDX[nb][..., None]).astype(np.int64), 0, 15)
    return np.where(ok, nb * 4096 + (c[..., 2] * 16 + c[..., 1]) * 16 + c[..., 0], -1)


def ghosts(P, d, own):
    """codes (3 fields) of ghost cells centred at P (n, 3) of blocks with cell size d (n,); own = the block's own nearest
    cell, used outside the data. Neighbour as big: its value. Coarser: trilinear between its cell centres around P.
    Finer: mean of its cells covering the ghost cell. Where a code 0 (value <= 0) is involved: the containing cell's."""
    g = look(P)
    cell = np.where(g >= 0, g, own)
    out = np.stack([Q[f][cell] for f in range(3)], -1).astype(np.float64)
    dn = np.where(g >= 0, BDX[np.maximum(g, 0) // 4096], d)
    co = np.flatnonzero((g >= 0) & (dn > d * 1.5))                             # coarser neighbour
    if len(co):
        nb = g[co] // 4096
        u = (P[co] - BLO[nb]) / dn[co, None] - 0.5
        i0 = np.floor(u)
        t = u - i0
        acc, bad = np.zeros((len(co), 3)), np.zeros((len(co), 3), bool)
        for a in range(8):
            o = np.array([a & 1, a >> 1 & 1, a >> 2 & 1])
            w = np.prod(np.where(o, t, 1 - t), 1)
            c = look(BLO[nb] + (i0 + o + 0.5) * dn[co, None])
            c = np.where(c >= 0, c, g[co])
            v = np.stack([Q[f][c] for f in range(3)], -1)
            bad |= v == 0
            acc += w[:, None] * v
        out[co] = np.where(bad, out[co], acc)
    fi = np.flatnonzero((g >= 0) & (dn < d / 1.5))                             # finer neighbour
    for r in np.unique(np.round(d[fi] / dn[fi]).astype(int)):
        s = fi[np.round(d[fi] / dn[fi]).astype(int) == r]
        k = (np.arange(r) + 0.5) / r - 0.5
        sub = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)    # r^3 fine cell centres inside the ghost cell
        acc, bad = np.zeros((len(s), 3)), np.zeros((len(s), 3), bool)
        for o in sub:
            c = look(P[s] + o * d[s, None])
            c = np.where(c >= 0, c, g[s])
            v = np.stack([Q[f][c] for f in range(3)], -1)
            bad |= v == 0
            acc += v
        out[s] = np.where(bad, out[s], acc / len(sub))
    return np.floor(out + 0.5).astype(np.uint16)                               # half up (as the viewer's Math.round)


def zstream(a, level=1):
    """zlib.compress(a.tobytes(), level), a piece at a time"""
    co, a = zlib.compressobj(level), a.reshape(-1)
    for i in range(0, len(a), STREAM):
        yield co.compress(a[i:i + STREAM].tobytes())
    yield co.flush()


def put(path, chunks):
    with open(path + ".part", "wb") as fh:
        for c in chunks:
            fh.write(c)
    os.replace(path + ".part", path)


# ---------------------------------------------------------------- one viewer
def stamp(src):
    st = os.stat(src)
    return dict(source=src, size=st.st_size, mtime_ns=st.st_mtime_ns, version=VERSION)


def out_of(src):
    """the ready viewer and its data folder for a viewer in SRC"""
    rel = os.path.relpath(src, SRC)
    page = os.path.join(OUT, rel)
    return page, page[:-len(".html")] + "_gpu"


def is_done(src):
    page, ddir = out_of(src)
    try:
        return os.path.exists(page) and json.load(open(os.path.join(ddir, "SOURCE"))) == stamp(src)
    except (OSError, ValueError):
        return False


def make(src):
    global Q, BLO, BDX, IX, RLO, S0, NI
    t0 = time.time()
    page, ddir = out_of(src)
    m, i0, i1, D, Q = read_viewer(src)
    t_read = time.time() - t0
    nb = D["nb"]
    BLO = np.frombuffer(zlib.decompress(base64.b64decode(D["blo"])), np.float32).reshape(nb, 3).astype(np.float64)
    BDX = np.frombuffer(zlib.decompress(base64.b64decode(D["bdx"])), np.float32).astype(np.float64)
    RLO, S0 = float(D["rlo"]), float(BDX.min() * 16)
    NI = int(np.ceil(D["rspan"] / S0 - 1e-6))
    AX = AY = min(MAX_3D // 18, int(np.ceil(np.cbrt(nb))))
    AZ = -(-nb // (AX * AY))
    tmp = ddir + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "atlas"))
    # lookup grid
    IX = np.zeros((NI, NI, NI), np.uint32)
    n = np.round(BDX * 16 / S0).astype(int)
    c0 = np.round((BLO - RLO) / S0).astype(int)
    for b in range(nb):
        IX[c0[b, 2]:c0[b, 2] + n[b], c0[b, 1]:c0[b, 1] + n[b], c0[b, 0]:c0[b, 0] + n[b]] = b + 1
    put(os.path.join(tmp, "grid.z"), zstream(IX, 1))
    # block table + atlas, one layer of AX x AY bricks at a time
    INFO = np.zeros((-(-nb // 1024) * 1024, 3, 4), np.float32)
    INFO[:nb, 0, :3], INFO[:nb, 0, 3] = BLO, BDX
    for z in range(AZ):
        b0, b1 = z * AX * AY, min(nb, (z + 1) * AX * AY)
        full = np.zeros((AX * AY, 18 * 18 * 18, 3), np.uint16)
        mn, mx = np.empty((b1 - b0, 3), np.uint16), np.empty((b1 - b0, 3), np.uint16)
        for c in range(b0, b1, GCHUNK):
            b = np.arange(c, min(b1, c + GCHUNK))
            S = b[:, None] * 4096 + OWN[None]                                       # own cells (clamped at the edges)
            P = BLO[b][:, None, :] + (OFF[None] + 0.5) * BDX[b][:, None, None]       # ghost cell centres
            v = np.stack([Q[0][S], Q[1][S], Q[2][S]], -1)
            k = len(b) * len(OFF)
            v[:, GHOST] = ghosts(P.reshape(k, 3), np.repeat(BDX[b], len(OFF)), S[:, GHOST].reshape(k)).reshape(len(b), len(OFF), 3)
            full[b - b0] = v
            mn[b - b0], mx[b - b0] = v.min(1), v.max(1)
        full = np.ascontiguousarray(full.reshape(AY, AX, 18, 18, 18, 3).transpose(2, 0, 3, 1, 4, 5))   # (k, by, j, bx, i, field)
        put(os.path.join(tmp, "atlas", f"{z:04d}.z"), zstream(full, 1))
        INFO[b0:b1, 1, :3] = np.where(mn > 0, (mn.astype(np.float64) - 1) / 65534, -8)
        INFO[b0:b1, 2, :3] = np.where(mx > 0, (mx.astype(np.float64) - 1) / 65534, -8)
        del full
    put(os.path.join(tmp, "info.z"), [zlib.compress(INFO.tobytes(), 1)])
    put(os.path.join(tmp, "SOURCE"), [json.dumps(stamp(src)).encode()])
    # the ready viewer: the viewer itself, its data replaced by the description of the prepared files
    R = {k: v for k, v in D.items() if k not in ("blo", "bdx", "blv", "dlo", "W")}
    R["fields"] = [{k: v for k, v in fo.items() if k != "q"} for fo in D["fields"]]
    R["gpu"] = dict(dir=os.path.basename(ddir), S0=S0, NI=NI, AX=AX, AY=AY, AZ=AZ)
    with open(page + ".part", "wb") as fh:
        fh.write(m[:i0])
        fh.write(json.dumps(R).encode())
        for p in range(i1, len(m), STREAM):                                    # the rest as it is (settings, strands)
            fh.write(m[p:min(len(m), p + STREAM)])
    m.close()
    Q = BLO = BDX = IX = None
    old = ddir + ".old"                                                        # swap in: data folder, then the page
    shutil.rmtree(old, ignore_errors=True)
    if os.path.isdir(ddir):
        os.rename(ddir, old)
    os.rename(tmp, ddir)
    os.replace(page + ".part", page)
    shutil.rmtree(old, ignore_errors=True)
    mb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(ddir) for f in fs) / 1e6
    return f"{os.path.basename(src)}: {nb} blocks, {AZ} atlas layers, {mb:.0f} MB data + {os.path.getsize(page) / 1e6:.0f} MB page, " \
           f"read {t_read:.0f} s, {time.time() - t0:.0f} s"


# ---------------------------------------------------------------- MPI: one rank = one viewer
def peak_reset():
    try:
        open("/proc/self/clear_refs", "w").write("5")
    except OSError:
        pass


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # (kB on Linux)


def work(todo):
    """this rank's viewers: the next one nobody has started, until none are left; one line each; returns the lines and
    the failed viewers"""
    rank = comm.Get_rank()
    lines, fails = [], []
    for k, (src, sz) in claim.mine(CLAIMS, list(enumerate(todo)), rank):
        du = os.statvfs(".")
        if du.f_bavail * du.f_frsize / 1e9 < FREE_MARGIN * sz + 1:
            line = f"disk full: {du.f_bavail * du.f_frsize / 1e9:.1f} GB free, {src} needs about {FREE_MARGIN * sz:.1f} GB: rank {rank} stopped"
            print(line, flush=True)
            lines.append((k, line))
            break
        peak_reset()
        t0 = time.time()
        progress.gap_start(os.path.basename(src).replace("_cellcenter.html", "")[-18:], 1)
        try:
            msg = make(src)
        except Exception:
            page, ddir = out_of(src)
            shutil.rmtree(ddir + ".part", ignore_errors=True)
            if os.path.exists(page + ".part"):
                os.remove(page + ".part")
            msg = f"{os.path.basename(src)}: FAILED\n{traceback.format_exc()}"
            fails.append(src)
        progress.gap_done(os.path.basename(src).replace("_cellcenter.html", "")[-18:], time.time() - t0, peak_gb(), src not in fails)
        line = f"[{k + 1}/{len(todo)}] rank {rank:>2}  {sz * 1e3:5.0f} MB  {time.time() - t0:5.0f} s  peak {peak_gb():5.2f} GB  {msg}"
        print(line, flush=True)
        lines.append((k, line))
    return lines, fails


def link_settings():
    """OUT/viewer_settings.js -> SRC/viewer_settings.js (and inbetween/): one settings file for both"""
    for sub in ("", "inbetween"):
        s, o = os.path.join(SRC, sub, "viewer_settings.js"), os.path.join(OUT, sub, "viewer_settings.js")
        if os.path.isdir(os.path.join(OUT, sub)) and os.path.exists(s):
            want = os.path.relpath(s, os.path.dirname(o))
            if not (os.path.islink(o) and os.readlink(o) == want):
                if os.path.lexists(o):
                    os.remove(o)
                os.symlink(want, o)


def plan(say):
    """rank 0: clean up, the viewers to make (biggest first), or None (--dry)"""
    srcs = [p for sub in ("", "inbetween") for p in sorted(glob.glob(os.path.join(SRC, sub, "*_cellcenter.html")))]
    size = {p: os.path.getsize(p) / 1e9 for p in srcs}
    todo = sorted([p for p in srcs if not is_done(p)], key=lambda p: -size[p])           # biggest first
    want = {out_of(p)[0] for p in srcs} | {out_of(p)[1] for p in srcs}
    gone = [p for sub in ("", "inbetween") for p in glob.glob(os.path.join(OUT, sub, "*_cellcenter*"))
            if (p.endswith(".html") or p.endswith("_gpu")) and p not in want]                 # ready viewers without a viewer
    left = [p for sub in ("", "inbetween") for p in glob.glob(os.path.join(OUT, sub, "*.part")) +
            glob.glob(os.path.join(OUT, sub, "*_gpu.old"))]                                    # from a stopped run
    du = os.statvfs(".")
    free = du.f_bavail * du.f_frsize / 1e9
    say(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {SRC} -> {OUT}, {comm.Get_size()} ranks (one viewer each)\n"
        f"{len(srcs)} viewers ({sum('inbetween' in p for p in srcs)} in-betweens): {len(srcs) - len(todo)} ready and up to date, "
        f"{len(todo)} to make ({sum(size[p] for p in todo):.1f} GB of viewers), {len(gone)} ready viewers without a viewer "
        f"(removed), disk free {free:.0f} GB")
    if DRY:
        say("DRY RUN: nothing changed." + ("" if not todo else "  To make: " + ", ".join(os.path.basename(p)[-34:-16] for p in todo[:20]) +
                                           (" ..." if len(todo) > 20 else "")))
        return None
    for p in gone + left:
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    for sub in ("", "inbetween"):
        if os.path.isdir(os.path.join(SRC, sub)):
            os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    link_settings()
    return [(p, size[p]) for p in todo]


if __name__ == "__main__":
    import progress                                    # --live: one status screen (progress.py, as make_inbetween*.py)
    progress.DIR, progress.LOG, progress.TITLE, progress.UNIT = ".progress_ready", "ready_live.log", "ready twins", "viewers"
    LIVE = "--live" in sys.argv
    from mpi4py import MPI
    sys.excepthook = lambda t, v, tb: (sys.__excepthook__(t, v, tb), sys.stderr.flush(), MPI.COMM_WORLD.Abort(1))   # an error on any rank ends the whole job (never a hang)
    comm = MPI.COMM_WORLD
    t0 = time.time()
    if comm.Get_rank() == 0:
        log = open(LOG, "a")
        say = lambda s: (print(s, flush=True), log.write(s + "\n"), log.flush())
        todo = plan(say)
        if todo is not None:
            claim.fresh(CLAIMS)                        # (before the bcast: no rank claims from an old run's folder)
    else:
        todo = None
    todo = comm.bcast(todo)                            # (decided once, before anything is written: every rank the same list)
    if todo is None:
        sys.exit(0)
    if comm.Get_rank() == 0:
        progress.reset(LIVE)
    comm.Barrier()
    progress.start(comm.Get_rank(), comm.Get_size(), len(todo), LIVE)
    out = comm.gather(work(todo))
    progress.finish()
    comm.Barrier()
    if comm.Get_rank() == 0:
        progress.end()
    if comm.Get_rank() == 0:
        lines = sorted(x for o in out for x in o[0])
        fails = [p for o in out for p in o[1]]
        log.write("".join(line + "\n" for _, line in lines))
        say(f"=== done in {(time.time() - t0) / 60:.1f} min, {sum(line.startswith('[') for _, line in lines) - len(fails)} ok, {len(fails)} failed"
            + "".join(f"\nFAILED {p} (a re-run tries again)" for p in fails))
