#!/usr/bin/env python3
"""
validate.py
How exactly do the viewer data (what the movie renders) still match the reduced dataset (INPUT_DIR/<field>/<name>_<field>.h5,
the input of make_html.py)? For one randomly chosen file out of every GROUP finished files (html_gpu + html_ready both there),
every step after the reduced files is checked, cell by cell, temp / dens / lrat:

  1. reduced h5 -> self-contained viewer (HTML_DIR): the 16-bit codes re-encoded over the file's own range. Every cell
     decoded back to log10(value) and compared with the reduced file's value. Blocks: same number, corners, cell sizes.
  2. -> ready data (READY_DIR, what the movie uses): every block's own 16^3 cells in the brick atlas must be the same codes
     as in step 1; block table (corner, cell size, min / max) and lookup grid checked; ghost cells (one around each block)
     recomputed independently from the step-1 codes with the rule of make_html.py (same size: the neighbour's value;
     coarser neighbour: trilinear between its cell centres; finer: mean of its cells) and compared.
  3. GPU arithmetic: the shader decodes codes and interpolates trilinearly in 32-bit floats. Redone here in float32 at
     random points inside blocks and compared with the same interpolation of the reduced file's values in float64.

Errors in dex (= log10 of the value ratio), relative errors in %, and the number of matching significant digits.
Values <= 0 (code 0) must stay <= 0 and are counted separately.

Usage:  mpirun -n 4 python3 validate.py          (or plain python3 validate.py)   -> printed + VALIDATE_REPORT
Needs:  numpy, h5py, mpi4py
"""
import glob, json, os, random, zlib, base64
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import numpy as np, h5py
from mpi4py import MPI

INPUT_DIR = ".."
HTML_DIR = "html_gpu"
READY_DIR = "html_ready"
FIELDS = ["temp", "dens", "lrat"]
LRAT_LAST_FILE = 165                   # later files: their lrat h5 never opened (the viewers' lrat is all 0)
GROUP = 25                             # one file checked out of every 25 finished files
SEED = 2026                            # which file of each group: random, but the same every run
POINTS = 200000                        # random points per file for the GPU-arithmetic check
VALIDATE_REPORT = "validate_report.txt"

rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
unb64z = lambda s: zlib.decompress(base64.b64decode(s))
_t = np.arange(18)
K3, J3, I3 = np.meshgrid(_t, _t, _t, indexing="ij")
GH = ((I3 == 0) | (I3 == 17) | (J3 == 0) | (J3 == 17) | (K3 == 0) | (K3 == 17)).ravel()
OFF = np.stack([I3.ravel() - 1, J3.ravel() - 1, K3.ravel() - 1], 1)[GH].astype(np.float64)     # ghost texel -> cell offset
OWN = ((np.clip(K3 - 1, 0, 15) * 16 + np.clip(J3 - 1, 0, 15)) * 16 + np.clip(I3 - 1, 0, 15)).ravel()


def stats(err_dex):
    """max / mean / 99th percentile of |error| in dex, max relative error in %, fewest matching significant digits"""
    e = np.abs(err_dex)
    if not len(e):
        return dict(n=0)
    mx = float(e.max())
    rel = 10 ** mx - 1
    return dict(n=int(len(e)), max=mx, mean=float(e.mean()), p99=float(np.percentile(e, 99)), rel=100 * rel,
                digits=float("inf") if rel == 0 else float(-np.log10(rel)))


def parse(path):
    h = open(path).read()
    i = h.index("const D=") + len("const D=")
    return json.loads(h[i:h.index(", DEF=", i)])


def check(name):
    out = {"file": name}
    # ---------------- reference: the reduced files
    ref, a01 = [], []
    for k in FIELDS:
        if k == "lrat" and int(name[-6:]) > LRAT_LAST_FILE:
            ref.append(np.zeros_like(ref[0]))
            a01.append((0.0, 1.0))
            continue
        with h5py.File(os.path.join(INPUT_DIR, k, f"{name}_{k}.h5"), "r") as f:
            ref.append(f[k][:].reshape(len(f[k]), -1))
            a01.append((float(f[k].attrs["log10_min"]), float(f[k].attrs["log10_max"])))
            if k == "dens":
                bb = f["bounding box"][:].astype(np.float64) / 1e5
    nb = len(ref[0])
    rval = [np.where(q > 0, a + (q.astype(np.float64) - 1) / 65534 * (b - a), np.nan) for q, (a, b) in zip(ref, a01)]
    # ---------------- step 1: self-contained viewer
    D = parse(os.path.join(HTML_DIR, name + "_cellcenter.html"))
    blo = np.frombuffer(unb64z(D["blo"]), np.float32).reshape(-1, 3).astype(np.float64)
    bdx = np.frombuffer(unb64z(D["bdx"]), np.float32).astype(np.float64)
    out["blocks"] = dict(reduced=nb, viewer=D["nb"], corner_err_km=float(np.abs(blo - bb[:, :, 0]).max()) if D["nb"] == nb else None,
                         cell_err_km=float(np.abs(bdx - (bb[:, 0, 1] - bb[:, 0, 0]) / 16).max()) if D["nb"] == nb else None)
    Q, lm = [], []
    for fo, rv, q0, k in zip(D["fields"], rval, ref, FIELDS):
        u = np.frombuffer(unb64z(fo["q"]), np.uint8)
        q = (u[:len(u) // 2].astype(np.uint16) | (u[len(u) // 2:].astype(np.uint16) << 8)).reshape(nb, 4096)
        Q.append(q)
        lm.append((fo["lmin"], fo["lmax"]))
        v = np.where(q > 0, fo["lmin"] + (q.astype(np.float64) - 1) / 65534 * (fo["lmax"] - fo["lmin"]), np.nan)
        ok = (q > 0) & (q0 > 0)
        out[f"1 {k}"] = {**stats((v - rv)[ok]), "zero_mismatch": int(((q > 0) != (q0 > 0)).sum())}
    # ---------------- step 2: ready data
    R = parse(os.path.join(READY_DIR, name + "_cellcenter.html"))
    g, ddir = R["gpu"], os.path.join(READY_DIR, name + "_cellcenter_gpu")
    AX, AY, AZ = g["AX"], g["AY"], g["AZ"]
    info = np.frombuffer(zlib.decompress(open(os.path.join(ddir, "info.z"), "rb").read()), np.float32).reshape(-1, 3, 4)[:nb]
    out["2 block table"] = dict(corner_mismatch=int((info[:, 0, :3] != blo.astype(np.float32)).sum()),
                                cell_mismatch=int((info[:, 0, 3] != bdx.astype(np.float32)).sum()))
    RLO, S0, NI = R["rlo"], g["S0"], g["NI"]
    IX = np.frombuffer(zlib.decompress(open(os.path.join(ddir, "grid.z"), "rb").read()), np.uint32).reshape(NI, NI, NI)
    c = np.round((blo - RLO) / S0).astype(int)                 # every block's corner cell of the lookup grid -> that block
    out["2 lookup grid"] = dict(wrong_blocks=int((IX[c[:, 2], c[:, 1], c[:, 0]] != np.arange(nb) + 1).sum()))

    def look(P):                                               # cell containing each point, -1 outside the data
        gi = np.floor((P - RLO) / S0).astype(np.int64)
        ok = np.all((gi >= 0) & (gi < NI), -1)
        gi[~ok] = 0
        b = IX[gi[..., 2], gi[..., 1], gi[..., 0]].astype(np.int64) - 1
        ok &= b >= 0
        b[~ok] = 0
        ci = np.clip(np.floor((P - blo[b]) / bdx[b][..., None]).astype(np.int64), 0, 15)
        return np.where(ok, b * 4096 + (ci[..., 2] * 16 + ci[..., 1]) * 16 + ci[..., 0], -1)
    Qf = [q.ravel() for q in Q]

    def ghost_expected(P, d, own):                             # the rule, written again independently
        gc = look(P)
        cell = np.where(gc >= 0, gc, own)
        res = np.stack([q[cell] for q in Qf], -1).astype(np.float64)
        dn = np.where(gc >= 0, bdx[np.maximum(gc, 0) // 4096], d)
        for idx in np.flatnonzero((gc >= 0) & (dn != d)):
            b, D_ = gc[idx] // 4096, dn[idx]
            if D_ > d[idx]:                                    # coarser: trilinear between its cell centres
                u = (P[idx] - blo[b]) / D_ - 0.5
                i0 = np.floor(u)
                t = u - i0
                pts = [(np.prod([t[a] if o[a] else 1 - t[a] for a in range(3)]), blo[b] + (i0 + o + 0.5) * D_)
                       for o in np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T]
            else:                                              # finer: mean of its cells inside the ghost cell
                r = int(round(d[idx] / D_))
                k = (np.arange(r) + 0.5) / r - 0.5
                pts = [(1 / r ** 3, P[idx] + np.array(o) * d[idx]) for o in np.array(np.meshgrid(k, k, k, indexing="ij")).reshape(3, -1).T]
            for f in range(3):
                acc, bad = 0.0, False
                for w, p in pts:
                    cc = look(p[None])[0]
                    cc = cc if cc >= 0 else gc[idx]
                    bad |= Qf[f][cc] == 0
                    acc += w * Qf[f][cc]
                if not bad:
                    res[idx, f] = acc
        return np.floor(res + 0.5).astype(np.uint16)
    own_bad = gh_bad = gh_n = 0
    gh_dev = [[], [], []]                                      # ghost value - the plain value of the neighbour cell there (dex)
    rng = np.random.default_rng(SEED)
    for z in range(AZ):
        a = np.frombuffer(zlib.decompress(open(os.path.join(ddir, "atlas", f"{z:04d}.z"), "rb").read()), np.uint16)
        a = a.reshape(18, AY, 18, AX, 18, 3).transpose(1, 3, 0, 2, 4, 5).reshape(AY * AX, 5832, 3)
        b = np.arange(z * AX * AY, min(nb, (z + 1) * AX * AY))
        a = a[:len(b)]
        own = np.stack([Q[f][b][:, OWN] for f in range(3)], -1)
        own_bad += int((a[:, ~GH] != own[:, ~GH]).sum())
        pick = b if len(b) <= 40 else rng.choice(b, 40, replace=False)      # ghost recomputation: 40 blocks per atlas layer
        for bb_ in pick:
            P = blo[bb_] + (OFF + 0.5) * bdx[bb_]
            e = ghost_expected(P, np.full(len(P), bdx[bb_]), bb_ * 4096 + OWN[GH])
            got = a[bb_ - z * AX * AY][GH]
            gh_bad += int((got != e).sum())
            gh_n += got.size
            plain = look(P)
            okp = plain >= 0
            for f in range(3):
                q0 = Qf[f][plain[okp]]
                m = (q0 > 0) & (got[okp, f] > 0)
                gh_dev[f].extend(((got[okp, f][m].astype(np.float64) - q0[m]) / 65534 * (lm[f][1] - lm[f][0])).tolist())
    out["2 atlas"] = dict(own_cells_different=own_bad, ghosts_checked=gh_n, ghosts_different=gh_bad)
    for f, k in enumerate(FIELDS):
        out[f"2 ghost vs plain neighbour {k}"] = stats(np.array(gh_dev[f]))
    # ---------------- step 3: GPU arithmetic (float32 decode + trilinear) vs float64 interpolation of the reduced values
    bs = rng.integers(0, nb, POINTS)
    u = rng.random((POINTS, 3)) * 15                           # between the block's own cell centres (u = 0..15)
    i0 = np.minimum(u.astype(int), 14)
    t = u - i0
    for f, k in enumerate(FIELDS):
        span = np.float32(lm[f][1] - lm[f][0])
        acc32, acc64, bad = np.zeros(POINTS, np.float32), np.zeros(POINTS), np.zeros(POINTS, bool)
        for o in np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T:
            w = np.prod(np.where(o, t, 1 - t), 1)
            cell = bs * 4096 + ((i0[:, 2] + o[2]) * 16 + i0[:, 1] + o[1]) * 16 + i0[:, 0] + o[0]
            qv = Qf[f][cell]
            bad |= (qv == 0) | (ref[f].ravel()[cell] == 0)
            acc32 += w.astype(np.float32) * ((qv.astype(np.float32) - np.float32(1)) / np.float32(65534))
            acc64 += w * rval[f].ravel()[cell]
        v32 = np.float32(lm[f][0]) + acc32 * span              # the shader's value, in dex
        out[f"3 {k}"] = stats((v32.astype(np.float64) - acc64)[~bad])
    return out


# ---------------- which files: one at random from every GROUP finished files
done = sorted(os.path.basename(p)[:-len("_cellcenter.html")] for p in glob.glob(os.path.join(HTML_DIR, "*_cellcenter.html"))
              if os.path.exists(os.path.join(READY_DIR, os.path.basename(p))))
rnd = random.Random(SEED)
chosen = [rnd.choice(done[i:i + GROUP]) for i in range(0, len(done), GROUP)]
if rank == 0:
    print(f"{len(done)} finished files, checking {len(chosen)}: " + " ".join(n[-6:] for n in chosen), flush=True)
mine = []
for n in chosen[rank::size]:
    r = check(n)
    print(f"[rank {rank}] {n[-6:]} checked", flush=True)
    mine.append(r)
allr = MPI.COMM_WORLD.gather(mine, root=0)
if rank == 0:
    res = sorted([r for part in allr for r in part], key=lambda r: r["file"])
    L = []
    fmt = lambda s: (f"max {s['max']:.2e} dex ({s['rel']:.2e} %), mean {s['mean']:.1e}, p99 {s['p99']:.1e}, "
                     f"{'all digits' if s['digits'] == float('inf') else '%.1f significant digits' % s['digits']}") if s.get("n") else "nothing to compare"
    for r in res:
        L.append(f"\n=== {r['file']}")
        b = r["blocks"]
        L.append(f"  blocks: reduced {b['reduced']}, viewer {b['viewer']}; corners off by up to {b['corner_err_km']} km, "
                 f"cell sizes off by up to {b['cell_err_km']} km (float32 storage)")
        for k in FIELDS:
            s = r[f"1 {k}"]
            L.append(f"  1 re-encode   {k:5s}: {fmt(s)}; value<=0 flipped: {s['zero_mismatch']}")
        L.append(f"  2 block table: corners different {r['2 block table']['corner_mismatch']}, cell sizes different "
                 f"{r['2 block table']['cell_mismatch']}; lookup grid wrong blocks {r['2 lookup grid']['wrong_blocks']}")
        a = r["2 atlas"]
        L.append(f"  2 atlas: own cells different from step 1: {a['own_cells_different']}; ghost cells recomputed {a['ghosts_checked']}, "
                 f"different {a['ghosts_different']}")
        for k in FIELDS:
            L.append(f"  2 ghost vs plain neighbour cell {k:5s}: {fmt(r[f'2 ghost vs plain neighbour {k}'])}   (smoothing at resolution changes, by design)")
        for k in FIELDS:
            L.append(f"  3 GPU float32 {k:5s}: {fmt(r[f'3 {k}'])}")
    L.append("\n=== all checked files, worst case")
    for step in ["1", "3"]:
        for k in FIELDS:
            ss = [r[f"{step} {k}"] for r in res if r[f"{step} {k}"].get("n")]
            if ss:
                w = max(ss, key=lambda s: s["max"])
                L.append(f"  step {step} {k:5s}: {fmt(w)}")
    L.append(f"  value<=0 flipped: {sum(r[f'1 {k}']['zero_mismatch'] for r in res for k in FIELDS)}; atlas own cells different: "
             f"{sum(r['2 atlas']['own_cells_different'] for r in res)}; ghost cells different from the rule: "
             f"{sum(r['2 atlas']['ghosts_different'] for r in res)}; block table / grid errors: "
             f"{sum(r['2 block table']['corner_mismatch'] + r['2 block table']['cell_mismatch'] + r['2 lookup grid']['wrong_blocks'] for r in res)}")
    txt = "\n".join(L)
    print(txt, flush=True)
    open(VALIDATE_REPORT, "w").write(txt + "\n")
    print(f"-> {VALIDATE_REPORT}", flush=True)
