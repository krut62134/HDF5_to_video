#!/usr/bin/env python3
"""
make_inbetween_cores.py
make_inbetween_batch.py on several cores, the same output (byte for byte): a gap's front work (the patches, most of its
time) is shared out over --cores N processes (default: all cores of the rank; forked, the gap's arrays shared copy-on-write),
SUB front blocks per task; the in-betweens made and written B at a time (--batch B, default 4), as make_inbetween_batch.py.
Give each rank N cores (mpirun -n R on a machine with R x N cores).

In-between viewers for the movie (moving-front method), written FINAL at once. Their GPU-ready viewers: make_ready.py.
Input: the final viewers in SRC (make_html.py; also those of the earlier make_final_html.py, as they are). From them it takes
the final fields as they are: the Gaussian-smoothed temperature, density, and the lrat codes (the strands' field); it
interpolates them (below) and writes each in-between as a final viewer (final.py: lrat strands drawn from the in-between's
own lrat, lrat removed after LRAT_LAST_FILE, the mark FINAL and the mark IB_MARK), in the same process. No other files.
A final in-between (any version of the mark) is DONE and never touched: a re-run makes only the missing ones (a stopped run
just continues). Times: filetime.py (original 000000 at FIRST_FILE_TIME); two files at the same time stop the run, and so
does any value about to be written that is not finite (nothing is written then).

Between consecutive viewers A, B in SRC (up to T_MAX): n in-betweens, n from camera_path.json (its frames of A at its
movie_fps, data states at its fps). Written to OUT:
    <A>_ib<k>of<n>_cellcenter.html     k = 1..n, at a = k / (n + 1) from A to B

How a frame is made, on the finer blocks of A and B:
  1. every field, every cell: makima (modified Akima) in time (log10) through the files before A, A, B and after B
  2. the temperature front (the surface of the lowest temperature layer of SETTINGS.json, on any level) moved: near it,
     A's and B's values carried along the surface normal by a·D and -(1-a)·D (D: how far the surface moved there, to a
     fraction of a cell) and blended; lrat carried by the same displacement; density stays as in 1
     temperature only where the surface is or sweeps (+ SWEEP_HALO, fading to makima): elsewhere nothing moves and warping
     would only blur (in-betweens dimmer than the originals: a value pulse); lrat in the whole band
  3. lrat peak preservation: near the front, lrat's local peak raised to the moved A / B peaks (the blend halves it)
  4. each field's top (the viewer squeezes the layers under it): the files' tops, interpolated as in 1
  5. gaps with lrat: the lrat rule's seed temperature, as the originals': their REDUCED temperature (../temp/<name>_temp.h5,
     before the Gaussian), interpolated as the temperature in 1 and 2 (the same displacement); only the strands' minima use it
The front work is done per block that the front passes through or touches, on a patch with MARGIN cells around it.

One rank = one gap, the whole process: each rank takes the next gap of the to-do list (heaviest first) that no rank has
started yet (claim.py), until none are left, and makes all its in-betweens itself, in its own memory (nothing
shared between ranks: runs across machines; each rank needs the memory
of its biggest gap).
Usage:  mpirun -n 4 python3 make_inbetween_cores.py SETTINGS.json [--cores N] [--batch B] [--live]     (from the plot folder)
        python3 make_inbetween_cores.py --plan                         (the plan only)
"""
import base64, contextlib, ctypes, glob, json, math, multiprocessing, os, resource, signal, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from mpi4py import MPI
sys.excepthook = lambda t, v, tb: (sys.__excepthook__(t, v, tb), sys.stderr.flush(), MPI.COMM_WORLD.Abort(1))   # an error on any rank ends the whole job (never a hang)
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, map_coordinates, maximum_filter
import claim                                       # which rank does which gap (.claims/)
import progress                                    # the live progress (.progress/, --live): nothing of the computation
import final                                       # the final viewer (page, strands): the one state of a viewer
import filetime                                    # the files' times (FIRST_FILE_TIME for original 000000)

SRC = "html_gpu"
OUT = os.path.join(SRC, "inbetween")
TEMPLATE_FILE = "viewer_template_gpu.html"         # (the final page: final.py)
CAMERA_FILE = "camera_path.json"
T_MAX = 1.6
ZLEVEL = 9
BAND = 6.0                             # cells around the front surface that are moved
PEAK_W = 5                             # cells: the neighbourhood of a local lrat peak
PEAK_FLOOR = -1.0                      # lrat (log10) below which nothing is raised
SWEEP_HALO = 1.0                       # cells: the temperature front's fade from where its surface sweeps to makima
MARGIN = 8                             # cells around each front block in its patch
SUB = 32                               # front blocks per task of the processes
LRAT_LAST_FILE = 165                   # gaps from a later original: no lrat work at all (only temp, dens); lrat written all 0
METHOD = "makima-front-peak-v5 on final fields"   # v4: temperature front only where it sweeps; from the final viewers;
                                                  # v5: the lrat rule's seeds from the reduced (unsmoothed) temperature
INPUT_DIR = ".."                                   # the reduced files: ../temp/<name>_temp.h5 (the rule's seed temperature)
IB_MARK = f'<meta name="inbetween" content="{METHOD}">'   # (in the head, next to final.FINAL)
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()


# ---------------------------------------------------------------- viewers
sim_time = filetime.sim_time                       # the time in a viewer's head (original 000000: FIRST_FILE_TIME)


def name_of(path):
    return os.path.basename(path)[:-len("_cellcenter.html")]


def read_viewer(path):
    """D of a final viewer: its fields' codes (smoothed temperature, density, lrat) with their lmin / lmax / top"""
    with open(path, encoding="utf-8") as fh:
        t = fh.read()
    if final.MARK not in t[:4000]:
        raise final.Fatal(f"{path} is not a final viewer (no {final.MARK} in its head): make it with make_html.py first")
    a = t.index("const D=") + len("const D=")
    return json.loads(t[a:t.index(", DEF=", a)])


unb64z = lambda s: zlib.decompress(base64.b64decode(s))
b64z = lambda arr: base64.b64encode(zlib.compress(np.ascontiguousarray(arr).tobytes(), ZLEVEL)).decode()


def codes(D, f):
    n = D["nb"] * 4096
    raw = np.frombuffer(unb64z(D["fields"][f]["q"]), np.uint8)
    return (raw[:n].astype(np.uint16) | (raw[n:].astype(np.uint16) << 8)).reshape(D["nb"], 4096)


def blocks(D):
    return (np.frombuffer(unb64z(D["blo"]), np.float32).reshape(-1, 3).astype(np.float64),
            np.frombuffer(unb64z(D["bdx"]), np.float32).astype(np.float64), np.frombuffer(unb64z(D["blv"]), np.uint8))


key = lambda ijk: ((ijk[..., 0] + 1048576) * 2097152 + ijk[..., 1] + 1048576) * 2097152 + ijk[..., 2] + 1048576


def locate(blo, bdx, org, p):
    """the block holding each point (-1: none)"""
    b = np.full(len(p), -1, np.int64)
    for s in np.unique(16 * bdx):
        ids = np.nonzero(16 * bdx == s)[0]
        k = key(np.round((blo[ids] - org) / s).astype(np.int64))
        o = np.argsort(k)
        k, ids = k[o], ids[o]
        q = key(np.floor((p - org) / s).astype(np.int64))
        j = np.minimum(np.searchsorted(k, q), len(k) - 1)
        hit = (k[j] == q) & (b < 0)
        b[hit] = ids[j[hit]]
    return b


def common_blocks(bA, bB, org):
    """every block of A or B holding no smaller block of A or B"""
    blo, bdx, blv = (np.concatenate([x, y]) for x, y in zip(bA, bB))
    s = 16 * bdx
    ijk = np.round((blo - org) / s[:, None]).astype(np.int64)
    parents = set()
    for S in np.unique(s):
        for i in np.nonzero(s < S)[0]:
            parents.add((S,) + tuple(np.floor_divide(ijk[i], int(round(S / s[i])))))
    keep, seen = [], set()
    for i in range(len(s)):
        k = (s[i],) + tuple(ijk[i])
        if k not in seen and k not in parents:
            seen.add(k)
            keep.append(i)
    return blo[keep], bdx[keep], blv[keep]


CELL = np.stack(np.meshgrid(np.arange(16), np.arange(16), np.arange(16), indexing="ij"), -1).reshape(4096, 3)[:, ::-1]   # x y z


def sample(blo, bdx, org, V, p, cold, b=None):
    """values V (nb, 4096) of the blocks (blo, bdx) at points p: the cell holding each point (cold where no block)"""
    b = locate(blo, bdx, org, p) if b is None else b       # (b: locate's answer, if known)
    out = np.full(len(p), cold, np.float32)
    ok = b >= 0
    c = np.floor((p[ok] - blo[b[ok]]) / bdx[b[ok], None]).astype(np.int64).clip(0, 15)
    out[ok] = V[b[ok], (c[:, 2] * 16 + c[:, 1]) * 16 + c[:, 0]]
    return out


def raw_temp(path, D):
    """the rule's seed temperature of an original (its viewer at path, data D): the reduced temperature, before the
    Gaussian, as the original's own strands read it (final.reduced_raw): (codes (nb, 4096), lo, hi)"""
    p = os.path.join(INPUT_DIR, "temp", name_of(path) + "_temp.h5")
    if not os.path.exists(p):
        raise final.Fatal(f"{p} not found: the in-betweens with lrat take the lrat rule's seed temperature from the reduced "
                          "temperature files (../temp), as the originals do")
    q, lo, hi = final.reduced_raw(p, D["nb"], "temp")
    return q.reshape(D["nb"], 4096), lo, hi


def fields_on(D, cblo, cbdx, org, nf=3, extra=()):
    """a file's log10 values of the first nf fields (and of each (codes (nb, 4096), lo, hi) in extra after them) on the common
    blocks: (nf + len(extra), nbC, 4096), nan where it has no value"""
    blo, bdx, _ = blocks(D)
    src = locate(blo, bdx, org, cblo + 8 * cbdx[:, None])
    out = np.full((nf + len(extra), len(cblo), 4096), np.nan, np.float32)
    have = src >= 0
    same = have & np.isclose(bdx[np.maximum(src, 0)], cbdx)
    for f in range(nf + len(extra)):
        C = codes(D, f) if f < nf else extra[f - nf][0]
        c = np.zeros((len(cblo), 4096), np.uint16)
        c[same] = C[src[same]]
        for i in np.nonzero(have & ~same)[0]:
            b = src[i]
            x = np.floor(((cblo[i] - blo[b]) + (CELL + .5) * cbdx[i]) / bdx[b]).astype(np.int64).clip(0, 15)
            c[i] = C[b, (x[:, 2] * 16 + x[:, 1]) * 16 + x[:, 0]]
        lo, hi = (D["fields"][f]["lmin"], D["fields"][f]["lmax"]) if f < nf else extra[f - nf][1:]
        out[f] = np.where(c > 0, lo + (c.astype(np.float32) - 1) * np.float32((hi - lo) / 65534), np.nan)
    return out


# ---------------------------------------------------------------- 1. per cell in time: makima
def makima(ts, Y, iA, a):
    """Y: (files, ...) values at times ts; the value at fraction a from file iA to iA + 1 (modified Akima, as scipy's)"""
    n, hh, a = len(ts), np.diff(ts).astype(np.float32), np.float32(a)
    if n == 2:
        return (1 - a) * Y[0] + a * Y[1]
    cache = {}

    def m(k):                                              # slope of interval k, extended 2 beyond each end
        if k not in cache:
            cache[k] = ((Y[k + 1] - Y[k]) / hh[k] if 0 <= k < n - 1 else
                        2 * m(k + 1) - m(k + 2) if k < 0 else 2 * m(k - 1) - m(k - 2))
        return cache[k]

    def d(i):
        w1 = np.abs(m(i + 1) - m(i)) + 0.5 * np.abs(m(i + 1) + m(i))
        w2 = np.abs(m(i - 1) - m(i - 2)) + 0.5 * np.abs(m(i - 1) + m(i - 2))
        w = w1 + w2
        return np.where(w > 0, (w1 * m(i - 1) + w2 * m(i)) / np.where(w > 0, w, 1), 0.5 * (m(i - 1) + m(i)))
    h, dA, dB = hh[iA], d(iA), d(iA + 1)
    r = ((2 * a ** 3 - 3 * a ** 2 + 1) * Y[iA] + (a ** 3 - 2 * a ** 2 + a) * h * dA + (-2 * a ** 3 + 3 * a ** 2) * Y[iA + 1]
         + (a ** 3 - a ** 2) * h * dB)
    del m                                                  # (m refers to itself: else its slopes and Y wait for the gc)
    return r


# ---------------------------------------------------------------- 2./3. the front moved (on a patch)
def sdf(G, c):
    """signed distance (cells, > 0 above c) to the surface G = c, to a fraction of a cell next to it"""
    m = G >= c
    if m.all():
        return np.full(G.shape, 50, np.float32)
    if not m.any():
        return np.full(G.shape, -50, np.float32)
    d = np.where(m, edt(m) - 0.5, -(edt(~m) - 0.5)).astype(np.float32)
    g = np.sqrt(sum(q * q for q in np.gradient(G)))
    near = np.abs(d) < 1.5
    d[near] = np.clip((G[near] - c) / np.maximum(g[near], 1e-3), -1.5, 1.5)
    return np.clip(d, -50, 50)


class Patch:
    """a front block with MARGIN cells around: A, B (temperature, lrat, seed temperature) there, the surface's displacement
    and normal"""
    def __init__(self, TA, TB, LA, LB, c0, RA=None, RB=None):
        self.TA, self.TB, self.LA, self.LB = (None if v is None else np.asarray(v, np.float32) for v in (TA, TB, LA, LB))
        self.RA, self.RB = (None if v is None else np.asarray(v, np.float32) for v in (RA, RB))

        sA, sB = sdf(self.TA, c0), sdf(self.TB, c0)
        D = gaussian_filter(np.clip(sB - sA, -8, 8), 1.0)
        n = np.array(np.gradient(gaussian_filter(0.5 * (sA + sB), 1.0)))
        n /= np.maximum(np.sqrt((n * n).sum(0)), 1e-6)
        self.near = (np.minimum(np.abs(sA), np.abs(sB)) < BAND) | (np.sign(sA) != np.sign(sB))
        self.idx = np.argwhere(self.near).T.astype(np.float32)             # the near cells, and the front's move there
        self.dn = (D * n)[:, self.near].astype(np.float32)
        # temperature: the moved front only where its surface is or sweeps (+ SWEEP_HALO cells, fading to makima); elsewhere
        # in the band nothing really moves, and sub-cell warping there only blurs (in-betweens dimmer than the originals)
        core = (np.sign(sA) != np.sign(sB)) | (np.minimum(np.abs(sA), np.abs(sB)) < 1.0)
        self.wT = (np.clip(1 - edt(~core) / SWEEP_HALO, 0, 1) * self.near).astype(np.float32) if core.any() else None
        if self.LA is not None:                                             # (no lrat: gaps after LRAT_LAST_FILE)
            self.PA = maximum_filter(self.LA, PEAK_W)                       # A's, B's local lrat peaks
            self.PB = maximum_filter(self.LB, PEAK_W)

    def frame(self, a, vT, vL, c0, vR=None):
        """temperature, lrat, seed temperature at a: per-cell values vT, vL, vR, the front moved where near. The seed
        temperature (the reduced one: the lrat rule's) is moved exactly as the temperature, by the same displacement"""
        if self.near.any():
            vT0 = vT                                       # the per-cell (makima) values
            pa, pb = self.idx + a * self.dn, self.idx - (1 - a) * self.dn
            vT = vT.copy()
            vT[self.near] = (1 - a) * map_coordinates(self.TA, pa, order=1, mode="nearest") + a * map_coordinates(self.TB, pb, order=1, mode="nearest")
            if self.LA is None:
                return (vT0 if self.wT is None else self.wT * vT + (1 - self.wT) * vT0), None, vR
            vL = vL.copy()
            vL[self.near] = (1 - a) * map_coordinates(self.LA, pa, order=1, mode="nearest") + a * map_coordinates(self.LB, pb, order=1, mode="nearest")
            T2, L2 = vT, vL
            # peak preservation: the local lrat peak raised to the moved, blended A / B peaks; the zone's edge (PEAK_FLOOR) kept
            want = (1 - a) * map_coordinates(self.PA, pa, order=1, mode="nearest") + a * map_coordinates(self.PB, pb, order=1, mode="nearest")
            cur = maximum_filter(L2, PEAK_W)[self.near]
            v = L2[self.near]
            w = np.clip((v - PEAK_FLOOR) / np.maximum(cur - PEAK_FLOOR, 1e-6), 0, 1)
            L2[self.near] = v + w * np.maximum(want - cur, 0) * (cur > PEAK_FLOOR)
            T2 = vT0 if self.wT is None else self.wT * T2 + (1 - self.wT) * vT0
            R2 = vR
            if vR is not None and self.wT is not None:
                R2 = vR.copy()
                R2[self.near] = (1 - a) * map_coordinates(self.RA, pa, order=1, mode="nearest") + a * map_coordinates(self.RB, pb, order=1, mode="nearest")
                R2 = self.wT * R2 + (1 - self.wT) * vR
            return T2, L2, R2
        return vT, vL, vR


# ---------------------------------------------------------------- one gap
W = {}                                                     # a gap's arrays for front_sub (in the forked processes: shared)


def with_rank():
    """(in each process) it ends when its rank ends, also by kill -9 or out of memory: never a hang"""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)             # PR_SET_PDEATHSIG


def front_sub(ids):
    """the front moved on the front blocks ids (those of make_gap's loop), for every in-between: T, L values there"""
    w = W
    ts, iA, As, nf, none, inner, to_patch, to_block, c0, P = (w[k] for k in ("ts", "iA", "As", "nf", "none", "inner", "to_patch",
                                                                         "to_block", "c0", "P"))
    cblo, cbdx, org = w["cblo"], w["cbdx"], w["org"]
    FT = [makima(ts, w["Y"][:, 0, ids], iA, a) for a in As]
    FL = [makima(ts, w["Y"][:, 2, ids], iA, a) for a in As] if nf == 3 else None
    FR = [makima(ts, w["Y"][:, 3, ids], iA, a) for a in As] if w["nr"] > nf else None
    pts = (cblo[ids][:, None, :] + w["pcell"][None] * cbdx[ids][:, None, None]).reshape(-1, 3)   # at each block's own cell size
    at = locate(cblo, cbdx, org, pts)                      # (the same points for all four)
    vals = [None if V is None else sample(cblo, cbdx, org, V, pts, cold, at).reshape(len(ids), P, P, P)
            for V, cold in ((w["TA"], w["COLD_T"]), (w["TB"], w["COLD_T"]), (w["LA"], w["COLD_L"]), (w["LB"], w["COLD_L"]),
                            (w["RA"], w["COLD_T"]), (w["RB"], w["COLD_T"]))]
    for j, b in enumerate(ids):
        p = Patch(*(None if v is None else v[j] for v in vals[:4]), c0, *(None if v is None else v[j] for v in vals[4:]))
        for k, a in enumerate(As):                         # per-cell values: the block from makima, its margin from A / B blended
            vT = (1 - a) * p.TA + a * p.TB
            vT[inner] = to_patch(FT[k][j])
            vL = None
            if nf == 3:
                vL = (1 - a) * p.LA + a * p.LB
                vL[inner] = to_patch(FL[k][j])
            vR = None
            if FR is not None:
                vR = (1 - a) * p.RA + a * p.RB
                vR[inner] = to_patch(FR[k][j])
            T2, L2, R2 = p.frame(a, vT, vL, c0, vR)
            FT[k][j] = np.where(none[0, b], FT[k][j], to_block(T2))
            if nf == 3:
                FL[k][j] = np.where(none[2, b], FL[k][j], to_block(L2))
            if FR is not None:
                FR[k][j] = np.where(none[3, b], FR[k][j], to_block(R2))
    return FT, FL, FR


def make_gap(g):
    gp = PLAN[g]
    js = [j for j in (g - 1, g, g + 1, g + 2) if 0 <= j < len(FILES)]
    iA, ts = js.index(g), np.array([FILES[j][0] for j in js])
    if not (np.diff(ts) > 0).all():                         # (make_plan checks this too)
        raise final.Fatal(f"equal time knots {ts.tolist()} for gap {name_of(FILES[g][1])}: in-betweens would be NaN")
    nf = 3 if int(name_of(FILES[g][1])[-6:]) <= LRAT_LAST_FILE else 2   # after LRAT_LAST_FILE: temp, dens only
    nr = nf + 1 if nf == 3 else nf                         # with lrat: + the rule's seed temperature (field 3, not written)
    progress.step("read", 0, len(js))
    DA = read_viewer(FILES[g][1])
    DB = read_viewer(FILES[g + 1][1])
    bA, bB = blocks(DA), blocks(DB)
    org = np.minimum(bA[0].min(0), bB[0].min(0))
    cblo, cbdx, cblv = common_blocks(bA, bB, org)
    rest = {k: v for k, v in DA.items() if k not in ("nb", "blo", "bdx", "blv", "fields")}
    Ds = {g: DA, g + 1: DB}
    del DA, DB
    Y, tops = [], []
    for j in progress.each("read", js):                   # (files, nr, nb, 4096) log10 values, nan: none
        D = Ds[j] if j in Ds else read_viewer(FILES[j][1])
        Y.append(fields_on(D, cblo, cbdx, org, nf, (raw_temp(FILES[j][1], D),) if nr > nf else ()))
        tops.append([D["fields"][f]["top"] for f in range(nf)])
    Y, tops = np.array(Y), np.array(tops)
    del Ds, D
    none = np.isnan(Y[iA]) & np.isnan(Y[iA + 1])           # no value in A nor B: none
    Y[iA] = np.where(np.isnan(Y[iA]), Y[iA + 1], Y[iA])    # a value in only one of A, B: that one
    Y[iA + 1] = np.where(np.isnan(Y[iA + 1]), Y[iA], Y[iA + 1])
    for r in range(len(js)):                               # a neighbour without a value: the nearer of A / B
        if r not in (iA, iA + 1):
            Y[r] = np.where(np.isnan(Y[r]), Y[iA] if r < iA else Y[iA + 1], Y[r])
    Y = np.where(np.isnan(Y), 0.0, Y)
    c0 = LEVEL0
    COLD_T, COLD_L = 7.0, -15.0                            # (temperature, lrat) where there is none, for the patches
    TA, TB = np.where(none[0], COLD_T, Y[iA, 0]), np.where(none[0], COLD_T, Y[iA + 1, 0])
    LA, LB = (np.where(none[2], COLD_L, Y[iA, 2]), np.where(none[2], COLD_L, Y[iA + 1, 2])) if nf == 3 else (None, None)
    RA, RB = (np.where(none[3], COLD_T, Y[iA, 3]), np.where(none[3], COLD_T, Y[iA + 1, 3])) if nr > nf else (None, None)
    # the front blocks: finest blocks where the surface is (in A or B), and their neighbours
    nbr = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3)
    front = set()
    for dx in np.unique(cbdx):                             # every level (late on, the front leaves the finest one)
        lev = np.nonzero(cbdx == dx)[0]
        has = lambda T: (T[lev].max(1) >= c0) & (T[lev].min(1) < c0)
        bk = np.round((cblo[lev] - org) / (16 * dx)).astype(np.int64)
        kf = dict(zip(key(bk).tolist(), lev.tolist()))
        for i in np.nonzero(has(TA) | has(TB))[0]:
            for k in key(bk[i] + nbr).tolist():
                if k in kf:
                    front.add(kf[k])
    front = sorted(front)
    progress.step("front", 0, len(front))
    # patches: each front block + MARGIN cells, values from the common blocks (any level)
    P = 16 + 2 * MARGIN
    pcell = np.stack(np.meshgrid(*[np.arange(P)] * 3, indexing="ij"), -1).reshape(-1, 3) - MARGIN + 0.5          # (x, y, z) index order, in cells
    inner = (slice(MARGIN, MARGIN + 16),) * 3
    to_patch = lambda blockvals: blockvals.reshape(16, 16, 16).transpose(2, 1, 0)                 # block order (z, y, x) -> (x, y, z)
    to_block = lambda arr: np.ascontiguousarray(arr[inner].transpose(2, 1, 0)).reshape(-1)
    geo = dict(nb=len(cblo), blo=b64z(cblo.astype(np.float32)), bdx=b64z(cbdx.astype(np.float32)), blv=b64z(cblv.astype(np.uint8)))
    N = len(cblo) * 4096
    # the frames: the in-betweens per cell (makima); then the front moved, SUB front blocks at a time, on CORES processes
    # (first only on the front blocks, for every in-between: FT[k][j], FL[k][j] = block front[j] of in-between k;
    # makima is per cell, so its values there are those of the whole in-between)
    kk = [k for k in range(gp["n"]) if not done(gp["outs"][k])]   # only the missing ones (a final in-between is never touched)
    outs = [gp["outs"][k] for k in kk]
    As = [(k + 1) / (gp["n"] + 1) for k in kk]
    Tops = [makima(ts, tops, iA, a) for a in As]
    W.update(ts=ts, iA=iA, As=As, nf=nf, nr=nr, Y=Y, none=none, TA=TA, TB=TB, LA=LA, LB=LB, RA=RA, RB=RB, cblo=cblo, cbdx=cbdx, org=org,
             pcell=pcell, P=P, inner=inner, to_patch=to_patch, to_block=to_block, c0=c0, COLD_T=COLD_T, COLD_L=COLD_L)
    FT = [np.empty((len(front), 4096), np.float32) for a in As]
    FL = [np.empty((len(front), 4096), np.float32) for a in As] if nf == 3 else None
    FR = [np.empty((len(front), 4096), np.float32) for a in As] if nr > nf else None
    subs = [front[i:i + SUB] for i in range(0, len(front), SUB)]
    with (ProcessPoolExecutor(min(CORES, len(subs)), mp_context=multiprocessing.get_context("fork"), initializer=with_rank)
          if CORES > 1 and len(subs) > 1 else contextlib.nullcontext()) as ex:
        for i, (t, l, r) in zip(range(0, len(front), SUB), progress.tasks(ex, front_sub, subs, map(len, subs))):
            for k in range(len(As)):
                FT[k][i:i + len(t[k])] = t[k]
                if nf == 3:
                    FL[k][i:i + len(l[k])] = l[k]
                if nr > nf:
                    FR[k][i:i + len(r[k])] = r[k]
    W.clear()
    del TA, TB, LA, LB, RA, RB

    def write(out, t, V, top):
        """the final in-between: its codes, then the page with its strands (final.py), straight to out (.part first)"""
        fl, Q = [], []
        for f in range(3):
            if f >= nf:                                    # lrat after LRAT_LAST_FILE: removed (codes 0, no strands)
                Q.append(np.zeros(N, np.uint16))
                fl.append(dict(q=final.z64(Q[-1]), lmin=0.0, lmax=1.0, top=1.0))
                continue
            v, ok = V[f].reshape(-1), ~none[f].reshape(-1)
            lo, hi = (float(v[ok].min()), float(v[ok].max())) if ok.any() else (0.0, 1.0)
            if not np.isfinite([lo, hi, top[f], t]).all():
                raise final.NotFinite(f"{out}: field {f} lmin {lo} lmax {hi} top {top[f]} t {t}: not finite, nothing written")
            q = np.zeros(N, np.uint16)
            q[ok] = 1 + np.rint((v[ok] - lo) / (hi - lo) * 65534) if hi > lo else 1
            b = q.view(np.uint8).reshape(-1, 2)
            fl.append(dict(q=b64z(np.concatenate([b[:, 0], b[:, 1]])), lmin=lo, lmax=hi, top=float(top[f])))
            Q.append(q)
        seeds = (Q[0], fl[0]["lmin"], fl[0]["lmax"])       # (no lrat: no strands, the seeds are not used)
        if nr > nf:                                        # the lrat rule's seeds: the seed temperature (field 3: the reduced
            v, ok = V[3].reshape(-1), ~none[3].reshape(-1)  # one, interpolated and moved), 16 bit over its own range (tr)
            lo, hi = (float(v[ok].min()), float(v[ok].max())) if ok.any() else (0.0, 1.0)
            if not np.isfinite([lo, hi]).all():
                raise final.NotFinite(f"{out}: seed temperature lmin {lo} lmax {hi}: not finite, nothing written")
            q = np.zeros(N, np.uint16)
            q[ok] = 1 + np.rint((v[ok] - lo) / (hi - lo) * 65534) if hi > lo else 1
            seeds = (q, lo, hi)
        D = dict(geo, fields=fl, **rest)
        G, f2 = final.Grid(D), fl[2]
        PAGES.emit(out, [json.dumps(D).encode()],
                   lambda fh: final.strands(G, Q[2], f2["lmin"], f2["lmax"], fh, seeds),

                   name_of(out), f"{t:.6f}", nolrat=nf < 3, mark=IB_MARK + final.rule_mark() + final.LRAT_STRANDS_MARK)

    for k0 in range(0, len(As), BATCH):                    # the in-betweens, BATCH at a time: makima, the front blocks put in, written
        ks = range(k0, min(k0 + BATCH, len(As)))
        progress.step("write", k0, len(As))
        Vs = [np.array([makima(ts, Y[:, f], iA, As[k]) for f in range(nr)]) for k in ks]
        for k, V in zip(ks, Vs):
            V[0, front] = FT[k]
            FT[k] = None
            if nf == 3:
                V[2, front] = FL[k]
                FL[k] = None
            if nr > nf:
                V[3, front] = FR[k]
                FR[k] = None
        for k, V in zip(ks, Vs):
            progress.step("write", k, len(As))
            write(outs[k], ts[iA] + As[k] * (ts[iA + 1] - ts[iA]), V, Tops[k])
        del Vs
    return f"{name_of(FILES[g][1])}: {len(As)} of {gp['n']} in-betweens made, {len(front)} front blocks"


# ---------------------------------------------------------------- the plan
def make_plan():
    files = sorted(((sim_time(f), f) for f in glob.glob(os.path.join(SRC, "*_cellcenter.html"))), key=lambda x: x[0])
    files = [x for x in files if x[0] <= T_MAX]
    for (t0, a), (t1, b) in zip(files, files[1:]):
        if not t1 > t0:
            raise final.Fatal(f"{os.path.basename(a)} and {os.path.basename(b)} have the same time t = {t0} s: two equal time knots "
                              "(the in-betweens would be NaN). Original 000000 is taken at filetime.FIRST_FILE_TIME; fix the other one")
    cam = json.load(open(CAMERA_FILE))
    ns = [max(0, math.ceil(cam["frames"][name_of(f)] / (cam["movie_fps"] / cam["fps"])) - 1) for _, f in files[:-1]]
    plan = []
    for g, n in enumerate(ns):
        nm = name_of(files[g][1])
        plan.append(dict(n=n, outs=[os.path.join(OUT, f"{nm}_ib{k:02d}of{n:02d}_cellcenter.html") for k in range(1, n + 1)]))
    return files, plan


def done(path):
    """a final in-between (final.MARK, any version: also those of make_final_html.py): done, never touched"""
    return final.is_final(path)


# ---------------------------------------------------------------- run
FILES, PLAN = make_plan()
if "--plan" in sys.argv:
    if rank == 0:
        tot = sum(p["n"] for p in PLAN)
        gb = sum((p["n"] + 1) * os.path.getsize(FILES[g][1]) for g, p in enumerate(PLAN)) / 1e9
        print(f"{tot} in-betweens between {len(FILES)} files; about {gb:.0f} GB (+ about {1.7 * gb:.0f} GB once made GPU-ready by make_ready.py)")
    sys.exit(0)
if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
    sys.exit("usage: mpirun -n 4 python3 make_inbetween_cores.py SETTINGS.json [--cores N] [--batch B]")
SETTINGS = sys.argv[1]
BATCH = int(sys.argv[sys.argv.index("--batch") + 1]) if "--batch" in sys.argv else 4   # in-betweens made and written at a time
CORES = (int(sys.argv[sys.argv.index("--cores") + 1]) if "--cores" in sys.argv else
         int(os.environ.get("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0))))   # processes for a gap's front work
LEVEL0 = float(np.log10(min(json.load(open(SETTINGS))["fields"][0]["layer_values"])))   # the outer temperature layer
PAGES = final.Pages(json.load(open(SETTINGS)), TEMPLATE_FILE)   # the final page (settings, template, strand panel)
NAME = os.path.basename(__file__)[:-3]                   # (its claim folder)
LIVE = "--live" in sys.argv                               # rank 0 draws every rank's progress (per-gap lines: progress.LOG)
if rank == 0:
    progress.reset(LIVE)                                   # (old rank files away, before any rank starts)
    os.makedirs(OUT, exist_ok=True)
    want = {o for p in PLAN for o in p["outs"]}
    for p in glob.glob(os.path.join(OUT, "*.part")):    # half-written by a stopped run
        os.remove(p)
        print(f"removed {p} (half-written by a stopped run)", flush=True)
    for p in glob.glob(os.path.join(OUT, "*_cellcenter.html")):
        if p not in want:                                  # a leftover: not in the plan (another in-between count)
            os.remove(p)
            print(f"removed {p} (not in the plan: another in-between count)", flush=True)
    miss = {g: sum(not done(o) for o in p["outs"]) for g, p in enumerate(PLAN)}
    old = [o for g, p in enumerate(PLAN) if int(name_of(FILES[g][1])[-6:]) <= LRAT_LAST_FILE for o in p["outs"]
           if done(o) and IB_MARK.encode() not in open(o, "rb").read(4000)]
    if old:                                                # (made before v5: the rule's seeds from the smoothed temperature)
        print(f"note: {len(old)} in-betweens with lrat were made before {METHOD!r} (the lrat rule's seeds from their smoothed "
              "temperature: far fewer strands hidden than in the originals). Delete them and run this again to make them "
              f"with the seeds from ../temp, e.g. {old[0]}", flush=True)
    todo = [g for g in miss if miss[g]]                    # gaps with a missing in-between (only those are made)
    if "--max-gb" in sys.argv:                             # stages: leave the gaps a rank can't hold for a run with more memory
        import est_mem
        MAX_GB = float(sys.argv[sys.argv.index("--max-gb") + 1])
        E = est_mem.estimates(json.load(open(CAMERA_FILE))["fps"])[0]
        big = [g for g in todo if E.get(name_of(FILES[g][1]), 0) * est_mem.MARGIN > MAX_GB]
        todo = [g for g in todo if g not in big]
        print(f"--max-gb {MAX_GB:g}: {len(big)} gaps left for a run with more memory per rank"
              + (f" (up to ~{max(E[name_of(FILES[g][1])] for g in big) * est_mem.MARGIN:.0f} GB): "
                 + " ".join(name_of(FILES[g][1])[-6:] for g in big) if big else ""), flush=True)
    try:                                                   # heaviest first: est_mem's estimate, else in-betweens x file size
        import est_mem
        W = est_mem.estimates(json.load(open(CAMERA_FILE))["fps"], say=lambda *a: None)[0]
        W = {g: W.get(name_of(FILES[g][1]), 0) for g in todo}
    except Exception:
        W = {g: PLAN[g]["n"] * os.path.getsize(FILES[g][1]) for g in todo}
    todo.sort(key=lambda g: -W[g])
    claim.fresh(NAME)                                      # (before the bcast: no rank claims from an old run's folder)
    print(f"{len(todo)} gaps to make, {sum(miss[g] for g in todo)} in-betweens, on {size} ranks", flush=True)
else:
    todo = None
todo = comm.bcast(todo)                                    # (decided once, before anything is written: every rank the same list)
progress.start(rank, size, len(todo), LIVE)


def run(g):
    try:
        open("/proc/self/clear_refs", "w").write("5")      # peak memory (ru_maxrss) back to the current use
    except OSError:
        pass
    progress.gap_start(name_of(FILES[g][1]), PLAN[g]["n"])
    t, ok = time.time(), False
    try:
        msg = make_gap(g)
        print(f"[rank {rank}] {msg}, {time.time() - t:.0f} s, peak RSS "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)
        ok = True
    except final.Fatal:
        raise                                              # (NaN, equal times, not a final viewer: the whole run stops)
    except Exception:
        print(f"[rank {rank}] gap {name_of(FILES[g][1])} FAILED (skipped; a re-run tries again):\n{traceback.format_exc()}", flush=True)
    progress.gap_done(name_of(FILES[g][1]), time.time() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, ok)


for g in claim.mine(NAME, todo, rank):                     # the next gap nobody has started, until none are left
    run(g)
progress.finish()
comm.Barrier()
if rank == 0:
    progress.end()                                         # (--live: the screen a last time)
