#!/usr/bin/env python3
"""
vcut_test.py
Tester: ONE final viewer, exactly as make_html.py makes it, for one reduced plot file, with lrat taken away
where a detonation is. Nothing else differs: make_html.py's own functions make the page (encoding, Gaussian, strands,
settings, template), nothing is copied from it.

Three methods (--mode):

det: lrat is hidden inside each detonation's sphere: centred on the detonation point, radius
  speed x (t - t_det) + --margin-km (threshold = the detonation speed, e.g. 10000 km/s). The detonation points are the
  simulation's own (built in: the first, t = 0.382249 s at (18, -206, -158) km, and the second, t = 0.388195 s at
  (466, -14, -26) km; --dets FILE for a detonation-point file: time s, x y z cm per line). Measured on file 128
  (t = 0.3891 s): around the first detonation the hot (log T > 9.5) ball reaches ~65 km after 6.9 ms (~10,000 km/s),
  and the lrat cells pile up on that ball's surface (40-72 km), the "glowing lrat on the detonation wave"; beyond it
  lrat is the deflagration surface's. Temperature cannot tell the two apart (both ash at log T ~9.9 at these
  densities), so the detonation's own point and time are used. Needs no ../vmag.
front (default): the flame front is the OUTERMOST layer of temperature T >= --front-T (default 2.21e9 K) seen from the
  domain origin (the white dwarf's centre), in the FINAL temperature (--temp final, default: make_html.py's encoding and
  final.py's Gaussian, the temperature the viewer shows; --temp reduced: before the Gaussian). At 2.21e9 K the
  deflagration bubbles' surface shows apart from the detonation (the user's choice, seen in the viewer). The
  deflagration front moves at a modest speed; where a detonation occurs part of that front moves much faster. "Fast" is
  |v| = sqrt(velx^2 + vely^2 + velz^2) from ../vmag (cm/s, reduce_all.py, 16-bit log10 codes).
  Directions from the centre are split into angular bins: theta rings of --bin-deg, and in each ring the phi bins are
  scaled by sin(theta), so a bin keeps its width at every theta (no sparse bins near the poles). By default the bin
  is about 1.5 cells wide at the front radius. In each bin:
    r_front  = largest radius of any cell with T >= --front-T;
    front    = the cells of the bin with T >= --front-T within one cell size of r_front;
    detonated = the largest |v| over its front cells is at or above the threshold.
  In detonated bins lrat is set to "no value" (code 0) beyond the front (r > r_front; --side beyond, the default), or
  inside it (r < r_front; --side inside). Stems lie inside the outer shell, so they are never front cells.
cell: the old per-cell test: lrat set to "no value" in every cell with |v| >= threshold (no directions, no front).

make_html.py runs its whole main part when it is imported, so this script loads only its definitions: the source up to
the "rank 0" section, run in a module of its own (nothing written, nothing claimed, no other file made).

Put this file next to make_html.py and final.py (the plot folder: settings.json, viewer_template_gpu.html, and the
reduced folder ".." with dens, temp, lrat, vmag). Run it there:
  python3 vcut_test.py <file number or plot file name> <threshold> [--units km/s|cm/s] [--out DIR]
                       [--mode det|front|cell] [--dets FILE] [--margin-km 8] [--side beyond|inside] [--bin-deg X] [--dry]
  e.g.  mpirun -n 1 python3 vcut_test.py 128 10000          (det mode: lrat hidden in the detonation spheres)
    file number          e.g. 140 (the file ..._plt_cnt_000140)
    plot file name       as in ../dens, with or without _dens.h5
    threshold            det mode: the detonation speed; front / cell mode: |v|; in the --units units (default km/s)
    --units              km/s (default) or cm/s
    --out DIR            default vcut_test/ (in the plot folder)
    --mode               det (default), front, or cell (the old per-cell test)
    --dets FILE          det mode: detonation points (default: the built-in first and second detonation)
    --margin-km X        det mode: added to each sphere's radius (default 8 km)
    --side               front mode only: beyond (default) hides lrat with r > r_front in detonated bins; inside hides r < r_front
    --bin-deg X          front mode only: bin size in degrees (default: from the cell size at the front, 1.5 cells wide)
    --dry                only print the statistics and the histogram; no html written (fast, for choosing the threshold)
Output: DIR/<plot file>_det<speed><kmps|cmps>_cellcenter.html (det mode), DIR/<plot file>_front<threshold><kmps|cmps>_cellcenter.html (front mode), or DIR/<plot file>_vcut<...>_cellcenter.html
(cell mode): a self-contained viewer like make_html.py's (no flame layer). A finished output is never made again: delete
it to make it again.
Prints (front mode): T >= 1e9 K cells, the bin size, the number of front cells, a 20-bin histogram of the front cells'
|v| (in the --units units: a gap between two groups shows where to put the threshold), the detonated bins (number,
fraction, centre direction, angular half-width, solid angle, r_front min/median/max over detonated and other bins), the
lrat cells before and after, the fraction hidden, |v| percentiles over all cells and over the lrat cells, the output path.
Needs: numpy, h5py, mpi4py, scipy, scikit-image (as make_html.py). Single process; memory: about make_html.py's per file,
plus |v| as float32 and the hot cells' radius, direction, size and speed.
"""
import argparse, glob, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, h5py

UNITS_TAG = {"km/s": "kmps", "cm/s": "cmps"}
LOG_T_FRONT = np.log10(1e9)                  # the flame front: T = 1e9 K (make_html.py's LAYER_T)
BIN_MIN_DEG, BIN_MAX_DEG = 0.05, 5.0         # limits of the automatic bin size
BIN_CELLS = 1.5                              # automatic: a bin is this many cells wide at the front radius


def load_make_html():
    """make_html.py's definitions (its functions and constants) without its main part"""
    path = os.path.join(HERE, "make_html.py")
    src = open(path, encoding="utf-8").read()
    cut = src.index("# ---------------------------------------------------------------- rank 0:")
    mh = types.ModuleType("make_html")
    mh.__file__ = path
    exec(compile(src[:cut], path, "exec"), mh.__dict__)
    return mh


def resolve(mh, arg):
    """the plot file name (as in ../dens) for a file number or a plot file name"""
    names = [os.path.basename(p)[:-len("_dens.h5")] for p in sorted(glob.glob(os.path.join(mh.INPUT_DIR, "dens", "*_dens.h5")))]
    if arg.isdigit():
        hits = [n for n in names if n.endswith(f"plt_cnt_{int(arg):06d}")]
    else:
        name = arg[:-len("_dens.h5")] if arg.endswith("_dens.h5") else arg
        hits = [name] if name in names else []
    if len(hits) != 1:
        sys.exit(f"no single plot file for {arg!r} in {mh.INPUT_DIR}/dens (found: {hits or 'none'})")
    return hits[0]


def velocity(mh, name, nb):
    """|v| (cm/s, float32) of every cell of the file's nb blocks, decoded from ../vmag as make_html.py decodes a field
    (16-bit log10 codes, code 0 = 0)"""
    p = os.path.join(mh.INPUT_DIR, "vmag", f"{name}_vmag.h5")
    if not os.path.exists(p):
        sys.exit(f"{p} is missing: run reduce_all.py (vmag) on this plot file first")
    with h5py.File(p, "r") as f:
        d = f["vmag"]
        if d.shape[0] != nb:
            sys.exit(f"{p} has {d.shape[0]} blocks, the density file {nb}: not the same file")
        a0, a1 = d.attrs["log10_min"], d.attrs["log10_max"]
        speed = np.empty((nb, 16, 16, 16), np.float32)
        for c in range(0, nb, mh.CHUNK):
            q = d[c:c + mh.CHUNK]
            speed[c:c + len(q)] = np.where(q > 0, 10.0 ** (a0 + (q.astype(np.float64) - 1) / 65534 * (a1 - a0)), 0.0)
    return speed


def cells_of(blo, bdx, b, k):
    """centre (km, x y z) and size (km) of cells k (0..4095, in the [z, y, x] order of the codes) of blocks b"""
    loc = np.stack([k % 16, (k // 16) % 16, k // 256], 1) + 0.5
    return blo[b] + loc * bdx[b][:, None], bdx[b]


def ring_layout(dth):
    """bins of size dth (radians): theta rings of width dth; in ring i the phi bins are 2 pi sin(theta_i) / dth in number
    (at least one), so every bin is about dth x r wide whatever theta (no sparse bins near the poles)"""
    nth = int(np.ceil(np.pi / dth))
    mid = np.minimum((np.arange(nth) + 0.5) * dth, np.pi - 1e-9)
    nph = np.maximum(1, np.ceil(2 * np.pi * np.sin(mid) / dth).astype(np.int64))
    start = np.concatenate([[0], np.cumsum(nph)[:-1]])
    return dict(dth=dth, nth=nth, nph=nph, start=start, nbins=int(nph.sum()))


def bins_of(th, ph, lay):
    """bin number of each direction (theta in [0, pi], phi in [-pi, pi]) in the layout lay (ring_layout)"""
    it = np.minimum((th / lay["dth"]).astype(np.int64), lay["nth"] - 1)
    n = lay["nph"][it]
    ip = np.minimum(((ph + np.pi) / (2 * np.pi) * n).astype(np.int64), n - 1)
    return lay["start"][it] + ip


def bin_centres(bi, lay):
    """theta and phi (radians) of the centres of bins bi, and their phi width (radians)"""
    it = np.searchsorted(lay["start"], bi, side="right") - 1
    n = lay["nph"][it]
    ip = bi - lay["start"][it]
    return (it + 0.5) * lay["dth"], (ip + 0.5) / n * 2 * np.pi - np.pi, 2 * np.pi / n


def hot_from(g, blo, bdx):
    """the hot-cell record (as hot_cells) of global cell indices g"""
    p3, size = cells_of(blo, bdx, g // 4096, g % 4096)
    x, y, z = p3[:, 0], p3[:, 1], p3[:, 2]
    return dict(g=g, r=np.sqrt(x * x + y * y + z * z), size=size,
                th=np.arctan2(np.hypot(x, y), z), ph=np.arctan2(y, x))


def hot_final(mh, f, blo, bdx, logT):
    """the cells whose FINAL temperature (make_html.py's own encoding, then final.py's Gaussian: the temperature the
    viewer shows) is >= 10^logT; returns the hot record and the temperature's (codes, lmin, lmax, top) for reuse"""
    enc = mh.t_enc(f.name, mh.FIELDS.index("temp"), f.nbo)
    q, lo, hi = enc[0], enc[1], enc[2]
    D = dict(nb=int(f.nbo), blo=mh.b64z(np.asarray(blo, np.float64).astype(np.float32)),
             bdx=mh.b64z(np.asarray(bdx, np.float64).astype(np.float32)), rlo=f.rlo, rspan=f.rspan)
    Ts = mh.final.gauss_temp(mh.final.Grid(D), np.asarray(q).reshape(-1)).reshape(-1)
    g = np.flatnonzero((Ts > 0) & (lo + (Ts - 1) / 65534 * (hi - lo) >= logT))
    return hot_from(g, blo, bdx), enc


def hot_cells(mh, name, nb, blo, bdx, logT=None):
    """every cell with T >= 1e9 K in the reduced temperature file (before the Gaussian, as make_html.py's flame layer):
    global cell index (block * 4096 + cell), radius, size (km), theta, phi"""
    p = os.path.join(mh.INPUT_DIR, "temp", f"{name}_temp.h5")
    if not os.path.exists(p):
        sys.exit(f"{p} is missing: the reduced temperature is needed for the front")
    parts = []
    with h5py.File(p, "r") as f:
        d = f["temp"]
        if d.shape[0] != nb:
            sys.exit(f"{p} has {d.shape[0]} blocks, the density file {nb}: not the same file")
        a0, a1 = d.attrs["log10_min"], d.attrs["log10_max"]
        for c in range(0, nb, mh.CHUNK):
            q = d[c:c + mh.CHUNK].reshape(-1)
            lt = a0 + (q.astype(np.float64) - 1) / 65534 * (a1 - a0)
            hot = np.flatnonzero((q > 0) & (lt >= (LOG_T_FRONT if logT is None else logT)))
            if hot.size:
                parts.append(c * 4096 + hot)
    g = np.concatenate(parts) if parts else np.zeros(0, np.int64)
    p3, size = cells_of(blo, bdx, g // 4096, g % 4096)
    x, y, z = p3[:, 0], p3[:, 1], p3[:, 2]
    return dict(g=g, r=np.sqrt(x * x + y * y + z * z), size=size,
                th=np.arctan2(np.hypot(x, y), z), ph=np.arctan2(y, x))


def front_bins(hot, bins, nbins, speed_hot, thr_cm):
    """per bin: r_front (km, -inf where no T >= 1e9 K cell), the front cells (bool per hot cell), detonated (bool per bin)"""
    r = hot["r"]
    rf = np.full(nbins, -np.inf)
    np.maximum.at(rf, bins, r)
    fr = r >= rf[bins] - hot["size"]
    fv = np.full(nbins, -np.inf)
    np.maximum.at(fv, bins[fr], speed_hot[fr])
    det = np.isfinite(rf) & (fv >= thr_cm)
    return rf, fr, det


# the detonations (simulation's detonation-point file; the user confirmed these two): time s, position km (cm / 1e5)
DETS = [(0.38224918321747642, (18.0, -206.0, -158.0)),     # first detonation
        (0.38819516122485193, (466.0, -14.0, -26.0))]      # second detonation


DET_HOT_LOGT = 9.5        # det mode: a cell is burned (detonation or deflagration ash) at log10 T >= this (reduced T, no Gaussian)
DET_FULL, DET_EDGE = 0.9, 0.25   # det mode: the ball is where shells around the point are >= DET_FULL burned; its edge is the
                                 # first shell after that with a burned fraction <= DET_EDGE (the unburned fuel outside)
DET_SHELL = 4.0           # km, shell width
DET_VMAX = 25000.0        # km/s: shells are searched out to DET_VMAX x age (a detonation is slower than this)
DET_V0 = 12000.0          # km/s: a ball too young to show (no shell >= DET_FULL yet): radius DET_V0 x age


def burned_log(mh, name, nb):
    """bool per cell (block * 4096 + cell): reduced log10 T >= DET_HOT_LOGT"""
    p = os.path.join(mh.INPUT_DIR, "temp", f"{name}_temp.h5")
    if not os.path.exists(p):
        sys.exit(f"{p} is missing: the reduced temperature is needed")
    out = np.zeros(nb * 4096, bool)
    with h5py.File(p, "r") as f:
        d = f["temp"]
        a0, a1 = d.attrs["log10_min"], d.attrs["log10_max"]
        for c in range(0, nb, mh.CHUNK):
            q = d[c:c + mh.CHUNK].reshape(-1)
            out[c * 4096:c * 4096 + q.size] = (q > 0) & (a0 + (q.astype(np.float64) - 1) / 65534 * (a1 - a0) >= DET_HOT_LOGT)
    return out


def det_ball(blo, bdx, burned, c, age):
    """the detonation ball's radius (km) around point c after age (s), measured: shells of DET_SHELL km around c, their
    burned fraction; the ball = from the first shell to the last one in the run that starts >= DET_FULL, its edge = the
    first shell after that run whose burned fraction is <= DET_EDGE. Returns (radius, how) ("measured" or "v0 x age")"""
    rmax = DET_VMAX * age + 2 * DET_SHELL
    near = np.flatnonzero(np.all(np.abs(blo + 8 * bdx[:, None] - c) <= rmax + 8 * bdx[:, None] * 1.75, axis=1))
    if near.size == 0:
        return DET_V0 * age, "v0 x age (no data)"
    k = np.arange(4096)
    b = np.repeat(near, 4096)
    kk = np.tile(k, near.size)
    p3, _ = cells_of(blo, bdx, b, kk)
    d = np.linalg.norm(p3 - c, axis=1)
    m = d < rmax
    sh = (d[m] // DET_SHELL).astype(int)
    bu = burned[b[m] * 4096 + kk[m]]
    n = np.bincount(sh)
    hf = np.bincount(sh, weights=bu) / np.maximum(n, 1)
    full = np.flatnonzero((hf >= DET_FULL) & (n > 0))
    if full.size == 0 or full[0] > 2:
        return DET_V0 * age, "v0 x age (no burned ball yet)"
    i = full[0]
    while i + 1 < len(hf) and hf[i + 1] > DET_EDGE:
        i += 1
    return (i + 1) * DET_SHELL, "measured"


def read_dets(path):
    """a detonation-point file: time (s), x, y, z (cm) [, index] per line -> [(t, (x, y, z) km)]"""
    out = []
    for line in open(path):
        w = line.split()
        if len(w) >= 4 and not line.lstrip().startswith("#"):
            out.append((float(w[0]), tuple(float(v) / 1e5 for v in w[1:4])))
    return out


def main():
    ap = argparse.ArgumentParser(description="one final viewer with lrat removed at a detonation (front) or where |v| >= threshold (cell)")
    ap.add_argument("file", help="file number (e.g. 140) or plot file name")
    ap.add_argument("threshold", help="det mode: the detonation speed (km/s with --units km/s; default mode); "
                                      "front / cell mode: the |v| threshold, in --units")
    ap.add_argument("--units", choices=sorted(UNITS_TAG), default="km/s")
    ap.add_argument("--out", default="vcut_test", help="output folder (default vcut_test)")
    ap.add_argument("--mode", choices=["seed", "layer", "det", "front", "cell"], default="seed",
                    help="seed (default): every cell with lrat > 1 and T < --seed-T in the ORIGINAL data (reduced, before the Gaussian) "
                         "is a seed; all lrat within --radius-cells of a seed (its own cell size) is hidden; layer: lrat hidden in every cell whose final temperature is below --front-T (outside that layer); front (default): fast parts of the outer --front-T front (final temperature); det: lrat hidden inside each "
                         "detonation's measured ball; cell: the cell's own |v|")
    ap.add_argument("--dets", default=None, help="det mode: detonation-point file (time s, x y z cm per line); default: the built-in "
                                                 "first and second detonation")
    ap.add_argument("--margin-km", type=float, default=8.0, help="det mode: added to each sphere's radius (default 8 km, two cells)")
    ap.add_argument("--speed-only", action="store_true", help="det mode: radius = threshold speed x age instead of measured from the data")
    ap.add_argument("--side", choices=["beyond", "inside"], default="beyond",
                    help="front mode: hide lrat beyond the front (r > r_front, default) or inside it (r < r_front)")
    ap.add_argument("--front-T", type=float, default=2.21e9, help="front mode: the front's temperature in K (default 2.21e9: the "
                    "lowest temperature layer that shows the deflagration surfaces apart from the detonation)")
    ap.add_argument("--seed-T", type=float, default=None, help="seed mode: a lrat cell below this temperature (K, original data) is a seed")
    ap.add_argument("--radius-cells", type=float, default=None, help="seed mode: lrat hidden within this many cells (of the seed's own "
                    "size) of a seed, in every direction (default 5)")
    ap.add_argument("--front-margin-km", type=float, default=8.0, help="front mode: the front itself counts (lrat ON the front "
                    "surface is hidden too): hide r > r_front - this (default 8 km, two cells)")
    ap.add_argument("--temp", choices=["final", "reduced"], default="final", help="front mode: the temperature for the front: "
                    "final (default: the viewer's, after the Gaussian) or reduced (before it)")
    ap.add_argument("--bin-deg", type=float, default=None, help="front mode: bin size in degrees (default: 1.5 cells at the front)")
    ap.add_argument("--dry", action="store_true", help="only print the statistics and the histogram; no html written")
    a = ap.parse_args()
    if a.mode != "front" and (a.bin_deg is not None or a.side != "beyond"):
        ap.error("--side and --bin-deg are for --mode front only")
    thr = float(a.threshold)
    thr_cm = thr * (1e5 if a.units == "km/s" else 1.0)                  # FLASH velocities are cm/s
    scale = 1e5 if a.units == "km/s" else 1.0
    mh = load_make_html()
    mh.final.set_lrat_rule(json.load(open("settings.json")) if os.path.exists("settings.json") else None)   # the rule's parameters (settings.json)
    if a.seed_T is None:
        a.seed_T = mh.final.SEED_T
    if a.radius_cells is None:
        a.radius_cells = mh.final.SEED_RADIUS_CELLS
    name = resolve(mh, a.file)
    tag = UNITS_TAG[a.units]
    kind = {"seed": f"seed{a.radius_cells:g}c", "layer": "layer", "det": "det", "front": "front", "cell": "vcut"}[a.mode]
    out = os.path.join(a.out, f"{name}_{kind}{a.threshold}{tag}_cellcenter.html")
    if not a.dry and os.path.exists(out):
        sys.exit(f"{out} is already made: a finished output is never made again (delete it to make it again)")

    f = mh.File()
    f.name, f.kind, f.out = name, "new", out
    mh.probe(f)                                                          # the block list (from the density file)
    blo, bdx = f.blo3, f.bdx1                                            # km
    late = int(name[-6:]) > mh.LRAT_LAST_FILE                           # lrat not read after LRAT_LAST_FILE (as make_html.py)
    speed = velocity(mh, name, f.nbo) if a.mode not in ("det", "layer", "seed") else None      # cm/s, every cell (not needed in det mode)
    speed_flat = speed.reshape(-1) if speed is not None else None
    cells = f.nbo * 4096
    lthr = np.log10(mh.final.LRAT_MIN)                                  # lrat > LRAT_MIN  <=>  decoded log10 value > lthr
    st, info = {}, {}

    if a.mode == "seed":                                                 # the rule itself: final.py (suppress_lrat)
        hot_orig = mh.final.reduced_hot(os.path.join(mh.INPUT_DIR, "temp", f"{name}_temp.h5"), f.nbo, a.seed_T)   # before the Gaussian
    elif a.mode == "layer":
        hot, temp_enc = hot_final(mh, f, blo, bdx, np.log10(a.front_T))
        st["temp_enc"] = temp_enc
        inside = np.zeros(f.nbo * 4096, bool)
        inside[hot["g"]] = True

        def hide_layer(idx):
            """bool per lrat cell: its final temperature is below --front-T"""
            return ~inside[idx]
    elif a.mode == "det":
        dets = read_dets(a.dets) if a.dets else DETS
        if a.speed_only:
            live = [(td, np.array(c), thr * scale / 1e5 * (f.tsim - td) + a.margin_km, "speed x age")
                    for td, c in dets if f.tsim > td]
        else:
            burned = burned_log(mh, name, f.nbo)
            live = []
            for td, c in dets:
                if f.tsim > td:
                    R, how = det_ball(blo, bdx, burned, np.array(c, float), f.tsim - td)
                    live.append((td, np.array(c, float), R + a.margin_km, how))
        info["spheres"] = live
        live = [(td, c, R) for td, c, R, _ in live]

        def hide_det(idx):
            """bool per lrat cell (flat index idx): inside a detonation's sphere"""
            p3, _ = cells_of(blo, bdx, idx // 4096, idx % 4096)
            h = np.zeros(len(idx), bool)
            for td, c, R in live:
                h |= np.linalg.norm(p3 - c, axis=1) < R
            return h
    elif a.mode == "front":
        logT = np.log10(a.front_T)
        if a.temp == "final":
            hot, temp_enc = hot_final(mh, f, blo, bdx, logT)
            st["temp_enc"] = temp_enc                                     # make_html's temperature, not encoded twice
        else:
            hot = hot_cells(mh, name, f.nbo, blo, bdx, logT)
        if hot["g"].size == 0:
            sys.exit(f"{name}: no cell with T >= {a.front_T:g} K: no front")
        speed_hot = speed_flat[hot["g"]]
        if a.bin_deg is None:
            # first pass at 1 degree: the front cells' size and the front radius set the bin (1.5 cells wide)
            lay0 = ring_layout(np.radians(1.0))
            rf0, fr0, _ = front_bins(hot, bins_of(hot["th"], hot["ph"], lay0), lay0["nbins"], speed_hot, thr_cm)
            has0 = np.isfinite(rf0)
            c_med, R_med = float(np.median(hot["size"][fr0])), float(np.median(rf0[has0]))
            dth_deg = min(max(np.degrees(BIN_CELLS * c_med / R_med), BIN_MIN_DEG), BIN_MAX_DEG)
            info["auto"] = (c_med, R_med)
        else:
            dth_deg = a.bin_deg
        dth = np.radians(dth_deg)
        lay = ring_layout(dth)
        bins = bins_of(hot["th"], hot["ph"], lay)
        rf, fr, det = front_bins(hot, bins, lay["nbins"], speed_hot, thr_cm)
        has = np.isfinite(rf)
        info.update(dth_deg=dth_deg, nbins=lay["nbins"], nhas=int(has.sum()), ndet=int(det.sum()), nfront=int(fr.sum()))
        info["fv_hist"] = speed_hot[fr] / scale

        def hide_front(idx):
            """bool per lrat cell (flat index idx): in a detonated bin, beyond (or inside) its front"""
            p3, _ = cells_of(blo, bdx, idx // 4096, idx % 4096)
            x, y, z = p3[:, 0], p3[:, 1], p3[:, 2]
            r = np.sqrt(x * x + y * y + z * z)
            bi = bins_of(np.arctan2(np.hypot(x, y), z), np.arctan2(y, x), lay)
            side = (r > rf[bi] - a.front_margin_km) if a.side == "beyond" else (r < rf[bi] - a.front_margin_km)
            return det[bi] & side

        # statistics of the detonated bins (their centre directions, solid angle, r_front)
        tc, pc, dphi = bin_centres(np.flatnonzero(det), lay)
        vec = np.stack([np.sin(tc) * np.cos(pc), np.sin(tc) * np.sin(pc), np.cos(tc)], 1)
        info["solid_angle"] = float(np.sum(np.sin(tc) * dth * dphi))
        if tc.size:
            mean = vec.mean(0)
            mean /= np.linalg.norm(mean)
            info["centre"] = (float(np.degrees(np.arccos(np.clip(mean[2], -1, 1)))),
                              float(np.degrees(np.arctan2(mean[1], mean[0]))),
                              float(np.degrees(np.arccos(np.clip(vec @ mean, -1, 1)).max())))
        info["r_det"], info["r_other"] = rf[det], rf[has & ~det]
    else:
        hit = speed >= thr_cm                                            # cell mode: |v| >= threshold, cell by cell
        info["hit_n"] = int(np.count_nonzero(hit))

    def lrat_flags(flat, lo, hi):
        """bool per cell: lrat codes > 0 whose value is above LRAT_MIN (decoded as make_html.py's codes)"""
        out_ = np.empty(flat.size, bool)
        step = mh.CHUNK * 4096
        for c in range(0, flat.size, step):
            x = flat[c:c + step]
            out_[c:c + step] = (x > 0) & (lo + (x.astype(np.float64) - 1) / 65534 * (hi - lo) > lthr)
        return out_

    orig_t_enc = mh.t_enc

    def t_enc_vcut(nm, fi, nb):
        """make_html.py's encoding of one field; for lrat: the cells chosen by the method set to no value (code 0)"""
        if mh.FIELDS[fi] == "temp" and "temp_enc" in st:
            return st["temp_enc"]
        q, lo, hi, top = orig_t_enc(nm, fi, nb)
        if mh.FIELDS[fi] != "lrat" or late:
            return q, lo, hi, top
        flat = q.reshape(-1)
        ok = lrat_flags(flat, lo, hi)
        idx = np.flatnonzero(ok)
        st["before"], st["lrat_speed"] = int(idx.size), (speed_flat[idx] if speed_flat is not None else None)
        if a.mode == "seed":
            info["seeds"] = int((ok & ~hot_orig).sum())
            hide = mh.final.suppress_lrat(ok, hot_orig, blo, bdx, a.radius_cells)[idx]
        elif a.mode == "layer":
            hide = hide_layer(idx) if idx.size else np.zeros(0, bool)
        elif a.mode == "det":
            hide = hide_det(idx) if idx.size else np.zeros(0, bool)
        elif a.mode == "front":
            hide = hide_front(idx) if idx.size else np.zeros(0, bool)
        else:
            hide = hit.reshape(-1)[idx]
            st["hit_with_lrat_value"] = int(np.count_nonzero(hit.reshape(-1) & (flat > 0)))
            st["hit_on_lrat_cells"] = int(hide.sum())
        flat[idx[hide]] = 0                                              # flat is a view of q: q changes
        st["hidden"] = int(hide.sum())
        st["after"] = st["before"] - st["hidden"]
        return q, lo, hi, top

    mh.t_enc = t_enc_vcut
    if a.dry:
        t_enc_vcut(name, mh.FIELDS.index("lrat"), f.nbo)                 # the lrat counts only; nothing made
    else:
        mh.PAGES = mh.final.Pages(json.load(open("settings.json")), mh.TEMPLATE_FILE)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        mh.make_file(f)

    # ---- printout
    if a.mode == "seed":
        print(f"{name}: t = {f.tsim:.6f} s, {f.nbo} blocks, {cells:,} cells; mode seed: seeds = lrat > 1 cells below {a.seed_T:g} K "
              f"in the original data: {info.get('seeds', 0):,}; lrat hidden within {a.radius_cells:g} cells of each")
    elif a.mode == "layer":
        print(f"{name}: t = {f.tsim:.6f} s, {f.nbo} blocks, {cells:,} cells; mode layer: lrat hidden where the final temperature "
              f"< {a.front_T:g} K; cells at or above it: {hot['g'].size:,}")
    elif a.mode == "det":
        print(f"{name}: t = {f.tsim:.6f} s, {f.nbo} blocks, {cells:,} cells; mode det, detonation speed {thr:g} {a.units}, "
              f"margin {a.margin_km:g} km")
        for td, c, R, how in info["spheres"]:
            age = f.tsim - td
            print(f"  detonation t = {td:.6f} s at ({c[0]:g}, {c[1]:g}, {c[2]:g}) km: {1e3 * age:.3f} ms old, sphere radius {R:.4g} km "
                  f"({how}{'' if how.startswith('speed') else f', + {a.margin_km:g} km margin'}; mean speed {(R - a.margin_km) / age:,.0f} km/s)")
        if not info["spheres"]:
            print("  no detonation before this time: nothing hidden")
    else:
        print(f"{name}: t = {f.tsim:.4f} s, {f.nbo} blocks, {cells:,} cells; mode {a.mode}"
              + (f", side {a.side}" if a.mode == "front" else "") + f"; threshold |v| >= {thr:g} {a.units} ({thr_cm:.6g} cm/s)")
    if a.mode == "front":
        print(f"T >= {a.front_T:g} K cells ({a.temp} temperature): {hot['g'].size:,}")
        how = (f"auto: {BIN_CELLS:g} cells at the front (median front cell {info['auto'][0]:.4g} km, median r_front {info['auto'][1]:.4g} km)"
               if "auto" in info else "given")
        print(f"bins: {info['dth_deg']:.4g} deg ({how}); {info['nbins']:,} bins, {info['nhas']:,} with a T >= {a.front_T:g} K cell")
        print(f"front cells (T >= {a.front_T:g} K within one cell of r_front): {info['nfront']:,}")
        fv = info["fv_hist"]
        if fv.size:
            h, e = np.histogram(fv, bins=20)
            top = max(h.max(), 1)
            print(f"front-cell |v| histogram ({a.units}), 20 bins:")
            for i in range(20):
                print(f"  {e[i]:12.5g} - {e[i + 1]:12.5g}  {h[i]:9,d}  " + "#" * int(round(40 * h[i] / top)))
        nh, nd = info["nhas"], info["ndet"]
        print(f"detonated bins (front |v| >= threshold): {nd:,} of {nh:,} = {nd / max(nh, 1):.4%}")
        if nd:
            c = info["centre"]
            print(f"  detonated region: centre theta {c[0]:.4g} deg, phi {c[1]:.4g} deg; half-width {c[2]:.4g} deg; "
                  f"solid angle {info['solid_angle']:.4g} sr ({info['solid_angle'] / (4 * np.pi):.3%} of the sphere)")
            rd, ro = info["r_det"], info["r_other"]
            print(f"  r_front (km) over detonated bins: min {rd.min():.5g}, median {np.median(rd):.5g}, max {rd.max():.5g}")
        ro = info["r_other"]
        if ro.size:
            print(f"  r_front (km) over other bins:     min {ro.min():.5g}, median {np.median(ro):.5g}, max {ro.max():.5g}")
    elif a.mode == "cell":
        print(f"cells with |v| >= threshold: {info['hit_n']:,} of {cells:,} ({info['hit_n'] / cells:.4%})")
    if late:
        print(f"lrat: not read for this file (after LRAT_LAST_FILE = {mh.LRAT_LAST_FILE}), nothing to suppress")
    else:
        b, n = st["before"], st["after"]
        print(f"lrat cells (> LRAT_MIN = {mh.final.LRAT_MIN:g}): before {b:,}, after {n:,}")
        extra = (f" (cells with |v| >= threshold that had a lrat value: {st['hit_with_lrat_value']:,}; of those on lrat cells: {st['hit_on_lrat_cells']:,})"
                 if a.mode == "cell" else "")
        print(f"hidden: {st['hidden']:,} of {b:,} lrat cells = {st['hidden'] / max(b, 1):.4%}{extra}")
    pq = [1, 10, 50, 90, 99, 99.9]
    fmt = lambda x: " ".join(f"p{p:g} {v:.4g}" for p, v in zip(pq, np.percentile(x, pq)))
    if speed_flat is not None:
        print(f"|v| over all {cells:,} cells ({a.units}): {fmt(speed_flat / scale)}  max {speed.max() / scale:.4g}")
    if speed_flat is None:
        pass
    elif not late and st["lrat_speed"].size:
        print(f"|v| over the {st['before']:,} lrat cells ({a.units}): {fmt(st['lrat_speed'] / scale)}  max {st['lrat_speed'].max() / scale:.4g}")
    else:
        print("|v| over the lrat cells: none")
    if a.dry:
        print("dry run: no output written")
    else:
        print(f"output: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
