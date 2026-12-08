#!/usr/bin/env python3
"""
detcheck.py
Diagnostic for the detonation trigger points of the FLASH tDDT run. For every trigger point (time s, x y z cm, index)
it looks at the reduced temperature files (INPUT_DIR/temp/<plot file>_temp.h5, written by reduce_all.py) from
t_trigger - pre_ms to t_trigger + window_ms, and reports how the hot region around the point evolves.

Hot = log10 T >= --hot-logT (detonation ash is near NSE, log T ~ 9.6-9.8; deflagration flame is cooler).
Per file, within the sphere of --radius-km around the point:
  maxT      max log10 T of the cells (cells not kept in the reduced file are not seen)
  vol       volume of the hot cells (km^3) and their number
and, within the search sphere (default 2 x radius):
  r_hot     largest distance from the point of any hot cell
  r_conn    largest distance of the hot cells connected (6-connectivity, on a raster of the search box) to a hot cell
            inside the radius: the size of the hot region the point belongs to

Verdict per point (over the files at or after the trigger):
  GROWS    the region's radius (r_conn, or r_hot with --metric hot) rises at >= --grow-frac x the detonation speed
           (--vdet-kmps, default 1e4 km/s = 10 km/ms), and grows by at least --min-growth-km
  STAYS    hot cells are present or absent, but the region does not grow at that speed (a failed trigger)
  CHECK    not a clean growth: the region already reaches the search radius at the first file (not measurable), or
           it jumps faster than the detonation speed allows between two files (merged with other hot gas)
  NO DATA  fewer than 2 files in the window, or no kept (dense) blocks within the search sphere

Only the blocks near each point are read (their bounding boxes are in the file), single process, read only.

Usage (run from the pipeline folder, where the reduced files are in ../temp):
  python3 detcheck.py <detpoints file> [--radius-km 60] [--window-ms 12] [--only 1,2,3,4,5]
Other options: --pre-ms 1, --hot-logT 9.6, --search-km (default 2 x radius), --vdet-kmps 10000, --grow-frac 0.3,
  --min-growth-km 10, --metric conn|hot, --input-dir .., --pipeline-dir (folder of filetime.py; default the current one)
"""
import argparse, glob, os, re, sys

sys.dont_write_bytecode = True        # never write __pycache__ into the pipeline folder
import numpy as np, h5py
from scipy import ndimage

CM_PER_KM = 1e5
FILE_RE = re.compile(r"plt_cnt_(\d+)_temp\.h5$")
N = 16                                # cells per block side
RASTER_MAX = 240                      # max voxels per side of the connectivity raster


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points", help="trigger points file: time(s) x(cm) y(cm) z(cm) index, whitespace separated")
    ap.add_argument("--radius-km", type=float, default=60.0, help="radius for max T and hot volume (km)")
    ap.add_argument("--search-km", type=float, default=None, help="search radius for the hot region (default 2 x radius)")
    ap.add_argument("--window-ms", type=float, default=12.0, help="how long after the trigger to look (ms)")
    ap.add_argument("--pre-ms", type=float, default=1.0, help="how long before the trigger to look (ms)")
    ap.add_argument("--hot-logT", type=float, default=9.6, help="hot threshold, log10 T")
    ap.add_argument("--vdet-kmps", type=float, default=1e4, help="detonation speed (km/s)")
    ap.add_argument("--grow-frac", type=float, default=0.3, help="GROWS needs speed >= this fraction of the detonation speed")
    ap.add_argument("--min-growth-km", type=float, default=10.0, help="GROWS also needs this much growth of the radius (km)")
    ap.add_argument("--metric", choices=["conn", "hot"], default="conn", help="radius used for the verdict")
    ap.add_argument("--only", default=None, help="point indices to check, e.g. 1,2,3")
    ap.add_argument("--input-dir", default="..", help="INPUT_DIR of the reduced files (default ..)")
    ap.add_argument("--pipeline-dir", default=os.getcwd(), help="folder with filetime.py (default the current folder)")
    return ap.parse_args()


def read_points(path):
    pts = []
    with open(path) as fh:
        for ln in fh:
            s = ln.split("#")[0].split()
            if not s:
                continue
            if len(s) < 4:
                sys.exit(f"{path}: line needs time x y z [index], got: {ln.strip()}")
            idx = s[4] if len(s) > 4 else str(len(pts) + 1)       # the index as written
            t, x, y, z = (float(v) for v in s[:4])
            pts.append(dict(idx=idx, t=t, p=np.array([x, y, z])))
    return pts


def scan(input_dir, filetime):
    """(file number, sim time s, path) of the reduced temp files, by time"""
    out = []
    for p in glob.glob(os.path.join(input_dir, "temp", "*_temp.h5")):
        m = FILE_RE.search(p)
        if not m:
            continue
        with h5py.File(p, "r") as f:
            t = [v for n, v in f["real scalars"][:] if n.strip() == b"time"][0]
        out.append((int(m.group(1)), filetime.at(p, float(t)), p))
    return sorted(out, key=lambda r: (r[1], r[0]))


def read_blocks(ds, idx):
    """the blocks idx (sorted) read in contiguous runs"""
    out = np.empty((len(idx), N, N, N), ds.dtype)
    breaks = np.where(np.diff(idx) != 1)[0] + 1
    start = 0
    for stop in list(breaks) + [len(idx)]:
        out[start:stop] = ds[idx[start]:idx[stop - 1] + 1]
        start = stop
    return out


def analyse(path, p, R, S, thr, raster_max):
    """one file, one point. R, S in cm; returns a dict of the measures"""
    res = dict(nblk=0, maxT=np.nan, vol=0.0, ncell=0, r_hot=0.0, r_conn=0.0, dxmax=0.0)
    with h5py.File(path, "r") as f:
        bb = f["bounding box"][:]                                 # (blocks, xyz, lo/hi) cm
        ds = f["temp"]
        a0, a1 = float(ds.attrs["log10_min"]), float(ds.attrs["log10_max"])
        lo = bb[:, :, 0]
        dx = (bb[:, 0, 1] - bb[:, 0, 0]) / N                     # block cell size (cm)
        gap = np.maximum(np.maximum(lo - p, 0.0), p - bb[:, :, 1])
        B = np.where(np.sqrt((gap ** 2).sum(1)) <= S)[0]         # blocks whose box reaches the search sphere
        res["nblk"] = len(B)
        if len(B) == 0:
            return res
        res["dxmax"] = float(dx[B].max() / CM_PER_KM)
        codes = read_blocks(ds, B)
        c = np.arange(N) + 0.5
        d = dx[B][:, None, None, None]
        X = np.broadcast_to(lo[B, 0][:, None, None, None] + c[None, None, None, :] * d, codes.shape)   # x: last axis
        Y = np.broadcast_to(lo[B, 1][:, None, None, None] + c[None, None, :, None] * d, codes.shape)
        Z = np.broadcast_to(lo[B, 2][:, None, None, None] + c[None, :, None, None] * d, codes.shape)   # z: first axis
        D = np.sqrt((X - p[0]) ** 2 + (Y - p[1]) ** 2 + (Z - p[2]) ** 2)
        valid = codes > 0                                        # code 0 = value <= 0
        logT = np.where(valid, a0 + (codes.astype(np.float64) - 1) / 65534 * (a1 - a0), -np.inf)
        inR = D <= R
        if (inR & valid).any():
            res["maxT"] = float(logT[inR & valid].max())
        hotR = inR & (logT >= thr)
        res["ncell"] = int(hotR.sum())
        res["vol"] = float((hotR * (d ** 3)).sum() / CM_PER_KM ** 3)
        hs = (logT >= thr) & (D <= S)
        if hs.any():
            Ds = D[hs]
            res["r_hot"] = float(Ds.max() / CM_PER_KM)
            # connectivity: raster of the search box, voxel = hot if it holds a hot cell
            h = max(2 * S / raster_max, float(dx[B].min()))
            origin = p - S
            Nv = int(np.ceil(2 * S / h)) + 1
            P3 = np.stack([X[hs], Y[hs], Z[hs]], 1)
            vox = np.clip(np.floor((P3 - origin) / h).astype(np.int64), 0, Nv - 1)
            grid = np.zeros((Nv, Nv, Nv), bool)
            grid[vox[:, 2], vox[:, 1], vox[:, 0]] = True         # (z, y, x)
            lab, _ = ndimage.label(grid)
            lh = lab[vox[:, 2], vox[:, 1], vox[:, 0]]
            seed = np.unique(lh[Ds <= R])
            seed = seed[seed > 0]
            if len(seed):
                res["r_conn"] = float(Ds[np.isin(lh, seed)].max() / CM_PER_KM)
    return res


def verdict(rows, args, vdet):
    """(verdict, text) from the rows of one point"""
    key = "r_conn" if args.metric == "conn" else "r_hot"
    if len(rows) < 2:
        return "NO DATA", f"{len(rows)} file(s) in the window"
    if all(r["nblk"] == 0 for r in rows):
        return "NO DATA", "no kept (dense) blocks within the search sphere"
    post = [r for r in rows if r["off"] >= 0]
    if len(post) < 2:
        return "NO DATA", f"{len(post)} file(s) at or after the trigger"
    grow = [r for r in post if r[key] > 0]
    if len(grow) < 2:
        if any(r["ncell"] > 0 for r in post):
            return "STAYS", "hot cells within the radius but no region growing from the point"
        return "STAYS", "no hot cells within the radius after the trigger (fades or never heats)"
    if grow[0][key] >= 0.999 * args.search_km:
        return "CHECK", (f"hot region already reaches the search radius ({args.search_km:g} km) in file {grow[0]['num']}: "
                         f"growth not measurable (raise --search-km)")
    for a, b in zip(grow, grow[1:]):                              # a jump faster than the detonation can make it
        dt, dr = b["off"] - a["off"], b[key] - a[key]
        allow = 2 * vdet * dt + 2 * max(a["dxmax"], b["dxmax"])
        if dr > allow:
            return "CHECK", (f"region jumps {dr:.0f} km between files {a['num']} and {b['num']} ({dt:.1f} ms): "
                             f"merged with other hot gas, not a clean growth")
    x = np.array([r["off"] for r in grow])
    y = np.array([r[key] for r in grow])
    speed = float(np.polyfit(x, y, 1)[0])                         # km/ms
    gain = float(y[-1] - y[0])
    sat = " (search radius reached: capped)" if y[-1] >= args.search_km * 0.999 else ""
    thr_speed = args.grow_frac * vdet
    if speed >= thr_speed and gain >= args.min_growth_km:
        return "GROWS", f"speed {speed:+.2f} km/ms over {len(grow)} files, radius {y[0]:.0f} -> {y[-1]:.0f} km{sat}"
    return "STAYS", (f"speed {speed:+.2f} km/ms over {len(grow)} files, radius {y[0]:.0f} -> {y[-1]:.0f} km "
                     f"(need >= {thr_speed:.1f} km/ms and >= {args.min_growth_km:.0f} km growth){sat}")


def main():
    args = parse()
    sys.path.insert(0, os.path.abspath(args.pipeline_dir))
    try:
        import filetime                                          # the sim time of each file (original 000000 = 0)
    except ImportError:
        sys.exit(f"filetime.py not found in {args.pipeline_dir}: run from the pipeline folder or use --pipeline-dir")
    R = args.radius_km * CM_PER_KM
    if args.search_km is None:
        args.search_km = 2 * args.radius_km
    S = args.search_km * CM_PER_KM
    vdet = args.vdet_kmps / 1000.0                                # km/ms
    pts = read_points(args.points)
    only = set(args.only.split(",")) if args.only else None
    files = scan(args.input_dir, filetime)
    if not files:
        sys.exit(f"no temp files in {os.path.join(args.input_dir, 'temp')}")
    print(f"{len(files)} reduced temp files; radius {args.radius_km:g} km, search {args.search_km:g} km, "
          f"hot log10 T >= {args.hot_logT:g}, window -{args.pre_ms:g} .. +{args.window_ms:g} ms, metric {args.metric}")
    for pt in pts:
        if only and pt["idx"] not in only:
            continue
        t0, p = pt["t"], pt["p"]
        print(f"\npoint {pt['idx']}: t = {t0:.8f} s, x y z = {p[0] / CM_PER_KM:.1f} {p[1] / CM_PER_KM:.1f} {p[2] / CM_PER_KM:.1f} km")
        rows = []
        for num, t, path in files:
            off = (t - t0) * 1e3
            if off < -args.pre_ms or off > args.window_ms:
                continue
            r = analyse(path, p, R, S, args.hot_logT, RASTER_MAX)
            r.update(num=num, t=t, off=off)
            rows.append(r)
        print(f"  {'file':>7} {'t (s)':>12} {'off ms':>8} {'blocks':>7} {'maxlogT':>8} {'vol km3':>12} {'cells':>8} "
              f"{'r_hot km':>9} {'r_conn km':>10}")
        for r in rows:
            print(f"  {r['num']:>7} {r['t']:>12.6f} {r['off']:>+8.2f} {r['nblk']:>7} {r['maxT']:>8.3f} {r['vol']:>12.1f} "
                  f"{r['ncell']:>8} {r['r_hot']:>9.1f} {r['r_conn']:>10.1f}")
        v, text = verdict(rows, args, vdet)
        print(f"VERDICT point {pt['idx']}: {v}  ({text})")


if __name__ == "__main__":
    main()
