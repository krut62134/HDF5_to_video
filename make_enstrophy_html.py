#!/usr/bin/env python3
"""
make_enstrophy_html.py
One self-contained GPU viewer of enstrophy for one reduced plot file, made like make_html.py makes the temp / dens viewers
(same template, same data format, every cell's own value, no averaging):
  enstrophy = 1/2 |curl v|^2  (1/s^2), from the reduced vort file (vort = |curl v|): in log10 it is 2 log10(vort) + log10(1/2),
  so the 16-bit codes are the vort codes themselves, only the range changes: nothing is rounded again.
In the viewer enstrophy is the first field (all the controls temperature gets: layers, colormap, opacity, gamma, fade,
thickness, lighting, edge glow, ...); temp is the second (hidden, switch it on in the viewer), lrat the third if its file
exists (hidden).
  -> OUT_DIR/<name>_enstrophy.html
Usage (in plot/):  python3 make_enstrophy_html.py <plot file name or number>     e.g.  ... 000140
Needs: numpy, h5py; viewer_template_gpu.html here; INPUT_DIR/vort, /temp (and /lrat) as written by reduce_all.py.
"""
import base64, glob, json, os, sys, zlib
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import numpy as np, h5py

INPUT_DIR = ".."                       # INPUT_DIR/<field>/<plot file>_<field>.h5
OUT_DIR = "html_enstrophy"
TEMPLATE_FILE = "viewer_template_gpu.html"
HALF = True                            # enstrophy = 1/2 |w|^2 (False: |w|^2)
N_LAYERS = 7                           # enstrophy layers, log-even from the LOW_PCT to the TOP_PCT percentile of the cells
LOW_PCT, TOP_PCT = 90.0, 99.9
CHUNK = 512
LRAT_LAST_FILE = 165                   # later files: their lrat h5 never opened (lrat all 0)


def b64z(a):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def find(arg, k):
    hits = glob.glob(os.path.join(INPUT_DIR, k, f"*{arg}_{k}.h5"))
    if len(hits) != 1:
        sys.exit(f"{k}: {len(hits)} files match '{arg}' in {INPUT_DIR}/{k}/ (need exactly 1)")
    return hits[0]


def field(path, k, shift=0.0, scale=1.0):
    """codes re-encoded over the range in use (as make_html.py), value = scale * log10 + shift; -> (q, lmin, lmax, top)"""
    with h5py.File(path, "r") as f:
        ds = f[k] if k in f else f[[n for n in f if f[n].ndim >= 2][0]]
        a0, a1, nb = float(ds.attrs["log10_min"]), float(ds.attrs["log10_max"]), ds.shape[0]
        cmin, cmax = 65535, 0
        for c in range(0, nb, CHUNK):
            q0 = ds[c:c + CHUNK]
            if (q0 > 0).any():
                cmin, cmax = min(cmin, int(q0[q0 > 0].min())), max(cmax, int(q0.max()))
        lo, hi = (a0 + (cmin - 1) / 65534 * (a1 - a0), a0 + (cmax - 1) / 65534 * (a1 - a0)) if cmax else (0.0, 1.0)
        q = np.zeros((nb, 4096), np.uint16)
        hist = np.zeros(65536, np.int64)
        for c in range(0, nb, CHUNK):
            q0 = ds[c:c + CHUNK].reshape(-1, 4096)
            la = a0 + (q0.astype(np.float64) - 1) / 65534 * (a1 - a0)
            q[c:c + len(q0)] = np.where(q0 > 0, 1 + np.round((la - lo) / (hi - lo) * 65534), 0)
            hist += np.bincount(q[c:c + len(q0)].ravel(), minlength=65536)
    cum = np.cumsum(hist[1:])
    pct = lambda p: lo + np.searchsorted(cum, p / 100 * cum[-1]) / 65534 * (hi - lo) if cum[-1] else hi
    tr = lambda v: scale * v + shift
    return q, tr(lo), tr(hi), tr(pct(99.9)), (tr(pct(LOW_PCT)), tr(pct(TOP_PCT)))


def pack(q):
    """as make_html.py stores a field: low bytes then high bytes, zlib 9, base64"""
    v = q.view(np.uint8).reshape(-1, 2)
    return base64.b64encode(zlib.compress(v[:, 0].tobytes() + v[:, 1].tobytes(), 9)).decode()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    arg = sys.argv[1]
    pv = find(arg, "vort")
    name = os.path.basename(pv)[:-len("_vort.h5")]
    pt = find(arg, "temp")
    pl = glob.glob(os.path.join(INPUT_DIR, "lrat", f"{name}_lrat.h5")) if int(name[-6:]) <= LRAT_LAST_FILE else []
    with h5py.File(pv if "bounding box" in h5py.File(pv, "r") else find(arg, "dens"), "r") as h:
        bb = h["bounding box"][:].astype(np.float64) / 1e5          # km
        tsim = float([v for n, v in h["real scalars"][:] if n.strip() == b"time"][0])
    blo, bdx = bb[:, :, 0], (bb[:, 0, 1] - bb[:, 0, 0]) / 16
    shift = np.log10(0.5) if HALF else 0.0
    qe, e0, e1, etop, (elo, ehi) = field(pv, "vort", shift, 2.0)
    qt, t0, t1, ttop, _ = field(pt, "temp")
    if len(qe) != len(bb) or len(qt) != len(bb):
        sys.exit(f"block counts differ: vort {len(qe)}, temp {len(qt)}, bounding box {len(bb)}")
    if pl:
        ql, l0, l1, ltop, _ = field(pl[0], "lrat")
    else:
        ql, l0, l1, ltop = np.zeros_like(qt), 0.0, 1.0, 1.0
    print(f"{name}: t = {tsim:.4f} s, {len(bb)} blocks; enstrophy 1e{e0:.2f} - 1e{e1:.2f} 1/s^2 "
          f"(99.9 % of cells below 1e{etop:.2f})", flush=True)

    rlo, rspan = float(blo.min()), float(bb[:, :, 1].max() - blo.min())
    D = dict(nb=int(len(bb)), blo=b64z(blo.astype(np.float32)), bdx=b64z(bdx.astype(np.float32)),
             blv=b64z(np.zeros(len(bb), np.uint8)),
             fields=[dict(q="@@Q0@@", lmin=e0, lmax=e1, top=etop), dict(q="@@Q1@@", lmin=t0, lmax=t1, top=ttop),
                     dict(q="@@Q2@@", lmin=l0, lmax=l1, top=ltop)],
             dlo=blo.min(0).tolist(), W=float((bb[:, :, 1].max(0) - blo.min(0)).max()), rlo=rlo, rspan=rspan)
    f = lambda vis, cmap, vals, op, **kw: dict(vis=vis, cmap=cmap, vals=[float(v) for v in vals], th=0.0, bp=0.0, op=op, ga=1.0,
                                              am=0.3, sp=0.2, eg=5.0, br=1.0, co=1.0, gm=1.0, rng={}, fade="off", fz=0.0, **kw)
    DEF = dict(fields=[f(True, "viridis", np.linspace(elo, ehi, N_LAYERS), 0.3),
                       f(False, "inferno", np.linspace(9.0, 10.0, 5), 0.3),
                       f(False, "ice", [0.0], 1.0, color="#1a5fb4")],
               cbar=[[e0, e1], [t0, t1], [l0, l1]], render_scale=1.0,
               effects=dict(lighting=True, ambient=True, specular=False, edge_glow=True, outlines=True, outline_strength=0.5,
                            creases=True, crease_strength=0.15, crease_radius_px=12, hdr=True, blue_noise=True),
               camera=dict(az=40.0, el=20.0, ro=0.0, d=2.2 * rspan, f=40.0, tx=0.0, ty=0.0, tz=0.0))

    html = open(TEMPLATE_FILE, encoding="utf-8").read()
    old = "const NM=['temp','dens','lrat'],LAB=['T [K]','ρ [g/cm³]','lrat'];"
    if old not in html:
        sys.exit(f"{TEMPLATE_FILE}: field names line not found (another template version?)")
    html = html.replace(old, "const NM=['enst','temp','lrat'],LAB=['enstrophy [1/s²]','T [K]','lrat'];")
    js = json.dumps(D)
    for i, q in enumerate([qe, qt, ql]):
        js = js.replace(f"@@Q{i}@@", pack(q))
    for key, value in {"__DEF__": json.dumps(DEF), "__TIME__": f"{tsim:.4f}", "__NAME__": name + " enstrophy"}.items():
        html = html.replace(key, value)
    html = html.replace("__DATA__", js)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{name}_enstrophy.html")
    open(out + ".part", "w", encoding="utf-8").write(html)
    os.replace(out + ".part", out)
    print(f"-> {out} ({os.path.getsize(out) / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
