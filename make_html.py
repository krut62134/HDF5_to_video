#!/usr/bin/env python3
"""
make_html.py
For every reduced plot file (INPUT_DIR/<field>/<plot file>_<field>.h5; temp, dens, lrat), in one process per file:
  HTML_DIR/<name>_cellcenter.html      the FINAL self-contained GPU viewer, straight from the h5 files (final.py):
                                       temperature smoothed with a 3D Gaussian (the only temperature), lrat drawn as strands
                                       (its codes as they are: the only lrat), lrat removed after LRAT_LAST_FILE, the mark
                                       FINAL; it reads HTML_DIR/viewer_settings.js (written at every run). Byte for byte the
                                       file the earlier make_html.py + make_final_html.py made.
  LAYER_DIR/<6-digit number>.js        the flame layer for camera_editor.html: only the outermost T = LAYER_T surface, at most
                                       LAYER_TRIANGLES (see t_layer), from the temperature before the Gaussian (as before);
                                       the editor loads just the ones for the time on screen
A final viewer (any version of the mark) is never made again: a stopped run just continues. A missing layer (or one of
another LAYER_T / format) of a final viewer is made from that viewer (its smoothed temperature). A viewer there that is not
final (of the earlier make_html.py) is made final from its own data, without the h5 files.
Original 000000: its time is filetime.FIRST_FILE_TIME (0), written "t = 0.0000 s" (its plot file has the next one's time).
The lrat rule (final.py: lrat_ok, seed_minima, strands; live in the viewer): a lrat cell (> LRAT_MIN) whose original temperature
(before the Gaussian) is below the seed T is a seed; every lrat cell within the radius (whole cells, of the seed's own size) of a seed
is hidden. Nothing is baked: the viewer keeps the unsuppressed lrat and strands, with the minima the page needs to apply the rule live
(settings.json "lrat_rule" = the default the viewer opens with). Every viewer made here carries its marks (final.rule_mark and LRAT_STRANDS_MARK).
The in-betweens: make_inbetween.py, from these final viewers. The GPU-ready viewers (html_ready): make_ready.py.
Colorbar: fixed for the whole run (colorbar_min / colorbar_max per field in SETTINGS.json, else the data range of the file
the settings were saved from). The data themselves keep each file's own 16-bit range (full precision).
Ghost cells (one cell around each block, so neighbouring blocks join smoothly): same-size neighbour = its value; coarser
neighbour = interpolated between its cell centres; finer neighbour = mean of its cells (no staircase at resolution changes).

How the work is shared (any number of ranks, on one machine or many): one rank = one file, the whole process. Each rank
  takes the next file of the to-do list (biggest first) that no rank has started yet (claim.py), until none are left,
  and does every step of a file itself, in its own memory:
  read + re-encode each field (3), pack density and lrat (2), the Gaussian and the strands, write the final HTML, then its
  flame layer. Nothing is
  shared between ranks, so every rank needs the memory of its biggest file. Every output file is written under a .part
  name and renamed when complete, so a killed run never leaves a file that looks finished.

Usage:  mpirun -n 16 python3 make_html.py SETTINGS.json            (-n = files at a time; each rank needs its biggest file's memory)
        python3 make_html.py SETTINGS.json --settings
            only HTML_DIR/viewer_settings.js and HTML_DIR/inbetween/viewer_settings.js written again (seconds): every final
            viewer takes its colours, layers, look, camera and strand settings from it
        mpirun -n 16 python3 make_html.py SETTINGS.json --refresh
            only the final viewers (HTML_DIR and HTML_DIR/inbetween): the current template and strand panel put in, their
            data and strands kept as they are (seconds per file; needed for a new viewer_template_gpu.html, the strand panel of
            final.py, or the Save / Load settings code: an old viewer does not have the new save until it is refreshed)
        mpirun -n 16 python3 make_html.py SETTINGS.json --lrat-rule
            the live lrat rule's data put into the FINAL original viewers (HTML_DIR) that lack its mark (lrat_strands): lrat
            re-read unsuppressed from ../lrat, strands traced again with the seeds' minima (from ../temp), the rest of each page
            (temperature, density, data) kept byte for byte. In-betweens with lrat are only counted: they are made again by
            make_inbetween.py. Late in-betweens (no lrat) get the marks.
        mpirun -n 16 python3 make_html.py --preview SETTINGS.json
            the same run at low resolution (cells of MIN_CELL_KM, each keeping the highest value inside it) into
            html_gpu_preview/: small files, fast, for setting cameras and test movies (viewers without the final step:
            temperature not smoothed, lrat as a layer); make_ready.py --preview makes their GPU-ready viewers
Needs:  numpy, h5py, mpi4py, scipy, scikit-image; viewer_template_gpu.html here.
"""
import base64, glob, json, mmap, os, re, resource, sys, time, traceback, zlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                     # one thread per rank: the ranks are the parallelism
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"    # some shared filesystems fail on HDF5 file locks
import numpy as np, h5py
from mpi4py import MPI
sys.excepthook = lambda t, v, tb: (sys.__excepthook__(t, v, tb), sys.stderr.flush(), MPI.COMM_WORLD.Abort(1))   # an error on any rank ends the whole job (never a hang)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes
import claim                          # which rank does which file (.claims/)
import final                          # the final viewer (Gaussian, strands, page)
import filetime                       # FIRST_FILE_TIME (original 000000)

INPUT_DIR = ".."                       # reduce_all.py output: INPUT_DIR/<field>/<plot file>_<field>.h5
HTML_DIR = "html_gpu"
LAYER_DIR = "editor_layers"
LAYER_T = 1e9                          # K: the flame layer camera_editor.html shows
LAYER_TRIANGLES = 50000                # at most this many per layer (cells made coarser until it fits: ~0.3 MB per file)
LAYER_FORMAT = 2                       # layers of another format are made again
RAY_GRID = 512                         # layer: y-z bins for the rays that tell outside pieces from enclosed ones
MIN_CELL_KM = 32.0                     # --preview cell size (finest data: 4 km -> 512x fewer cells) ...
MAX_CELLS = 192                        # ... made bigger (doubled) until the data spans at most this many cells per side

PREVIEW = "--preview" in sys.argv      # whole run at low resolution into the _preview folders (for camera setup and tests)
if PREVIEW:
    sys.argv.remove("--preview")
    HTML_DIR, LAYER_DIR = "html_gpu_preview", "editor_layers_preview"
SETTINGS_ONLY = "--settings" in sys.argv   # only viewer_settings.js
REFRESH = "--refresh" in sys.argv     # only the final viewers: new template and strand panel in
LRAT_RULE = "--lrat-rule" in sys.argv   # only the final viewers without the lrat rule: lrat re-derived in place (final.lrat_rule_page)
sys.argv = [a for a in sys.argv if a not in ("--settings", "--refresh", "--lrat-rule")]
CLAIMS = ("make_html_preview" if PREVIEW else "make_html_refresh" if REFRESH else "make_html_lrat" if LRAT_RULE
          else "make_html")                            # (its claim folder)
TEMPLATE_FILE = "viewer_template_gpu.html"
FIELDS = ["temp", "dens", "lrat"]
LRAT_LAST_FILE = final.LRAT_LAST_FILE  # (165, in final.py) lrat read only up to this file number; later files: lrat all 0
                                       # (its h5 never opened)
T_MAX = 1.6                            # s: files later than this are left out
CHUNK = 512                            # blocks read at a time from the h5 files (keeps memory low for huge files)
STREAM = 1 << 22                       # bytes / cells handled at a time when packing, unpacking, compressing

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()


def sim_time(path):
    """simulation time stored in a FLASH plot file or a reduced file (original 000000: filetime.FIRST_FILE_TIME)"""
    with h5py.File(path, "r") as f:
        return filetime.at(path, float([v for n, v in f["real scalars"][:] if n.strip() == b"time"][0]))

def b64z(a):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def unb64z(s):
    return zlib.decompress(base64.b64decode(s))


# ---------------------------------------------------------------- settings

RENDER_SCALE = 2.0                     # viewers and video render at this x the screen size per side and average down (2: every
                                       # pixel = mean of 2 x 2 rendered pixels, 4x the GPU work); settings.json "render_scale" wins
EFFECTS = dict(lighting=True, ambient=True, specular=True, edge_glow=True, outlines=True, outline_strength=0.5, creases=True,
               crease_strength=0.15, crease_radius_px=12, hdr=True, blue_noise=True)   # defaults of the viewer's on/off switches


def code_range(path, k):
    """log10 range of the values present in one reduced field file (code 0 = value <= 0 left out)"""
    if k == "lrat" and int(path[-len("_lrat.h5") - 6:-len("_lrat.h5")]) > LRAT_LAST_FILE:
        return [0.0, 1.0]                                  # (lrat after LRAT_LAST_FILE: never read)
    with h5py.File(path, "r") as f:
        a0, a1, cmin, cmax = f[k].attrs["log10_min"], f[k].attrs["log10_max"], 65535, 0
        for c in range(0, f[k].shape[0], CHUNK):
            q = f[k][c:c + CHUNK]
            if (q > 0).any():
                cmin, cmax = min(cmin, int(q[q > 0].min())), max(cmax, int(q.max()))
    return [float(a0 + (cmin - 1) / 65534 * (a1 - a0)), float(a0 + (cmax - 1) / 65534 * (a1 - a0))]


def colorbar_limits(settings):
    """fixed colorbar (log10 min, max) per field for the whole run: colorbar_min / colorbar_max of the field in SETTINGS.json;
    if not there, the data range of the file the settings were saved from (the colorbar shown when they were made)"""
    out = []
    for k in FIELDS:
        fo = {fo["name"]: fo for fo in settings["fields"]}[k]
        if "colorbar_min" in fo:
            out.append([float(np.log10(fo["colorbar_min"])), float(np.log10(fo["colorbar_max"]))])
        else:
            out.append(code_range(os.path.join(INPUT_DIR, k, f"{settings['file']}_{k}.h5"), k))
    return out


def make_def(settings):
    """viewer settings (DEF) from SETTINGS.json"""
    byname = {fo["name"]: fo for fo in settings["fields"]}
    fields = []
    for k in FIELDS:
        fo = byname[k]
        d = dict(vis=fo["visible"], cmap=fo["colormap"], vals=[float(np.log10(v)) for v in fo["layer_values"]],
                 th=fo.get("band_width_dex", 0.0), bp=fo.get("band_falloff", 0.0),   # thick layer: value band width, opacity falloff
                 op=fo["opacity"], ga=fo["gamma"], am=fo["ambient"], sp=fo["specular"],
                 eg=fo["edge_glow"], br=fo["brightness"], co=fo["contrast"], gm=fo["gamma_image"], rng=fo["slider_ranges"],
                 fade=fo.get("fade", "off"), fz=fo.get("fade_sharpness", 0))   # fade: only in settings saved from the GPU viewer
        if k == "lrat":
            d["color"] = fo["color"]
        elif fo.get("custom_stops"):                       # custom colormap: the page builds the map, layers and colorbar from it
            d["stops"] = fo["custom_stops"]
        fields.append(d)
    c = settings["camera"]
    return json.dumps(dict(fields=fields, slider_ranges=settings["slider_ranges"], cbar=CBAR, effects={**EFFECTS, **settings.get("effects", {})},
                           render_scale=settings.get("render_scale", RENDER_SCALE),
                           camera=dict(az=c["azimuth_deg"], el=c["elevation_deg"], ro=c["roll_deg"], d=c["distance_km"],
                                       f=c["fov_deg"], tx=c["look_at_km"][0], ty=c["look_at_km"][1], tz=c["look_at_km"][2])))



def coarsen(Q, BLO, BDX, RLO, RSP):
    """--preview: the three code arrays on a uniform grid of MIN_CELL_KM cells (made bigger once the data outgrows
    MAX_CELLS cells per side). Each coarse cell keeps the highest value inside it, so thin sheets (like the lrat
    surface) stay visible; a mean would erase them. Returns the new codes and block geometry."""
    NBo = len(BDX)
    CELL = MIN_CELL_KM * 2 ** max(0, int(np.ceil(np.log2(RSP / MIN_CELL_KM / MAX_CELLS))))
    P0 = float(np.floor(RLO / CELL) * CELL)                # coarse grid corner (on a grid through 0: AMR blocks never straddle)
    nbs = int(np.ceil((RLO + RSP - P0) / (16 * CELL) - 1e-6))   # coarse blocks per side
    N = nbs * 16
    # 1) AMR cells up to CELL: highest value into the coarse cell containing them (code 0 = value <= 0 = lowest)
    G, C = np.zeros((3, N ** 3), np.uint16), np.zeros(N ** 3, bool)
    for dx in np.unique(BDX[BDX <= CELL]):
        r = int(round(CELL / dx))                          # AMR cells per coarse cell along each axis
        m = max(1, 16 // r)                                # coarse cells per block along each axis
        rb = min(r, 16)
        k = np.arange(m)
        for b in np.array_split(np.flatnonzero(BDX == dx), -(-np.count_nonzero(BDX == dx) // CHUNK)):
            g = np.floor((BLO[b] - P0) / CELL + 1e-6).astype(np.int64)                                # first coarse cell
            idx = (((g[:, 2, None, None, None] + k[:, None, None]) * N + g[:, 1, None, None, None] + k[:, None]) * N
                   + g[:, 0, None, None, None] + k).ravel()
            C[idx] = True
            for f in range(3):
                v = Q[f][b].reshape(-1, m, rb, m, rb, m, rb).max((2, 4, 6)).ravel()
                if r <= 16:                                # each coarse cell gets one block's cells
                    G[f, idx] = v
                else:                                      # several whole blocks share a coarse cell
                    np.maximum.at(G[f], idx, v)
    # 2) coarse cells inside bigger AMR cells (or outside the data): value of the AMR cell at the coarse cell centre
    So = float(BDX.min() * 16)
    NIo = int(np.ceil(RSP / So - 1e-6))
    IXo = np.zeros((NIo, NIo, NIo), np.uint32)             # finest-block-sized cube of space -> block number + 1
    n = np.round(BDX * 16 / So).astype(int)
    c = np.round((BLO - RLO) / So).astype(int)
    for b in range(NBo):
        IXo[c[b, 2]:c[b, 2] + n[b], c[b, 1]:c[b, 1] + n[b], c[b, 0]:c[b, 0] + n[b]] = b + 1
    e = np.flatnonzero(~C)
    P = P0 + (np.stack([e % N, e // N % N, e // (N * N)], 1) + 0.5) * CELL
    gi = np.floor((P - RLO) / So).astype(np.int64)
    ok = np.all((gi >= 0) & (gi < NIo), 1)
    gi[~ok] = 0
    nb = IXo[gi[:, 2], gi[:, 1], gi[:, 0]].astype(np.int64) - 1
    ok &= nb >= 0
    nb[~ok] = 0
    ci = np.clip(np.floor((P - BLO[nb]) / BDX[nb][:, None]).astype(np.int64), 0, 15)
    for f in range(3):
        G[f, e] = np.where(ok, Q[f][nb, ci[:, 2], ci[:, 1], ci[:, 0]], 0)
    # 3) back into 16^3 blocks: block (bx, by, bz) is number (bz * nbs + by) * nbs + bx
    B = np.stack(np.meshgrid(np.arange(nbs), np.arange(nbs), np.arange(nbs), indexing="ij")[::-1], -1).reshape(-1, 3)
    out = [np.ascontiguousarray(G[f].reshape(nbs, 16, nbs, 16, nbs, 16).transpose(0, 2, 4, 1, 3, 5)).reshape(-1, 16, 16, 16)
           for f in range(3)]
    return out, P0 + B * 16 * CELL, np.full(nbs ** 3, CELL), np.zeros(nbs ** 3, np.uint8), P0, float(N * CELL)


# ---------------------------------------------------------------- the steps of a file (all in this rank, in its own memory)
LAPS, LAP_T = {}, 0.0                  # seconds of the running file, by step


def lap(step):
    """the time since the last lap() (or the file's start) goes to this step"""
    global LAP_T
    now = time.time()
    LAPS[step] = LAPS.get(step, 0.0) + now - LAP_T
    LAP_T = now


def put(path, chunks):
    """write a file under a .part name, give it its real name once complete; returns its size"""
    with open(path + ".part", "wb") as fh:
        for c in chunks:
            fh.write(c)
    os.replace(path + ".part", path)
    return os.path.getsize(path)


def t_enc(name, fi, nb):
    """one field of the reduced file -> codes re-encoded over the range in use; returns (codes, lmin, lmax, top)"""
    k = FIELDS[fi]
    q = np.zeros((nb, 16, 16, 16), np.uint16)
    if k == "lrat" and int(name[-6:]) > LRAT_LAST_FILE:
        return q, 0.0, 1.0, 1.0                            # lrat after LRAT_LAST_FILE: not read, as a field with no value > 0
    with h5py.File(os.path.join(INPUT_DIR, k, f"{name}_{k}.h5"), "r") as f:
        a0, a1 = f[k].attrs["log10_min"], f[k].attrs["log10_max"]
        cmin, cmax = 65535, 0                              # pass 1: code range in use (0 = value <= 0)
        for c in range(0, nb, CHUNK):
            q0 = f[k][c:c + CHUNK]
            if (q0 > 0).any():
                cmin, cmax = min(cmin, int(q0[q0 > 0].min())), max(cmax, int(q0.max()))
        lap("read h5, pass 1 (range)")
        lo, hi = (a0 + (cmin - 1) / 65534 * (a1 - a0), a0 + (cmax - 1) / 65534 * (a1 - a0)) if cmax else (0.0, 1.0)
        hist = np.zeros(65536, np.int64)                   # pass 2: re-encode over that range (+ how many cells have each code)
        for c in range(0, nb, CHUNK):
            q0 = f[k][c:c + CHUNK]
            la = a0 + (q0.astype(np.float64) - 1) / 65534 * (a1 - a0)
            q[c:c + len(q0)] = np.where(q0 > 0, 1 + np.round((la - lo) / (hi - lo) * 65534), 0)
            hist += np.bincount(np.asarray(q[c:c + len(q0)]).ravel(), minlength=65536)
    # top value of the file: 99.9% of the cells are below it (the viewer squeezes the temp / dens layers under it)
    cum = np.cumsum(hist[1:])
    top = lo + np.searchsorted(cum, 0.999 * cum[-1]) / 65534 * (hi - lo) if cum[-1] else hi
    lap("read h5, pass 2 (re-encode)")
    return q, float(lo), float(hi), float(top)


def t_pack(q, out, fi):
    """one field's codes as the HTML stores them (low bytes then high bytes, zlib 9, base64) -> <html>.q<field>"""
    v = q.reshape(-1).view(np.uint8).reshape(-1, 2)

    def chunks():
        co, rest = zlib.compressobj(9), b""
        for part in (0, 1):
            for i in range(0, len(v), STREAM):
                z = rest + co.compress(v[i:i + STREAM, part].tobytes())
                n = len(z) - len(z) % 3                    # base64 in whole groups of 3 bytes
                rest = z[n:]
                yield base64.b64encode(z[:n])
        yield base64.b64encode(rest + co.flush())
    put(f"{out}.q{fi}", chunks())
    lap("pack field for HTML (zlib 9)")


def t_html(a):
    """the self-contained viewer: template + settings + data (the packed fields copied in); returns its size in MB"""
    head = template
    for key, value in {"__DEF__": DEF_NOW, "__TIME__": a["tstr"], "__NAME__": a["name"]}.items():
        head = head.replace(key, value)
    A, B = head.split("__DATA__")

    def chunks():
        yield A.encode("utf-8")
        for i, piece in enumerate(a["json"]):              # json text of the data, cut where the three fields go
            yield piece.encode("utf-8")
            if i < 3:
                with open(f"{a['out']}.q{i}", "rb") as fh:
                    while c := fh.read(STREAM):
                        yield c
        yield B.encode("utf-8")
    n = put(a["out"], chunks())
    for i in range(3):
        os.remove(f"{a['out']}.q{i}")
    lap("write HTML")
    return n / 1e6


# ---------------------------------------------------------------- the flame layer for camera_editor.html
def read_viewer(path):
    """temperature codes (nb, 16, 16, 16) [z, y, x], block corners (nb, 3), cell sizes (nb), lmin, lmax of a viewer"""
    with open(path, "rb") as fh:
        m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    d0 = m.find(b"const D=")
    str_ = lambda k, at: (lambda a: m[a:m.find(b'"', a)])(m.find(b'"%s": "' % k, at) + len(k) + 5)
    num = lambda k, at: float(re.match(rb"[-+0-9.eE]+", m[m.find(b'"%s": ' % k, at) + len(k) + 4:][:40]).group())
    nb = int(num(b"nb", d0))
    qa = m.find(b'"q": "', d0) + 6
    qe = m.find(b'"', qa)
    raw = np.frombuffer(unb64z(m[qa:qe]), np.uint8)
    code = (raw[:nb * 4096].astype(np.uint16) | raw[nb * 4096:].astype(np.uint16) << 8).reshape(nb, 16, 16, 16)
    blo = np.frombuffer(unb64z(str_(b"blo", d0)), np.float32).reshape(nb, 3).astype(np.float64)
    bdx = np.frombuffer(unb64z(str_(b"bdx", d0)), np.float32).astype(np.float64)
    lmin, lmax = num(b"lmin", qe), num(b"lmax", qe)
    m.close()
    return code, blo, bdx, lmin, lmax


class Blocks:
    """the block (and its cell) holding a point, at any block size (leaf blocks do not overlap)"""
    def __init__(self, blo, bdx):
        self.blo, self.bdx, self.lv = blo, bdx, []
        for s in np.unique(16 * bdx):
            ids = np.nonzero(16 * bdx == s)[0]
            k = self.key(np.round(blo[ids] / s).astype(np.int64))
            o = np.argsort(k)
            self.lv.append((s, k[o], ids[o]))

    @staticmethod
    def key(ijk):
        return ((ijk[:, 0] + 16384) * 32768 + ijk[:, 1] + 16384) * 32768 + ijk[:, 2] + 16384

    def at(self, p):
        b = np.full(len(p), -1, np.int64)
        for s, ks, ids in self.lv:
            k = self.key(np.floor(p / s).astype(np.int64))
            j = np.minimum(np.searchsorted(ks, k), len(ks) - 1)
            hit = (ks[j] == k) & (b < 0)
            b[hit] = ids[j[hit]]
        return b

    def cell(self, b, p, off, m, e):
        """index into coarse()'s values of the cell holding p in block b"""
        c = np.clip(np.floor((p - self.blo[b]) / e[b, None]).astype(np.int64), 0, (m[b] - 1)[:, None])
        return off[b] + (c[:, 2] * m[b] + c[:, 1]) * m[b] + c[:, 0]


def coarse(code, bdx, C):
    """every block's codes as the mean over cells of at least C km (at most the whole block): values (flat), offset of each
    block in them, cells per side, cell size"""
    e = np.minimum(np.maximum(bdx, C), 16 * bdx)
    m = np.round(16 * bdx / e).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(m ** 3)[:-1]])
    vals = np.empty(int((m ** 3).sum()), np.float32)
    for mm in np.unique(m):
        ids, f = np.nonzero(m == mm)[0], 16 // int(mm)
        for k in range(0, len(ids), 4096):
            i = ids[k:k + 4096]
            v = code[i].reshape(len(i), mm, f, mm, f, mm, f).astype(np.float32).mean((2, 4, 6))
            vals[(off[i][:, None] + np.arange(mm ** 3)).reshape(-1)] = v.reshape(-1)
    return vals, off, m, e


def surface(code, blo, bdx, Lc, C):
    """marching cubes per block that the surface passes (or touches across a far face), on cells of at least C km
    -> positions, faces, finest cell used"""
    B = Blocks(blo, bdx)
    vals, off, m, e = coarse(code, bdx, C)
    mn, mx = np.minimum.reduceat(vals, off), np.maximum.reduceat(vals, off)
    st = np.where((mn < Lc) & (mx >= Lc), 0, np.where(mn < Lc, -1, 1))
    corner = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], np.float64)
    todo = st == 0
    for c in corner:
        o = B.at(blo + np.where(c > 0, 16.5, 8.0) * bdx[:, None])
        todo |= (o >= 0) & (st[np.maximum(o, 0)] != st)
    todo = np.nonzero(todo)[0]
    G = {}                                                 # per cells-per-side n: the far-face points (x, y or z = n)
    for n in np.unique(m[todo]):
        g = np.array([(x, y, z) for z in range(n + 1) for y in range(n + 1) for x in range(n + 1) if n in (x, y, z)], np.int64)
        G[n] = (g, (g[:, 2] * (n + 1) + g[:, 1]) * (n + 1) + g[:, 0], (np.minimum(g[:, 2], n - 1) * n + np.minimum(g[:, 1], n - 1)) * n + np.minimum(g[:, 0], n - 1))
    P, F, nv = [], [], 0
    for b in todo:
        n, E, o = int(m[b]), e[b], blo[b]
        g, gi, own = G[n]
        V = np.empty((n + 1,) * 3, np.float32)
        V[:n, :n, :n] = vals[off[b]:off[b] + n ** 3].reshape(n, n, n)
        p = o + (g + .5) * E                               # the cell there, in whatever block holds it
        ob = B.at(p)
        V.reshape(-1)[gi] = vals[np.where(ob >= 0, B.cell(np.maximum(ob, 0), p, off, m, e), off[b] + own)]
        if V.min() >= Lc or V.max() < Lc:
            continue
        v, f, _, _ = marching_cubes(V, level=Lc, method="lewiner", allow_degenerate=False)
        if not len(f):
            continue
        P.append(o + (v[:, ::-1] + .5) * E)
        F.append(f + nv)
        nv += len(v)
    if not F:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), 0.0
    return np.concatenate(P), np.concatenate(F).astype(np.int64), float(e[todo].min())

def outermost(P, F):
    """faces of the pieces seen from outside (see the top)"""
    q = np.round(P / 1e-3).astype(np.int64)                       # weld block seams (same position = same vertex)
    _, w = np.unique(q, axis=0, return_inverse=True)
    w = w.reshape(-1)
    Fw = w[F]
    nvw = w.max() + 1
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nvw, nvw)), directed=False)
    piece = lab[Fw[:, 0]]
    npc = piece.max() + 1
    A, Bv, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    # y-z bins of every face, for rays along +x
    lo = np.minimum(np.minimum(A, Bv), C)[:, 1:]
    hi = np.maximum(np.maximum(A, Bv), C)[:, 1:]
    g0, g1 = lo.min(0), hi.max(0)
    h = (g1 - g0).max() / RAY_GRID + 1e-9
    i0 = np.floor((lo - g0) / h).astype(np.int64)
    i1 = np.floor((hi - g0) / h).astype(np.int64)
    span = (i1 - i0 + 1).prod(1)
    fid = np.repeat(np.arange(len(F)), span)
    off = np.arange(span.sum()) - np.repeat(np.cumsum(span) - span, span)
    ny = np.repeat(i1[:, 1] - i0[:, 1] + 1, span)
    bins = (np.repeat(i0[:, 0], span) + off // ny) * (RAY_GRID + 2) + np.repeat(i0[:, 1], span) + off % ny
    o = np.argsort(bins, kind="stable")
    bins, fid = bins[o], fid[o]
    # one start point per piece: the centre of its first face, nudged off the face
    first = np.full(npc, -1, np.int64)
    first[piece[::-1]] = np.arange(len(F))[::-1]
    rng = np.random.default_rng(1)
    start = (A[first] + Bv[first] + C[first]) / 3
    nrm = np.cross(Bv[first] - A[first], C[first] - A[first])
    start += 1e-4 * h * nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    start[:, 1:] += rng.uniform(-1e-6, 1e-6, (npc, 2)) * h        # off every edge and vertex
    sb = np.floor((start[:, 1:] - g0) / h).astype(np.int64)
    sbin = sb[:, 0] * (RAY_GRID + 2) + sb[:, 1]
    a, z = np.searchsorted(bins, sbin), np.searchsorted(bins, sbin, side="right")
    cand_p = np.repeat(np.arange(npc), z - a)
    cand_f = fid[np.concatenate([np.arange(x, y) for x, y in zip(a, z)])] if len(cand_p) else np.zeros(0, np.int64)
    s = start[cand_p]
    ta, tb, tc = A[cand_f], Bv[cand_f], C[cand_f]
    # does the +x ray from s cross the face? (y-z point in triangle, crossing beyond s)
    def ed(p, q, r):
        return (q[:, 1] - p[:, 1]) * (r[:, 2] - p[:, 2]) - (q[:, 2] - p[:, 2]) * (r[:, 1] - p[:, 1])
    d1, d2, d3, dd = ed(ta, tb, s), ed(tb, tc, s), ed(tc, ta, s), ed(ta, tb, tc)
    inside = ((d1 > 0) & (d2 > 0) & (d3 > 0)) | ((d1 < 0) & (d2 < 0) & (d3 < 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = d2 / dd, d3 / dd                                   # barycentric weights of a and b
        x = u * ta[:, 0] + v * tb[:, 0] + (1 - u - v) * tc[:, 0]
    hit = inside & (x > s[:, 0]) & (piece[cand_f] != cand_p) & (dd != 0)
    cand_p, cand_q = cand_p[hit], piece[cand_f[hit]]
    keep = np.ones(npc, bool)
    for _ in range(50):
        cnt = np.bincount(cand_p[keep[cand_q]], minlength=npc)
        k2 = cnt % 2 == 0
        if (k2 == keep).all():
            break
        keep = k2
    return keep[piece], npc, int((~keep).sum())


def pack(P, F, keep):
    """kept faces and their vertices; positions as 16-bit steps of the box, each stored as the step from the vertex before
    (mod 2^16); corner numbers as the step from the one before. The editor makes the normals from the faces."""
    F = F[keep]
    used, inv = np.unique(F, return_inverse=True)
    F, P = inv.reshape(-1, 3), P[used]
    lo, hi = P.min(0), P.max(0)
    sc = np.maximum(hi - lo, 1e-9) / 65535
    pq = np.round((P - lo) / sc).astype(np.int64)
    dp = (np.diff(pq, axis=0, prepend=np.zeros((1, 3), np.int64)) % 65536).astype(np.uint16)
    df = np.diff(F.reshape(-1), prepend=0).astype(np.int32)
    return len(F), len(pq), dp.tobytes() + df.tobytes(), lo, sc


def t_layer(a):
    """the outermost LAYER_T surface of a finished HTML -> LAYER_DIR/<number>.js (camera_editor.html loads it by its path)
    Surface: marching cubes on each block's temperature codes (the HTML's own data, AMR, each block at its own resolution),
    each block's far faces taken from the neighbouring block there (any size). More than LAYER_TRIANGLES: the cells are
    made coarser (means of 2, 4, ... cells per side; the smallest blocks first) until it fits, so a small flame keeps its
    finest cells and a big one gets coarser ones (about the same detail on screen).
    Outermost only: the surface splits into connected pieces; a piece is kept when a ray from it to outside crosses the kept
    pieces an even number of times (it is seen from outside); repeated until nothing changes, so cool pockets inside the
    flame, and flame inside those pockets, are dropped."""
    code, blo, bdx, lmin, lmax = a["T"] if a.get("T") else read_viewer(a["out"])   # (a new file: its codes before the Gaussian)
    a.pop("T", None)
    lap("layer: read")
    Lc = 1 + (np.log10(LAYER_T) - lmin) / (lmax - lmin) * 65534
    C = float(bdx.min())
    P, F, dx = surface(code, blo, bdx, Lc, C)
    while len(F) > LAYER_TRIANGLES and C < 16 * bdx.max():
        C *= 2
        P, F, dx = surface(code, blo, bdx, Lc, C)
    del code
    lap("layer: surface")
    npc = gone = 0
    if len(F):
        keep, npc, gone = outermost(P, F)
        nt, nv, raw, lo, sc = pack(P, F, keep)
    else:
        nt, nv, raw, lo, sc = 0, 0, b"", np.zeros(3), np.ones(3)
    lap("layer: outermost")
    head = {"v": LAYER_FORMAT, "num": a["num"], "T": LAYER_T, "dx": dx, "nv": nv, "nt": nt, "lo": lo.tolist(), "sc": sc.tolist()}
    body = base64.b64encode(zlib.compress(raw, 9)).decode()
    put(a["lay"], [f"camera_editor_layer({json.dumps(head)},\"{body}\");\n".encode()])
    lap("layer: write")
    return nt, gone, npc, dx

def layer_done(path):
    """made already, in this format, at this LAYER_T?"""
    if not os.path.exists(path):
        return False
    with open(path) as fh:
        h = fh.read(400)
    return f'"v": {LAYER_FORMAT},' in h and f'"T": {json.dumps(LAYER_T)}' in h


def peak_reset():
    try:
        open("/proc/self/clear_refs", "w").write("5")       # peak memory (VmHWM, ru_maxrss) back to the current use
    except OSError:
        pass


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # (kB on Linux)


class File:
    pass


def probe(f):
    """a file's block list (from the reduced dens file)"""
    with h5py.File(os.path.join(INPUT_DIR, "dens", f"{f.name}_dens.h5"), "r") as h:
        bb = h["bounding box"][:].astype(np.float64) / 1e5  # km
        f.blv = h["refine level"][:].astype(np.uint8)
        f.tsim = filetime.at(f.name, float([v for n, v in h["real scalars"][:] if n.strip() == b"time"][0]))
    f.blo3, f.bdx1 = bb[:, :, 0], (bb[:, 0, 1] - bb[:, 0, 0]) / 16
    f.nbo = f.nb = len(bb)
    f.rlo, f.rspan = float(f.blo3.min()), float(bb[:, :, 1].max() - f.blo3.min())
    f.dlo, f.W = f.blo3.min(0).tolist(), float((bb[:, :, 1].max(0) - f.blo3.min(0)).max())


def make_file(f):
    """one file, every step here: encode the fields (--preview: then coarsen), pack them, write the HTML; returns its size in MB"""
    probe(f)
    f.tstr = f"{f.tsim:.4f}"
    Q, meta = [], []
    for i in range(3):
        q, *m = t_enc(f.name, i, f.nbo)
        Q.append(q)
        meta.append(m)
    blo, bdx = f.blo3, f.bdx1
    if PREVIEW:                                            # the full-resolution arrays are let go once coarsened
        Q, blo, bdx, _, f.rlo, f.rspan = coarsen(Q, f.blo3, f.bdx1, f.rlo, f.rspan)
        lap("coarsen (preview)")
        f.nb = len(bdx)
        f.dlo, f.W, f.blv = [f.rlo] * 3, f.rspan, np.zeros(f.nb, np.uint8)
    FR = [dict(q=f"@@Q{i}@@", lmin=lo, lmax=hi, top=top) for i, (lo, hi, top) in enumerate(meta)]
    # blv, dlo, W are only used by the CPU viewer (kept so gpu_to_cpu_html.py can convert these files)
    data = dict(nb=int(f.nb), blo=b64z(np.asarray(blo, np.float64).astype(np.float32)),
                bdx=b64z(np.asarray(bdx, np.float64).astype(np.float32)),
                blv=b64z(f.blv), fields=FR, dlo=f.dlo, W=f.W, rlo=f.rlo, rspan=f.rspan)
    js = json.dumps(data)
    cut = [js.index(f'@@Q{i}@@') for i in range(3)]
    js = [js[:cut[0]], js[cut[0] + 6:cut[1]], js[cut[1] + 6:cut[2]], js[cut[2] + 6:]]
    if PREVIEW:                                            # (preview: the viewer as before the final step)
        for i in range(3):
            t_pack(Q[i], f.out, i)
        del Q
        return t_html(dict(out=f.out, name=f.name, tstr=f.tstr, json=js))
    late = int(f.name[-6:]) > LRAT_LAST_FILE
    seeds = final.reduced_raw(os.path.join(INPUT_DIR, "temp", f"{f.name}_temp.h5"), f.nbo, "temp")   # the live rule's seeds (strands)
    for i in (1, 2):                                       # density, lrat: packed as they are (temperature: its Gaussian)
        t_pack(Q[i], f.out, i)
    Q[1] = None
    f.T = (Q[0], np.asarray(blo, np.float64).astype(np.float32).astype(np.float64),
           np.asarray(bdx, np.float64).astype(np.float32).astype(np.float64), meta[0][0], meta[0][1])   # (its flame layer)
    ns = PAGES.write(f.out, js, final.copy_from(f"{f.out}.q1"), final.copy_from(f"{f.out}.q2"), data, Q[0].reshape(-1),
                     None if late else Q[2].reshape(-1), late, f.name, f.tstr, seeds)
    del Q
    for i in (1, 2):
        os.remove(f"{f.out}.q{i}")
    lap("final HTML (Gaussian, strands, write)")
    f.strands = ns
    return os.path.getsize(f.out) / 1e6


def run(f):
    """one item: the file's HTML (if not there), then its flame layer (if not made already at this LAYER_T)"""
    global LAP_T
    LAPS.clear()
    peak_reset()
    t0 = LAP_T = time.time()
    try:
        if f.kind == "new":
            mb = make_file(f)
            print(f"[rank {rank}] {f.name}: t = {f.tstr} s, {f.nb} blocks, HTML {mb:.0f} MB"
                  + ("" if PREVIEW else f" ({f.strands} strands, unsuppressed; the live rule hides them in the viewer)")
                  + f", {time.time() - t0:.1f} s, peak RSS {peak_gb():.2f} GB", flush=True)
        elif f.kind == "finalize":                         # a viewer of the earlier make_html.py: made final from its own data
            ns = final.finalize_page(PAGES, f.out, os.path.join(INPUT_DIR, "temp", f"{f.name}_temp.h5"))
            lap("final HTML from the viewer's own data")
            print(f"[rank {rank}] {f.name}: made final from its own data ({ns} strands), HTML {os.path.getsize(f.out) / 1e6:.0f} MB, "
                  f"{time.time() - t0:.1f} s, peak RSS {peak_gb():.2f} GB", flush=True)
        elif f.kind == "refresh":
            PAGES.refresh(f.out)
            print(f"[rank {rank}] {os.path.basename(f.out)}: template and settings refreshed, {time.time() - t0:.1f} s", flush=True)
            return dict(LAPS)
        elif f.kind == "lrat":                             # a final viewer: the lrat rule in place (its data kept)
            ns = final.lrat_rule_page(PAGES, f.out, f.reduced, f.reduced_lrat)
            print(f"[rank {rank}] {os.path.basename(f.out)}: lrat rule in place, {ns} strands, {time.time() - t0:.1f} s, "
                  f"peak RSS {peak_gb():.2f} GB", flush=True)
            return dict(LAPS)
        if not layer_done(f.lay):
            nt, gone, npc, dx = t_layer(dict(out=f.out, lay=f.lay, num=f.name[-6:], T=getattr(f, "T", None)))
            f.T = None
            print(f"[rank {rank}] [layer] {f.name}: {nt:,} triangles, cells from {dx:g} km, {gone} of {npc} pieces enclosed and dropped, "
                  f"{os.path.getsize(f.lay) / 1e6:.2f} MB, {time.time() - t0:.1f} s, peak RSS {peak_gb():.2f} GB", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        comm.Abort(1)                                      # a failed file stops the whole run (never a silent hang)
    return dict(LAPS)


# ---------------------------------------------------------------- rank 0: settings and the to-do list; then every rank its files
template = open(TEMPLATE_FILE, encoding="utf-8").read()
t_start = time.time()
settings = json.load(open(sys.argv[1]))
final.set_lrat_rule(settings)                               # the lrat rule's parameters (settings.json "lrat_rule")
PAGES = None if PREVIEW else final.Pages(settings, TEMPLATE_FILE)   # the final page (every rank: from the same files)
VDIRS = (HTML_DIR, os.path.join(HTML_DIR, "inbetween"))
if SETTINGS_ONLY:                                          # settings only: one small file per folder, every viewer follows
    if rank == 0:
        final.write_settings(VDIRS, PAGES.DEF)
        print(f"settings written to {HTML_DIR}/viewer_settings.js and {HTML_DIR}/inbetween/viewer_settings.js: reload a viewer to see them")
    sys.exit(0)
if LRAT_RULE:                                              # only the final viewers without the rule: lrat re-derived in place
    if rank == 0:
        items, nfin, ndone, nrebuild = [], 0, 0, 0
        for sub in ("", "inbetween"):
            for p in sorted(glob.glob(os.path.join(HTML_DIR, sub, "*_cellcenter.html"))):
                if not final.is_final(p):
                    print(f"not final, left alone (make_html.py makes it final): {p}", flush=True)
                    continue
                nfin += 1
                if final.rule_done(p):
                    ndone += 1
                    continue
                f = File()
                f.kind, f.out, f.mb, f.name = "lrat", p, os.path.getsize(p), os.path.basename(p)[:-len("_cellcenter.html")]
                f.reduced = None if sub else os.path.join(INPUT_DIR, "temp", f.name + "_temp.h5")   # (in-betweens: own temperature)
                f.reduced_lrat = None if sub else os.path.join(INPUT_DIR, "lrat", f.name + "_lrat.h5")   # (its unsuppressed lrat)
                if sub and final.number(p) <= final.LRAT_LAST_FILE:      # an in-between with lrat: only made again (make_inbetween.py)
                    nrebuild += 1
                    continue
                items.append(f)
        items.sort(key=lambda f: -f.mb)
        claim.fresh(CLAIMS)
        print(f"--lrat-rule: {nfin} final viewers, {ndone} with the rule already, {len(items)} to update on {size} ranks; "
              f"{nrebuild} in-betweens with lrat left: delete them and rerun make_inbetween.py (their lrat is not updated in place)", flush=True)
    else:
        items = None
    items = comm.bcast(items)
    for f in claim.mine(CLAIMS, items, rank):
        run(f)
    comm.Barrier()
    sys.exit(0)
if REFRESH:                                                # only the final viewers: the current template and strand panel in
    if rank == 0:
        final.write_settings(VDIRS, PAGES.DEF)
        items = []
        for sub in ("", "inbetween"):
            for p in sorted(glob.glob(os.path.join(HTML_DIR, sub, "*_cellcenter.html"))):
                if final.is_final(p):
                    f = File()
                    f.kind, f.out, f.mb, f.name = "refresh", p, os.path.getsize(p), os.path.basename(p)
                    items.append(f)
        items.sort(key=lambda f: -f.mb)
        claim.fresh(CLAIMS)
        print(f"--refresh: {len(items)} final viewers on {size} ranks", flush=True)
    else:
        items = None
    items = comm.bcast(items)
    for f in claim.mine(CLAIMS, items, rank):
        run(f)
    comm.Barrier()
    sys.exit(0)
if rank == 0:
    CBAR = colorbar_limits(settings)
    print("colorbar (fixed for the whole run): " + ", ".join(f"{k} 1e{a:.2f} - 1e{b:.2f}" for k, (a, b) in zip(FIELDS, CBAR)), flush=True)
    DEF_NOW = make_def(settings)
    os.makedirs(HTML_DIR, exist_ok=True)
    os.makedirs(LAYER_DIR, exist_ok=True)
    for p in glob.glob(os.path.join(HTML_DIR, "*.part")) + glob.glob(os.path.join(HTML_DIR, "*.html.q[0-9]")):
        os.remove(p)                                       # left by a stopped run (before any rank writes: the bcast below)
        print(f"removed {p} (left by a stopped run)", flush=True)
    if not PREVIEW:
        final.write_settings(VDIRS, PAGES.DEF)             # (every run: the settings file's current state)
    items, nnew, nall, nfin = [], 0, 0, 0
    for path in sorted(glob.glob(os.path.join(INPUT_DIR, "dens", "*_dens.h5"))):
        if sim_time(path) > T_MAX:
            continue
        f = File()
        f.name = os.path.basename(path)[:-len("_dens.h5")]
        f.out = os.path.join(HTML_DIR, f.name + "_cellcenter.html")
        f.lay = os.path.join(LAYER_DIR, f.name[-6:] + ".js")
        if PREVIEW:
            f.kind = "done" if os.path.exists(f.out) else "new"    # (a finished HTML is never made again)
        elif final.is_final(f.out):
            f.kind = "done"                                # final (any version of the mark): never made again
        elif os.path.exists(f.out):
            f.kind = "finalize"                            # of the earlier make_html.py: made final from its own data
        else:
            f.kind = "new"
        nall, nnew, nfin = nall + 1, nnew + (f.kind == "new"), nfin + (f.kind == "finalize")
        if f.kind != "done" or not layer_done(f.lay):           # its HTML is there already: only its layer, if missing
            f.mb = os.path.getsize(path)
            items.append(f)
    items.sort(key=lambda f: -f.mb)                            # biggest first
    claim.fresh(CLAIMS)                                        # (before the bcast: no rank claims from an old run's folder)
    print(f"{nall} files: {nnew} new, {nfin} to make final from their own viewer, {nall - nnew - nfin} done already; "
          f"{len(items)} to do (HTML and / or layer) on {size} ranks", flush=True)
else:
    DEF_NOW = items = None
DEF_NOW, items = comm.bcast((DEF_NOW, items))              # (decided once, before anything is written: every rank the same list)
ALL = {}                                                   # this rank: seconds by step
for f in claim.mine(CLAIMS, items, rank):                    # the next file nobody has started, until none are left
    for k, v in run(f).items():
        ALL[k] = ALL.get(k, 0.0) + v
ALL = comm.gather(ALL)
if rank == 0:
    tot = {}
    for d in ALL:
        for k, v in d.items():
            tot[k] = tot.get(k, 0.0) + v
    wall, work = time.time() - t_start, sum(tot.values())
    print(f"done in {wall:.0f} s; {work:.0f} core-s of work on {size} ranks = {100 * work / max(wall * size, 1e-9):.0f}% of the ranks' time busy", flush=True)
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"  {v:8.1f} core-s  {100 * v / max(work, 1e-9):5.1f}%  {k}", flush=True)
