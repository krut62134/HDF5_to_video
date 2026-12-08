#!/usr/bin/env python3
"""
make_storyboard.py
The movie with its storyboard (STORY file, storyboard.json): every frame rendered from the final viewers (make_html.py, make_inbetween.py)
in a headless browser, composed with Python (PIL), joined into a video with ffmpeg.

  movie         every original of camera_path.json and its in-betweens, the camera on the path
  detonations   from amr_in_file to amr_out_gone_file the AMR view (all 3 quantities, exact cells, block edges) beside the
                render: two squares, the render shrinks into the left one, the AMR view slides into the right one
  camera centre from camera_center.start_file the camera turns to the centre and backs off to keep the whole burning region
                (temperature >= burn_T) in view, holds, and goes back to the path by out_end_file
  density fade  the density fade sharpness from the settings' value up to density_fade.max over start_file -> end_file,
                back down over back_start_file -> back_end_file (with enabled true: also back down from amr_out_file
                to zoom_out_end_file)
  lrat          strands fade out from lrat_fade.start_file to end_file (lrat leaves the AMR view halfway)
  captions      text in a box in the bottom right corner (under the axes) at the times given (seconds of the video):
                {"text": ..., "start_s": 1.0, "end_s": 3.5, "fade_s": 0.5, "size": 0.026 (of the height)}; long text
                wraps (box at most CAPTION_W of the width); two at once are stacked
The look of the AMR view (block edges, grid) is read from the storyboard's "intro" section (grid*, wire_*, block_line_alpha,
cell_line_alpha). wire_mode "shell": also each refinement level's outer surface (the space refined to that level or finer)
as one thin see-through face, alpha wire_face_alpha per level (finest first), faded with distance and behind the first
surface as the edges are. The AMR view's lrat layer follows the viewers' strand rules: the lrat rule (settings lrat_rule,
final.suppress_lrat: the same cells hidden) and the depth rules (lrat_strands behind_shell, plume_occlusion, own_depth).

The AMR view is the final viewer's data with the temperature put back as it was before the Gaussian: from the unsmoothed
viewer in RAW_DIR if it is there, else from the reduced file INPUT_DIR/temp/<file>_temp.h5 (re-encoded exactly as
make_html.py did; checked against the smoothed data so a wrong block order cannot pass). Kept in AMR_DIR as
amr_<file>.<version>.html: built once, rebuilt (and the old version deleted) only when its inputs or this code change.
Nothing is ever processed twice: every AMR page, panel, colorbar and frame carries the signature of everything it was made
from (data files, settings, storyboard, the code that made it). A run reuses what matches, remakes what is out of date
with this version of the scripts, and finishes what an interrupted run left half done (its partial files are removed).
Frames that look the same (a file held for several frames, nothing moving) are rendered once.

Usage (in plot/):  mpirun -n <num> python3 make_storyboard.py storyboard.json [1440p]   (default: 1440p, 4 passes, ray step 0.1, render scale 1.2 from settings)
                   options: --passes N   jittered passes per frame (default 4; 2160p / 4k: 8)
                            --rq X       render scale (default: the settings' render_scale)
                            --rs X       ray step (default 0.1)
                            --slots N    ranks per machine with a file open (loading) at once (default 1); renders stay one at a time
                            --until S    stop the timeline after S seconds of video
                            --hold N     movie frames per data state (default 2): the movie at N x the camera
                                         path's fps; N other than 2 in frames_story_<q>_xN/, story_<q>_xN.mp4.
                                         Below 1 (e.g. 0.1): a quick cut of the whole story, every 10th data state
                            --estimate N N frames spread over the movie rendered (kept for the movie), then the whole
                                         movie's time projected from them; no video
                            --allow-missing  render even if some files' in-betweens are not made yet (their frames
                                         show the original for now; a re-run after make_inbetween.py redoes just those)
                            --cpu        software rendering (no GPU: tests only, slow)
                            --compose-only  only frames whose panels are all in frame_cache: no browser opened at all
                                         (runs on machines without a GPU); jobs that need a render are left for a GPU run
                            --live       one status screen (frames done, rate, ETA, each machine's ranks and what they
                                         do, the last failures, the last notable messages) instead of a line per job; the
                                         lines go to storyboard_<quality>.log. watch_storyboard.py [quality] shows the same
                                         from another terminal (only for a run started with --live: it writes the state)
A change of what is drawn on top (overlay, colorbar style, captions, timing) only recomposes: the colorbars are worked out
here from the viewers' DEF and data range (bars_data), no page is opened for them.
Up to PAGE_SLOTS ranks load their files at the same time, one renders on the GPU at a time (-n 4 is plenty;
more ranks only wait). On several machines (one GPU each) a job that needs a render is claimed only once its rank has its
machine's GPU turn: one rank per machine is next in line and prepares the next free job (AMR page, browser) while the GPU is
busy, the machine's other ranks wait holding no job. So no claimed job waits behind its machine's other ranks
while another machine's GPU is free: that machine takes it. Jobs without a render (composing only), retries and --compose-only claim at once as before.
"""
import base64, fcntl, functools, glob, json, math, os, re, shutil, subprocess, sys, time, zlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo
import filetime                                     # the files' times (FIRST_FILE_TIME for original 000000)
import storyboard_progress as SP                    # --live: the status screen and the log (no effect without --live)

QUALITY = {"240p": (426, 240), "360p": (640, 360), "480p": (854, 480), "720p": (1280, 720), "1080p": (1920, 1080),
           "1440p": (2560, 1440), "2160p": (3840, 2160), "4k": (3840, 2160)}
HTML_DIR = "html_gpu"                  # final viewers (make_html.py, make_inbetween.py)
IB_DIR = os.path.join(HTML_DIR, "inbetween")
READY_DIR = "html_ready"               # the same viewers, data ready for the GPU (make_ready.py): what is rendered, when it is
                                       # there and made from the viewer as it is now; else the viewer itself (a note per file)
RAW_DIR = "html_raw"                   # optional: unsmoothed viewers of originals (make_html.py output) for the AMR view
INPUT_DIR = ".."                       # reduced files: INPUT_DIR/temp/<file>_temp.h5 (when no RAW_DIR viewer)
TEMPLATE = "viewer_template_gpu.html"
AMR_DIR = "html_amr"                   # the AMR view pages, kept: amr_<file>.<version>.html
PASSES = 4                             # the final pipeline: 4 passes, no blue noise (ray step: the viewer's own)
CRF = 12
MAKE_VIDEO = True                      # make_snapshots.py: frames only, no video
FONT_FILE = "DejaVuSans-Bold.ttf"
GPU_ARGS = ["--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface", "--ignore-gpu-blocklist",
            "--allow-file-access-from-files", "--disable-dev-shm-usage", "--js-flags=--max-old-space-size=8192",
            "--disable-gpu-watchdog"]          # a heavy 4K pass can take many seconds: Chrome's GPU watchdog would kill it
                                               # ("GPU context lost")
if "--cpu" not in sys.argv:                   # the browser on the NVIDIA GPU (laptop with two GPUs)
    os.environ.update(__NV_PRIME_RENDER_OFFLOAD="1", __VK_LAYER_NV_optimus="NVIDIA_only", __GLX_VENDOR_LIBRARY_NAME="nvidia")
CPU_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files",
            "--js-flags=--max-old-space-size=6000"]

A = sys.argv[1:]


def opt(name, conv, default):
    if name in A:
        i = A.index(name)
        v = conv(A[i + 1])
        del A[i:i + 2]
        return v
    return default


PASSES, RQ, UNTIL = opt("--passes", int, None), opt("--rq", float, None), opt("--until", float, None)
RS, SLOTS = opt("--rs", float, 0.1), opt("--slots", int, 1)   # default ray step 0.1 (not the settings': AMR pages stay as made)
HOLD = opt("--hold", float, 2)           # movie frames per data state: the movie at HOLD x the camera path's fps (below 1:
HOLD = int(HOLD) if HOLD == int(HOLD) else HOLD   # a quick cut of the whole story, every 1/HOLD-th data state)
ONLY = opt("--only", lambda s: {int(x) for x in s.split(",")}, None)   # only these frames (stills for a review)
ESTIMATE = opt("--estimate", int, 0)     # N frames spread evenly over the movie, rendered for real (kept: the movie reuses them),
                                         # then the time of the whole movie projected from them (no video made)
BAND_MS = 300                            # each ray-marching draw is cut into bands of rows of about this many ms on the GPU, each
                                         # done before the next starts: no long piece of GPU work for the driver to kill
                                         # (Xid 109, CTX SWITCH TIMEOUT: 4K passes of the big files); after a lost context the
                                         # job is made again with bands 4x shorter
CPU = "--cpu" in A
if CPU:
    A.remove("--cpu")
COMPOSE_ONLY = "--compose-only" in A     # only frames whose panels are all in frame_cache (no browser at all: a machine without a GPU);
if COMPOSE_ONLY:                         # the jobs that need a render are left for a run on a GPU
    A.remove("--compose-only")
DUMP_LAYERS = "--dump-layers" in A       # write layer_values.json (every viewer's drawn layer values now) and stop
if DUMP_LAYERS:
    A.remove("--dump-layers")
LIVE = "--live" in A                     # one status screen (storyboard_progress.py); the per-job lines go to the log instead
if LIVE:
    A.remove("--live")
QN = next((a.lower() for a in A if a.lower() in QUALITY), "1440p")   # default: 1440p
A = [a for a in A if a.lower() not in QUALITY]
STORY_FILE = A[0] if A else "storyboard.json"
W, H = QUALITY[QN]
if PASSES is None:                                    # default: 4 passes; 4K (2160p): 8
    PASSES = 8 if H >= 2160 else 4
FRAME_DIR, VIDEO = (f"frames_story_{QN}", f"story_{QN}.mp4") if HOLD == 2 else (f"frames_story_{QN}_x{HOLD:g}", f"story_{QN}_x{HOLD:g}.mp4")
SP.configure(LIVE, FRAME_DIR[len("frames_story_"):], f"storyboard_{QN}.log" if HOLD == 2 else f"storyboard_{QN}_x{HOLD:g}.log")
SB = json.load(open(STORY_FILE))
SETTINGS = json.load(open(SB["settings"]))
PATH = json.load(open(SB["camera_path"]))
HOT = SB.get("hot_layers", {"min_log": 10.0, "brightness": 1.6, "opacity": 0.9})   # temperature layers at log T >= min_log
if HOT and not HOT.get("enabled", True):                                          # (the detonation wave): drawn brighter
    HOT = None                                                                    # and at least this opaque


ALLOW_MISSING = "--allow-missing" in sys.argv   # render now; files whose in-betweens are still being made are redone later


def retime(path):
    """The movie's timing from the camera path's one rate, "fps": the data's states per second (each original and its
    in-betweens; make_inbetween.py makes them from the same number). The movie runs at HOLD (--hold, default 2) times that, every
    data state held for exactly HOLD frames. The path's own frames per file (at its movie_fps) give each file's number of data states, as in
    make_inbetween.py; the in-betweens on disk must be that many, or nothing is rendered (which files, and how far off).
    A file with no in-betweens at all (past make_inbetween.py's T_MAX) keeps its time in the path."""
    r = path["movie_fps"] / path["fps"]                     # the path's movie frames per data state
    sets = {}
    for p in glob.glob(os.path.join(IB_DIR, "*_ib*of*_cellcenter.html")):
        m = re.fullmatch(r"(.+)_ib(\d+)of(\d+)_cellcenter\.html", os.path.basename(p))
        if m:
            sets.setdefault(m.group(1), {}).setdefault(int(m.group(3)), set()).add(int(m.group(2)))
    have = {nm: next((n for n, ks in sorted(v.items(), reverse=True) if ks == set(range(1, n + 1))), 0) for nm, v in sets.items()}
    last = max((k for k, nm in enumerate(path["frames"]) if have.get(nm)), default=-1)
    fr, bad, cum = {}, [], [0.0]
    for k, (nm, F) in enumerate(path["frames"].items()):
        want = max(0, math.ceil(F / r) - 1) if F else 0
        if F and (have.get(nm, 0) or (k < last and want)):
            if have.get(nm, 0) != want:
                bad.append(f"{nm[-6:]}: {have.get(nm, 0)} in-betweens, {want} for {path['fps']} data states per second")
            n_st = (want if ALLOW_MISSING else have.get(nm, 0)) + 1   # this file's data states (--allow-missing: as wanted)
            fr[nm] = HOLD * n_st
        else:
            n_st = F * path["fps"] / path["movie_fps"]       # (no in-betweens: its time, in data states)
            fr[nm] = max(1, round(F * HOLD * path["fps"] / path["movie_fps"])) if F else 0
        if not isinstance(HOLD, int):                       # a fraction: the frames spread evenly over the whole story
            a_ = round(cum[0] * HOLD)                       # (every 1/HOLD-th data state; a file may get none)
            cum[0] += n_st if F else 0
            fr[nm] = round(cum[0] * HOLD) - a_
    if bad and ALLOW_MISSING:
        SP.say(f"--allow-missing: {len(bad)} files lack their in-betweens ({'; '.join(bad[:4])}): their frames show the original "
              "until the in-betweens are made; a re-run then redoes just those frames", note=True)
    elif bad:
        sys.exit(f"the in-betweens do not match the camera path's fps = {path['fps']} ({len(bad)} files), e.g. "
                 + "; ".join(bad[:4]) + ". Set the camera path's fps to the rate they were made at, or remake them "
                 "(make_inbetween.py reads the same fps).")
    return dict(path, movie_fps=HOLD * path["fps"], frames=fr)


PATH = retime(PATH)
FPS = PATH["movie_fps"]                  # HOLD x the camera path's fps
TPL = open(TEMPLATE, encoding="utf-8").read()


# ---------------------------------------------------------------- small helpers
def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def lerp(a, b, e):
    return a + (b - a) * e


def cam_mix(a, b, e):
    o = {k: lerp(a[k], b[k], e) for k in ("el", "ro", "f", "tx", "ty", "tz")}
    o["az"] = lerp(a["az"], b["az"] + 360 * round((a["az"] - b["az"]) / 360), e)
    o["d"] = float(np.exp(lerp(np.log(a["d"]), np.log(b["d"]), e)))
    return o


def basis(c):
    """the viewer's basis(): forward, right, up"""
    D = np.pi / 180
    y, p, r = c["az"] * D, c["el"] * D, c["ro"] * D
    fw = np.array([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)])
    rt = np.array([-fw[2], 0, fw[0]])
    rt /= np.linalg.norm(rt) or 1
    up = np.cross(rt, fw)
    return fw, rt * np.cos(r) + up * np.sin(r), up * np.cos(r) - rt * np.sin(r)


def sim_time(path):
    """the time in a viewer's head; original 000000: filetime.FIRST_FILE_TIME (as every script)"""
    return filetime.sim_time(path)


# ---------------------------------------------------------------- camera path (camera_editor.html, line for line)
def pchip(x, y, dfix):
    n, sgn = len(x), np.sign
    if n == 1:
        return lambda t: y[0]
    h = [x[k + 1] - x[k] for k in range(n - 1)]
    m = [(y[k + 1] - y[k]) / h[k] for k in range(n - 1)]

    def edge(h0, h1, m0, m1):
        v = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if sgn(v) != sgn(m0):
            v = 0
        elif sgn(m0) != sgn(m1) and abs(v) > 3 * abs(m0):
            v = 3 * m0
        return v
    d = [0.0] * n
    if n == 2:
        d[0] = d[1] = m[0]
    else:
        for k in range(1, n - 1):
            if sgn(m[k - 1]) != sgn(m[k]) or m[k - 1] == 0 or m[k] == 0:
                d[k] = 0
            else:
                w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / m[k - 1] + w2 / m[k])
        d[0], d[n - 1] = edge(h[0], h[1], m[0], m[1]), edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3])
    for k in range(n):
        if dfix[k] is not None:
            d[k] = dfix[k]

    def f(t):
        k = min(max(int(np.searchsorted(x, t, "right")) - 1, 0), n - 2)
        hh = h[k]
        s = (t - x[k]) / hh
        return (2 * s ** 3 - 3 * s ** 2 + 1) * y[k] + (s ** 3 - 2 * s ** 2 + s) * hh * d[k] + (-2 * s ** 3 + 3 * s ** 2) * y[k + 1] \
            + (s ** 3 - s ** 2) * hh * d[k + 1]
    return f


CH = ["az", "el", "ro", "ld", "f", "tx", "ty", "tz"]


def camera_curve(path):
    keys, fr, fps = path["keyframes"], path["frames"], path["movie_fps"]
    cum = [0]
    for k in keys[:-1]:
        cum.append(cum[-1] + fr[k["file"]])
    idx, ms = [], []
    for i in range(len(keys)):
        mt = cum[i] / fps
        if ms and mt <= ms[-1] + 1e-9:
            idx[-1] = i
            continue
        idx.append(i)
        ms.append(mt)
    X, Y, D, pa = [], {c: [] for c in CH}, {c: [] for c in CH}, [None]

    def put(mt, v, sl):
        if pa[0] is not None:
            v["az"] += 360 * np.floor((pa[0] - v["az"]) / 360 + 0.5)
        pa[0] = v["az"]
        X.append(mt)
        for c in CH:
            Y[c].append(v[c])
            D[c].append(sl[c] if sl else None)
    for n, i in enumerate(idx):
        k, c = keys[i], keys[i]["camera"]
        put(ms[n], dict(az=c["azimuth_deg"], el=c["elevation_deg"], ro=c["roll_deg"], ld=np.log(c["distance_km"]), f=c["fov_deg"],
                        tx=c["look_at_km"][0], ty=c["look_at_km"][1], tz=c["look_at_km"][2]), k.get("movie_slopes"))
        if "movie_points" in k and i + 1 < len(keys) and n + 1 < len(idx):
            for p in k["movie_points"]:
                mt = ms[n] + p[0]
                if ms[n] < mt < ms[n + 1]:
                    put(mt, {c: p[1 + j] for j, c in enumerate(CH)}, {c: p[9 + j] for j, c in enumerate(CH)})
    fn = {c: pchip(X, Y[c], D[c]) for c in CH}

    def cam(mt):
        o = {c: float(fn[c](mt)) for c in CH}
        return dict(az=o["az"], el=o["el"], ro=o["ro"], d=float(np.exp(o["ld"])), f=o["f"], tx=o["tx"], ty=o["ty"], tz=o["tz"])
    return cam, dict(zip([k["file"] for k in keys], cum))


# ---------------------------------------------------------------- viewer data
def z64(a):
    b = np.ascontiguousarray(a, np.uint16).reshape(-1).view(np.uint8).reshape(-1, 2)
    return base64.b64encode(zlib.compress(np.concatenate([b[:, 0], b[:, 1]]).tobytes(), 6))


class Viewer:
    """one viewer HTML: its D text, the field code spans in it, its small metadata"""
    def __init__(self, path):
        self.h = open(path, "rb").read()
        h = self.h
        self.i0 = h.index(b"const D=") + 8
        self.i1 = h.index(b", DEF=", self.i0)
        self.name = h[h.index(b"<title>") + 7:h.index(" – ".encode())].decode()
        self.tstr = h[h.index(b"t = ") + 4:h.index(" s ·".encode())].decode()
        self.q = []
        for m in re.compile(rb'"q":\s*"').finditer(h, self.i0, self.i1):
            if self.q and m.start() < self.q[-1][1]:
                continue
            self.q.append((m.end(), h.index(b'"', m.end())))
        q = self.q
        self.D = json.loads(b"".join([h[self.i0:q[0][0]], h[q[0][1]:q[1][0]], h[q[1][1]:q[2][0]], h[q[2][1]:self.i1]]))
        self.nb = self.D["nb"]
        un = lambda s: zlib.decompress(base64.b64decode(s))
        self.blo = np.frombuffer(un(self.D["blo"]), np.float32).reshape(self.nb, 3).astype(np.float64)
        self.bdx = np.frombuffer(un(self.D["bdx"]), np.float32).astype(np.float64)

    def codes(self, k):
        r, n = zlib.decompress(base64.b64decode(self.h[self.q[k][0]:self.q[k][1]])), self.nb * 4096
        out = np.empty(n, "<u2")
        v = out.view(np.uint8).reshape(n, 2)
        v[:, 0], v[:, 1] = np.frombuffer(r, np.uint8, n), np.frombuffer(r, np.uint8, n, n)
        return out


FIELDS = ["temp", "dens", "lrat"]
LRAT_LAST_FILE = 165                   # later files: their lrat h5 never opened (lrat all 0)


def raw_fields(V, name):
    """the three fields as in the simulation output, encoded like V (temperature before the Gaussian): from the reduced
    files INPUT_DIR/<field>/<file>_<field>.h5 (re-encoded exactly as make_html.py), or from a RAW_DIR viewer if there"""
    rp = os.path.join(RAW_DIR, name + "_cellcenter.html")
    if os.path.exists(rp):
        R = Viewer(rp)
        assert R.nb == V.nb, f"{rp} does not match {name}"
        Q = [R.codes(k) for k in range(3)]
    else:
        import h5py
        Q = []
        for k, fld in enumerate(FIELDS):
            if fld == "lrat" and int(name[-6:]) > LRAT_LAST_FILE:
                Q.append(np.zeros(V.nb * 4096, np.uint16))
                continue
            hp = os.path.join(INPUT_DIR, fld, f"{name}_{fld}.h5")
            if not os.path.exists(hp):
                sys.exit(f"AMR view of {name}: {hp} is not there (and no {rp})")
            lo, hi = V.D["fields"][k]["lmin"], V.D["fields"][k]["lmax"]
            with h5py.File(hp, "r") as f:
                a0, a1 = f[fld].attrs["log10_min"], f[fld].attrs["log10_max"]
                q0 = f[fld][:].reshape(-1)
            assert len(q0) == V.nb * 4096, f"{hp}: {len(q0) // 4096} blocks, the viewer has {V.nb}"
            la = a0 + (q0.astype(np.float64) - 1) / 65534 * (a1 - a0)
            Q.append(np.where(q0 > 0, np.clip(1 + np.round((la - lo) / (hi - lo) * 65534), 1, 65535), 0).astype(np.uint16))
    for k in range(3):                                    # same data as the viewer, or the block order is wrong
        G = V.codes(k)
        if not G.any():
            continue                                      # (field emptied in the final viewer)
        close = np.mean(np.abs(Q[k].astype(np.int64) - G) < (655 if k == 0 else 2))   # temperature: Gaussian there
        assert close > (0.6 if k == 0 else 0.99), f"{name} {FIELDS[k]}: raw data do not match the viewer ({close:.0%} close)"
    return Q


def make_def(amr):
    """viewer settings for the AMR view: exactly the final viewers' (layers, colours, light, everything), only lrat shown
    as its layer (the final viewers draw it as strands)"""
    st, fields = SETTINGS, []
    for fo in st["fields"]:
        d = dict(vis=fo["visible"], cmap=fo["colormap"], vals=[float(np.log10(v)) for v in fo["layer_values"]],
                 th=fo.get("band_width_dex", 0.0), bp=fo.get("band_falloff", 0.0), op=fo["opacity"], ga=fo["gamma"], am=fo["ambient"],
                 sp=fo["specular"], eg=fo["edge_glow"], br=fo["brightness"], co=fo["contrast"], gm=fo["gamma_image"],
                 rng=fo["slider_ranges"], fade=fo.get("fade", "off"), fz=fo.get("fade_sharpness", 0))
        if fo["name"] == "lrat":                            # in the strands' colour (the viewer panel's lrat), not the field's
            d["color"] = st.get("lrat_strands", {}).get("color_high") or fo["color"]
        elif fo.get("custom_stops"):                        # a custom colormap: the page builds it (as the viewers do)
            d["stops"] = fo["custom_stops"]
        fields.append(d)
    c = st["camera"]
    return dict(fields=fields, slider_ranges=st["slider_ranges"],
                cbar=[[float(np.log10(fo["colorbar_min"])), float(np.log10(fo["colorbar_max"]))] for fo in st["fields"]],
                effects=st["effects"], render_scale=st.get("render_scale", 1), amr=amr,
                camera=dict(az=c["azimuth_deg"], el=c["elevation_deg"], ro=c["roll_deg"], d=c["distance_km"], f=c["fov_deg"],
                            tx=c["look_at_km"][0], ty=c["look_at_km"][1], tz=c["look_at_km"][2]))


WIRE = r"""<script>(()=>{const BLO=new Float32Array(Uint8Array.from(atob('__BLO__'),c=>c.charCodeAt(0)).buffer),
 BDX=new Float32Array(Uint8Array.from(atob('__BDX__'),c=>c.charCodeAt(0)).buffer);let PRG=null,VAO=null,BUF=null,N=0,NF=0,HK='',U={};
// AMR view: the edges of every block as lines, black; dimmed behind the first surface (the depth image of the viewer)
function build(){const h=AMRX.hide,v=[],fv=[];let m=1e30;for(const d of BDX)m=Math.min(m,d);
 const X0=[0,1,2].map(a=>{let q=1e30;for(let b=0;b<BDX.length;b++)q=Math.min(q,BLO[3*b+a]);return q}),SET=new Set(),
  idx=b=>{const s=16*BDX[b];return[0,1,2].map(a=>Math.round((BLO[3*b+a]-X0[a])/s))},kk=(L,q)=>L+','+q.join(',');
 let LM=0;for(let b=0;b<BDX.length;b++)LM=Math.max(LM,Math.round(Math.log2(BDX[b]/m)));
 // shell: level L's region = the space refined to L or finer (its blocks and every finer one, in L's block grid);
 // its outer surface = the faces of that region's grid cells whose neighbour is not in it: one see-through face per level
 for(let b=0;b<BDX.length;b++){const l=Math.round(Math.log2(BDX[b]/m)),I=idx(b);for(let L=l;L<=LM;L++)SET.add(kk(L,I.map(i=>Math.floor(i/2**(L-l)))))}
 const has=(L,q,ax,d)=>{const r=q.slice();r[ax]+=d;return SET.has(kk(L,r))};
 for(let b=0;b<BDX.length;b++){const lv=Math.round(Math.log2(BDX[b]/m));const x=BLO[3*b],y=BLO[3*b+1],z=BLO[3*b+2],s=16*BDX[b];
  if(h&&x>=h[0][0]&&y>=h[0][1]&&z>=h[0][2]&&x<h[1][0]&&y<h[1][1]&&z<h[1][2])continue;
  for(const [a,c] of [[[0,0,0],[1,0,0]],[[0,1,0],[1,1,0]],[[0,0,1],[1,0,1]],[[0,1,1],[1,1,1]],[[0,0,0],[0,1,0]],[[1,0,0],[1,1,0]],
   [[0,0,1],[0,1,1]],[[1,0,1],[1,1,1]],[[0,0,0],[0,0,1]],[[1,0,0],[1,0,1]],[[0,1,0],[0,1,1]],[[1,1,0],[1,1,1]]])
   v.push(x+a[0]*s,y+a[1]*s,z+a[2]*s,s,lv,x+c[0]*s,y+c[1]*s,z+c[2]*s,s,lv)}
 const q6=[[0,0],[1,0],[1,1],[0,0],[1,1],[0,1]];
 for(const key of SET){const P=key.split(',').map(Number),L=P[0],I=P.slice(1),s=16*m*2**L,o=[0,1,2].map(a=>X0[a]+I[a]*s);
  if(h&&o[0]>=h[0][0]&&o[1]>=h[0][1]&&o[2]>=h[0][2]&&o[0]<h[1][0]&&o[1]<h[1][1]&&o[2]<h[1][2])continue;
  for(let ax=0;ax<3;ax++)for(const e of [0,1]){if(has(L,I,ax,e?1:-1))continue;   // a face on level L's outer surface:
   for(const [u,w] of q6){const r=[0,0,0];r[ax]=e;r[(ax+1)%3]=u;r[(ax+2)%3]=w;fv.push(o[0]+r[0]*s,o[1]+r[1]*s,o[2]+r[2]*s,s,L+0.01*ax)}}}   // 2 triangles, shaded by direction
 N=v.length/5;NF=fv.length/5;gl.bindBuffer(gl.ARRAY_BUFFER,BUF);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(v.concat(fv)),gl.STATIC_DRAW);HK=JSON.stringify(h)}
function init(){const sh=(ty,src)=>{const x=gl.createShader(ty);gl.shaderSource(x,src);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw new Error('wire: '+gl.getShaderInfoLog(x));return x};
 PRG=gl.createProgram();gl.attachShader(PRG,sh(gl.VERTEX_SHADER,`#version 300 es
in vec4 p;in float lv;uniform mat4 M;uniform vec3 E;uniform float PX,F0,F1;uniform vec3 LC[6];uniform float LA[6],SF;out float dist,fz;out vec3 c;
 void main(){gl_Position=M*vec4(p.xyz,1.);dist=length(p.xyz-E);int L=min(int(lv+.5),5);
 fz=mix(1.,smoothstep(F0,F1,p.w*PX/max(dist,1e-3)),SF)*LA[L];c=LC[L]*(1.-10.*(lv-float(L)));}   // blocks under ~8 px on screen fade out: no black mesh where they are dense`));
 gl.attachShader(PRG,sh(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;uniform highp sampler2D DPT;uniform vec2 RS;uniform float al,beh;in float dist,fz;in vec3 c;out vec4 o;
void main(){float d=texture(DPT,gl_FragCoord.xy/RS).r;o=vec4(c,al*fz*((d>0.&&dist>d)?beh:1.));}`));gl.linkProgram(PRG);
 VAO=gl.createVertexArray();gl.bindVertexArray(VAO);BUF=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,BUF);const l=gl.getAttribLocation(PRG,'p');
 gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,4,gl.FLOAT,false,20,0);const l2=gl.getAttribLocation(PRG,'lv');gl.enableVertexAttribArray(l2);gl.vertexAttribPointer(l2,1,gl.FLOAT,false,20,16);gl.bindVertexArray(null);
 for(const n of ['M','E','DPT','RS','al','beh','PX','F0','F1','LC','LA','SF'])U[n]=gl.getUniformLocation(PRG,n)}
window.drawStrands=(W,H)=>{if(!AMRX.grid||!AMRX.wire_alpha)return;if(!PRG)init();if(JSON.stringify(AMRX.hide)!==HK)build();
 const B=basis(),eye=[cam.tx,cam.ty,cam.tz].map((v,i)=>v-B.fw[i]*cam.d);gl.useProgram(PRG);gl.bindVertexArray(VAO);
 gl.uniformMatrix4fv(U.M,false,mat(B,eye,W/H));gl.uniform3fv(U.E,eye);gl.uniform1i(U.DPT,21);gl.uniform2f(U.RS,W,H);
 gl.uniform1f(U.al,AMRX.wire_alpha);gl.uniform1f(U.beh,AMRX.wire_behind);gl.uniform1f(U.PX,H/2/Math.tan(cam.f*Math.PI/360));gl.uniform1f(U.F0,AMRX.wire_min_px[0]);gl.uniform1f(U.F1,AMRX.wire_min_px[1]);
 gl.uniform3fv(U.LC,new Float32Array([0,1,2,3,4,5].flatMap(i=>hex2(AMRX.wire_colors[Math.min(i,AMRX.wire_colors.length-1)]))));
 const la=k=>new Float32Array([0,1,2,3,4,5].map(i=>{const a=AMRX[k]||[1];return a[Math.min(i,a.length-1)]}));
 gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
 const md=AMRX.wire_mode||'edges';      // every block's edges, and: shell: each level's outer surface as see-through faces
 if(md=='shell'&&AMRX.wire_face_alpha){gl.uniform1f(U.al,1.);gl.uniform1f(U.SF,1.);gl.uniform1fv(U.LA,la('wire_face_alpha'));gl.drawArrays(gl.TRIANGLES,N,NF)}   // (faces: faded with distance as the edges are)
 gl.uniform1f(U.al,AMRX.wire_alpha);gl.uniform1f(U.SF,1.);gl.uniform1fv(U.LA,la('wire_level_alpha'));gl.drawArrays(gl.LINES,0,N);
 gl.disable(gl.BLEND);gl.bindVertexArray(null)};})();</script></body>"""
HOOK = ("gl.uniform1i(gl.getUniformLocation(PB,'HDR'),EF.hdr?1:0);gl.drawArrays(gl.TRIANGLES,0,3);",
        "gl.uniform1i(gl.getUniformLocation(PB,'HDR'),EF.hdr?1:0);gl.drawArrays(gl.TRIANGLES,0,3);if(window.drawStrands)drawStrands(W2,H2);")


def amr_lrat(V, Q, name):
    """the AMR page's lrat cells under the viewers' lrat rule (settings.json lrat_rule), exactly final.suppress_lrat: seeds =
    lrat cells above final.LRAT_MIN whose ORIGINAL temperature is below seed_T (the reduced temperature file, as the final
    viewers' mc minima were made from; else the raw viewer's temperature); every lrat cell within radius_cells (of the seed's
    own cell size) of a seed set to no value. The viewers hide the same lrat live. Returns (codes, cells hidden)"""
    import final
    final.set_lrat_rule(SETTINGS)
    if not Q[2].any():
        return Q[2], 0
    hp = os.path.join(INPUT_DIR, "temp", f"{name}_temp.h5")
    f0, f2 = V.D["fields"][0], V.D["fields"][2]
    hot = final.reduced_hot(hp, V.nb) if os.path.exists(hp) else final.temp_hot(Q[0], f0["lmin"], f0["lmax"])
    return final.lrat_with_rule(Q[2], f2["lmin"], f2["lmax"], hot, V.blo, V.bdx)


def amr_shade(page):
    """the AMR page's marcher with the viewers' depth rules for lrat (settings.json lrat_strands): the lrat layer is seen as
    the strands are, by behind_shell behind the first opaque shell (the viewers' depth image: thin layers and bands at least
    10% opaque, lrat itself not counted) and, with plume_occlusion, by the transmittance of the material more than own_depth
    km in front of it (the viewers' plume record RZ, kept here without lrat: RZ2; between its last level and the point
    reached so far, linear to the transmittance there). That factor takes the place of the material in front (as for the
    strands: drawn over it); lrat in front of lrat, and what lrat hides behind it, as before"""
    LS = SETTINGS.get("lrat_strands", {})
    k = dict(beh=float(LS.get("behind_shell", 0.3)), od=float(LS.get("own_depth", 30)), po=float(LS.get("plume_occlusion", 0)))
    sub = [("const int MC=16;float CT[MC],CW[MC];vec3 CR[MC];bool CS[MC];int NC=0;",
            "const int MC=16;float CT[MC],CW[MC];vec3 CR[MC];bool CS[MC],CL[MC];int NC=0;bool PL=false;"),
           ("vec4 RZ=vec4(1e30);",
            "vec4 RZ=vec4(1e30);\n"
            f"const float LBEH={k['beh']!r},LOD={k['od']!r},LPO={k['po']!r};float D2=-1.,A2=0.,TN=0.,AL=0.;vec4 RZ2=vec4(1e30);\n"
            "float tr2(float z){float zs[5]=float[5](0.,RZ2.x,RZ2.y,RZ2.z,RZ2.w),ts[5]=float[5](1.,.75,.5,.25,.01);\n"
            " for(int i=1;i<5;i++){if(zs[i]>1e29)return z>=TN?1.-A2:mix(ts[i-1],1.-A2,clamp((z-zs[i-1])/max(TN-zs[i-1],1e-6),0.,1.));\n"
            "  if(z<zs[i])return mix(ts[i-1],ts[i],(z-zs[i-1])/max(zs[i]-zs[i-1],1e-6));}return ts[4];}\n"
            "float lratK(float t){return((D2>=0.&&t>D2)?LBEH:1.)*mix(1.,tr2(max(t-LOD,0.)),LPO);}"),
           ("float t=CT[i],w=CW[i];vec3 r=CR[i];bool s=CS[i];int j=i-1;",
            "float t=CT[i],w=CW[i];vec3 r=CR[i];bool s=CS[i],l=CL[i];int j=i-1;"),
           ("CS[j+1]=CS[j];j--;}CT[j+1]=t;CW[j+1]=w;CR[j+1]=r;CS[j+1]=s;}",
            "CS[j+1]=CS[j];CL[j+1]=CL[j];j--;}CT[j+1]=t;CW[j+1]=w;CR[j+1]=r;CS[j+1]=s;CL[j+1]=l;}"),
           ("if(DEP<0.&&CS[i]&&CW[i]>=.1)DEP=CT[i];C+=(1.-A)*CW[i]*CR[i];A+=(1.-A)*CW[i];",
            "if(CL[i]){float k=lratK(CT[i]),wv=k*(1.-AL)*CW[i];if(DEP<0.&&wv>=.1)DEP=CT[i];C+=wv*CR[i];AL+=wv;A+=(1.-A)*k*CW[i];}else{\n"
            "  if(D2<0.&&CS[i]&&CW[i]>=.1)D2=CT[i];A2+=(1.-A2)*CW[i];TN=CT[i];\n"
            "  if(RZ2.x>1e29&&A2>=.25)RZ2.x=CT[i];if(RZ2.y>1e29&&A2>=.5)RZ2.y=CT[i];if(RZ2.z>1e29&&A2>=.75)RZ2.z=CT[i];if(RZ2.w>1e29&&A2>=.99)RZ2.w=CT[i];\n"
            "  if(DEP<0.&&CS[i]&&CW[i]>=.1)DEP=CT[i];C+=(1.-A)*CW[i]*CR[i];A+=(1.-A)*CW[i];}"),
           ("CT[NC]=t;CR[NC]=rgb;CW[NC]=a;CS[NC]=s;NC++;}", "CT[NC]=t;CR[NC]=rgb;CW[NC]=a;CS[NC]=s;CL[NC]=PL;NC++;}"),
           ("push(tc,mix(shade(LC[K],n,v,f),GCOL,gridK(ro+rd*tc,tc,n)),al,true);",
            "PL=f==2;push(tc,mix(shade(LC[K],n,v,f),GCOL,gridK(ro+rd*tc,tc,n)),al,true);PL=false;"),
           ("push(tm,mix(shade(f==2?LC[K]:colAt(f,xm),n,v,f),GCOL,gridK(ro+rd*tm,tm,n)),a,true);",
            "PL=f==2;push(tm,mix(shade(f==2?LC[K]:colAt(f,xm),n,v,f),GCOL,gridK(ro+rd*tm,tm,n)),a,true);PL=false;")]
    for a, b in sub:
        assert page.count(a) == 1, f"{TEMPLATE}: the marcher line for the AMR view's lrat depth rules is not there: {a[:60]}"
        page = page.replace(a, b)
    return page


AMR_CACHE = {}


def amr_out(name):
    """the path of an original's AMR page (made or not)"""
    return os.path.join(AMR_DIR, f"amr_{name}.{amr_sig(name)[:12]}.html")


def amr(name, data=True):
    """the AMR view of an original: (page path, Viewer, raw fields); the page is written once"""
    out = amr_out(name)
    if name in AMR_CACHE and AMR_CACHE[name][0] == out:
        return AMR_CACHE[name]
    if not data and os.path.exists(out):
        return out, None, None
    V = Viewer(os.path.join(HTML_DIR, name + "_cellcenter.html"))
    Q = raw_fields(V, name)
    Q[2] = amr_lrat(V, Q, name)[0]                        # the viewers' lrat rule (the depth rules: amr_shade)
    os.makedirs(AMR_DIR, exist_ok=True)
    if not os.path.exists(out):
        I = SB["intro"]
        assert TPL.count(HOOK[0]) == 1, f"{TEMPLATE}: the hook for the block edges is not there"
        b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, np.float32).tobytes()).decode()
        page = amr_shade(TPL).replace(HOOK[0], HOOK[1]).replace("</body>", WIRE.replace("__BLO__", b64(V.blo)).replace("__BDX__", b64(V.bdx)))
        pre, post = page.replace("__DEF__", json.dumps(make_def(dict(exact=True, grid=False, grid_px=I["grid_px"], grid_alpha=I["block_line_alpha"],
                                                                     cell_alpha=I["cell_line_alpha"], grid_color=I["grid_color"],
                                                                     wire_alpha=I["wire_alpha"], wire_behind=I["wire_behind"],
                                                                     wire_colors=I["wire_colors"], wire_min_px=I["wire_min_px"],
                                                                     wire_level_alpha=I.get("wire_level_alpha", [1.0, 1.0, 1.0]),
                                                                     wire_face_alpha=I.get("wire_face_alpha", [0.10, 0.05, 0.025]),
                                                                     wire_mode=I.get("wire_mode", "edges"))))) \
            .replace("__NAME__", name + " AMR").replace("__TIME__", V.tstr).split("__DATA__")
        h, q = V.h, V.q
        part = f"{out}.{os.getpid()}.part"
        with open(part, "wb") as f:
            for x in (pre.encode(), h[V.i0:q[0][0]], z64(Q[0]), h[q[0][1]:q[1][0]], z64(Q[1]), h[q[1][1]:q[2][0]], z64(Q[2]),
                      h[q[2][1]:V.i1], post.encode()):
                f.write(x)
        os.replace(part, out)
        for old in glob.glob(os.path.join(AMR_DIR, f"amr_{name}.*.html")):   # older versions of this file's page
            if old != out:
                os.remove(old)
    AMR_CACHE.clear()                                     # one file's data in memory at a time
    AMR_CACHE[name] = (out, V, Q)
    return AMR_CACHE[name]


# ---------------------------------------------------------------- the viewer's colormaps (colorbars)
CMAPS = json.loads(re.sub(r"(\w+):\[", r'"\1":[', TPL[TPL.index("const CM={") + 9:TPL.index("};", TPL.index("const CM={")) + 1]))
CML = {n: s_ for g in json.JSONDecoder().raw_decode(TPL, TPL.index("const CMLIB=") + len("const CMLIB="))[0].values() for n, s_ in g.items()}   # the 256-colour maps, by name


# ---------------------------------------------------------------- timeline
def burn_radius(names, T_min):
    """for each file: how far from the centre the burning region (temperature >= T_min) reaches, km (the hot blocks of its
    final viewer, their far corners); kept in burn_extent.json (by file, size, time, threshold): read once per file"""
    cp, out = "burn_extent.json", {}
    with open(cp + ".lock", "w") as lk:                   # one rank works them out, the others wait and read
        fcntl.flock(lk, fcntl.LOCK_EX)
        C = json.load(open(cp)) if os.path.exists(cp) else {}
        for nm in names:
            h = os.path.join(HTML_DIR, nm + "_cellcenter.html")
            if not os.path.exists(h):
                continue
            k = json.dumps([_sig(h), T_min])
            if C.get(nm, {}).get("k") != k:
                V = Viewer(h)
                f0 = V.D["fields"][0]
                q = V.codes(0).reshape(V.nb, 4096)
                thr = 1 + (np.log10(T_min) - f0["lmin"]) / (f0["lmax"] - f0["lmin"]) * 65534
                hot = (q >= thr).any(1)
                side = 16 * V.bdx[hot]
                cen = V.blo[hot] + side[:, None] / 2
                r = float((np.linalg.norm(cen, axis=1) + side * np.sqrt(3) / 2).max()) if hot.any() else 0.0
                C[nm] = dict(k=k, r=r)
                json.dump(C, open(cp + ".part", "w"))     # kept after every file (an interrupted run loses nothing)
                os.replace(cp + ".part", cp)
                del V, q
            out[nm] = C[nm]["r"]
    return out


def timeline():
    """every frame of the video: what is on it"""
    CURVE, START = camera_curve(PATH)
    keys, frames = PATH["keyframes"], PATH["frames"]
    names = [k["file"] for k in keys]
    DT, DF, LF = SB["detonations"], SB["density_fade"], SB["lrat_fade"]
    num = lambda nm: int(nm[-6:])
    base_fz = SETTINGS["fields"][1].get("fade_sharpness", 0)
    base_sb = SETTINGS.get("lrat_strands", {}).get("brightness", 0.2)
    out = []

    # the movie: every original and its in-betweens over their frames
    IBS = {}                                              # in-betweens of each original (one listing, not one search per file)
    for p in glob.glob(os.path.join(IB_DIR, "*_ib*of*_cellcenter.html")):
        IBS.setdefault(os.path.basename(p).split("_ib")[0], []).append(p)
    # holds (storyboard "holds"): the data state on screen at sim_t (the last file at or before sim_t) stays on screen for
    # the frames of its file in the camera path; the camera moves on, frame by frame. No holds: nothing changes.
    def hold_state(sim_t):
        best = None
        for nm in names:
            h = os.path.join(HTML_DIR, nm + "_cellcenter.html")
            if not os.path.exists(h):
                continue
            if filetime.sim_time(h) <= sim_t + 1e-9:
                best = nm
            else:
                break
        return best
    seq = []
    for nm in names:
        F = frames[nm]
        h = os.path.join(HTML_DIR, nm + "_cellcenter.html")
        if not F or not os.path.exists(h):
            continue
        ib = {}
        for p in IBS.get(nm, []):
            m = re.fullmatch(re.escape(nm) + r"_ib(\d+)of(\d+)_cellcenter\.html", os.path.basename(p))
            if m and int(m.group(1)) > 0:
                ib.setdefault(int(m.group(2)), {})[int(m.group(1))] = p
        ib = next(([v[k] for k in range(1, n_ + 1)] for n_, v in sorted(ib.items(), reverse=True) if set(v) == set(range(1, n_ + 1))), [])
        bb = [round(k * F / (len(ib) + 1)) for k in range(len(ib) + 2)]
        for k, v in enumerate([h] + ib):
            for j in range(bb[k], bb[k + 1]):
                seq.append((v, nm, START[nm] + bb[k], START[nm] + j))
    # holds (storyboard "holds"): extra frames inserted at sim_t, inside the file hn that is on screen then (its frames
    # keep their own timing). The data on those frames is the state on screen just before sim_t; the camera is the
    # fly-through in PATH["hold_camera"]. The held file's own camera is at rest: the start of the file before the hold,
    # and the start of the next file after it.
    HOLD_CAM = PATH.get("hold_camera", {}).get("samples") if SB.get("holds") else None
    HOLD_AT = {}
    if SB.get("holds") and not HOLD_CAM:
        SP.say("storyboard holds: skipped (the camera path has no hold_camera fly-through)", note=True)
    for x in (SB.get("holds", []) if HOLD_CAM else []):
        st = float(x["sim_t"]); hn = hold_state(st)
        if hn is None or HOLD_AT:
            continue
        nx = names[names.index(hn) + 1]
        I = [i for i, s_ in enumerate(seq) if s_[1] == hn]
        s0 = sim_time(os.path.join(HTML_DIR, hn + "_cellcenter.html")); s1 = sim_time(os.path.join(HTML_DIR, nx + "_cellcenter.html"))
        jh = min(max(round(len(I) * min(max((st - s0) / (s1 - s0), 0.0), 1.0)), 1), len(I) - 1)
        n_hold = len(HOLD_CAM) - 1
        pos = I[jh]
        seq[pos:pos] = [(seq[I[jh - 1]][0], hn, None, k) for k in range(n_hold)]
        HOLD_AT = dict(file=hn, nxt=nx, start=pos, end=pos + n_hold, frames=n_hold)
    at = lambda k: next((i for i, s in enumerate(seq) if num(s[1]) >= k), None)   # first frame of file k (or later)
    f_in, f_full = at(DT["amr_in_file"]), at(DT["amr_in_full_file"])          # AMR view slides in over these files
    f_out, f_gone = at(DT["amr_out_file"]), at(DT["amr_out_gone_file"])       # ... and out over these
    f_end = at(DT["zoom_out_end_file"])
    f_ls, f_le = at(LF["start_file"]), at(LF["end_file"])
    CC = SB.get("camera_center", {})                       # the camera turns to look at the centre and backs off to keep
    if CC.get("enabled", True) and CC:                     # the whole burning region in view, then back to the path
        f_c0, f_c1, f_c2, f_c3 = (at(CC[k]) for k in ("start_file", "in_file", "hold_end_file", "out_end_file"))
        cn = [nm for nm in names if CC["start_file"] <= num(nm) <= CC["out_end_file"] + 1]
        RB = burn_radius(cn, CC.get("burn_T", 1e9))
        RBn = {num(k): v for k, v in RB.items()}
    else:
        f_c0 = None
    f_ds, f_de = (at(DF["start_file"]), at(DF["end_file"])) if "start_file" in DF else (None, None)
    f_db, f_dbe = (at(DF["back_start_file"]), at(DF["back_end_file"])) if "back_start_file" in DF else (None, None)
    for i, (html, nm, m0, m) in enumerate(seq):
        if m0 is None:                                   # a hold frame: the fly-through, sample m + 1
            s_ = HOLD_CAM[m + 1]
            c = dict(az=s_[0], el=s_[1], ro=s_[2], d=s_[3], f=s_[4], tx=s_[5], ty=s_[6], tz=s_[7])
        elif HOLD_AT and nm == HOLD_AT["file"]:
            c = CURVE((START[HOLD_AT["nxt"]] if i >= HOLD_AT["end"] else START[nm]) / FPS)
        else:
            c = CURVE(m0 / FPS)
        if f_c0 is not None and i >= f_c0 and (f_c3 is None or i < f_c3):
            k0 = num(nm)
            ks = sorted(RBn)
            k1 = next((k for k in ks if k > k0), k0)
            fr = (m - m0 + (m0 - START[nm])) / max(frames[nm], 1)   # how far into this file (in-betweens included)
            rb = lerp(RBn.get(k0, 0.0), RBn.get(k1, RBn.get(k0, 0.0)), min(max(fr, 0), 1))
            ct = dict(c, tx=CC.get("look_at", [0, 0, 0])[0], ty=CC.get("look_at", [0, 0, 0])[1], tz=CC.get("look_at", [0, 0, 0])[2],
                      d=max(CC.get("margin", 1.15) * rb / np.sin(np.radians(c["f"] / 2)), 1.0))
            if i < f_c1:
                wc = ease((i - f_c0) / max(f_c1 - f_c0, 1))
            elif f_c2 is not None and i >= f_c2:
                wc = 1 - ease((i - f_c2) / max((f_c3 or f_c2 + 1) - f_c2, 1))
            else:
                wc = 1.0
            c = cam_mix(c, ct, wc)
        split = 0.0
        if f_in is not None and i >= f_in and (f_gone is None or i < f_gone):
            split = ease((i - f_in) / max((f_full or f_in + 1) - f_in, 1))
            if f_out is not None and i >= f_out:
                split = min(split, 1 - ease((i - f_out) / max((f_gone or f_out + 1) - f_out, 1)))
            grid = DT["amr_grid"]
        fz = DF["max"] if DF.get("enabled", True) else base_fz
        if "start_file" in DF and f_ds is not None:       # density fade: up from the settings' value to max over these files
            fz = lerp(base_fz, DF["max"], ease((i - f_ds) / max((f_de or f_ds + 1) - f_ds, 1))) if i >= f_ds else base_fz
            if f_db is not None and i >= f_db:            # ... and back down to it over back_start_file -> back_end_file
                fz = lerp(DF["max"], base_fz, ease((i - f_db) / max((f_dbe or f_db + 1) - f_db, 1)))
        if DF.get("enabled", True) and f_out is not None and i >= f_out:
            fz = lerp(DF["max"], base_fz, ease((i - f_out) / max((f_end or f_out + DF["back_s"] * FPS) - f_out, 1)))
        sb = base_sb
        if f_ls is not None and i >= f_ls:               # lrat fades from the first frame of start_file to that of end_file
            sb = base_sb * (1 - ease((i - f_ls) / max((f_le or f_ls + 1) - f_ls, 1)))
        L = dict(html=html, cam=c, fz=fz, sb=sb, x=0.0, w=W - W / 2 * split)
        R = dict(src=nm, cam=c, fz=fz, grid=grid, hide=None, lrat=sb > 0.5 * base_sb, x=W - W / 2 * split, w=W / 2) if split > 0 else None
        if split > 0 and f_in is not None and i >= f_in:  # detonations: two squares, black between them; the render shrinks
            gp, x0_ = DT.get("panel_gap", 0.02) * W, DT.get("panel_left", 0.2) * H   # into the left one, the
            sq = min(DT.get("panel_size", 0.78) * H, (W - 2 * x0_ - gp) / 2)  # AMR view slides into the right one; the pair in
            xl_, yq = (W - 2 * sq - gp) / 2, (H - sq) / 2  # the middle of the frame, clear of the colorbars (panel_left)
            xr_ = xl_ + sq + gp
            L.update(x=lerp(0.0, xl_, split), y=lerp(0.0, yq, split), w=lerp(W, sq, split), h=lerp(H, sq, split))
            R.update(x=lerp(W, xr_, split), y=yq, w=sq, h=sq)
        out.append(dict(L=L, R=R, B=None, t=None))
    if UNTIL:
        out = out[:round(UNTIL * FPS)]
    return out


# ---------------------------------------------------------------- rendering
# Work the viewer does that makes no difference to the picture, left out on the movie's pages (tested: the same pixels on
# the GPU, file 5 and file 230; the html files are not changed: the shader text is changed as the page hands it to the GPU):
#   A  density is drawn flat, yet the slope of the data (6 extra trilinear samples) was worked out at every ray step for it
#   B  thin layers looked for at every step, also inside blocks whose values hold none: now once per block
#   C  a step's lone density sample added at once instead of through the sort buffer
FIX_A = "if(!got){G=gradAll(p);got=true;}"
FIX_SH = "void shells(vec3 s0,float t0,vec3 s1,float t1,vec3 ro,vec3 rd){\n"
FIX_SK = "bool skip(vec3 mn,vec3 mx){"
FIX_LOOP = ("if(skip(texelFetch(INFO,q+ivec2(1,0),0).xyz,texelFetch(INFO,q+ivec2(2,0),0).xyz)){if(hp)step2(pv,tp,s,t,p,ro,rd,false);"
            "pv=s;tp=t;hp=true;t=tb;continue;}\n    if(hp)step2(pv,tp,s,t,p,ro,rd,true);pv=s;tp=t;hp=true;")
SHADER_FIX = [
    (FIX_A, "if(f==1){vec3 c_=shade(colAt(f,x),v,v,f);if(NC==0&&a>1e-5){C+=(1.-A)*a*c_;A+=(1.-A)*a;}else push(t,c_,a,false);continue;}" + FIX_A),
    (FIX_SH, "bool SHB=true;\n" + FIX_SH + " if(!SHB)return;\n"),
    (FIX_SK, "bool shIn(vec3 mn,vec3 mx){for(int f=0;f<3;f++){if(mode[f]!=1||BW[f]>0.)continue;for(int k=0;k<15;k++){"
             "if(k>=nl[f])break;float L=LY[f*15+k].x;if(L>=mn[f]-1e-6&&L<=mx[f]+1e-6)return true;}}return false;}\n" + FIX_SK),
    (FIX_LOOP, "vec3 bm=texelFetch(INFO,q+ivec2(1,0),0).xyz,bM=texelFetch(INFO,q+ivec2(2,0),0).xyz;SHB=true;\n"
               "    if(skip(bm,bM)){if(hp)step2(pv,tp,s,t,p,ro,rd,false);pv=s;tp=t;hp=true;t=tb;continue;}\n"
               "    if(hp)step2(pv,tp,s,t,p,ro,rd,true);SHB=shIn(bm,bM);pv=s;tp=t;hp=true;")]
# Bands: the ray-marching draw (program PR) cut into bands of rows, each waited for (a 1-pixel read) before the next. The
# first pass at a size: bands of 1/32 of the height, their times learnt row by row; later passes (the next passes of the
# frame, the next frames of the page: nearly the same picture) cut by those times into bands of about BAND_MS each.
# The same pixels: every pixel is computed as before, only in pieces.
PAGE_JS = """(() => { const FIX = __FIX__; window.__fixed = false;
  const ss = WebGL2RenderingContext.prototype.shaderSource;
  WebGL2RenderingContext.prototype.shaderSource = function (sh, src) {
    if (src.includes('void fade(') && FIX.every(([a, b]) => src.includes(a))) {
      for (const [a, b] of FIX) src = src.split(a).join(b);
      window.__fixed = true; }
    return ss.call(this, sh, src); };
  window.__bandMs = __BANDMS__; window.__bands = 0; window.__bandMax = 0;
  const B = {h: -1, cost: null}, px = new Float32Array(4), da = WebGL2RenderingContext.prototype.drawArrays;
  WebGL2RenderingContext.prototype.drawArrays = function (mode, first, count) {
    if (typeof PR === 'undefined' || this.getParameter(this.CURRENT_PROGRAM) !== PR) return da.call(this, mode, first, count);
    const vp = this.getParameter(this.VIEWPORT), H = vp[3], was = this.isEnabled(this.SCISSOR_TEST), cost = new Float32Array(H);
    if (B.h !== H) { B.h = H; B.cost = null; }
    this.enable(this.SCISSOR_TEST);
    for (let y = 0; y < H;) {
      let rows = 0;
      if (!B.cost) rows = Math.max(16, Math.round(H / 32));
      else for (let s = 0; y + rows < H && (rows < 1 || s + B.cost[y + rows] <= window.__bandMs); rows++) s += B.cost[y + rows];
      rows = Math.max(1, Math.min(rows, H - y));
      this.scissor(vp[0], vp[1] + y, vp[2], rows);
      const t = performance.now();
      da.call(this, mode, first, count);
      this.readPixels(vp[0], vp[1] + y, 1, 1, this.RGBA, this.FLOAT, px);      // waits until this band is done
      const ms = performance.now() - t;
      for (let k = 0; k < rows; k++) cost[y + k] = ms / rows;
      window.__bands++; window.__bandMax = Math.max(window.__bandMax, ms); y += rows; }
    B.cost = cost;
    if (!was) this.disable(this.SCISSOR_TEST); }; })();"""


def open_page(browser, path, tries=0, html=None):
    pg = browser.new_page()
    pg.set_viewport_size({"width": 64, "height": 64})
    pg.add_init_script(PAGE_JS.replace("__FIX__", json.dumps(SHADER_FIX)).replace("__BANDMS__", str(BAND_MS / 4 ** tries)))
    pg.goto("file://" + os.path.abspath(path), timeout=0)
    pg.wait_for_function("(() => { try { return typeof acc !== 'undefined' && (!document.getElementById('load') || "
                         "document.getElementById('load').textContent.includes('failed')); } catch (e) { return false; } })()",
                         timeout=0, polling="raf")       # checked at every frame the page draws; a crash ends it at once
    if pg.evaluate("!!document.getElementById('load')"):
        why = pg.evaluate("(() => { const e = document.getElementById('log'); return e ? e.textContent : ''; })()") or ""
        ls_ = [l for l in why.strip().splitlines() if l.strip()]
        err = [l for l in ls_ if re.search(r"Error|WebGL|failed|needs", l) and not l.strip().startswith("at ")]   # the message itself
        raise RuntimeError(f"{path}: loading failed: {' | '.join((err[-1:] if err else []) + ls_[-3:])[-500:]}")
    pg.evaluate(f"""() => {{ NACC = {PASSES}; EF.blue_noise = false; {f'RQ = {RQ};' if RQ else ''} {f'RS = {RS};' if RS else ''} hideUI();
        document.getElementById('hide').style.display = 'none'; onresize = null; dirty = false; acc = NACC; lastMove = 1e15; }}""")
    # the final pipeline (HDR etc.: settings.json). Nothing drawn until shot() asks: the viewer would otherwise draw a quick
    # preview at the frame's size once it is resized (its onresize, or the redraw still pending from loading) and then
    # start a full pass on its own 0.25 s later, both thrown away by the first pass; the canvas takes its size in that pass
    if HOT:                                               # the detonation layers: brighter and more opaque (storyboard
        pg.evaluate("""H => { const dc = drawCol, la = layerAlpha;           // "hot_layers"); only when this file's data
            const hot = (f, i) => f === 0 && F[0].vals[i] >= H.min_log - 1e-6 && (H.lmax ?? FR[0].lmax) >= H.min_log;   // reaches them
            drawCol = (f, i) => { const c = dc(f, i); return hot(f, i) ? c.map(x => x * H.brightness) : c; };
            layerAlpha = (f, i) => { const a = la(f, i); return hot(f, i) ? Math.min(1, Math.max(a, H.opacity)) : a; }; }""",
                    dict(HOT, lmax=(ib_have(html) or [[None, None]])[0][1] if html else None))   # (an in-between: its originals' top)
    ov = lay_get(html or path)
    if ov:                                                # layer_values.json: draw this file's layers at exactly these values
        pg.evaluate("""OV => { const s0 = sqz; const sv = f => F[f].vals.map(v => Math.round(v * 1e6) / 1e6);
            sqz = (f, v) => { const o = OV[['temp', 'dens'][f]]; if (o) { const i = sv(f).indexOf(Math.round(v * 1e6) / 1e6);
                if (i >= 0 && o[i] != null) return o[i]; } return s0(f, v); }; }""", ov)
    if not pg.evaluate("window.__fixed") and not getattr(open_page, "warned", False):
        open_page.warned = True
        SP.say(f"note: {os.path.basename(path)}: its shader is not the one expected: rendered without fixes A-C "
              f"(the same picture, slower)", note=True)
    pg.size = None
    return pg


def fit_cam(c, w, h=None):
    """a panel narrower (for its height) than the frame shows what the full frame would show from side to side (wider
    field of view: things smaller, the panel still filled)"""
    h = h or H
    if w / h >= W / H:
        return c
    return dict(c, f=float(2 * np.degrees(np.arctan(np.tan(np.radians(c["f"] / 2)) * W * h / (H * w)))))


ev = lambda v: max(2, int(round(v / 2)) * 2)


STRAND_WAIT_S = 120                                       # (shot: the longest wait for the strands' rule data)
SHOT_T = {}                                               # the last shot's parts: resize (to this panel's size), render


def shot(pg, st, amr_view):
    w, h = ev(st["w"]), ev(st.get("h", H))
    t_ = time.time()
    if pg.size != (w, h):
        pg.set_viewport_size({"width": w, "height": h})
        pg.size = (w, h)
        pg.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")   # (its resize handled first)
    SHOT_T["resize"] = time.time() - t_
    c = fit_cam(st["cam"], w, h)
    js = f"""() => {{ cam = {{az: {c['az']}, el: {c['el']}, ro: {c['ro']}, d: {c['d']}, f: {c['f']}, tx: {c['tx']}, ty: {c['ty']}, tz: {c['tz']}}};
        camUI(); """
    if amr_view:
        js += f"AMRX.grid = {str(st['grid']).lower()}; AMRX.hide = {json.dumps(st['hide'])}; F[2].vis = {str(st['lrat']).lower()}; F[1].fz = {st['fz']}; "
    else:
        js += f"""F[1].fz = {st['fz']}; const e = document.getElementById('s_br');
            if (e) {{ e.value = {max(st['sb'], 0.02)}; e.dispatchEvent(new Event('input'));
                     const o = document.getElementById('s_on'); o.checked = {str(st['sb'] > 0.021).lower()}; o.dispatchEvent(new Event('input')); }} """
    js += "if (typeof buildBars === 'function') buildBars(); "     # the colorbar redrawn with this frame's fade
    pg.evaluate(js + "dirty = false; acc = 0; lastMove = -1e9; }")   # straight to the full-quality passes: no quick preview,
                                                                       # no 0.25 s pause (the viewer waits for a still mouse)
    pg.wait_for_function("gl.isContextLost() || (!dirty && acc >= NACC && !pend)", timeout=0, polling="raf")
    if not amr_view and st["sb"] > 0.021:                 # strands shown: their rule data is decoded asynchronously, started by
        t_ = time.time()                                  # the first pass; a fast shot can end before it (no strands at all)
        while pg.evaluate("typeof strandRule === 'function' && strandRule() === null && !gl.isContextLost()"):
            if time.time() - t_ > STRAND_WAIT_S:
                raise RuntimeError(f"strands not applied after {STRAND_WAIT_S} s (their rule data: seed T and radius in the panel?)")
            pg.evaluate("() => new Promise(r => setTimeout(r, 50))")
            pg.evaluate("dirty = false; acc = 0; lastMove = -1e9;")     # the passes again: now with the strands
            pg.wait_for_function("gl.isContextLost() || (!dirty && acc >= NACC && !pend)", timeout=0, polling="raf")
    if pg.evaluate("gl.isContextLost()"):                 # the GPU dropped the page (driver reset): the job is made again
        raise RuntimeError("GPU context lost")


DATA_ERRORS = (ValueError, KeyError, IndexError, TypeError, ArithmeticError, FileNotFoundError)   # in the data, not the
                                                                          # GPU: a retry gives the same error, so the job is skipped

# ---------------------------------------------------------------- the colorbars: worked out here, no browser
# The viewer's colorbars (buildBars() in viewer_template_gpu.html) are a function of the page's DEF (as the page sees it:
# its own DEF, with viewer_settings.js beside the page laid over it), its data's range (D.fields lmin / lmax), and the
# frame's density fade (F[1].fz, set by shot()). Their code is ported here line for line (CBL, y2v / v2y, ramp0 / rampAt,
# colAt, layerCol, cmc, rgb, fmtL, the strip's rows); the page's own lines of that code are checked to be the ones
# ported (BAR_LINES), the colormaps (CM, CMLIB) and titles (LAB) are read from the page itself. So the bars are drawn
# when the frame is composed, from a few KB read once per file (kept in frame_cache/bars_src/): no page is opened for them.
TH_BAR, PADY_BAR = 330, 6                                 # the viewer's track: TH rows, PADY
BAR_LINES = [("const NM=", 0), ("const CML={}", 0), ("const LUT={}", 0), ("function lut(n)", 0), ("function cmc(name,x)", 2),
             ("const rgb=k=>", 0), ("const fmtL=", 0), ("const F=DEF.fields.map(", 0), ("const CBL=", 0), ("const BYBAR=", 0),
             ("const barX=", 0), ("const useBar=", 0), ("function colAt(", 0), ("function rampAt(", 0), ("function ramp0(", 2),
             ("function layerCol(", 0), ("const TH=", 0), ("const y2v=", 0), ("const v2y=", 0), ("function buildBars()", "  v.forEach((val,i)=>")]


def bar_code(text):
    """md5 of the page's lines that make its colorbars (the f==2 bar, skipped in final viewers, left as in the template)"""
    L = text.replace("if(f==2){continue;bar.className=", "if(f==2){bar.className=").split("\n")
    out = []
    for pre, n in BAR_LINES:
        k = next((j for j, l in enumerate(L) if l.startswith(pre)), None)
        if k is None:
            return None
        e = k + n if isinstance(n, int) else next((j for j in range(k, len(L)) if L[j].startswith(n)), len(L))
        out += L[k:e + 1]
    return _md5("\n".join(out))


BAR_CODE_TPL = None                                       # (the template's: set below, once _md5 is there)
BARS_SRC = {}                                             # page -> what its bars are made from (read once)
BARS_VERSION = 2                                          # of the bars_src files (their layout; 2: + each field's top)


def _js_num(s):
    return float(s)


def bars_src(page):
    """what the colorbars of a page are made from: its DEF (as written in it), whether viewer_settings.js is laid over it,
    its data's [lmin, lmax] per field, LAB, the colormaps (CM, CMLIB: in frame_cache/bars_src/cm_<md5>.json, shared).
    Read from the page without reading its data (a viewer with its data inline: from its end back to the fields' ranges);
    kept in frame_cache/bars_src/ by the page's signature (its path, size, time): read once"""
    import mmap
    sig = file_sig(page)
    if sig is None:
        raise FileNotFoundError(page)
    mk = json.dumps(sig, default=str)
    if BARS_SRC.get(page, (None,))[0] == mk:
        return BARS_SRC[page][1]
    d_ = os.path.join(CACHE_DIR, "bars_src")
    p_ = os.path.join(d_, _md5(mk) + ".json")
    out = None
    try:
        out = json.load(open(p_))
        if out.get("sig") != mk or out.get("v") != BARS_VERSION:
            out = None
        else:
            out["cmaps"] = json.load(open(os.path.join(d_, "cm_" + out["cm"] + ".json")))
    except (OSError, ValueError, KeyError):
        out = None
    if out is None:
        with open(page, "rb") as fh:
            m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            i0 = m.find(b"const D=", 0, 1 << 20)
            if i0 < 0:
                raise ValueError(f"{page}: not a viewer (no const D= in its head)")
            j = m.find(b", DEF=", i0, i0 + (8 << 20))         # a ready page: its D is a few lines
            inline = j < 0
            if inline:                                         # the data inline: DEF from the end (the data is not read)
                j = m.rfind(b", DEF=")
            if j < 0:
                raise ValueError(f"{page}: no DEF")
            k = m.find(b"  v.forEach((val,i)=>", j)
            if k < 0:
                raise ValueError(f"{page}: no colorbar code (buildBars)")
            text = m[j:m.find(b"\n", k)].decode("utf-8")
            if not inline:
                fs_ = json.loads(m[i0 + 8:j])["fields"]
                have = [[f_["lmin"], f_["lmax"]] for f_ in fs_]
                tops = [f_.get("top", f_["lmax"]) for f_ in fs_]
            else:                                          # the fields' ranges: after each field's code text, the last
                have, tops, e = [], [], j                  # three "lmin" before DEF (base64 has no quote)
                for _ in range(3):
                    e = m.rfind(b'"lmin":', i0, e)
                    r = re.match(rb'"lmin":\s*([-\d.eE+]+),\s*"lmax":\s*([-\d.eE+]+)(?:,\s*"top":\s*([-\d.eE+]+))?', m[e:e + 260]) if e >= 0 else None
                    if r is None:
                        raise ValueError(f"{page}: its fields' lmin / lmax not found")
                    have.insert(0, [_js_num(r.group(1)), _js_num(r.group(2))])
                    tops.insert(0, _js_num(r.group(3)) if r.group(3) else _js_num(r.group(2)))
        finally:
            m.close()
        dec = json.JSONDecoder()
        t = text[len(", DEF="):]
        assign = t.startswith("Object.assign(")
        DEF0 = dec.raw_decode(t, len("Object.assign(") if assign else 0)[0]
        if assign and not t[t.index("window.VIEWER_SETTINGS") - 1:].startswith(",window.VIEWER_SETTINGS||{})"):
            raise ValueError(f"{page}: DEF=Object.assign(...) not as expected")
        lab = re.findall(r"'([^']*)'", re.search(r"LAB=\[((?:'[^']*',?)*)\]", text).group(1))
        c0 = text.index("const CM={")
        CM = json.loads(re.sub(r"(\w+):\[", r'"\1":[', text[c0 + 9:text.index("};", c0) + 1]))
        c1 = text.index("const CMLIB=") + len("const CMLIB=")
        CMLIB = dec.raw_decode(text, c1)[0]
        cmaps = dict(CM=CM, CML={n: s for g in CMLIB for n, s in CMLIB[g].items()})
        cm = _md5(json.dumps(cmaps, sort_keys=True))
        out = dict(v=BARS_VERSION, sig=mk, page=page, def0=DEF0, assign=assign, have=have, top=tops, lab=lab, cm=cm, code=bar_code(text))
        os.makedirs(d_, exist_ok=True)
        cp = os.path.join(d_, "cm_" + cm + ".json")
        for path_, obj in ((cp, cmaps), (p_, out)):
            if path_ == cp and os.path.exists(cp):
                continue
            with open(path_ + f".{os.getpid()}.part", "w") as f_:
                json.dump(obj, f_)
            os.replace(path_ + f".{os.getpid()}.part", path_)
        out = dict(out, cmaps=cmaps)
    if out["code"] != BAR_CODE_TPL:
        raise ValueError(f"{page}: its colorbar code is not the one make_storyboard.py works the bars out with "
                         f"({TEMPLATE}): remake the viewer, or port its code")
    BARS_SRC[page] = (mk, out)
    return out


_VS = {}


def viewer_settings(page):
    """window.VIEWER_SETTINGS of the viewer_settings.js beside a page ({} if none), as the page reads it"""
    p = os.path.join(os.path.dirname(page), "viewer_settings.js")
    k = js_sig(p)
    if k is None:
        return {}
    if _VS.get(p, (None,))[0] != k:
        t = open(p, encoding="utf-8").read()
        _VS[p] = (k, json.JSONDecoder().raw_decode(t, t.index("window.VIEWER_SETTINGS=") + len("window.VIEWER_SETTINGS="))[0])
    return _VS[p][1]


def _jdiv(a, b):                                          # JS a / b (b == 0: Infinity, -Infinity or NaN)
    if b != 0:
        return a / b
    if a != a or a == 0:
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _jmax(a, b):
    return math.nan if a != a or b != b else max(a, b)


def _jmin(a, b):
    return math.nan if a != a or b != b else min(a, b)


def _fixed2(x):                                           # JS x.toFixed(2): the exact value, a tie to the larger
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(x).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def fmtL(l):
    """the viewer's fmtL: a log10 value as m.mm e N"""
    e = math.floor(l)
    m = math.pow(10, l - e)
    if m >= 9.995:
        m /= 10
        e += 1
    return _fixed2(m) + "e" + str(int(e))


def _css6(v):                                             # a length as the browser keeps it (style.top: 6 digits)
    return float(f"{v:.6g}")


def stops_lut(st):
    """the page's stopsLut: a 1001-colour map on the log line from the lowest to the highest stop value, each stop's colour
    exactly at step round((log v - lo) / (hi - lo) * 1000), linear between; returns (base64, lo, hi, the log values)"""
    p = sorted((math.log10(v), [int(c[k:k + 2], 16) for k in (1, 3, 5)]) for v, c in st)
    lo, hi, N = p[0][0], p[-1][0], 1000
    ix = [math.floor((q[0] - lo) / (hi - lo) * N + 0.5) for q in p]
    u = bytearray(3 * (N + 1))
    for i in range(N + 1):
        k = 0
        while k < len(ix) - 2 and i > ix[k + 1]:
            k += 1
        i0, i1 = ix[k], ix[k + 1]
        t = min(max((i - i0) / (i1 - i0), 0), 1) if i1 > i0 else 0
        for c in range(3):
            A, B = p[k][1][c], p[k + 1][1][c]
            u[3 * i + c] = math.floor(A + (B - A) * t + 0.5)
    return (base64.b64encode(bytes(u)).decode(), lo, hi, [q[0] for q in p],
            [((q[0] - lo) / (hi - lo), [c / 255 for c in q[1]]) for q in p])



for _f in SETTINGS.get("fields", [])[:2]:                # the settings' custom colormaps (custom_stops), by the names the
    if len(_f.get("custom_stops") or []) >= 2:            # page gives them: the colorbars drawn here look them up too
        CML["custom/edit_" + _f["name"]] = stops_lut(_f["custom_stops"])[0]

LAYER_FILE = "layer_values.json"          # optional: per viewer, the values its layers are drawn at ({name: {"temp": [..],
LAYERS = json.load(open(LAYER_FILE)) if os.path.exists(LAYER_FILE) else {}   # "dens": [..]}}, settings' layer order;
                                          # made by --dump-layers, then edited); a file not in it: drawn as the viewer squeezes


def lay_key(html):
    return os.path.basename(html).replace("_cellcenter.html", "")


def lay_of(html, f):
    return (lay_get(html) or {}).get(("temp", "dens")[f])


@functools.lru_cache(maxsize=None)
def lay_get(html):
    """the values this viewer's layers are drawn at (layer_values.json), or None (drawn as the viewer squeezes). An in-between
    not listed (made after the file was written, e.g. for a new camera path): its originals' values interpolated at its place
    (an original not listed: as it is drawn), so it never steps out of line with its originals"""
    v = LAYERS.get(lay_key(html))
    if v is not None or not LAYERS:
        return v
    q = ib_parts(html)
    if q is None:
        return None
    A, B, a = q
    vA, vB = LAYERS.get(lay_key(A)), LAYERS.get(lay_key(B))
    if vA is None and vB is None:
        return None
    vA, vB = vA or drawn_layers(A), vB or drawn_layers(B)
    return {f: [round((1 - a) * x + a * y, 6) for x, y in zip(vA[f], vB[f])] for f in ("temp", "dens") if f in vA and f in vB}


def drawn_layers(html):
    """the values a viewer's layers are drawn at now (its sqz: squeezed under the file's top), settings' layer order"""
    src = bars_src(page_for(html) if html.startswith(HTML_DIR) else html)
    out = {}
    for f, key in enumerate(("temp", "dens")):
        vals = [math.log10(v) for v in SETTINGS["fields"][f]["layer_values"]]
        a, b, top = min(vals), max(vals), src["top"][f]
        out[key] = [round(v if len(vals) < 2 or not top < b else a + (v - a) * (max(top, a) - a) / (b - a), 6) for v in vals]
    return out


def bars_data(html, fz, page=None):
    """the viewer's colorbars for this file at density fade fz, as BARS_DATA read them from the page: per bar (temperature,
    density): the data's range (have), title, the strip's opacity row by row (alpha, 0-255, the canvas' column 7), the
    handles [top px, background colour, text]"""
    page = page or (page_for(html) if html.startswith(HTML_DIR) else html)      # (page: the one rendered; tests: any)
    src = bars_src(page)
    ih = ib_have(html) if html.startswith(HTML_DIR) else None   # an in-between: its originals' range (ib_have)
    DEF = dict(src["def0"], **viewer_settings(page)) if src["assign"] else src["def0"]
    CM, CML = src["cmaps"]["CM"], src["cmaps"]["CML"]
    LUT = {}
    CMX = {}                                              # custom maps: exact stop colours (the page's CMX)

    def cmc(name, x):
        x = _jmin(_jmax(x, 0), 1)
        if x != x:
            return [math.nan] * 3
        for p_, c_ in CMX.get(name, ()):
            if abs(x - p_) < 1e-9:
                return list(c_)
        if name in CML:
            if name not in LUT:
                LUT[name] = base64.b64decode(CML[name])
            u = LUT[name]
            n = len(u) // 3 - 1                           # 256 colours, or more (custom/heat_layers: 1001)
            f = x * n
            j = min(math.floor(f), n - 1)
            t = f - j
            return [(u[3 * j + c] * (1 - t) + u[3 * j + 3 + c] * t) / 255 for c in range(3)]
        s = CM[name]
        f = x * (len(s) - 1)
        j = min(math.floor(f), len(s) - 2)
        t = f - j
        return [(v * (1 - t) + s[j + 1][c] * t) / 255 for c, v in enumerate(s[j])]
    rgb = lambda k: "rgb(" + ", ".join(str(int(v * 255)) if v == v else "0" for v in k) + ")"   # (as getComputedStyle)
    F = [dict(dict(dict(br=1, co=1, gm=1, fade="off", fz=0), **f_), vals=list(f_["vals"])) for f_ in DEF["fields"]]
    F[1]["fz"] = fz
    CML = dict(CML)
    DEF = dict(DEF, cbar=[list(c) for c in DEF["cbar"]])
    for f_ in (0, 1):                                     # custom colormap (stops): as the page's applyStops
        if len(F[f_].get("stops") or []) >= 2:
            b64, lo, hi, vals, CMX["custom/edit_" + ("temp", "dens")[f_]] = stops_lut(F[f_]["stops"])
            name = "custom/edit_" + ("temp", "dens")[f_]
            CML[name] = b64
            F[f_]["cmap"] = name
            DEF["cbar"][f_] = [lo, hi]
            F[f_]["vals"] = vals[:15]
    CBL = lambda f: DEF["cbar"][f]
    BYBAR = [False, True, False]
    barX = lambda f, x: max(0, min(1, _jdiv(x - CBL(f)[0], CBL(f)[1] - CBL(f)[0])))
    useBar = lambda f: BYBAR[f] and bool(DEF.get("cbar")) and CBL(f)[1] > CBL(f)[0]

    def colAt(f, x):
        s = F[f]
        v = s["vals"]
        if useBar(f):
            return cmc(s["cmap"], barX(f, x))
        if len(v) == 1:
            return cmc(s["cmap"], 0.75)
        a, b = min(v), max(v)
        return cmc(s["cmap"], (x - a) / (b - a) if b > a else 0.5)

    def ramp0(f, x):
        s = F[f]
        v = sorted(s["vals"])
        n = len(v)
        if f == 2 or s["fade"] == "off" or n < 2:
            return None
        if s["fade"] == "down":
            lo = 2 * v[0] - v[1]
            if x < lo or x > v[n - 1]:
                return None
            j = 0
            while j < n - 1 and x > v[j]:
                j += 1
            b = v[j - 1] if j > 0 else lo
            return _jdiv(x - b, v[j] - b)
        hi = 2 * v[n - 1] - v[n - 2]
        if x < v[0] or x > hi:
            return None
        j = n - 1
        while j > 0 and x < v[j]:
            j -= 1
        t = v[j + 1] if j < n - 1 else hi
        return _jdiv(t - x, t - v[j])

    def rampAt(f, x):
        r = ramp0(f, x)
        return None if r is None else _jmax(0, _jdiv(r - F[f]["fz"], 1 - F[f]["fz"]))

    def layerCol(f, i):
        s = F[f]
        v = s["vals"]
        if useBar(f):
            return cmc(s["cmap"], barX(f, v[i]))
        if len(v) == 1:
            return cmc(s["cmap"], 0.75)
        a, b = min(v), max(v)
        return cmc(s["cmap"], (v[i] - a) / (b - a) if b > a else 0.5)
    y2v = lambda f, y: CBL(f)[1] - (y - PADY_BAR) / (TH_BAR - 2 * PADY_BAR) * (CBL(f)[1] - CBL(f)[0])
    v2y = lambda f, v: PADY_BAR + (CBL(f)[1] - v) / (CBL(f)[1] - CBL(f)[0]) * (TH_BAR - 2 * PADY_BAR)
    out = []
    for f in range(2):
        s = F[f]
        v = s["vals"]
        a, b = min(v), max(v)
        th = s.get("th") or 0
        alpha, prev, fade = [], 255, []                   # (the canvas' first fillStyle: '#000000')
        for y in range(TH_BAR):
            val = y2v(f, y)
            rp = rampAt(f, val)
            fade.append(1.0 if rp is None or rp != rp or math.isinf(rp) else (0.06 + 0.9 * min(max(rp, 0.0), 1.0)) / 0.96)
            inB = th > 0 and s["fade"] == "off" and any(abs(val - L) <= th / 2 for L in v)
            if len(v) == 1 and not inB:
                al = 0.18
            elif rp is not None:
                al = 0.06 + 0.9 * rp
            elif inB:
                al = 0.95
            elif a <= val <= b:
                al = 0.3 if th > 0 else 0.85
            else:
                al = 0.6
            if al != al or math.isinf(al):                # not a colour: the canvas keeps the last one
                alpha.append(prev)
                continue
            prev = int(math.floor(min(max(al, 0.0), 1.0) * 255 + 0.5))
            alpha.append(prev)
        out.append(dict(have=list((ih or src["have"])[f]), top=src["top"][f], ov=lay_of(html, f), title=src["lab"][f], alpha=alpha,
                        fade=fade, rng=[y2v(f, 0), y2v(f, TH_BAR - 1)],   # how strongly the viewer draws each value (1: full)
                        handles=[[_css6(v2y(f, val)), rgb(layerCol(f, i)), fmtL(val)] for i, val in enumerate(v)]))
    return out


BARS_DATA = """() => [...document.querySelectorAll('#bars .bar')].filter(e => e.querySelector('.track canvas')).slice(0, 2).map((e, i) => ({
  have: [FR[i].lmin, FR[i].lmax],                                                     // what this file's data spans (log10)
  title: e.querySelector('.n').textContent, strip: e.querySelector('.track canvas').toDataURL(),
  th: e.querySelector('.track canvas').height,
  ticks: [...e.querySelectorAll('.tick')].map(t => [parseFloat(t.style.top), t.textContent]),
  handles: [...e.querySelectorAll('.h')].map(h => [parseFloat(h.style.top), getComputedStyle(h).backgroundColor, h.textContent]) }))"""


def page_bars(pg):
    """(tests only) the same as bars_data, read from an open page, as the movie once did"""
    import io
    bars = pg.evaluate(BARS_DATA)
    for b in bars:
        b["alpha"] = np.array(Image.open(io.BytesIO(base64.b64decode(b.pop("strip").split(",", 1)[1]))).convert("RGBA"))[:, 7, 3].tolist()
    return bars


BARS_IMG = {}


def bars_img(L):
    """the colorbars of a frame's render panel L (its file, its density fade): drawn here (no browser); the same file and
    fade (to 4 decimals, as panel_key) in a run: drawn once"""
    fz = round(float(L["fz"]), 4)
    k = (L["html"], json.dumps(file_sig(page_for(L["html"]) if L["html"].startswith(HTML_DIR) else L["html"]), default=str), fz,
         json.dumps(lay_get(L["html"])))
    if k not in BARS_IMG:
        if len(BARS_IMG) > 32:
            BARS_IMG.clear()
        BARS_IMG[k] = draw_bars(bars_data(L["html"], fz))
    return BARS_IMG[k]


def bar_spec(f_):
    """a colorbar as the settings give it (field f_: 0 temperature, 1 density): its range in log10 (colorbar_min..max, unless
    the storyboard's overlay sets <temp|dens>_bar_min_log / _max_log), every layer value (log10) inside it, and its colours
    (log10 values -> RGB): the custom_stops map (stops_lut; a stop's colour exactly at its value), else the colormap over
    colorbar_min..max"""
    O = SB.get("overlay", {})
    fo, key = SETTINGS["fields"][f_], ("temp", "dens")[f_]
    cb0, cb1 = math.log10(fo["colorbar_min"]), math.log10(fo["colorbar_max"])
    lo, hi = float(O.get(key + "_bar_min_log", cb0)), float(O.get(key + "_bar_max_log", cb1))
    lv = sorted(math.log10(v) for v in fo["layer_values"] if lo - 1e-9 <= math.log10(v) <= hi + 1e-9)
    st = fo.get("custom_stops") or []
    if len(st) >= 2:
        b64, s0, s1, sv, _ = stops_lut(st)
        lut = np.frombuffer(base64.b64decode(b64), np.uint8).reshape(-1, 3).astype(np.float64)
        sc = {round(math.log10(v), 9): hex_rgb(c) for v, c in st}

        def col(v):
            v = np.atleast_1d(np.asarray(v, np.float64))
            x = np.clip((v - s0) / (s1 - s0), 0, 1) * (len(lut) - 1)
            i = np.minimum(x.astype(int), len(lut) - 2)
            out = (lut[i] + (lut[i + 1] - lut[i]) * (x - i)[:, None] + 0.5).astype(np.uint8)
            for k, vk in enumerate(v):                     # a stop: its own colour, exactly
                c = sc.get(round(float(vk), 9))
                if c is not None:
                    out[k] = c
            return out
    else:
        col = lambda v: cmap_rgb(fo["colormap"], (np.atleast_1d(np.asarray(v, np.float64)) - cb0) / (cb1 - cb0))
    return lo, hi, lv, col


def _spread(ys, vs, gap, ymin, ymax):
    """label centres as near their marks ys as they can be, at least gap apart, between ymin and ymax, in the order of
    their values vs (highest on top: a maximum clamped at the bar's top stays above the top layer)"""
    o = sorted(range(len(ys)), key=lambda k: (-vs[k], ys[k]))
    cl = []                                               # clusters: [first label's place, count, sum of (mark - k gap)]
    for k in o:
        cl.append([ys[k], 1, ys[k]])
        while True:
            c = cl[-1]
            c[0] = min(max(c[2] / c[1], ymin), max(ymin, ymax - (c[1] - 1) * gap))
            if len(cl) < 2 or cl[-2][0] + cl[-2][1] * gap <= c[0]:
                break
            p = cl.pop()
            q = cl[-1]
            q[2] += p[2] - p[1] * q[1] * gap
            q[1] += p[1]
    out, j = [0.0] * len(ys), 0
    for c in cl:
        for n in range(c[1]):
            out[o[j]] = c[0] + n * gap
            j += 1
    return out


def draw_bars(bars):
    """the temperature and density colorbars as the settings give them (bar_spec: colorbar_min..max, every layer, the
    custom_stops colours): the whole colormap as a dimmed strip (bar_strip_alpha; half that where this frame's data does
    not reach), each layer as a tab in its colour with its value (greyed where the data does not reach
    it), this frame's maximum as a line with its value (anywhere up to the bar's top: only the bar's ends clamp it), the
    value labels spread so none overlap; all in log10. Temperature on top, density under it; RGBA. bars: bars_data (have,
    title)"""
    O = SB.get("overlay", {})
    s = H / 1080 * O.get("bar_scale", 1.5)
    fb, ft = font(max(8, int(14.3 * s))), font(max(8, int(15.6 * s)))   # 1.3x the viewer's 11 / 12 px
    fm = font_reg(max(8, int(14.3 * s)))
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    m = int(0.025 * H)
    pad, top = int(6 * s), int(56 * s)                     # title, its units under it, and under them this frame's maximum
    h_ = (H - 2 * m - int(4 * s)) // 2                    # temperature on top, density under it: top of the frame to the bottom
    hs_ = h_ - top - 2 * pad - int(20 * s)                # the strip (room for a handle at either end)
    sa, ad = O.get("bar_strip_alpha", 0.4), O.get("absent_dim", 0.3)
    parts = []
    for f_, b in enumerate(bars):
        lo, hi, lv, col = bar_spec(f_)
        hl, hh = b["have"]
        hi = hi + O.get("bar_headroom", 0.06) * (hi - lo)  # a little room above the top layer (its colour carried on): the max line
        lv0 = lv                                          # the layers as set; the tabs where the viewer draws them (its sqz):
        top_ = b.get("top", hh)                           # under a file top (99.9 % of cells below) lower than the highest
        if len(lv) >= 2 and top_ < lv[-1]:                # layer, squeezed into [lowest layer, top], same spacing; each at
            a_, b_ = lv[0], lv[-1]                        # its new place on the bar, in the fixed colormap's colour there
            lv = [a_ + (v - a_) * (max(top_, a_) - a_) / (b_ - a_) for v in lv]
        if b.get("ov"):                                   # layer_values.json: this file's layers drawn at exactly these values
            sv = [round(math.log10(v), 6) for v in SETTINGS["fields"][f_]["layer_values"]]
            lv = [b["ov"][sv.index(round(v, 6))] if round(v, 6) in sv else v for v in lv0]
        title, unit = ("log T", "[K]") if f_ == 0 else (("log " + b["title"]).split(" [")[0], "[" + b["title"].split(" [", 1)[1])
        xl = 27 * s                                       # value labels: this far right of the strip's left edge
        lw = max([probe.textlength(f"{v:.2f}", font=fb) for v in lv + lv0] + [probe.textlength("10.00", font=fb),
                 max(probe.textlength(title, font=ft), probe.textlength(unit, font=ft)) - xl - 3 * s])
        w = int(pad + 3 * s + xl + lw + pad)
        im = Image.new("RGBA", (w, h_), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, w - 1, h_ - 1), radius=int(6 * s), fill=(11, 13, 18, 170), outline=(42, 46, 56, 255), width=max(1, int(s)))
        d.text((w / 2, pad), title, font=ft, fill=(255, 255, 255, 255), anchor="mt")
        d.text((w / 2, pad + 17 * s), unit, font=ft, fill=(255, 255, 255, 255), anchor="mt")
        show = O.get("show_max", True) and math.isfinite(hh)
        if show:                                          # this frame's real maximum, written under the title
            d.text((w / 2, pad + 35 * s), f"max {hh:.2f}", font=font_reg(max(7, int(12 * s))), fill=(200, 205, 215, 255), anchor="mt")
        x0, y0 = pad + int(3 * s), top + pad + int(10 * s)
        v2y = lambda v: y0 + (1 - (v - lo) / max(hi - lo, 1e-9)) * (hs_ - 1)
        vals = hi - np.arange(hs_) / max(hs_ - 1, 1) * (hi - lo)            # the strip, row by row (top: hi)
        alpha = np.where((vals >= hl) & (vals <= hh), 255 * sa, 127 * sa)
        if b.get("fade"):                                 # a fading field (the density): the strip as strong as the picture
            vv = np.linspace(b["rng"][0], b["rng"][1], len(b["fade"]))   # draws each value: bright at a layer, fading
            alpha = alpha * np.interp(vals, vv[::-1], np.array(b["fade"])[::-1], left=1, right=1)   # away from it; with the
        alpha = alpha.astype(np.uint8)                    # frame's density fade (zoomed in: sharper), dimmed between layers
        wst = int(14 * s)
        im.alpha_composite(Image.fromarray(np.dstack([np.repeat(col(vals)[:, None, :], wst, 1),
                                                      np.repeat(alpha[:, None], wst, 1)]).astype(np.uint8), "RGBA"), (x0, y0))
        ty = [v2y(v) for v in lv]                         # the tabs at their values; the max line clamped to the bar's ends
        line = show and (not lv0 or hh > lv0[-1])         # the max line: only while the maximum is above the top layer
        ym = min(max(v2y(hh), y0), y0 + hs_ - 1) if line else None
        marks = ty + ([ym] if line else [])
        ly = _spread(marks, lv + ([hh] if line else []), 1.15 * fb.size, y0 - 9 * s, h_ - pad - 0.6 * fb.size)
        xt = x0 + xl                                      # where the labels start
        dim = int(255 * ad)
        for v, y, yl, c in zip(lv, ty, ly, col(lv) if lv else []):   # (THE RULE: colour = the fixed colormap at the value drawn)
            a = 255 if hl <= v <= hh else dim             # greyed where this frame's data does not reach the layer
            if abs(yl - y) > 0.5:
                d.line((x0 + 18 * s, y, xt - 2 * s, yl), fill=(200, 205, 215, a), width=max(1, int(s)))
            d.rounded_rectangle((x0 - 3 * s, y - 4 * s, x0 + 17 * s, y + 4 * s), radius=int(3 * s), fill=tuple(int(k) for k in c) + (a,),
                                outline=(255, 255, 255, a), width=max(1, int(2 * s)))
            d.text((xt, yl), f"{v:.2f}", font=fb, fill=(255, 255, 255, a), anchor="lm")
        if line:                                          # this frame's maximum: a line across the strip, its value beside it
            yl, ink_m = ly[-1], (255, 214, 120, 255)
            d.line((x0 - 5 * s, ym, x0 + 19 * s, ym), fill=ink_m, width=max(1, int(1.5 * s)))
            d.polygon([(x0 + 19 * s, ym), (x0 + 24 * s, ym - 3 * s), (x0 + 24 * s, ym + 3 * s)], fill=ink_m)
            if abs(yl - ym) > 0.5:
                d.line((x0 + 24 * s, ym, xt - 2 * s, yl), fill=ink_m, width=max(1, int(s)))
            d.text((xt, yl), f"{hh:.2f}", font=fm, fill=ink_m, anchor="lm")
        parts.append(im)
    if not parts:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    gap, wb = int(4 * s), max(p_.width for p_ in parts)
    out = Image.new("RGBA", (wb, h_ * len(parts) + gap * (len(parts) - 1)), (0, 0, 0, 0))
    for k, p_ in enumerate(parts):                         # one under the other, same width
        if p_.width < wb:
            q = Image.new("RGBA", (wb, h_), (0, 0, 0, 0))
            ImageDraw.Draw(q).rounded_rectangle((0, 0, wb - 1, h_ - 1), radius=int(6 * s), fill=(11, 13, 18, 170),
                                                outline=(42, 46, 56, 255), width=max(1, int(s)))
            q.alpha_composite(p_.crop((int(6 * s), 0, p_.width - int(6 * s), h_)), (int(6 * s), 0))
            p_ = q
        out.alpha_composite(p_, (0, k * (h_ + gap)))
    return out


def grab(pg):
    """the finished frame of a page (after shot()): Chrome's fast-PNG mode (the same pixels as pg.screenshot, 0.3 s
    instead of 1.3 s at 4K); pg.screenshot if it is not there"""
    try:
        if not hasattr(pg, "cdp"):
            pg.cdp = pg.context.new_cdp_session(pg)
        data = base64.b64decode(pg.cdp.send("Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True})["data"])
    except Exception:
        data = pg.screenshot(type="png")
    return Image.open(__import__("io").BytesIO(data)).convert("RGB")


FONT_CACHE = {}


def font(px):
    if px not in FONT_CACHE:
        FONT_CACHE[px] = ImageFont.truetype(FONT_FILE, px)
    return FONT_CACHE[px]


FONT_REG = "DejaVuSans.ttf"
FONT_REG_CACHE = {}


def font_reg(px):
    if px not in FONT_REG_CACHE:
        FONT_REG_CACHE[px] = ImageFont.truetype(FONT_REG, px)
    return FONT_REG_CACHE[px]


def cmap_rgb(name, t):
    if name in CML:                                       # the 256-colour maps (CMLIB): the viewer's own lookup, cmc
        an = np.frombuffer(base64.b64decode(CML[name]), np.uint8).reshape(-1, 3).astype(np.float64)
    else:
        an = np.array(CMAPS[name], np.float64)
    x = np.clip(np.asarray(t, np.float64), 0, 1) * (len(an) - 1)
    i = np.minimum(x.astype(int), len(an) - 2)
    return (an[i] + (an[i + 1] - an[i]) * (x - i)[..., None]).astype(np.uint8)


SCALE_KM = (100, 500, 1000, 3000, 5000, 10000, 20000)   # the only lengths the distance bar shows (km)


@functools.lru_cache(maxsize=None)
def file_time(html):
    """a viewer's simulation time as its page gives it (what the clock shows; read once per viewer)"""
    try:
        return float(sim_time(html))
    except Exception:
        return None


def clock_decimals(st):
    """the clock's decimals on this frame: 3; storyboard "clock_fine" {"from_s", "to_s", "decimals"}: that many while the
    file on screen is between those simulation times (slow motion there: the time is seen to move)"""
    cf = SB.get("clock_fine")
    if not cf or not st.get("L") or (st.get("X") or {}).get("kind") == "opening":
        return 3
    t = file_time(st["L"]["html"])
    return int(cf.get("decimals", 5)) if t is not None and cf["from_s"] <= t <= cf["to_s"] else 3


def clock_pop(FR):
    """storyboard "clock_fine": its extra decimals come out over "pop_s" seconds of the movie (default 0.25) at the start of
    the stretch and go back in over its last pop_s, eased, not all at once. Those frames carry "ck" (0..1: how far out
    the extra decimals are; only they are composed again). Returns the frames"""
    cf = SB.get("clock_fine")
    n = round((cf or {}).get("pop_s", 0.25) * FPS)
    if not cf or n < 1:
        return FR

    def first(past):                                      # (the time never goes back along the movie)
        lo, hi = 0, len(FR)
        while lo < hi:
            mid = (lo + hi) // 2
            t = file_time(FR[mid]["L"]["html"]) if FR[mid]["L"] else None
            lo, hi = (lo, mid) if t is not None and past(t) else (mid + 1, hi)
        return lo
    a, b = first(lambda t: t >= cf["from_s"]), first(lambda t: t > cf["to_s"])   # the stretch: frames a .. b - 1
    if b <= a or clock_decimals(FR[a]) == 3 or clock_decimals(FR[b - 1]) == 3:
        return FR
    FR, n = list(FR), min(n, (b - a) // 2)
    for j in range(n):
        ck = round(ease((j + 1) / (n + 1)), 4)
        FR[a + j], FR[b - 1 - j] = dict(FR[a + j], ck=ck), dict(FR[b - 1 - j], ck=ck)
    return FR


def hud(img, st, bars=None, sec=None):
    """top left: the temperature colorbar; top right: the density colorbar (same size); top centre: the distance bar;
    bottom left: the lrat key; bottom right: the time in a box, the x y z axes above it. Returns the top of the bottom
    right stack (captions go above it)"""
    O = dict(dict(time=True, axes=True, scale=True, colorbars=True, lrat_key=True, lrat_text="L / L_CJ ≥ 1.0000", bar_scale=1.3),
             **SB.get("overlay", {}))
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    m, ink = int(0.025 * H), (240, 240, 240, 255)
    L = st["L"]
    xr = m                                                # right edge of the temperature colorbar
    fi = O.get("bars_in_s")                               # [from, to] seconds of the movie: the colorbars and the lrat key are
    g = 1.0 if not fi or sec is None else ease(max(0.0, min(1.0, (sec - fi[0]) / max(fi[1] - fi[0], 1e-9))))   # not there
    if O["colorbars"] and bars is not None and g < 1:     # before (the opening), come in between them
        ba = np.array(bars)
        ba[..., 3] = (ba[..., 3] * g).astype(np.uint8)
        bars = Image.fromarray(ba, "RGBA")
    if O["colorbars"] and bars is not None:               # (draw_bars: temperature on top of density, gap between)
        s_b = H / 1080 * O.get("bar_scale", 1.5)
        gap = int(4 * s_b)
        h_ = (H - 2 * m - int(4 * s_b)) // 2
        lay.alpha_composite(bars.crop((0, 0, bars.width, min(h_, bars.height))), (m, m))
        if bars.height >= 2 * h_ + gap:
            lay.alpha_composite(bars.crop((0, h_ + gap, bars.width, 2 * h_ + gap)), (W - m - bars.width, m))
        xr = m + bars.width
    s_k = int(0.028 * H)
    xk0, yk = m, H - m - s_k                              # the lrat key: bottom left
    if O["lrat_key"] and L and L.get("sb", 0) > 0.021 and g > 0:   # the strands' key, fading with them; blurred before there is lrat
        ls = SETTINGS.get("lrat_strands", {})
        nfile = int(re.search(r"_(\d{6})(_ib\d+of\d+)?_cellcenter", L["html"]).group(1))
        blur = nfile < O.get("lrat_unblur_file", 70)
        if blur:
            d_main, lay_main = d, lay
            lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(lay)
        rgb = np.mean([hex_rgb(ls.get("color_low", "#1a5fb4")), hex_rgb(ls.get("color_high", "#8cf2ff"))], 0)
        a = min(1.0, L["sb"] / max(ls.get("brightness", 0.2), 1e-6)) * g
        s_ = int(0.028 * H)
        d.rectangle((xk0, yk, xk0 + s_, yk + s_), fill=tuple(int(v) for v in rgb) + (int(255 * a),), outline=(255, 255, 255, int(160 * a)))
        fk, fs_ = font_reg(int(0.024 * H)), font_reg(int(0.016 * H))
        xk, yt, inkA = xk0 + s_ + int(0.012 * H), yk + s_ / 2, ink[:3] + (int(255 * a),)
        for part in re.split(r"(_[A-Za-z0-9]+)", O["lrat_text"]):     # "_CJ" written as a subscript
            if part.startswith("_"):
                d.text((xk, yt + int(0.006 * H)), part[1:], font=fs_, fill=inkA, anchor="lm")
                xk += d.textlength(part[1:], font=fs_)
            elif part:
                d.text((xk, yt), part, font=fk, fill=inkA, anchor="lm")
                xk += d.textlength(part, font=fk)
        if blur:
            al = np.array(lay)                            # dimmed, not blurred
            al[..., 3] = (al[..., 3] * O.get("lrat_dim", 0.3)).astype(np.uint8)
            lay_main.alpha_composite(Image.fromarray(al, "RGBA"))
            lay, d = lay_main, d_main
    if O["scale"] and L:                                  # distance bar, at the distance of the render's look-at point
        hp = ev(L.get("h", H))
        c = fit_cam(L["cam"], ev(L["w"]), hp)
        ppk = (hp / 2) / np.tan(np.radians(c["f"] / 2)) / c["d"]
        want = 0.2 * W / ppk                              # about a fifth of the frame wide: the longest of SCALE_KM that fits
        km = max([k for k in SCALE_KM if k <= want] or [SCALE_KM[0]])
        bl, th = km * ppk, max(2, int(0.004 * H))
        x0, y = W / 4 - bl / 2, m + 2 * th               # top, a quarter of the way across (its label under it)
        d.rectangle((x0, y, x0 + bl, y + th), fill=ink)
        for xx in (x0, x0 + bl):
            d.rectangle((xx - th // 2, y - 2 * th, xx + th // 2, y + 3 * th), fill=ink)
        d.text((x0 + bl / 2, y + 4 * th), f"{km:g} km", font=font_reg(int(0.024 * H)), fill=ink, anchor="mt")
    y = H - m
    if O["time"] and st["t"]:                             # time in a box, bottom right
        f = font(int(0.034 * H))
        dec = clock_decimals(st)
        txt = f"t = {float(st['t']):.{dec}f} s"
        x0, y0_, x1_, y1_ = d.textbbox((0, 0), txt, font=f, anchor="lt")
        p = int(0.014 * H)
        ck = st.get("ck", 1) if dec > 3 else 1            # (clock_pop: the fine decimals on their way out or back in)
        pre, fine = txt[:1 - dec], txt[1 - dec:-2]        # "t = 0.380", "12" (then " s")
        cut = round((1 - ck) * (d.textlength(pre + fine, font=f) - d.textlength(pre, font=f)))   # of them not out yet [px]
        box = (W - m - (x1_ - x0) - 2 * p + cut, H - m - (y1_ - y0_) - 2 * p, W - m, H - m)
        d.rounded_rectangle(box, radius=p, fill=(0, 0, 0, 150), outline=(255, 255, 255, 110), width=max(1, H // 540))
        if ck == 1:
            d.text((box[0] + p - x0, box[1] + p - y0_), txt, font=f, fill=ink, anchor="lt")
        else:                                             # the box grows to the left with them; they show as far as it has
            tx, yb = box[0] + p - x0, box[1] + p - d.textbbox((0, 0), txt, font=f, anchor="ls")[1]   # (yb: the baseline)
            xf, xs = round(tx + d.textlength(pre, font=f)), round(tx + d.textlength(pre + fine, font=f)) - cut
            d.text((tx, yb), pre, font=f, fill=ink, anchor="ls")
            d.text((xs, yb), " s", font=f, fill=ink, anchor="ls")
            if xs > xf:
                g = Image.new("RGBA", (xs - xf, box[3] - box[1]), (0, 0, 0, 0))
                ImageDraw.Draw(g).text((0, yb - box[1]), fine, font=f, fill=ink[:3] + (int(255 * ck),), anchor="ls")
                lay.alpha_composite(g, (xf, box[1]))
        y = box[1]
    top = y
    if O["axes"] and L:                                   # x y z axes as the camera sees them, above the time
        fw, rt, up = basis(L["cam"])
        R = 0.045 * H
        cx, cy = W - SB["detonations"].get("panel_left", 0.2) * H / 2, y - R - int(0.05 * H)   # above the time box, in the
                                                          # middle of the black right of the squares (the same all movie)
        fa = font(int(0.022 * H))
        for k in sorted(range(3), key=lambda k: -fw[k]):  # the far ones first
            v = np.eye(3)[k]
            ex, ey = cx + R * (v @ rt), cy - R * (v @ up)
            colr = ((235, 90, 90), (110, 210, 110), (100, 150, 255))[k]
            d.line((cx, cy, ex, ey), fill=colr + (255,), width=max(2, int(0.004 * H)))
            d.text((cx + 1.25 * R * (v @ rt), cy - 1.25 * R * (v @ up)), "xyz"[k], font=fa, fill=colr + (255,), anchor="mm")
        d.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=ink)
        top = cy - 1.25 * R - int(0.03 * H)
    img.paste(lay, (0, 0), lay)
    return int(top)


hex_rgb = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def compose(st, Li, Ri, sec, bars=None):
    img = Image.new("RGB", (W, H))
    if Li is not None:
        img.paste(Li, (int(round(st["L"]["x"])), int(round(st["L"].get("y", 0)))))
    if Ri is not None:
        img.paste(Ri, (int(round(st["R"]["x"])), int(round(st["R"].get("y", 0)))))
        if Li is not None and "y" not in st["R"]:          # (square panels: black between them)
            ImageDraw.Draw(img).line([(int(round(st["R"]["x"])), 0), (int(round(st["R"]["x"])), H)], fill=(90, 90, 90), width=max(1, H // 540))
    top = hud(img, st, bars, sec)
    captions(img, sec, top)
    x = st.get("X") or {}
    if x.get("markers") and st["L"]:
        markers(img, x["markers"], st["L"]["cam"])
    rulers(img, st, sec)
    subtitles(img, sec)
    credit(img, sec)
    if x.get("dim", 1) < 1:                               # the ending: the whole frame towards black
        img = Image.eval(img, lambda v, a=max(0.0, x["dim"]): int(v * a + 0.5))
    return img


CREDIT_S = None                         # the second of the movie the credit line comes in at (main())


def credit(img, sec):
    """storyboard "credit" (one line, the paper): bottom left, where the lrat key was, in the subtitles' letters at 0.7 of
    their size, slightly grey; coming in over 1 s half way through the last subtitle and staying to the video's end (fading with the picture in the ending)"""
    if CREDIT_S is None or sec < CREDIT_S:
        return
    k, m, a = H / 1440, int(0.025 * H), min(1.0, sec - CREDIT_S)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(lay).text((m, H - m - int(0.014 * H)), SB["credit"], font=font(max(7, round(31 * k))), fill=(185, 185, 185, int(255 * a)),
                             anchor="lm", stroke_width=max(1, round(4 * k)), stroke_fill=(0, 0, 0, int(230 * a)))
    img.paste(lay, (0, 0), lay)


SUBS = None                             # the subtitles with their times in the movie (resolve_subs, in main())


def resolve_subs(FR):
    """a subtitle given by simulation time ("sim_t", staying "for_s" seconds of the movie, default 5): its start_s, end_s
    from the first frame of the movie whose file is at or past sim_t (the files' times: read from their pages)"""
    global SUBS
    out = []
    for sb in SB.get("subtitles", []):
        if "sim_t" in sb:
            lo, hi = 0, len(FR)
            while lo < hi:                                # (the time never goes back along the movie)
                mid = (lo + hi) // 2
                t = file_time(FR[mid]["L"]["html"]) if FR[mid]["L"] else None
                if t is not None and t >= sb["sim_t"]:
                    hi = mid
                else:
                    lo = mid + 1
            if lo >= len(FR):
                continue
            sb = dict(sb, start_s=round(lo / FPS, 4), end_s=round(lo / FPS + sb.get("for_s", 5), 4))
        elif "start_s" not in sb and out:                 # no time given: right after the one before it, for for_s
            sb = dict(sb, start_s=out[-1]["end_s"], end_s=round(out[-1]["end_s"] + sb.get("for_s", 5), 4))
        out.append(sb)
    out.sort(key=lambda sb: sb["start_s"])
    for i in range(len(out) - 1):                         # one at a time: a subtitle ends where the next one starts
        if out[i]["end_s"] > out[i + 1]["start_s"]:
            out[i] = dict(out[i], end_s=out[i + 1]["start_s"])
    SUBS = out


RULERS = None                           # the rulers with their times in the movie (resolve_rulers, in main())


def resolve_rulers(FR):
    """storyboard "rulers" ({"from_t", "to_t": simulation times, "km", "at_km": [x, y, z], "text"}): their start_s, end_s
    in the movie, from the first frames whose files are at or past those times"""
    global RULERS

    def first(t0):                                        # (the time never goes back along the movie)
        lo, hi = 0, len(FR)
        while lo < hi:
            mid = (lo + hi) // 2
            t = file_time(FR[mid]["L"]["html"]) if FR[mid]["L"] else None
            lo, hi = (lo, mid) if t is not None and t >= t0 else (mid + 1, hi)
        return lo
    RULERS = [dict(r, start_s=round(first(r["from_t"]) / FPS, 4), end_s=round(first(r["to_t"]) / FPS, 4)) for r in SB.get("rulers", [])]


def active_rulers(sec):
    return [r for r in (RULERS or []) if r["start_s"] <= sec < r["end_s"]]


def rulers(img, st, sec):
    """a ruler: an upright line of "km" beside the point at_km of the star (as long as that many km are at the point's
    distance from the camera, so it turns with the star), with its text; fading in and out over 0.3 s"""
    L = st["L"]
    rs = active_rulers(sec) if L else []
    if not rs:
        return
    k = H / 1440
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    hp = ev(L.get("h", H))
    c = fit_cam(L["cam"], ev(L["w"]), hp)
    fw, rt, up = basis(c)
    F = (hp / 2) / np.tan(np.radians(c["f"] / 2))
    for r in rs:
        v = np.array(r["at_km"], float) - (np.array([c["tx"], c["ty"], c["tz"]]) - fw * c["d"])
        z = v @ fw
        if z <= 0:
            continue
        a = max(0.0, min(1.0, (sec - r["start_s"]) / 0.3, (r["end_s"] - sec) / 0.3))
        x = L["x"] + L["w"] / 2 + F * (v @ rt) / z + r.get("dx_px", -64) * k
        y, h = L.get("y", 0) + hp / 2 - F * (v @ up) / z, r["km"] * F / z / 2
        for w_, col in ((round(7 * k), (0, 0, 0, int(170 * a))), (max(1, round(3 * k)), (255, 255, 255, int(245 * a)))):
            e = (w_ - max(1, round(3 * k))) // 2
            d.line([(x, y - h - e), (x, y + h + e)], fill=col, width=w_)
            for yy in (y - h, y + h):
                d.line([(x - 11 * k - e, yy), (x + 11 * k + e, yy)], fill=col, width=w_)
        d.text((x - 22 * k, y), r.get("text", f"{r['km']:g} km"), font=font(max(8, round(34 * k))), fill=(255, 255, 255, int(255 * a)),
               anchor="rm", stroke_width=max(1, round(4 * k)), stroke_fill=(0, 0, 0, int(210 * a)))
    img.paste(lay, (0, 0), lay)


def active_subs(sec):
    return [sb for sb in (SUBS if SUBS is not None else SB.get("subtitles", [])) if "start_s" in sb and sb["start_s"] <= sec < sb["end_s"]]


def subtitles(img, sec):
    """storyboard "subtitles" ({"start_s", "end_s", "lines"}; seconds of the movie, negative: in the opening; or {"sim_t",
    "for_s", "lines"}: from that simulation time, for that many seconds of the movie): the lines on
    at this moment, bottom centre, white with a black outline; fading in and out over fade_s (default 0.3 s). "_CJ" in a
    line: CJ as a subscript"""
    subs = active_subs(sec)
    if not subs:
        return
    k = H / 1440
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    f, fs_ = font(max(9, round(44 * k))), font(max(7, round(30 * k)))
    for sb in subs:
        fd = sb.get("fade_s", 0.3)
        a = max(0.0, min(1.0, (sec - sb["start_s"]) / fd if fd else 1, (sb["end_s"] - sec) / fd if fd else 1))
        a = max(a, 0.0) if fd else 1.0
        y = H - 144 * k + (2 - len(sb["lines"])) * 30 * k   # (two lines: as high as this; one: in their middle)
        kw = dict(fill=(255, 255, 255, int(255 * a)), stroke_width=max(2, round(5 * k)), stroke_fill=(0, 0, 0, int(230 * a)))
        for ln in sb["lines"]:
            parts = [(q[1:], fs_) if q.startswith("_") else (q, f) for q in re.split(r"(_[A-Za-z0-9]+)", ln) if q]
            if len(parts) == 1:
                d.text((W / 2, y), ln, font=f, anchor="mm", **kw)
            else:                                         # "L/L_CJ": the CJ written as a subscript (as in the lrat key)
                x = W / 2 - sum(d.textlength(q, font=g) for q, g in parts) / 2
                for q, g in parts:
                    d.text((x, y + (11 * k if g is fs_ else 0)), q, font=g, anchor="lm", **kw)
                    x += d.textlength(q, font=g)
            y += 60 * k
    img.paste(lay, (0, 0), lay)


def markers(img, ms, cam):
    """the opening's layer markers ({"text": [lines, the first bold], "radius_km", "angle_deg"}): a point on the outline of
    the layer of that radius (at angle_deg from the right, clockwise on the screen), a line to a box with the text. They
    stay where they are: the star is round and the opening's camera keeps its distance"""
    k = H / 1440
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    F = (H / 2) / np.tan(np.radians(cam["f"] / 2))
    fb, fr = font(max(8, round(34 * k))), font_reg(max(7, round(26 * k)))
    white = (255, 255, 255, 255)
    for m_ in ms:
        lines, R = m_["text"], float(m_["radius_km"])
        if R >= cam["d"]:
            continue
        rho = F * R / np.sqrt(cam["d"] ** 2 - R * R)      # the layer's outline on the frame [px]
        ca, sa = np.cos(np.radians(m_["angle_deg"])), np.sin(np.radians(m_["angle_deg"]))
        x, y = W / 2 + rho * ca, H / 2 + rho * sa
        p1 = (W / 2 + (rho + 46 * k) * ca, H / 2 + (rho + 46 * k) * sa)
        p2 = (p1[0] + 30 * k, p1[1])
        for w_, col in ((max(3, round(6 * k)), (0, 0, 0, 150)), (max(1, round(2 * k)), (255, 255, 255, 235))):
            d.line([(x, y), p1, p2], fill=col, width=w_, joint="curve")
        r_ = max(3, round(8 * k))
        d.ellipse([x - r_, y - r_, x + r_, y + r_], fill=white, outline=(0, 0, 0, 200), width=max(1, round(2 * k)))
        tw = max([d.textlength(lines[0], font=fb)] + [d.textlength(e, font=fr) for e in lines[1:]])
        pad, h1, h2 = 20 * k, 58 * k, 36 * k
        bh = h1 + h2 * (len(lines) - 1) + (6 * k if len(lines) > 1 else 0)
        bx, top = p2[0], p2[1] - h1 / 2
        d.rounded_rectangle([bx, top, bx + 2 * pad + tw, top + bh], radius=12 * k, fill=(8, 10, 16, 175), outline=(255, 255, 255, 110),
                            width=max(1, round(2 * k)))
        d.text((bx + pad, top + h1 / 2), lines[0], font=fb, fill=white, anchor="lm")
        for j, e in enumerate(lines[1:]):
            d.text((bx + pad, top + h1 + h2 * j + 14 * k), e, font=fr, fill=(235, 238, 242, 255), anchor="lm")
    img.paste(lay, (0, 0), lay)


CAPTION_W = 0.26                       # caption box: at most this much of the frame width (text wraps inside)


def active_captions(sec):
    return [cp for cp in SB.get("captions", []) if cp["start_s"] <= sec <= cp["end_s"]]


def captions(img, sec, yb=None):
    """the captions on at this moment, each in a box like the time's, in the bottom right corner (under the axes),
    right-aligned to the margin; fading in and out over fade_s; the later ones above the earlier"""
    cps = active_captions(sec)
    if not cps:
        return
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    m, p = int(0.025 * H), int(0.014 * H)
    yb = (H - m) if yb is None else yb                   # bottom of the next box (above the time and axes)
    for cp in cps:
        fd = cp.get("fade_s", 0.5)
        a = max(0.0, min(1.0, (sec - cp["start_s"]) / fd if fd else 1, (cp["end_s"] - sec) / fd if fd else 1))
        f = font_reg(max(8, int(cp.get("size", 0.026) * H)))
        lines, cur = [], ""
        for w_ in cp["text"].split():                     # wrap to the box width
            t = (cur + " " + w_).strip()
            if cur and d.textlength(t, font=f) > CAPTION_W * W - 2 * p:
                lines.append(cur)
                cur = w_
            else:
                cur = t
        lines.append(cur)
        txt = "\n".join(lines)
        x0, y0_, x1_, y1_ = d.multiline_textbbox((0, 0), txt, font=f, anchor="la", spacing=int(0.3 * f.size), align="left")
        box = (W - m - (x1_ - x0) - 2 * p, yb - (y1_ - y0_) - 2 * p, W - m, yb)
        d.rounded_rectangle(box, radius=p, fill=(0, 0, 0, int(150 * a)), outline=(255, 255, 255, int(110 * a)), width=max(1, H // 540))
        d.multiline_text((box[0] + p - x0, box[1] + p - y0_), txt, font=f, fill=(240, 240, 240, int(255 * a)), anchor="la",
                         spacing=int(0.3 * f.size), align="left")
        yb = box[1] - p                                   # the next caption above this one
    img.paste(layer, (0, 0), layer)


CACHE_DIR = "frame_cache"              # every panel ever rendered, kept and reused (any run, any trial): <key>.png + <key>.json
import hashlib
_md5 = lambda x: hashlib.md5(x.encode() if isinstance(x, str) else x).hexdigest()
TPL_MD5, SET_MD5 = _md5(TPL), _md5(json.dumps(SETTINGS, sort_keys=True))
import inspect
_src = lambda *fs: _md5("".join(f if isinstance(f, str) else inspect.getsource(f) for f in fs))
import final as _final
AMR_CODE = _src(Viewer, raw_fields, make_def, amr, amr_lrat, amr_shade, z64, WIRE, HOOK[1],   # what an AMR page is made by
                _final.suppress_lrat, _final.lrat_with_rule, _final.reduced_hot, _final.temp_hot, _final.cell_centres)
# versions of what draws a panel / the colorbars / a frame: bump one by hand ONLY when its picture changes
# (editing the script for anything else - guards, prints, scheduling - keeps every finished frame)
RENDER_CODE = "render-2"                 # 2: ray step back to the viewer's own (panels made at 1/8 cell are made again)
BARS_CODE = "bars-12"                     # 2: density in log10 (title, values, max); 3: units under the title;
                                        # 4: both bars from the settings (bounds, every layer, stop colours), dimmed strip,
                                        # the max line up to the bar's top, labels spread; 5: headroom above the colormap
                                        # (bar_headroom 0.06, the top layer's colour carried on); 6: tabs squeezed under the file's top as the viewer draws the layers; 7: (reverted); 8: colour = the fixed colormap at the value drawn; 9: no max line while squeezed; 10: (replaced); 11: the max line only while the maximum is above the top layer (both bars)
COMPOSE_CODE = "compose-8"              # 3: density bar top right, lrat key bottom left, time + axes bottom right;
                                        # 4: the colorbars drawn when the frame is composed (bars_data: no page opened);
                                        # 5: distance bar only 100, 500, 1000, 3000, 5000, 10000 or 20000 km;
                                        # 6: lrat key top (right of the temperature bar), distance bar bottom left;
                                        # 7: distance bar top centre, lrat key bottom left; subtitles, the opening's markers
BAR_CODE_TPL = bar_code(TPL)            # the viewer's colorbar code as ported (bars_data); a page with other code: refused


def _sig(p):
    """a file as an input: name, size, time (the same file moved elsewhere is still the same)"""
    if not p or not os.path.exists(p):
        return None
    st = os.stat(p)
    return [os.path.basename(p), st.st_size, int(st.st_mtime)]


def amr_sig(nm):
    """everything the AMR page of nm is made from"""
    return _md5(json.dumps([_sig(os.path.join(HTML_DIR, nm + "_cellcenter.html")), _sig(os.path.join(RAW_DIR, nm + "_cellcenter.html"))] +
                           [_sig(os.path.join(INPUT_DIR, f, f"{nm}_{f}.h5")) for f in FIELDS] +
                           [TPL_MD5, SET_MD5, AMR_CODE, {k: v for k, v in SB["intro"].items() if k.startswith(("grid", "wire", "block_line", "cell_line"))}],
                           default=str))


def _r(v):
    return round(float(v), 4) if isinstance(v, (float, np.floating)) else ({k: _r(x) for k, x in v.items()} if isinstance(v, dict) else
                                                                           [_r(x) for x in v] if isinstance(v, (list, tuple)) else v)


def frame_sig(st, i):
    """everything a finished frame depends on: its panels, its place in the video (captions), the overlay, the code.
    The colorbars: the file (panel_key: its viewer, its settings file), the fade (st), the settings, the overlay, BARS_CODE"""
    vis = lambda sd: st[sd] and st[sd]["x"] < W and st[sd]["x"] + st[sd]["w"] > 0
    return _md5(json.dumps([_r({k: v for k, v in st.items() if k != "t"}), panel_key("L", st)[0] if vis("L") else None,
                            panel_key("R", st)[0] if vis("R") else None,
                            [BARS_CODE, SET_MD5, lay_get(st["L"]["html"])] + ([IB_HAVE_CODE] if ib_parts(st["L"]["html"]) else [])
                            if vis("L") else None,
                            round(fnum(i) / FPS, 4), SB.get("overlay"), active_captions(fnum(i) / FPS), active_subs(fnum(i) / FPS),
                            W, H, COMPOSE_CODE] + ([["rulers", active_rulers(fnum(i) / FPS)]] if active_rulers(fnum(i) / FPS) else [])
                           + ([["credit", SB["credit"], CREDIT_S]] if CREDIT_S is not None and fnum(i) / FPS >= CREDIT_S else []) + ([["clock", clock_decimals(st)]] if clock_decimals(st) != 3 else []), sort_keys=True,
                           default=str))                  # (only the captions on in this frame: a new caption redoes its own frames)


def frame_ok(png, sig):
    """a frame made by this version from these inputs (a frame from an older version or other inputs is remade)"""
    try:
        if not os.path.exists(png):
            return False
        im = Image.open(png)
        if im.info.get("sig") == sig:                     # (the stamp is read without decoding the picture)
            return True
        return False
    except Exception:
        return False


def clean_partial():
    """what an interrupted run left half written (by processes that are not running any more)"""
    def dead(pid):
        try:
            os.kill(int(pid), 0)
            return False
        except (ProcessLookupError, ValueError):
            return True
        except PermissionError:
            return False
    n = 0
    for pat, rx in ((os.path.join(AMR_DIR, "*.part"), r"\.(\d+)\.part$"), (os.path.join(CACHE_DIR, "*", "*.*.png"), r"\.(\d+)\.png$"),
                    (os.path.join("frames_*", "*.part.png"), r"\.(\d+)\.part\.png$")):
        for p in glob.glob(pat):
            m = re.search(rx, p)
            if m and dead(m.group(1)) or (not m and p.endswith(".part.png")):
                os.remove(p)
                n += 1
    return n


import functools


@functools.lru_cache(maxsize=None)
def ready_of(html):
    """the GPU-ready twin of a final viewer (make_ready.py) if it was made from this very viewer (size, modification
    time); else None"""
    page = os.path.join(READY_DIR, os.path.relpath(html, HTML_DIR))
    try:
        src, st = json.load(open(page[:-len(".html")] + "_gpu/SOURCE")), os.stat(html)
        if src["size"] == st.st_size and src["mtime_ns"] == st.st_mtime_ns and os.path.exists(page):
            return page
    except (OSError, ValueError, KeyError):
        pass
    return None


def page_for(html):
    """the page a final viewer is rendered from: its ready twin if there is one, else itself"""
    return ready_of(html) or html


def file_sig(p):
    """a file as an input: its path inside the plot folder (not where the folder is: the same files on another machine,
    copied with their times, e.g. rsync -a, are the same input), size, time"""
    if not os.path.exists(p):
        return None
    st = os.stat(p)
    return [os.path.relpath(p), st.st_size, int(st.st_mtime)]


_JS = {}


def js_sig(p):
    """viewer_settings.js by its content (rewritten with the same settings = the same)"""
    if not os.path.exists(p):
        return None
    st = os.stat(p)
    k = (p, st.st_size, st.st_mtime_ns)
    if k not in _JS:
        _JS[k] = _md5(open(p, "rb").read())
    return _JS[k]


def sync_viewer_settings():
    """viewer_settings.js next to the final viewers made from the storyboard's settings file, exactly as make_html.py
    --settings does (its own code, final.py), written only where it differs: a settings change is applied here, never forgotten"""
    import final
    js = "window.VIEWER_SETTINGS=" + json.dumps(final.make_def(SETTINGS)) + ";\n"
    done = []
    for d in (HTML_DIR, IB_DIR):
        p = os.path.join(d, "viewer_settings.js")
        if os.path.isdir(d) and (not os.path.exists(p) or open(p, encoding="utf-8").read() != js):
            with open(p + ".part", "w", encoding="utf-8") as f:
                f.write(js)
            os.replace(p + ".part", p)
            done.append(p)
    return done


@functools.lru_cache(maxsize=1)
def _originals():
    """the original final viewers in HTML_DIR in time order (as make_inbetween.py pairs them: A and the next one, B)"""
    return sorted(glob.glob(os.path.join(HTML_DIR, "*_cellcenter.html")), key=filetime.sim_time)


def ib_parts(html):
    """an in-between (IB_DIR/<A>_ib<k>of<n>_cellcenter.html): its originals A, B and its place a = k / (n + 1) between them;
    anything else: None"""
    m = re.fullmatch(r"(.+)_ib(\d+)of(\d+)_cellcenter\.html", os.path.basename(html))
    if not m:
        return None
    A = os.path.join(HTML_DIR, m.group(1) + "_cellcenter.html")
    o = _originals()
    if A not in o or o.index(A) + 1 >= len(o):
        return None
    return A, o[o.index(A) + 1], int(m.group(2)) / (int(m.group(3)) + 1)


@functools.lru_cache(maxsize=4096)
def ib_have(html):
    """an in-between's data range per field for the HUD (max line, greyed tabs) and the detonation layers' test: its originals'
    ranges interpolated at its place a (None: not an in-between). An original's range is that of its codes: for the
    temperature the reduced (unsmoothed) one, above what the Gaussian leaves; an in-between's own range is only what its
    smoothed codes reach (10.09 against 9.98 at file 141), so its own would grey the 1e10 tab and drop the detonation
    layers every other data state. Read from the originals' pages (bars_src: a few KB, cached)"""
    q = ib_parts(html)
    if q is None:
        return None
    A, B, a = q
    hA, hB = bars_src(page_for(A))["have"], bars_src(page_for(B))["have"]
    return [[(1 - a) * x[0] + a * y[0], (1 - a) * x[1] + a * y[1]] for x, y in zip(hA, hB)]


IB_HAVE_CODE = "ib-have-1"              # in the frame signature of in-between frames: their HUD range from ib_have


@functools.lru_cache(maxsize=None)
def hot_file(html):
    """does this file's temperature reach the detonation layers (hot_layers min_log)? Read from its ready page (its data's
    range, a few lines); an in-between: its originals' (ib_have); without a ready twin: taken as yes"""
    ih = ib_have(html) if html.startswith(HTML_DIR) else None
    if ih is not None:
        return ih[0][1] >= HOT["min_log"] - 1e-6
    p = page_for(html) if html.startswith(HTML_DIR) else html
    if p == html:
        return True
    try:
        m = re.search(r'"lmax": ([-\d.eE+]+)', open(p, encoding="utf-8", errors="ignore").read())
        return m is None or float(m.group(1)) >= HOT["min_log"] - 1e-6
    except OSError:
        return True


STRANDS_CODE = "strands-applied-1"     # shot() waits until the strands are decoded and applied (1: before, a fast shot could
                                       # end before the async decode of their rule data: no strands at all, e.g. 141_ib08of16)


def file_number(html):
    """the original's number of a viewer (an in-between: its A's)"""
    return int(re.search(r"_(\d{6})(_ib\d+of\d+)?_cellcenter", os.path.basename(html)).group(1))


@functools.lru_cache(maxsize=None)
def has_strands(html):
    """does a viewer draw any strand (its strands' lines not empty)? Read from its end (mapped: its data is not read)"""
    import mmap
    try:
        with open(html, "rb") as fh:
            m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            k = m.rfind(b"const S=")
            return k >= 0 and not m[k + 8:k + 20].startswith(b'{"lines":[]')
        finally:
            m.close()
    except (OSError, ValueError):
        return True


def panel_key(side, st):
    """everything a panel image depends on -> (key, description); the same key = the same picture"""
    s = st[side]
    d = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "x"}
    d["cam"] = {k: round(v, 4) for k, v in s["cam"].items()}
    d.update(side=side, w=ev(s["w"]), h=ev(s.get("h", H)), passes=PASSES, rq=RQ, **({"rs": RS} if RS else {}), cpu=CPU, code=RENDER_CODE)
    if HOT and hot_file(s["html"] if side == "L" else os.path.join(HTML_DIR, s["src"] + "_cellcenter.html")):
        d["hot"] = HOT                                    # (only the files the detonation layers show in change)
    if side == "L":
        d["page"] = [file_sig(s["html"]),                 # the final viewer (data, viewer code) and the settings file next to it
                     js_sig(os.path.join(os.path.dirname(s["html"]), "viewer_settings.js"))]
        if ready_of(s["html"]):                           # rendered from its ready twin (the same data, read prepared)
            d["page"].append("ready")
        if lay_get(s["html"]):                            # layer_values.json: the values this file's layers are drawn at
            d["layers"] = lay_get(s["html"])
        if s.get("sb", 0) > 0.021 and file_number(s["html"]) <= LRAT_LAST_FILE and has_strands(s["html"]):
            d["strands"] = STRANDS_CODE                   # (panels with strands shown: drawn only once they are applied)
    else:
        nm = s["src"]
        d["page"] = amr_sig(nm)                            # the AMR page: its data, settings, template, code
    return _md5(json.dumps(d, sort_keys=True, default=str)), d


def cache_get(k, mode="RGB"):
    p = os.path.join(CACHE_DIR, k[:2], k + ".png")
    return Image.open(p).convert(mode) if os.path.exists(p) else None


def cache_has(k):
    return os.path.exists(os.path.join(CACHE_DIR, k[:2], k + ".png"))


def cache_put(k, d, img, secs):
    os.makedirs(os.path.join(CACHE_DIR, k[:2]), exist_ok=True)
    p = os.path.join(CACHE_DIR, k[:2], k)
    img.save(p + f".{os.getpid()}.png", compress_level=1)
    os.replace(p + f".{os.getpid()}.png", p + ".png")
    with open(p + ".json", "w") as f:
        json.dump(dict(d, render_s=round(secs, 2), made=time.strftime("%Y-%m-%d %H:%M:%S")), f, default=str)


PAGE_SLOTS = SLOTS                      # ranks with a file open (loading + rendering) at a time: 1 (8 h runs
                                        # without a problem). Loading a file is the heavy part (RAM, GPU memory); the other ranks
                                        # meanwhile do the CPU work (AMR pages, composing, PNGs) and wait their turn
# a rank's browser lives only during its GPU turn: opened in the turn, closed before the turn is handed on. An idle
# browser still holds GPU memory (~0.3 GB each), so browsers kept by waiting ranks filled the GPU while it did nothing.


def launch(p):
    """a browser on the NVIDIA GPU (full Chromium: the headless shell has no GPU); stops if it is not"""
    if CPU:
        return p.chromium.launch(headless=True, args=CPU_ARGS)
    b = p.chromium.launch(channel="chromium", headless=True, args=GPU_ARGS)
    pg = b.new_page()
    gpu = pg.evaluate("""() => { const g = document.createElement('canvas').getContext('webgl2');
        return g ? g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL) : 'no WebGL2'; }""")
    pg.close()
    if "NVIDIA" not in gpu:
        sys.exit(f"the browser is not on the NVIDIA GPU ({gpu}): stopped (it would take hours)")
    if not getattr(launch, "said", False):               # (once per rank: a browser is opened every turn)
        SP.say(f"browser on: {gpu}")
        launch.said = True
    return b


HOST = __import__("socket").gethostname().split(".")[0]


GPU_ID = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0]   # this rank's GPU (when each rank has its own): its
GPU_SEL = ["-i", GPU_ID] if GPU_ID.isdigit() else []                       # locks and its memory / temperature readings
def _gpu_uuid():                          # the GPU's own id: when each rank sees only its own GPU, it is 0 for every rank, so the
    try:                                  # number alone would put all GPUs of a machine under one lock
        return subprocess.run(["nvidia-smi", *GPU_SEL, "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=30).stdout.split()[0][-12:]
    except Exception:
        return GPU_ID
GPU_KEY = "" if "--cpu" in sys.argv else _gpu_uuid()


def lock_dir():
    """the GPU locks live on this machine (/tmp, or TMPDIR), not in the shared frame folder: each machine's GPU
    takes turns among its own ranks, and several machines (one GPU each) render side by side; job claims
    stay in the shared folder, so no frame is made twice"""
    d = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"storyboard_locks_{os.getuid()}_{QN}" + (f"_gpu{GPU_KEY}" if GPU_KEY else ""))
    os.makedirs(d, exist_ok=True)
    return d


def page_slot(solo=False):
    """wait for one of the PAGE_SLOTS slots; returns its (locked) file.  solo: wait for ALL slots (no other rank has
    a page open: the whole GPU and memory for a job that crashed)"""
    if solo:
        fs = []
        for k in range(PAGE_SLOTS):
            f = open(os.path.join(lock_dir(), f"page_slot_{k}"), "w")
            fcntl.flock(f, fcntl.LOCK_EX)
            fs.append(f)
        return fs
    if PAGE_SLOTS == 1:
        f = open(os.path.join(lock_dir(), "page_slot_0"), "w")   # the lock itself: free the moment it is let go
        fcntl.flock(f, fcntl.LOCK_EX)
        return f
    while True:                                          # --slots N: the first free one of N
        for k in range(PAGE_SLOTS):
            f = open(os.path.join(lock_dir(), f"page_slot_{k}"), "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return f
            except OSError:
                f.close()
        time.sleep(0.2)


def unlock(f):
    """let a lock file go (page_slot's, or the machine's next-in-line lock); None"""
    for lf in (f if isinstance(f, list) else [f] if f else []):
        fcntl.flock(lf, fcntl.LOCK_UN)
        lf.close()
    return None


VRAM_CAP_GB, TEMP_CAP_C, TEMP_RESUME_C = 7.0, 90, 85   # GPU guards: memory in use, temperature (pause until it cools)
def gpu_state():
    """(GB of GPU memory in use, °C) read now from nvidia-smi; None if it cannot be read (--cpu)"""
    if CPU:
        return None
    try:
        o = subprocess.run(["nvidia-smi", *GPU_SEL, "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.split(",")
        return float(o[0]) / 1024, float(o[1])
    except Exception:
        return None


def gpu_until(ok):
    """block until ok((GB, °C)) holds, on the GPU's own readings (nvidia-smi's stream, a reading as the driver gives it):
    no timer here, only the sensor"""
    p = subprocess.Popen(["nvidia-smi", *GPU_SEL, "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                         stdout=subprocess.PIPE, text=True)
    try:
        for line in p.stdout:
            try:
                g = (float(line.split(",")[0]) / 1024, float(line.split(",")[1]))
            except (ValueError, IndexError):
                continue
            if ok(g):
                return g
    finally:
        p.kill()
        p.wait()
    return None


def wait_vram(need_gb, rank):
    """before a page is opened: wait while the GPU memory in use plus this page's need would pass VRAM_CAP_GB"""
    g = gpu_state()
    if g is None or g[0] + need_gb <= VRAM_CAP_GB:
        return
    SP.doing("vram")
    SP.say(f"[rank {rank:>2}] waiting: GPU memory {g[0]:.1f} GB + ~{need_gb:.1f} GB for the next page > {VRAM_CAP_GB} GB cap")
    gpu_until(lambda g: g[0] + need_gb <= VRAM_CAP_GB)


def wait_cool(rank):
    """before a render: pause while the GPU is at or above TEMP_CAP_C, until it is back to TEMP_RESUME_C"""
    g = gpu_state()
    if g is None or g[1] < TEMP_CAP_C:
        return
    SP.doing("hot")
    SP.say(f"[rank {rank:>2}] GPU at {g[1]:.0f} °C (cap {TEMP_CAP_C}): pausing until {TEMP_RESUME_C} °C")
    g = gpu_until(lambda g: g[1] <= TEMP_RESUME_C)
    SP.say(f"[rank {rank:>2}] GPU back to {g[1] if g else '?'} °C: going on")


VRAM_NEED = {}                                            # GB of GPU memory a page took, by file size class (learnt)


def open_vram(browser, path, tries=0):
    """open_page (a final viewer: its ready twin if there is one), learning how much GPU memory the page took (wait_vram)"""
    g0 = gpu_state()
    pg = open_page(browser, page_for(path) if path.startswith(HTML_DIR) else path, tries,
                   html=path if path.startswith(HTML_DIR) else None)
    g1 = gpu_state()
    if g0 and g1:
        k = int(os.path.getsize(path) / 50e6)                 # per 50 MB of file (the viewer's size: its data)
        VRAM_NEED[k] = max(VRAM_NEED.get(k, 0), g1[0] - g0[0], 0.3)
    return pg


class gpu_turn:
    """only one rank renders at a time (the GPU is full anyway); loading and composing run side by side.
    No render starts while the GPU is too hot (wait_cool)."""
    def __init__(self, rank=0):
        self.rank = rank

    def __enter__(self):
        SP.doing("gpu")
        self.f = open(os.path.join(lock_dir(), "gpu_render"), "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        wait_cool(self.rank)
        SP.doing("render")

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


NPRE = 0                                # frames before the movie's frame 0 (storyboard "opening"), set in main(): frame i of
                                        # the run is number i - NPRE of the movie (the opening's: -NPRE .. -1; the ending's:
                                        # after the movie's last). The movie's own frames keep their numbers and names.


def fnum(i):
    return i - NPRE


def fpng(i):
    return os.path.join(FRAME_DIR, f"f_{fnum(i):06d}.png")


def extra_frames(FR):
    """frames outside the simulation's time (storyboard "opening", "ending"), before and after the movie's own:
    opening: "seconds" of the movie's first frame (its file, fades), the clock at t = 0, the camera turning into the
             movie's first camera at the pace it has right after the start (it starts that far back; one step per data
             state, as in the movie), at the first frame's distance (no zoom); "markers" drawn on them
    ending:  the movie's last frame fading to black over "fade_s" seconds (its panels: from the cache, nothing rendered)"""
    op, en = SB.get("opening") or {}, SB.get("ending") or {}
    pre, post = [], []
    if op.get("seconds", 0) > 0 and FR and FR[0]["L"]:
        curve, _ = camera_curve(PATH)
        a, b = curve(0.0), curve(0.25)
        raz, rel = (b["az"] - a["az"]) / 0.25, (b["el"] - a["el"]) / 0.25
        c0 = FR[0]["L"]["cam"]
        for num in range(-int(round(op["seconds"] * FPS)), 0):
            m0 = (num // HOLD) * HOLD if isinstance(HOLD, int) else num
            back = -m0 / FPS                              # seconds before the movie's first frame
            cam = dict(c0, az=c0["az"] - raz * back, el=max(-89.0, min(89.0, c0["el"] - rel * back)))
            pre.append(dict(L=dict(FR[0]["L"], cam=cam), R=None, B=None, t="0.0", X=dict(kind="opening", markers=op.get("markers"))))
    if en.get("fade_s", 0) > 0 and FR and not UNTIL:
        n = int(round(en["fade_s"] * FPS))
        post = [dict(FR[-1], X=dict(kind="ending", dim=round(1 - k / n, 5))) for k in range(1, n + 1)]
    return pre, post


PRE_CHUNK = 12                          # the opening's frames per job


def write_frame(i, st, li, ri):
    """compose frame i and write its PNG (under a .part name, then renamed: a frame is there whole or not at all); its
    colorbars drawn here (bars_img: no page)"""
    SP.doing("compose")
    img = compose(st, li, ri, fnum(i) / FPS, bars_img(st["L"]) if li is not None else None)
    png = fpng(i)
    meta = PngInfo()
    meta.add_text("sig", frame_sig(st, i))
    img.save(png + f".{os.getpid()}.part.png", compress_level=1, pnginfo=meta)
    os.replace(png + f".{os.getpid()}.part.png", png)
    SP.frame_done(i)


def timeline_once(rank, comm):
    """the timeline, worked out once: rank 0 reads it from TIMELINE_FILE if it was made from the same inputs (storyboard,
    camera path, settings, the viewers' files, burn sizes, this script), else works it out and saves it; every rank gets
    rank 0's copy (the others no longer work it out each for themselves)"""
    import pickle
    out = None
    if rank == 0:
        sig = lambda q: [q, os.path.getsize(q), int(os.path.getmtime(q))] if os.path.exists(q) else None
        key = lambda: _md5(json.dumps([SB, PATH, SETTINGS, W, H, FPS, sig(os.path.abspath(__file__)), sig("burn_extent.json"),
                                       [sig(q) for d_ in (HTML_DIR, IB_DIR) for q in sorted(glob.glob(os.path.join(d_, "*_cellcenter.html")))]],
                                      sort_keys=True, default=str))
        tf = f".timeline_{QN}.pkl"
        try:
            with open(tf, "rb") as f_:
                k_, out = pickle.load(f_)
            out = out if k_ == key() else None
        except Exception:
            out = None
        if out is None:
            t_ = time.time()
            out = timeline()
            with open(tf + ".part", "wb") as f_:              # (its inputs as they are now: burn sizes it may have added)
                pickle.dump((key(), out), f_, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tf + ".part", tf)
            SP.say(f"timeline worked out in {time.time() - t_:.0f} s (saved in {tf} for the next run)")
        else:
            SP.say(f"timeline read from {tf} (same inputs as the last run)")
    return comm.bcast(out, root=0)


def short_why(ex):
    """a failure's reason on the screen: the GPU's allocation failure by name, a page error by its first line"""
    first = (str(ex).splitlines() or [""])[0]
    if "allocAtlas" in str(ex):
        return "GPU memory (allocAtlas)"
    if type(ex).__module__.startswith("playwright"):
        return "page error: " + first
    return f"{type(ex).__name__}: {first}"


def label_of(FR, i):
    """the file a frame is made from, as the per-job line names it (000128, 000736_ib01of03)"""
    h = (FR[i]["L"] or {}).get("html", "") or ""
    return os.path.basename(h).replace("_cellcenter.html", "").split("plt_cnt_")[-1]


def main():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    def abort_all(t_, v_, tb_):                         # an error in one rank ends the whole run (the others would
        SP.error(t_, v_)                                 # otherwise wait for it forever)
        sys.__excepthook__(t_, v_, tb_)
        sys.stdout.flush()
        comm.Abort(1)
    sys.excepthook = abort_all
    if size < 2:
        sys.exit("run it with mpirun -n <num> (num >= 2)")
    os.makedirs(FRAME_DIR, exist_ok=True)
    claims = os.path.join(FRAME_DIR, "claims")
    if rank == 0:
        SP.reset()                                       # --live: the old state away, the log made new, the screen's terminal
        shutil.rmtree(claims, ignore_errors=True)
        os.makedirs(claims)
        cpj = SB["camera_path"]                           # camera_path.js beside it: the camera editor opens it by itself
        js_ = "window.CAMERA_PATH=" + json.dumps(PATH) + ";\n"
        cjs = os.path.join(os.path.dirname(cpj) or ".", "camera_path.js")
        if not os.path.exists(cjs) or open(cjs).read() != js_:
            open(cjs + ".part", "w").write(js_)
            os.replace(cjs + ".part", cjs)
        for p in sync_viewer_settings():
            SP.say(f"{p}: brought up to {SB['settings']} (the viewers' layers, colours, look)")
        for lk in glob.glob(os.path.join(AMR_DIR, "*.lock")):   # AMR pages being made by a run that is not running now
            os.remove(lk)
        n = clean_partial()
        if n:
            SP.say(f"removed {n} half-written files of an interrupted run (they are made again)", note=True)
    comm.Barrier()
    SP.start(rank, size, HOST)
    T0 = time.time()
    FR = timeline_once(rank, comm)
    if DUMP_LAYERS:                                       # every viewer of the movie: the values its layers are drawn at now
        if rank == 0:
            hs = sorted({f["L"]["html"] for f in FR if f.get("L")})
            out = {lay_key(h): drawn_layers(h) for h in hs}
            open(LAYER_FILE + ".part", "w").write(json.dumps(out, indent=0, sort_keys=True))
            os.replace(LAYER_FILE + ".part", LAYER_FILE)
            print(f"{LAYER_FILE}: {len(out)} viewers (edit it; the next run draws every listed file's layers at its values)")
        comm.Barrier()
        sys.exit(0)
    global ONLY, NPRE
    resolve_subs(FR)                                      # (the subtitles given by simulation time: their frames)
    resolve_rulers(FR)
    if SB.get("credit") and SUBS:                         # (the credit line: from half way through the last subtitle)
        global CREDIT_S
        CREDIT_S = round((SUBS[-1]["start_s"] + SUBS[-1]["end_s"]) / 2, 4)
    FR = clock_pop(FR)                                    # (the clock's fine decimals: coming out, going back in)
    PRE, POST = extra_frames(FR)                          # storyboard "opening" / "ending": before and after the movie's own
    NPRE = len(PRE)
    FR = PRE + FR + POST
    if ONLY:                                              # (--only, make_snapshots.py: the movie's frame numbers)
        ONLY = {i + NPRE for i in ONLY}
    RNG = list(range(len(FR)))
    RSET = set(RNG)
    if ESTIMATE:                                          # N frames evenly over the movie (real frames: kept)
        ONLY = {round(k * (len(FR) - 1) / max(ESTIMATE - 1, 1)) for k in range(ESTIMATE)}
    hosts = comm.gather(HOST, root=0)
    if rank == 0:
        from collections import Counter
        hc = Counter(hosts[1:])                            # (rank 0 coordinates, it does not render)
        SP.say(f"workers on {len(hc)} machine{'s' if len(hc) > 1 else ''} (one GPU each, rendering side by side): " +
              ", ".join(f"{h_} {n_} rank{'s' if n_ > 1 else ''}" for h_, n_ in sorted(hc.items())))
        SP.say(f"{len(FR)} frames ({len(FR) / FPS:.1f} s at {FPS} fps), {W} x {H}, {PASSES} passes, "
              f"{size - 1} worker ranks{', SOFTWARE rendering' if CPU else ''}")
        hs = sorted({FR[i]["L"]["html"] for i in RSET if FR[i]["L"]})
        nr = sum(bool(ready_of(h)) for h in hs)
        if LIVE:                                           # the screen's totals (--live only)
            tgt = [i for i in RNG if i in RSET and ((i in ONLY) if ONLY else True)]
            SP.coord(len(tgt), [i for i in tgt if frame_ok(fpng(i), frame_sig(FR[i], i))])
        SP.say(f"viewers: {nr} of {len(hs)} rendered from {READY_DIR} (ready data)" +
              (f"; {len(hs) - nr} from {HTML_DIR} itself (no up-to-date ready twin: run make_ready.py)" if nr < len(hs) else ""))
        miss = [os.path.basename(h).replace("_cellcenter.html", "").split("plt_cnt_")[-1] for h in hs if not ready_of(h)]
        if miss:                                           # on the screen: a big viewer without its twin loads very slowly or hangs
            SP.say(f"WARNING: {len(miss)} viewer(s) without a ready twin (slow load, may hang): {', '.join(miss[:8])}"
                   f"{' ...' if len(miss) > 8 else ''} -> run make_ready.py first", note=True)
    # jobs: runs of frames with the same files open
    jobs, s = [], 0
    for i in range(1, len(FR) + 1):
        same_r = (FR[i]["R"] or {}).get("src") == (FR[s]["R"] or {}).get("src") if i < len(FR) else False
        if i == len(FR) or not same_r or (not FR[s]["R"] and (FR[i]["L"] or {}).get("html") != (FR[s]["L"] or {}).get("html")) or \
                (i <= NPRE and (i == NPRE or i % PRE_CHUNK == 0)):   # (the opening: one file, every frame its own camera: in pieces,
                                                                    # for all the GPUs; and apart from the movie's first job)
            jobs.append((s, i))
            s = i
    from playwright.sync_api import sync_playwright
    JT = []                                               # per job: frames, load, render, picture seconds (--estimate)
    done, fails, T = 0, 0, dict(prep=0.0, slot=0.0, load=0.0, gpu_wait=0.0, render=0.0, grab=0.0, cached=0.0, compose=0.0)
    if rank > 0:
        with sync_playwright() as p:
            browser = None
            deck = held = None                           # this machine's "next in line" lock; a GPU turn held for the next free job
            queue = [(j, a, b, 0) for j, (a, b) in enumerate(jobs)]
            skips = 0                                    # jobs put back in a row (their AMR page made by another rank)
            while queue:
                j, a, b, tries = queue.pop(0)
                todo = [i for i in range(a, b) if i in RSET and ((i in ONLY) if ONLY else True) and
                        not frame_ok(fpng(i), frame_sig(FR[i], i))]
                if not todo:
                    continue
                cf = os.path.join(claims, f"{j:05d}")
                if tries == 0 and os.path.exists(cf):    # (another rank has it: no wait for a turn for it)
                    continue
                t0 = tt = time.time()
                lab = label_of(FR, a)
                T0j = dict(T)                            # this job's own seconds per stage (printed with it)
                rts = []                                 # render seconds of each of its frames (the viewer panel)

                def lap(k):
                    nonlocal tt
                    T[k] += time.time() - tt
                    tt = time.time()
                Rsrc = next((FR[i]["R"]["src"] for i in todo if FR[i]["R"]), None)
                need_r = any(FR[i]["R"] and FR[i]["R"]["x"] < W and not cache_has(panel_key("R", FR[i])[0]) for i in todo)
                need_l = any(FR[i]["L"] and FR[i]["L"]["x"] + FR[i]["L"]["w"] > 0 and not cache_has(panel_key("L", FR[i])[0]) for i in todo)
                gpu = need_l or need_r                   # a panel to render: a page and the GPU; else composing only (no browser)
                if Rsrc and need_r and not COMPOSE_ONLY and not os.path.exists(amr_out(Rsrc)):
                    lk = amr_out(Rsrc) + ".lock"         # its AMR page not made yet: ONE rank (of all machines) makes it, before
                    try:                                 # and outside any GPU turn (CPU work); the others take other jobs
                        os.close(os.open(lk, os.O_CREAT | os.O_EXCL))
                    except FileExistsError:
                        queue.append((j, a, b, tries))
                        skips += 1
                        if skips > len(queue):           # nothing but pages being made elsewhere: wait a little
                            time.sleep(2)
                            skips = 0
                        continue
                    deck, held = unlock(deck), unlock(held)   # (the machine's GPU turn to its other ranks meanwhile)
                    SP.doing("prep", "AMR " + Rsrc[-6:])
                    try:
                        amr(Rsrc, False)
                    finally:
                        try:
                            os.remove(lk)
                        except OSError:
                            pass
                    lap("prep")
                skips = 0
                turn = gpu and tries == 0 and not COMPOSE_ONLY   # a render job is claimed only once this machine's GPU is ours:
                if not turn:                             # no claimed job waits behind its machine's ranks while another machine's GPU
                    deck, held = unlock(deck), unlock(held)   # is free (that machine takes it). A job without a render, a retry
                if turn and held is None:                # or --compose-only: claimed (or kept) at once, as before
                    if deck is None:                     # next in line on this machine (one rank): it prepares the next free
                        SP.doing("queue")                # job while the GPU is busy, the others wait holding nothing
                        deck = open(os.path.join(lock_dir(), "page_deck"), "w")
                        fcntl.flock(deck, fcntl.LOCK_EX)
                        if os.path.exists(cf):           # taken by another machine while this rank waited
                            continue
                        SP.doing("deck")
                        t0 = tt = time.time()
                if tries == 0 and not turn:
                    try:
                        os.close(os.open(cf, os.O_CREAT | os.O_EXCL))
                    except FileExistsError:
                        continue
                    SP.job(a, b, lab, len(todo))
                if gpu and COMPOSE_ONLY:
                    fails += 1
                    SP.say(f"[rank {rank:>2} {HOST}] frames {a}-{b - 1}: a panel to render (--compose-only: left for a run on a GPU)")
                    SP.doing("left")
                    SP.job_failed(a, b, lab, "left", "a panel to render: --compose-only (a GPU run)", True)
                    continue
                apath = amr(Rsrc, False)[0] if Rsrc and need_r else None   # CPU work, before the GPU (on deck: beside the
                if gpu and browser is None:              # running turn). The browser started before the turn (0.5 s the GPU need not wait)
                    for k in range(3):                   # a browser that fails to start (a storage hiccup on this machine: SIGBUS
                        try:                             # reading chrome) is tried again; never stops the other ranks
                            browser = launch(p)
                            break
                        except Exception as ex:
                            SP.say(f"[rank {rank:>2} {HOST}] browser did not start ({type(ex).__name__}: {str(ex).splitlines()[0][:120]}); "
                                  f"{'again in 10 s' if k < 2 else 'this rank stops rendering (the other ranks go on; the next run makes its frames)'}", note=True)
                            time.sleep(10) if k < 2 else None
                    if browser is None:
                        fails += 1
                        break
                lap("prep")
                if turn:
                    if held is None:
                        held = page_slot()               # files open in a browser: at most PAGE_SLOTS ranks (VRAM)
                        deck = unlock(deck)              # the next rank of this machine comes on deck
                    need = max(VRAM_NEED.values()) if VRAM_NEED else 1.5      # GB a page took on the GPU (learnt; first guess 1.5)
                    wait_vram(need, rank)                # and no new page while the GPU memory is near the cap
                    try:                                 # the claim, now that the GPU is this rank's
                        os.close(os.open(cf, os.O_CREAT | os.O_EXCL))
                    except FileExistsError:              # another machine took it meanwhile: the turn kept for the next free job
                        lap("slot")
                        continue
                    lock, held = held, None
                    SP.job(a, b, lab, len(todo))
                else:
                    lock = page_slot(solo=tries > 0) if gpu else []   # a retry: alone on the GPU (all slots)
                    if gpu:
                        need = max(VRAM_NEED.values()) if VRAM_NEED else 1.5
                        wait_vram(need, rank)
                lap("slot")
                pend = []                                # frames rendered, composed after the turn
                try:
                    Lp = Rp = None
                    lk = rk = None
                    Li = Ri = None
                    for i in todo:
                        st = FR[i]
                        li = ri = None
                        if st["L"] and st["L"]["x"] + st["L"]["w"] > 0:
                            k, d = panel_key("L", st)
                            if k != lk:
                                Li, lk = cache_get(k), k
                                if Li is None:
                                    if Lp is not None and Lp.path != st["L"]["html"]:   # next in-between: its own page
                                        Lp.close()
                                        Lp = None
                                    if Lp is None:
                                        if browser is None:
                                            browser = launch(p)
                                        SP.doing("load", label_of(FR, i))
                                        Lp = open_vram(browser, st["L"]["html"], tries)
                                        Lp.path = st["L"]["html"]
                                        lap("load")
                                    with gpu_turn(rank):
                                        lap("gpu_wait")
                                        t1 = time.time()
                                        shot(Lp, st["L"], False)
                                        rts.append((time.time() - t1, SHOT_T.get("resize", 0.0)))
                                        lap("render")
                                    Li = grab(Lp)
                                    cache_put(k, d, Li, time.time() - t1)
                                    lap("grab")
                                else:
                                    lap("cached")
                            li = Li
                        if st["R"] and st["R"]["x"] < W:
                            k, d = panel_key("R", st)
                            if k != rk:
                                Ri, rk = cache_get(k), k
                                if Ri is None:
                                    if Rp is None:
                                        if browser is None:
                                            browser = launch(p)
                                        apath = apath or amr(Rsrc, False)[0]
                                        SP.doing("load", "AMR " + str(Rsrc)[-6:])
                                        Rp = open_vram(browser, apath, tries)
                                        Rp.path = apath
                                        lap("load")
                                    with gpu_turn(rank):
                                        lap("gpu_wait")
                                        t1 = time.time()
                                        shot(Rp, st["R"], True)
                                        lap("render")
                                    Ri = grab(Rp)
                                    cache_put(k, d, Ri, time.time() - t1)
                                    lap("grab")
                                else:
                                    lap("cached")
                            ri = Ri
                        if st["t"] is None:
                            st["t"] = str(sim_time(st["L"]["html"]))
                        pend.append((i, st, li, ri))
                        if len(pend) > 12:               # (a long job: no more than 12 pictures held in memory)
                            write_frame(*pend.pop(0))
                            lap("compose")
                            done += 1
                    for pg in (Lp, Rp):
                        if pg:
                            pg.close()
                    if browser:                          # its GPU memory back before the next rank's turn (a browser kept
                        browser.close()                  # open holds GPU memory: the machine's ranks then all wait on it)
                        browser = None
                except Exception as ex:                  # one job failing never stops the run: noted, its frames
                    if tries < 2 and not isinstance(ex, DATA_ERRORS):   # crashed (GPU, browser): again right away, alone on
                                                                          # the GPU, fresh browser; a data error is not retried
                        queue.insert(0, (j, a, b, tries + 1))
                        SP.say(f"[rank {rank:>2}] frames {a}-{b - 1} crashed ({type(ex).__name__}: {str(ex)[:500]}); "
                              f"retry {tries + 1}/2 alone on the GPU")
                        SP.job_failed(a, b, lab, f"retry {tries + 1}/2", short_why(ex), False)
                        for nm, pg_ in (("viewer", Lp), ("AMR", Rp)):     # which page was open, how big its files are
                            pth = getattr(pg_, "path", None) if pg_ else None
                            SP.say(f"[rank {rank:>2}]   {nm} page: {pth or ('open' if pg_ else 'not open')}")
                        L0 = (FR[a]["L"] or {}).get("html")
                        SP.say(f"[rank {rank:>2}]   viewer {L0} {(f'{os.path.getsize(L0) / 1e6:.1f} MB' if L0 and os.path.exists(L0) else 'MISSING')}; "
                              f"AMR src {Rsrc}; AMR page {apath} "
                              f"{(f'{os.path.getsize(apath) / 1e6:.1f} MB' if apath and os.path.exists(apath) else 'MISSING')}")
                    else:
                        fails += 1
                        SP.say(f"[rank {rank:>2}] frames {a}-{b - 1} FAILED {tries + 1} time{'s' if tries else ''} ({type(ex).__name__}: {str(ex)[:500]}); "
                              f"the next run makes them")
                        SP.job_failed(a, b, lab, "FAILED", short_why(ex), True)
                    for pg in (Lp, Rp):
                        try:
                            pg and pg.close()
                        except Exception:
                            pass
                    try:
                        browser and browser.close()
                    except Exception:
                        pass
                    browser = None                        # a fresh browser for the next job
                    continue
                finally:
                    for lf in (lock if isinstance(lock, list) else [lock]):
                        fcntl.flock(lf, fcntl.LOCK_UN)
                        lf.close()
                for x in pend:                           # the GPU is free for the next rank: compose + PNGs now
                    write_frame(*x)
                    done += 1
                lap("compose")
                dj = {k: T[k] - T0j[k] for k in T}
                JT.append((len(todo), dj["load"], dj["render"] + dj["gpu_wait"], dj["grab"]))
                SP.say(f"[rank {rank:>2} {HOST}] frames {a}-{b - 1}: {len(todo)} in {time.time() - t0:.0f} s  "
                      f"({os.path.basename((FR[a]['L'] or {}).get('html', '') or '').replace('_cellcenter.html', '').split('plt_cnt_')[-1]}{(' + AMR ' + Rsrc[-6:]) if Rsrc else ''})  "
                      f"prep {dj['prep']:.1f}, waited {dj['slot']:.0f} | on the GPU turn: load {dj['load']:.1f}, render {dj['render'] + dj['gpu_wait']:.1f}, "
                      f"picture {dj['grab']:.1f}, compose+PNG {dj['compose']:.1f} s" +
                      (f"  (render per frame: {', '.join(f'{x:.1f}' + (f' of which resize {r_:.1f}' if r_ > 0.05 else '') for x, r_ in rts)})"
                       if rts else ""))
            deck, held = unlock(deck), unlock(held)   # (a rank that stops: the other ranks of its machine go on)
            if browser:
                browser.close()
    SP.finish()
    JA = comm.gather(JT, root=0)
    SP.end()                                              # --live: the terminal back (rank 0), the summary below it
    if ESTIMATE:
        if rank == 0:
            js = [x for l_ in JA for x in l_ if x[2] > 0]          # (jobs whose panels came from the cache: not counted)
            nfr = sum(x[0] for x in js)
            if nfr:
                fr_s = sum(x[2] + x[3] for x in js) / nfr                     # GPU turn per frame: render + picture
                pg_s = sum(x[1] for x in js) / len(js)                        # per page: loading it
                npg = sum(1 for a_, b_ in jobs if any(FR[i]["L"] or FR[i]["R"] for i in range(a_, b_)))
                tot_s = len(FR) * fr_s + npg * pg_s
                SP.say(f"estimate from {nfr} frames spread over the movie: {fr_s:.2f} s per frame on the GPU (render "
                      f"{sum(x[2] for x in js) / nfr:.2f} + picture {sum(x[3] for x in js) / nfr:.2f}), {pg_s:.2f} s to load a page;"
                      f" the movie: {len(FR)} frames x {fr_s:.2f} s + {npg} pages x {pg_s:.2f} s = {tot_s / 3600:.2f} h "
                      f"(one GPU; composing runs beside it)")
        comm.Barrier()
        return
    TT = comm.reduce(np.array([T[k] for k in T]), root=0)
    if rank == 0 and TT is not None and TT.sum() > 0:
        SP.say("where the time went (all ranks): " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in zip(T, TT)) +
              f".  GPU busy {TT[4] / max(time.time() - T0, 1):.0%} of the run (render is the GPU part; the rest is CPU or waiting)")
    tot = comm.reduce(done, root=0)
    nf = comm.allreduce(fails)
    if nf:                                                # not finished: no video yet; the next run makes the rest
        if rank == 0:
            SP.say(f"{nf} job(s) failed this run: run again (frames made are kept)")
        comm.Barrier()
        sys.exit(3)
    comm.Barrier()
    if rank == 0 and MAKE_VIDEO and not ONLY:              # (--only: stills for a review, the video is left as it is)
        seq = os.path.join(FRAME_DIR, "seq")
        shutil.rmtree(seq, ignore_errors=True)
        os.makedirs(seq)
        last, k = None, 0
        for i in RNG:
            png = os.path.abspath(fpng(i))
            if os.path.exists(png):
                last = png
            if last:
                os.symlink(last, os.path.join(seq, f"m_{k:06d}.png"))
                k += 1
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(seq, "m_%06d.png"),
                        "-c:v", "libx264", "-preset", "slow", "-crf", str(CRF), "-pix_fmt", "yuv420p", "-movflags", "+faststart", VIDEO], check=True)
        SP.say(f"-> {VIDEO}: {k} frames, {k / FPS:.1f} s; {tot} rendered in {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
