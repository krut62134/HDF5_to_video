#!/usr/bin/env python3
"""
retime.py
The camera path and storyboard moved from one run's file numbers to another run's: the movie stays at the same
SIMULATION TIMES (camera and events), whatever the new run's file spacing.

  old sim time -> movie time   from the old keyframes (time_s, their cumulative frames), linear within each old gap
  new keyframe per new file    at its movie time: the old camera curve's value and slope there (make_storyboard.py's
                               camera_curve), and every node of the old curve inside its gap as a movie point (value +
                               slope): the new pchip curve is the old one
  frames                       movie frames between consecutive new files, cumulative rounding (the total is kept)
  storyboard                   every file number (*_file, snapshots' "file") -> the new file nearest in time to the old one
  past the old path's end      the old end camera held, the old last gap's frames per second of simulation time

Usage:  python3 retime.py OLD_camera_path.json OLD_storyboard.json html_gpu/      (from the plot folder)
Writes camera_path.json and storyboard.json here; the ones there before are kept as *.old_numbering.json (an existing
backup is never overwritten). Run it after make_html.py (the new viewers give the new file times), before make_inbetween.py.
"""
import glob, json, os, sys
import numpy as np

LRAT_LAST_FILE = 165                   # as in the other scripts (not changed here: only reported)


from filetime import sim_time          # as make_inbetween.py (original 000000: FIRST_FILE_TIME)


def name_of(path):
    return os.path.basename(path)[:-len("_cellcenter.html")]


# ---------------------------------------------------------------- make_storyboard.py's camera curve, line for line
# (added only: the derivative df and the nodes x, y, d on each channel's function, the functions on cam)
def pchip(x, y, dfix):
    n, sgn = len(x), np.sign
    if n == 1:
        f = lambda t: y[0]
        f.df, f.x, f.y, f.d = (lambda t: 0.0), list(x), list(y), [0.0]
        return f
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

    def df(t):                                             # d f / d t (added)
        k = min(max(int(np.searchsorted(x, t, "right")) - 1, 0), n - 2)
        hh = h[k]
        s = (t - x[k]) / hh
        return ((6 * s ** 2 - 6 * s) * y[k] + (3 * s ** 2 - 4 * s + 1) * hh * d[k] + (-6 * s ** 2 + 6 * s) * y[k + 1]
                + (3 * s ** 2 - 2 * s) * hh * d[k + 1]) / hh
    f.df, f.x, f.y, f.d = df, list(x), list(y), d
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
    cam.fn, cam.X = fn, X                                  # (added)
    return cam, dict(zip([k["file"] for k in keys], cum))


# ---------------------------------------------------------------- retiming
def num(nm):
    return int(nm[-6:])


def wrap(a):                                               # the editor's mod(a + 180, 360) - 180
    return (a + 180) % 360 - 180


def cam_json(v):
    return dict(azimuth_deg=v["az"], elevation_deg=v["el"], roll_deg=v["ro"], distance_km=float(np.exp(v["ld"])),
                fov_deg=v["f"], look_at_km=[v["tx"], v["ty"], v["tz"]])


def retime(old, html_dir):
    keys, fps = old["keyframes"], old["movie_fps"]
    ot = np.array([k["time_s"] for k in keys], float)
    ocum = np.cumsum([0] + [old["frames"][k["file"]] for k in keys[:-1]]).astype(float)   # movie frames at each old file
    u = np.r_[np.diff(ot) > 0, True]                       # equal times: the last of them (strictly increasing for interp)
    xt, xf = ot[u], ocum[u]
    g = np.nonzero(np.diff(xt) > 0)[0][-1]
    rate = (xf[g + 1] - xf[g]) / (xt[g + 1] - xt[g])       # the old last gap's movie frames per second of simulation time

    def frames_at(t):                                      # old sim time -> old movie frames (not rounded)
        if t > xt[-1]:
            return xf[-1] + (t - xt[-1]) * rate
        return float(np.interp(t, xt, xf))                 # (before the first file: clamped)

    CAM, _ = camera_curve(old)
    FN, Xn = CAM.fn, np.array(CAM.X)
    m_end = Xn[-1]

    def old_at(mt):                                        # the old curve's values and slopes (held past its end)
        if mt > m_end + 1e-9:
            return {c: FN[c].y[-1] for c in CH}, {c: 0.0 for c in CH}
        mt = max(mt, Xn[0])
        return {c: float(FN[c](mt)) for c in CH}, {c: float(FN[c].df(mt)) for c in CH}

    files = sorted(((sim_time(p), name_of(p)) for p in glob.glob(os.path.join(html_dir, "*_cellcenter.html"))),
                   key=lambda x: (x[0], x[1]))
    if len(files) < 2:
        sys.exit(f"fewer than 2 viewers in {html_dir}")
    nt = np.array([t for t, _ in files])
    names = [nm for _, nm in files]
    cum = [int(round(frames_at(t))) for t in nt]           # cumulative rounding: the total is kept
    cum = [int(c) for c in np.maximum.accumulate(cum)]
    frames = {nm: cum[i + 1] - cum[i] for i, nm in enumerate(names[:-1])}
    frames[names[-1]] = old["frames"][keys[-1]["file"]]   # the last file: as the old last (the editor gives it one)
    near_old = lambda t: keys[int(np.argmin(np.abs(ot - t)))]

    nkeys, cams = [], {}
    for i, nm in enumerate(names):
        mt = cum[i] / fps
        v, sl = old_at(mt)
        k = {kk: vv for kk, vv in near_old(nt[i]).items()
             if kk not in ("file", "time_s", "camera", "movie_slopes", "movie_points", "slopes")}   # ("hidden" etc.)
        k = dict(file=nm, time_s=float(nt[i]), **k, movie_slopes=sl)
        if i + 1 < len(names):                             # the old curve's nodes inside this gap: value + slope
            m1 = cum[i + 1] / fps
            j = [q for q in range(len(Xn)) if mt + 1e-7 < Xn[q] < m1 - 1e-7]
            if j:
                k["movie_points"] = [[float(Xn[q] - mt)] + [float(FN[c].y[q]) for c in CH] + [float(FN[c].d[q]) for c in CH]
                                     for q in j]
        k["camera"] = cam_json(v)
        nkeys.append(k)
        c = cam_json(v)
        cams[nm] = dict(c, azimuth_deg=wrap(c["azimuth_deg"]), roll_deg=wrap(c["roll_deg"]))

    pb = old.get("playback")                               # the editor's speed chart: log-linear in simulation time
    if pb:
        tt = {k["file"]: k["time_s"] for k in keys}
        pt = np.array([tt[p["file"]] for p in pb if p["file"] in tt])
        pv = np.log([p["sim_s_per_movie_s"] for p in pb if p["file"] in tt])
        ph = [p["hidden"] for p in pb if p["file"] in tt]
        pu = np.r_[np.diff(pt) > 0, True]
        new_pb = [dict(file=nm, sim_s_per_movie_s=float(np.exp(np.interp(nt[i], pt[pu], pv[pu]))),
                       hidden=ph[int(np.argmin(np.abs(pt - nt[i])))])
                  for i, nm in enumerate(names[:-1]) if nt[i + 1] > nt[i]]
    out = dict(old, cameras=cams, frames=frames, keyframes=nkeys)
    if pb:
        out["playback"] = new_pb
    info = dict(names=names, nt=nt, cum=cum, rate=rate, t_end=float(xt[-1]), m_end=m_end,
                beyond=[nm for nm, t in zip(names, nt) if t > xt[-1]], old_num_t={num(k["file"]): k["time_s"] for k in keys})
    return out, info


def new_file_for(t, info):                                 # the new file nearest in time (ties: the lower number)
    nt = info["nt"]
    j = min(range(len(nt)), key=lambda q: (abs(nt[q] - t), num(info["names"][q])))
    return num(info["names"][j]), float(nt[j])


def retime_story(sb, info):
    sb = json.loads(json.dumps(sb))
    changes, missing = [], []

    def fix(d, where, key):
        k = d[key]
        if k not in info["old_num_t"]:
            missing.append(f"{where}: file {k} is not in the old camera path (kept)")
            return
        t = info["old_num_t"][k]
        n, tn = new_file_for(t, info)
        changes.append((where, k, t, n, tn))
        d[key] = n

    def walk(d, where):
        if isinstance(d, dict):
            for key, v in d.items():
                w = f"{where}.{key}" if where else key
                if isinstance(v, int) and not isinstance(v, bool) and (key.endswith("_file") or (where.startswith("snapshots[") and key == "file")):
                    fix(d, w, key)
                else:
                    walk(v, w)
        elif isinstance(d, list):
            for j, v in enumerate(d):
                walk(v, f"{where}[{j}]")
    walk(sb, "")
    return sb, changes, missing


def write(path, obj):
    if os.path.exists(path):
        b = path[:-len(".json")] + ".old_numbering.json"
        if os.path.exists(b):
            print(f"{b} already there: kept (not overwritten)")
        else:
            os.replace(path, b)
            print(f"{path} -> {b}")
    with open(path + ".part", "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(path + ".part", path)


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: python3 retime.py OLD_camera_path.json OLD_storyboard.json html_gpu/")
    old, sb = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    new, info = retime(old, sys.argv[3])
    nsb, changes, missing = retime_story(sb, info)
    names, nt, fps = info["names"], info["nt"], old["movie_fps"]
    tot_new = sum(new["frames"].values())
    print(f"{len(names)} new files, t = {nt[0]:.6f} .. {nt[-1]:.6f} s (old: {len(old['keyframes'])} files, "
          f"t = {old['keyframes'][0]['time_s']:.6f} .. {info['t_end']:.6f} s)")
    print(f"movie: {tot_new} frames = {tot_new / fps:.2f} s at {fps} fps (old: {sum(old['frames'].values())}); "
          f"gaps with 0 frames: {sum(1 for nm in names[:-1] if new['frames'][nm] == 0)}")
    if info["beyond"]:
        print(f"PAST THE OLD PATH (t > {info['t_end']:.6f} s): {len(info['beyond'])} files ({info['beyond'][0][-6:]} .. "
              f"{info['beyond'][-1][-6:]}): old end camera held, {info['rate']:.1f} movie frames per second of sim time")
    print("storyboard (old file, its time -> new file, its time):")
    for w, k, t, n, tn in changes:
        print(f"  {w:32s} {k:4d} ({t:.6f} s) -> {n:4d} ({tn:.6f} s){'' if n != k else '  (same)'}")
    for m in missing:
        print("  " + m)
    if LRAT_LAST_FILE in info["old_num_t"]:
        t = info["old_num_t"][LRAT_LAST_FILE]
        n, tn = new_file_for(t, info)
        print(f"LRAT_LAST_FILE = {LRAT_LAST_FILE}: old file {LRAT_LAST_FILE} at {t:.6f} s -> new file {n} at {tn:.6f} s")
        if n != LRAT_LAST_FILE:
            print("!" * 100 + f"\n!!! WARNING: LRAT_LAST_FILE should be {n} for the new run, not {LRAT_LAST_FILE}: change it in "
                  "final.py (make_html.py, make_inbetween*.py use it), make_storyboard.py, make_enstrophy_html.py, validate.py, est_mem.py\n" + "!" * 100)
    write("camera_path.json", new)
    write("storyboard.json", nsb)


if __name__ == "__main__":
    main()
