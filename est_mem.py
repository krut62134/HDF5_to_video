# Estimate each in-between gap's peak memory (GB) for a given fps, from the camera path and the viewers' block counts.
# Calibrated on the peaks your own run printed (the "[rank N] ...: K in-betweens, ... peak RSS X GB" lines).
# usage: python3 est_mem.py FPS [LOG]   (calibrated on the peaks of the measured runs of 2026-11-27, or on a log file's)
# make_inbetween.py --max-gb X uses estimates() from here to leave the gaps that need more than X for a later run.
import filetime
import sys, glob, json, math, os, re
import numpy as np
MARGIN = 1.25                            # a gap is left for later when its estimate x MARGIN is over --max-gb
BUILTIN = """000071 1 3.63 92
000043 10 12.45 118
000074 1 3.63 119
000073 1 3.60 121
000041 11 13.49 125
000050 11 13.73 125
000047 11 13.70 129
000044 11 13.54 134
000045 11 13.54 136
000046 12 14.72 136
000042 12 14.54 141
000048 12 14.78 142
000049 12 14.79 150
000078 1 3.63 168
000085 1 3.62 170
000088 1 3.62 171
000051 12 14.87 178
000382 1 5.68 85
000397 1 5.80 89
000363 1 5.38 95
000367 1 5.35 96
000371 1 5.41 97
000343 1 5.32 112
000115 4 7.63 112
000340 1 5.40 115
000353 1 5.22 115
000354 1 5.18 116
000366 1 5.31 117
000356 1 5.26 118
000070 1 3.63 119
000092 2 4.91 120
000091 2 4.91 120
000375 1 5.48 120
000094 2 4.91 120
000077 1 3.64 120
000086 1 3.62 122
000090 1 3.61 122
000117 4 7.63 124
000120 5 8.91 129
000344 1 5.30 133
000342 1 5.42 134
000093 2 4.91 134
000339 1 5.36 137
000118 5 8.95 137
000022 11 12.49 140
000024 11 12.54 140
000082 2 4.91 142
000087 2 4.91 142
000089 2 4.91 143
000320 1 5.56 144
000036 10 12.66 146
000116 7 11.59 153
000329 1 5.40 157
000328 1 5.38 158
000031 10 12.33 160
000025 11 12.63 160
000027 11 12.72 160
000331 1 5.31 161
000315 1 5.53 161
000330 1 5.37 163
000324 1 5.43 167
000335 1 5.30 167
000026 11 12.63 167
000333 1 5.30 168
000322 1 5.61 168
000337 1 5.32 169
000334 1 5.28 169
000332 1 5.28 169
000017 12 12.96 170
000316 2 7.81 170
000028 11 12.88 170
000029 11 12.88 171
000323 2 7.79 171
000338 1 5.32 172
000319 2 7.87 173
000336 1 5.29 173
000326 1 5.42 173
000311 2 8.29 173
000327 1 5.40 174
000310 2 8.33 174
000325 1 5.43 174
000321 2 7.92 175
000038 10 12.50 176
000313 2 7.80 191
000314 2 7.77 192
000312 2 8.06 194
000317 2 7.84 195
000318 2 7.89 196
000166 5 10.14 227
000168 5 10.79 244
000308 2 8.37 258
000307 2 8.53 262
000305 2 8.76 296
000172 3 8.53 359
000102 2 4.91 362
000098 2 4.91 363
000169 4 9.49 374
000096 2 4.92 388
000095 2 4.91 394
000097 2 4.91 396
000101 3 6.20 399
000099 3 6.20 400
000103 4 7.49 418
000191 1 7.26 421
000192 1 7.31 430
000100 2 4.91 430
000112 4 7.63 451
000109 5 8.95 465
000114 6 10.26 473
000113 5 8.95 489
000111 6 10.26 494
000108 4 7.63 518"""   # file, in-betweens, peak GB, seconds (measured runs of 2026-11-27)
def estimates(FPS, LOG=None, say=print):
    """{gap name: estimated peak GB} for every gap with in-betweens at FPS data states per second"""
    T_MAX = 1e9; LRAT_LAST = 165
    for l in open("make_inbetween.py"):
        if re.match(r"\s*T_MAX\s*=", l): T_MAX = float(eval(l.split("=", 1)[1].split("#")[0]))
    def head(p):
        with open(p, encoding="utf-8", errors="ignore") as fh: return fh.read(65536)
    F = []
    for p in glob.glob("html_gpu/*_cellcenter.html"):
        h = head(p)
        t = filetime.at(p, float(h[h.index("t = ") + 4:].split(" s")[0])); nb = int(re.search(r'"nb":\s*(\d+)', h).group(1))
        F.append((t, os.path.basename(p)[:-len("_cellcenter.html")], nb))
    F = sorted(x for x in F if x[0] <= T_MAX)
    cam = json.load(open("camera_path.json"))
    ratio = lambda fps: cam["movie_fps"] / fps
    G = []                                   # per gap: name, n(fps used), work = nbC * nf * (files in window + n)
    for g in range(len(F) - 1):
        nm = F[g][1]; fr = cam["frames"].get(nm, 0)
        nbC = max(F[g][2], F[g + 1][2]); nf = 3 if int(nm[-6:]) <= LRAT_LAST else 2
        nwin = len([j for j in (g - 1, g, g + 1, g + 2) if 0 <= j < len(F)])
        n_new = max(0, math.ceil(fr / ratio(FPS)) - 1); n_old = max(0, math.ceil(fr / ratio(cam["fps"])) - 1)
        G.append(dict(nm=nm, nbC=nbC, nf=nf, nwin=nwin, n_new=n_new, n_old=n_old))
    w = lambda x, n: x["nbC"] * x["nf"] * (x["nwin"] + n) * 4096 * 4 / 1e9     # GB of float32 field arrays
    f = lambda x, n: [1.0, x["nbC"] * x["nf"] * x["nwin"] * 4096 * 4 / 1e9, x["nbC"] * x["nf"] * n * 4096 * 4 / 1e9]
    k = np.array([1.0, 4.4, 4.4]); kt = np.array([60.0, 20.0, 20.0])   # defaults (no measured gaps to calibrate on)
    if LOG:
        obs = {m.group(1): (int(m.group(2)), float(m.group(4)), float(m.group(3))) for m in
               re.finditer(r"\] (\S+): (\d+) in-betweens, .*?, (\d+) s, peak RSS ([\d.]+) GB", open(LOG, errors="ignore").read())}
    else:
        obs = {}
        for l in BUILTIN.split("\n"):
            kk, n, gb, sec = l.split(); obs[next((x[1] for x in F if x[1].endswith(kk)), kk)] = (int(n), float(gb), float(sec))
    M = [x for x in G if x["nm"] in obs]
    if len(M) >= 3:
        X = np.array([f(x, obs[x["nm"]][0]) for x in M]); Y = np.array([obs[x["nm"]][1] for x in M]); S = np.array([obs[x["nm"]][2] for x in M])
        from scipy.optimize import nnls                   # no negative terms: never under-estimates big grids by extrapolation
        k = nnls(X, Y)[0]; kt = nnls(X, S)[0]
        r = Y - X @ k
        say(f"calibrated on {len(M)} finished gaps: GB = {k[0]:.2f} + {k[1]:.2f} x (A/B/neighbour arrays) + {k[2]:.2f} x (in-between arrays); "
            f"worst miss {abs(r).max():.2f} GB (largest measured {Y.max():.1f} GB)")
        say(f"time: worst miss {abs(S - X @ kt).max():.0f} s (times vary with the node's load: rough)")
    for x in G:
        v = f(x, x["n_new"])
        x["gb"], x["s"] = float(np.dot(k, v)), max(10.0, float(np.dot(kt, v)))
    return {x["nm"]: x["gb"] for x in G if x["n_new"] > 0}, {x["nm"]: x for x in G}


if __name__ == "__main__":
    FPS = float(sys.argv[1]); LOG = sys.argv[2] if len(sys.argv) > 2 else None
    E, G = estimates(FPS, LOG)
    est = sorted(((gb, G[nm]) for nm, gb in E.items()), key=lambda e: -e[0])
    print(f"fps {FPS:g}: {len(est)} gaps, {sum(x['n_new'] for _, x in est)} in-betweens")
    print("every gap (file, in-betweens, blocks, est. peak GB, est. minutes):")
    for x in sorted((x for _, x in est), key=lambda x: x["nm"]):
        print(f"  {x['nm'][-6:]}  {x['n_new']:3d}  {x['nbC']:7d}  {x['gb']:7.1f} GB  {x['s'] / 60:6.1f} min")
    print("heaviest 10:")
    for gb, x in est[:10]:
        print(f"  {x['nm'][-6:]}: {x['n_new']:3d} in-betweens, {x['nbC']} blocks, ~{gb:.1f} GB, ~{x['s'] / 60:.1f} min")
    print(f"total: {sum(x['s'] for _, x in est) / 3600:.1f} rank-hours (divide by the number of ranks for the wall time)")
    if est:
        print(f"highest: ~{est[0][0]:.1f} GB  -> ask for at least {math.ceil(est[0][0] * MARGIN)} GB per rank ({MARGIN - 1:.0%} margin)")
        print("gaps that fit in a rank of (with the margin):")
        for lim in (8, 16, 32, 64, 128, 256):
            fit = [x for gb, x in est if gb * MARGIN <= lim]
            print(f"  {lim:4d} GB: {len(fit):4d} of {len(est)}  ({len(est) - len(fit)} left for more memory)"
                  f"  {sum(x['s'] for x in fit) / 3600:6.1f} rank-hours, longest gap {max([x['s'] for x in fit] or [0]) / 60:.0f} min")
