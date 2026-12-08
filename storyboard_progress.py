"""
storyboard_progress.py
The live status screen of make_storyboard.py (--live). Instead of a line per job, rank 0 draws ONE screen, redrawn in place
every 2 s (the look of progress.py's screen): the frames done and to go, the rate and the ETA, every machine's ranks and
what each is doing now, the last failures and the last notable messages.

Every rank keeps its state in one JSON file, .progress_story_<tag>/rank_NNN.json in the plot folder (the shared folder:
rank 0 sees every machine). Written whole (.part, then rename), at most every EVERY s, and at a job's start and end and at a
failure; a heartbeat every HEARTBEAT s.

Under --live, every rank's stdout and stderr (the per-job lines, crash dumps, warnings) go to the log (storyboard_<q>.log,
appended), so nothing is lost; the terminal keeps the screen, and the normal final summary is printed there after it.
Without --live nothing here does anything: say() is print(), and no file, thread or redirection is made.
Nothing here touches the rendering: it only reads facts the run already has and writes files.

watch_storyboard.py draws the same screen from another terminal (read-only).
"""
import glob, json, os, signal, sys, atexit, threading, time
import progress                                   # frame(), hms() and REDRAW: the same screen as make_inbetween.py's

LIVE = False                                      # set by configure() from make_storyboard.py's --live
DIR = ""                                          # the state folder (.progress_story_<tag>)
LOG = ""                                          # the log file
EVERY = 2.0                                       # s: at most one state write per rank (then the heartbeat writes it)
HEARTBEAT = 10.0                                  # s: the state written anyway (a rank that stops is seen: stale?)
STALE = 60.0                                      # s: no news for this long: stale
WINDOW = 180.0                                    # s: the rate (frames per minute) over the last WINDOW s
KEEP = 5                                          # failures and notes kept (per rank, and on the screen)
WIDTH = 150                                       # columns: a longer line is cut (a wrapped line would break the redraw)

_st = {}                                          # this rank's state (written as it is)
_lock = threading.Lock()
_last = [0.0]                                     # monotonic time of the last write
_dirty = [False]
_fails, _notes, _pending = [], [], []             # this rank's last failures, notes; lines said before the take-over
_term = {"taken": False, "on": False, "fd": None, "err": None, "stop": None}
_hist = []                                        # rank 0's screen: (time, frames done) at each redraw (the rate)


def configure(live, tag, log):
    """(every rank, at import) --live or not; the state folder .progress_story_<tag> (tag: the quality, 1080p); the log file"""
    global LIVE, DIR, LOG
    LIVE, DIR, LOG = live, f".progress_story_{tag}", log


def say(text, note=False):
    """every line the run prints goes through here. Printed as before (print, flush). Under --live the print lands in the log
    (stdout is the log then); a notable line (note=True) is also kept for the screen. Before the take-over (at import: the
    retime notices) the line waits and is printed to the log at take-over."""
    if LIVE and not _term["taken"]:
        _pending.append(text)
        if note:
            _note(text)
        return
    print(text, flush=True)
    if LIVE and note:
        _note(text)


def _note(text):
    _notes.append({"t": time.time(), "text": text})
    del _notes[:-KEEP]
    _write()


def _take_terminal():
    """(--live) stdout and stderr to LOG (appended); the terminal kept for the screen; what was said before, into LOG"""
    if _term["taken"]:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    _term["fd"], _term["err"] = os.dup(1), os.dup(2)
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    _term.update(taken=True, on=True)
    for t in _pending:
        print(t, flush=True)
    _pending.clear()


def reset():
    """(rank 0, before any rank starts) with --live: the old rank files away, the log made new, the terminal taken"""
    if not LIVE:
        return
    os.makedirs(DIR, exist_ok=True)
    for p in glob.glob(os.path.join(DIR, "rank_*")):
        os.remove(p)
    open(LOG, "w").close()
    _take_terminal()


def start(rank, size, host):
    """(every rank, after the barrier) this rank's state; a heartbeat thread; rank 0 draws the screen"""
    if not LIVE:
        return
    _take_terminal()
    _st.update(r=rank, size=size, host=host, pid=os.getpid(), t0=time.time(), tag=os.path.basename(DIR)[len(".progress_story_"):],
               log=LOG, doing="coord" if rank == 0 else "start", text=None, job=None, label=None, since=time.time(),
               frames_done=0, jobdone=0, ntodo=0, failed_jobs=0, failed_frames=0, total=None, have=0)
    _write(force=True)

    def beat():
        while True:
            time.sleep(EVERY)
            with _lock:
                if _st.get("doing") == "done":
                    return
                if _dirty[0] or time.monotonic() - _last[0] >= HEARTBEAT:
                    _put()
    threading.Thread(target=beat, daemon=True).start()
    if rank == 0:
        stop = threading.Event()
        os.write(_term["fd"], b"\033[2J\033[?25l")
        atexit.register(_cursor)
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, _on_signal)
        _term["stop"] = stop
        _draw()

        def show():
            while not stop.wait(progress.REDRAW):
                _draw()
        threading.Thread(target=show, daemon=True).start()


def _put():
    """(under _lock) this rank's state, written whole: .part, then renamed"""
    _st.update(t=time.time(), fails=_fails[-KEEP:], notes=_notes[-KEEP:])
    p = os.path.join(DIR, f"rank_{_st['r']:03d}.json")
    try:
        with open(p + ".part", "w") as fh:
            fh.write(json.dumps(_st) + "\n")
        os.replace(p + ".part", p)
    except OSError:
        pass
    _last[0], _dirty[0] = time.monotonic(), False


def _write(force=False):
    """a state write now (force), else at most one per EVERY s (the heartbeat writes the rest)"""
    if not LIVE or "r" not in _st:
        return
    with _lock:
        if force or time.monotonic() - _last[0] >= EVERY:
            _put()
        else:
            _dirty[0] = True


def coord(total, have):
    """(rank 0) the run's frames: total to make, and which were already there (made before this run: their numbers)"""
    if not LIVE:
        return
    with _lock:
        _st.update(total=total, have=sorted(have))
    _write(force=True)


def job(a, b, label, n):
    """a job claimed: frames a..b-1 of the file label, n of them to make (the others are there already)"""
    if not LIVE:
        return
    with _lock:
        _st.update(job=[a, b], label=label, doing="prep", text=None, since=time.time(), ntodo=n, jobdone=0)
    _write(force=True)


def doing(kind, text=None):
    """what this rank does now: gpu (waiting for the GPU turn), vram, hot (paused: GPU hot), load (text: the file),
    render (the job's frames), compose, prep, left (--compose-only: a panel for a GPU run), queue (waiting for this
    machine's GPU, no job claimed), deck (next on this machine's GPU: preparing the next free job, not claimed yet)"""
    if not LIVE:
        return
    with _lock:
        _st.update(doing=kind, text=text, since=time.time())
    _write()


def frame_done(i):
    """frame i of this run written"""
    if not LIVE:
        return
    with _lock:
        _st["frames_done"] += 1
        _st.setdefault("written", []).append(i)
        _st["jobdone"] += 1
    _write()


def job_failed(a, b, label, kind, why, final):
    """a job's failure: kind FAILED (final: its frames not made this run) or retry k/2 (crashed, tried again); why: the reason"""
    if not LIVE:
        return
    with _lock:
        _fails.append({"t": time.time(), "a": a, "b": b, "f": label, "kind": kind, "why": why})
        del _fails[:-KEEP]
        if final:
            _st["failed_jobs"] += 1
            _st["failed_frames"] += max(_st["ntodo"] - _st["jobdone"], 0)
    _write(force=True)


def finish():
    """this rank has no more jobs (every rank, before the final gather)"""
    if not LIVE:
        return
    with _lock:
        _st.update(doing="done", job=None, label=None, text=None, since=time.time())
    _write(force=True)


def error(t, v):
    """an error stops the run: with --live the terminal is given back, and the traceback is in the log"""
    if not _term["on"]:
        return
    try:
        _cursor()
        msg = (str(v).splitlines() or [""])[0][:WIDTH]
        os.write(_term["fd"], f"\nERROR on rank {_st.get('r', '?')}: {t.__name__}: {msg}; the traceback: {LOG}\n".encode())
    except OSError:
        pass


def end():
    """(rank 0, after the last rank's last job) the screen drawn a last time, the terminal given back for the summary"""
    if not LIVE or _st.get("r") != 0 or not _term["on"]:
        return
    finish()
    _term["stop"].set()
    _draw()
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(_term["fd"], 1)
    os.dup2(_term["err"], 2)
    _cursor()
    _term["on"] = False


def _cursor():
    try:
        os.write(_term["fd"], b"\033[?25h")
    except (OSError, TypeError):
        pass


def _on_signal(sig, frame):
    _cursor()
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)


def _draw():
    try:
        os.write(_term["fd"], progress.frame(lines(DIR)))
    except Exception:
        pass


# ---------------------------------------------------------------- the screen (rank 0, and watch_storyboard.py)
def read_all(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "rank_*.json"))):
        try:
            with open(p) as fh:
                out.append(json.loads(fh.read()))
        except (OSError, ValueError):
            pass
    return out


def is_done(folder):
    """every rank has finished (the watcher ends)"""
    ss = read_all(folder)
    return bool(ss) and len(ss) == ss[0]["size"] and all(s["doing"] == "done" for s in ss)


def _status(s, now):
    d, job, t = s["doing"], s.get("job"), s.get("text")
    if d == "done":
        txt = "done"
    elif d == "render":
        txt = f"render {job[0]}-{job[1] - 1}" if job else "render"
    elif d == "load":
        txt = f"load {t}"
    else:
        txt = {"coord": "coordinating", "start": "starting", "prep": "preparing", "vram": "wait GPU memory",
               "hot": "GPU hot: paused", "gpu": "wait GPU", "compose": "composing",
               "queue": "in line (no job)", "deck": "next on the GPU",
               "left": "left for a GPU run"}.get(d, d)
    if d != "done" and now - s["t"] > STALE:
        txt = f"stale ({now - s['t']:.0f} s)"
    return txt


def _cut(s):
    return s if len(s) <= WIDTH else s[:WIDTH - 3] + "..."


def lines(folder):
    """the screen's lines (rank 0's screen and the watcher's); the rate from the samples taken at each call"""
    now, ss = time.time(), read_all(folder)
    if not ss:
        return [f"storyboard: no status in {folder} yet (a run started without --live writes none)"]
    r0 = next((s for s in ss if s["r"] == 0), {})
    size, total, hv = ss[0]["size"], r0.get("total"), r0.get("have", [])
    hv = set(hv) if isinstance(hv, list) else set()
    have = len(hv)
    done = len(hv.union(*(s.get("written", []) for s in ss)))   # each frame once (one made again is not counted twice)
    fjobs, fframes = sum(s["failed_jobs"] for s in ss), sum(s["failed_frames"] for s in ss)
    t0 = r0.get("t0", min(s["t0"] for s in ss))
    workers = [s for s in ss if s["r"] > 0]
    over = bool(workers) and len(workers) == size - 1 and all(s["doing"] == "done" for s in workers) and r0.get("doing") == "done"
    el = progress.hms((max(s["t"] for s in ss) if over else now) - t0)
    _hist.append((now, done))
    while len(_hist) > 1 and now - _hist[1][0] > WINDOW:
        _hist.pop(0)
    old = [h for h in _hist if now - h[0] <= WINDOW]
    span = now - old[0][0]
    rate = (done - old[0][1]) / span * 60 if span >= 20 else None
    since_start = (done - have) / ((now - t0) / 60) if now - t0 >= 20 else None
    tag = r0.get("tag", "")
    head = (f"storyboard {tag}: {done} of {total} frames ({100 * done / total:.1f}%)" if total
            else f"storyboard {tag}: {done} frames done (total not known yet)")
    head += f" | failed {fjobs} job(s), {fframes} frame(s)" if fjobs else " | no failures"
    head += f" | elapsed {el}"
    if len(ss) < size:
        head += f" | {len(ss)} of {size} ranks reported"
    if rate is None:
        rt = "rate: -- (after the first minutes)"
    else:
        rt = f"rate {rate:.1f} frames/min (last {min(WINDOW, span) / 60:.0f} min)"
        if since_start is not None:
            rt += f", {since_start:.1f} since the start"
    eta = "?"
    if total and rate:
        eta = "~" + progress.hms((total - done) / rate * 60)
    out = [head, rt + f" | ETA {eta} (rough)", "", "machines (each rank: what it is doing now):"]
    for h in sorted({s["host"] for s in ss}):
        rs = sorted((s for s in ss if s["host"] == h), key=lambda s: s["r"])
        nf = sum(s["frames_done"] for s in rs)
        out.append(_cut(f"{h[:16]:<16} {nf:>6} frames   " +
                        "   |   ".join(f"r{s['r']:02d} {_status(s, now)}" for s in rs)))
    fl = sorted((f for s in ss for f in s.get("fails", [])), key=lambda f: f["t"])[-KEEP:]
    out += ["", f"last failures ({len(fl)}):" if fl else "no failures so far"]
    for f in fl:
        out.append(_cut(f"  frames {f['a']}-{f['b'] - 1}  {f['f'] or '-'}  {f['kind']}  {f['why'][:90]}"))
    nt = sorted((n for s in ss for n in s.get("notes", [])), key=lambda n: n["t"])
    seen, nts = set(), []
    for n in reversed(nt):                             # (the same message from several ranks: once)
        if n["text"] not in seen:
            seen.add(n["text"])
            nts.append(n)
    nts = list(reversed(nts[:KEEP]))
    out += ["", "last notable messages:" if nts else "no notable messages yet"]
    for n in nts:
        out.append(_cut(f"  {time.strftime('%H:%M:%S', time.localtime(n['t']))} {n['text']}"))
    out += ["", f"full log: {r0.get('log', LOG)} (every job line and crash dump)"]
    out += ["", f"==>  {done} / {total if total else '?'}  frames"]   # the plain counter, always last
    return out
