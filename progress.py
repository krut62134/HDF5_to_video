"""
progress.py
The live progress of make_inbetween*.py: every rank writes its status (one JSON line) to .progress/rank_NNN.json in the plot
folder, at most about once a second (and at each gap's start and end, and every HEARTBEAT s); with --live, rank 0 draws
all ranks on one screen, redrawn in place every 2 s (watch_inbetween.py draws the same screen from another terminal).
Nothing here touches the computation. Under --live, every rank's stdout and stderr go to inbetween_live.log.
"""
import atexit, glob, json, math, os, signal, socket, sys, threading, time

DIR = ".progress"
LOG = "inbetween_live.log"
TITLE, UNIT = "in-betweens", "gaps"        # (make_ready.py: "ready twins", "viewers"; its own DIR and LOG)
EVERY = 1.0                                # s: at most one write per rank (but at each new gap / step)
HEARTBEAT = 10.0                           # s: the status rewritten anyway (a rank that stops is seen: stale?)
STALE = 60.0                               # s: a status older than this: stale?
REDRAW = 2.0                               # s: the screen
BAR = 20
_st, _lock, _last = {}, threading.Lock(), [0.0]
_live = {"on": False, "fd": None, "stop": None, "thread": None, "pid": None}
_PAGE = os.sysconf("SC_PAGE_SIZE")


def _rss_gb():
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * _PAGE / 1e9
    except OSError:
        return 0.0


def _write():
    """(under _lock) the status, written whole: .tmp + os.replace"""
    _st["t"], _st["rss"] = time.time(), round(_rss_gb(), 2)
    p = os.path.join(DIR, f"rank_{_st['r']:03d}.json")
    try:
        with open(p + ".tmp", "w") as fh:
            fh.write(json.dumps(_st) + "\n")
        os.replace(p + ".tmp", p)
    except OSError:
        pass
    _last[0] = time.monotonic()


def _to_log():
    """stdout and stderr of this process (prints, warnings, tracebacks) appended to LOG; the terminal's stdout kept"""
    sys.stdout.flush()
    sys.stderr.flush()
    keep = os.dup(1)
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    return keep


def reset(live):
    """(rank 0, before the other ranks start) old rank files away; with live, a new LOG and the screen's output kept"""
    os.makedirs(DIR, exist_ok=True)
    for p in glob.glob(os.path.join(DIR, "rank_*")):
        os.remove(p)
    if live:
        open(LOG, "w").close()
        _live.update(on=True, fd=_to_log(), pid=os.getpid())
        hook = sys.excepthook                              # (an error: the terminal back, told where the traceback is)

        def on_error(t, v, tb):
            if _live["on"]:
                _cursor()
                os.write(_live["fd"], f"\nERROR on rank 0: {t.__name__}; the traceback: {LOG}\n".encode())
            hook(t, v, tb)
        sys.excepthook = on_error


def start(rank, size, total_gaps, live=False):
    """this rank's status (it takes gaps of the total_gaps as they come: claim.py); a heartbeat thread; rank 0 with live: the screen"""
    _st.update(r=rank, size=size, host=socket.gethostname().split(".")[0], pid=os.getpid(), total=total_gaps,
               state="started", gap=None, n=0, step="", done=0, of=0,
               gap_t0=None, t0=time.time(), gaps_done=0, failed=0, sum_s=0.0, last_s=None, last_peak=None, last_gap=None)
    if live and rank != 0:
        _to_log()
    with _lock:
        _write()

    def beat():
        while _st.get("state") != "finished":
            time.sleep(HEARTBEAT)
            with _lock:
                if _st.get("state") != "finished":
                    _write()
    threading.Thread(target=beat, daemon=True).start()
    if rank == 0 and _live["on"]:
        stop = threading.Event()

        def show():
            while not stop.wait(REDRAW):
                _draw_to(_live["fd"])
        os.write(_live["fd"], b"\033[2J\033[?25l")
        atexit.register(_cursor)
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, _on_signal)
        _live.update(stop=stop, thread=threading.Thread(target=show, daemon=True))
        _draw_to(_live["fd"])
        _live["thread"].start()


def gap_start(name, n):
    """a new gap (its n in-betweens)"""
    with _lock:
        _st.update(state="running", gap=name, n=n, step="", done=0, of=0, gap_t0=time.time())
        _write()


def step(name, done=None, of=None):
    """the gap's step name, done of of; written when the step changes, else at most every EVERY s"""
    new = name != _st.get("step")
    _st["step"] = name
    if done is not None:
        _st["done"] = done
    if of is not None:
        _st["of"] = of
    if new or time.monotonic() - _last[0] >= EVERY:
        with _lock:
            _write()


def add(k):
    """k more done of the step (from any thread)"""
    with _lock:
        _st["done"] += k
        if time.monotonic() - _last[0] >= EVERY or _st["done"] >= _st["of"]:
            _write()


def each(name, seq):
    """the items of seq, the step name k of len(seq) before each"""
    seq = list(seq)
    for k, x in enumerate(seq):
        step(name, k, len(seq))
        yield x
    step(name, len(seq), len(seq))


def tasks(ex, fn, args, sizes):
    """ex.map(fn, args) (results in order), add(size) as each task ends (in any order); ex None: map"""
    if ex is None:
        for a, s in zip(args, sizes):
            r = fn(a)
            add(s)
            yield r
        return
    futs = []
    for a, s in zip(args, sizes):
        f = ex.submit(fn, a)
        f.add_done_callback(lambda f, s=s: f.cancelled() or add(s))
        futs.append(f)
    try:
        while futs:
            yield futs.pop(0).result()
    finally:
        for f in futs:
            f.cancel()


def gap_done(name, seconds, peak_gb, ok=True):
    with _lock:
        _st.update(state="idle", gap=None, step="", done=0, of=0, gap_t0=None, last_s=round(seconds, 1),
                   last_peak=round(peak_gb, 2), last_gap=name)
        _st["gaps_done"] += 1
        _st["sum_s"] += seconds
        _st["failed"] += not ok
        _write()


def finish():
    """this rank is done (before the run's last barrier)"""
    with _lock:
        _st.update(state="finished", gap=None, step="", gap_t0=None)
        _write()


def end():
    """(rank 0, after the last barrier) with live: the screen drawn a last time, the terminal back; a summary"""
    if not _live["on"]:
        return
    _live["stop"].set()
    _live["thread"].join()
    _draw_to(_live["fd"])
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(_live["fd"], 1)
    os.dup2(_live["fd"], 2)
    _cursor()
    _live["on"] = False
    ss = read_all(".")
    lines = open(LOG, errors="replace").read().splitlines()
    print(f"{sum(s.get('gaps_done', 0) for s in ss)} {UNIT} done ({sum(s.get('failed', 0) for s in ss)} FAILED); "
          f"per-gap lines ({sum(l.startswith('[rank') for l in lines)}): {LOG}", flush=True)


def _cursor():
    if _live["fd"] is not None and os.getpid() == _live["pid"]:
        try:
            os.write(_live["fd"], b"\033[?25h")
        except OSError:
            pass


def _on_signal(sig, frame):
    _cursor()
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)


# ---------------------------------------------------------------- the screen (also watch_inbetween.py)
def read_all(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, DIR, "rank_*.json"))):
        try:
            with open(p) as fh:
                out.append(json.loads(fh.read()))
        except (OSError, ValueError):
            pass
    return out


def hms(s):
    s = int(max(s, 0))
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def ms(s):
    s = int(max(s, 0))
    return f"{s // 60:02d}:{s % 60:02d}" if s < 3600 else hms(s)


def screen(folder="."):
    """the screen's lines"""
    now, ss = time.time(), read_all(folder)
    if not ss:
        return [f"in-betweens: no status in {os.path.join(folder, DIR)} yet"]
    G = ss[0]["total"]
    D = sum(s["gaps_done"] for s in ss)
    R = sum(s["state"] == "running" for s in ss)
    F = sum(s["failed"] for s in ss)
    eta = "?"
    if D:
        mean = sum(s["sum_s"] for s in ss) / D
        left = mean * (G - D) - sum(now - s["gap_t0"] for s in ss if s["state"] == "running" and s["gap_t0"])
        eta = hms(60 * math.ceil(max(left, 0) / ss[0]["size"] / 60))[:5]   # (hh:mm, rounded up)
    over = len(ss) == ss[0]["size"] and all(s["state"] == "finished" for s in ss)
    end = max(s["t"] for s in ss) if over else now               # (a finished run: its own elapsed time)
    lines = [f"{TITLE}: {G} {UNIT} total, {D} done, {R} running, {max(G - D - R, 0)} queued"
             + (f", {F} FAILED" if F else "")
             + f" | elapsed {hms(end - min(s['t0'] for s in ss))} | ETA ~{eta} (rough)", ""]
    if len(ss) < ss[0]["size"]:
        lines[0] += f" | {len(ss)} of {ss[0]['size']} ranks reported"
    for s in ss:
        head = f"r{s['r']:03d} {s['host'][:10]:<10}"
        if s["state"] == "running":
            k, n = s["done"], s["of"]
            bar = "#" * int(BAR * k / n) if n else ""
            line = (f"{head}  {s['gap'][-6:]}  {s['step'] or 'start':<6} [{bar:.<{BAR}}]  {f'{k}/{n}' if n else '':>11}  "
                    f"gap {s['gaps_done'] + 1:<3d}  {s['rss']:5.1f} GB  {ms(now - s['gap_t0'])}")
        else:
            what = {"finished": "finished", "idle": "between gaps", "started": "starting"}[s["state"]]
            line = f"{head}  {what:<14} {s['gaps_done']} {UNIT}"
            if s["last_s"] is not None:
                line += f", last {s['last_gap'][-6:]} {s['last_s']:.0f} s, peak {s['last_peak']:.1f} GB"
        if s["state"] != "finished" and now - s["t"] > STALE:
            line += f"  stale? ({now - s['t']:.0f} s)"
        lines.append(line)
    try:
        with open(os.path.join(folder, LOG), "rb") as fh:
            fh.seek(max(0, os.fstat(fh.fileno()).st_size - 16384))
            tail = fh.read().decode(errors="replace").splitlines()[-5:]
    except OSError:
        tail = []
    if tail:
        lines += ["", f"last lines of {LOG}:"] + ["  " + l for l in tail]
    lines += ["", f"==>  {D} / {G}  {UNIT}"]                  # the plain counter, always last
    return lines


def frame(lines):
    """the screen in place: cursor home, each line ended by clear-to-end-of-line, the rest below cleared"""
    return ("\033[H" + "".join(l + "\033[K\n" for l in lines) + "\033[J").encode()


def _draw_to(fd, folder="."):
    try:
        os.write(fd, frame(screen(folder)))
    except Exception:
        pass
