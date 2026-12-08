"""
filetime.py
The simulation time of a file, the same in every script (make_html.py, make_inbetween*.py, est_mem.py, retime.py,
make_storyboard.py, make_snapshots.py).
FIRST_FILE_TIME: the time of original 000000 (only that file; never an in-between). Its plot file carries the time of the
next one (both 0.0051 s, the same data), which gave two equal time knots; the movie takes it as the start, t = 0.
make_html.py writes it into the viewer ("t = 0.0000 s"), and every reader below takes it for original 000000 whatever its
page says (also a page made before this rule). The in-between counts come from camera_path.json frames, not from times.
"""
import os, re

FIRST_FILE_TIME = 0.0


def first_file(path):
    """is this original 000000 (a viewer, ready viewer or reduced / plot file of it; not an in-between)?"""
    return re.search(r"_000000(_cellcenter(\.html)?|_(temp|dens|lrat|vort)\.h5)?$", os.path.basename(path).removesuffix(".html")) is not None


def at(path, t):
    """the time t read for path, with FIRST_FILE_TIME for original 000000"""
    return FIRST_FILE_TIME if first_file(path) else t


def sim_time(path):
    """the time of a viewer page (html_gpu, html_ready), from its head ("t = ... s"), with FIRST_FILE_TIME for 000000"""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        h = fh.read(16384)
    return at(path, float(h[h.index("t = ") + 4:].split(" s")[0]))
