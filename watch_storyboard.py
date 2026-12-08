#!/usr/bin/env python3
"""
watch_storyboard.py
The live status screen of a make_storyboard.py run started with --live, from another terminal (read-only): the rank files in
<plot folder>/.progress_story_<quality>/, redrawn in place every 2 s; ends when every rank has finished (or Ctrl-C).
A run started WITHOUT --live writes no state: there is nothing to watch (its output is in its own terminal or log).
Usage:  python3 watch_storyboard.py [quality]      from the plot folder; default 1080p. With --hold N: 1080p_x0.5 (say).
"""
import os, sys, time
import progress
import storyboard_progress as SP

tag = sys.argv[1] if len(sys.argv) > 1 else "1080p"
folder = f".progress_story_{tag}"                 # make_storyboard.py: .progress_story_<quality> (1080p_x0.5 with --hold)
out = sys.stdout.fileno()
os.write(out, b"\033[2J\033[?25l")
try:
    while True:
        os.write(out, progress.frame(SP.lines(folder)))
        if SP.is_done(folder):
            break
        time.sleep(progress.REDRAW)
except KeyboardInterrupt:
    pass
finally:
    os.write(out, b"\033[?25h")
