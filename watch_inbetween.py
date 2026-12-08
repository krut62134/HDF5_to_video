#!/usr/bin/env python3
"""
watch_inbetween.py
The live screen of a make_inbetween*.py run (as its --live draws it), from another terminal or machine: read from the rank
files in <plot folder>/.progress/, redrawn in place every 2 s; ends when every rank has finished (or Ctrl-C).
Usage:  python3 watch_inbetween.py [plot folder]     (default: .)
"""
import os, sys, time
import progress

folder = sys.argv[1] if len(sys.argv) > 1 else "."
out = sys.stdout.fileno()
os.write(out, b"\033[2J\033[?25l")
try:
    while True:
        os.write(out, progress.frame(progress.screen(folder)))
        ss = progress.read_all(folder)
        if ss and len(ss) == ss[0]["size"] and all(s["state"] == "finished" for s in ss):
            break
        time.sleep(progress.REDRAW)
except KeyboardInterrupt:
    pass
finally:
    os.write(out, b"\033[?25h")
