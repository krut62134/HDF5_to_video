#!/usr/bin/env python3
"""
make_snapshots.py
Single frames of the movie where something changes: the frame where a change begins and the frame where it has fully
taken place. They are exactly the movie's frames (same timeline, viewers, settings, AMR view, overlay; every change to
the viewers for the movie is made here, in the page, never in the html files), so a change is checked in a few frames.

The list is "snapshots" in storyboard.json, in order; each entry is one of
    {"name": "first", "frame": 0}                               a frame of the movie
    {"name": "x", "file": 120}                                  the first frame of file 120
    {"name": "x", "at": "detonations.amr_in_file"}              the first frame of the file a storyboard entry names
                                                                (follows the storyboard when its numbers change)

Usage (in plot/):  mpirun -n <num> python3 make_snapshots.py storyboard.json 1080p
                   options as make_storyboard.py (--passes N, --rq X, --cpu), and --pick name1,name2 (only these)
  -> frames_snap_<quality>/NN_<name>.png and snapshots.txt (frame, video time, file of each)
Nothing is processed twice: AMR pages (html_amr), panels and colorbars (frame_cache) and frames each carry the signature
of what they were made from (data, settings, storyboard, code). A run remakes only what is out of date with this version
of the scripts (deleting the old version) and finishes what an interrupted run left half done.
"""
import os, re, sys, glob, shutil

PICK = None
if "--pick" in sys.argv:
    i = sys.argv.index("--pick")
    PICK = set(sys.argv[i + 1].split(","))
    del sys.argv[i:i + 2]
import make_storyboard as S

DEFAULT = [dict(name="first", frame=0),
           dict(name="amr_in_start", at="detonations.amr_in_file"),
           dict(name="amr_in_full", at="detonations.amr_in_full_file"),
           dict(name="amr_out_start", at="detonations.amr_out_file"),
           dict(name="amr_out_gone", at="detonations.amr_out_gone_file")]


def file_of(st):
    """the original file a frame shows"""
    s = (st["L"] or {}).get("html") or (st["R"] or {}).get("src") or ""
    m = re.search(r"(\d{6})(_ib\d+of\d+)?(_cellcenter\.html)?$", s)
    return int(m.group(1)) if m else None


def pick(FR, snaps):
    """[(name, frame)] of the snapshots found in the timeline"""
    got, F = [], [file_of(st) for st in FR]
    for s in snaps:
        if "frame" in s:
            i = s["frame"] % len(FR) if -len(FR) <= s["frame"] < len(FR) else None   # (-1: the last frame)
        else:
            if "at" in s:
                v = S.SB
                for k in s["at"].split("."):
                    v = v[k]
                f = int(v)
            else:
                f = int(s["file"])
            i = next((j for j, x in enumerate(F) if x is not None and x >= f), None)
        if i is None:
            print(f"  {s['name']}: not in the timeline ({s}), skipped", flush=True)
        else:
            got.append((s["name"], i))
    return sorted(got, key=lambda g: g[1])                # numbered in the movie's order (simulation time)


def main():
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    snaps = S.SB.get("snapshots", DEFAULT)
    if PICK:
        snaps = [s for s in snaps if s["name"] in PICK]
    FR = S.timeline()
    got = pick(FR, snaps) if rank == 0 else None
    got = comm.bcast(got, root=0)
    OUT = f"frames_snap_{S.QN}"                            # the named frames; the working files (frames by number, locks)
    S.FRAME_DIR, S.ONLY, S.MAKE_VIDEO = os.path.join(OUT, ".work"), {i for _, i in got}, False   # out of sight in .work
    if rank == 0:
        os.makedirs(S.FRAME_DIR, exist_ok=True)
        for p in glob.glob(os.path.join(OUT, "f_*.png")) + [os.path.join(OUT, n) for n in ("claims", "gpu_render", "page_slot_0", "page_slot_1", "page_slot_2", "page_slot_3")]:
            if os.path.exists(p):                         # (earlier runs: working files moved into .work, nothing remade)
                shutil.move(p, os.path.join(S.FRAME_DIR, os.path.basename(p))) if p.endswith(".png") else (shutil.rmtree(p) if os.path.isdir(p) else os.remove(p))          # (a frame already made by this version from the same inputs is kept)
        for k, (nm, i) in enumerate(got):
            print(f"  {k + 1:02d} {nm:<20s} frame {i:6d}  {i / S.FPS:7.2f} s  file {file_of(FR[i]):06d}", flush=True)
    comm.Barrier()
    if not got:
        return
    S.main()
    if rank == 0:
        for p in glob.glob(os.path.join(OUT, "[0-9][0-9]_*.png")):
            os.remove(p)
        lines = []
        for k, (nm, i) in enumerate(got):
            src = os.path.join(S.FRAME_DIR, f"f_{i:06d}.png")
            dst = os.path.join(OUT, f"{k + 1:02d}_{nm}.png")
            if os.path.exists(src):
                try:
                    os.link(src, dst)                         # the same file under its name: no second copy on disk
                except OSError:
                    shutil.copy(src, dst)
            lines.append(f"{k + 1:02d} {nm:<20s} frame {i:6d}  video {i / S.FPS:7.2f} s  file {file_of(FR[i]):06d}"
                         f"{'' if os.path.exists(src) else '  NOT MADE'}")
        open(os.path.join(OUT, "snapshots.txt"), "w").write("\n".join(lines) + "\n")
        print(f"-> {OUT}/: " + ", ".join(f"{k + 1:02d}_{nm}.png" for k, (nm, _) in enumerate(got)), flush=True)


if __name__ == "__main__":
    main()
