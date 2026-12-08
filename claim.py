"""
claim.py
Work sharing for every MPI script here: each rank takes the next item of the (same, broadcast) to-do list that no rank has
started yet, until none are left. An item is taken by creating .claims/<script>/<item index> (O_CREAT | O_EXCL: exactly one
rank succeeds, also across machines on a shared filesystem). Rank 0 calls fresh() before the broadcast; the others use the
folder only after it, so a folder left by a killed run never counts.
"""
import os, shutil, socket

DIR = ".claims"


def fresh(name):
    """(rank 0, before the broadcast of the to-do list) an empty claim folder for this run"""
    d = os.path.join(DIR, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)


def mine(name, items, rank):
    """the items this rank gets, one at a time: each claimed just before it is handed out (the claim file: host, rank)"""
    d = os.path.join(DIR, name)
    for i, x in enumerate(items):
        try:
            fd = os.open(os.path.join(d, str(i)), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        os.write(fd, f"{socket.gethostname()} rank {rank}\n".encode())
        os.close(fd)
        yield x
