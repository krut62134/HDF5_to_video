#!/usr/bin/env python3
"""
reduce_all.py
Reduces every FLASH plot file in the current folder. The MPI ranks work in groups of RANKS_PER_FILE: each group does one
file at a time with the file's blocks split over its ranks (memory per rank ~ file / RANKS_PER_FILE), the groups do
different files at the same time: each group takes the next file (biggest first) that no group has started yet (claim, built in),
until none are left.
One file per field: OUT_DIR/<field>/<name>_<field>.h5 (each with the block corners, levels and time), so only
the fields needed can be copied around:
  - keeps only the leaf blocks with density >= DENS_MIN somewhere in the block (the star / ejecta wherever it is,
    no fixed cube; ambient fluff is dropped; block tree removed)
  - fields: temp, dens, lrat, pres (from the file), vort = |curl v| in 1/s (computed from velx, vely, velz;
    enstrophy = 0.5 * vort^2) and vmag = |v| = sqrt(velx^2 + vely^2 + velz^2) in cm/s
  - stores values as 16-bit log10 (precision ~0.0002 dex), gzip-compressed
  - NAME: before any file is written (rank 0, once for the whole run), the plot file's time is looked up among the
    reduced dens files already there (OUT_DIR/dens/*_dens.h5, time equal within TIME_TOL = 1e-9 s). Its own dens file
    (<plot file>_dens.h5) at that time: its own name. Else a dens file at that time (not the own dens file of another
    plot file here with the same time): every output of the plot file is written under THAT dens file's name. No dens
    file at that time (a fresh run: all of them): the plot file's own name. Two such dens files: the plot file is not made.
  - before the run, an existing vmag file whose time is a dens file's under another name is renamed to that name
  - an output that already exists is never overwritten: only the missing outputs of a plot file are written

Usage:  mpirun -n 128 python3 reduce_all.py
"""
import glob, os, shutil, socket, time, zlib
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"    # some shared filesystems fail on HDF5 file locks
import numpy as np, h5py
from mpi4py import MPI


class claim:                          # which group does which file (.claims/): built in, so this script runs on its own
    DIR = ".claims"

    @staticmethod
    def fresh(name):
        d = os.path.join(claim.DIR, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)

    @staticmethod
    def mine(name, items, rank):
        d = os.path.join(claim.DIR, name)
        for i, x in enumerate(items):
            try:
                fd = os.open(os.path.join(d, str(i)), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                continue
            os.write(fd, f"{socket.gethostname()} rank {rank}\n".encode())
            os.close(fd)
            yield x

DENS_MIN = 10.0                       # g/cm^3: a leaf block is kept if any of its cells is at least this dense
OUT_DIR = "reduced_dens"
TIME_TOL = 1e-9                       # s: a plot file and a reduced dens file are the same time within this
FIELDS = ["temp", "dens", "lrat", "pres"]
ALL = FIELDS + ["vort", "vmag"]       # what this script writes: every field (temp, dens, lrat, pres, vort, vmag)
CHUNK = 512                           # blocks processed at a time
RANKS_PER_FILE = 16                   # ranks working together on one file (all ranks on one file: set it to the -n value)
H5CHUNK = 64                          # blocks per compressed piece in the output files
VEL = ["velx", "vely", "velz"]        # read from the plot file to make vmag and vort (not written themselves)

world = MPI.COMM_WORLD
group, ngroups = world.Get_rank() // RANKS_PER_FILE, -(-world.Get_size() // RANKS_PER_FILE)
comm = world.Split(group, world.Get_rank())           # the ranks of this group
rank, size = comm.Get_rank(), comm.Get_size()

# a block padded to 18^3: texel (i, j, k) = cell (i-1, j-1, k-1); 0 and 17 are the neighbour cells
_t = np.arange(18)
K3, J3, I3 = np.meshgrid(_t, _t, _t, indexing="ij")
GHOST = ((I3 == 0) | (I3 == 17) | (J3 == 0) | (J3 == 17) | (K3 == 0) | (K3 == 17)).ravel()
OFF = np.stack([I3.ravel() - 1, J3.ravel() - 1, K3.ravel() - 1], 1)[GHOST].astype(np.float64)
OWN = ((np.clip(K3 - 1, 0, 15) * 16 + np.clip(J3 - 1, 0, 15)) * 16 + np.clip(I3 - 1, 0, 15)).ravel()


def read(f, k, idx):
    """field k of the blocks idx (sorted), read in contiguous pieces"""
    return np.concatenate([f[k][p[0]:p[-1] + 1][p - p[0]] for p in (idx[j:j + CHUNK] for j in range(0, len(idx), CHUNK))]
                          or [np.empty((0, 16, 16, 16), np.float32)])


def speed(f, idx):
    """|v| (cm/s, float32) of the blocks idx, computed CHUNK blocks at a time (sum of squares in float64)"""
    out = np.empty((len(idx), 16, 16, 16), np.float32)
    for c in range(0, len(idx), CHUNK):
        acc = 0.0
        for k in VEL:
            v = read(f, k, idx[c:c + CHUNK]).astype(np.float64)
            acc = acc + v * v
        out[c:c + CHUNK] = np.sqrt(acc)
    return out


def vorticity(f, nt, bb, blocks):
    """|curl v| (1/s) for the given blocks: central differences, neighbour cells taken from the adjacent blocks"""
    if len(blocks) == 0:
        return np.empty((0, 16, 16, 16), np.float32)
    lo, dx = bb[:, :, 0], (bb[:, 0, 1] - bb[:, 0, 0]) / 16  # cm
    m = dx[blocks].max()                                   # lookup grid around these blocks (+ one cell)
    S0 = 16 * dx[blocks].min()
    g0 = bb[0, :, 0] + np.floor((lo[blocks].min(0) - m - bb[0, :, 0]) / S0) * S0   # on the block grid of the domain
    n = np.ceil((bb[blocks, :, 1].max(0) + m - g0) / S0).astype(int)
    leaf = np.where((nt == 1) & np.all(bb[:, :, 1] > g0, 1) & np.all(bb[:, :, 0] < g0 + n * S0, 1))[0]
    IX = np.zeros(n[::-1], np.int32)                       # (z, y, x) -> leaf block number + 1
    a = np.clip(np.round((bb[leaf, :, 0] - g0) / S0).astype(int), 0, n)
    e = np.clip(np.round((bb[leaf, :, 1] - g0) / S0).astype(int), 0, n)
    for b, (x0, y0, z0), (x1, y1, z1) in zip(leaf, a, e):
        IX[z0:z1, y0:y1, x0:x1] = b + 1
    loc = np.full(len(nt), -1)                             # velocities of these leaf blocks only
    loc[leaf] = np.arange(len(leaf))
    V = [read(f, k, leaf).reshape(-1, 4096) for k in VEL]   # as stored in the plot file
    out = np.empty((len(blocks), 16, 16, 16), np.float32)
    for c in range(0, len(blocks), CHUNK):
        b = blocks[c:c + CHUNK]
        sb, sc = np.repeat(b[:, None], 18 ** 3, 1), np.broadcast_to(OWN, (len(b), 18 ** 3)).copy()
        P = lo[b][:, None, :] + (OFF[None] + 0.5) * dx[b][:, None, None]    # neighbour cell centres
        gi = np.floor((P - g0) / S0).astype(np.int64)
        ok = np.all((gi >= 0) & (gi < n), -1)
        gi[~ok] = 0
        nb = IX[gi[..., 2], gi[..., 1], gi[..., 0]].astype(np.int64) - 1
        ok &= nb >= 0
        nb[~ok] = 0
        ci = np.clip(np.floor((P - lo[nb]) / dx[nb][..., None]).astype(np.int64), 0, 15)
        sb[:, GHOST] = np.where(ok, nb, sb[:, GHOST])      # outside the data: own cell (one-sided difference)
        sc[:, GHOST] = np.where(ok, (ci[..., 2] * 16 + ci[..., 1]) * 16 + ci[..., 0], sc[:, GHOST])
        vx, vy, vz = [v[loc[sb], sc].astype(np.float64).reshape(-1, 18, 18, 18) for v in V]
        # centre of the cell each value comes from (neighbours can be bigger or smaller cells)
        X, Y, Z = [(lo[sb, d] + (sc // 16 ** d % 16 + 0.5) * dx[sb]).reshape(-1, 18, 18, 18) for d in range(3)]
        s = slice(1, 17)
        ddx = lambda q: (q[:, s, s, 2:] - q[:, s, s, :-2]) / (X[:, s, s, 2:] - X[:, s, s, :-2])
        ddy = lambda q: (q[:, s, 2:, s] - q[:, s, :-2, s]) / (Y[:, s, 2:, s] - Y[:, s, :-2, s])
        ddz = lambda q: (q[:, 2:, s, s] - q[:, :-2, s, s]) / (Z[:, 2:, s, s] - Z[:, :-2, s, s])
        out[c:c + len(b)] = np.sqrt((ddy(vz) - ddz(vy)) ** 2 + (ddz(vx) - ddx(vz)) ** 2 + (ddx(vy) - ddy(vx)) ** 2)
    return out


def store(name, k, a, mesh, c0, n):
    """16-bit log10 codes over the field's range in the whole file (0 = value <= 0). Every rank compresses its own pieces
    (exactly as HDF5's shuffle + gzip filters would), rank 0 only puts them into OUT_DIR/k/name_k.h5"""
    p = a[a > 0]
    lo = comm.allreduce(float(np.log10(p.min())) if p.size else np.inf, MPI.MIN)
    hi = comm.allreduce(float(np.log10(p.max())) if p.size else -np.inf, MPI.MAX)
    if lo > hi:
        lo, hi = 0.0, 1.0                                  # all zero (e.g. lrat before burning)
    m = a > 0
    q = np.where(m, 1 + np.round((np.log10(np.where(m, a, 1.0).astype(np.float64)) - lo) / (hi - lo) * 65534), 0)
    q = q.astype(np.uint16)
    pieces = []
    for j in range(0, len(q), H5CHUNK):
        c = np.zeros((H5CHUNK, 16, 16, 16), np.uint16)    # HDF5 stores the last piece full size too
        c[:len(q[j:j + H5CHUNK])] = q[j:j + H5CHUNK]
        pieces.append(zlib.compress(c.view(np.uint8).reshape(-1, 2).T.tobytes(), 4))   # shuffle, then deflate
    pieces = comm.gather((c0, pieces), root=0)
    if rank == 0:
        path = os.path.join(OUT_DIR, k, f"{name}_{k}.h5")
        with h5py.File(path + ".part", "w") as g:
            for key, value in mesh.items():
                g[key] = value
            d = g.create_dataset(k, shape=(n, 16, 16, 16), dtype=np.uint16, chunks=(H5CHUNK, 16, 16, 16),
                                 compression="gzip", compression_opts=4, shuffle=True)
            for p0, ps in pieces:
                for j, p in enumerate(ps):
                    d.id.write_direct_chunk((p0 + j * H5CHUNK, 0, 0, 0), p)
            d.attrs["log10_min"] = lo
            d.attrs["log10_max"] = hi
        os.replace(path + ".part", path)                   # only finished files get the final name


def file_time(path):
    """the simulation time of a plot or reduced file ("real scalars" time)"""
    with h5py.File(path, "r") as f:
        return float([v for n, v in f["real scalars"][:] if n.strip() == b"time"][0])


def dens_times():
    """{name: time} of the reduced dens files"""
    tm = {}
    for p in sorted(glob.glob(os.path.join(OUT_DIR, "dens", "*_dens.h5"))):
        tm[os.path.basename(p)[:-len("_dens.h5")]] = file_time(p)
    return tm


def fix_vmag_names():
    """rank 0, before the run: an existing vmag file whose time is the time of a dens file under another name is renamed
    to that dens name (no recompute). Two phases (all moves go through temporary names first, so chains and cycles
    work). A final name already taken by a correct file, or by another move, keeps that file; the other is left as
    <name>_vmag.h5.duplicate. A file with no dens file at its time is left alone (counted)."""
    dens = dens_times()
    moves, correct, unmatched = [], 0, 0
    for p in sorted(glob.glob(os.path.join(OUT_DIR, "vmag", "*_vmag.h5"))):
        name = os.path.basename(p)[:-len("_vmag.h5")]
        t = file_time(p)
        same = [n for n, tn in dens.items() if abs(tn - t) <= TIME_TOL]
        if name in same:                               # its own dens file has its time (also when another one has it too)
            correct += 1
        elif len(same) > 1:
            print(f"ERROR {p}: {len(same)} dens files have its time ({', '.join(same)}): left alone", flush=True)
            unmatched += 1
        elif not same:
            unmatched += 1
        else:
            moves.append((p, name, same[0]))
    if not moves and not unmatched:
        return
    folder = os.path.join(OUT_DIR, "vmag")
    for p, old, new in moves:                          # phase 1: all of them out of the way
        os.replace(p, p + ".moving")
    taken, done, dups = set(), 0, 0
    for p, old, new in moves:                          # phase 2: to the dens names
        target = os.path.join(folder, f"{new}_vmag.h5")
        if target in taken or os.path.exists(target):
            dups += 1
            keep = os.path.join(folder, f"{old}_vmag.h5.duplicate")
            os.replace(p + ".moving", keep)
            print(f"duplicate: {old}_vmag.h5 has the time of {new}_vmag.h5 (kept): left as {old}_vmag.h5.duplicate",
                  flush=True)
            continue
        taken.add(target)
        os.replace(p + ".moving", target)
        done += 1
        print(f"renamed {old}_vmag.h5 -> {new}_vmag.h5", flush=True)
    print(f"vmag names: {done} renamed, {dups} duplicates, {correct} already correct, {unmatched} with no dens file "
          f"at their time (left alone)", flush=True)


def reduce(inp, name, todo):
    """writes the outputs in todo under the name name (the others are left as they are); returns the file's time and numbers"""
    with h5py.File(inp, "r") as f:
        nt = f["node type"][:]
        bb = f["bounding box"][:]                          # cm
        r = np.array_split(np.arange(len(nt)), size)[rank]  # densest cell of every block, each rank a share
        dmax = np.concatenate(comm.allgather(f["dens"][r[0]:r[-1] + 1].reshape(-1, 4096).max(1)))
        cut = DENS_MIN
        keep = np.where((nt == 1) & (dmax >= cut))[0]
        c = np.array_split(np.arange(-(-len(keep) // H5CHUNK)), size)[rank]   # this rank's pieces of H5CHUNK blocks
        c0 = int(c[0]) * H5CHUNK if len(c) else 0
        mine = keep[c0:(int(c[-1]) + 1) * H5CHUNK] if len(c) else keep[:0]   # neighbouring in space (FLASH block order)
        mesh = {"bounding box": bb[keep], "refine level": f["refine level"][:][keep], "real scalars": f["real scalars"][:]}
        for k in FIELDS:
            if k in todo:
                store(name, k, read(f, k, mine), mesh, c0, len(keep))
        if "vort" in todo:
            store(name, "vort", vorticity(f, nt, bb, mine), mesh, c0, len(keep))
        if "vmag" in todo:
            store(name, "vmag", speed(f, mine), mesh, c0, len(keep))
        tsim = float([v for n, v in f["real scalars"][:] if n.strip() == b"time"][0])
    return tsim, cut, len(keep), (nt == 1).sum(), np.abs(bb[keep] / 1e5).max()


for k in ALL:
    os.makedirs(os.path.join(OUT_DIR, k), exist_ok=True)
if world.Get_rank() == 0:
    files = sorted(f for f in glob.glob("*hdf5_plt_cnt_*") if f.split("plt_cnt_")[-1].isdigit())   # plot files only
    files.sort(key=lambda f: -os.path.getsize(f))                                                  # biggest first
    fix_vmag_names()                                  # existing vmag files get the dens names of their time first
    # the name of each plot file: the reduced dens name with the same time, else its own name (built once, sent to all)
    # (decided here, before any group writes: the dens files this run writes do not change it)
    dens = dens_times()
    times = {inp: file_time(inp) for inp in files}
    work = []
    for inp in files:
        t = times[inp]
        same = [n for n, tn in dens.items() if abs(tn - t) <= TIME_TOL]
        if inp in same:                               # its own dens file has its time: its own name
            same = [inp]
        else:                                         # a dens file of another plot file here with this time is that one's
            same = [n for n in same if not (n in times and abs(times[n] - t) <= TIME_TOL)]
        if len(same) > 1:
            print(f"ERROR {inp}: {len(same)} reduced dens files have time {t!r} s ({', '.join(same)}): not made", flush=True)
            continue
        work.append((inp, same[0] if same else inp))  # no dens file at this time (e.g. a fresh run): its own name
    claim.fresh("reduce_all")                         # (before the bcast: no group claims from an old run's folder)
else:
    work = None
work = world.bcast(work)


def group_items():
    """this group's work items: its rank 0 takes the next one no group has started, the group's other ranks follow"""
    mine = claim.mine("reduce_all", work, world.Get_rank()) if rank == 0 else None
    while True:
        it = comm.bcast(next(mine, None) if rank == 0 else None, root=0)
        if it is None:
            return
        yield it


for inp, name in group_items():
    outs = {k: os.path.join(OUT_DIR, k, f"{name}_{k}.h5") for k in ALL}
    # the outputs still missing (decided by rank 0): only these are written, an existing output is never overwritten
    todo = comm.bcast([k for k in ALL if not os.path.exists(outs[k])] if rank == 0 else None, root=0)
    if not todo:
        if rank == 0:
            print(f"[group {group}] {inp} -> {name}: already done, skipped", flush=True)
        continue
    t0 = time.time()
    tsim, cut, nk, nl, ext = reduce(inp, name, todo)
    if rank == 0:
        print(f"[group {group}] {inp} -> {name}: t = {tsim:.4f} s, density cut {cut:.3g} g/cm^3, kept {nk} of {nl} leaf blocks, out to {ext:.0f} km, "
              f"{os.path.getsize(inp) / 1e6:.0f} MB, wrote {', '.join(todo)} ({sum(os.path.getsize(outs[k]) for k in todo) / 1e6:.0f} MB), "
              f"{time.time() - t0:.0f} s", flush=True)
