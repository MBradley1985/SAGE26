#!/usr/bin/env python

import h5py as h5
from multiprocessing import shared_memory
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os
import re
import atexit
import collections
import pickle
import resource
import subprocess
import sys
import time
import argparse
import builtins
import glob

from random import sample, seed

import warnings
warnings.filterwarnings("ignore")

# ========================== USER OPTIONS ==========================
# These are fallback defaults - parameters will be read from HDF5 file

# Plotting options (these are not in HDF5, so keep as user options)
whichimf = 1        # 0=Salpeter; 1=Chabrier
dilute = 7500       # Number of galaxies to plot in scatter plots
sSFRcut = -11.0     # Divide quiescent from star forming galaxies

OutputFormat = '.png'
plt.rcParams["figure.figsize"] = (8.34,6.25)
plt.rcParams["figure.dpi"] = 96
plt.rcParams["font.size"] = 14

plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['axes.titlecolor'] = 'black'
plt.rcParams['text.color'] = 'black'
plt.rcParams['legend.facecolor'] = 'white'
plt.rcParams['legend.edgecolor'] = 'black'


# ==================================================================

DEFAULT_INPUT = './output/millennium/model_*.hdf5'


def _natural_key(path):
    """Sort model_2.hdf5 before model_10.hdf5 rather than after it."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', path)]


def _expand_master(filepath):
    """
    Replace a master index file with the per-core files it links to.

    SAGE also writes a small model.hdf5 next to model_0.hdf5, model_1.hdf5, ... whose
    Core_N groups are external links to those files. It carries no Snap_ groups of its
    own but does claim frac_volume_processed = 1.0, so feeding it in alongside the real
    files would double the summed volume and halve every mass function. Expand it to
    what it points at; drop files without snapshots or simulation metadata.
    """
    if re.search(r'_sed(_\d+)?\.hdf5$', filepath):
        return []    # a run's SED file, found from its model file (find_sed_files)
    try:
        with h5.File(filepath, 'r') as f:
            if any(key.startswith('Snap_') for key in f.keys()):
                if 'Header/Simulation' not in f:
                    print(f"  Warning: {filepath} has no Header/Simulation metadata; "
                          "skipping it")
                    return []
                return [filepath]
            base = os.path.dirname(os.path.abspath(filepath))
            linked = []
            for key in f.keys():
                link = f.get(key, getlink=True)
                if isinstance(link, h5.ExternalLink):
                    target = os.path.normpath(os.path.join(base, link.filename))
                    if os.path.isfile(target):
                        linked.append(target)
    except (OSError, KeyError) as exc:
        print(f"  Warning: could not read {filepath} ({exc}); skipping it")
        return []

    if linked:
        print(f"  {os.path.basename(filepath)} is a master index; using its "
              f"{len(linked)} linked files instead")
    else:
        print(f"  Warning: {filepath} contains no snapshots; skipping it")
    return linked


def resolve_input_files(patterns):
    """
    Turn the positional argument(s) into a sorted, de-duplicated list of model files.

    Accepts any mix of: a directory (all model_*.hdf5 inside it), a single .hdf5 file,
    a quoted glob pattern, or -- because an unquoted glob is expanded by the shell
    before argparse ever sees it -- many already-expanded file paths at once.
    """
    if not patterns:
        patterns = [DEFAULT_INPUT]

    files = []
    for pattern in patterns:
        if os.path.isdir(pattern):
            matches = glob.glob(os.path.join(pattern, 'model_*.hdf5'))
            if not matches:  # some runs write a single unnumbered model file
                matches = glob.glob(os.path.join(pattern, '*.hdf5'))
        elif glob.has_magic(pattern):
            matches = glob.glob(pattern)
        elif os.path.isfile(pattern):
            matches = [pattern]
        else:
            # A bare prefix such as output/millennium/model -> model*.hdf5
            matches = glob.glob(pattern + '*.hdf5')
        for m in matches:
            if os.path.isfile(m):
                files.extend(_expand_master(m))

    # De-duplicate on the resolved path so overlapping patterns can't double-count a
    # file -- VolumeFraction is summed over the list, so a repeat would inflate the volume.
    seen = set()
    unique = []
    for f in sorted(files, key=_natural_key):
        key = os.path.realpath(f)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def get_script_dir():
    """Get the directory where this script is located"""
    return os.path.dirname(os.path.abspath(__file__))


def read_simulation_params(filepath):
    """
    Read simulation parameters from HDF5 file header.
    Returns a dictionary with all relevant parameters.
    """
    params = {}

    with h5.File(filepath, 'r') as f:
        # Read from Header/Simulation
        sim = f['Header/Simulation']
        params['Hubble_h'] = float(sim.attrs['hubble_h'])
        params['BoxSize'] = float(sim.attrs['box_size'])
        params['Omega'] = float(sim.attrs['omega_matter'])
        params['OmegaLambda'] = float(sim.attrs['omega_lambda'])
        params['PartMass'] = float(sim.attrs['particle_mass'])

        # Read from Header/Runtime
        runtime = f['Header/Runtime']
        params['VolumeFraction'] = float(runtime.attrs['frac_volume_processed'])
        params['SFprescription'] = int(runtime.attrs['SFprescription'])

        # Read snapshot info - these are the redshifts for ALL snapshots
        params['redshifts'] = np.array(f['Header/snapshot_redshifts'])
        params['output_snapshots'] = np.array(f['Header/output_snapshots'])

        # Find available snapshot groups in the file
        snap_groups = [key for key in f.keys() if key.startswith('Snap_')]
        snap_numbers = sorted([int(s.replace('Snap_', '')) for s in snap_groups])
        params['available_snapshots'] = snap_numbers
        params['first_snapshot'] = min(snap_numbers) if snap_numbers else 0
        params['last_snapshot'] = max(snap_numbers) if snap_numbers else 0

    return params


# Fields the output does not carry (OutputFields): read_hdf gives NaN for them, so the
# plots that need them come out empty, and they are listed at the end.
MISSING_FIELDS = set()


# ------------------------------------------------------------------------------------------
# MPI, as SAGE26 itself runs: every rank takes its own share of the output files (whole
# files, balanced by galaxy count, so each halo's galaxies stay on one rank), works out its
# part of every figure, and the parts are combined: sums and counts are added, extremes
# compared, and medians and percentiles found exactly by narrowing a histogram over all
# ranks until few enough values are left to pick from. Scatter plots draw a fixed share of
# galaxies chosen by a hash of their GalaxyIndex (the same galaxies however many ranks).
# Rank 0 draws and saves every figure. Run as  srun/mpirun -np N python3 <script> ...;
# without mpirun (or without mpi4py) it is one rank, reading every file.
#
# Every rank runs every line, so anything that decides what happens next (a count, a range)
# must come from these helpers, which give every rank the same answer.
try:
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD
except ImportError:
    if int(os.environ.get('SLURM_NTASKS', '1')) > 1 or int(os.environ.get('OMPI_COMM_WORLD_SIZE', '1')) > 1:
        # launched as several tasks: without mpi4py each would draw every figure on its own
        sys.exit('Several tasks but no mpi4py: install it for this Python (pip install --user mpi4py, '
                 'with the MPI module SAGE26 was built with loaded), or run one task.')
    MPI = COMM = None
RANK = COMM.Get_rank() if COMM is not None else 0
NRANKS = COMM.Get_size() if COMM is not None else 1
IS_ROOT = RANK == 0
_builtin_print = builtins.print


def print(*args, **kwargs):
    """One copy of every message, from rank 0."""
    if IS_ROOT:
        _builtin_print(*args, **kwargs)


def abort_on_error(exc_type, exc, tb):
    """An error on any rank stops the whole job (the other ranks would wait for it forever)."""
    sys.__excepthook__(exc_type, exc, tb)
    sys.stderr.flush()
    if NRANKS > 1:
        COMM.Abort(1)


sys.excepthook = abort_on_error


def bcast(obj):
    """rank 0's obj on every rank."""
    return COMM.bcast(obj, root=0) if NRANKS > 1 else obj


def _allreduce(a, op):
    if NRANKS == 1:
        return a
    out = np.empty_like(a)
    COMM.Allreduce(a, out, op=op)
    return out


def gsum(x):
    """Sum over every rank's galaxies: of an array's elements (a number), or of a per-rank
    number or array (element by element), in double precision."""
    a = np.asarray(x)
    a = a.astype(np.float64 if a.dtype.kind in 'fc' else np.int64)
    out = _allreduce(np.atleast_1d(a), MPI.SUM if MPI else None)
    return out if a.ndim else out[0].item()


def gcount(x):
    """Number of galaxies over every rank: of an index array's length, or a mask's True values."""
    x = np.asarray(x)
    return gsum(np.count_nonzero(x) if x.dtype == bool else x.size)


def gmin(x):
    """Smallest value over every rank (inf if there are none)."""
    x = np.asarray(x)
    local = np.array([np.min(x) if x.size else np.inf], dtype=np.float64)
    return _allreduce(local, MPI.MIN if MPI else None)[0].item()


def gmax(x):
    """Largest value over every rank (-inf if there are none)."""
    x = np.asarray(x)
    local = np.array([np.max(x) if x.size else -np.inf], dtype=np.float64)
    return _allreduce(local, MPI.MAX if MPI else None)[0].item()


def gmean(x):
    """Mean over every rank (nan if there are none)."""
    n = gsum(np.size(x))
    return gsum(np.sum(x, dtype=np.float64)) / n if n else np.nan


def gstd(x):
    """Standard deviation over every rank, as np.std (nan if there are none)."""
    n = gsum(np.size(x))
    if not n:
        return np.nan
    mean = gsum(np.sum(x, dtype=np.float64)) / n
    return np.sqrt(gsum(np.sum((np.asarray(x, dtype=np.float64) - mean)**2)) / n)


def ghistogram(x, bins=10, range=None, weights=None, density=False):
    """np.histogram over every rank's galaxies (a range from the data is the global one)."""
    x = np.asarray(x)
    if range is None and np.ndim(bins) == 0:
        range = (gmin(x), gmax(x))
        if not np.all(np.isfinite(range)):
            range = (0.0, 1.0)
    counts, edges = np.histogram(x, bins=bins, range=range, weights=weights)
    counts = gsum(counts)
    if density:
        total = counts.sum()
        counts = counts / total / np.diff(edges) if total else counts * 0.0
    return counts, edges


def ghistogram2d(x, y, bins, range=None, weights=None):
    """np.histogram2d over every rank's galaxies (give the bin edges or a range)."""
    counts, xedges, yedges = np.histogram2d(x, y, bins=bins, range=range, weights=weights)
    return gsum(counts), xedges, yedges


def _order_statistics(x, ks):
    """The values with global (0-based, sorted) positions ks, over every rank's x (no NaN)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    ks = [int(k) for k in ks]
    # infinities sort to the ends; the narrowing below works on the finite values
    n_low, n_high = gcount(x == -np.inf), gcount(x == np.inf)
    n_finite = gsum(x.size) - n_low - n_high
    x = x[np.isfinite(x)]
    lo0, hi0 = gmin(x), gmax(x)
    out = []
    for k in ks:
        if k < n_low or k >= n_low + n_finite:
            out.append(-np.inf if k < n_low else np.inf)
            continue
        k -= n_low
        lo, hi, closed, below = lo0, hi0, True, 0    # the value is in [lo, hi) ([lo, hi] if closed)
        while True:
            inside = (x >= lo) & ((x <= hi) if closed else (x < hi))
            n_inside = gcount(inside)
            if n_inside <= 4096 or not hi > lo:
                if not hi > lo:
                    out.append(lo)
                    break
                vals = x[inside]
                if NRANKS > 1:
                    vals = np.concatenate(COMM.allgather(vals))
                out.append(np.sort(vals)[k - below])
                break
            edges = np.linspace(lo, hi, 257)
            if not np.all(np.diff(edges) > 0):
                # too narrow to split further: the few distinct values left, with their counts
                vals, counts = np.unique(x[inside], return_counts=True)
                if NRANKS > 1:
                    parts = COMM.allgather((vals, counts))
                    vals = np.concatenate([p[0] for p in parts])
                    counts = np.concatenate([p[1] for p in parts])
                    vals, inv = np.unique(vals, return_inverse=True)
                    counts = np.bincount(inv, weights=counts)
                out.append(vals[int(np.searchsorted(np.cumsum(counts), k - below, side='right'))])
                break
            counts, edges = np.histogram(x[inside], bins=edges)
            counts = gsum(counts)
            j = int(np.searchsorted(np.cumsum(counts), k - below, side='right'))
            below += int(counts[:j].sum())
            lo, hi, closed = edges[j], edges[j + 1], closed and j == len(counts) - 1
    return out


def gpercentile(x, q):
    """np.percentile (default, linear) over every rank's galaxies; q a number or a list."""
    n = gsum(np.size(x))
    qs = np.atleast_1d(np.asarray(q, dtype=np.float64))
    if n == 0:
        out = np.full(len(qs), np.nan)
    elif gcount(np.isnan(np.asarray(x, dtype=np.float64))):
        out = np.full(len(qs), np.nan)
    else:
        pos = qs / 100.0 * (n - 1)
        k0 = np.floor(pos).astype(np.int64)
        k1 = np.minimum(k0 + 1, n - 1)
        need = sorted(set(k0.tolist()) | set(k1.tolist()))
        vals = dict(zip(need, _order_statistics(x, need)))
        t = pos - k0
        # numpy's own interpolation between the two neighbours (as it treats infinities)
        with np.errstate(invalid='ignore'):
            out = np.array([np.percentile([vals[i], vals[j]], 100.0 * f) for i, j, f in zip(k0, k1, t)])
    return out if np.ndim(q) else out[0]


def gmedian(x):
    """np.median over every rank's galaxies."""
    return gpercentile(x, 50.0)


def _hash01(ids):
    """A fixed pseudo-random number in [0, 1) for each id (splitmix64)."""
    z = np.asarray(ids).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over='ignore'):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


def pick(ids, n):
    """
    Which of these galaxies (by GalaxyIndex) to draw so about n are drawn over every rank:
    a mask, all True when there are no more than n. The same galaxies however many ranks.
    """
    total = gsum(np.size(ids))
    if total <= n:
        return np.ones(len(ids), dtype=bool)
    return _hash01(ids) < n / total


def gather(*arrays):
    """Every rank's arrays joined on rank 0 (rank order); empty arrays on the other ranks."""
    if NRANKS == 1:
        return arrays if len(arrays) != 1 else arrays[0]
    parts = COMM.gather(arrays, root=0)
    if IS_ROOT:
        out = tuple(np.concatenate([np.asarray(p[i]) for p in parts]) for i in range(len(arrays)))
    else:
        out = tuple(np.asarray(a)[:0] for a in arrays)
    return out if len(arrays) != 1 else out[0]


_layouts = {}         # (file, group) -> {dataset: (shape, dtype)}, None if no such group


def _layout(filepath, group):
    """Every dataset's shape and dtype in one file's group (read once, then kept)."""
    key = (filepath, group)
    if key not in _layouts:
        with h5.File(filepath, 'r') as f:
            if group not in f:
                _layouts[key] = None
            else:
                g = f[group]
                _layouts[key] = {k: (g[k].shape, g[k].dtype) for k in g if isinstance(g[k], h5.Dataset)}
    return _layouts[key]


# A file bigger than PIECE_GALAXIES (at any snapshot) is read in pieces, so a task's memory
# is set by the piece, not by the biggest file. Pieces are cut where the halo changes (a
# halo's galaxies are stored together), so no halo is split.
PIECE_GALAXIES = int(float(os.environ.get('ALLRESULTS_PIECE_GALAXIES', 4e6)))


class Piece:
    """
    Part k of K of one model file: the same part (galaxies between two cuts) at every
    snapshot, and in the SED file beside it (on(path)), the cuts taken from the model file.
    """

    def __init__(self, path, k, K, cuts_from=None):
        self.path, self.k, self.K = path, k, K
        self.cuts_from = path if cuts_from is None else cuts_from

    def on(self, path):
        """The same galaxies in another file written beside the model file (its SED file)."""
        return Piece(path, self.k, self.K, self.cuts_from)

    def rows(self, group):
        """First and last+1 rows of this piece in group."""
        cuts = _piece_cuts(self.cuts_from, group, self.K)
        return cuts[self.k], cuts[self.k + 1]

    def size(self, group):
        start, stop = self.rows(group)
        return stop - start


_cuts = {}    # (file, group, K) -> the K + 1 row cuts


def _piece_cuts(path, group, K):
    """Rows that cut a file's group into K pieces of about equal size, each at a halo boundary."""
    key = (path, group, K)
    if key not in _cuts:
        layout = _layout(path, group)
        n = layout['GalaxyIndex'][0][0] if layout and 'GalaxyIndex' in layout else 0
        cuts = [0]
        with h5.File(path, 'r') as f:
            cgi = f[group]['CentralGalaxyIndex'] if K > 1 and n > 0 and 'CentralGalaxyIndex' in layout else None
            for j in range(1, K):
                c = max(j * n // K, cuts[-1])
                if cgi is not None and 0 < c < n:
                    step = 4096
                    while True:    # move the cut on to the first row of the next halo
                        window = cgi[c - 1:min(c - 1 + step, n)]
                        change = np.flatnonzero(window[1:] != window[:-1])
                        if change.size:
                            c += int(change[0])
                            break
                        if c - 1 + step >= n:
                            c = n
                            break
                        step *= 4
                cuts.append(c)
        cuts.append(n)
        _cuts[key] = cuts
    return _cuts[key]


def _galaxies_per_snapshot(path):
    with h5.File(path, 'r') as f:
        return {g: len(f[g]['GalaxyIndex']) for g in f if g.startswith('Snap_') and 'GalaxyIndex' in f[g]}


def assign_pieces(files, groups):
    """
    This rank's share of the files, as pieces (see Piece): a run of pieces, in file order, as
    SAGE26 hands out its tree files (so gathered points come in file order), cut where the
    galaxies in groups divide most evenly between the ranks. Pieces are sized by the largest of
    groups (the snapshots this script reads) and do not depend on the number of ranks.
    """
    plan = None
    if IS_ROOT:
        plan = []
        for fp in files:
            n = _galaxies_per_snapshot(fp)
            K = max(1, int(np.ceil(max([n.get(g, 0) for g in groups], default=0) / PIECE_GALAXIES)))
            weight = sum(n.get(g, 0) for g in groups) / K
            plan += [(fp, k, K, weight) for k in range(K)]
    plan = bcast(plan)
    pieces = [Piece(fp, k, K) for fp, k, K, _ in plan]
    if NRANKS == 1:
        return pieces
    sizes = np.array([w for *_, w in plan], dtype=np.float64)
    if len(pieces) < NRANKS:
        print(f'  {NRANKS} ranks but only {len(pieces)} pieces: {NRANKS - len(pieces)} rank(s) have nothing to read')
    # piece i goes to the rank whose share holds the middle of its galaxies
    middle = np.cumsum(sizes) - 0.5 * sizes
    owner = np.minimum((middle / max(sizes.sum(), 1.0) * NRANKS).astype(int), NRANKS - 1)
    if sizes.sum() == 0:
        owner = np.arange(len(pieces)) * NRANKS // max(len(pieces), 1)
    return [p for p, r in zip(pieces, owner) if r == RANK]


READ_AHEAD_ON = os.environ.get('ALLRESULTS_READ_AHEAD', '1') != '0'
# Several readers share the next piece's rows between them.
READERS = max(1, int(os.environ.get('ALLRESULTS_READERS', 4)))
TEST_READ_DELAY = float(os.environ.get('ALLRESULTS_TEST_READ_DELAY', 0))    # (tests: a slow disk)
FIELDS_USED = {}    # (group, 'model' or 'sed') -> the fields read at that snapshot, in order
SED_BESIDE = {}     # model file -> the SED file beside it

# Block reading. SAGE26 writes every field in compressed chunks of 8192 galaxies, and it writes
# the same 8192 galaxies of every field next to each other in the file, so one field's chunks
# are spread through the whole file. Read through h5py, every chunk is its own small request
# (~12 kB), and on Lustre each request waits ~10 ms whatever its size: that waiting was what
# held the jobs back. block_read instead finds where the chunks of all the fields it is asked
# for lie, reads neighbouring ones (less than BLOCK_GAP apart) in one large request, and
# unpacks them itself (deflate, shuffle: SAGE26's filters; anything else goes through h5py).
# The values are the same bytes h5py gives. The readers run this same code.
BLOCK_CODE = r'''
import os, time, zlib
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np

BLOCK_GAP = int(float(os.environ.get('ALLRESULTS_BLOCK_GAP', 32 << 10)))
BLOCK_THREADS = max(1, int(os.environ.get('ALLRESULTS_BLOCK_THREADS', 8)))
BLOCK_MAX = 2 << 20                      # bytes per request at most
_BLOCK_DELAY = float(os.environ.get('ALLRESULTS_TEST_READ_DELAY', 0))    # (tests: per request)
_blk_files = {}                          # path -> (h5py file, descriptor), the last two
_blk_tables = {}                         # (path, group, field) -> chunk table, or False
_blk_pool = []
BLOCK_STATS = [0, 0]                     # requests, bytes asked of the disk


def _blk_open(path):
    if path not in _blk_files:
        if len(_blk_files) >= 2:
            old = next(iter(_blk_files))
            f, fd = _blk_files.pop(old)
            f.close()
            os.close(fd)
            for key in [k for k in _blk_tables if k[0] == old]:
                del _blk_tables[key]
        _blk_files[path] = (h5py.File(path, 'r'), os.open(path, os.O_RDONLY))
    return _blk_files[path]


def _blk_table(path, group, field):
    """How one field is stored, if block_read can read it itself (else False). Where its
    chunks lie is kept in arrays (20 B a chunk), for the last two files only."""
    key = (path, group, field)
    if key not in _blk_tables:
        ds = _blk_open(path)[0][group][field]
        table = False
        try:
            plist = ds.id.get_create_plist()
            filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
            if (ds.chunks is not None and ds.ndim == 1 and ds.dtype.kind in 'fiub' and
                    all(c in (h5py.h5z.FILTER_DEFLATE, h5py.h5z.FILTER_SHUFFLE) for c in filters)):
                C = ds.chunks[0]
                n = -(-ds.shape[0] // C)
                table = {'ds': ds, 'C': C, 'dtype': ds.dtype, 'filters': filters,
                         'offset': np.full(n, -2, np.int64),    # -2 not looked up, -1 not written
                         'size': np.zeros(n, np.int64), 'mask': np.zeros(n, np.uint32)}
                if hasattr(ds.id, 'chunk_iter'):     # all chunks in one pass
                    table['offset'][:] = -1

                    def note(info, t=table):
                        c = info.chunk_offset[0] // C
                        t['offset'][c], t['size'][c], t['mask'][c] = info.byte_offset, info.size, info.filter_mask
                    ds.id.chunk_iter(note)
        except Exception:
            table = False
        _blk_tables[key] = table
    return _blk_tables[key]


def _blk_chunk(table, c):
    """(byte offset, size, filter mask) of chunk c, None if it was never written."""
    if table['offset'][c] == -2:
        info = table['ds'].id.get_chunk_info_by_coord((c * table['C'],))
        table['offset'][c] = -1 if info.byte_offset is None else info.byte_offset
        table['size'][c], table['mask'][c] = info.size or 0, info.filter_mask or 0
    if table['offset'][c] < 0:
        return None
    return int(table['offset'][c]), int(table['size'][c]), int(table['mask'][c])


def _blk_pread(fd, n, offset):
    parts = []
    BLOCK_STATS[0] += 1
    BLOCK_STATS[1] += n
    while n > 0:
        b = os.pread(fd, n, offset)
        if not b:
            raise IOError('file ended early')
        parts.append(b)
        n -= len(b)
        offset += len(b)
    if _BLOCK_DELAY:
        time.sleep(_BLOCK_DELAY)
    return memoryview(parts[0] if len(parts) == 1 else b''.join(parts))


def _blk_decode(raw, mask, table):
    dtype = table['dtype']
    for i in reversed(range(len(table['filters']))):
        if mask & (1 << i):
            continue
        if table['filters'][i] == h5py.h5z.FILTER_DEFLATE:
            raw = zlib.decompress(raw)
        elif dtype.itemsize > 1:                 # shuffle: byte k of every value together
            shuffled = np.frombuffer(raw, np.uint8)
            plain = np.empty(shuffled.size, np.uint8)
            plain.reshape(-1, dtype.itemsize).T[...] = shuffled.reshape(dtype.itemsize, -1)
            raw = plain
    return np.frombuffer(raw, dtype)


def block_read(path, group, fields, start, stop, outs):
    """Rows start:stop of these fields of one file into outs (one array of stop-start rows
    each). Chunks less than BLOCK_GAP apart are read in one request; BLOCK_THREADS requests
    are in flight at once (the waiting on the disk releases Python's lock)."""
    f, fd = _blk_open(path)
    tables, wanted = [], []
    for j, field in enumerate(fields):
        table = _blk_table(path, group, field)
        spots = []
        if table:
            C = table['C']
            for c in range(start // C, (stop - 1) // C + 1):
                spot = _blk_chunk(table, c)
                if spot is None:
                    table, spots = False, []
                    break
                spots.append(spot + (j, c))
        if not table:
            outs[j][...] = f[group][field][start:stop]
        tables.append(table)
        wanted += spots
    wanted.sort()
    runs, i = [], 0
    while i < len(wanted):
        first, end, k = wanted[i][0], wanted[i][0] + wanted[i][1], i + 1
        while (k < len(wanted) and wanted[k][0] - end <= BLOCK_GAP and
               wanted[k][0] + wanted[k][1] - first <= BLOCK_MAX):
            end = max(end, wanted[k][0] + wanted[k][1])
            k += 1
        runs.append((first, end, wanted[i:k]))
        i = k

    def fetch(run):
        first, end, spots = run
        buf = _blk_pread(fd, end - first, first)
        for offset, size, mask, j, c in spots:
            C = tables[j]['C']
            values = _blk_decode(buf[offset - first:offset - first + size], mask, tables[j])
            lo, hi = max(start, c * C), min(stop, (c + 1) * C)
            outs[j][lo - start:hi - start] = values[lo - c * C:hi - c * C]

    if BLOCK_THREADS > 1 and len(runs) > 1:
        if not _blk_pool:
            _blk_pool.append(ThreadPoolExecutor(BLOCK_THREADS))
        list(_blk_pool[0].map(fetch, runs))
    else:
        for run in runs:
            fetch(run)
'''
exec(BLOCK_CODE)

# Reading ahead: while a task works on one piece, reader processes beside it read the next
# piece's fields (the ones the figures asked for at that snapshot last time) into shared
# memory, each reader a share of the rows, so the task does not sit waiting on the disk. h5py
# holds Python's lock while it reads, so threads could not do this. ALLRESULTS_READ_AHEAD=0
# turns it off.
ROW_ALIGN = 8192    # readers' shares start on SAGE26's chunk boundaries


def _shares(start, stop, n):
    """Rows start:stop cut into at most n runs, each starting on a ROW_ALIGN boundary."""
    base = (start // ROW_ALIGN) * ROW_ALIGN
    step = max(1, -(-(stop - base) // n // ROW_ALIGN)) * ROW_ALIGN
    cuts = [start] + list(range(base + step, stop, step)) + [stop]
    return list(zip(cuts[:-1], cuts[1:]))


class ReadAhead:
    CODE = BLOCK_CODE + r'''
import pickle, sys
from multiprocessing import shared_memory, resource_tracker
inp, out = sys.stdin.buffer, sys.stdout.buffer
while True:
    try:
        req = pickle.load(inp)
    except EOFError:
        break
    if req is None:
        break
    path, group, fields, start, stop = req
    shms, views, reply = [], [], []
    try:
        g = _blk_open(path)[0][group]
        for field in fields:
            ds = g[field]
            dtype = np.dtype(np.float32) if ds.dtype.kind == 'f' else ds.dtype
            shape = (stop - start,) + ds.shape[1:]
            shm = shared_memory.SharedMemory(create=True, size=max(int(np.prod(shape)) * dtype.itemsize, 1))
            try:
                resource_tracker.unregister(shm._name, 'shared_memory')    # the task unlinks it
            except Exception:
                pass
            shms.append(shm)
            views.append(np.ndarray(shape, dtype=dtype, buffer=shm.buf))
            reply.append((shm.name, dtype.str, shape))
        block_read(path, group, fields, start, stop, views)
    except Exception as exc:
        for shm in shms:
            shm.unlink()
        reply = ('error', repr(exc))
    del views
    for shm in shms:
        shm.close()
    pickle.dump(reply, out)
    out.flush()
'''

    def __init__(self):
        self.procs = []                       # the reader processes
        self.pending = []                     # for each, its requests whose replies are not yet taken
        self.asked = {}                       # key -> the readers still to reply for it (one per part)
        self.ready = {}                       # key -> [(first row, shared memory name, dtype, shape)]
        self.failed = set()                   # keys a reader could not read
        self.keep = set()                     # the units whose fields may be held
        self.hits = self.misses = 0

    @staticmethod
    def units(piece, group):
        """The (file, group, rows) read for a piece: its model file, and its SED file if any."""
        start, stop = piece.rows(group)
        files = [('model', piece.path)]
        if piece.path in SED_BESIDE:
            files.append(('sed', SED_BESIDE[piece.path]))
        return [(role, (path, group, start, stop)) for role, path in files]

    @staticmethod
    def _drop(part):
        try:
            shm = shared_memory.SharedMemory(name=part[1])
            shm.close()
            shm.unlink()
        except FileNotFoundError:
            pass

    def _forget(self, key):
        for part in self.ready.pop(key, ()):
            self._drop(part)
        self.failed.discard(key)

    def _take(self, r):
        """The oldest reply of reader r."""
        unit, fields, first = self.pending[r].popleft()
        reply = pickle.load(self.procs[r].stdout)
        for j, field in enumerate(fields):
            key = unit + (field,)
            self.asked[key].remove(r)
            if not self.asked[key]:
                del self.asked[key]
            if reply[0] == 'error':
                self.failed.add(key)
            elif unit in self.keep:
                self.ready.setdefault(key, []).append((first,) + tuple(reply[j]))
            else:
                self._drop((first,) + tuple(reply[j]))
        if unit not in self.keep:
            for field in fields:
                if unit + (field,) not in self.asked:
                    self._forget(unit + (field,))

    def begin(self, piece, group, *after):
        """Work moves to (piece, group): free what is not for it, and ask for the units after
        it (after: next piece, next group, the one after that, ...)."""
        if not READ_AHEAD_ON:
            return
        nxt = [x for i in range(0, len(after), 2) for x in self.units(after[i], after[i + 1])]
        self.keep = {u for _, u in self.units(piece, group) + nxt}
        for key in [k for k in set(self.ready) | self.failed if k[:4] not in self.keep]:
            self._forget(key)
        for role, unit in nxt:
            next_group = unit[1]
            fields = FIELDS_USED.get((next_group, role))
            if not fields:    # first piece at this snapshot: the fields used at the others
                fields = {x: None for (g, ro), used in list(FIELDS_USED.items()) if ro == role for x in used}
            layout = _layout(unit[0], next_group) if fields else None
            if not layout or unit[3] <= unit[2]:
                continue
            fields = [x for x in fields if x in layout and unit + (x,) not in self.ready
                      and unit + (x,) not in self.asked]
            if not fields:
                continue
            if not self.procs:
                self.procs = [subprocess.Popen([sys.executable, '-c', self.CODE],
                                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                              for _ in range(READERS)]
                self.pending = [collections.deque() for _ in self.procs]
                atexit.register(self.close)
            for r, (a, b) in enumerate(_shares(unit[2], unit[3], len(self.procs))):
                pickle.dump((unit[0], next_group, fields, a, b), self.procs[r].stdin)
                self.procs[r].stdin.flush()
                self.pending[r].append((unit, fields, a))
                for x in fields:
                    self.asked.setdefault(unit + (x,), []).append(r)

    def fill(self, path, group, field, start, stop, out):
        """Copy the field into out if it was read ahead (True), else False."""
        key = (path, group, start, stop, field)
        while key in self.asked:
            self._take(self.asked[key][0])
        parts = self.ready.pop(key, None)
        if parts is None or key in self.failed:
            self._forget(key)
            for part in parts or ():
                self._drop(part)
            self.misses += 1
            return False
        for first, name, dtype, shape in parts:
            shm = shared_memory.SharedMemory(name=name)
            try:
                view = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
                out[first - start:first - start + shape[0]] = view
                del view
            finally:
                shm.close()
                shm.unlink()
        self.hits += 1
        return True

    def close(self):
        """Free everything read ahead and stop the readers."""
        self.keep = set()
        for r, pending in enumerate(self.pending):
            while pending:
                self._take(r)
        for key in list(self.ready):
            self._forget(key)
        self.failed.clear()
        self.asked.clear()
        for proc in self.procs:
            try:
                pickle.dump(None, proc.stdin)
                proc.stdin.close()
            except (BrokenPipeError, ValueError):
                pass
            proc.wait()
        self.procs, self.pending = [], []


READ_AHEAD = ReadAhead()
_open_files = collections.OrderedDict()    # path -> open h5py file (the last few)


def _open_h5(path):
    """An open h5py file, kept open while it is in use (rather than reopened for every field)."""
    if path in _open_files:
        _open_files.move_to_end(path)
        return _open_files[path]
    f = h5.File(path, 'r')
    _open_files[path] = f
    if len(_open_files) > 4:
        _open_files.popitem(last=False)[1].close()
    return f


def _read_field(filepaths, group, field, fill_missing=False):
    """_read_field_now, timed (READ_TIME)."""
    t = _clock()
    try:
        return _read_field_now(filepaths, group, field, fill_missing)
    finally:
        READ_TIME[0] += time.perf_counter() - t[0]
        READ_TIME[1] += time.process_time() - t[1]


def _read_field_now(filepaths, group, field, fill_missing=False):
    """
    Read one field of one snapshot group from these files or pieces of files (Piece) into a
    single array, allocated once at its full length and filled in turn, so the peak memory is
    the result itself. Floats are kept in single precision, as SAGE writes them. With
    fill_missing, files whose output lacks the field (OutputFields) give NaN rows; the second
    value returned says whether that happened.
    """
    sizes, dtype, shape, missing = [], None, (), False
    for entry in filepaths:
        filepath = entry.path if isinstance(entry, Piece) else entry
        layout = _layout(filepath, group)
        n = 0
        if layout is not None:
            if isinstance(entry, Piece):
                start, stop = entry.rows(group)
            else:
                start, stop = 0, (layout['GalaxyIndex'][0][0] if 'GalaxyIndex' in layout else
                                  layout[field][0][0] if field in layout else 0)
            if field in layout:
                n = stop - start
                if n > 0 and dtype is None:
                    dtype, shape = layout[field][1], layout[field][0][1:]
            elif fill_missing and 'GalaxyIndex' in layout:
                n = stop - start
                missing = missing or n > 0
                n = -n    # NaN rows
        sizes.append((n, start if layout is not None else 0))
    total = sum(abs(n) for n, _ in sizes)
    if total == 0:
        return np.array([], dtype=np.float32), missing
    if dtype is None or dtype.kind == 'f' or missing:
        dtype = np.float32
    out = np.empty((total,) + shape, dtype=dtype)
    i = 0
    for entry, (n, start) in zip(filepaths, sizes):
        if n > 0:
            path = entry.path if isinstance(entry, Piece) else entry
            if isinstance(entry, Piece):    # (for reading ahead)
                FIELDS_USED.setdefault((group, 'model' if entry.path == entry.cuts_from else 'sed'), {})[field] = None
            if not (isinstance(entry, Piece) and READ_AHEAD.fill(path, group, field, start, start + n, out[i:i + n])):
                block_read(path, group, [field], start, start + n, [out[i:i + n]])
        elif n < 0:
            out[i:i - n] = np.nan
        i += abs(n)
    return out, missing


def read_hdf(filepaths, snap_num, param):
    """Read a parameter from all the HDF5 files for a given snapshot (see _read_field)"""
    data, missing = _read_field(filepaths, snap_num, param, fill_missing=True)
    if missing:
        MISSING_FIELDS.add(param)
    return data


class SnapshotFields:
    """
    One galaxy field at every snapshot, indexed like a list (field[snap]), but each snapshot
    is read only when first used. run_plots reads one file and one snapshot (ACTIVE_SNAP) at
    a time: each field is read once, every figure uses it, and clear_fields() drops them all
    before the next snapshot. Asking for another snapshot is an error.
    """
    instances = []
    current = None    # the snapshot whose fields are held

    def __init__(self, read, first, last, empty=None):
        self.read, self.first, self.last = read, first, last
        self.empty = np.array([]) if empty is None else empty
        self.cache = {}
        SnapshotFields.instances.append(self)

    def __len__(self):
        return self.last + 1

    def __getitem__(self, snap):
        if snap < 0:
            snap += len(self)
        if not 0 <= snap < len(self):
            raise IndexError(f'snapshot {snap} out of range')
        if not self.first <= snap <= self.last:
            return self.empty
        if snap != ACTIVE_SNAP:
            raise RuntimeError(f'snapshot {snap} asked for while snapshot {ACTIVE_SNAP} is being read')
        if snap not in self.cache:
            value = self.read(f'Snap_{snap}')
            if isinstance(value, np.ndarray):
                value.flags.writeable = False    # shared by every figure: none may change it
            self.cache[snap] = value
        return self.cache[snap]


def clear_fields():
    for field in SnapshotFields.instances:
        field.cache.clear()


ACTIVE_SNAP = None    # the snapshot being read (set by run_plots)
FILE_INDEX = 0        # index, in the full file list, of the file being read
ROW_OFFSET = 0        # row in that file (at ACTIVE_SNAP) of the first galaxy of the piece


from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.figure import Figure

# Mass ranges (axis limits and the bins of mass functions, medians and fractions) were
# chosen for Millennium. A run with lighter particles resolves smaller galaxies, so they
# reach down by log10(its particle mass / Millennium's), in whole half-dex steps: Shin-Uchuu
# 3 dex further, Uchuu 0.5. Never raised, so Millennium and coarser runs are as before.
MILLENNIUM_PARTICLE_MASS = 0.0860657    # 1e10 Msun/h
MASS_SHIFT = 0.0                        # set from the run's particle mass once it is read
# axes that reach lower with resolution: masses, and galaxies' SFRs (which scale with mass);
# not sSFR or the cosmic SFR density
_MASS_LABEL = re.compile(r'^\$\\log(_\{\{?10\}?\})?(\\[ ,]|\s)*(M_|(\\mathrm\{\{?)?SFR(?!\\ density))')


def resolution_shift(particle_mass):
    """How far (dex, <= 0) mass ranges reach below Millennium's for this particle mass."""
    if not particle_mass or particle_mass <= 0:
        return 0.0
    return min(0.0, np.floor(2.0 * np.log10(particle_mass / MILLENNIUM_PARTICLE_MASS)) / 2.0)


def mass_bins_from(low):
    """The low edge of a mass binning, reaching below Millennium's by MASS_SHIFT."""
    return low + MASS_SHIFT


def mass_cut(mass):
    """A mass threshold (Msun) set for Millennium, lowered with the run's resolution."""
    return mass * 10.0**MASS_SHIFT


def _plotted_curves(ax):
    """x and y of the lines and shaded bands drawn on ax in data units (not scatter points)."""
    xs, ys = [], []
    for line in ax.get_lines():
        if line.get_visible() and line.get_transform() == ax.transData:
            xy = np.ma.filled(np.ma.asarray(line.get_xydata(), dtype=float), np.nan)
            xs.append(xy[:, 0])
            ys.append(xy[:, 1])
    for c in ax.collections:
        if c.get_visible() and type(c) is PolyCollection and c.get_transform() == ax.transData:
            paths = [p.vertices for p in c.get_paths() if len(p.vertices)]   # fill_between
            if paths:
                xy = np.concatenate(paths).astype(float)
                xs.append(xy[:, 0])
                ys.append(xy[:, 1])
    if not xs:
        return np.array([]), np.array([])
    return np.concatenate(xs), np.concatenate(ys)


def _to_axis_units(v, scale):
    v = np.asarray(v, dtype=float)
    if scale == 'log':
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)
    return v


def _set_axis(get_lim, set_lim, scale, lo, hi, margin, low_moved, high_moved):
    a, b = get_lim()
    span = hi - lo
    if low_moved:
        lo -= margin * span
    if high_moved:
        hi += margin * span
    if scale == 'log':
        lo, hi = 10.0**lo, 10.0**hi
    set_lim((hi, lo) if a > b else (lo, hi))    # keep an inverted axis inverted


def widen_to_data(fig, margin=0.03):
    """
    Fit each panel to the run it shows, as the figure is saved: a mass axis whose limits the
    plot set reaches MASS_SHIFT lower (the run's resolution), and the other axis widens to
    take in the lines and shaded bands in the mass range that opens up. Nothing changes for
    a run at Millennium's resolution or coarser.
    """
    if MASS_SHIFT >= 0:
        return
    for ax in fig.axes:
        if not ax.get_visible() or ax.name != 'rectilinear' or ax.get_label() == '<colorbar>':
            continue
        xscale, yscale = ax.get_xscale(), ax.get_yscale()
        if xscale not in ('linear', 'log') or yscale not in ('linear', 'log'):
            continue
        x0, x1 = sorted(_to_axis_units(ax.get_xlim(), xscale))
        y0, y1 = sorted(_to_axis_units(ax.get_ylim(), yscale))
        if not np.all(np.isfinite([x0, x1, y0, y1])):
            continue
        x_mass = bool(_MASS_LABEL.match(ax.get_xlabel().strip())) and not ax.get_autoscalex_on()
        y_mass = bool(_MASS_LABEL.match(ax.get_ylabel().strip())) and not ax.get_autoscaley_on()
        if not (x_mass or y_mass):
            continue
        x, y = _plotted_curves(ax)
        x, y = _to_axis_units(x, xscale), _to_axis_units(y, yscale)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        # the curves in the newly opened mass range set the other axis there
        new_x0, new_y0 = x0 + MASS_SHIFT * x_mass, y0 + MASS_SHIFT * y_mass
        opened = np.zeros(len(x), dtype=bool)
        if x_mass:
            opened |= (x >= new_x0) & (x < x0) & (y >= new_y0)
        if y_mass:
            opened |= (y >= new_y0) & (y < y0) & (x >= new_x0)
        lo_x, hi_x, lo_y, hi_y = new_x0, x1, new_y0, y1
        if opened.any() and not x_mass:
            lo_x, hi_x = min(lo_x, x[opened].min()), max(hi_x, x[opened].max())
        if opened.any() and not y_mass:
            lo_y, hi_y = min(lo_y, y[opened].min()), max(hi_y, y[opened].max())
        _set_axis(ax.get_xlim, ax.set_xlim, xscale, lo_x, hi_x, margin, lo_x < new_x0 if not x_mass else False, hi_x > x1)
        _set_axis(ax.get_ylim, ax.set_ylim, yscale, lo_y, hi_y, margin, lo_y < new_y0 if not y_mass else False, hi_y > y1)


_figure_savefig = Figure.savefig


def _savefig_widened(self, *args, **kwargs):
    if not IS_ROOT:
        return None    # rank 0 saves every figure
    widen_to_data(self)
    return _figure_savefig(self, *args, **kwargs)


# Every figure (plt.savefig included) is fitted to its run as it is saved.
Figure.savefig = _savefig_widened
if not IS_ROOT:
    # The other ranks build every figure without the points rank 0 gathers, and never save
    # it: laying it out or drawing it can fail on that empty data (a log axis with nothing on it), so it
    # is not laid out or drawn.
    from matplotlib.backend_bases import FigureCanvasBase
    Figure.tight_layout = lambda self, *args, **kwargs: None
    FigureCanvasBase.draw_idle = lambda self, *args, **kwargs: None


def median_or_nan(x):
    return float(np.median(x)) if np.size(x) else np.nan


def std_or_nan(x):
    return float(np.std(x)) if np.size(x) else np.nan


class Hist:
    """Counts (or weighted sums) in fixed bins, added up over files and tasks."""

    def __init__(self, edges):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.counts = np.zeros(len(self.edges) - 1)

    def add(self, x, weights=None):
        if np.size(x):
            self.counts += np.histogram(x, self.edges, weights=weights)[0]

    def total(self):
        """The counts over every file and task (every rank must call it)."""
        return gsum(self.counts)


class RangeHist:
    """
    np.histogram(x, range=(floor(min) - pad, floor(max) + pad), bins=(range)/width) over every
    galaxy, without knowing the range first: counted in bins of that width on a grid aligned
    with the whole numbers, then cut to the range at the end.
    """

    def __init__(self, width, pad=2, lo=-60.0, hi=60.0):
        self.width, self.pad, self.lo = width, pad, lo
        self.n = int(round((hi - lo) / width))
        self.counts = np.zeros(self.n)
        self.min, self.max = np.inf, -np.inf

    def add(self, x):
        x = np.asarray(x)
        x = x[np.isfinite(x)]
        if x.size:
            self.min, self.max = min(self.min, float(np.min(x))), max(self.max, float(np.max(x)))
            k = np.floor((x.astype(np.float64) - self.lo) / self.width).astype(np.int64)
            self.counts += np.bincount(np.clip(k, 0, self.n - 1), minlength=self.n)

    def total(self, span=None):
        """
        (counts, edges) over every file and task, or None if there are no galaxies; with span
        (another RangeHist's .span), cut to the same range as that one.
        """
        counts, lo, hi = gsum(self.counts), gmin([self.min]), gmax([self.max])
        if span is None:
            if not np.isfinite(lo):
                return None
            span = (np.floor(lo) - self.pad, np.floor(hi) + self.pad)
        self.span = span
        mi, ma = span
        nb = int((ma - mi) / self.width)
        i0 = int(round((mi - self.lo) / self.width))
        return counts[i0:i0 + nb], mi + self.width * np.arange(nb + 1)


class BinStats:
    """
    Per bin of x: the number, mean and standard deviation of y and, with a value range, its
    percentiles from a fine histogram of y (quantum = range / fine bins; values outside the
    range count at its ends).
    """

    def __init__(self, edges, value_range=None, fine=20000):
        self.edges = np.asarray(edges, dtype=np.float64)
        nb = len(self.edges) - 1
        self.n, self.s, self.ss = np.zeros(nb), np.zeros(nb), np.zeros(nb)
        self.value_range, self.fine = value_range, fine
        self.q = np.zeros((nb, fine)) if value_range is not None else None

    def add(self, x, y):
        x = np.asarray(x)
        if not x.size:
            return
        y = np.asarray(y, dtype=np.float64)
        b = np.digitize(x, self.edges) - 1
        ok = (b >= 0) & (b < len(self.n))
        b, y = b[ok], y[ok]
        nb = len(self.n)
        self.n += np.bincount(b, minlength=nb)
        self.s += np.bincount(b, weights=y, minlength=nb)
        self.ss += np.bincount(b, weights=y * y, minlength=nb)
        if self.q is not None:
            lo, hi = self.value_range
            k = np.clip(((y - lo) / (hi - lo) * self.fine).astype(np.int64), 0, self.fine - 1)
            self.q += np.bincount(b * self.fine + k, minlength=nb * self.fine).reshape(nb, self.fine)

    def total(self):
        """Add up over every task (every rank must call it once, before the results)."""
        self.n, self.s, self.ss = gsum(self.n), gsum(self.s), gsum(self.ss)
        if self.q is not None:
            self.q = gsum(self.q)
        return self

    def mean(self):
        with np.errstate(invalid='ignore', divide='ignore'):
            return self.s / self.n

    def std(self):
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.sqrt(np.maximum(self.ss / self.n - (self.s / self.n)**2, 0.0))

    def percentile(self, q):
        """
        Percentile q of y in each bin (nan where empty), as np.percentile: linear between the
        two values either side of the position, each known to within the quantum (taken at
        the middle of its fine bin).
        """
        lo, hi = self.value_range
        width = (hi - lo) / self.fine
        out = np.full(len(self.n), np.nan)
        for i in range(len(self.n)):
            n = int(round(self.n[i]))
            if n == 0:
                continue
            cum = np.cumsum(self.q[i])
            pos = q / 100.0 * (n - 1)    # 0-based position among the sorted values
            k0 = int(np.floor(pos))
            k1 = min(k0 + 1, n - 1)
            v0, v1 = (lo + width * (np.searchsorted(cum, k, side='right') + 0.5) for k in (k0, k1))
            out[i] = v0 + (v1 - v0) * (pos - k0)
        return out


class MinMax:
    """Smallest and largest value over files and tasks (nan if any value is nan, as numpy)."""

    def __init__(self):
        self.min, self.max, self.nan = np.inf, -np.inf, False

    def add(self, x):
        if np.size(x):
            self.nan = self.nan or bool(np.isnan(x).any())
            self.min, self.max = min(self.min, float(np.nanmin(x))), max(self.max, float(np.nanmax(x)))

    def total(self):
        if gsum(int(self.nan)):
            return np.nan, np.nan
        return gmin([self.min]), gmax([self.max])


class Sum:
    """Numbers (or arrays) added up over files and tasks: s.add(value), s.total()."""

    def __init__(self, shape=()):
        self.value = np.zeros(shape)

    def add(self, v):
        self.value = self.value + np.asarray(v, dtype=np.float64)

    def total(self):
        return gsum(self.value)


class Points:
    """
    The n galaxies with the smallest hash of GalaxyIndex (all of them if there are no more),
    with their values, for a scatter plot: the same galaxies however the run is split into
    files and tasks, drawn in file order.
    """

    def __init__(self, n):
        self.n = n
        self.hash = np.array([])
        self.order = np.array([], dtype=np.int64)
        self.values = None

    def add(self, ids, rows, *values):
        """ids: the galaxies' GalaxyIndex; rows: their rows in the current file."""
        if not np.size(ids):
            if self.values is None:
                self.values = [np.asarray(v)[:0] for v in values]
            return
        h = _hash01(ids)
        order = np.int64(FILE_INDEX) * 2**40 + ROW_OFFSET + np.asarray(rows, dtype=np.int64)
        if self.values is None:
            self.values = [np.asarray(v)[:0] for v in values]
        self.hash = np.concatenate([self.hash, h])
        self.order = np.concatenate([self.order, order])
        self.values = [np.concatenate([a, np.asarray(v)]) for a, v in zip(self.values, values)]
        self._keep(self.n)

    def _keep(self, n):
        if len(self.hash) > n:
            k = np.argpartition(self.hash, n - 1)[:n]
            self.hash, self.order = self.hash[k], self.order[k]
            self.values = [v[k] for v in self.values]

    def total(self):
        """The points' values on rank 0, in file order (empty arrays on the other ranks)."""
        # (a rank that read no file has no values, nor knows how many: rank 0 tells it)
        parts = None if self.values is None else (self.hash, self.order, *self.values)
        if NRANKS > 1:
            gathered = [g for g in COMM.gather(parts, root=0) or [] if g is not None]
            n_values = bcast(len(gathered[0]) - 2 if gathered else 0)
            if not IS_ROOT:
                return [np.array([]) for _ in range(n_values)]
            if not gathered:
                return []
            parts = tuple(np.concatenate([g[i] for g in gathered]) for i in range(len(gathered[0])))
        elif parts is None:
            return []
        self.hash, self.order, self.values = parts[0], parts[1], list(parts[2:])
        self._keep(self.n)
        k = np.argsort(self.order, kind='stable')
        return [v[k] for v in self.values]


READ_TIME = [0.0, 0.0]    # wall and CPU seconds this task has spent in _read_field


def _clock():
    return time.perf_counter(), time.process_time()


_RSS_UNIT = 1 if sys.platform == 'darwin' else 1024    # ru_maxrss: bytes on macOS, kB on Linux


def report_timing(t0, t_read_end, t_draw_start, t_end):
    """
    Where each task's time went (wall seconds, and CPU seconds in brackets): reading the
    fields, the figures' work on them, waiting for the slowest task, and drawing (rank 0
    draws; the others wait for it). CPU well below wall means the task was waiting: on the
    disk while reading, on the other tasks otherwise.
    """
    read_wall, read_cpu = READ_TIME
    row = [t_read_end[0] - t0[0], t_read_end[1] - t0[1], read_wall, read_cpu,
           t_draw_start[0] - t_read_end[0], t_end[0] - t_draw_start[0], t_end[1] - t_draw_start[1],
           READ_AHEAD.hits, READ_AHEAD.misses, resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
           + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
           resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * _RSS_UNIT,
           resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * _RSS_UNIT]
    rows = COMM.gather(row, root=0) if NRANKS > 1 else [row]
    if not IS_ROOT:
        return
    print('\nTime per task, s (CPU in brackets):')
    print('  task   pieces        of which reading    then waiting   drawing        fields read ahead'
          '   readers\' CPU   peak GB: task, largest reader')
    for r, (pw, pc, rw, rc, wait, dw, dc, hits, misses, helpers, rss, rss_reader) in enumerate(rows):
        print(f'  {r:4d}  {pw:7.0f} ({pc:6.0f})  {rw:7.0f} ({rc:6.0f})  {wait:9.0f}  {dw:7.0f} ({dc:5.0f})'
              f'  {hits:7d} of {hits + misses:<7d}  {helpers:8.0f}         {rss / 1e9:5.2f}, {rss_reader / 1e9:5.2f}')


def run_plots(plots, files, start_file, clear, snaps):
    """
    plots: functions returning (add, draw). Every piece of a file (Piece) of this task is read
    in turn, and within it each snapshot in turn (ACTIVE_SNAP): every figure's add() takes
    that snapshot's galaxies, so each field is read once, and clear() drops them before the
    next snapshot.
    Then every figure is drawn (every rank takes part in each draw).
    """
    global FILE_INDEX, ACTIVE_SNAP, ROW_OFFSET
    parts = [plot() for plot in plots]
    t0 = _clock()
    # the (piece, snapshot) units with galaxies, in the order read: the readers are always
    # asked for the next of these, not for snapshot numbers the run does not have
    units = [(piece, f'Snap_{snap}') for piece in files for snap in snaps
             if _layout(piece.path, f'Snap_{snap}')]
    AHEAD = 3    # a snapshot of a piece is small: ask for the next three
    u = 0
    for k, piece in enumerate(files):
        FILE_INDEX = file_list.index(piece.path)
        start_file(piece)
        for snap in snaps:
            ACTIVE_SNAP = snap
            if u < len(units) and units[u] == (piece, f'Snap_{snap}'):
                READ_AHEAD.begin(*units[u], *[x for unit in units[u + 1:u + 1 + AHEAD] for x in unit])
                u += 1
            ROW_OFFSET = piece.rows(f'Snap_{snap}')[0] if _layout(piece.path, f'Snap_{snap}') else 0
            for add, _ in parts:
                if add is not None:
                    add()
            clear()
        ACTIVE_SNAP = None
        if IS_ROOT:
            _builtin_print(f'  read piece {k + 1} of {len(files)} (rank 0)', flush=True)
    READ_AHEAD.close()
    t_read_end = _clock()
    if NRANKS > 1:
        COMM.Barrier()    # (only to time the wait for the slowest task)
    t_draw_start = _clock()
    for _, draw in parts:
        draw()
        plt.close('all')
    report_timing(t0, t_read_end, t_draw_start, _clock())


def report_missing_fields():
    missing = set().union(*COMM.allgather(MISSING_FIELDS)) if NRANKS > 1 else MISSING_FIELDS
    if missing:
        print(f"\nNot in the output (OutputFields), so the plots that need them are empty: "
              f"{', '.join(sorted(missing))}")


def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description='Plot SAGE26 galaxy model history/evolution results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s output/millennium/                    # every model_*.hdf5 in the directory
  %(prog)s output/millennium/model_*.hdf5       # quoted or unquoted, both work
  %(prog)s output/millennium/ --first-snap 10 --last-snap 63
  %(prog)s output/millennium/ -o my_plots/
        """
    )

    parser.add_argument('input_pattern', nargs='*', default=[],
                        metavar='INPUT',
                        help='Model HDF5 file(s), a directory of them, or a glob pattern. '
                             'An unquoted glob that the shell expands into many paths works too. '
                             f'(default: {DEFAULT_INPUT})')

    parser.add_argument('--first-snap', type=int, default=None,
                        help='First snapshot to read (default: earliest available)')

    parser.add_argument('--last-snap', type=int, default=None,
                        help='Last snapshot to read (default: latest available)')

    parser.add_argument('-o', '--output-dir', type=str, default=None,
                        help='Output directory for plots (default: <input_dir>/plots/)')

    parser.add_argument('--data-dir', type=str, default=None,
                        help='Directory containing observational data (default: <script_dir>/../data/)')

    return parser.parse_args()


def find_sed_files(model_files, snapshot):
    """
    The SED file beside every model file (model_sed_N.hdf5 for model_N.hdf5, written with
    MentariSEDOn), in the same order; [] unless all are there and hold the model files'
    galaxies, row for row, at that snapshot.
    """
    sed_files = []
    for path in model_files:
        stem = os.path.splitext(os.path.basename(path))[0]
        name, _, task = stem.rpartition('_')
        name = f'{name}_sed_{task}' if name and task.isdigit() else f'{stem}_sed'
        sed = os.path.join(os.path.dirname(path), name + '.hdf5')
        if not os.path.isfile(sed):
            if sed_files:
                print(f'  Warning: {sed} is missing; leaving out the SED figures')
            return []
        try:
            with h5.File(path, 'r') as model, h5.File(sed, 'r') as light:
                if not np.array_equal(model[snapshot]['GalaxyIndex'][:], light[snapshot]['GalaxyIndex'][:]):
                    print(f'  Warning: {sed} holds other galaxies than {path}; leaving out the SED figures')
                    return []
        except (OSError, KeyError) as exc:
            print(f'  Warning: could not match {sed} to its model file ({exc}); leaving out the SED figures')
            return []
        sed_files.append(sed)
    return sed_files


# ==================================================================

if __name__ == '__main__':

    print('Running allresults (history)\n')

    # Parse command-line arguments
    args = parse_arguments()

    # Determine paths and find files
    script_dir = get_script_dir()
    
    # Resolve the positional argument(s) into the full list of model files
    file_list = resolve_input_files(args.input_pattern)

    if not file_list:
        print(f"Error: No files found matching: {' '.join(args.input_pattern) or DEFAULT_INPUT}")
        sys.exit(1)

    print(f"Found {len(file_list)} model files.")
    
    first_file = os.path.abspath(file_list[0])
    input_dir = os.path.dirname(first_file)

    # Read simulation parameters from the first HDF5 header
    print(f'Reading simulation parameters from {first_file}')
    sim_params = read_simulation_params(first_file)
    
    # Calculate the total volume fraction across ALL files (rank 0 reads the headers)
    total_volume_fraction = None
    if IS_ROOT:
        total_volume_fraction = sum(read_simulation_params(f)['VolumeFraction'] for f in file_list)
    total_volume_fraction = bcast(total_volume_fraction)
    
    sim_params['VolumeFraction'] = total_volume_fraction

    Hubble_h = sim_params['Hubble_h']
    MASS_SHIFT = resolution_shift(sim_params['PartMass'])    # mass ranges reach this far below Millennium's
    BoxSize = sim_params['BoxSize']
    VolumeFraction = sim_params['VolumeFraction']
    redshifts = sim_params['redshifts']

    print(f'  Hubble_h = {Hubble_h}')
    print(f'  BoxSize = {BoxSize} h^-1 Mpc')
    print(f'  Total VolumeFraction = {VolumeFraction}')
    print(f'  Available snapshots: {sim_params["first_snapshot"]} to {sim_params["last_snapshot"]}')

    # Determine snapshot range
    FirstSnap = args.first_snap if args.first_snap is not None else sim_params['first_snapshot']
    LastSnap = args.last_snap if args.last_snap is not None else sim_params['last_snapshot']

    # Validate snapshot range
    if FirstSnap not in sim_params['available_snapshots']:
        print(f"Warning: First snapshot {FirstSnap} not available, using {sim_params['first_snapshot']}")
        FirstSnap = sim_params['first_snapshot']
    if LastSnap not in sim_params['available_snapshots']:
        print(f"Warning: Last snapshot {LastSnap} not available, using {sim_params['last_snapshot']}")
        LastSnap = sim_params['last_snapshot']

    print(f'  Reading snapshots: {FirstSnap} to {LastSnap}')

    # Determine SMFsnaps based on available snapshots (filter to only available ones)
    # Snapshot closest to each target z (the Millennium snaps 63, 37, 32, 27, 23, 20, 18, 16), so any
    # simulation's snapshot numbering works (snap 37 is z~1.4 in Millennium but z~20 in a 199-output list)
    SMFsnaps = [LastSnap] + [int(np.argmin(np.abs(np.array(redshifts) - target_z)))
                             for target_z in (1.39, 2.07, 3.06, 4.18, 5.29, 6.20, 7.27)]

    # Set up directories
    if args.output_dir:
        OutputDir = args.output_dir
    else:
        OutputDir = os.path.join(input_dir, 'plots')
    if not OutputDir.endswith(os.sep):
        OutputDir += os.sep

    if args.data_dir:
        DataDir = args.data_dir
    else:
        DataDir = os.path.join(script_dir, '..', 'data')

    os.makedirs(OutputDir, exist_ok=True)

    print(f'  Output directory: {OutputDir}')
    print(f'  Data directory: {DataDir}')
    print()

    seed(2222)
    volume = (BoxSize / Hubble_h)**3.0 * VolumeFraction

    # Read galaxy properties across ALL files
    # this rank's share of the files: the same at every snapshot, as SAGE26 writes each tree's
    # galaxies to one file
    rank_files = assign_pieces(file_list, [f'Snap_{s}' for s in range(FirstSnap, LastSnap + 1)])
    print(f'Reading galaxy properties from {len(file_list)} files, on {NRANKS} rank(s)...\n')

    # Each field is indexed by snapshot number (field[snap]) but read only when a plot first
    # uses that snapshot, and dropped after the plot (clear_fields), so the memory held is
    # one plot's fields rather than every field at every snapshot. Snapshots outside
    # FirstSnap..LastSnap, or absent from the files, give empty arrays, and every figure
    # below simply skips them.
    CHUNK = []    # the file being read (one at a time)

    def snapshot_field(read, empty=None):
        return SnapshotFields(read, FirstSnap, LastSnap, empty)

    def _fullcgm(S):
        cgm_temp = read_hdf(CHUNK, S, 'CGMgas')
        hot_temp = read_hdf(CHUNK, S, 'HotGas')
        if len(cgm_temp) > 0 and len(hot_temp) > 0:
            return (cgm_temp + hot_temp) * 1.0e10 / Hubble_h
        return np.array([])

    StellarMassFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'StellarMass') * 1.0e10 / Hubble_h)
    SfrDiskFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'SfrDisk'))
    SfrBulgeFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'SfrBulge'))
    BlackHoleMassFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'BlackHoleMass') * 1.0e10 / Hubble_h)
    BulgeMassFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'BulgeMass') * 1.0e10 / Hubble_h)
    HaloMassFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'Mvir') * 1.0e10 / Hubble_h)
    cgmFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'CGMgas') * 1.0e10 / Hubble_h)
    hotgasFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'HotGas') * 1.0e10 / Hubble_h)
    H2GasFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'H2gas') * 1.0e10 / Hubble_h)
    fullcgmFull = snapshot_field(_fullcgm)
    TypeFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'Type'))
    OutflowRateFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'OutflowRate'))
    coldgasFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'ColdGas') * 1.0e10 / Hubble_h)
    dT = snapshot_field(lambda S: read_hdf(CHUNK, S, 'dT'), empty=0)
    RegimeFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'Regime'))
    FFBRegimeFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'FFBRegime'))
    DiskRadiusFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'DiskRadius') / Hubble_h)
    BulgeRadiusFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'BulgeRadius') / Hubble_h)
    RvirFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'Rvir') / Hubble_h)
    ConcentrationFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'Concentration'))
    # Stellar metallicity Z = M_Z,* / M_* (both in the same code units, so h cancels)
    MetallicityFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'MetalsStellarMass') / np.maximum(read_hdf(CHUNK, S, 'StellarMass'), 1e-30))
    RcoolToRvirFull = snapshot_field(lambda S: read_hdf(CHUNK, S, 'RcoolToRvir'))

# --------------------------------------------------------

    # ====================================================================
    # MEASUREMENT: fraction of Mvir > Mshock haloes that have rcool > Rvir
    # --------------------------------------------------------------------
    # Mshock is the De Lucia & Blaizot (2006) eq. 38 virial-shock mass scale
    # hardcoded in src/model_cooling_heating.c (MSHOCK_DB06_MSUN = 6e11 Msun,
    # physical). Above it a stable virial shock can develop, so naively those
    # haloes should cool in the "hot mode". The diagnostic rcool/Rvir is stored
    # per galaxy as RcoolToRvir: rcool > Rvir flags rapid/whole-halo (cold-mode)
    # cooling even though the halo is massive enough to shock-heat.
    #
    # Caveat on the cap: in the regime-aware cooling path (CGMrecipeOn=1, the
    # default) solve_for_rcool() clamps rcool <= Rvir, so those galaxies pin at
    # exactly RcoolToRvir = 1.0. Hot-regime haloes cooled via cooling_recipe_hot
    # keep an uncapped value that can exceed 1. We therefore report both the
    # strict rcool > Rvir fraction and the rcool >= Rvir (>= 1.0) fraction.
    # RcoolToRvir < 0 is the sentinel for "undefined" and is excluded.
    # ====================================================================
    def find_snapshots_in_z_range(z_min, z_max, redshifts):
        """Find snapshot indices within redshift range"""
        snapshot_indices = []
        for i, z in enumerate(redshifts):
            if z_min <= z <= z_max:
                snapshot_indices.append(i)
        return snapshot_indices

    def _plot_01():
        Mshock_Msun = 6.0e11  # MSHOCK_DB06_MSUN, physical Msun (must match the C source)
        measure_targets = [0.0, 2.0, 6.0]
        measure_snaps = [int(np.argmin(np.abs(np.array(redshifts) - target_z))) for target_z in measure_targets]
        rr_bins = np.arange(0.0, 2.2, 0.05)
        n_halo = [Sum() for _ in measure_targets]
        n_sel = [Sum() for _ in measure_targets]
        n_strict = [Sum() for _ in measure_targets]
        n_geq = [Sum() for _ in measure_targets]
        rr_hist = [Hist(rr_bins) for _ in measure_targets]

        def add():
            for k, snap in enumerate(measure_snaps):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                if not (FirstSnap <= snap <= LastSnap):
                    continue
                Mvir = HaloMassFull[snap]              # physical Msun
                rcool_ratio = RcoolToRvirFull[snap]    # rcool / Rvir (sentinel < 0 = undefined)
                n_halo[k].add(len(Mvir))
                sel = (Mvir > Mshock_Msun) & (rcool_ratio >= 0.0)
                n_sel[k].add(np.count_nonzero(sel))
                n_strict[k].add(np.count_nonzero(rcool_ratio[sel] > 1.0))
                n_geq[k].add(np.count_nonzero(rcool_ratio[sel] >= 1.0))
                rr_hist[k].add(np.clip(rcool_ratio[sel], rr_bins[0], rr_bins[-1]))

        def draw():
            print('Measuring rcool > Rvir fraction for Mvir > Mshock haloes\n')


            print(f'  Mshock = {Mshock_Msun:.2e} Msun (De Lucia & Blaizot 2006 eq. 38)')
            print(f'  {"z":>6} {"snap":>5} {"N(Mvir>Mshock)":>15} '
                  f'{"f(rcool>Rvir)":>14} {"f(rcool>=Rvir)":>15}')

            n_halo_t = [s.total() for s in n_halo]
            n_sel_t = [int(s.total()) for s in n_sel]
            n_strict_t = [s.total() for s in n_strict]
            n_geq_t = [s.total() for s in n_geq]
            rr_counts = [h.total() for h in rr_hist]

            frac_strict = []
            frac_geq = []
            actual_z = []
            for k, (target_z, snap) in enumerate(zip(measure_targets, measure_snaps)):
                z_here = redshifts[snap]
                actual_z.append(z_here)

                if not (FirstSnap <= snap <= LastSnap) or n_halo_t[k] == 0:
                    print(f'  {target_z:>6.1f} {snap:>5} {"--":>15} {"--":>14} {"--":>15}')
                    frac_strict.append(np.nan)
                    frac_geq.append(np.nan)
                    continue

                N = n_sel_t[k]
                if N == 0:
                    print(f'  {z_here:>6.2f} {snap:>5} {0:>15} {"--":>14} {"--":>15}')
                    frac_strict.append(np.nan)
                    frac_geq.append(np.nan)
                    continue

                f_strict = n_strict_t[k] / N
                f_geq = n_geq_t[k] / N
                frac_strict.append(f_strict)
                frac_geq.append(f_geq)
                print(f'  {z_here:>6.2f} {snap:>5} {N:>15} {f_strict:>14.3f} {f_geq:>15.3f}')

            print()

            # Quick visual: rcool/Rvir distribution for the Mvir > Mshock subset
            plt.figure()
            ax = plt.subplot(111)
            colors_m = plt.cm.viridis(np.linspace(0.15, 0.85, len(measure_targets)))
            for k, target_z in enumerate(measure_targets):
                snap = measure_snaps[k]
                if not (FirstSnap <= snap <= LastSnap) or n_halo_t[k] == 0:
                    continue
                n_sel_k = n_sel_t[k]
                if n_sel_k == 0:
                    continue
                pdf = rr_counts[k] / rr_counts[k].sum() / np.diff(rr_bins) if rr_counts[k].sum() else rr_counts[k] * 0.0
                ax.hist(rr_bins[:-1], bins=rr_bins, weights=pdf,
                        histtype='step', lw=2, color=colors_m[k],
                        label=f'z = {actual_z[k]:.1f}  (N={n_sel_k}, '
                              f'f$_{{>1}}$={frac_strict[k]:.2f})')
            ax.axvline(1.0, color='k', ls='--', lw=1, alpha=0.7)
            ax.set_xlabel(r'$r_{\rm cool}\,/\,R_{\rm vir}$', fontsize=14)
            ax.set_ylabel('PDF', fontsize=14)
            ax.set_title(r'$M_{\rm vir} > M_{\rm shock}\ (6\times10^{11}\,M_\odot)$ haloes',
                         fontsize=13)
            leg = ax.legend(loc='upper left', fontsize=10, frameon=False)
            plt.tight_layout()
            outputFile = OutputDir + 'RcoolToRvir_above_Mshock' + OutputFormat
            plt.savefig(outputFile)
            print('Saved file to', outputFile, '\n')
            plt.close()

        # --------------------------------------------------------

        return add, draw

    def _plot_02():
        smf_hists = {snap: RangeHist(0.1) for snap in SMFsnaps[:4]}

        def add():
            for snap in SMFsnaps[:4]:
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                if FirstSnap <= snap <= LastSnap:
                    w = np.where(StellarMassFull[snap] > 0.0)[0]
                    smf_hists[snap].add(np.log10(StellarMassFull[snap][w]))

        def draw():
            print('Plotting the stellar mass function')

            plt.figure()  # New figure
            ax = plt.subplot(111)  # 1 plot on the figure
    
            # Marchesini et al. 2009ApJ...701.1765M SMF, h=0.7

            M = np.arange(7.0, 11.8, 0.01)
            Mstar = np.log10(10.0**10.96)
            alpha = -1.18
            phistar = 30.87*1e-4
            xval = 10.0 ** (M-Mstar)
            yval = np.log(10.) * phistar * xval ** (alpha+1) * np.exp(-xval)
            if(whichimf == 0):
                plt.plot(np.log10(10.0**M *1.6), yval, ':', lw=10, alpha=0.5, label='Marchesini et al. 2009 z=[0.1]')
            elif(whichimf == 1):
                plt.plot(np.log10(10.0**M *1.6 /1.8), yval, ':', lw=10, alpha=0.5, label='Marchesini et al. 2009 z=[0.1]')
    
            M = np.arange(9.3, 11.8, 0.01)
            Mstar = np.log10(10.0**10.91)
            alpha = -0.99
            phistar = 10.17*1e-4
            xval = 10.0 ** (M-Mstar)
            yval = np.log(10.) * phistar * xval ** (alpha+1) * np.exp(-xval)
            if(whichimf == 0):
                plt.plot(np.log10(10.0**M *1.6), yval, 'b:', lw=10, alpha=0.5, label='... z=[1.3,2.0]')
            elif(whichimf == 1):
                plt.plot(np.log10(10.0**M *1.6/1.8), yval, 'b:', lw=10, alpha=0.5, label='... z=[1.3,2.0]')
    
            M = np.arange(9.7, 11.8, 0.01)
            Mstar = np.log10(10.0**10.96)
            alpha = -1.01
            phistar = 3.95*1e-4
            xval = 10.0 ** (M-Mstar)
            yval = np.log(10.) * phistar * xval ** (alpha+1) * np.exp(-xval)
            if(whichimf == 0):
                plt.plot(np.log10(10.0**M *1.6), yval, 'g:', lw=10, alpha=0.5, label='... z=[2.0,3.0]')
            elif(whichimf == 1):
                plt.plot(np.log10(10.0**M *1.6/1.8), yval, 'g:', lw=10, alpha=0.5, label='... z=[2.0,3.0]')
    
            M = np.arange(10.0, 11.8, 0.01)
            Mstar = np.log10(10.0**11.38)
            alpha = -1.39
            phistar = 0.53*1e-4
            xval = 10.0 ** (M-Mstar)
            yval = np.log(10.) * phistar * xval ** (alpha+1) * np.exp(-xval)
            if(whichimf == 0):
                plt.plot(np.log10(10.0**M *1.6), yval, 'r:', lw=10, alpha=0.5, label='... z=[3.0,4.0]')
            elif(whichimf == 1):
                plt.plot(np.log10(10.0**M *1.6/1.8), yval, 'r:', lw=10, alpha=0.5, label='... z=[3.0,4.0]')
    
            # z=0, 1.3, 2, 3 in black, blue, green, red; snapshots with no galaxies (or not read) are skipped
            binwidth = 0.1
            for snap, col, lab in zip(SMFsnaps[:4], ['k-', 'b-', 'g-', 'r-'], ['Model galaxies', None, None, None]):
                if not (FirstSnap <= snap <= LastSnap):
                    continue
                smf = smf_hists[snap].total()
                if smf is None:
                    print(f'  (no galaxies with stellar mass at snap {snap}, z={redshifts[snap]:.2f}: skipped)')
                    continue
                (counts, binedges) = smf
                xaxeshisto = binedges[:-1] + 0.5 * binwidth
                plt.plot(xaxeshisto, counts / volume / binwidth, col, label=lab)

            ######

            plt.yscale('log')
            plt.axis([7.0, 12.2, 1.0e-6, 1.0e-1])

            # Set the x-axis minor ticks
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

            plt.ylabel(r'$\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1}$)')  # Set the y...
            plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

            leg = plt.legend(loc='lower left', numpoints=1, labelspacing=0.1)
            leg.draw_frame(False)  # Don't want a box frame
            for t in leg.get_texts():  # Reduce the size of the text
                t.set_fontsize('medium')

            plt.tight_layout()

            outputFile = OutputDir + 'StellarMassFunction_z' + OutputFormat
            plt.savefig(outputFile)  # Save the figure
            print('Saved file to', outputFile, '\n')
            plt.close()

        # -------------------------------------------------------

        return add, draw

    def _plot_03():
        sfr_sum = Sum(LastSnap+1-FirstSnap)

        def add():
            sums = np.zeros(LastSnap+1-FirstSnap)
            for snap in range(FirstSnap,LastSnap+1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                sums[snap-FirstSnap] = np.sum(SfrDiskFull[snap]+SfrBulgeFull[snap], dtype=np.float64)
            sfr_sum.add(sums)

        def draw():
            print('Plotting SFR density evolution for all galaxies')

            plt.figure()  # New figure
            ax = plt.subplot(111)  # 1 plot on the figure

            ObsSFRdensity = np.array([
                [0, 0.0158489, 0, 0, 0.0251189, 0.01000000],
                [0.150000, 0.0173780, 0, 0.300000, 0.0181970, 0.0165959],
                [0.0425000, 0.0239883, 0.0425000, 0.0425000, 0.0269153, 0.0213796],
                [0.200000, 0.0295121, 0.100000, 0.300000, 0.0323594, 0.0269154],
                [0.350000, 0.0147911, 0.200000, 0.500000, 0.0173780, 0.0125893],
                [0.625000, 0.0275423, 0.500000, 0.750000, 0.0331131, 0.0229087],
                [0.825000, 0.0549541, 0.750000, 1.00000, 0.0776247, 0.0389045],
                [0.625000, 0.0794328, 0.500000, 0.750000, 0.0954993, 0.0660693],
                [0.700000, 0.0323594, 0.575000, 0.825000, 0.0371535, 0.0281838],
                [1.25000, 0.0467735, 1.50000, 1.00000, 0.0660693, 0.0331131],
                [0.750000, 0.0549541, 0.500000, 1.00000, 0.0389045, 0.0776247],
                [1.25000, 0.0741310, 1.00000, 1.50000, 0.0524807, 0.104713],
                [1.75000, 0.0562341, 1.50000, 2.00000, 0.0398107, 0.0794328],
                [2.75000, 0.0794328, 2.00000, 3.50000, 0.0562341, 0.112202],
                [4.00000, 0.0309030, 3.50000, 4.50000, 0.0489779, 0.0194984],
                [0.250000, 0.0398107, 0.00000, 0.500000, 0.0239883, 0.0812831],
                [0.750000, 0.0446684, 0.500000, 1.00000, 0.0323594, 0.0776247],
                [1.25000, 0.0630957, 1.00000, 1.50000, 0.0478630, 0.109648],
                [1.75000, 0.0645654, 1.50000, 2.00000, 0.0489779, 0.112202],
                [2.50000, 0.0831764, 2.00000, 3.00000, 0.0512861, 0.158489],
                [3.50000, 0.0776247, 3.00000, 4.00000, 0.0416869, 0.169824],
                [4.50000, 0.0977237, 4.00000, 5.00000, 0.0416869, 0.269153],
                [5.50000, 0.0426580, 5.00000, 6.00000, 0.0177828, 0.165959],
                [3.00000, 0.120226, 2.00000, 4.00000, 0.173780, 0.0831764],
                [3.04000, 0.128825, 2.69000, 3.39000, 0.151356, 0.109648],
                [4.13000, 0.114815, 3.78000, 4.48000, 0.144544, 0.0912011],
                [0.350000, 0.0346737, 0.200000, 0.500000, 0.0537032, 0.0165959],
                [0.750000, 0.0512861, 0.500000, 1.00000, 0.0575440, 0.0436516],
                [1.50000, 0.0691831, 1.00000, 2.00000, 0.0758578, 0.0630957],
                [2.50000, 0.147911, 2.00000, 3.00000, 0.169824, 0.128825],
                [3.50000, 0.0645654, 3.00000, 4.00000, 0.0776247, 0.0512861],
                ], dtype=np.float32)

            ObsRedshift = ObsSFRdensity[:, 0]
            xErrLo = np.abs(ObsSFRdensity[:, 0]-ObsSFRdensity[:, 2])
            xErrHi = np.abs(ObsSFRdensity[:, 3]-ObsSFRdensity[:, 0])
    
            ObsSFR = np.log10(ObsSFRdensity[:, 1])
            yErrLo = np.abs(np.log10(ObsSFRdensity[:, 1])-np.log10(ObsSFRdensity[:, 4]))
            yErrHi = np.abs(np.log10(ObsSFRdensity[:, 5])-np.log10(ObsSFRdensity[:, 1]))

            # plot observational data (compilation used in Croton et al. 2006)
            plt.errorbar(ObsRedshift, ObsSFR, yerr=[yErrLo, yErrHi], xerr=[xErrLo, xErrHi], color='g', lw=1.0, alpha=0.5, marker='o', ls='none', label='Observations')
    
            SFR_density = sfr_sum.total() / volume

            # Create z array matching SFR_density indexing (offset by FirstSnap)
            z = np.array(redshifts[FirstSnap:LastSnap+1])
            nonzero = np.where(SFR_density > 0.0)[0]
            plt.plot(z[nonzero], np.log10(SFR_density[nonzero]), lw=3.0)

            plt.ylabel(r'$\log_{10} \mathrm{SFR\ density}\ (M_{\odot}\ \mathrm{yr}^{-1}\ \mathrm{Mpc}^{-3})$')  # Set the y...
            plt.xlabel(r'$\mathrm{redshift}$')  # and the x-axis labels

            # Set the x and y axis minor ticks
            ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.5))

            plt.axis([0.0, 8.0, -3.0, -0.4])   
            plt.tight_layout()         

            outputFile = OutputDir + 'History-SFR-density' + OutputFormat
            plt.savefig(outputFile)  # Save the figure
            print('Saved file to', outputFile, '\n')
            plt.close()

        # -------------------------------------------------------

        return add, draw

    def _plot_04():
        smd_sum = Sum(LastSnap+1-FirstSnap)

        def add():
            sums = np.zeros(LastSnap+1-FirstSnap)
            for snap in range(FirstSnap,LastSnap+1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                w = np.where((StellarMassFull[snap] > 1.0e8) & (StellarMassFull[snap] < 1.0e13))[0]
                sums[snap-FirstSnap] = np.sum(StellarMassFull[snap][w], dtype=np.float64)
            smd_sum.add(sums)

        def draw():
            print('Plotting stellar mass density evolution')

            plt.figure()  # New figure
            ax = plt.subplot(111)  # 1 plot on the figure
    
            # SMD observations taken from Marchesini+ 2009, h=0.7
            # Values are (minz, maxz, rho,-err,+err)

            dickenson2003 = np.array(((0.6,1.4,8.26,0.08,0.08),
                             (1.4,2.0,7.86,0.22,0.33),
                             (2.0,2.5,7.58,0.29,0.54),
                             (2.5,3.0,7.52,0.51,0.48)),float)
            drory2005 = np.array(((0.25,0.75,8.3,0.15,0.15),
                        (0.75,1.25,8.16,0.15,0.15),
                        (1.25,1.75,8.0,0.16,0.16),
                        (1.75,2.25,7.85,0.2,0.2),
                        (2.25,3.0,7.75,0.2,0.2),
                        (3.0,4.0,7.58,0.2,0.2)),float)
            PerezGonzalez2008 = np.array(((0.2,0.4,8.41,0.06,0.06),
                     (0.4,0.6,8.37,0.04,0.04),
                     (0.6,0.8,8.32,0.05,0.05),
                     (0.8,1.0,8.24,0.05,0.05),
                     (1.0,1.3,8.15,0.05,0.05),
                     (1.3,1.6,7.95,0.07,0.07),
                     (1.6,2.0,7.82,0.07,0.07),
                     (2.0,2.5,7.67,0.08,0.08),
                     (2.5,3.0,7.56,0.18,0.18),
                     (3.0,3.5,7.43,0.14,0.14),
                     (3.5,4.0,7.29,0.13,0.13)),float)
            glazebrook2004 = np.array(((0.8,1.1,7.98,0.14,0.1),
                             (1.1,1.3,7.62,0.14,0.11),
                             (1.3,1.6,7.9,0.14,0.14),
                             (1.6,2.0,7.49,0.14,0.12)),float)
            fontana2006 = np.array(((0.4,0.6,8.26,0.03,0.03),
                          (0.6,0.8,8.17,0.02,0.02),
                          (0.8,1.0,8.09,0.03,0.03),
                          (1.0,1.3,7.98,0.02,0.02),
                          (1.3,1.6,7.87,0.05,0.05),
                          (1.6,2.0,7.74,0.04,0.04),
                          (2.0,3.0,7.48,0.04,0.04),
                          (3.0,4.0,7.07,0.15,0.11)),float)
            rudnick2006 = np.array(((0.0,1.0,8.17,0.27,0.05),
                          (1.0,1.6,7.99,0.32,0.05),
                          (1.6,2.4,7.88,0.34,0.09),
                          (2.4,3.2,7.71,0.43,0.08)),float)
            elsner2008 = np.array(((0.25,0.75,8.37,0.03,0.03),
                         (0.75,1.25,8.17,0.02,0.02),
                         (1.25,1.75,8.02,0.03,0.03),
                         (1.75,2.25,7.9,0.04,0.04),
                         (2.25,3.0,7.73,0.04,0.04),
                         (3.0,4.0,7.39,0.05,0.05)),float)
    
            obs = (dickenson2003,drory2005,PerezGonzalez2008,glazebrook2004,fontana2006,rudnick2006,elsner2008)
    
            for o in obs:
                xval = ((o[:,1]-o[:,0])/2.)+o[:,0]
                if(whichimf == 0):
                    ax.errorbar(xval, np.log10(10**o[:,2] *1.6), xerr=(xval-o[:,0], o[:,1]-xval), yerr=(o[:,3], o[:,4]), alpha=0.5, lw=1.0, marker='o', ls='none')
                elif(whichimf == 1):
                    ax.errorbar(xval, np.log10(10**o[:,2] *1.6/1.8), xerr=(xval-o[:,0], o[:,1]-xval), yerr=(o[:,3], o[:,4]), alpha=0.5, lw=1.0, marker='o', ls='none')
            
            smd = smd_sum.total() / volume

            # Create z array matching smd indexing (offset by FirstSnap)
            z = np.array(redshifts[FirstSnap:LastSnap+1])
            nonzero = np.where(smd > 0.0)[0]
            plt.plot(z[nonzero], np.log10(smd[nonzero]), 'k-', lw=3.0)

            plt.ylabel(r'$\log_{10}\ \phi\ (M_{\odot}\ \mathrm{Mpc}^{-3})$')  # Set the y...
            plt.xlabel(r'$\mathrm{redshift}$')  # and the x-axis labels

            # Set the x and y axis minor ticks
            ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.5))

            plt.axis([0.0, 4.2, 6.5, 9.0])   
            plt.tight_layout()

            outputFile = OutputDir + 'History-stellar-mass-density' + OutputFormat
            plt.savefig(outputFile)  # Save the figure
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------
   

        return add, draw

    def _plot_05():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        sfr_stats = {(i, snap): BinStats((np.arange(mass_bins_from(8.0), 12.5, 0.1) if i >= len(z_bins) - 4 else np.arange(mass_bins_from(7.2), 12.5, 0.1))) for i, snap in zb_snaps}
        sfr_n = {key: Sum() for key in zb_snaps}

        def add():
            for (i, snap), stats in sfr_stats.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                # Only galaxies with positive stellar mass and SFR
                sfr_total = SfrDiskFull[snap] + SfrBulgeFull[snap]
                w = np.where((StellarMassFull[snap] > 0.0) & (sfr_total > 0.0))[0]
                sfr_n[i, snap].add(len(w))
                stats.add(np.log10(StellarMassFull[snap][w]), np.log10(sfr_total[w]))

        def draw():
            print('Plotting SFR evolution with redshift bins')

            for stats in sfr_stats.values():
                stats.total()
            n_sel = {key: s.total() for key, s in sfr_n.items()}

            plt.figure(figsize=(10, 8))
            ax = plt.subplot(111)

            # Define redshift bins to match the figure
            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]

            # Define colormap - from dark to light/orange
            colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

            # Function to find snapshots within a redshift range
            # Use the same z_bins and colors as above
            # z_bins and colors already defined

            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
                if len(snap_indices) == 0:
                    continue

                # Use same mass bins as above
                if i >= len(z_bins) - 4:
                    mass_bins = np.arange(mass_bins_from(8.0), 12.5, 0.1)
                else:
                    mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
                mass_centers = mass_bins[:-1] + 0.05
                bin_width = mass_bins[1] - mass_bins[0]

                sfr_snapshots = []
                for snap_idx in snap_indices:
                    if snap_idx < len(StellarMassFull) and n_sel[i, snap_idx] > 0:
                        # mean and scatter of log SFR in each stellar mass bin (nan where empty)
                        stats = sfr_stats[i, snap_idx]
                        sfr_snapshots.append((stats.mean(), stats.std()))
                if len(sfr_snapshots) == 0:
                    continue
                # Stack and compute mean and error
                sfr_bin_means_stack = np.array([x[0] for x in sfr_snapshots])
                sfr_bin_stds_stack = np.array([x[1] for x in sfr_snapshots])
                sfr_mean = np.nanmean(sfr_bin_means_stack, axis=0)
                sfr_err = np.nanstd(sfr_bin_means_stack, axis=0) / np.sqrt(len(sfr_bin_means_stack))
                valid = ~np.isnan(sfr_mean) & ~np.isnan(sfr_err)
                if not np.any(valid):
                    continue
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.plot(mass_centers[valid], sfr_mean[valid], color=colors[i], linewidth=2, label=label)
                ax.fill_between(mass_centers[valid], sfr_mean[valid] - sfr_err[valid], sfr_mean[valid] + sfr_err[valid], color=colors[i], alpha=0.3)

            ax.set_xlim(8.0, 12.2)
            ax.set_ylim(-4, 3)
            ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
            ax.set_ylabel(r'$\log_{{10}}\mathrm{{SFR}}\ [M_\odot/yr]$', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
            leg = ax.legend(loc='lower right', fontsize=10, frameon=False, ncol=3)
            for text in leg.get_texts():
                text.set_fontsize(10)


            plt.tight_layout()
            outputFile = OutputDir + 'SFR_evolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_06():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        halo_mass_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
        smhm_stats = {key: BinStats(halo_mass_bins) for key in zb_snaps}
        smhm_n = {key: Sum() for key in zb_snaps}

        def add():
            for (i, snap), stats in smhm_stats.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                w = np.where((StellarMassFull[snap] > 0.0) & (HaloMassFull[snap] > 0.0))[0]
                smhm_n[i, snap].add(len(w))
                stats.add(np.log10(HaloMassFull[snap][w]), StellarMassFull[snap][w])    # stellar masses kept linear

        def draw():
            print('Plotting stellar mass-halo mass relation evolution')

            for stats in smhm_stats.values():
                stats.total()
            n_sel = {key: s.total() for key, s in smhm_n.items()}

            plt.figure()
            ax = plt.subplot(111)

            # Define redshift bins (same as before)
            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]

            # Define colormap and line styles
            colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))
            line_styles = ['-', ':', '--', '-.'] * 4  # Cycle through line styles

            # Halo mass bins
            halo_mass_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
            halo_mass_centers = halo_mass_bins[:-1] + 0.05

            # Function to find snapshots within a redshift range
            # Calculate SMHM relation for each redshift bin
            for i, (z_min, z_max) in enumerate(z_bins):
                # Find snapshots in this redshift range
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
        
                if len(snap_indices) == 0:
                    continue
            
                # Calculate SMHM relation for each snapshot separately
                stellar_mass_binned = []
                for snap_idx in snap_indices:
                    if snap_idx < len(StellarMassFull) and n_sel[i, snap_idx] > 0:
                        # mean stellar mass (linear) in each halo mass bin (nan where empty)
                        stellar_mass_binned.append(smhm_stats[i, snap_idx].mean())
                if len(stellar_mass_binned) == 0:
                    continue
            
                # Convert to numpy array for easier manipulation
                stellar_mass_binned = np.array(stellar_mass_binned)
        
                # Calculate mean and 1-sigma error across snapshots
                stellar_mass_mean = np.nanmean(stellar_mass_binned, axis=0)
                stellar_mass_err = np.nanstd(stellar_mass_binned, axis=0) / np.sqrt(len(stellar_mass_binned))
        
                # Only plot where we have valid data
                valid = ~np.isnan(stellar_mass_mean) & ~np.isnan(stellar_mass_err)
                if not np.any(valid):
                    continue
            
                # Plot the main curve
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.plot(halo_mass_centers[valid], np.log10(stellar_mass_mean[valid]), 
                        color=colors[i], linewidth=2, linestyle=line_styles[i], label=label)
        
                # Add shaded error region
                ax.fill_between(halo_mass_centers[valid], 
                               np.log10(stellar_mass_mean[valid] - stellar_mass_err[valid]), 
                               np.log10(stellar_mass_mean[valid] + stellar_mass_err[valid]),
                               color=colors[i], alpha=0.3)

            # Set log scale and limits
            # ax.set_yscale('log')
            # ax.set_xscale('linear')  # x-axis is already log10 halo mass values
            ax.set_xlim(10.0, 15.0)
            ax.set_ylim(7.0, 12.0)

            # Labels and formatting
            ax.set_xlabel(r'$\log_{10} M_{\rm vir}$ [$M_\odot$]', fontsize=14)
            ax.set_ylabel(r'$\log_{10} M_*$ [$M_\odot$]', fontsize=14)

            # Set minor ticks
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

            # Create legend
            leg = ax.legend(loc='lower right', fontsize=10, frameon=False, ncol=2)
            for text in leg.get_texts():
                text.set_fontsize(10)

            # Grid
            # ax.grid(True, alpha=0.3)

            plt.tight_layout()
    
            # Save the plot
            outputFile = OutputDir + 'StellarMassHaloMassRelation' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_07():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        min_halo_mass = 1e10  # Minimum halo mass to consider for SMF
        smf_hists = {(i, snap): Hist((np.arange(mass_bins_from(8.0), 12.5, 0.1) if i >= len(z_bins) - 4 else np.arange(mass_bins_from(7.2), 12.5, 0.1))) for i, snap in zb_snaps}
        smf_n = {key: Sum() for key in zb_snaps}

        def add():
            for (i, snap), hist in smf_hists.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                w = np.where((StellarMassFull[snap] > 0.0) & (HaloMassFull[snap] >= min_halo_mass))[0]
                smf_n[i, snap].add(len(w))
                hist.add(np.log10(StellarMassFull[snap][w]))

        def draw():
            print('Plotting stellar mass function evolution with redshift bins')

            smf_counts = {key: h.total() for key, h in smf_hists.items()}
            n_sel = {key: s.total() for key, s in smf_n.items()}

            plt.figure(figsize=(10, 8))
            ax = plt.subplot(111)

            # Define redshift bins to match the figure
            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]

            # Define colormap - from dark to light/orange
            colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

            # Function to find snapshots within a redshift range
            # Calculate stellar mass function for each redshift bin
            for i, (z_min, z_max) in enumerate(z_bins):
                # Find snapshots in this redshift range
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
        
                if len(snap_indices) == 0:
                    continue

                # Use different mass bins for the last 4 redshift bins (highest z)
                if i >= len(z_bins) - 4:  # Last 4 redshift bins
                    mass_bins = np.arange(mass_bins_from(8.0), 12.5, 0.1)
                else:
                    mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
        
                mass_centers = mass_bins[:-1] + 0.05
            
                # Calculate stellar mass function for each snapshot separately
                phi_snapshots = []
                bin_width = mass_bins[1] - mass_bins[0]
                for snap_idx in snap_indices:
                    if snap_idx < len(StellarMassFull) and n_sel[i, snap_idx] > 0:
                        phi_snapshots.append(smf_counts[i, snap_idx] / (volume * bin_width))
                if len(phi_snapshots) == 0:
                    continue
            
                # Convert to numpy array for easier manipulation
                phi_snapshots = np.array(phi_snapshots)
        
                # Calculate mean and 1-sigma error (standard error of the mean)
                phi = np.mean(phi_snapshots, axis=0)
                phi_err = np.std(phi_snapshots, axis=0) / np.sqrt(len(phi_snapshots))
        
                # Only plot where we have data
                valid = phi > 0  # a single snapshot per bin has phi_err = 0 and still gets a curve
                if not np.any(valid):
                    continue
            
                # Plot the main curve
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.plot(mass_centers[valid], np.log10(phi[valid]), 
                        color=colors[i], linewidth=2, label=label)
        
                # Add shaded error region
                ax.fill_between(mass_centers[valid], 
                               np.log10(phi[valid] - phi_err[valid]), 
                               np.log10(phi[valid] + phi_err[valid]),
                               color=colors[i], alpha=0.3)

            # Set log scale and limits to match the figure and other SMF plots
            # ax.set_yscale('log')
            ax.set_xlim(7.2, 12.0)
            ax.set_ylim(-6, -1)

            # Labels and formatting
            ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
            ax.set_ylabel(r'$\log_{10}\phi$ [Mpc$^{-3}$ dex$^{-1}$]', fontsize=14)

            # Set minor ticks
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

            # Create legend
            leg = ax.legend(loc='lower left', fontsize=10, frameon=False)
            for text in leg.get_texts():
                text.set_fontsize(10)

            # Grid
            # ax.grid(True, alpha=0.3)

            plt.tight_layout()
    
            # Save the plot
            outputFile = OutputDir + 'StellarMassFunctionEvolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()
    
           # --------------------------------------------------------

        return add, draw

    def _plot_08():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        sfr_bins = np.arange(mass_bins_from(-3.0), 3.5, 0.2)
        sfrf_hists = {key: Hist(sfr_bins) for key in zb_snaps}
        sfrf_n = {key: Sum() for key in zb_snaps}

        def add():
            for (i, snap), hist in sfrf_hists.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                sfr_total = SfrDiskFull[snap] + SfrBulgeFull[snap]
                w = np.where(sfr_total > 0.0)[0]
                sfrf_n[i, snap].add(len(w))
                hist.add(np.log10(sfr_total[w]))

        def draw():
            print('Plotting star formation rate function evolution with redshift bins')

            sfrf_counts = {key: h.total() for key, h in sfrf_hists.items()}
            n_sel = {key: s.total() for key, s in sfrf_n.items()}

            plt.figure(figsize=(10, 8))
            ax = plt.subplot(111)

            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]
            colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

            sfr_bins = np.arange(mass_bins_from(-3.0), 3.5, 0.2)
            sfr_centers = sfr_bins[:-1] + 0.1
            bin_width = sfr_bins[1] - sfr_bins[0]

            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
                if len(snap_indices) == 0:
                    continue

                phi_snapshots = []
                for snap_idx in snap_indices:
                    if snap_idx < len(SfrDiskFull) and n_sel[i, snap_idx] > 0:
                        phi_snapshots.append(sfrf_counts[i, snap_idx] / (volume * bin_width))
                if len(phi_snapshots) == 0:
                    continue

                phi_snapshots = np.array(phi_snapshots)
                phi = np.mean(phi_snapshots, axis=0)
                phi_err = np.std(phi_snapshots, axis=0) / np.sqrt(len(phi_snapshots))

                valid = phi > 0  # a single snapshot per bin has phi_err = 0 and still gets a curve
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.plot(sfr_centers[valid], np.log10(phi[valid]),
                        color=colors[i], linewidth=2, label=label)
                ax.fill_between(sfr_centers[valid],
                                np.log10(phi[valid] - phi_err[valid]),
                                np.log10(phi[valid] + phi_err[valid]),
                                color=colors[i], alpha=0.3)

            ax.set_xlim(-3.0, 3.2)
            ax.set_ylim(-6, -1)
            ax.set_xlabel(r'$\log_{10}\,\mathrm{SFR}\ [M_\odot\,\mathrm{yr}^{-1}]$', fontsize=14)
            ax.set_ylabel(r'$\log_{10}\phi\ [\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1}]$', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

            leg = ax.legend(loc='upper right', fontsize=10, frameon=False)
            for text in leg.get_texts():
                text.set_fontsize(10)

            plt.tight_layout()
            outputFile = OutputDir + 'SFRFunctionEvolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

           # --------------------------------------------------------

            # Black Hole Mass Function at specific redshifts

        return add, draw

    def _plot_09():
        bhmf_redshifts = [0.1, 1.0, 2.0, 4.0, 6.0, 8.0]
        bhmf_snaps = [int(np.argmin(np.abs(np.array(redshifts) - target_z))) for target_z in bhmf_redshifts]
        bhmf_mass_bins = np.arange(mass_bins_from(6.0), 11.5, 0.1)
        bhmf_hists = [Hist(bhmf_mass_bins) for _ in bhmf_snaps]
        bhmf_n = [Sum() for _ in bhmf_snaps]

        def add():
            for k, snap in enumerate(bhmf_snaps):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                w = np.where(BlackHoleMassFull[snap] > 0.0)[0]    # galaxies with black holes
                bhmf_n[k].add(len(w))
                bhmf_hists[k].add(np.log10(BlackHoleMassFull[snap][w]))

        def draw():
            print('Plotting black hole mass function at specific redshifts')

            bhmf_counts = [h.total() for h in bhmf_hists]
            n_sel = [s.total() for s in bhmf_n]

            plt.figure(figsize=(10, 8))
            ax = plt.subplot(111)

            # Define redshifts to plot (these correspond to the observation files)
            bhmf_redshifts = [0.1, 1.0, 2.0, 4.0, 6.0, 8.0]
    
            # Map redshifts to closest snapshots
            bhmf_snapshots = []
            actual_redshifts = []
            for target_z in bhmf_redshifts:
                snap_idx = np.argmin(np.abs(np.array(redshifts) - target_z))
                bhmf_snapshots.append(snap_idx)
                actual_redshifts.append(redshifts[snap_idx])
    
            # Define colormap - plasma from dark to light
            colors_bhmf = plt.cm.plasma(np.linspace(0.1, 0.9, len(bhmf_redshifts)))
    
            # Define mass bins for BHMF
            bhmf_mass_bins = np.arange(mass_bins_from(6.0), 11.5, 0.1)
            bhmf_mass_centers = bhmf_mass_bins[:-1] + 0.05
            bin_width = bhmf_mass_bins[1] - bhmf_mass_bins[0]
    
            # Plot SAGE model predictions for each redshift
            for i, (snap_idx, target_z, actual_z) in enumerate(zip(bhmf_snapshots, bhmf_redshifts, actual_redshifts)):
                if n_sel[i] > 0:
                    counts = bhmf_counts[i]
                    phi = counts / (volume * bin_width)
            
                    # Only plot where we have data
                    valid = phi > 0
                    if np.any(valid):
                        label = f'z = {actual_z:.1f} (SAGE26)'
                        ax.plot(bhmf_mass_centers[valid], phi[valid], 
                               color=colors_bhmf[i], linewidth=2, linestyle='-', label=label)
    
            # Load and plot observational data
            data_dir = DataDir
            obs_files = {
                0.1: 'bh/fig4_bhmf_z0.1.txt',
                1.0: 'bh/fig4_bhmf_z1.0.txt',
                2.0: 'bh/fig4_bhmf_z2.0.txt',
                4.0: 'bh/fig4_bhmf_z4.0.txt',
                6.0: 'bh/fig4_bhmf_z6.0.txt',
                8.0: 'bh/fig4_bhmf_z8.0.txt'
            }
    
            for i, target_z in enumerate(bhmf_redshifts):
                if target_z in obs_files:
                    obs_file = os.path.join(data_dir, obs_files[target_z])
                    try:
                        # Load observation data (skip header lines starting with #)
                        obs_data = np.loadtxt(obs_file)
                        obs_mass = obs_data[:, 0]     # log10(Mbh [Msun])
                        obs_phi = obs_data[:, 1]      # BHMF_best [Mpc^-3 dex^-1]
                        obs_phi_16th = obs_data[:, 2] # BHMF_16th [Mpc^-3 dex^-1]
                        obs_phi_84th = obs_data[:, 3] # BHMF_84th [Mpc^-3 dex^-1]
                
                        # Plot observations with dashed line
                        label = f'z = {target_z:.1f} (Obs)'
                        ax.plot(obs_mass, obs_phi, color=colors_bhmf[i], 
                               linewidth=2, linestyle='--', label=label, alpha=0.8)
                
                        # Add shaded error region for observations
                        ax.fill_between(obs_mass, obs_phi_16th, obs_phi_84th,
                                       color=colors_bhmf[i], alpha=0.2)
                    except Exception as e:
                        print(f'Warning: Could not load {obs_file}: {e}')
    
            # Set log scale and limits
            ax.set_yscale('log')
            ax.set_xlim(6.0, 11.0)
            ax.set_ylim(1e-5, 1e-1)
    
            # Labels and formatting
            ax.set_xlabel(r'$\log_{10} M_{\rm BH} [M_\odot]$', fontsize=14)
            ax.set_ylabel(r'$\phi$ [Mpc$^{-3}$ dex$^{-1}$]', fontsize=14)
    
            # Set minor ticks
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.2))
    
            # Create legend
            leg = ax.legend(loc='upper right', fontsize=9, frameon=False, ncol=2)
            for text in leg.get_texts():
                text.set_fontsize(9)
    
            plt.tight_layout()
    
            # Save the plot
            outputFile = OutputDir + 'BlackHoleMassFunction' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()
    
           # --------------------------------------------------------

            # Quenched fraction as a function of StellarMass across the same redshift bins (centrals/satellites separated)

        return add, draw

    def _plot_10():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        qf = {(i, snap): {k: Hist((np.arange(mass_bins_from(8.0), 13.5, 0.1) if i >= len(z_bins) - 4 else np.arange(mass_bins_from(7.2), 13.5, 0.1))) for k in ('all', 'allQ', 'cen', 'cenQ', 'sat', 'satQ')} for i, snap in zb_snaps}
        qf_n = {key: Sum() for key in zb_snaps}

        def add():
            for (i, snap), hists in qf.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                stellar_mass = StellarMassFull[snap]
                w = stellar_mass > 0.0
                qf_n[i, snap].add(np.count_nonzero(w))
                masses = np.log10(stellar_mass[w])
                quenched = (SfrDiskFull[snap][w] + SfrBulgeFull[snap][w]) / stellar_mass[w] < 10.0**sSFRcut
                gtype = TypeFull[snap][w]
                cen, sat = gtype == 0, gtype >= 1  # orphans (Type 2) are satellites too
                for key, sel in (('all', None), ('allQ', quenched), ('cen', cen), ('cenQ', cen & quenched),
                                 ('sat', sat), ('satQ', sat & quenched)):
                    hists[key].add(masses if sel is None else masses[sel])

        def draw():
            print('Plotting quenched fraction as a function of StellarMass evolution with redshift bins (centrals/satellites)')

            # the redshift bins and colours of the SFR function plot, which this one used to pick up
            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]
            colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

            qf_counts = {key: {k: h.total() for k, h in hists.items()} for key, hists in qf.items()}
            n_sel = {key: s.total() for key, s in qf_n.items()}

            plt.figure()
            ax = plt.subplot(111)

            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
                if len(snap_indices) == 0:
                    continue

                if i >= len(z_bins) - 4:
                    mass_bins = np.arange(mass_bins_from(8.0), 13.5, 0.1)
                else:
                    mass_bins = np.arange(mass_bins_from(7.2), 13.5, 0.1)
                mass_centers = mass_bins[:-1] + 0.05

                all_snapshots = []
                central_snapshots = []
                satellite_snapshots = []

                def frac(top, bottom):
                    with np.errstate(invalid='ignore', divide='ignore'):
                        return np.where(bottom > 0, top / np.maximum(bottom, 1), np.nan)

                for snap_idx in snap_indices:
                    if snap_idx < len(StellarMassFull) and n_sel[i, snap_idx] > 0:
                        c = qf_counts[i, snap_idx]
                        all_snapshots.append(frac(c['allQ'], c['all']))
                        central_snapshots.append(frac(c['cenQ'], c['cen']))
                        satellite_snapshots.append(frac(c['satQ'], c['sat']))
                if len(all_snapshots) == 0:
                    continue
            
                all_snapshots_arr = np.array(all_snapshots)
                central_snapshots_arr = np.array(central_snapshots)
                satellite_snapshots_arr = np.array(satellite_snapshots)
                all_frac_mean = np.nanmean(all_snapshots_arr, axis=0)
                cen_frac_mean = np.nanmean(central_snapshots_arr, axis=0)
                sat_frac_mean = np.nanmean(satellite_snapshots_arr, axis=0)
        
                # 1-sigma for centrals
                cen_frac_std = np.nanstd(central_snapshots_arr, axis=0)
                valid_all = ~np.isnan(all_frac_mean)
                valid_cen = ~np.isnan(cen_frac_mean)
                valid_sat = ~np.isnan(sat_frac_mean)
        
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                # ax.plot(mass_centers[valid_all], all_frac_mean[valid_all], color=colors[i], linewidth=2, label=label+' (All)')
        
                # Plot centrals with 1-sigma shading
                ax.plot(mass_centers[valid_cen], cen_frac_mean[valid_cen], color=colors[i], linestyle='-', linewidth=2, label=label)
                ax.fill_between(
                    mass_centers[valid_cen],
                    (cen_frac_mean - cen_frac_std)[valid_cen],
                    (cen_frac_mean + cen_frac_std)[valid_cen],
                    color=colors[i], alpha=0.18, linewidth=0)
        
                # Plot satellites
                ax.plot(mass_centers[valid_sat], sat_frac_mean[valid_sat], color=colors[i], linestyle=':', linewidth=2, alpha=0.25)

            ax.set_xlim(8.0, 12.5)
            ax.set_ylim(0, 1.0)
            ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
            ax.set_ylabel('Quenched Fraction', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
            leg = ax.legend(loc='upper left', fontsize=8, frameon=False, ncol=3)
            for text in leg.get_texts():
                text.set_fontsize(8)


            plt.tight_layout()
            outputFile = OutputDir + 'QuenchedFraction.StellarMassFunctionEvolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

        # --------------------------------------------------------

        return add, draw

    def _plot_11():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        hmf_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
        hmf_hists = {key: Hist(hmf_bins) for key in zb_snaps}
        hmf_n = {key: Sum() for key in zb_snaps}

        def add():
            for (i, snap), hist in hmf_hists.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                halo_masses = HaloMassFull[snap][(TypeFull[snap] == 0) & (HaloMassFull[snap] > 0)]
                hmf_n[i, snap].add(len(halo_masses))
                hist.add(np.log10(halo_masses))

        def draw():
            print('Plotting halo mass function evolution')

            hmf_counts = {key: h.total() for key, h in hmf_hists.items()}
            n_sel = {key: s.total() for key, s in hmf_n.items()}

            plt.figure(figsize=(10, 8))
            ax = plt.subplot(111)

            # Define redshift bins (same as stellar mass function evolution)
            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]

            # Define colormap - from dark to light/orange (same as SMF)
            colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

            # Function to find snapshots within a redshift range
            # Mass bins for HMF
            mass_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
            mass_centers = mass_bins[:-1] + 0.05
            bin_width = mass_bins[1] - mass_bins[0]

            # Calculate HMF for each redshift bin
            for i, (z_min, z_max) in enumerate(z_bins):
                # Find snapshots in this redshift range
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
        
                if len(snap_indices) == 0:
                    continue
        
                # Calculate halo mass function for each snapshot separately
                phi_snapshots = []
                for snap_idx in snap_indices:
                    if snap_idx < len(HaloMassFull) and n_sel[i, snap_idx] > 0:
                        phi_snapshots.append(hmf_counts[i, snap_idx] / (volume * bin_width))
                if len(phi_snapshots) == 0:
                    continue
        
                # Convert to numpy array for easier manipulation
                phi_snapshots = np.array(phi_snapshots)
        
                # Calculate mean and 1-sigma error (standard error of the mean)
                phi = np.mean(phi_snapshots, axis=0)
                phi_err = np.std(phi_snapshots, axis=0) / np.sqrt(len(phi_snapshots))
        
                # Only plot where we have data
                valid = phi > 0  # a single snapshot per bin has phi_err = 0 and still gets a curve
                if not np.any(valid):
                    continue
        
                # Plot the main curve
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.plot(mass_centers[valid], np.log10(phi[valid]), 
                        color=colors[i], linewidth=2, label=label)
        
                # Add shaded error region
                ax.fill_between(mass_centers[valid], 
                               np.log10(phi[valid] - phi_err[valid]), 
                               np.log10(phi[valid] + phi_err[valid]),
                               color=colors[i], alpha=0.3)

            # Set limits
            ax.set_xlim(10.0, 15.0)
            ax.set_ylim(-6, -0.5)

            # Labels and formatting
            ax.set_xlabel(r'$\log_{10} M_{\rm vir}$ [$M_\odot$]', fontsize=14)
            ax.set_ylabel(r'$\log_{10}\phi$ [Mpc$^{-3}$ dex$^{-1}$]', fontsize=14)

            # Set minor ticks
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

            # Create legend
            leg = ax.legend(loc='upper right', fontsize=10, frameon=False)
            for text in leg.get_texts():
                text.set_fontsize(10)

            plt.tight_layout()
    
            # Save the plot
            outputFile = OutputDir + 'HaloMassFunctionEvolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            print('\nAll mass evolution plots completed!')

        # --------------------------------------------------------

        return add, draw

    def _plot_12():
        conc_edges = [1e10, 1e11, 1e12, 1e13, 1e15]    # halo mass bins of the figure
        conc_stats = {snap: BinStats(conc_edges, value_range=(0.0, 100.0)) for snap in range(FirstSnap, LastSnap + 1)}
        conc_n = Sum(LastSnap + 1)

        def add():
            for snap in range(FirstSnap, LastSnap + 1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                conc = ConcentrationFull[snap]
                mvir = HaloMassFull[snap]
                conc_n.add(np.bincount([snap], weights=[min(len(conc), len(mvir))], minlength=LastSnap + 1))
                w = conc > 0
                conc_stats[snap].add(mvir[w], conc[w])

        def draw():
            print('Plotting median concentration vs redshift by mass bin')

            n_snap = conc_n.total()
            for stats in conc_stats.values():
                stats.total()

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)

            mass_bins = [
                (1e10, 1e11, r'$10^{10} - 10^{11}$'),
                (1e11, 1e12, r'$10^{11} - 10^{12}$'),
                (1e12, 1e13, r'$10^{12} - 10^{13}$'),
                (1e13, 1e15, r'$10^{13} - 10^{15}$'),
            ]
            colors_cm = ['dodgerblue', 'forestgreen', 'darkorange', 'firebrick']

            z_arr = []
            medians = {i: [] for i in range(len(mass_bins))}
            p16 = {i: [] for i in range(len(mass_bins))}
            p84 = {i: [] for i in range(len(mass_bins))}

            for snap in range(FirstSnap, LastSnap + 1):
                if n_snap[snap] == 0:
                    continue

                z = redshifts[snap]
                z_arr.append(z)

                stats = conc_stats[snap]
                med, lo16, hi84 = (stats.percentile(q) for q in (50, 16, 84))
                for i in range(len(mass_bins)):
                    if stats.n[i] >= 5:
                        medians[i].append(med[i])
                        p16[i].append(lo16[i])
                        p84[i].append(hi84[i])
                    else:
                        medians[i].append(np.nan)
                        p16[i].append(np.nan)
                        p84[i].append(np.nan)

            z_arr = np.array(z_arr)
            for i, (_, _, label) in enumerate(mass_bins):
                med = np.array(medians[i])
                lo = np.array(p16[i])
                hi = np.array(p84[i])
                valid = np.isfinite(med)
                if np.any(valid):
                    ax.plot(z_arr[valid], med[valid], color=colors_cm[i], lw=2.5,
                            label=label + r' $M_\odot$')
                    ax.fill_between(z_arr[valid], lo[valid], hi[valid],
                                    color=colors_cm[i], alpha=0.15)

            ax.set_xlabel(r'Redshift $z$', fontsize=14)
            ax.set_ylabel(r'Concentration $c$', fontsize=14)
            ax.legend(loc='upper right', fontsize=12, frameon=False)
            ax.set_xlim(0, 15)
            ax.set_ylim(0, 30)

            plt.tight_layout()
            outputFile = OutputDir + 'ConcentrationEvolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_13():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        metal_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
        metal_stats = {key: BinStats(metal_bins) for key in zb_snaps}
        metal_n = {key: Sum() for key in zb_snaps}

        def add():
            for (i, snap), stats in metal_stats.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                w = np.where((StellarMassFull[snap] > 0.0) & (MetallicityFull[snap] > 0.0))[0]
                metal_n[i, snap].add(len(w))
                stats.add(np.log10(StellarMassFull[snap][w]), np.log10(MetallicityFull[snap][w]))

        def draw():
            print('Plotting metallicity vs stellar mass at different redshifts')

            for stats in metal_stats.values():
                stats.total()
            n_sel = {key: s.total() for key, s in metal_n.items()}

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)

            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]
            colors_z = plt.cm.viridis(np.linspace(0.1, 0.9, len(z_bins)))

            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
                if len(snap_indices) == 0:
                    continue

                mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
                mass_centers = mass_bins[:-1] + 0.05
                bin_width = mass_bins[1] - mass_bins[0]

                metallicity_snapshots = []
                for snap_idx in snap_indices:
                    if snap_idx < len(StellarMassFull) and n_sel[i, snap_idx] > 0:
                        stats = metal_stats[i, snap_idx]
                        metallicity_snapshots.append((stats.mean(), stats.std()))

                if len(metallicity_snapshots) == 0:
                    continue

                metallicity_means_stack = np.array([x[0] for x in metallicity_snapshots])
                metallicity_stds_stack = np.array([x[1] for x in metallicity_snapshots])
                metallicity_mean = np.nanmean(metallicity_means_stack, axis=0)
                metallicity_err = np.nanstd(metallicity_means_stack, axis=0) / np.sqrt(len(metallicity_means_stack))
                valid = ~np.isnan(metallicity_mean) & ~np.isnan(metallicity_err)
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.plot(mass_centers[valid], metallicity_mean[valid], color=colors_z[i], linewidth=2, label=label)
                ax.fill_between(mass_centers[valid], 
                               metallicity_mean[valid] - metallicity_err[valid],
                               metallicity_mean[valid] + metallicity_err[valid],
                               color=colors_z[i], alpha=0.3)

            # ax.set_xlim(7.2, 12.0)
            # ax.set_ylim(8.0, 10.0)
            ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
            ax.set_ylabel(r'$\log_{10} Z$', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
            leg = ax.legend(loc='upper left', fontsize=10, frameon=False)
            for text in leg.get_texts():
                text.set_fontsize(10)

            plt.tight_layout()
            outputFile = OutputDir + 'MetallicityEvolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_14():
        z_bins = [
            (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
            (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
            (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
        ]
        # (z-bin, snapshot) for every snapshot in a z-bin
        zb_snaps = [(i, snap) for i, (z_min, z_max) in enumerate(z_bins)
                    for snap in find_snapshots_in_z_range(z_min, z_max, redshifts) if snap < LastSnap + 1]

        HYDROGEN_MASS_FRAC = 0.74
        h2_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
        h2_stats = {key: BinStats(h2_bins) for key in zb_snaps}
        h2_n = {key: Sum(2) for key in zb_snaps}    # galaxies in the snapshot, galaxies with stars and cold gas
        # diagnostics, per z-bin: f_H2 before clipping (range, median from a fine histogram, share >= 0.99)
        h2_diag = [(MinMax(), BinStats([-1.0, 1.0], value_range=(0.0, 10.0)), Sum()) for _ in z_bins]
        probe_snaps = [s for s in find_snapshots_in_z_range(z_bins[0][0], z_bins[0][1], redshifts)[:2]]
        probe = {s: (MinMax(), MinMax(), Sum(3)) for s in probe_snaps}    # H2 range, cold range, (len, H2 > 0, cold > 0)

        def add():
            for s, (mm_h2, mm_cold, cnt) in probe.items():
                if s != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                if s < len(H2GasFull):
                    mm_h2.add(H2GasFull[s])
                    mm_cold.add(coldgasFull[s])
                    cnt.add([len(H2GasFull[s]), np.count_nonzero(H2GasFull[s] > 0), np.count_nonzero(coldgasFull[s] > 0)])
            for (i, snap), stats in h2_stats.items():
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                mstar = StellarMassFull[snap]
                h2    = H2GasFull[snap]
                cold  = coldgasFull[snap]
                w = (mstar > 0.0) & (cold > 0.0)    # (a mask: the same galaxies, in order, as their indices)
                h2_n[i, snap].add([len(mstar), np.count_nonzero(w)])
                # f_H2 = H2 / (ColdGas * 0.74): fraction of hydrogen that is molecular.
                frac = h2[w] / (cold[w] * HYDROGEN_MASS_FRAC)
                mm, med, n99 = h2_diag[i]
                mm.add(frac)
                med.add(np.zeros(len(frac)), frac)
                n99.add(np.count_nonzero(frac >= 0.99))
                # Clip to [0,1]: H2gas can exceed ColdGas in the output because it is
                # computed before SF depletes ColdGas and is not updated afterwards.
                stats.add(np.log10(mstar[w]), np.clip(frac, 0.0, 1.0))

        def draw():
            print('Plotting H2 fraction vs stellar mass at different redshifts')

            # the redshift bins and colours of the metallicity plot, which this one used to pick up
            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]
            colors_z = plt.cm.viridis(np.linspace(0.1, 0.9, len(z_bins)))

            for stats in h2_stats.values():
                stats.total()
            n_h2 = {key: s.total() for key, s in h2_n.items()}
            diag = [(mm.total(), med.total(), n99.total()) for mm, med, n99 in h2_diag]
            probe_t = {s: (a.total(), b.total(), c.total()) for s, (a, b, c) in probe.items()}

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)

            mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
            mass_centers = mass_bins[:-1] + 0.05

            # --- diagnostic: check a few snapshots before the loop ---
            print(f'  z_bins: {len(z_bins)} bins, snap range 0..{len(StellarMassFull)-1}')
            for _si, ((h2_lo, h2_hi), (cold_lo, cold_hi), (n_si, n_h2_pos, n_cold_pos)) in probe_t.items():
                print(f'  snap {_si}: h2 len={int(n_si)} | cold len={int(n_si)}')
                if n_si > 0:
                    print(f'    H2gas  : min={h2_lo:.3e}  max={h2_hi:.3e}  '
                          f'nonzero={int(n_h2_pos)}')
                    print(f'    ColdGas: min={cold_lo:.3e}  max={cold_hi:.3e}  '
                          f'nonzero={int(n_cold_pos)}')

            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
                if len(snap_indices) == 0:
                    print(f'  z=[{z_min},{z_max}]: no snapshots found')
                    continue

                h2_fraction_snapshots = []
                n_gals_total = 0
                for snap_idx in snap_indices:
                    if snap_idx >= len(StellarMassFull):
                        continue
                    n_all, n_w = n_h2[i, snap_idx]
                    if n_all == 0:
                        continue  # snapshot not in the output
                    n_gals_total += int(n_w)
                    if n_w == 0:
                        continue
                    stats = h2_stats[i, snap_idx]
                    h2_fraction_snapshots.append((stats.mean(), stats.std()))

                print(f'  z=[{z_min:.1f},{z_max:.1f}]: {len(snap_indices)} snaps, '
                      f'{n_gals_total} galaxies, {len(h2_fraction_snapshots)} usable snaps')
                if h2_fraction_snapshots:
                    (f_lo, f_hi), f_med, n99 = diag[i]
                    print(f'    f_H2: min={f_lo:.3f}  median={f_med.percentile(50)[0]:.3f}  '
                          f'max={f_hi:.3f}  frac>=0.99: {n99 / max(f_med.n[0], 1)*100:.1f}%')

                if len(h2_fraction_snapshots) == 0:
                    continue

                h2_frac_means_stack = np.array([x[0] for x in h2_fraction_snapshots])
                h2_frac_mean = np.nanmean(h2_frac_means_stack, axis=0)
                h2_frac_err  = np.nanstd(h2_frac_means_stack, axis=0) / np.sqrt(len(h2_frac_means_stack))
                valid = ~np.isnan(h2_frac_mean) & ~np.isnan(h2_frac_err)
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.plot(mass_centers[valid], h2_frac_mean[valid], color=colors_z[i], linewidth=2, label=label)
                ax.fill_between(mass_centers[valid],
                                h2_frac_mean[valid] - h2_frac_err[valid],
                                h2_frac_mean[valid] + h2_frac_err[valid],
                                color=colors_z[i], alpha=0.3)

            ax.axhline(1.0, color='k', linestyle='--', linewidth=1, alpha=0.5)
            ax.set_xlim(7.2, 12.0)
            ax.set_ylim(0.0, 1.05)
            ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
            ax.set_ylabel(r'$f_{\rm H_2} = M_{\rm H_2}\,/\,(M_{\rm cold} \times 0.74)$', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
            leg = ax.legend(loc='upper left', fontsize=10, frameon=False)
            for text in leg.get_texts():
                text.set_fontsize(10)

            plt.tight_layout()
            outputFile = OutputDir + 'H2FractionEvolution' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_15():
        f_baryon = 0.17  # Cosmological baryon fraction Omega_b / Omega_m
        # log10 of the star formation efficiency of centrals, per snapshot (percentiles from a fine histogram)
        sfe_stats = {snap: BinStats([-1.0, 1.0], value_range=(-10.0, 3.0)) for snap in range(FirstSnap, LastSnap + 1)}
        sfe_n = Sum(LastSnap + 1)

        def add():
            for snap in range(FirstSnap, LastSnap + 1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                mstar = StellarMassFull[snap]
                mvir  = HaloMassFull[snap]
                gtype = TypeFull[snap]
                w = np.where((gtype == 0) & (mstar > 0) & (mvir > 0))[0]
                sfe_n.add(np.bincount([snap], weights=[min(len(mstar), len(mvir))], minlength=LastSnap + 1))
                sfe_stats[snap].add(np.zeros(len(w)), np.log10(mstar[w] / (mvir[w] * f_baryon)))

        def draw():
            print('Plotting star formation efficiency across cosmic time')

            n_snap = sfe_n.total()
            for stats in sfe_stats.values():
                stats.total()

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)


            OmegaM = sim_params['Omega']
            OmegaL = sim_params['OmegaLambda']

            def z_to_age_gyr(z):
                # Numerical integration of dt/dz for flat LCDM; 1/H0 in Gyr = 9.778/h
                z_int = np.linspace(z, 1000.0, 10000)
                E_z = np.sqrt(OmegaM * (1 + z_int)**3 + OmegaL)
                return (9.778 / Hubble_h) * np.trapz(1.0 / ((1 + z_int) * E_z), z_int)

            t_arr_sfe = []
            med_sfe   = []
            p16_sfe   = []
            p84_sfe   = []

            for snap in range(FirstSnap, LastSnap + 1):
                stats = sfe_stats[snap]
                if n_snap[snap] == 0 or stats.n[0] < 5:
                    continue
                t_arr_sfe.append(z_to_age_gyr(redshifts[snap]))
                med_sfe.append(10.0**stats.percentile(50)[0])
                p16_sfe.append(10.0**stats.percentile(16)[0])
                p84_sfe.append(10.0**stats.percentile(84)[0])
            t_arr_sfe = np.array(t_arr_sfe)
            med_sfe   = np.array(med_sfe)
            p16_sfe   = np.array(p16_sfe)
            p84_sfe   = np.array(p84_sfe)

            # Sort by ascending cosmic time so the line and fill render correctly
            sort_idx  = np.argsort(t_arr_sfe)
            t_arr_sfe = t_arr_sfe[sort_idx]
            med_sfe   = med_sfe[sort_idx]
            p16_sfe   = p16_sfe[sort_idx]
            p84_sfe   = p84_sfe[sort_idx]

            t_today = z_to_age_gyr(0.0)

            ax.plot(t_arr_sfe, med_sfe, color='steelblue', lw=2.5)
            ax.fill_between(t_arr_sfe, p16_sfe, p84_sfe, color='steelblue', alpha=0.3)

            ax.set_yscale('log')
            ax.set_xlim(t_today, 0.3)
            ax.set_ylim(1e-6, 1.0)
            ax.set_xlabel(r'Cosmic time [Gyr]', fontsize=14)
            ax.set_ylabel(r'$\varepsilon_* = M_* \,/\, (f_b \cdot M_{\rm vir})$', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(1))

            plt.tight_layout()
            outputFile = OutputDir + 'StarFormationEfficiency' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()


        # --------------------------------------------------------

        return add, draw

    def _plot_16():
        counts = Sum((5, LastSnap + 1))    # all, centrals, satellites, quenched centrals, quenched satellites

        def add():
            c = np.zeros((5, LastSnap + 1))
            for snap in range(FirstSnap, LastSnap + 1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                types = TypeFull[snap]
                c[0, snap] = len(types)
                c[1, snap] = np.count_nonzero(types == 0)
                c[2, snap] = np.count_nonzero(types >= 1)  # >= 1: orphans (Type 2) are satellites too
                if False:
                    with np.errstate(invalid='ignore', divide='ignore'):
                        quenched = (SfrDiskFull[snap] + SfrBulgeFull[snap]) / StellarMassFull[snap] < 10.0**sSFRcut
                    c[3, snap] = np.count_nonzero((types == 0) & quenched)
                    c[4, snap] = np.count_nonzero((types >= 1) & quenched)  # >= 1: orphans too
            counts.add(c)

        def draw():
            print('Plotting histogram of Centrals with satellites overlaid as a function of redshift')

            c = counts.total()

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)

            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]
            colors = plt.cm.cividis(np.linspace(0.1, 0.9, len(z_bins)))

            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
                if len(snap_indices) == 0:
                    continue

                central_counts = []
                satellite_counts = []
                for snap_idx in snap_indices:
                    if snap_idx < len(TypeFull):
                        central_counts.append(c[1, snap_idx])
                        satellite_counts.append(c[2, snap_idx])  # >= 1: orphans (Type 2) are satellites too

                if len(central_counts) == 0 or len(satellite_counts) == 0:
                    continue

                central_mean = np.mean(central_counts)
                satellite_mean = np.mean(satellite_counts)
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.bar(i - 0.15, central_mean, width=0.3, color=colors[i])
                ax.bar(i + 0.15, satellite_mean, width=0.3, color=colors[i], alpha=0.5)

            ax.set_xlim(-0.5, len(z_bins) - 0.5)
            ax.set_ylim(0, 1.1 * max(ax.get_ylim()))
            ax.set_xticks(range(len(z_bins)))
            ax.set_xticklabels([f'{z_min:.1f}-{z_max:.1f}' for z_min, z_max in z_bins], rotation=45, ha='right')
            ax.set_xlabel('Redshift range', fontsize=14)
            ax.set_ylabel('Average Count', fontsize=14)
            # Bar colour follows the redshift bin (labelled on the x axis); the key
            # only distinguishes the solid central bars from the lighter satellite bars.
            key = [Patch(facecolor='grey', label='Centrals (left bar)'),
                   Patch(facecolor='grey', alpha=0.5, label='Satellites (right bar)')]
            ax.legend(handles=key, loc='upper right', fontsize=10, frameon=False)

            plt.tight_layout()
            outputFile = OutputDir + 'CentralSatelliteCounts' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_17():
        counts = Sum((5, LastSnap + 1))    # all, centrals, satellites, quenched centrals, quenched satellites

        def add():
            c = np.zeros((5, LastSnap + 1))
            for snap in range(FirstSnap, LastSnap + 1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                types = TypeFull[snap]
                c[0, snap] = len(types)
                c[1, snap] = np.count_nonzero(types == 0)
                c[2, snap] = np.count_nonzero(types >= 1)  # >= 1: orphans (Type 2) are satellites too
                if False:
                    with np.errstate(invalid='ignore', divide='ignore'):
                        quenched = (SfrDiskFull[snap] + SfrBulgeFull[snap]) / StellarMassFull[snap] < 10.0**sSFRcut
                    c[3, snap] = np.count_nonzero((types == 0) & quenched)
                    c[4, snap] = np.count_nonzero((types >= 1) & quenched)  # >= 1: orphans too
            counts.add(c)

        def draw():
            print('Plotting central/satellite fraction as a function of redshift')

            c = counts.total()

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)

            z_arr_cs = []
            central_frac = []
            satellite_frac = []

            for snap in range(FirstSnap, LastSnap + 1):
                n_total, n_cen, n_sat = c[0, snap], c[1, snap], c[2, snap]  # satellites: Type >= 1, orphans too
                if n_total == 0:
                    continue
                z_arr_cs.append(redshifts[snap])
                central_frac.append(n_cen / n_total)
                satellite_frac.append(n_sat / n_total)

            z_arr_cs = np.array(z_arr_cs)
            central_frac = np.array(central_frac)
            satellite_frac = np.array(satellite_frac)

            sort_idx = np.argsort(z_arr_cs)
            z_arr_cs = z_arr_cs[sort_idx]
            central_frac = central_frac[sort_idx]
            satellite_frac = satellite_frac[sort_idx]

            ax.plot(z_arr_cs, central_frac, color='steelblue', lw=2.5, label='Centrals')
            ax.plot(z_arr_cs, satellite_frac, color='firebrick', lw=2.5, label='Satellites')

            ax.set_xlim(0, max(z_arr_cs) if len(z_arr_cs) > 0 else 12)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel(r'Redshift $z$', fontsize=14)
            ax.set_ylabel('Fraction', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.5))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
            ax.legend(loc='center right', fontsize=12, frameon=False)

            plt.tight_layout()
            outputFile = OutputDir + 'CentralSatelliteFraction' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_18():
        OmegaM_cs = sim_params['Omega']
        OmegaL_cs = sim_params['OmegaLambda']
        inv_H0_yr = (9.778 / Hubble_h) * 1.0e9  # 1/H0 in years
        # log10 stellar mass, per snapshot: a fine histogram for the 90th percentile, and the
        # quiescent centrals and satellites in the same fine bins, added up above it at the end
        LOGM_RANGE, LOGM_FINE = (-5.0, 15.0), 20000
        logm_fine_edges = np.linspace(*LOGM_RANGE, LOGM_FINE + 1)
        mq_stats = {snap: BinStats([-1.0, 1.0], value_range=LOGM_RANGE, fine=LOGM_FINE) for snap in range(FirstSnap, LastSnap + 1)}
        mq_q = {snap: Sum((3, LOGM_FINE)) for snap in range(FirstSnap, LastSnap + 1)}    # quiescent all, centrals, satellites

        def add():
            for snap in range(FirstSnap, LastSnap + 1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                mstar = StellarMassFull[snap]
                types = TypeFull[snap]
                sfr_total = SfrDiskFull[snap] + SfrBulgeFull[snap]
                w = np.where(mstar > 0.0)[0]
                logm = np.log10(mstar[w])
                mq_stats[snap].add(np.zeros(len(w)), logm)
                # sSFR threshold = 0.2 / t_Hubble(z) in 1/yr
                z = redshifts[snap]
                E_z = np.sqrt(OmegaM_cs * (1.0 + z)**3 + OmegaL_cs)
                ssfr_thresh = 0.2 * E_z / inv_H0_yr
                q = sfr_total[w] / mstar[w] < ssfr_thresh
                k = np.clip(((logm[q] - LOGM_RANGE[0]) / (LOGM_RANGE[1] - LOGM_RANGE[0]) * LOGM_FINE).astype(np.int64), 0, LOGM_FINE - 1)
                tq = types[w][q]
                mq_q[snap].add(np.array([np.bincount(k, minlength=LOGM_FINE),
                                         np.bincount(k[tq == 0], minlength=LOGM_FINE),
                                         np.bincount(k[tq >= 1], minlength=LOGM_FINE)]))  # >= 1: orphans (Type 2) are satellites too

        def draw():
            print('Plotting central/satellite fraction of most massive quiescent galaxies vs redshift')

            for stats in mq_stats.values():
                stats.total()
            mq_counts = {snap: s.total() for snap, s in mq_q.items()}
            fine_mid = 0.5 * (logm_fine_edges[1:] + logm_fine_edges[:-1])

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)


            z_arr_mq = []
            central_frac_mq = []
            satellite_frac_mq = []

            for snap in range(FirstSnap, LastSnap + 1):
                stats = mq_stats[snap]
                if stats.n[0] < 10:
                    continue
                # Top 10% by stellar mass at this snapshot (fine bins from the 90th percentile up)
                mass_thresh = stats.percentile(90)[0]
                massive = fine_mid >= mass_thresh
                n_q, n_cen, n_sat = (int(round(n)) for n in mq_counts[snap][:, massive].sum(axis=1))
                if n_q == 0:
                    continue
                z_arr_mq.append(redshifts[snap])
                central_frac_mq.append(n_cen / n_q)
                satellite_frac_mq.append(n_sat / n_q)
            z_arr_mq = np.array(z_arr_mq)
            central_frac_mq = np.array(central_frac_mq)
            satellite_frac_mq = np.array(satellite_frac_mq)

            sort_idx = np.argsort(z_arr_mq)
            z_arr_mq = z_arr_mq[sort_idx]
            central_frac_mq = central_frac_mq[sort_idx]
            satellite_frac_mq = satellite_frac_mq[sort_idx]

            ax.plot(z_arr_mq, central_frac_mq, color='steelblue', lw=2.5, label='Centrals')
            ax.plot(z_arr_mq, satellite_frac_mq, color='firebrick', lw=2.5, label='Satellites')

            ax.set_xlim(0, max(z_arr_mq) if len(z_arr_mq) > 0 else 12)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel(r'Redshift $z$', fontsize=14)
            ax.set_ylabel('Fraction (top 10% $M_*$, sSFR $< 0.2/t_{\\rm H}$)', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.5))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
            ax.legend(loc='center right', fontsize=12, frameon=False)

            plt.tight_layout()
            outputFile = OutputDir + 'CentralSatelliteFraction_MassiveQuiescent' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

        return add, draw

    def _plot_19():
        counts = Sum((5, LastSnap + 1))    # all, centrals, satellites, quenched centrals, quenched satellites

        # Galaxy light, if the run wrote it (MentariSEDOn)
        all_sed = bcast(find_sed_files(file_list, f'Snap_{LastSnap}') if IS_ROOT else None)    # rank 0 checks them all
        SED_BESIDE.update(zip(file_list, all_sed or []))
        if all_sed:
            with h5.File(all_sed[0], 'r') as f:
                mag_fields = [k for k in f[f'Snap_{LastSnap}'] if k.startswith('Mag_')]
            mag_field = 'Mag_Sdss_r' if 'Mag_Sdss_r' in mag_fields else mag_fields[0]
            # per field and snapshot, percentiles from a fine histogram (magnitude, log10 L_IR)
            sed_stats = {(field, snap): BinStats([-1.0, 1.0], value_range=vr)
                         for field, vr in ((mag_field, (-40.0, 10.0)), ('LIR', (-5.0, 20.0)))
                         for snap in range(FirstSnap, LastSnap + 1)}

        def add():
            c = np.zeros((5, LastSnap + 1))
            for snap in range(FirstSnap, LastSnap + 1):
                if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                    continue
                types = TypeFull[snap]
                c[0, snap] = len(types)
                c[1, snap] = np.count_nonzero(types == 0)
                c[2, snap] = np.count_nonzero(types >= 1)  # >= 1: orphans (Type 2) are satellites too
                if True:
                    with np.errstate(invalid='ignore', divide='ignore'):
                        quenched = (SfrDiskFull[snap] + SfrBulgeFull[snap]) / StellarMassFull[snap] < 10.0**sSFRcut
                    c[3, snap] = np.count_nonzero((types == 0) & quenched)
                    c[4, snap] = np.count_nonzero((types >= 1) & quenched)  # >= 1: orphans too
            counts.add(c)

            if all_sed:
                for (field, snap), stats in sed_stats.items():
                    if snap != ACTIVE_SNAP:    # (run_plots reads one snapshot at a time)
                        continue
                    values = read_hdf([CHUNK[0].on(all_sed[FILE_INDEX])], f'Snap_{snap}', field)
                    if field == 'LIR':
                        values = np.log10(values[values > 0])
                    values = values[np.isfinite(values)]
                    stats.add(np.zeros(len(values)), values)

        def draw():
            print('Plotting histogram of quiecent centrals with satellites overlaid as a function of redshift')

            c = counts.total()

            plt.figure(figsize=(10, 7))
            ax = plt.subplot(111)

            z_bins = [
                (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
                (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
                (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
            ]
            colors = plt.cm.cividis(np.linspace(0.1, 0.9, len(z_bins)))

            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = find_snapshots_in_z_range(z_min, z_max, redshifts)
                if len(snap_indices) == 0:
                    continue

                quenched_central_counts = []
                quenched_satellite_counts = []
                for snap_idx in snap_indices:
                    if snap_idx < len(TypeFull):
                        quenched_central_counts.append(c[3, snap_idx])
                        quenched_satellite_counts.append(c[4, snap_idx])  # >= 1: orphans too

                if len(quenched_central_counts) == 0 or len(quenched_satellite_counts) == 0:
                    continue

                central_mean = np.mean(quenched_central_counts)
                satellite_mean = np.mean(quenched_satellite_counts)
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.bar(i - 0.15, central_mean, width=0.3, color=colors[i])
                ax.bar(i + 0.15, satellite_mean, width=0.3, color=colors[i], alpha=0.5)

            ax.set_xlim(-0.5, len(z_bins) - 0.5)
            ax.set_ylim(0, 1.1 * max(ax.get_ylim()))
            ax.set_xticks(range(len(z_bins)))
            ax.set_xticklabels([f'{z_min:.1f}-{z_max:.1f}' for z_min, z_max in z_bins], rotation=45, ha='right')
            ax.set_xlabel('Redshift range', fontsize=14)
            ax.set_ylabel('Average Count', fontsize=14)
            # Bar colour follows the redshift bin (labelled on the x axis); the key
            # only distinguishes the solid central bars from the lighter satellite bars.
            key = [Patch(facecolor='grey', label='Quenched Centrals (left bar)'),
                   Patch(facecolor='grey', alpha=0.5, label='Quenched Satellites (right bar)')]
            ax.legend(handles=key, loc='upper right', fontsize=10, frameon=False)

            plt.tight_layout()
            outputFile = OutputDir + 'QuenchedCentralSatelliteCounts' + OutputFormat
            plt.savefig(outputFile, dpi=300, bbox_inches='tight')
            print('Saved file to', outputFile, '\n')
            plt.close()

            # --------------------------------------------------------

            # Galaxy light, if the run wrote it (MentariSEDOn)

            if not all_sed:
                print('No SED files for this run (MentariSEDOn): no SED figures')
            else:
                print('Plotting the evolution of magnitude and infrared luminosity (SED files)')

                for stats in sed_stats.values():
                    stats.total()

                fig, axes = plt.subplots(1, 2, figsize=(14, 6))
                for ax, field, label in ((axes[0], mag_field, f'Absolute AB magnitude ({mag_field[4:]})'),
                                         (axes[1], 'LIR', r'$\log_{10} (L_{\rm IR} / L_\odot)$')):
                    z, percentiles = [], []
                    for snap in range(FirstSnap, LastSnap + 1):
                        stats = sed_stats[field, snap]
                        if stats.n[0] > 0:
                            z.append(redshifts[snap])
                            percentiles.append([stats.percentile(q)[0] for q in (16, 50, 84)])
                    if z:
                        low, median, high = np.transpose(percentiles)
                        ax.fill_between(z, low, high, color='steelblue', alpha=0.3, lw=0, label='16th-84th percentiles')
                        ax.plot(z, median, color='steelblue', lw=2, marker='o', ms=4, label='Median, all galaxies')
                        ax.legend(loc='best', fontsize=12, frameon=False)
                    else:
                        ax.text(0.5, 0.5, 'No dust in the SED files', ha='center', transform=ax.transAxes)
                    ax.set_xlabel(r'Redshift $z$', fontsize=14)
                    ax.set_ylabel(label, fontsize=14)
                axes[0].invert_yaxis()    # brighter up

                plt.tight_layout()
                outputFile = OutputDir + 'SEDEvolution' + OutputFormat
                plt.savefig(outputFile, dpi=300, bbox_inches='tight')
                print('Saved file to', outputFile, '\n')
                plt.close()

        return add, draw

    def start_file(path):
        CHUNK[:] = [path]

    run_plots(files=rank_files, start_file=start_file, clear=clear_fields,
              snaps=range(0, LastSnap + 1), plots=[_plot_01, _plot_02, _plot_03, _plot_04, _plot_05, _plot_06, _plot_07, _plot_08, _plot_09, _plot_10, _plot_11, _plot_12, _plot_13, _plot_14, _plot_15, _plot_16, _plot_17, _plot_18, _plot_19])

    report_missing_fields()
