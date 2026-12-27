#!/usr/bin/env python
"""
allresults-local.py -- z=0 diagnostic plots for a local SAGE26 output.

Reads model*.hdf5 from a SAGE26 output directory and emits one figure per
diagnostic (stellar mass function, BHMF, sSFR distribution, cold-gas
fraction, gas-phase metallicity, ...) into that same directory. Simulation
parameters (Hubble_h, BoxSize, etc.) are read from the HDF5 header so the
script does not have to be re-parameterised per simulation.

Usage:
    python plotting/allresults-local.py                       # uses ./output/millennium/
    python plotting/allresults-local.py path/to/output/       # specify dir

Reads:  <OutputDir>/model*.hdf5
Writes: <OutputDir>/*.pdf  (one file per diagnostic figure)
"""

import argparse
import builtins
import glob
import os
import re
import sys
import warnings
from random import sample, seed

import h5py as h5
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.stats import gaussian_kde, stats

# Suppress matplotlib/h5py/scipy deprecation chatter so the plot output is
# legible. These warnings come from upstream library version skew, not from
# SAGE26 code. If a real bug fires a warning here we want to see it; if that
# happens, narrow this filter to a specific category rather than dropping it.
warnings.filterwarnings("ignore")

# ========================== USER OPTIONS ==========================
# These are fallback defaults - parameters will be read from HDF5 file

# Plotting options (these are not in HDF5, so keep as user options)
whichimf = 1        # 0=Salpeter; 1=Chabrier

# Offset in dex of each IMF's stellar masses above the Chabrier (2003) scale.
# Kroupa (2001) sits 0.04 dex above Chabrier -- the value the Tremonti04, MMAdrews13
# and MMR-Kewley08 headers themselves quote -- and Salpeter 0.24 dex above.
# paper_plots.py carries the same numbers in IMF_TO_CHABRIER_DEX; keep the two in step.
_IMF_ABOVE_CHABRIER_DEX = {
    'chabrier': 0.00,
    'kroupa': 0.04,
    'salpeter': 0.24,
    'diet-salpeter': 0.09,
}


def imf_shift(native):
    """
    Dex to add to a log10 stellar mass measured with the *native* IMF to put it on the
    IMF selected by whichimf.

    Replaces a per-dataset x1.5 (Kroupa->Salpeter) then /1.8 (Salpeter->Chabrier) chain
    that netted -0.079 dex, disagreeing with the 0.04 dex these files state in their own
    headers, and that was applied to Tremonti04, MMAdrews13 and MMR-Kewley08 but not to
    Curti2020 -- which is Kroupa too. That left two Kroupa datasets 0.08 dex apart on the
    same axes, an offset with no physical content.
    """
    target = 'salpeter' if whichimf == 0 else 'chabrier'
    return _IMF_ABOVE_CHABRIER_DEX[target] - _IMF_ABOVE_CHABRIER_DEX[native]
dilute = 100000    # Most points per scatter plot (a fixed, property-ordered draw when there are more)
dilute_kde = 7500  # Points in scatter plots coloured by a density estimate (its cost grows as points squared)
max_points = 100000   # Most points drawn by a scatter plot that otherwise draws every galaxy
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

        # Read snapshot info
        params['snapshot_redshifts'] = np.array(f['Header/snapshot_redshifts'])
        params['output_snapshots'] = np.array(f['Header/output_snapshots'])

        # Find available snapshot groups in the file
        snap_groups = [key for key in f.keys() if key.startswith('Snap_')]
        snap_numbers = sorted([int(s.replace('Snap_', '')) for s in snap_groups])
        params['available_snapshots'] = snap_numbers
        params['latest_snapshot'] = max(snap_numbers) if snap_numbers else None

    return params


def get_snapshot_redshift(params, snap_num):
    """Get the redshift for a given snapshot number"""
    if snap_num < len(params['snapshot_redshifts']):
        return params['snapshot_redshifts'][snap_num]
    return None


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
            counts, edges = np.histogram(x[inside], bins=256, range=(lo, hi))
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


def assign_files(files, group):
    """
    This rank's share of the files: a run of whole files, in order, as SAGE26 hands out its
    tree files (so gathered points come in file order), cut where the galaxies in group
    divide most evenly between the ranks.
    """
    if NRANKS == 1:
        return list(files)
    sizes = None
    if IS_ROOT:
        sizes = []
        for fp in files:
            with h5.File(fp, 'r') as f:
                sizes.append(len(f[group]['GalaxyIndex']) if group in f and 'GalaxyIndex' in f[group] else 0)
    sizes = np.asarray(bcast(sizes), dtype=np.float64)
    if len(files) < NRANKS:
        print(f'  {NRANKS} ranks but only {len(files)} files: {NRANKS - len(files)} rank(s) have nothing to read')
    # file i goes to the rank whose share holds the middle of its galaxies
    middle = np.cumsum(sizes) - 0.5 * sizes
    owner = np.minimum((middle / max(sizes.sum(), 1.0) * NRANKS).astype(int), NRANKS - 1)
    if sizes.sum() == 0:
        owner = np.arange(len(files)) * NRANKS // max(len(files), 1)
    return [fp for fp, r in zip(files, owner) if r == RANK]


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


def _read_field(filepaths, group, field, fill_missing=False):
    """
    Read one field of one snapshot group from these files (this rank's share) into a single
    array, allocated once at its full length and filled file by file, so the peak memory is
    the result itself. Floats are kept in single precision, as SAGE writes them. With
    fill_missing, files whose output lacks the field (OutputFields) give NaN rows; the second
    value returned says whether that happened.
    """
    sizes, dtype, shape, missing = [], None, (), False
    for filepath in filepaths:
        layout = _layout(filepath, group)
        n = 0
        if layout is not None:
            if field in layout:
                n = layout[field][0][0]
                if n > 0 and dtype is None:
                    dtype, shape = layout[field][1], layout[field][0][1:]
            elif fill_missing and 'GalaxyIndex' in layout:
                n = layout['GalaxyIndex'][0][0]
                missing = missing or n > 0
                n = -n    # NaN rows
        sizes.append(n)
    total = sum(abs(n) for n in sizes)
    if total == 0:
        return np.array([], dtype=np.float32), missing
    if dtype is None or dtype.kind == 'f' or missing:
        dtype = np.float32
    out = np.empty((total,) + shape, dtype=dtype)
    i = 0
    for filepath, n in zip(filepaths, sizes):
        if n > 0:
            with h5.File(filepath, 'r') as f:
                out[i:i + n] = f[group][field][...]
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


class LazyFields:
    """
    The galaxy fields of one snapshot, each read when first used (gals.StellarMass) and
    kept until clear(), which runs before each plot, so a plot holds only the fields it
    uses. A field a plot assigns (gals.Mvir = ...) holds until the next clear().
    """

    def __init__(self):
        object.__setattr__(self, '_loaders', {})
        object.__setattr__(self, '_values', {})

    def define(self, name, loader):
        self._loaders[name] = loader

    def __getattr__(self, name):
        values = self.__dict__['_values']
        if name not in values:
            loaders = self.__dict__['_loaders']
            if name not in loaders:
                raise AttributeError(name)
            values[name] = loaders[name]()
        return values[name]

    def __setattr__(self, name, value):
        self._values[name] = value

    def __delattr__(self, name):
        self._values.pop(name, None)

    def clear(self, namespace=None):
        """
        Drop the fields read so far. Given the plotting namespace (globals()), also drop
        the arrays the last plot made for itself (any numpy array not there at the first
        call), which would otherwise stay alive until the script ends.
        """
        self._values.clear()
        if namespace is None:
            return
        keep = self.__dict__.setdefault('_keep', None)
        if keep is None:
            self.__dict__['_keep'] = {k for k, v in namespace.items() if isinstance(v, np.ndarray)}
            return
        for k in [k for k, v in namespace.items() if isinstance(v, np.ndarray) and k not in keep]:
            del namespace[k]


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


def run_plots(plots):
    """Draw every plot, one after another; every rank takes part in each."""
    for plot in plots:
        plot()
        plt.close('all')


def report_missing_fields():
    missing = set().union(*COMM.allgather(MISSING_FIELDS)) if NRANKS > 1 else MISSING_FIELDS
    if missing:
        print(f"\nNot in the output (OutputFields), so the plots that need them are empty: "
              f"{', '.join(sorted(missing))}")

def read_obs_data(obs_dir, filename):
    """Read observational data files"""
    filepath = os.path.join(obs_dir, filename)
    if not os.path.exists(filepath):
        print(f"  Warning: Observational data file {filename} not found at {filepath}")
        return None

    data = np.loadtxt(filepath)
    return data


def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description='Plot SAGE26 galaxy model results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s output/millennium/                   # every model_*.hdf5 in the directory
  %(prog)s output/millennium/model_*.hdf5       # quoted or unquoted, both work
  %(prog)s output/millennium/model_0.hdf5 -s 58 # one file, one snapshot
        """
    )

    parser.add_argument('input_pattern', nargs='*', default=[],
                        metavar='INPUT',
                        help='Model HDF5 file(s), a directory of them, or a glob pattern. '
                             'An unquoted glob that the shell expands into many paths works too. '
                             f'(default: {DEFAULT_INPUT})')

    parser.add_argument('-s', '--snapshot', type=int, default=None,
                        help='Snapshot number to plot (default: latest available)')

    parser.add_argument('-o', '--output-dir', type=str, default=None,
                        help='Output directory for plots (default: <input_dir>/plots/)')

    parser.add_argument('--data-dir', type=str, default=None,
                        help='Directory containing observational data (default: <script_dir>/../data/)')

    return parser.parse_args()


# ========================== SED FILES (MentariSEDOn) ==========================

# Driver et al. (2012) GAMA z = 0 LFs: M_AB - 5 log10 h, phi per (Mpc/h)^3 per 0.5 mag
SED_DRIVER = {
    'GALEX_FUV': ('FUV', 'lf1500_z0_driver12.data'), 'GALEX_NUV': ('NUV', 'lf2300_z0_driver12.data'),
    'Sdss_u': ('u', 'lfu_z0_driver12.data'), 'Sdss_g': ('g', 'lfg_z0_driver12.data'),
    'Sdss_r': ('r', 'lfr_z0_driver12.data'), 'Sdss_i': ('i', 'lfi_z0_driver12.data'),
    'Sdss_z': ('z', 'lfz_z0_driver12.data'), 'TwoMass_J': ('J', 'lfj_z0_driver12.data'),
    'TwoMass_H': ('H', 'lfh_z0_driver12.data'), 'TwoMass_Ks': ('K', 'lfk_z0_driver12.data'),
}
# Vaccari et al. (2010) HerMES z < 0.2 LFs: log nu L_nu [Lsun], log phi per Mpc^3 per dex;
# dataset, wavelength [micron], column of phi
SED_VACCARI = (('LIR', None, 7), ('Mag_SPIRE_250um', 250.0, 1), ('Mag_SPIRE_350um', 350.0, 3),
               ('Mag_SPIRE_500um', 500.0, 5))
# SDSS (Blanton et al. 2005) colour distributions in bins of M_r - 5 log10 h: blue band, red
# band, label, file, colour bin
SED_COLOURS = (('Sdss_u', 'Sdss_r', 'u-r', 'ur_colours_SDSS.data', 0.09),
               ('Sdss_g', 'Sdss_r', 'g-r', 'gr_colours_SDSS.data', 0.05))
SED_MR_HALF_WIDTH = 0.375
SED_Z0 = 0.1                # the observations are drawn below this redshift
SED_PROBE = None            # an SED file, for what they hold (set in the SED plot)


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


def sed_log_luminosity(values, wavelength):
    """log10 L_IR [Lsun] (wavelength None), or log10 nu L_nu [Lsun] from absolute AB magnitudes
    at a wavelength in micron; the galaxies with none are dropped."""
    values = np.asarray(values, dtype=float)    # single precision overflows below
    if wavelength is not None:
        l_nu = 4 * np.pi * (10 * 3.0856e18)**2 * 10**(-0.4 * (values + 48.6))   # erg/s/Hz, 10 pc
        values = l_nu * 2.99792458e14 / wavelength / 3.828e33
    return np.log10(values[np.isfinite(values) & (values > 0)])


def sed_plot_phi(ax, values, edges, volume, **kwargs):
    """log10 of the number density per unit of values, where there are galaxies."""
    counts, _ = ghistogram(values, edges)
    w = counts > 0
    ax.plot(0.5 * (edges[1:] + edges[:-1])[w], np.log10(counts[w] / volume / np.diff(edges)[w]), **kwargs)


def sed_plot_driver(ax, band, scale, **kwargs):
    """GAMA points times scale (Driver et al. 2012); returns their magnitudes."""
    mag, phi, err = np.loadtxt(os.path.join(DataDir, 'lf2', SED_DRIVER[band][1]))[:, :3].T
    w = phi > 0
    mag, phi, err = mag[w], phi[w] * scale, err[w] * scale
    # Error bars larger than phi reach down to the bottom of the panel
    low = np.log10(phi) - np.log10(np.maximum(phi - err, phi * 1e-2))
    ax.errorbar(mag, np.log10(phi), yerr=[low, np.log10(1 + err / phi)], ls='none', label='Driver+12 (GAMA)', **kwargs)
    return mag


def sed_plot_vaccari(ax, column, **kwargs):
    """HerMES points (Vaccari et al. 2010); 0 marks no data, the errors are log10 too."""
    obs = np.loadtxt(os.path.join(DataDir, 'lf2', 'lfs_SPIRE_z0_vaccari10.data'))
    obs = obs[obs[:, column] != 0]
    ratio = 10**(obs[:, column + 1] - obs[:, column])
    ax.errorbar(obs[:, 0], obs[:, column], yerr=[-np.log10(np.maximum(1 - ratio, 1e-2)), np.log10(1 + ratio)],
                ls='none', label='Vaccari+10 (HerMES)', **kwargs)


def sed_sdss_colours(filename):
    """{M_r - 5 log10 h: (colour, probability density)} from an SDSS file."""
    blocks, current = {}, None
    with open(os.path.join(DataDir, 'Colours', filename)) as f:
        for line in f:
            if 'Mr_Pet=' in line:
                current = float(line.split('Mr_Pet=')[1].split(')')[0])
                blocks[current] = []
            elif not line.startswith('#') and line.strip() and current is not None:
                blocks[current].append([float(x) for x in line.split()[:2]])
    return {k: np.array(v) for k, v in blocks.items()}


def sed_luminosity_functions(sed_files, snapshot, z0, volume, h):
    """The UV to near-infrared luminosity functions, with and without dust."""
    with h5.File(SED_PROBE, 'r') as f:
        bands = [b for b in SED_DRIVER if f'Mag_{b}' in f[snapshot]]
    if not bands:
        print('  Skipping sed_luminosity_functions: no GALEX, SDSS or 2MASS bands in the SED files.\n')
        return
    ncol = min(len(bands), 5)
    fig, axes = plt.subplots(-(-len(bands) // ncol), ncol, figsize=(4.2 * ncol, 4.2 * -(-len(bands) // ncol)),
                             sharey=True, squeeze=False)
    for ax in axes.flat[len(bands):]:
        ax.set_visible(False)
    for ax, band in zip(axes.flat, bands):
        lo, hi = -25.0, -13.0
        if z0:
            mag = sed_plot_driver(ax, band, 2.0 * h**3, fmt='o', ms=3, color='black', capsize=2)  # per Mpc^3 per mag
            lo, hi = mag.min() - 1.0, mag.max() + 1.0
        for name, label, style in (('Mag', 'SAGE26', dict(color='steelblue', lw=2)),
                                   ('MagNoDust', 'SAGE26, no dust', dict(color='steelblue', lw=1.3, ls='--'))):
            mags = read_hdf(sed_files, snapshot, f'{name}_{band}')
            sed_plot_phi(ax, mags[np.isfinite(mags)] - 5 * np.log10(h), np.arange(lo, hi + 0.25, 0.5), volume,
                         label=label, **style)
        ax.set_title(SED_DRIVER[band][0])
        ax.set_xlabel(r'$M_{\rm AB} - 5\log_{10}h$')
        ax.set_xlim(hi, lo)
        ax.set_ylim(-6, -1)
    axes[0, 0].legend(frameon=False, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\log_{10}\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{mag}^{-1})$')
    sed_save(fig, 'sed_luminosity_functions')


def sed_infrared_luminosity_functions(sed_files, snapshot, z0, volume):
    """The total, 250, 350 and 500 micron luminosity functions."""
    with h5.File(SED_PROBE, 'r') as f:
        panels = [p for p in SED_VACCARI if p[0] in f[snapshot]]
    panels = [(p, sed_log_luminosity(read_hdf(sed_files, snapshot, p[0]), p[1])) for p in panels]
    panels = [(p, logl) for p, logl in panels if gcount(logl) > 0]
    if not panels or not gcount(read_hdf(sed_files, snapshot, 'LIR') > 0):
        print('  Skipping sed_infrared_luminosity_functions: no dust in the SED files.\n')
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4), sharey=True, squeeze=False)
    for ax, ((name, wavelength, column), logl) in zip(axes[0], panels):
        sed_plot_phi(ax, logl, np.arange(6.0, 13.1, 0.25), volume, color='steelblue', lw=2, label='SAGE26')
        if z0:
            sed_plot_vaccari(ax, column, fmt='o', ms=3, color='black', capsize=2)
        ax.set_title('Total infrared' if wavelength is None else f'{wavelength:.0f} micron')
        ax.set_xlabel(r'$\log_{10}(L_{\rm IR}/L_\odot)$' if wavelength is None
                      else r'$\log_{10}(\nu L_\nu/L_\odot)$')
        ax.set_xlim(7, 12)
        ax.set_ylim(-6, -1)
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[0, 0].set_ylabel(r'$\log_{10}\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$')
    sed_save(fig, 'sed_infrared_luminosity_functions')


def sed_colours(sed_files, snapshot, z0, h):
    """u-r and g-r distributions in bins of M_r, with and without dust (Petrosian colours in
    SDSS, total in the model)."""
    needed = {b for c in SED_COLOURS for b in c[:2]}
    with h5.File(SED_PROBE, 'r') as f:
        if not z0 or not all(f'Mag_{b}' in f[snapshot] for b in needed):
            print('  Skipping sed_colours: needs a z = 0 snapshot and the Sdss_u, Sdss_g and Sdss_r bands.\n')
            return
    mags = {f'{p}_{b}': read_hdf(sed_files, snapshot, f'{p}_{b}') for b in needed for p in ('Mag', 'MagNoDust')}
    fig, axes = plt.subplots(len(SED_COLOURS), 6, figsize=(20, 7), sharey='row')
    for row, (blue, red, label, filename, width) in enumerate(SED_COLOURS):
        sdss = sed_sdss_colours(filename)
        for ax, mr in zip(axes[row], sorted(sdss, reverse=True)):
            obs = sdss[mr]
            ax.plot(obs[:, 0], obs[:, 1], color='black', lw=1.5, label='SDSS (Blanton+05)')
            edges = np.r_[obs[:, 0] - width / 2, obs[-1, 0] + width / 2]
            for name, ls, text in (('Mag', '-', 'SAGE26'), ('MagNoDust', '--', 'SAGE26, no dust')):
                colour = mags[f'{name}_{blue}'] - mags[f'{name}_{red}']
                w = np.isfinite(colour) & (np.abs(mags[f'{name}_{red}'] - 5 * np.log10(h) - mr) <= SED_MR_HALF_WIDTH)
                n = gcount(w)
                if n:
                    density, _ = ghistogram(colour[w], edges, density=True)
                    ax.plot(obs[:, 0], density, ls=ls, color='steelblue', lw=1.5, label=f'{text} ({n})')
            ax.set_title(rf'$M_r - 5\log h = {mr:+.2f}$', fontsize=10)
            ax.set_xlabel(label)
            ax.legend(frameon=False, fontsize=7)
        axes[row, 0].set_ylabel('Probability density')
    sed_save(fig, 'sed_colours')


def sed_spectra(sed_files, snapshot):
    """Spectra of the galaxies at the 10th, 50th and 90th percentiles of r-band brightness,
    with (solid) and without (dotted) dust (MentariOutput 2)."""
    with h5.File(SED_PROBE, 'r') as f:
        group = f[snapshot]
        if not all(k in group for k in ('Wavelength', 'Spectrum', 'SpectrumYoung', 'SpectrumOld')):
            print('  Skipping sed_spectra: the SED files hold no spectra (MentariOutput 2).\n')
            return
        band = 'Sdss_r' if 'MagNoDust_Sdss_r' in group else next(
            k[len('MagNoDust_'):] for k in group if k.startswith('MagNoDust_'))
    mags, where = [], []    # this rank's galaxies with light: magnitude, (file, row)
    for path in sed_files:
        with h5.File(path, 'r') as f:
            m = f[snapshot][f'MagNoDust_{band}'][:]
        rows = np.flatnonzero(np.isfinite(m))
        mags.append(m[rows].astype(np.float64))
        where += [(path, int(i)) for i in rows]
    mags = np.concatenate(mags) if mags else np.array([])
    n = gcount(mags)
    if n == 0:
        print('  Skipping sed_spectra: no galaxies with light.\n')
        return
    chosen = []
    for q in (0.1, 0.5, 0.9):
        mag = _order_statistics(mags, [round(q * (n - 1))])[0]
        hits = np.flatnonzero(mags == mag)
        mine = (mag,) + where[hits[0]] if len(hits) else None
        chosen.append(next(c for c in (COMM.allgather(mine) if NRANKS > 1 else [mine]) if c is not None))
    if not IS_ROOT:
        return
    fig, ax = plt.subplots(figsize=(8.34, 6.25))
    for mag, path, row in chosen:
        with h5.File(path, 'r') as f:
            group = f[snapshot]
            wave = group['Wavelength'][:]
            dusty, stars = group['Spectrum'][row], group['SpectrumYoung'][row] + group['SpectrumOld'][row]
            galaxy = int(group['GalaxyIndex'][row])
        w = dusty > 0
        line, = ax.plot(wave[w], (wave * dusty)[w], label=f'GalaxyIndex {galaxy}, M({band}) = {mag:.1f}')
        w = stars > 0
        ax.plot(wave[w], (wave * stars)[w], ls=':', color=line.get_color(), alpha=0.8)
    ax.plot([], [], ls=':', color='grey', label='no dust')
    top = ax.get_ylim()[1]
    ax.set(xscale='log', yscale='log', ylim=(top * 1e-8, top * 3))
    ax.set_xlabel(r'Rest-frame wavelength ($\AA$)')
    ax.set_ylabel(r'$\lambda L_\lambda\ (L_\odot)$')
    ax.legend(frameon=False, fontsize=9)
    sed_save(fig, 'sed_spectra')


def sed_save(fig, name):
    fig.tight_layout()
    outputFile = OutputDir + name + OutputFormat
    fig.savefig(outputFile, dpi=150)
    print('Saved file to', outputFile, '\n')
    plt.close(fig)


# ==================================================================

if __name__ == '__main__':

    print('Running allresults (local)\n')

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
    
    # Use the first file to set directories and read global parameters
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

    print(f'  Hubble_h = {Hubble_h}')
    print(f'  BoxSize = {BoxSize} h^-1 Mpc')
    print(f'  Total VolumeFraction = {VolumeFraction}')

    # Determine snapshot to use (assuming all files have the same snapshots)
    if args.snapshot is not None:
        snap_num = args.snapshot
        if snap_num not in sim_params['available_snapshots']:
            print(f"Error: Snapshot {snap_num} not available in file.")
            sys.exit(1)
    else:
        snap_num = sim_params['latest_snapshot']
        print(f'  Using latest snapshot: {snap_num}')

    Snapshot = f'Snap_{snap_num}'
    rank_files = assign_files(file_list, Snapshot)    # this rank's share of the files
    redshift = get_snapshot_redshift(sim_params, snap_num)
    if redshift is not None:
        print(f'  Redshift = {redshift:.4f}')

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

    seed(2222)
    volume = (BoxSize / Hubble_h)**3.0 * VolumeFraction

    # Read galaxy properties across ALL files
    print(f'Reading galaxy properties from {len(file_list)} files for {Snapshot}, on {NRANKS} rank(s)...')

    # Galaxy fields are read when a plot first uses them (gals.StellarMass, ...) and dropped
    # before the next plot (gals.clear()), so the memory held is one plot's fields rather
    # than every field of the snapshot.
    gals = LazyFields()

    gals.define('CentralMvir', lambda: read_hdf(rank_files, Snapshot, 'CentralMvir') * 1.0e10 / Hubble_h)
    gals.define('Mvir', lambda: read_hdf(rank_files, Snapshot, 'Mvir') * 1.0e10 / Hubble_h)
    gals.define('StellarMass', lambda: read_hdf(rank_files, Snapshot, 'StellarMass') * 1.0e10 / Hubble_h)
    gals.define('MetalsStellarMass', lambda: read_hdf(rank_files, Snapshot, 'MetalsStellarMass') * 1.0e10 / Hubble_h)
    gals.define('BulgeMass', lambda: read_hdf(rank_files, Snapshot, 'BulgeMass') * 1.0e10 / Hubble_h)
    gals.define('BlackHoleMass', lambda: read_hdf(rank_files, Snapshot, 'BlackHoleMass') * 1.0e10 / Hubble_h)
    gals.define('ColdGas', lambda: read_hdf(rank_files, Snapshot, 'ColdGas') * 1.0e10 / Hubble_h)
    gals.define('MetalsColdGas', lambda: read_hdf(rank_files, Snapshot, 'MetalsColdGas') * 1.0e10 / Hubble_h)
    gals.define('MetalsEjectedMass', lambda: read_hdf(rank_files, Snapshot, 'MetalsEjectedMass') * 1.0e10 / Hubble_h)
    gals.define('HotGas', lambda: read_hdf(rank_files, Snapshot, 'HotGas') * 1.0e10 / Hubble_h)
    gals.define('MetalsHotGas', lambda: read_hdf(rank_files, Snapshot, 'MetalsHotGas') * 1.0e10 / Hubble_h)
    gals.define('EjectedMass', lambda: read_hdf(rank_files, Snapshot, 'EjectedMass') * 1.0e10 / Hubble_h)
    gals.define('CGMgas', lambda: read_hdf(rank_files, Snapshot, 'CGMgas') * 1.0e10 / Hubble_h)
    gals.define('MetalsCGMgas', lambda: read_hdf(rank_files, Snapshot, 'MetalsCGMgas') * 1.0e10 / Hubble_h)

    gals.define('IntraClusterStars', lambda: read_hdf(rank_files, Snapshot, 'IntraClusterStars') * 1.0e10 / Hubble_h)
    gals.define('DiskRadius', lambda: read_hdf(rank_files, Snapshot, 'DiskRadius'))
    gals.define('BulgeRadius', lambda: read_hdf(rank_files, Snapshot, 'BulgeRadius'))
    gals.define('MergerBulgeRadius', lambda: read_hdf(rank_files, Snapshot, 'MergerBulgeRadius'))
    gals.define('InstabilityBulgeRadius', lambda: read_hdf(rank_files, Snapshot, 'InstabilityBulgeRadius'))
    gals.define('MergerBulgeMass', lambda: read_hdf(rank_files, Snapshot, 'MergerBulgeMass') * 1.0e10 / Hubble_h)
    gals.define('InstabilityBulgeMass', lambda: read_hdf(rank_files, Snapshot, 'InstabilityBulgeMass') * 1.0e10 / Hubble_h)

    gals.define('H2gas', lambda: read_hdf(rank_files, Snapshot, 'H2gas') * 1.0e10 / Hubble_h)
    gals.define('H1gas', lambda: read_hdf(rank_files, Snapshot, 'H1gas') * 1.0e10 / Hubble_h)
    gals.define('Vvir', lambda: read_hdf(rank_files, Snapshot, 'Vvir'))
    gals.define('Vmax', lambda: read_hdf(rank_files, Snapshot, 'Vmax'))
    gals.define('Rvir', lambda: read_hdf(rank_files, Snapshot, 'Rvir'))
    gals.define('SfrDisk', lambda: read_hdf(rank_files, Snapshot, 'SfrDisk'))
    gals.define('SfrBulge', lambda: read_hdf(rank_files, Snapshot, 'SfrBulge'))

    gals.define('GalaxyIndex', lambda: read_hdf(rank_files, Snapshot, 'GalaxyIndex'))
    gals.define('CentralGalaxyIndex', lambda: read_hdf(rank_files, Snapshot, 'CentralGalaxyIndex'))
    gals.define('Type', lambda: read_hdf(rank_files, Snapshot, 'Type'))
    gals.define('Posx', lambda: read_hdf(rank_files, Snapshot, 'Posx'))
    gals.define('Posy', lambda: read_hdf(rank_files, Snapshot, 'Posy'))
    gals.define('Posz', lambda: read_hdf(rank_files, Snapshot, 'Posz'))

    gals.define('OutflowRate', lambda: read_hdf(rank_files, Snapshot, 'OutflowRate'))
    gals.define('MassLoading', lambda: read_hdf(rank_files, Snapshot, 'MassLoading'))
    gals.define('Cooling', lambda: read_hdf(rank_files, Snapshot, 'Cooling'))
    gals.define('Regime', lambda: read_hdf(rank_files, Snapshot, 'Regime'))
    gals.define('MdotCool', lambda: read_hdf(rank_files, Snapshot, 'mdot_cool'))
    gals.define('MdotStream', lambda: read_hdf(rank_files, Snapshot, 'mdot_stream'))

    w = np.where(gals.StellarMass > 1.0e10)[0]
    print('Number of galaxies read:', gcount(gals.StellarMass))
    print('Galaxies more massive than 10^10 h-1 Msun:', gcount(w), '\n')

    gals.define('Tvir', lambda: 35.9 * (gals.Vvir)**2)  # in Kelvin
    Tmax = 2.5e5  # K, corresponds to Vvir ~52.7 km/s

    gals.define('Concentration', lambda: read_hdf(rank_files, Snapshot, 'Concentration'))


# --------------------------------------------------------

    def thin(w, n):
        """
        Of the galaxies w (this rank's indices), those to draw so that about n are drawn over
        every rank: chosen by a hash of their GalaxyIndex, so the same galaxies however the run
        is split over files and ranks. Every rank must call it (it counts over all of them).
        """
        w = np.asarray(w)
        return w[pick(gals.GalaxyIndex[w], n)]

    def _plot_01():
        gals.clear(globals())
        print('Plotting the stellar mass function, divided by sSFR')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        binwidth = 0.1  # mass function histogram bin width

        # Load GAMA morphological SMF data
        # Columns: log_M, E_HE, E_HE_err, cBD, cBD_err, dBD, dBD_err, D, D_err
        gama = np.genfromtxt(os.path.join(DataDir, 'smf', 'gama_smf_morph.ecsv'), comments='#', skip_header=1)
        gama_mass = gama[:, 0]
        gama_E_HE = gama[:, 1]
        gama_E_HE_err = gama[:, 2]
        gama_D = gama[:, 7]
        gama_D_err = gama[:, 8]

        # Load Baldry et al. blue/red SMF data
        # Columns: SF_mass, SF_phi, Q_mass, Q_phi (all in log)
        baldry = np.genfromtxt(os.path.join(DataDir, 'morphology', 'baldry_blue_red.csv'), delimiter=',', skip_header=2)
        baldry_sf_mass = baldry[:, 0]
        baldry_sf_phi = baldry[:, 1]
        baldry_q_mass = baldry[:, 2]
        baldry_q_phi = baldry[:, 3]

        # calculate all
        w = np.where(gals.StellarMass > 0.0)[0]
        mass = np.log10(gals.StellarMass[w])
        sSFR = np.log10( (gals.SfrDisk[w] + gals.SfrBulge[w]) / gals.StellarMass[w] )

        # Bin parameters for original model
        mi = np.floor(gmin(mass)) - 2
        ma = np.floor(gmax(mass)) + 2
        NB = int((ma - mi) / binwidth)
        (counts, binedges) = ghistogram(mass, range=(mi, ma), bins=NB)
        xaxeshisto = binedges[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins

        # additionally calculate red for original model
        w = np.where(sSFR < sSFRcut)[0]
        massRED = mass[w]
        (countsRED, binedges) = ghistogram(massRED, range=(mi, ma), bins=NB)

        # additionally calculate blue for original model
        w = np.where(sSFR > sSFRcut)[0]
        massBLU = mass[w]
        (countsBLU, binedges) = ghistogram(massBLU, range=(mi, ma), bins=NB)


        # Overplot the model histograms (in log10 space)
        # plt.plot(xaxeshisto, np.log10(counts / volume / binwidth), 'k-', label='SAGE26')
        plt.plot(xaxeshisto, np.log10(counts / volume / binwidth), color='k', lw=4, label='SAGE26 Total')
        plt.plot(xaxeshisto, np.log10(countsRED / volume / binwidth), color='firebrick', lw=4, label='SAGE26 Quiescent')
        plt.plot(xaxeshisto, np.log10(countsBLU / volume / binwidth), color='dodgerblue', lw=4, label='SAGE26 Star Forming')


        # Create shaded regions from observations (GAMA + Baldry combined)
        from scipy import interpolate

        # Common mass grid for interpolation
        mass_grid = np.linspace(8, 12, 100)

        # Star-forming: combine GAMA D and Baldry SF
        valid_D = ~np.isnan(gama_D)
        gama_sf_interp = interpolate.interp1d(gama_mass[valid_D], gama_D[valid_D],
                                               bounds_error=False, fill_value=np.nan)
        baldry_sf_interp = interpolate.interp1d(baldry_sf_mass, baldry_sf_phi,
                                                 bounds_error=False, fill_value=np.nan)
        sf_gama = gama_sf_interp(mass_grid)
        sf_baldry = baldry_sf_interp(mass_grid)
        sf_lower = np.nanmin([sf_gama, sf_baldry], axis=0)
        sf_upper = np.nanmax([sf_gama, sf_baldry], axis=0)

        # Quiescent: combine GAMA E+HE and Baldry Q
        valid_E = ~np.isnan(gama_E_HE)
        gama_q_interp = interpolate.interp1d(gama_mass[valid_E], gama_E_HE[valid_E],
                                              bounds_error=False, fill_value=np.nan)
        baldry_q_interp = interpolate.interp1d(baldry_q_mass, baldry_q_phi,
                                                bounds_error=False, fill_value=np.nan)
        q_gama = gama_q_interp(mass_grid)
        q_baldry = baldry_q_interp(mass_grid)
        q_lower = np.nanmin([q_gama, q_baldry], axis=0)
        q_upper = np.nanmax([q_gama, q_baldry], axis=0)

        # Plot shaded regions
        plt.fill_between(mass_grid, sf_lower, sf_upper, color='dodgerblue', alpha=0.3, edgecolor='none', label='Observations SF')
        plt.fill_between(mass_grid, q_lower, q_upper, color='firebrick', alpha=0.3, edgecolor='none', label='Observations Q')

        plt.axis([8, 12, -6, -1])
        ax.xaxis.set_major_locator(plt.MultipleLocator(1))
        ax.yaxis.set_major_locator(plt.MultipleLocator(1))

        plt.ylabel(r'$\log_{10}\ \phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$')
        plt.xlabel(r'$\log_{10} M_{\mathrm{*}}\ (M_{\odot})$')

        leg = plt.legend(loc='lower left', numpoints=1, labelspacing=0.1)
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()

        outputFile = OutputDir + 'StellarMassFunction' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved to', outputFile, '\n')
        plt.close()

    # ---------------------------------------------------------


    def _plot_02():
        gals.clear(globals())
        print('Plotting the baryonic mass function')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        binwidth = 0.1  # mass function histogram bin width
  
        # calculate BMF
        w = np.where(gals.StellarMass + gals.ColdGas > 0.0)[0]
        mass = np.log10( (gals.StellarMass[w] + gals.ColdGas[w]) )

        mi = np.floor(gmin(mass)) - 2
        ma = np.floor(gmax(mass)) + 2
        NB = int((ma - mi) / binwidth)
        (counts, binedges) = ghistogram(mass, range=(mi, ma), bins=NB)
        xaxeshisto = binedges[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins

        centrals = np.where(gals.Type[w] == 0)[0]
        satellites = np.where(gals.Type[w] >= 1)[0]

        centrals_mass = mass[centrals]
        satellites_mass = mass[satellites]

        mi = np.floor(gmin(centrals_mass)) - 2
        ma = np.floor(gmax(centrals_mass)) + 2
        NB = int((ma - mi) / binwidth)
        (counts_centrals, binedges_centrals) = ghistogram(centrals_mass, range=(mi, ma), bins=NB)
        xaxeshisto_centrals = binedges_centrals[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins

        if gcount(satellites_mass) > 0:
            mi = np.floor(gmin(satellites_mass)) - 2
            ma = np.floor(gmax(satellites_mass)) + 2
            NB = int((ma - mi) / binwidth)
            (counts_satellites, binedges_satellites) = ghistogram(satellites_mass, range=(mi, ma), bins=NB)
            xaxeshisto_satellites = binedges_satellites[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins
        else:
            counts_satellites = np.array([])
            xaxeshisto_satellites = np.array([])

        # Bell et al. 2003 BMF (h=1.0 converted to h=0.73)
        M = np.arange(7.0, 13.0, 0.01)
        Mstar = np.log10(5.3*1.0e10 /Hubble_h/Hubble_h)
        alpha = -1.21
        phistar = 0.0108 *Hubble_h*Hubble_h*Hubble_h
        xval = 10.0 ** (M-Mstar)
        yval = np.log(10.) * phistar * xval ** (alpha+1) * np.exp(-xval)
    
        if(whichimf == 0):
            # converted diet Salpeter IMF to Salpeter IMF
            plt.plot(np.log10(10.0**M /0.7), yval, 'b-', lw=2.0, label='Bell et al. 2003')  # Plot the SMF
        elif(whichimf == 1):
            # converted diet Salpeter IMF to Salpeter IMF, then to Chabrier IMF
            plt.plot(np.log10(10.0**M /0.7 /1.8), yval, 'g--', lw=1.5, label='Bell et al. 2003')  # Plot the SMF

        # Overplot the model histograms
        plt.plot(xaxeshisto, counts / volume / binwidth, 'k-', label='Model')
        plt.plot(xaxeshisto_centrals, counts_centrals / volume / binwidth, 'b:', lw=2, label='Model - Centrals')
        if len(counts_satellites) > 0:
            plt.plot(xaxeshisto_satellites, counts_satellites / volume / binwidth, 'g--', lw=1.5, label='Model - Satellites')

        plt.yscale('log')
        plt.axis([8.0, 12.2, 1.0e-6, 1.0e-1])
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

        plt.ylabel(r'$\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$')  # Set the y...
        plt.xlabel(r'$\log_{10}\ M_{\mathrm{bar}}\ (M_{\odot})$')  # and the x-axis labels

        leg = plt.legend(loc='lower left', numpoints=1, labelspacing=0.1)
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')
    
        plt.tight_layout()

        outputFile = OutputDir + 'BaryonicMassFunction' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # ---------------------------------------------------------


    def _plot_03():
        gals.clear(globals())
        print('Plotting the cold gas mass function')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        binwidth = 0.1  # mass function histogram bin width

        # calculate all
        # (each field is dropped once used, so they are not all held at once)
        w = np.where((gals.ColdGas > 0.0) & (gals.Type==0))[0]
        del gals.Type
        mass = np.log10(gals.ColdGas[w])
        del gals.ColdGas
        H2mass = np.log10(gals.H2gas[w])
        del gals.H2gas
        H1mass = np.log10(gals.H1gas[w])  # Now read directly from model output
        del gals.H1gas
        sSFR = (gals.SfrDisk[w] + gals.SfrBulge[w]) / gals.StellarMass[w]
        del gals.SfrDisk, gals.SfrBulge, gals.StellarMass

        mi = np.floor(gmin(mass)) - 2
        ma = np.floor(gmax(mass)) + 2
        NB = int((ma - mi) / binwidth)

        (counts, binedges) = ghistogram(mass, range=(mi, ma), bins=NB)
        xaxeshisto = binedges[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins

        (counts_h2, binedges_h2) = ghistogram(H2mass, range=(mi, ma), bins=NB)
        xaxeshisto_h2 = binedges_h2[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins

        (counts_h1, binedges_h1) = ghistogram(H1mass, range=(mi, ma), bins=NB)
        xaxeshisto_h1 = binedges_h1[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins

        # Baldry+ 2008 modified data used for the MCMC fitting
        Zwaan = np.array([[6.933,   -0.333],
            [7.057,   -0.490],
            [7.209,   -0.698],
            [7.365,   -0.667],
            [7.528,   -0.823],
            [7.647,   -0.958],
            [7.809,   -0.917],
            [7.971,   -0.948],
            [8.112,   -0.927],
            [8.263,   -0.917],
            [8.404,   -1.062],
            [8.566,   -1.177],
            [8.707,   -1.177],
            [8.853,   -1.312],
            [9.010,   -1.344],
            [9.161,   -1.448],
            [9.302,   -1.604],
            [9.448,   -1.792],
            [9.599,   -2.021],
            [9.740,   -2.406],
            [9.897,   -2.615],
            [10.053,  -3.031],
            [10.178,  -3.677],
            [10.335,  -4.448],
            [10.492,  -5.083]        ], dtype=np.float32)
    
        ObrRaw = np.array([
            [7.300,   -1.104],
            [7.576,   -1.302],
            [7.847,   -1.250],
            [8.133,   -1.240],
            [8.409,   -1.344],
            [8.691,   -1.479],
            [8.956,   -1.792],
            [9.231,   -2.271],
            [9.507,   -3.198],
            [9.788,   -5.062 ]        ], dtype=np.float32)
        ObrCold = np.array([
            [8.009,   -1.042],
            [8.215,   -1.156],
            [8.409,   -0.990],
            [8.604,   -1.156],
            [8.799,   -1.208],
            [9.020,   -1.333],
            [9.194,   -1.385],
            [9.404,   -1.552],
            [9.599,   -1.677],
            [9.788,   -1.812],
            [9.999,   -2.312],
            [10.172,  -2.656],
            [10.362,  -3.500],
            [10.551,  -3.635],
            [10.740,  -5.010]        ], dtype=np.float32)
    
        ObrCold_xval = np.log10(10**(ObrCold[:, 0])  /Hubble_h/Hubble_h)
        ObrCold_yval = (10**(ObrCold[:, 1]) * Hubble_h*Hubble_h*Hubble_h)
        Zwaan_xval = np.log10(10**(Zwaan[:, 0]) /Hubble_h/Hubble_h)
        Zwaan_yval = (10**(Zwaan[:, 1]) * Hubble_h*Hubble_h*Hubble_h)
        ObrRaw_xval = np.log10(10**(ObrRaw[:, 0])  /Hubble_h/Hubble_h)
        ObrRaw_yval = (10**(ObrRaw[:, 1]) * Hubble_h*Hubble_h*Hubble_h)

        plt.plot(ObrCold_xval, ObrCold_yval, color='k', lw = 7, alpha=0.25, label='Obr. & Raw. 2009 (Cold Gas)')
        plt.plot(Zwaan_xval, Zwaan_yval, color='cyan', lw = 7, alpha=0.25, label='Zwaan et al. 2005 (HI)')
        plt.plot(ObrRaw_xval, ObrRaw_yval, color='magenta', lw = 7, alpha=0.25, label='Obr. & Raw. 2009 (H2)')

        plt.plot(xaxeshisto_h2, counts_h2 / volume / binwidth, 'magenta', linestyle='-', label='Model - H2 Gas')
        plt.plot(xaxeshisto_h1, counts_h1 / volume / binwidth, 'cyan', linestyle='-', label='Model - HI Gas')
    
        # Overplot the model histograms
        plt.plot(xaxeshisto, counts / volume / binwidth, 'k-', label='Model - Cold Gas')

        plt.yscale('log')
        plt.axis([8.0, 11.5, 1.0e-6, 1.0e-1])
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

        plt.ylabel(r'$\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{X}}\ (M_{\odot})$')  # and the x-axis labels

        leg = plt.legend(loc='lower left', numpoints=1, labelspacing=0.1)
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()

        outputFile = OutputDir + 'GasMassFunction' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # ---------------------------------------------------------


    def _plot_04():
        gals.clear(globals())
        print('Plotting the baryonic TF relationship')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        w = np.where((gals.Type == 0) & (gals.StellarMass + gals.ColdGas > 0.0) & 
          (gals.BulgeMass / gals.StellarMass > 0.1) & (gals.BulgeMass / gals.StellarMass < 0.5))[0]
        w = thin(w, dilute)

        mass = np.log10( (gals.StellarMass[w] + gals.ColdGas[w]) )
        vel = np.log10(gals.Vmax[w])
                
        plt.scatter(*gather(vel, mass), marker='x', s=1, c='k', alpha=0.9, label='Model Sb/c galaxies')
            
        # overplot Stark, McGaugh & Swatters 2009 (assumes h=0.75? ... what IMF?)
        w = np.arange(0.5, 10.0, 0.5)
        TF = 3.94*w + 1.79
        TF_upper = TF + 0.26
        TF_lower = TF - 0.26

        # plt.plot(w, TF, 'b-', alpha=0.5, label='Stark, McGaugh & Swatters 2009')
        plt.fill_between(w, TF_lower, TF_upper, color='blue', alpha=0.2)

        
        plt.ylabel(r'$\log_{10}\ M_{\mathrm{bar}}\ (M_{\odot})$')  # Set the y...
        plt.xlabel(r'$\log_{10}V_{max}\ (km/s)$')  # and the x-axis labels
        
        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
        
        plt.axis([1.4, 2.9, 7.5, 12.0])
        
        leg = plt.legend(loc='lower right')
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()
        
        outputFile = OutputDir + 'BaryonicTullyFisher' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # ---------------------------------------------------------


    def _plot_05():
        gals.clear(globals())
        print('Plotting the specific sSFR')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        w = np.where(gals.StellarMass > 0.01)[0]
        w = thin(w, dilute)
        mass = np.log10(gals.StellarMass[w])
        sSFR = np.log10( (gals.SfrDisk[w] + gals.SfrBulge[w]) / gals.StellarMass[w] )
        plt.scatter(*gather(mass, sSFR), marker='x', s=1, c='k', alpha=0.9, label='Model galaxies')

        # overplot dividing line between SF and passive
        w = np.arange(7.0, 13.0, 1.0)
        plt.plot(w, w/w*sSFRcut, 'b:', lw=2.0)

        plt.ylabel(r'$\log_{10}\ s\mathrm{SFR}\ (\mathrm{yr^{-1}})$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.axis([8.0, 12.0, -16.0, -8.0])

        leg = plt.legend(loc='lower right')
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()

        outputFile = OutputDir + 'SpecificStarFormationRate' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved to', outputFile, '\n')
        plt.close()

    # ---------------------------------------------------------


    def _plot_06():
        gals.clear(globals())
        print('Plotting the gas fractions')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        w = np.where((gals.StellarMass + gals.ColdGas > 0.0) & 
          (gals.BulgeMass / gals.StellarMass > 0.1) & (gals.BulgeMass / gals.StellarMass < 0.5))[0]
        w = thin(w, dilute)
    
        mass = np.log10(gals.StellarMass[w])
        fraction = gals.ColdGas[w] / (gals.StellarMass[w] + gals.ColdGas[w])

        plt.scatter(*gather(mass, fraction), marker='x', s=1, c='k', alpha=0.9, label='Model Sb/c galaxies')
        
        plt.ylabel(r'$\mathrm{Cold\ Mass\ /\ (Cold+Stellar\ Mass)}$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels
        
        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
        
        plt.axis([8.0, 12.0, 0.0, 1.0])
        
        leg = plt.legend(loc='upper right')
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()
        
        outputFile = OutputDir + 'GasFraction' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_07():
        gals.clear(globals())
        print('Plotting the metallicities')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        w = np.where((gals.Type == 0) & (gals.ColdGas / (gals.StellarMass + gals.ColdGas) > 0.1) & (gals.StellarMass > mass_cut(1.0e8)))[0]
        w = thin(w, dilute)
    
        mass = np.log10(gals.StellarMass[w])
        Z = np.log10((gals.MetalsColdGas[w]) / gals.ColdGas[w] / 0.02) + 9.0  # Convert to 12 + log(O/H) scale, assuming solar metallicity of 0.02 and that all metals are oxygen (for simplicity)    
        plt.scatter(*gather(mass, Z), marker='x', s=1, c='gray', alpha=0.9, label='Model galaxies')

        # Tremonti et al. 2004 - the primary observational reference
        try:
            tremonti_data = np.loadtxt(os.path.join(DataDir, 'metallicity', 'Tremonti04.dat'))
            tremonti_mass = tremonti_data[:, 0]
            tremonti_Z = tremonti_data[:, 1]
            tremonti_Z_err_low = tremonti_data[:, 2]
            tremonti_Z_err_high = tremonti_data[:, 3]
            # Tremonti+04 masses are Kroupa, per the file header.
            tremonti_mass_corrected = tremonti_mass + imf_shift('kroupa')
            # Plot main line
            ax.plot(tremonti_mass_corrected, tremonti_Z, '-', color='red', linewidth=1.5, alpha=0.7, label='Tremonti+04')
            # Plot error shading
            ax.fill_between(tremonti_mass_corrected, tremonti_Z_err_low, tremonti_Z_err_high, color='firebrick', alpha=0.2, zorder=5)
        except Exception as e:
            print(f"Warning: Could not load Tremonti04.dat: {e}. Using fallback polynomial fit.")
            w_obs = np.arange(7.0, 13.0, 0.1)
            Zobs = -1.492 + 1.847*w_obs - 0.08026*w_obs*w_obs
            ax.plot(w_obs + imf_shift('kroupa'), Zobs, 'o-', linewidth=3,
                    label='Tremonti et al. 2004 (poly fit)')
    
        # Curti et al. 2020
        try:
            curti_data = np.loadtxt(os.path.join(DataDir, 'metallicity', 'Curti2020.dat'))
            # Kroupa: Curti+20 takes its masses from the MPA-JHU catalogue, as
            # Tremonti+04 and Andrews & Martini+13 do. Previously left unshifted while
            # its Kroupa peers were moved.
            curti_mass = curti_data[:, 0] + imf_shift('kroupa')
            curti_Z = curti_data[:, 1]
            curti_Z_low = curti_data[:, 2]
            curti_Z_high = curti_data[:, 3]
            # Plot main line
            ax.plot(curti_mass, curti_Z, linestyle='-', color='blue', linewidth=2, label='Curti+20')
            # Plot error shading
            ax.fill_between(curti_mass, curti_Z_low, curti_Z_high, color='darkblue', alpha=0.2, zorder=5)
        except Exception as e:
            print(f"Warning: Could not load Curti2020.dat: {e}")
    
        # Andrews & Martini 2013
        try:
            andrews_data = np.loadtxt(os.path.join(DataDir, 'metallicity', 'MMAdrews13.dat'))
            andrews_mass = andrews_data[:, 0]
            andrews_Z = andrews_data[:, 1]
            # Kroupa, per the file header.
            andrews_mass_corrected = andrews_mass + imf_shift('kroupa')
            ax.scatter(andrews_mass_corrected, andrews_Z, marker='s', s=30, color='green', edgecolors='darkgreen', linewidth=0.5, alpha=0.8, label='Andrews & Martini 2013')
        except Exception as e:
            print(f"Warning: Could not load MMAdrews13.dat: {e}")
    
        # Kewley & Ellison 2008 - T04 calibration (most commonly used)
        try:
            kewley_data = np.loadtxt(os.path.join(DataDir, 'metallicity', 'MMR-Kewley08.dat'))
            t04_start = 59
            t04_end = 74
            kewley_mass_t04 = kewley_data[t04_start:t04_end, 0]
            kewley_Z_t04 = kewley_data[t04_start:t04_end, 1]
            # Kroupa, per the file header.
            kewley_mass_corrected = kewley_mass_t04 + imf_shift('kroupa')
            ax.scatter(kewley_mass_corrected, kewley_Z_t04, marker='D', s=40, color='yellow', edgecolors='goldenrod', linewidth=0.8, alpha=0.8, label='Kewley & Ellison 2008')
        except Exception as e:
            print(f"Warning: Could not load MMR-Kewley08.dat: {e}")
    
        # Gallazzi et al. 2005 - Stellar metallicity (note: this is different from gas metallicity)
        try:
            gallazzi_data = np.loadtxt(os.path.join(DataDir, 'metallicity', 'MSZR-Gallazzi05.dat'))
            gallazzi_mass = gallazzi_data[7:, 0]
            gallazzi_Z_stellar = gallazzi_data[7:, 1]
            gallazzi_Z_gas_approx = gallazzi_Z_stellar + 8.69
            # Chabrier, per the file header.
            gallazzi_mass_corrected = gallazzi_mass + imf_shift('chabrier')
            ax.scatter(gallazzi_mass_corrected, gallazzi_Z_gas_approx, marker='P', s=100, color='k', edgecolors='gray', linewidth=0.5, alpha=0.8, label='Gallazzi+05')
        except Exception as e:
            print(f"Warning: Could not load MSZR-Gallazzi05.dat: {e}")
        
        plt.ylabel(r'$12\ +\ \log_{10}(\mathrm{O/H})$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{*}}\ (M_{\odot})$')  # and the x-axis labels
        
        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(1))
        
        plt.axis([8.0, 12.0, 8.0, 9.5])
        
        leg = plt.legend(loc='lower right')
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()
        
        outputFile = OutputDir + 'Metallicity' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_08():
        gals.clear(globals())
        print('Plotting the black hole-bulge relationship')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        w = np.where((gals.BulgeMass > mass_cut(1.0e8)) & (gals.BlackHoleMass > mass_cut(1.0e6)))[0]
        w = thin(w, dilute)

        bh = np.log10(gals.BlackHoleMass[w])
        bulge = np.log10(gals.BulgeMass[w])
                
        plt.scatter(*gather(bulge, bh), marker='x', s=1, c='k', alpha=0.9, label='Model galaxies', zorder=10)
            
        # overplot Haring & Rix 2004
        w = 10. ** np.arange(20)
        BHdata = 10. ** (8.2 + 1.12 * np.log10(w / 1.0e11))
        plt.plot(np.log10(w), np.log10(BHdata), 'b-', label=r"Haring \& Rix 2004")

        # Observational points
        M_BH_obs = (0.7/Hubble_h)**2*1e8*np.array([39, 11, 0.45, 25, 24, 0.044, 1.4, 0.73, 9.0, 58, 0.10, 8.3, 0.39, 0.42, 0.084, 0.66, 0.73, 15, 4.7, 0.083, 0.14, 0.15, 0.4, 0.12, 1.7, 0.024, 8.8, 0.14, 2.0, 0.073, 0.77, 4.0, 0.17, 0.34, 2.4, 0.058, 3.1, 1.3, 2.0, 97, 8.1, 1.8, 0.65, 0.39, 5.0, 3.3, 4.5, 0.075, 0.68, 1.2, 0.13, 4.7, 0.59, 6.4, 0.79, 3.9, 47, 1.8, 0.06, 0.016, 210, 0.014, 7.4, 1.6, 6.8, 2.6, 11, 37, 5.9, 0.31, 0.10, 3.7, 0.55, 13, 0.11])
        M_BH_hi = (0.7/Hubble_h)**2*1e8*np.array([4, 2, 0.17, 7, 10, 0.044, 0.9, 0.0, 0.9, 3.5, 0.10, 2.7, 0.26, 0.04, 0.003, 0.03, 0.69, 2, 0.6, 0.004, 0.02, 0.09, 0.04, 0.005, 0.2, 0.024, 10, 0.1, 0.5, 0.015, 0.04, 1.0, 0.01, 0.02, 0.3, 0.008, 1.4, 0.5, 1.1, 30, 2.0, 0.6, 0.07, 0.01, 1.0, 0.9, 2.3, 0.002, 0.13, 0.4, 0.08, 0.5, 0.03, 0.4, 0.38, 0.4, 10, 0.2, 0.014, 0.004, 160, 0.014, 4.7, 0.3, 0.7, 0.4, 1, 18, 2.0, 0.004, 0.001, 2.6, 0.26, 5, 0.005])
        M_BH_lo = (0.7/Hubble_h)**2*1e8*np.array([5, 2, 0.10, 7, 10, 0.022, 0.3, 0.0, 0.8, 3.5, 0.05, 1.3, 0.09, 0.04, 0.003, 0.03, 0.35, 2, 0.6, 0.004, 0.13, 0.1, 0.05, 0.005, 0.2, 0.012, 2.7, 0.06, 0.5, 0.015, 0.06, 1.0, 0.02, 0.02, 0.3, 0.008, 0.6, 0.5, 0.6, 26, 1.9, 0.3, 0.07, 0.01, 1.0, 2.5, 1.5, 0.002, 0.13, 0.9, 0.08, 0.5, 0.09, 0.4, 0.33, 0.4, 10, 0.1, 0.014, 0.004, 160, 0.007, 3.0, 0.4, 0.7, 1.5, 1, 11, 2.0, 0.004, 0.001, 1.5, 0.19, 4, 0.005])
        M_sph_obs = (0.7/Hubble_h)**2*1e10*np.array([69, 37, 1.4, 55, 27, 2.4, 0.46, 1.0, 19, 23, 0.61, 4.6, 11, 1.9, 4.5, 1.4, 0.66, 4.7, 26, 2.0, 0.39, 0.35, 0.30, 3.5, 6.7, 0.88, 1.9, 0.93, 1.24, 0.86, 2.0, 5.4, 1.2, 4.9, 2.0, 0.66, 5.1, 2.6, 3.2, 100, 1.4, 0.88, 1.3, 0.56, 29, 6.1, 0.65, 3.3, 2.0, 6.9, 1.4, 7.7, 0.9, 3.9, 1.8, 8.4, 27, 6.0, 0.43, 1.0, 122, 0.30, 29, 11, 20, 2.8, 24, 78, 96, 3.6, 2.6, 55, 1.4, 64, 1.2])
        M_sph_hi = (0.7/Hubble_h)**2*1e10*np.array([59, 32, 2.0, 80, 23, 3.5, 0.68, 1.5, 16, 19, 0.89, 6.6, 9, 2.7, 6.6, 2.1, 0.91, 6.9, 22, 2.9, 0.57, 0.52, 0.45, 5.1, 5.7, 1.28, 2.7, 1.37, 1.8, 1.26, 1.7, 4.7, 1.7, 7.1, 2.9, 0.97, 7.4, 3.8, 2.7, 86, 2.1, 1.30, 1.9, 0.82, 25, 5.2, 0.96, 4.9, 3.0, 5.9, 1.2, 6.6, 1.3, 5.7, 2.7, 7.2, 23, 5.2, 0.64, 1.5, 105, 0.45, 25, 10, 17, 2.4, 20, 67, 83, 5.2, 3.8, 48, 2.0, 55, 1.8])
        M_sph_lo = (0.7/Hubble_h)**2*1e10*np.array([32, 17, 0.8, 33, 12, 1.4, 0.28, 0.6, 9, 10, 0.39, 2.7, 5, 1.1, 2.7, 0.8, 0.40, 2.8, 12, 1.2, 0.23, 0.21, 0.18, 2.1, 3.1, 0.52, 1.1, 0.56, 0.7, 0.51, 0.9, 2.5, 0.7, 2.9, 1.2, 0.40, 3.0, 1.5, 1.5, 46, 0.9, 0.53, 0.8, 0.34, 13, 2.8, 0.39, 2.0, 1.2, 3.2, 0.6, 3.6, 0.5, 2.3, 1.1, 3.9, 12, 2.8, 0.26, 0.6, 57, 0.18, 13, 5, 9, 1.3, 11, 36, 44, 2.1, 1.5, 26, 0.8, 30, 0.7])
        core = np.array([1,1,0,1,1,0,0,0,1,1,0,1,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,1,1,0,0,0,1,1,0,0,0,0,0,1,0,1,0,0,1,0,0,0,1,0,1,0,1,0,1,1,1,0,0,1,0,1,0])
        yerr2, yerr1 = np.log10((M_BH_obs+M_BH_hi)/M_BH_obs), -np.log10((M_BH_obs-M_BH_lo)/M_BH_obs)
        xerr2, xerr1 = np.log10((M_sph_obs+M_sph_hi)/M_sph_obs), -np.log10((M_sph_obs-M_sph_lo)/M_sph_obs)
        plt.errorbar(np.log10(M_sph_obs[core==0]), np.log10(M_BH_obs[core==0]), yerr=[yerr1[core==0],yerr2[core==0]], xerr=[xerr1[core==0],xerr2[core==0]], color='orange', alpha=0.6, label=r'S13 core', ls='none', lw=2, ms=0)
        plt.errorbar(np.log10(M_sph_obs[core==1]), np.log10(M_BH_obs[core==1]), yerr=[yerr1[core==1],yerr2[core==1]], xerr=[xerr1[core==1],xerr2[core==1]], color='c', alpha=0.6, label=r'S13 Sersic', ls='none', lw=2, ms=0)
    
        plt.ylabel(r'$\log\ M_{\mathrm{BH}}\ (M_{\odot})$')  # Set the y...
        plt.xlabel(r'$\log\ M_{\mathrm{bulge}}\ (M_{\odot})$')  # and the x-axis labels

        # how many black holes are there in this plot?
        print(f"Number of model black holes plotted: {gcount(gals.BlackHoleMass)}")

        # black holes greater than 0 
        w_bh = np.where(gals.BlackHoleMass > 0)[0]
        print(f"Number of model black holes with mass > 0: {gcount(w_bh)}")
        
        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
        
        plt.axis([8.0, 12.0, 6.0, 10.0])
        
        leg = plt.legend(loc='upper left')
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()
        
        outputFile = OutputDir + 'BlackHoleBulgeRelationship' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_09():
        gals.clear(globals())
        print('Plotting the quiescent fraction vs stellar mass')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure
    
        groupscale = 12.5
    
        w = np.where(gals.StellarMass > 0.0)[0]
        stars = np.log10(gals.StellarMass[w])
        halo = np.log10(gals.CentralMvir[w])
        galtype = gals.Type[w]
        sSFR = (gals.SfrDisk[w] + gals.SfrBulge[w]) / gals.StellarMass[w]

        MinRange = mass_bins_from(9.5)
        MaxRange = 12.5
        Interval = 0.1
        Nbins = int((MaxRange-MinRange)/Interval)
        Range = np.arange(MinRange, MaxRange, Interval)
    
        Mass = []
        Fraction = []
        CentralFraction = []
        SatelliteFraction = []
        SatelliteFractionLo = []
        SatelliteFractionHi = []

        for i in range(Nbins-1):
        
            w = np.where((stars >= Range[i]) & (stars < Range[i+1]))[0]
            if gcount(w) > 0:
                wQ = np.where((stars >= Range[i]) & (stars < Range[i+1]) & (sSFR < 10.0**sSFRcut))[0]
                Fraction.append(1.0*gcount(wQ) / gcount(w))
            else:
                Fraction.append(0.0)
        
            w = np.where((galtype == 0) & (stars >= Range[i]) & (stars < Range[i+1]))[0]
            if gcount(w) > 0:
                wQ = np.where((galtype == 0) & (stars >= Range[i]) & (stars < Range[i+1]) & (sSFR < 10.0**sSFRcut))[0]
                CentralFraction.append(1.0*gcount(wQ) / gcount(w))
            else:
                CentralFraction.append(0.0)
        
            w = np.where((galtype == 1) & (stars >= Range[i]) & (stars < Range[i+1]))[0]
            if gcount(w) > 0:
                wQ = np.where((galtype == 1) & (stars >= Range[i]) & (stars < Range[i+1]) & (sSFR < 10.0**sSFRcut))[0]
                SatelliteFraction.append(1.0*gcount(wQ) / gcount(w))
                wQ = np.where((galtype == 1) & (stars >= Range[i]) & (stars < Range[i+1]) & (sSFR < 10.0**sSFRcut) & (halo < groupscale))[0]
                SatelliteFractionLo.append(1.0*gcount(wQ) / gcount(w))
                wQ = np.where((galtype == 1) & (stars >= Range[i]) & (stars < Range[i+1]) & (sSFR < 10.0**sSFRcut) & (halo > groupscale))[0]
                SatelliteFractionHi.append(1.0*gcount(wQ) / gcount(w))                
            else:
                SatelliteFraction.append(0.0)
                SatelliteFractionLo.append(0.0)
                SatelliteFractionHi.append(0.0)
            
            Mass.append((Range[i] + Range[i+1]) / 2.0)                
    
        Mass = np.array(Mass)
        Fraction = np.array(Fraction)
        CentralFraction = np.array(CentralFraction)
        SatelliteFraction = np.array(SatelliteFraction)
        SatelliteFractionLo = np.array(SatelliteFractionLo)
        SatelliteFractionHi = np.array(SatelliteFractionHi)
    
        w = np.where(Fraction > 0)[0]
        plt.plot(Mass[w], Fraction[w], label='All')

        w = np.where(CentralFraction > 0)[0]
        plt.plot(Mass[w], CentralFraction[w], color='Blue', label='Centrals')

        w = np.where(SatelliteFraction > 0)[0]
        plt.plot(Mass[w], SatelliteFraction[w], color='Red', label='Satellites')

        w = np.where(SatelliteFractionLo > 0)[0]
        plt.plot(Mass[w], SatelliteFractionLo[w], 'r--', label='Satellites-Lo')

        w = np.where(SatelliteFractionHi > 0)[0]
        plt.plot(Mass[w], SatelliteFractionHi[w], 'r-.', label='Satellites-Hi')
    
        plt.xlabel(r'$\log_{10} M_{\mathrm{stellar}}\ (M_{\odot})$')  # Set the x-axis label
        plt.ylabel(r'$\mathrm{Quescient\ Fraction}$')  # Set the y-axis label
    
        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
    
        plt.axis([9.5, 12.5, 0.0, 1.05])
    
        leg = plt.legend(loc='lower right')
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()
    
        outputFile = OutputDir + 'QuiescentFraction' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_10():
        gals.clear(globals())
        print('Plotting the mass fraction of galaxies')

        w = np.where(gals.StellarMass > 0.0)[0]
        fBulge = gals.BulgeMass[w] / gals.StellarMass[w]
        fDisk = 1.0 - fBulge
        mass = np.log10(gals.StellarMass[w])
        sSFR = np.log10((gals.SfrDisk[w] + gals.SfrBulge[w]) / gals.StellarMass[w])
    
        binwidth = 0.5
        shift = binwidth/2.0
        mass_range = np.arange(mass_bins_from(8.5)-shift, 12.5+shift, binwidth)
        bins = len(mass_range)
    
        fBulge_ave = np.zeros(bins)
        fBulge_var = np.zeros(bins)
        fDisk_ave = np.zeros(bins)
        fDisk_var = np.zeros(bins)
    
        for i in range(bins-1):
            w = np.where( (mass >= mass_range[i]) & (mass < mass_range[i+1]))[0]
            if(gcount(w) > 0):
                fBulge_ave[i] = gmean(fBulge[w])
                fBulge_var[i] = gstd(fBulge[w])**2
                fDisk_ave[i] = gmean(fDisk[w])
                fDisk_var[i] = gstd(fDisk[w])**2
    
        w = np.where(fBulge_ave > 0.0)[0]
        plt.plot(mass_range[w]+shift, fBulge_ave[w], 'r-', label='bulge')
        plt.fill_between(mass_range[w]+shift, 
            fBulge_ave[w]+fBulge_var[w], 
            fBulge_ave[w]-fBulge_var[w], 
            facecolor='red', alpha=0.25)
    
        w = np.where(fDisk_ave > 0.0)[0]
        plt.plot(mass_range[w]+shift, fDisk_ave[w], 'k-', label='disk stars')
        plt.fill_between(mass_range[w]+shift, 
            fDisk_ave[w]+fDisk_var[w], 
            fDisk_ave[w]-fDisk_var[w], 
            facecolor='k', alpha=0.25)
    
        plt.axis([8.5-shift, mass_range[bins-1], 0.0, 1.05])    # (lowered with resolution as the figure is saved)

        plt.ylabel(r'$\mathrm{Stellar\ Mass\ Fraction}$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        leg = plt.legend(loc='upper right', numpoints=1, labelspacing=0.1)
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
                t.set_fontsize('medium')

        plt.tight_layout()
    
        outputFile = OutputDir + 'BulgeMassFraction' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_11():
        gals.clear(globals())
        print('Plotting the bulge-to-total ratio')

        plt.figure()  # New figure

        w = np.where((gals.StellarMass > 0.0) & (gals.BulgeMass > 0.0))[0]
        mass = np.log10(gals.StellarMass[w])
        BtoT = gals.BulgeMass[w] / gals.StellarMass[w]
        BtoT_merger = gals.MergerBulgeMass[w] / gals.StellarMass[w]
        BtoT_instab = gals.InstabilityBulgeMass[w] / gals.StellarMass[w]

        binwidth = 0.25
        bin_edges = np.arange(mass_bins_from(8.5), 12.5 + binwidth, binwidth)
        bin_centres = bin_edges[:-1] + binwidth / 2.0
        digitized = np.digitize(mass, bin_edges)

        # Median B/T with the 16-84 percentile spread, plus the mean split into the
        # merger-driven and disc-instability-driven bulge components. The two
        # components are means rather than medians so that they add to the mean B/T.
        BtoT_med = np.full(len(bin_centres), np.nan)
        BtoT_lo = np.full(len(bin_centres), np.nan)
        BtoT_hi = np.full(len(bin_centres), np.nan)
        merger_ave = np.full(len(bin_centres), np.nan)
        instab_ave = np.full(len(bin_centres), np.nan)

        for i in range(len(bin_centres)):
            sel = digitized == i + 1
            if gcount(sel) < 5:  # too few galaxies for a meaningful percentile
                continue
            BtoT_med[i] = gmedian(BtoT[sel])
            BtoT_lo[i], BtoT_hi[i] = gpercentile(BtoT[sel], [16.0, 84.0])
            merger_ave[i] = gmean(BtoT_merger[sel])
            instab_ave[i] = gmean(BtoT_instab[sel])

        good = np.isfinite(BtoT_med)
        plt.fill_between(bin_centres[good], BtoT_lo[good], BtoT_hi[good],
            facecolor='k', alpha=0.2, label='Model 16-84th percentile')
        plt.plot(bin_centres[good], BtoT_med[good], 'k-', lw=2, label='Model median')
        plt.plot(bin_centres[good], merger_ave[good], '--', color='firebrick', lw=1.5,
            label='Mean merger-driven')
        plt.plot(bin_centres[good], instab_ave[good], '-.', color='royalblue', lw=1.5,
            label='Mean instability-driven')

        pts = np.searchsorted(w, np.sort(thin(w, max_points)))   # medians above use every galaxy
        plt.scatter(*gather(mass[pts], BtoT[pts]), color='k', s=0.5, zorder=10, alpha=0.45)  # points on top of lines

        # Moffett et al. (2016) GAMA bulge mass fractions
        moffett = read_obs_data(os.path.join(DataDir, 'morphology'), 'Moffet16.dat')
        if moffett is not None:
            obs_mass = moffett[:, 0] + imf_shift('chabrier')
            plt.errorbar(obs_mass, moffett[:, 1],
                yerr=[moffett[:, 1] - moffett[:, 2], moffett[:, 3] - moffett[:, 1]],
                fmt='o', ms=4, color='darkorange', mfc='darkorange', ecolor='darkorange',
                elinewidth=1, capsize=2, zorder=5, label='Moffett et al. (2016)')

        plt.axis([8.5, 12.5, 0.0, 1.05])
        plt.ylabel(r'$M_{\mathrm{bulge}} / M_{\mathrm{stars}}$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        leg = plt.legend(loc='upper left', numpoints=1, labelspacing=0.1)
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
                t.set_fontsize('medium')

        plt.tight_layout()

        outputFile = OutputDir + 'BulgeToTotal' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_12():
        gals.clear(globals())
        print('Plotting the average baryon fraction vs halo mass (can take time)')

        plt.figure()
        ax = plt.subplot(111)

        MinHalo, MaxHalo, Interval = mass_bins_from(11.0), 16.0, 0.1
        HaloBins = np.arange(MinHalo, MaxHalo + Interval, Interval)
        Nbins = len(HaloBins) - 1

        MeanCentralHaloMass = []
        MeanBaryonFraction = []
        MeanBaryonFractionU = []
        MeanBaryonFractionL = []
        MeanStars = []
        MeanStarsU = []
        MeanStarsL = []
        MeanCold = []
        MeanColdU = []
        MeanColdL = []
        MeanHot = []
        MeanHotU = []
        MeanHotL = []
        MeanCGM = []
        MeanCGMU = []
        MeanCGML = []
        MeanICS = []
        MeanICSU = []
        MeanICSL = []
        MeanBH = []
        MeanBHU = []
        MeanBHL = []
        MeanEjected = []
        MeanEjectedU = []
        MeanEjectedL = []

        # Centrals binned by log Mvir: for each bin with more than 10, the centrals' Mvir and
        # CentralGalaxyIndex (all that is needed of them below)
        halo_centrals = np.flatnonzero(gals.Type == 0)
        halo_central_bins = np.digitize(np.log10(gals.Mvir[halo_centrals]), HaloBins) - 1
        halo_bins = []
        for i in range(Nbins - 1):
            w1 = halo_centrals[halo_central_bins == i]
            if gcount(w1) > 10:    # over every rank (a halo's galaxies are all in one file)
                halo_bins.append([gals.Mvir[w1], gals.CentralGalaxyIndex[w1]])
        del halo_centrals, halo_central_bins, w1
        del gals.Type, gals.Mvir

        # Sum each reservoir over the galaxies of every halo (grouped by CentralGalaxyIndex), summed
        # in galaxy order as before; a central's sums are then found by its CentralGalaxyIndex.
        # (A per-galaxy dictionary and a per-halo loop took hours and many GB on the large boxes.)
        halo_order = np.argsort(gals.CentralGalaxyIndex, kind='stable')
        halo_sorted = gals.CentralGalaxyIndex[halo_order]
        del gals.CentralGalaxyIndex
        halo_starts = np.flatnonzero(np.r_[True, halo_sorted[1:] != halo_sorted[:-1]])
        halo_keys = halo_sorted[halo_starts]
        del halo_sorted
        pos_dtype = np.uint32 if len(halo_keys) < 2**32 else np.int64
        for b in halo_bins:
            b[1] = np.searchsorted(halo_keys, b[1]).astype(pos_dtype)   # each central's halo
        del halo_keys

        # One reservoir at a time, each dropped once summed and its per-halo sums dropped once
        # the bins' means and errors are taken: only one reservoir is held with the galaxy total
        # (Baryons, added up in the same order as before).
        halo_stats = {}

        def halo_fraction_stats(name, halo_sum):
            # mean, and error of the mean, of the reservoir over each central's Mvir, per bin
            halo_stats[name] = []
            for halo_mvir, halo_pos in halo_bins:
                fractions = (halo_sum[halo_pos] / halo_mvir).astype(np.float64)
                halo_stats[name].append((gmean(fractions), gstd(fractions) / np.sqrt(gcount(fractions))))

        Baryons = None
        for name in ('StellarMass', 'ColdGas', 'HotGas', 'CGMgas', 'IntraClusterStars',
                     'BlackHoleMass', 'EjectedMass'):
            values = getattr(gals, name)
            halo_sum = np.add.reduceat(values[halo_order], halo_starts)
            Baryons = values.copy() if Baryons is None else np.add(Baryons, values, out=Baryons)
            delattr(gals, name)
            del values
            halo_fraction_stats(name, halo_sum)
            del halo_sum
        halo_fraction_stats('Baryons', np.add.reduceat(Baryons[halo_order], halo_starts))
        del Baryons, halo_order, halo_starts

        for k, (halo_mvir, halo_pos) in enumerate(halo_bins):
            means = [halo_stats[name][k][0] for name in ('Baryons', 'StellarMass', 'ColdGas', 'HotGas',
                     'CGMgas', 'IntraClusterStars', 'BlackHoleMass', 'EjectedMass')]
            stds = [halo_stats[name][k][1] for name in ('Baryons', 'StellarMass', 'ColdGas', 'HotGas',
                    'CGMgas', 'IntraClusterStars', 'BlackHoleMass', 'EjectedMass')]

            CentralHaloMass = np.log10(halo_mvir)
            MeanCentralHaloMass.append(gmean(CentralHaloMass))
        
            # Append all means and bounds
            MeanBaryonFraction.append(means[0])
            MeanBaryonFractionU.append(means[0] + stds[0])
            MeanBaryonFractionL.append(means[0] - stds[0])
        
            MeanStars.append(means[1])
            MeanStarsU.append(means[1] + stds[1])
            MeanStarsL.append(means[1] - stds[1])
        
            MeanCold.append(means[2])
            MeanColdU.append(means[2] + stds[2])
            MeanColdL.append(means[2] - stds[2])
        
            MeanHot.append(means[3])
            MeanHotU.append(means[3] + stds[3])
            MeanHotL.append(means[3] - stds[3])
        
            MeanCGM.append(means[4])
            MeanCGMU.append(means[4] + stds[4])
            MeanCGML.append(means[4] - stds[4])
        
            MeanICS.append(means[5])
            MeanICSU.append(means[5] + stds[5])
            MeanICSL.append(means[5] - stds[5])
        
            MeanBH.append(means[6])
            MeanBHU.append(means[6] + stds[6])
            MeanBHL.append(means[6] - stds[6])

            MeanEjected.append(means[7])
            MeanEjectedU.append(means[7] + stds[7])
            MeanEjectedL.append(means[7] - stds[7])

        # Convert lists to arrays and ensure positive values for log scale
        del halo_stats, halo_bins
        MeanCentralHaloMass = np.array(MeanCentralHaloMass)
        MeanBaryonFraction = np.array(MeanBaryonFraction)
        MeanBaryonFractionU = np.array(MeanBaryonFractionU)
        MeanBaryonFractionL = np.maximum(np.array(MeanBaryonFractionL), 1e-6)  # Prevent negative values on log scale
    
        MeanStars = np.array(MeanStars)
        MeanStarsU = np.array(MeanStarsU)
        MeanStarsL = np.maximum(np.array(MeanStarsL), 1e-6)
    
        MeanCold = np.array(MeanCold)
        MeanColdU = np.array(MeanColdU)
        MeanColdL = np.maximum(np.array(MeanColdL), 1e-6)
    
        MeanHot = np.array(MeanHot)
        MeanHotU = np.array(MeanHotU)
        MeanHotL = np.maximum(np.array(MeanHotL), 1e-6)
    
        MeanCGM = np.array(MeanCGM)
        MeanCGMU = np.array(MeanCGMU)
        MeanCGML = np.maximum(np.array(MeanCGML), 1e-6)
    
        MeanICS = np.array(MeanICS)
        MeanICSU = np.array(MeanICSU)
        MeanICSL = np.maximum(np.array(MeanICSL), 1e-6)

        MeanBH = np.array(MeanBH)
        MeanBHU = np.array(MeanBHU)
        MeanBHL = np.maximum(np.array(MeanBHL), 1e-6)

        MeanEjected = np.array(MeanEjected)
        MeanEjectedU = np.array(MeanEjectedU)
        MeanEjectedL = np.maximum(np.array(MeanEjectedL), 1e-6)

        baryon_frac = 0.17

        print('  Total baryon fraction per halo mass bin (cosmic f_b = {:.3f}):'.format(baryon_frac))
        over_bins = 0
        for hm, bf in zip(MeanCentralHaloMass, MeanBaryonFraction):
            flag = '  <-- ABOVE cosmic f_b' if bf > baryon_frac else ''
            if bf > baryon_frac:
                over_bins += 1
            print('    log10(Mvir) = {:5.2f}   f_b = {:.4f}{}'.format(hm, bf, flag))
        if over_bins > 0:
            print('  WARNING: {} bin(s) exceed cosmic baryon fraction.'.format(over_bins))
        else:
            print('  All bins are below the cosmic baryon fraction.')

        plt.axhline(y=baryon_frac, color='grey', linestyle='--', linewidth=1.0,
                label='Baryon Fraction = {:.2f}'.format(baryon_frac))

        # Add 1-sigma shading for each mass reservoir
        plt.fill_between(MeanCentralHaloMass, MeanBaryonFractionL, MeanBaryonFractionU, 
                         color='k', alpha=0.2)
        plt.fill_between(MeanCentralHaloMass, MeanStarsL, MeanStarsU, 
                         color='magenta', alpha=0.2)
        plt.fill_between(MeanCentralHaloMass, MeanColdL, MeanColdU, 
                         color='blue', alpha=0.2)
        plt.fill_between(MeanCentralHaloMass, MeanHotL, MeanHotU, 
                         color='red', alpha=0.2)
        plt.fill_between(MeanCentralHaloMass, MeanCGML, MeanCGMU, 
                         color='green', alpha=0.2)
        plt.fill_between(MeanCentralHaloMass, MeanICSL, MeanICSU, 
                         color='orange', alpha=0.2)
        plt.fill_between(MeanCentralHaloMass, MeanEjectedL, MeanEjectedU, 
                         color='yellow', alpha=0.2)

        plt.plot(MeanCentralHaloMass, MeanBaryonFraction, 'k-', label='Total')
        plt.plot(MeanCentralHaloMass, MeanStars, label='Stars', color='magenta', linestyle='--')
        plt.plot(MeanCentralHaloMass, MeanCold, label='Cold gas', color='blue', linestyle=':')
        plt.plot(MeanCentralHaloMass, MeanHot, label='Hot gas', color='red')
        plt.plot(MeanCentralHaloMass, MeanCGM, label='Circumgalactic Medium', color='green', linestyle='-.')
        plt.plot(MeanCentralHaloMass, MeanICS, label='Intracluster Stars', color='orange', linestyle='-.')
        plt.plot(MeanCentralHaloMass, MeanEjected, label='Ejected gas', color='yellow', linestyle='--')

        #plt.yscale('log')

        plt.xlabel(r'$\log_{10} M_{\mathrm{vir}}\ (M_{\odot})$')
        plt.ylabel(r'$\log_{10} \mathrm{Baryon\ Fraction}$')
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
        plt.axis([11.1, 15.0, 0.0, 0.2])

        leg = plt.legend(loc='upper right', numpoints=1, labelspacing=0.1, bbox_to_anchor=(1.0, 0.5))
        leg.draw_frame(False)
        for t in leg.get_texts():
            t.set_fontsize('medium')

        plt.tight_layout()

        outputFile = OutputDir + 'BaryonFraction' + OutputFormat
        plt.savefig(outputFile)
        print('Saved file to', outputFile, '\n')
        plt.close()


    # -------------------------------------------------------


    def _plot_13():
        gals.clear(globals())
        print('Plotting the mass in stellar, cold, hot, ejected, ICS reservoirs')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        w = np.where((gals.Type == 0) & (gals.Mvir > mass_cut(1.0e10)) & (gals.StellarMass > 0.0))[0]
        dilute_mass_reservoir = dilute
        w = thin(w, dilute_mass_reservoir)

        HaloMass, StarsW, ColdW, HotW, EjectedW, ICSW, CGMW = gather(
            np.log10(gals.Mvir[w]), np.log10(gals.StellarMass[w]), np.log10(gals.ColdGas[w]),
            np.log10(gals.HotGas[w]), np.log10(gals.EjectedMass[w]), np.log10(gals.IntraClusterStars[w]),
            np.log10(gals.CGMgas[w]))
        plt.scatter(HaloMass, StarsW, marker='x', s=0.3, c='w', alpha=0.5, label='Stars')
        plt.scatter(HaloMass, ColdW, marker='x', s=0.3, color='blue', alpha=0.5, label='Cold gas')
        plt.scatter(HaloMass, HotW, marker='x', s=0.3, color='red', alpha=0.5, label='Hot gas')
        plt.scatter(HaloMass, EjectedW, marker='x', s=0.3, color='green', alpha=0.5, label='Ejected gas')
        plt.scatter(HaloMass, ICSW, marker='x', s=0.3, color='yellow', alpha=0.5, label='Intracluster stars')
        plt.scatter(HaloMass, CGMW, marker='x', s=0.3, color='orange', alpha=0.5, label='CGM gas')

        plt.ylabel(r'$\mathrm{stellar,\ cold,\ hot,\ ejected,\ CGM,\ ICS\ mass}$')  # Set the y...
        plt.xlabel(r'$\log\ M_{\mathrm{vir}}\ (h^{-1}\ M_{\odot})$')  # and the x-axis labels
    
        plt.axis([10.0, 15.0, 7.5, 14.0])

        leg = plt.legend(loc='upper left')
        leg.draw_frame(False)  # Don't want a box frame
        for t in leg.get_texts():  # Reduce the size of the text
            t.set_fontsize('medium')

        plt.tight_layout()
        
        outputFile = OutputDir + 'MassReservoirScatter' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_14():
        gals.clear(globals())
        print('Plotting the spatial distribution of all galaxies')

        plt.figure(figsize=(18, 5))  # New figure

        w = np.where((gals.Mvir > 0.0) & (gals.StellarMass > 1.0e9))[0]
        w = thin(w, dilute_kde)

        xx, yy, zz = gather(gals.Posx[w], gals.Posy[w], gals.Posz[w])
        if not IS_ROOT:    # nothing more to work out together: rank 0 draws
            plt.close('all')
            return

        buff = BoxSize*0.1

        ax = plt.subplot(131)  # 1 plot on the figure
        xy = np.vstack([xx,yy])
        z_xy = gaussian_kde(xy)(xy)
        plt.scatter(xx, yy, marker='o', s=0.3, c=z_xy, cmap='plasma', alpha=0.5)
        plt.axis([0.0-buff, BoxSize+buff, 0.0-buff, BoxSize+buff])
        plt.ylabel(r'$\mathrm{x}$')  # Set the y...
        plt.xlabel(r'$\mathrm{y}$')  # and the x-axis labels
    
        ax = plt.subplot(132)  # 1 plot on the figure
        xz = np.vstack([xx,zz])
        z_xz = gaussian_kde(xz)(xz)
        plt.scatter(xx, zz, marker='o', s=0.3, c=z_xz, cmap='plasma', alpha=0.5)
        plt.axis([0.0-buff, BoxSize+buff, 0.0-buff, BoxSize+buff])
        plt.ylabel(r'$\mathrm{x}$')  # Set the y...
        plt.xlabel(r'$\mathrm{z}$')  # and the x-axis labels
    
        ax = plt.subplot(133)  # 1 plot on the figure
        yz = np.vstack([yy,zz])
        z_yz = gaussian_kde(yz)(yz)
        plt.scatter(yy, zz, marker='o', s=0.3, c=z_yz, cmap='plasma', alpha=0.5)
        plt.axis([0.0-buff, BoxSize+buff, 0.0-buff, BoxSize+buff])
        plt.ylabel(r'$\mathrm{y}$')  # Set the y...
        plt.xlabel(r'$\mathrm{z}$')  # and the x-axis labels

        # Set face color to black for all 2D plots
        for ax in plt.gcf().axes:
            ax.set_facecolor('black')
            ax.grid(False) # No grid
            # Set axis ticks to white
            ax.tick_params(axis='x', colors='w')
            ax.tick_params(axis='y', colors='w') 


        plt.tight_layout()
        
        outputFile = OutputDir + 'SpatialDistribution' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_15():
        gals.clear(globals())
        print('Plotting the spatial distribution of all galaxies in 3D Box')

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        w = np.where((gals.Mvir > 0.0) & (gals.StellarMass > 1.0e9))[0]
        w = thin(w, dilute_kde)

        xx, yy, zz = gather(gals.Posx[w], gals.Posy[w], gals.Posz[w])
        if not IS_ROOT:    # nothing more to work out together: rank 0 draws
            plt.close('all')
            return

        # Scatter plot
        xyz = np.vstack([xx,yy,zz])
        density = gaussian_kde(xyz)(xyz)
        ax.scatter(xx, yy, zz, s=0.3, c=density, cmap='plasma', alpha=0.8)

        # Draw the box edges
        points = np.array([[0,0,0], [BoxSize,0,0], [BoxSize,BoxSize,0], [0,BoxSize,0],
                           [0,0,BoxSize], [BoxSize,0,BoxSize], [BoxSize,BoxSize,BoxSize], [0,BoxSize,BoxSize]])

        edges = [[points[0], points[1]], [points[1], points[2]], [points[2], points[3]], [points[3], points[0]],
                 [points[4], points[5]], [points[5], points[6]], [points[6], points[7]], [points[7], points[4]],
                 [points[0], points[4]], [points[1], points[5]], [points[2], points[6]], [points[3], points[7]]]
    
        line_collection = Line3DCollection(edges, colors='k')
        ax.add_collection3d(line_collection)

        ax.set_xlabel('X (Mpc/h)')
        ax.set_ylabel('Y (Mpc/h)')
        ax.set_zlabel('Z (Mpc/h)')

        ax.set_xlim([0, BoxSize])
        ax.set_ylim([0, BoxSize])
        ax.set_zlim([0, BoxSize])

        # Set background color to black for the 3D plot
        ax.xaxis.set_pane_color((0.0, 0.0, 0.0, 1.0))
        ax.yaxis.set_pane_color((0.0, 0.0, 0.0, 1.0))
        ax.zaxis.set_pane_color((0.0, 0.0, 0.0, 1.0))
    
        ax.grid(False) # No grid
    
        # Set axis ticks to white
        ax.tick_params(axis='x', colors='k')
        ax.tick_params(axis='y', colors='k')
        ax.tick_params(axis='z', colors='k')

        # Make the aspect ratio equal
        ax.set_box_aspect([1,1,1])

        plt.tight_layout()

        outputFile = OutputDir + 'SpatialDistribution3D_Box' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved file to', outputFile, '\n')
        plt.close()

    # -------------------------------------------------------


    def _plot_16():
        gals.clear(globals())
        print('Plotting the SFR')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        w2 = np.where(gals.StellarMass > 0.01)[0]
        dilute_sfr = dilute
        w2 = thin(w2, dilute_sfr)
        mass = np.log10(gals.StellarMass[w2])
        starformationrate =  (gals.SfrDisk[w2] + gals.SfrBulge[w2])

        # Create scatter plot with metallicity coloring
        plt.scatter(*gather(mass, np.log10(starformationrate)), c='k', marker='x', s=1, alpha=0.9)

        plt.ylabel(r'$\log_{10} \mathrm{SFR}\ (M_{\odot}\ \mathrm{yr^{-1}})$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.xlim(6.0, 12.2)
        plt.ylim(-5, 3)  # Set y-axis limits for SFR

        plt.tight_layout()

        outputFile = OutputDir + 'StarFormationRate' + OutputFormat
        plt.savefig(outputFile)  # Save the figure
        print('Saved to', outputFile, '\n')
        plt.close()

        # -------------------------------------------------------


    def _plot_17():
        gals.clear(globals())
        print('Plotting mass loading factor vs Vvir')

        plt.figure()
        w = np.where((gals.StellarMass > 0.0) & (gals.MassLoading > 0.0))[0]
        if gcount(w) == 0:
            print('  Skipping mass_loading_vs_vvir: no galaxies with MassLoading > 0 '
                  '(FIRE mass-loading mode off).\n')
            plt.close()
        else:
            w = thin(w, dilute)

            log10_stellar_mass = np.log10(gals.StellarMass[w])
            mass_loading = gals.MassLoading[w]

            plt.scatter(*gather(np.log10(gals.Vvir[w]), mass_loading), c='k', marker='x', s=1, alpha=0.9)

            plt.xlabel(r'$\log_{10} V_{\mathrm{vir}}\ (\mathrm{km/s})$')
            plt.ylabel(r'$\eta_{\mathrm{reheat}} = \dot{M}_{\mathrm{reheat}} / \dot{M}_{\star}$')

            # plt.xlim(min(np.log10(Vvir[w])), 2.477)
            # plt.ylim(0.01, max(mass_loading)*1.1)

            plt.tight_layout()

            outputFile = OutputDir + 'mass_loading_vs_vvir' + OutputFormat
            plt.savefig(outputFile)
            print('Saved file to', outputFile, '\n')
            plt.close()

        # -------------------------------------------------------
    

    def _plot_18():
        gals.clear(globals())
        print('Plotting stellar mass vs halo mass colored by regime')

        plt.figure()

        w = np.where((gals.Mvir > 0.0) & (gals.StellarMass > 0.0))[0]
        w = thin(w, dilute)

        log10_halo_mass, log10_stellar_mass, regime_values = gather(
            np.log10(gals.Mvir[w]), np.log10(gals.StellarMass[w]), gals.Regime[w])
    
        # Separate the data by regime for different colors
        cgm_regime = (regime_values == 0)
        hot_regime = (regime_values == 1)
    
        # Plot each regime separately with different colors
        if np.any(cgm_regime):
            plt.scatter(log10_halo_mass[cgm_regime], log10_stellar_mass[cgm_regime], 
                       c='blue', s=1, alpha=0.6, label='CGM Regime')
    
        if np.any(hot_regime):
            plt.scatter(log10_halo_mass[hot_regime], log10_stellar_mass[hot_regime], 
                       c='red', s=1, alpha=0.6, label='Hot Regime')

        plt.xlabel(r'$\log_{10} M_{\mathrm{vir}}\ (M_{\odot})$')
        plt.ylabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')
        plt.xlim(10, 15)
        plt.ylim(8, 12)
    
        # Add legend
        plt.legend(loc='upper left', frameon=False)
        plt.tight_layout()


        outputFile = OutputDir + 'stellar_vs_halo_mass_by_regime' + OutputFormat
        plt.savefig(outputFile)
        print('Saved file to', outputFile, '\n')
        plt.close()

        # -------------------------------------------------------


    def _plot_19():
        gals.clear(globals())
        print('Plotting specific SFR vs stellar mass')

        plt.figure(figsize=(10, 8))
        ax = plt.subplot(111)

        w2 = np.where(gals.StellarMass > 0.0)[0]
        w2 = thin(w2, dilute)
        mass = np.log10(gals.StellarMass[w2])
        starformationrate = (gals.SfrDisk[w2] + gals.SfrBulge[w2])
        sSFR = np.full_like(starformationrate, -99.0)
        mask = (gals.StellarMass[w2] > 0)
        sSFR[mask] = np.log10(starformationrate[mask] / gals.StellarMass[w2][mask])

        sSFRcut = -11.0
        # print(f'sSFR cut at {sSFRcut} yr^-1')

        # Separate populations
        sf_mask = (sSFR > sSFRcut) & (sSFR > -99.0)  # Star-forming
        q_mask = (sSFR <= sSFRcut) & (sSFR > -99.0)  # Quiescent

        mass_sf = mass[sf_mask]
        sSFR_sf = sSFR[sf_mask]
        mass_q = mass[q_mask]
        sSFR_q = sSFR[q_mask]

        # Define grid for density calculation
        x_bins = np.linspace(mass_bins_from(8.0), 12.2, 100)
        y_bins = np.linspace(-13, -8, 100)

        def plot_density_contours(x, y, color, label, clip_above=None, clip_below=None):
            """Plot filled contours with 1, 2, 3 sigma levels"""
            if gcount(x) < 10:
                return
        
            # Create 2D histogram
            H, xedges, yedges = ghistogram2d(x, y, bins=[x_bins, y_bins])
            H = H.T  # Transpose for correct orientation
        
            # Smooth the histogram
            from scipy.ndimage import gaussian_filter
            H_smooth = gaussian_filter(H, sigma=1.5)
        
            # Apply clipping if specified
            y_centers = (yedges[:-1] + yedges[1:]) / 2
            if clip_above is not None:
                # Mask out regions above the clip line
                mask_2d = y_centers[:, np.newaxis] <= clip_above
                H_smooth = H_smooth * mask_2d
            if clip_below is not None:
                # Mask out regions below the clip line
                mask_2d = y_centers[:, np.newaxis] >= clip_below
                H_smooth = H_smooth * mask_2d
        
            # Calculate contour levels
            sorted_H = np.sort(H_smooth.flatten())[::-1]
            sorted_H = sorted_H[sorted_H > 0]  # Remove zeros
            if len(sorted_H) == 0:
                return
            
            cumsum = np.cumsum(sorted_H)
            cumsum = cumsum / cumsum[-1]
        
            level_3sigma = sorted_H[np.where(cumsum >= 0.997)[0][0]] if np.any(cumsum >= 0.997) else sorted_H[-1]
            level_2sigma = sorted_H[np.where(cumsum >= 0.95)[0][0]] if np.any(cumsum >= 0.95) else sorted_H[-1]
            level_1sigma = sorted_H[np.where(cumsum >= 0.68)[0][0]] if np.any(cumsum >= 0.68) else sorted_H[-1]
        
            levels = [level_3sigma, level_2sigma, level_1sigma]
            alphas = [0.3, 0.5, 0.7]
        
            x_centers = (xedges[:-1] + xedges[1:]) / 2
        
            # Plot filled contours
            for i, (level, alpha) in enumerate(zip(levels, alphas)):
                if i == len(levels) - 1:
                    ax.contourf(x_centers, y_centers, H_smooth, 
                            levels=[level, H_smooth.max()],
                            colors=[color], alpha=alpha)
                else:
                    ax.contourf(x_centers, y_centers, H_smooth, 
                            levels=[level, levels[i+1] if i+1 < len(levels) else H_smooth.max()],
                            colors=[color], alpha=alpha)
        
            # Add contour lines
            ax.contour(x_centers, y_centers, H_smooth, 
                    levels=levels, colors=color, linewidths=1.0, alpha=0.8)

            # contourf takes no legend label, so add an empty proxy patch for the legend
            ax.fill_between([], [], color=color, alpha=0.6, label=label)

        # Plot quiescent population (red) - clip above -11
        if gcount(mass_q) > 0:
            plot_density_contours(mass_q, sSFR_q, 'firebrick', 'Quiescent', clip_above=sSFRcut)

        # Plot star-forming population (blue) - clip below -11
        if gcount(mass_sf) > 0:
            plot_density_contours(mass_sf, sSFR_sf, 'dodgerblue', 'Star-forming', clip_below=sSFRcut)
        # Add the sSFR cut line
        plt.axhline(y=sSFRcut, color='k', linestyle='--', linewidth=2, 
                label=f'sSFR cut = {sSFRcut}', zorder=10)

        plt.ylabel(r'$\log_{10} \mathrm{sSFR}\ (\mathrm{yr^{-1}})$', fontsize=14)
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$', fontsize=14)

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.xlim(8.0, 12.2)
        plt.ylim(-13, -8)

        plt.legend(loc='upper right', fontsize=12, frameon=False)
        # plt.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
        plt.tight_layout()

        outputFile = OutputDir + 'specific_star_formation_rate' + OutputFormat
        plt.savefig(outputFile, dpi=150)
        print('Saved file to', outputFile, '\n')
        plt.close()

    # --------------------------------------------------------


    def _plot_20():
        gals.clear(globals())
        print('Plotting concentration vs Mvir colored by stellar mass (centrals & satellites)')

        fig, (ax_cen, ax_sat) = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

        base = np.where((gals.Concentration > 0) & (gals.Mvir > 0) & (gals.StellarMass > mass_cut(1.0e8)))[0]
        if gcount(base) == 0:
            print('  Skipping concentration_vs_mvir: no galaxies with Concentration > 0 and M* > 1e8.\n')
            plt.close()
        else:
            # (base is sorted, so these are what intersect1d gave, without its full-length sorts)
            w_cen = base[gals.Type[base] == 0]
            w_sat = base[gals.Type[base] > 0]

            # Shared color limits
            vmin = gmin(np.log10(gals.StellarMass[base]))
            vmax = gmax(np.log10(gals.StellarMass[base]))

            for ax, w, title in [(ax_cen, w_cen, 'Centrals'), (ax_sat, w_sat, 'Satellites')]:
                sel = thin(w, dilute)
                x_sel, c_sel, m_sel = gather(np.log10(gals.Mvir[sel]), gals.Concentration[sel],
                                             np.log10(gals.StellarMass[sel]))
                sc = ax.scatter(x_sel, c_sel,
                                c=m_sel, s=3, alpha=0.4,
                                cmap='viridis', vmin=vmin, vmax=vmax, rasterized=True)
                ax.set_xlabel(r'$\log_{10} M_{\rm vir}\ [M_{\odot}]$', fontsize=14)
                ax.set_title(f'{title} — z = {redshift:.2f}', fontsize=14)
                ax.set_xlim(9.5, 15.0)
                ax.set_ylim(0, 40)

            ax_cen.set_ylabel(r'Concentration $c$', fontsize=14)

            cbar = fig.colorbar(sc, ax=ax_sat, pad=0.02)
            cbar.set_label(r'$\log_{10} M_{\star}\ [M_{\odot}]$', fontsize=14)
            cbar.solids.set_alpha(1.0)

            plt.tight_layout()
            outputFile = OutputDir + 'concentration_vs_mvir' + OutputFormat
            plt.savefig(outputFile, dpi=150)
            print('Saved file to', outputFile, '\n')
            plt.close()

    # --------------------------------------------------------


    def _plot_21():
        gals.clear(globals())
        print('Plotting SFR vs halo accretion rate')

        plt.figure()
        ax = plt.subplot(111)

        SFR = gals.SfrDisk + gals.SfrBulge
        HaloAccretionRate = gals.MdotCool + gals.MdotStream

        w = np.where(
            (gals.Type == 0) &
            (SFR > 0.0) &
            (HaloAccretionRate > 0.0)
        )[0]
        w = thin(w, dilute)

        # (coloured by stellar mass for context)
        log_acc, log_sfr, log_mstar = gather(np.log10(HaloAccretionRate[w]), np.log10(SFR[w]),
                                             np.log10(np.maximum(gals.StellarMass[w], 1.0)))
        sc = ax.scatter(log_acc, log_sfr, c=log_mstar, s=2, alpha=0.5,
                        cmap='viridis', rasterized=True)

        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(r'$\log_{10} M_{\star}\ [M_{\odot}]$')
        cbar.solids.set_alpha(1.0)

        # 1:1 reference line
        x_ref = np.array([-4.0, 4.0])
        ax.plot(x_ref, x_ref, 'k--', lw=1.2, alpha=0.5, label='SFR = accretion rate')

        ax.set_xlabel(r'$\log_{10}\ \dot{M}_{\rm acc}\ (M_{\odot}\ \mathrm{yr}^{-1})$')
        ax.set_ylabel(r'$\log_{10}\ \mathrm{SFR}\ (M_{\odot}\ \mathrm{yr}^{-1})$')
        ax.set_title(f'Centrals — z = {redshift:.2f}')

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.25))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(-6.0, 4.0)

        leg = ax.legend(loc='upper left')
        leg.draw_frame(False)
        for t in leg.get_texts():
            t.set_fontsize('medium')

        plt.tight_layout()
        outputFile = OutputDir + 'sfr_vs_halo_accretion_rate' + OutputFormat
        plt.savefig(outputFile, dpi=150)
        print('Saved file to', outputFile, '\n')
        plt.close()

    #--------------------------------------------------------

        # Plotting the cooling rate vs Mvir (centrals only)


    def _plot_22():
        gals.clear(globals())

        plt.figure()
        ax = plt.subplot(111)

        tcool = read_hdf(rank_files, Snapshot, 'CoolingRate')  # cooling rate (Msun/Gyr), not a time
        GalType = read_hdf(rank_files, Snapshot, 'Type')
        gals.Mvir = read_hdf(rank_files, Snapshot, 'Mvir') *1.0e10 / Hubble_h # Convert to solar masses
        gals.Rvir = read_hdf(rank_files, Snapshot, 'Rvir')
        gals.Regime = read_hdf(rank_files, Snapshot, 'Regime')

        # Cooled gas rate vs Mvir
        w = np.where((GalType == 0) & (gals.Mvir > 0.0) & (tcool > 0.0) & (gals.Rvir > 0.0))[0]
        w = np.sort(thin(w, max_points))

        log_Mvir, tcool, regime, tvir = gather(np.log10(gals.Mvir)[w], tcool[w], gals.Regime[w], gals.Tvir[w])
        n_points = gcount(w)

        print('  cooled gas rate vs Mvir sample stats:')
        if n_points > 0 and IS_ROOT:    # (rank 0 holds the points)
            print(f'    cooled gas rate: {tcool.min():.2f} to {tcool.max():.2f}')
        else:
            print('    no positive cooled gas rates found; skipping statistics for this plot')
    
        # print(f'  Plotting {len(w)} galaxies with Mvir > 0, tcool/tff > 0, and within 0.1 Rvir and CGM-regime.')

        # Median line and 1-sigma shading
        # bin_edges = np.arange(10.0, 12.5, 0.25)
        # bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        # digitized = np.digitize(log_Mvir[w], bin_edges)
        # medians = [gmedian(tcool_tff[w][digitized == i]) for i in range(1, len(bin_edges))]
        # stds = [gstd(tcool_tff[w][digitized == i]) for i in range(1, len(bin_edges))]

        # ax.fill_between(bin_centers, np.array(medians) - np.array(stds), np.array(medians) + np.array(stds), alpha=0.2, rasterized=True)
        # ax.plot(bin_centers, medians, color='k', lw=2, label='Median ± 1σ')

        cgm = regime == 0
        hot = regime == 1
        unclassified = ~(cgm | hot)
        if np.any(cgm):
            ax.scatter(log_Mvir[cgm], tcool[cgm], s=2, alpha=0.5,
                       color='tab:blue', label='CGM regime', rasterized=True)
        if np.any(hot):
            ax.scatter(log_Mvir[hot], tcool[hot], s=2, alpha=0.5,
                       color='tab:red', label='Hot regime', rasterized=True)
        if np.any(unclassified):
            temperature_points = ax.scatter(log_Mvir[unclassified], tcool[unclassified],
                                             s=2, alpha=0.5, c=tvir[unclassified],
                                             cmap='viridis', norm=LogNorm(),
                                             label='Unclassified',
                                             rasterized=True)
            colorbar = plt.colorbar(temperature_points, ax=ax, pad=0.02)
            colorbar.set_label(r'$T_{\rm vir}$ (K)')
        ax.set_yscale('log')

        ax.set_xlabel(r'$\log_{10} M_{\rm vir}\ (M_{\odot})$')
        ax.set_ylabel(r'$\mathrm{Cooling\ rate}\ (M_{\odot}\ \mathrm{Gyr}^{-1})$')
        ax.legend(frameon=False)
        # ax.set_xlim(10.0, 12.0)
        # ax.set_ylim(0.0, 40.0)

        outputFile = OutputDir + 'cooling_rate_vs_mvir' + OutputFormat
        plt.savefig(outputFile, dpi=150)
        print('Saved file to', outputFile, '\n')
        plt.close()

    #--------------------------------------------------------

    # CGM fraction vs Mvir


    def _plot_23():
        gals.clear(globals())

        plt.figure()
        ax = plt.subplot(111)

        # CGM_gas = read_hdf(rank_files, Snapshot, 'CGMgas') *1.0e10 / Hubble_h # Convert to solar masses
        # Mvir = read_hdf(rank_files, Snapshot, 'Mvir') *1.0e10 / Hubble_h # Convert to solar masses
        gals.Regime = read_hdf(rank_files, Snapshot, 'Regime')

        log_Mvir = gals.Mvir
        log_CGM = gals.CGMgas

        CGM_fraction = np.log10(gals.CGMgas / (0.17 * gals.Mvir))  # CGM mass in units of the cosmic baryon share of Mvir

        print('  CGM fraction vs Mvir sample stats:')
        print(f'    CGM fraction: {gmin(CGM_fraction):.4f} to {gmax(CGM_fraction):.4f}')

        pts = np.arange(len(CGM_fraction))
        pts = np.sort(thin(pts, max_points))
        plt.scatter(*gather(np.log10(gals.Mvir[pts]), CGM_fraction[pts]), s=2, alpha=0.5, rasterized=True)

        ax.set_xlabel(r'$\log_{10} M_{\rm vir}\ (M_{\odot})$')
        ax.set_ylabel(r'$\log_{10}\ M_{\rm CGM} / (f_{\rm b} M_{\rm vir})$')
        ax.set_xlim(10.0, 12.0)
        ax.set_ylim(-2.5, 0.0)
        # ax.set_xscale('log')
        # ax.set_yscale('log')

        # ax.set_xlim(1.0e10, 1.0e12)

        outputFile = OutputDir + 'cgm_fraction_vs_mvir' + OutputFormat
        plt.savefig(outputFile, dpi=150)
        print('Saved file to', outputFile, '\n')
        plt.close()

    #--------------------------------------------------------

        # Ejection vs Vvir


    def _plot_24():
        gals.clear(globals())

        plt.figure()
        ax = plt.subplot(111)

        w = np.where((gals.SfrDisk + gals.SfrBulge > 0.0) & (gals.MassLoading > 0.0) & (gals.Vvir > 0.0) & (gals.Mvir > 0.0))[0]
        if gcount(w) == 0:
            print('  Skipping ejection_vs_vvir: no galaxies with SFR > 0, MassLoading > 0, and Vvir > 0.\n')
            plt.close()
        else:
            w = thin(w, dilute)

            gals.MassLoading = read_hdf(rank_files, Snapshot, 'MassLoading')[w]
            gals.Vvir = read_hdf(rank_files, Snapshot, 'Vvir')[w]
            gals.SfrDisk = read_hdf(rank_files, Snapshot, 'SfrDisk')[w]
            gals.SfrBulge = read_hdf(rank_files, Snapshot, 'SfrBulge')[w]
            V_sn = 501.0  # km/s, characteristic supernova velocity

            # reheat = MassLoading * (SfrDisk + SfrBulge)
            # E_fb = 0.3 * MassLoading * (SfrDisk + SfrBulge) * (V_sn**2)  # Feedback energy from supernovae
            # E_lift = 0.5 * reheat * (Vvir**2)  # Energy required to lift gas out of the halo
            # sfr = SfrDisk + SfrBulge
            # eject = (E_fb - E_lift) / (0.5 * (Vvir**2))  # Ejection energy
            # eject = np.maximum(0.0, eject)

            # SAGE26 FIRE constants from your text
            epsilon_disk = 2.9
            epsilon_halo = 0.3
            V_sn = 501.0
    
            sfr = gals.SfrDisk + gals.SfrBulge
            reheat = gals.MassLoading * sfr
    
            # Extract the pure scaling factor 'f' from eta_reheat (MassLoading)
            f_factor = gals.MassLoading / epsilon_disk
    
            # Eq. 4: Feedback Energy (using f_factor, not MassLoading)
            E_fb = 0.5 * epsilon_halo * f_factor * sfr * (V_sn**2)
    
            # Eq. 5: Lifting Energy (using the full MassLoading / eta_reheat)
            E_lift = 0.5 * reheat * (gals.Vvir**2)
    
            # Eq. 6: Ejected mass
            eject = (E_fb - E_lift) / (0.5 * gals.Vvir**2)
    
            # Enforce the condition that ejection cannot be negative
            eject = np.maximum(0.0, eject)

            print('Ejection sample stats:')
            print(f'    Ejection energy: {gmin(eject):.4f} to {gmax(eject):.4f}')


            ejection_efficiency = (eject / sfr) # Ejection efficiency

            print('  Ejection efficiency vs Vvir sample stats:')
            print(f'    Ejection efficiency: {gmin(ejection_efficiency):.4f} to {gmax(ejection_efficiency):.4f}')

            plt.scatter(*gather(np.log10(gals.Vvir), np.log10(ejection_efficiency)), s=2, alpha=0.5, rasterized=True)

            # Median line and 1-sigma shading
            bin_edges = np.arange(1.0, 3.0, 0.1)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            digitized = np.digitize(np.log10(gals.Vvir), bin_edges)
            medians = [gmedian(np.log10(ejection_efficiency[digitized == i])) for i in range(1, len(bin_edges))]
            stds = [gstd(np.log10(ejection_efficiency[digitized == i])) for i in range(1, len(bin_edges))]

            ax.fill_between(bin_centers, np.array(medians) - np.array(stds), np.array(medians) + np.array(stds), alpha=0.2, rasterized=True)
            ax.plot(bin_centers, medians, color='k', lw=2, label='Median ± 1σ')

            ax.set_xlabel(r'$\log_{10} V_{\rm vir}\ (\mathrm{km/s})$')
            ax.set_ylabel(r'$\mathrm{Ejection\ Efficiency}$')
            # ax.set_xlim(1.0, 3.0)

            outputFile = OutputDir + 'ejection_efficiency_vs_vvir' + OutputFormat
            plt.savefig(outputFile, dpi=150)
            print('Saved file to', outputFile, '\n')


    #--------------------------------------------------------

    # Plotting disk radii vs stellar mass


    def _plot_25():
        gals.clear(globals())

        plt.figure()
        ax = plt.subplot(111)

        gals.DiskRadius = read_hdf(rank_files, Snapshot, 'DiskRadius')  # in Mpc/h
        gals.DiskRadius = gals.DiskRadius * 1.0e3  # Convert to kpc/h
        # DiskRadius is the exponential scale length of the MMW98 disk (src/model_misc.c).
        # Sizes are measured as effective (half-light/half-mass) radii, so put the model on
        # that scale rather than pulling the observations down onto a scale length:
        # r_e = 1.68 r_d for a pure exponential -- the same constant the model itself uses
        # for this conversion (DISK_HALF_MASS_FRAC in src/model_mergers.c).
        gals.DiskRadius = gals.DiskRadius * 1.68  # Scale length -> effective radius
        gals.StellarMass = read_hdf(rank_files, Snapshot, 'StellarMass') * 1.0e10 / Hubble_h  # Convert to solar masses
        gals.Rvir = read_hdf(rank_files, Snapshot, 'Rvir')  # in Mpc/h
        gals.Rvir = gals.Rvir * 1.0e3  # Convert to kpc/h

        w = np.where((gals.Rvir > 0.0) & (gals.DiskRadius > 0.0) & (np.log10(gals.StellarMass) > 9.3) & (np.log10(gals.StellarMass) < 11.3))[0]
        if gcount(w) == 0:
            print('  Skipping disk_radius_vs_stellar_mass: no galaxies with StellarMass > 0 and DiskRadius > 0.\n')
            plt.close()
        else:
            w = thin(w, dilute)

            # log_stellar_mass = np.log10(StellarMass[w])
            # log_disk_radius = np.log10(DiskRadius[w])
            # log_rvir = np.log10(Rvir[w])

            plt.scatter(*gather(gals.Rvir[w], gals.DiskRadius[w]), s=2, alpha=0.5, rasterized=True)

            # Median line and 1-sigma shading
            bin_edges = np.logspace(np.log10(gmin(gals.Rvir[w])), np.log10(gmax(gals.Rvir[w])), 50)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            digitized = np.digitize(gals.Rvir[w], bin_edges)
            medians = [gmedian(gals.DiskRadius[w][digitized == i]) for i in range(1, len(bin_edges))]
            stds = [gstd(gals.DiskRadius[w][digitized == i]) for i in range(1, len(bin_edges))]

            ax.fill_between(bin_centers, np.array(medians) - np.array(stds), np.array(medians) + np.array(stds), alpha=0.2, rasterized=True)
            ax.plot(bin_centers, medians, color='k', lw=2, label='Median ± 1σ (matching Somerville+18 selection)')

            # Somerville et al. (2018), GAMA at z=0.1: the stellar-to-halo size ratio
            # SRHR = r_e / Rvir, tabulated in eight stellar mass bins from log(M*)=9.25 to 11.34.
            # Taken as published -- the model has already been converted to r_e above.
            # Both radii are kpc/h here, so the ratio carries no h and needs no correction.
            try:
                srhr = np.loadtxt(os.path.join(DataDir, 'SizesAndAM', 'RSRHSomerville.dat'))
                re_over_rvir = srhr[:, 1]
                rvir_ref = np.array([gmin(gals.Rvir[w]), gmax(gals.Rvir[w])])
                ax.fill_between(rvir_ref, re_over_rvir.min() * rvir_ref, re_over_rvir.max() * rvir_ref,
                                color='firebrick', alpha=0.25, zorder=5,
                                label=r'Somerville+18 SRHR (9.3 < $\log M_\star$ < 11.3)')
                ax.plot(rvir_ref, np.median(re_over_rvir) * rvir_ref, '--', color='firebrick',
                        lw=2, zorder=6)
            except Exception as e:
                print(f"Warning: Could not load RSRHSomerville.dat: {e}")

            ax.set_xlabel(r'$R_{\rm vir}\ (\mathrm{kpc}/h)$')
            ax.set_ylabel(r'$R_{\rm e,disk}\ (\mathrm{kpc}/h)$')
            # ax.set_xlim(8.0, 12.0)
            ax.set_ylim(10**-2, 10**2)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.legend(loc='upper left', frameon=False, fontsize=11)

            outputFile = OutputDir + 'disk_radius_vs_stellar_mass' + OutputFormat
            plt.savefig(outputFile, dpi=150)
            print('Saved file to', outputFile, '\n')

    #--------------------------------------------------------

        # Plotting half-mass radius vs stellar mass coloured by sSFR


    def _plot_26():
        gals.clear(globals())
        print('Plotting half-mass radius vs stellar mass coloured by sSFR')

        plt.figure()
        ax = plt.subplot(111)

        # SAGE26 has no light, so this is the stellar half-mass radius. The galaxy size is the
        # mass-weighted mean of the disk and bulge half-mass radii, as Shark defines a galaxy's
        # composite size (Lagos et al. 2018; shark Galaxy::composite_size). DiskRadius is the
        # exponential scale length, r_e = 1.68 r_d, as in the disk-size plot above.
        gals.DiskRadius = read_hdf(rank_files, Snapshot, 'DiskRadius') * 1.0e3 * 1.68  # kpc/h, half-mass
        gals.BulgeRadius = read_hdf(rank_files, Snapshot, 'BulgeRadius') * 1.0e3        # kpc/h, half-mass
        gals.StellarMass = read_hdf(rank_files, Snapshot, 'StellarMass') * 1.0e10 / Hubble_h  # Msun
        gals.BulgeMass = read_hdf(rank_files, Snapshot, 'BulgeMass') * 1.0e10 / Hubble_h      # Msun
        SFR = read_hdf(rank_files, Snapshot, 'SfrDisk') + read_hdf(rank_files, Snapshot, 'SfrBulge')  # Msun/yr

        w = np.where((gals.StellarMass > mass_cut(1.0e8)) & ((gals.DiskRadius > 0.0) | (gals.BulgeRadius > 0.0)))[0]
        if gcount(w) == 0:
            print('  Skipping half_mass_radius_vs_stellar_mass: no galaxies with M* > 1e8 and a size.\n')
            plt.close()
        else:
            w = thin(w, dilute)
            w = np.array(w)
            DiskMass = gals.StellarMass[w] - gals.BulgeMass[w]
            half_mass_radius = (DiskMass * gals.DiskRadius[w] + gals.BulgeMass[w] * gals.BulgeRadius[w]) / gals.StellarMass[w]
            # Galaxies with no star formation sit at the floor of the colour scale
            log_ssfr = np.log10(np.maximum(SFR[w] / gals.StellarMass[w], 1.0e-13))

            sc = ax.scatter(*gather(gals.StellarMass[w], half_mass_radius), c=gather(log_ssfr), cmap='jet_r',
                            vmin=-13, vmax=-9, s=2, alpha=0.5, rasterized=True)
            cbar = plt.colorbar(sc, ax=ax, pad=0.02)
            cbar.set_label(r'$\log_{10}\,\mathrm{sSFR}\ (\mathrm{yr}^{-1})$')
            cbar.solids.set_alpha(1.0)

            ax.set_xlabel(r'$M_{\rm stars}\ (M_{\odot})$')
            ax.set_ylabel(r'$R_{\rm 50}\ (\mathrm{kpc}/h)$')
            ax.set_xscale('log')
            ax.set_yscale('log')

            outputFile = OutputDir + 'half_mass_radius_vs_stellar_mass' + OutputFormat
            plt.savefig(outputFile, dpi=150)
            print('Saved file to', outputFile, '\n')
            plt.close()

        #--------------------------------------------------------

        # Plotting H2 fraction vs stellar mass


    def _plot_27():
        gals.clear(globals())
        print('Plotting H2 fraction vs stellar mass')

        plt.figure()
        ax = plt.subplot(111)

        # f_H2 = H2 / (HI + H2), the fraction the observations give: ColdGas also holds
        # helium and ionised gas.
        H2Gas = read_hdf(rank_files, Snapshot, 'H2gas') * 1.0e10 / Hubble_h  # Msun
        HIGas = read_hdf(rank_files, Snapshot, 'H1gas') * 1.0e10 / Hubble_h  # Msun
        gals.StellarMass = read_hdf(rank_files, Snapshot, 'StellarMass') * 1.0e10 / Hubble_h  # Msun

        w = np.where((gals.StellarMass > mass_cut(1.0e8)) & (H2Gas + HIGas > 0.0))[0]
        if gcount(w) == 0:
            print('  Skipping H2_fraction_vs_stellar_mass: no galaxies with M* > 1e8 and neutral gas.\n')
            plt.close()
        else:
            log_mass = np.log10(gals.StellarMass[w])
            H2Fraction = H2Gas[w] / (H2Gas[w] + HIGas[w])

            # Median and 16th-84th percentiles of all galaxies, in bins of at least 10
            bin_edges = np.arange(mass_bins_from(8.0), 12.01, 0.2)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            percentiles = np.full((3, len(bin_centers)), np.nan)
            for i in range(len(bin_centers)):
                in_bin = (log_mass >= bin_edges[i]) & (log_mass < bin_edges[i + 1])
                if gcount(in_bin) >= 10:
                    percentiles[:, i] = gpercentile(H2Fraction[in_bin], [16, 50, 84])
            ax.fill_between(bin_centers, percentiles[0], percentiles[2], color='steelblue', alpha=0.3,
                            lw=0, label=r'SAGE26 $1\sigma$ (16th-84th)')
            ax.plot(bin_centers, percentiles[1], color='steelblue', lw=2.5, label='SAGE26 median')

            # The observations are median log(MH2/M*) and log(MHI/M*), so f_H2 = r / (1 + r)
            # with r their ratio. Bars: the 1-sigma scatters of the two in quadrature, as if
            # independent.
            def plot_observed_fraction(mass, h2, h2_down, h2_up, hi, hi_down, hi_up, **kwargs):
                fraction = lambda log_r: 1.0 / (1.0 + 10.0 ** -log_r)
                log_r = h2 - hi
                mid = fraction(log_r)
                yerr = [mid - fraction(log_r - np.hypot(h2_down, hi_up)),
                        fraction(log_r + np.hypot(h2_up, hi_down)) - mid]
                _, _, bars = ax.errorbar(mass + imf_shift('chabrier'), mid, yerr=yerr, ms=7, elinewidth=1.2,
                                         ls='none', zorder=5, **kwargs)
                bars[0].set_alpha(0.4)

            # xGASS (Catinella+18) and xCOLD GASS (Saintonge+17), non-detections at their upper
            # limits. Columns 3 and 4 are offsets from the median. The last bin is left out:
            # its medians are non-detections.
            try:
                h2 = np.loadtxt(os.path.join(DataDir, 'Gas', 'MolecularGasRatio_NonDetEQUpperLimits.dat'))[:-1]
                hi = np.loadtxt(os.path.join(DataDir, 'Gas', 'HIGasRatio_NonDetEQUpperLimits.dat'))[:-1]
                plot_observed_fraction(h2[:, 0], *h2[:, 1:].T, *hi[:, 1:].T, fmt='s', color='k',
                                       label='xGASS + xCOLD GASS')
            except Exception as e:
                print(f"Warning: Could not load the xGASS gas ratios: {e}")

            # Calette+18, by type. Columns 3 and 4 are the 1-sigma bounds. HI is interpolated
            # to the masses of the H2 points.
            for kind, name, colour, marker in (('LTGs', 'late types', 'royalblue', 'o'),
                                               ('ETGs', 'early types', 'firebrick', 'D')):
                try:
                    h2 = np.loadtxt(os.path.join(DataDir, 'Gas', f'RH2-Mstars_Callette18-{kind}.dat'))
                    hi = np.loadtxt(os.path.join(DataDir, 'Gas', f'RHI-Mstars_Callette18-{kind}.dat'))
                    hi = np.array([np.interp(h2[:, 0], hi[:, 0], hi[:, k]) for k in (1, 2, 3)])
                    plot_observed_fraction(h2[:, 0], h2[:, 1], h2[:, 1] - h2[:, 2], h2[:, 3] - h2[:, 1],
                                           hi[0], hi[0] - hi[1], hi[2] - hi[0], fmt=marker, color=colour,
                                           mfc='white', label=f'Calette+18 {name}')
                except Exception as e:
                    print(f"Warning: Could not load the Calette+18 {kind} gas ratios: {e}")

            ax.set_xlabel(r'$\log_{10} M_{\rm stars}\ (M_{\odot})$')
            ax.set_ylabel(r'$f_{\rm H_2} = M_{\rm H_2} / (M_{\rm HI} + M_{\rm H_2})$')
            ax.set_xlim(8.0, 12.0)
            ax.set_ylim(0.0, 1.0)
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10)

            outputFile = OutputDir + 'H2_fraction_vs_stellar_mass' + OutputFormat
            plt.savefig(outputFile, dpi=150)
            print('Saved file to', outputFile, '\n')
            plt.close()

        #--------------------------------------------------------

        # Galaxy light, if the run wrote it (MentariSEDOn)


    def _plot_28():
        gals.clear(globals())

        global SED_PROBE
        all_sed = bcast(find_sed_files(file_list, Snapshot) if IS_ROOT else None)    # rank 0 checks them all
        SedFiles = [all_sed[file_list.index(f)] for f in rank_files] if all_sed else []
        if not all_sed:
            print('No SED files for this run (MentariSEDOn): no SED figures\n')
        else:
            SED_PROBE = all_sed[0]    # for what the files hold
            print('Plotting the galaxy light (SED files)')
            z0 = redshift is not None and redshift < SED_Z0
            with plt.rc_context({'font.size': 11}):
                sed_luminosity_functions(SedFiles, Snapshot, z0, volume, Hubble_h)
                sed_infrared_luminosity_functions(SedFiles, Snapshot, z0, volume)
                sed_colours(SedFiles, Snapshot, z0, Hubble_h)
                sed_spectra(SedFiles, Snapshot)


    run_plots([_plot_01, _plot_02, _plot_03, _plot_04, _plot_05, _plot_06, _plot_07, _plot_08, _plot_09, _plot_10, _plot_11, _plot_12, _plot_13, _plot_14, _plot_15, _plot_16, _plot_17, _plot_18, _plot_19, _plot_20, _plot_21, _plot_22, _plot_23, _plot_24, _plot_25, _plot_26, _plot_27, _plot_28])

    report_missing_fields()
