#!/usr/bin/env python
"""
allresults-compare.py -- allresults-local and allresults-history for several models at once.

Every model listed in MODELS below is drawn on the same figures: as one line each on the
line plots, and as one set of points each (or one panel each, where the points are already
coloured by a third quantity) on the scatter plots. The particle-length, Mvir and sSFR cuts
and the model colours are all set in the USER OPTIONS block.

Usage:
    python plotting/allresults-compare.py              # local + history plots
    python plotting/allresults-compare.py --local      # z=0 (single-snapshot) plots only
    python plotting/allresults-compare.py --history    # redshift-evolution plots only
    python plotting/allresults-compare.py --model output/uchuu Uchuu -o output/uchuu/plots
                                                       # models from the command line

Reads:  <dir>/model_*.hdf5 for each entry in MODELS (or each --model)
Writes: OUTPUT_DIR/*.png (one file per diagnostic figure)

Memory: a field is read when a plot first asks for it and dropped once that plot is done,
so the peak is the few fields of the largest plot (at most ~4 per snapshot), not every
field of the output. Large boxes (Uchuu, Shin-Uchuu) run whole on one node this way;
see run_allresults.slurm.
"""

import argparse
import builtins
import glob
import os
import re
import atexit
import collections
import pickle
import resource
import subprocess
import sys
import time
import warnings

import h5py as h5
from multiprocessing import shared_memory
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy import interpolate
from scipy.stats import gaussian_kde, stats

warnings.filterwarnings("ignore")

# ========================== USER OPTIONS ==========================

# One entry per model. 'dir' is an output directory (or a model_*.hdf5 glob); a relative
# path is taken from the SAGE26 top directory. 'color' and 'ls' are optional and override
# the automatic choice below for that model only.
MODELS = [
    {'dir': 'output/millennium/',          'label': 'SAGE26 Millennium'},
    {'dir': 'output/millennium_vanilla',  'label': 'SAGE16 Millennium'},]

OUTPUT_DIR = 'output/compare_plots/'    # relative to the SAGE26 top directory
DATA_DIR = None                         # None -> <script_dir>/../data

# Galaxy selection, applied to every model, every snapshot and every plot
PARTICLE_LEN_CUT = 20       # keep galaxies whose halo has Len >= this many particles
MVIR_CUT = 0.0              # keep galaxies with Mvir >= this [Msun] (0 = no cut)
sSFRcut = -11.0             # log10 sSFR [yr^-1] dividing quiescent from star forming

# Model colours: 'colors' takes MODEL_COLORS in order; 'cmap' samples MODEL_CMAP evenly
# across CMAP_RANGE, one colour per model.
COLOR_MODE = 'colors'
MODEL_COLORS = ['black', 'firebrick', 'dodgerblue', 'darkorange', 'forestgreen', 'purple']
MODEL_CMAP = 'viridis'
CMAP_RANGE = (0.0, 0.85)
# Used to tell the models apart on plots whose colours already mean something else
# (redshift bins, gas phases, regimes, ...)
MODEL_LINESTYLES = ['-', '--', ':', '-.']

# Snapshots: None -> each model's latest (local) / full range (history)
LOCAL_SNAP = None
FIRST_SNAP = None
LAST_SNAP = None

whichimf = 1        # 0=Salpeter; 1=Chabrier
dilute = 100000    # Most points per scatter plot (a fixed, property-ordered draw when there are more)
dilute_kde = 7500  # Points in scatter plots coloured by a density estimate (its cost grows as points squared)
max_points = 100000 # Most points per model on a scatter plot that otherwise draws every galaxy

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

# Offset in dex of each IMF's stellar masses above the Chabrier (2003) scale.
# Kroupa (2001) sits 0.04 dex above Chabrier -- the value the Tremonti04, MMAdrews13
# and MMR-Kewley08 headers themselves quote -- and Salpeter 0.24 dex above.
# paper1_plots.py and paper2_plots.py carry the same numbers in IMF_TO_CHABRIER_DEX; keep them in step.
_IMF_ABOVE_CHABRIER_DEX = {
    'chabrier': 0.00,
    'kroupa': 0.04,
    'salpeter': 0.24,
    'diet-salpeter': 0.09,
}


def imf_shift(native):
    """Dex to add to a log10 stellar mass measured with the *native* IMF to put it on the
    IMF selected by whichimf."""
    target = 'salpeter' if whichimf == 0 else 'chabrier'
    return _IMF_ABOVE_CHABRIER_DEX[target] - _IMF_ABOVE_CHABRIER_DEX[native]


# Fields stored in code mass units (1e10 Msun/h); Model.get returns them in Msun
MASS_FIELDS = {
    'CentralMvir', 'Mvir', 'StellarMass', 'MetalsStellarMass', 'BulgeMass', 'BlackHoleMass',
    'ColdGas', 'MetalsColdGas', 'MetalsEjectedMass', 'HotGas', 'MetalsHotGas', 'EjectedMass',
    'CGMgas', 'MetalsCGMgas', 'IntraClusterStars', 'MergerBulgeMass', 'InstabilityBulgeMass',
    'H2gas', 'H1gas', 'infallMvir', 'infallStellarMass', 'MetalsBulgeMass',
    'MetalsIntraClusterStars',
}

SOLAR_MASS_G = 1.989e33     # solar mass [g], as in src/macros.h
CM_PER_KPC = 3.085678e21    # [cm per kpc], CM_PER_MPC / 1e3 in src/macros.h

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOP_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '..'))

OutputDir = None    # set in main
DataDir = None      # set in main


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

    if not linked:
        print(f"  Warning: {filepath} contains no snapshots; skipping it")
    return linked


def resolve_input_files(pattern):
    """Turn a directory, file, glob or bare prefix into a sorted, de-duplicated file list."""
    if os.path.isdir(pattern):
        matches = glob.glob(os.path.join(pattern, 'model_*.hdf5'))
        if not matches:  # some runs write a single unnumbered model file
            matches = glob.glob(os.path.join(pattern, '*.hdf5'))
    elif glob.has_magic(pattern):
        matches = glob.glob(pattern)
    elif os.path.isfile(pattern):
        matches = [pattern]
    else:
        matches = glob.glob(pattern + '*.hdf5')

    files = []
    for m in matches:
        if os.path.isfile(m):
            files.extend(_expand_master(m))

    # De-duplicate on the resolved path -- VolumeFraction is summed over the list
    seen = set()
    unique = []
    for f in sorted(files, key=_natural_key):
        key = os.path.realpath(f)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def read_simulation_params(filepath):
    """Read simulation parameters from an HDF5 file header."""
    params = {}
    with h5.File(filepath, 'r') as f:
        sim = f['Header/Simulation']
        params['Hubble_h'] = float(sim.attrs['hubble_h'])
        params['BoxSize'] = float(sim.attrs['box_size'])
        params['Omega'] = float(sim.attrs['omega_matter'])
        params['OmegaLambda'] = float(sim.attrs['omega_lambda'])
        params['PartMass'] = float(sim.attrs['particle_mass'])

        runtime = f['Header/Runtime']
        params['VolumeFraction'] = float(runtime.attrs['frac_volume_processed'])
        params['BaryonFrac'] = float(runtime.attrs['BaryonFrac'])
        params['MShockMsun'] = float(runtime.attrs['MShockMsun'])
        params['UnitMass_Msun'] = float(runtime.attrs['UnitMass_in_g']) / SOLAR_MASS_G
        params['UnitLength_kpc'] = float(runtime.attrs['UnitLength_in_cm']) / CM_PER_KPC

        params['redshifts'] = np.array(f['Header/snapshot_redshifts'])

        snap_numbers = sorted(int(k.replace('Snap_', '')) for k in f.keys() if k.startswith('Snap_'))
        params['available_snapshots'] = snap_numbers
    return params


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


def sed_plot_counts(ax, counts, edges, volume, **kwargs):
    """log10 of the number density per unit of values, from their counts in the bins, where there are galaxies."""
    w = counts > 0
    ax.plot(0.5 * (edges[1:] + edges[:-1])[w], np.log10(counts[w] / volume / np.diff(edges)[w]), **kwargs)


def sed_driver_mags(band):
    """The magnitudes of the GAMA points drawn by sed_plot_driver."""
    mag, phi = np.loadtxt(os.path.join(DataDir, 'lf2', SED_DRIVER[band][1]))[:, :2].T
    return mag[phi > 0]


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


def model_colors(n):
    """One colour per model, from MODEL_COLORS or sampled from MODEL_CMAP (COLOR_MODE)."""
    if COLOR_MODE == 'cmap':
        if n == 1:
            return [plt.get_cmap(MODEL_CMAP)(CMAP_RANGE[0])]
        return list(plt.get_cmap(MODEL_CMAP)(np.linspace(CMAP_RANGE[0], CMAP_RANGE[1], n)))
    if COLOR_MODE == 'colors':
        if n > len(MODEL_COLORS):
            sys.exit(f"Error: {n} models but only {len(MODEL_COLORS)} MODEL_COLORS; add more "
                     f"or set COLOR_MODE = 'cmap'")
        return MODEL_COLORS[:n]
    sys.exit(f"Error: COLOR_MODE must be 'colors' or 'cmap', not {COLOR_MODE!r}")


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


FILE_INDEX = 0        # index, in its model's file list, of the file being read
ROW_OFFSET = 0        # row in that file (at the snapshot being read) of the first galaxy of the piece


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


class MissingField(Exception):
    """A model's output does not carry a field a plot asked for."""

    def __init__(self, model, field):
        super().__init__(f"{model.label!r} has no field {field!r}")
        self.model = model
        self.field = field


class Model:
    """
    One SAGE26 run: its files, cosmology, style, and cut galaxy properties.

    The files are read one at a time: start_file(path) points the model at one of them, and
    get(snap, field) returns that field for its galaxies that pass PARTICLE_LEN_CUT and
    MVIR_CUT at that snapshot, with the MASS_FIELDS converted to Msun. Every other field
    comes back in its stored units. Arrays are cached until clear(), so asking twice costs
    nothing. A field the output does not carry raises MissingField, and run_plots then
    leaves this model out of that figure.
    """

    def __init__(self, spec, color, ls):
        self.label = spec['label']
        path = spec['dir'] if os.path.isabs(spec['dir']) else os.path.join(TOP_DIR, spec['dir'])
        self.files = bcast(resolve_input_files(path) if IS_ROOT else None)    # every file (headers)
        if not self.files:
            sys.exit(f"Error: no model files found for {self.label!r} at {path}")
        self.color = spec.get('color', color)
        self.ls = spec.get('ls', ls)

        params = bcast(read_simulation_params(self.files[0]) if IS_ROOT else None)    # rank 0 reads the headers
        self.Hubble_h = params['Hubble_h']
        self.BoxSize = params['BoxSize']
        self.Omega = params['Omega']
        self.OmegaLambda = params['OmegaLambda']
        self.PartMass = params['PartMass']
        self.BaryonFrac = params['BaryonFrac']
        self.MShockMsun = params['MShockMsun']
        self.UnitMass_Msun = params['UnitMass_Msun']      # code mass unit in Msun/h
        self.UnitLength_kpc = params['UnitLength_kpc']    # code length unit in kpc/h
        self.redshifts = params['redshifts']
        self.available_snapshots = params['available_snapshots']
        self.VolumeFraction = bcast(sum(read_simulation_params(f)['VolumeFraction'] for f in self.files)
                                    if IS_ROOT else None)
        self.volume = (self.BoxSize / self.Hubble_h)**3.0 * self.VolumeFraction

        self.local_snap = LOCAL_SNAP if LOCAL_SNAP is not None else max(self.available_snapshots)
        if self.local_snap not in self.available_snapshots:
            sys.exit(f"Error: snapshot {self.local_snap} not in {self.label!r}")
        first = FIRST_SNAP if FIRST_SNAP is not None else min(self.available_snapshots)
        last = LAST_SNAP if LAST_SNAP is not None else max(self.available_snapshots)
        self.history_snaps = [s for s in self.available_snapshots if first <= s <= last]
        self.FirstSnap = min(self.history_snaps)
        self.LastSnap = max(self.history_snaps)

        fields = None
        if IS_ROOT:
            with h5.File(self.files[0], 'r') as f:
                fields = set(f[f'Snap_{max(self.available_snapshots)}'].keys())
        self.fields = bcast(fields)
        # this rank's share of the files, the same at every snapshot (SAGE26 writes each tree's
        # galaxies to one file), and the SED files beside them (rank 0 checks them all)
        self.rank_files = assign_pieces(self.files, [f'Snap_{s}' for s in self.available_snapshots])
        all_sed = bcast(find_sed_files(self.files, f'Snap_{self.local_snap}') if IS_ROOT else None)
        self.has_sed = bool(all_sed)
        self.all_sed = all_sed or []
        SED_BESIDE.update(zip(self.files, self.all_sed))
        sed_fields = set()
        if IS_ROOT and all_sed:
            with h5.File(all_sed[0], 'r') as f:
                sed_fields = set(f[f'Snap_{self.local_snap}'].keys())
        self.sed_fields = bcast(sed_fields)

        self._cache = {}
        self.active = None    # the snapshot being read (set by run_plots)
        self._masks = {}
        self._mask_all = {}
        self.current = None        # the file being read
        self.current_sed = None    # and the SED file beside it

        print(f"  {self.label}: {len(self.files)} file(s), h = {self.Hubble_h}, "
              f"Omega_m = {self.Omega}, Omega_L = {self.OmegaLambda}, f_b = {self.BaryonFrac}, "
              f"box = {self.BoxSize} Mpc/h, volume fraction = {self.VolumeFraction}, "
              f"local snap = {self.local_snap} (z = {self.redshift(self.local_snap):.3f})")

    def redshift(self, snap):
        return self.redshifts[snap]

    def start_file(self, piece):
        """Read from this piece of a file (one of rank_files; None for none) from now on."""
        self.current = piece
        self.current_sed = (piece.on(self.all_sed[self.files.index(piece.path)])
                            if piece is not None and self.all_sed else None)
        self.clear()
        self._masks.clear()
        self._mask_all.clear()

    def clear(self):
        """Drop the fields read so far (get reads them again)."""
        self._cache.clear()
        self._masks.clear()
        self._mask_all.clear()

    def _read_raw(self, snap, field):
        return _read_field([self.current] if self.current else [], f'Snap_{snap}', field)[0]

    def _cache_for(self, snap):
        """The field cache: the snapshot being read (active), its fields shared by every
        figure until run_plots moves on."""
        return self._cache

    def _other_snap(self, snap, field, sed=False):
        """
        A field at a snapshot other than the one being read: no galaxies (that snapshot's
        turn comes, so a figure adding up over snapshots counts each once).
        """
        layout = None if sed or self.current is None else _layout(self.current.path, f'Snap_{snap}')
        dtype = layout[field][1] if layout and field in layout else np.float32
        return np.zeros(0, dtype=np.float32 if sed or np.issubdtype(dtype, np.floating) else dtype)

    def mask(self, snap):
        """Boolean mask of the galaxies at snap that pass the particle-length and Mvir cuts."""
        if snap != self.active:
            return np.zeros(0, dtype=bool)
        if snap not in self._masks:
            # GalaxyIndex is always written; the cuts use Len and Mvir when the output has them
            keep = np.ones(len(self._read_raw(snap, 'GalaxyIndex')), dtype=bool)
            if MVIR_CUT > 0:
                if 'Mvir' not in self.fields:
                    raise MissingField(self, 'Mvir')
                keep &= self._read_raw(snap, 'Mvir') * self.UnitMass_Msun / self.Hubble_h >= MVIR_CUT
            if 'Len' in self.fields:
                keep &= self._read_raw(snap, 'Len') >= PARTICLE_LEN_CUT
            self._masks[snap] = keep
            self._mask_all[snap] = bool(keep.all())
        return self._masks[snap]

    def _apply_mask(self, snap, data):
        """data for the galaxies that pass the cuts (data itself when every galaxy does)."""
        keep = self.mask(snap)
        return data if self._mask_all[snap] else data[keep]

    def get(self, snap, field):
        if field not in self.fields:
            raise MissingField(self, field)
        if snap != self.active:
            return self._other_snap(snap, field)
        key = (snap, field)
        cache = self._cache_for(snap)
        if key not in cache:
            data = self._read_raw(snap, field)
            if data.size == 0:
                cache[key] = data
            else:
                data = self._apply_mask(snap, data)
                if field in MASS_FIELDS:
                    # in place (the same values as data * UnitMass_Msun / Hubble_h, no copies)
                    data *= self.UnitMass_Msun
                    data /= self.Hubble_h
                cache[key] = data
            if isinstance(cache[key], np.ndarray):
                cache[key].flags.writeable = False    # shared by every figure: none may change it
        return cache[key]

    def get_sed(self, snap, field):
        """As get, from the SED files (one value per galaxy), in their stored units."""
        if field not in self.sed_fields:
            raise MissingField(self, field)
        if snap != self.active:
            return self._other_snap(snap, field, sed=True)
        key = (snap, 'SED', field)
        cache = self._cache_for(snap)
        if key not in cache:
            data = _read_field([self.current_sed] if self.current_sed else [], f'Snap_{snap}',
                               field)[0].astype(float)    # as plotted before
            cache[key] = self._apply_mask(snap, data) if data.size else data
        return cache[key]

    def rows(self, snap, w):
        """The rows in the current file of the galaxies w (indices as in get)."""
        return np.flatnonzero(self.mask(snap))[w] + self.current.rows(f'Snap_{snap}')[0]

    def get_spectra(self, snap, file_index, rows):
        """
        Wavelengths, and the spectra with and without dust of the galaxies at these rows of
        these files (indices into files): read by the caller alone, from any file.
        """
        for field in ('Wavelength', 'Spectrum', 'SpectrumYoung', 'SpectrumOld'):
            if field not in self.sed_fields:
                raise MissingField(self, field)
        dusty, stars, wave = [], [], None
        file_index, rows = np.asarray(file_index, dtype=np.int64), np.asarray(rows, dtype=np.int64)
        for k in np.unique(file_index):
            with h5.File(self.all_sed[k], 'r') as f:
                group = f[f'Snap_{snap}']
                wave = group['Wavelength'][:]
                here = np.sort(rows[file_index == k])
                dusty.append(group['Spectrum'][here])
                stars.append(group['SpectrumYoung'][here] + group['SpectrumOld'][here])
        if not dusty:
            return wave, np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)
        return wave, np.concatenate(dusty), np.concatenate(stars)


def model_legend_handles(models, lw=2, linestyles=False):
    """Legend entries naming each model: its colour, or its linestyle in black."""
    if linestyles:
        return [Line2D([], [], color='k', ls=m.ls, lw=lw, label=m.label) for m in models]
    return [Line2D([], [], color=m.color, ls='-', lw=lw, label=m.label) for m in models]


def model_panels(models, ncols_max=3, panel_size=(6.5, 5.5), **kwargs):
    """
    Figure with one panel per model, for scatter plots already coloured by a third quantity.
    Returns (fig, axes) with axes a flat list, one per model; unused panels are hidden.
    """
    n = len(models)
    ncols = min(n, ncols_max)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             squeeze=False, **kwargs)
    axes = list(axes.flat)
    for ax in axes[n:]:
        ax.set_visible(False)
    for ax, m in zip(axes, models):
        ax.set_title(m.label)
    return fig, axes[:n]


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


def run_plots(plots, models):
    """
    plots: functions of the models returning (add, draw), or (add, draw, between, add2) for a
    figure that reads the files twice. Each model's files (this rank's share) are read one
    at a time, and within each file one snapshot at a time (m.active): every figure's add(m)
    takes that snapshot's galaxies, so each field is read once, and they are dropped before
    the next snapshot. Then every figure is drawn, leaving out any model that lacks a field
    it needs. A figure that fails for any other reason is reported and skipped, so the rest
    still run (under MPI it stops the job instead: the other ranks could be waiting for the
    failed one).
    """
    parts = []
    for plot in plots:
        add, draw, *second = plot(models)
        parts.append({'plot': plot, 'add': add, 'draw': draw, 'missing': {}, 'failed': None,
                      'between': second[0] if second else None, 'add2': second[1] if second else None})

    def read_files(key, note):
        global FILE_INDEX, ROW_OFFSET
        for k_model, m in enumerate(models):
            snaps = range(0, max(max(m.history_snaps), m.local_snap) + 1)
            units = [(piece, f'Snap_{snap}') for piece in m.rank_files for snap in snaps
                     if _layout(piece.path, f'Snap_{snap}')]    # those with galaxies
            AHEAD = 3    # a snapshot of a piece is small: ask for the next three
            u = 0
            for k, piece in enumerate(m.rank_files):
                FILE_INDEX = m.files.index(piece.path)
                m.start_file(piece)
                for snap in snaps:    # each snapshot read once, for every figure
                    m.active = snap
                    if u < len(units) and units[u] == (piece, f'Snap_{snap}'):
                        READ_AHEAD.begin(*units[u], *[x for unit in units[u + 1:u + 1 + AHEAD] for x in unit])
                        u += 1
                    ROW_OFFSET = piece.rows(f'Snap_{snap}')[0] if _layout(piece.path, f'Snap_{snap}') else 0
                    for part in parts:
                        if part[key] is None or part['failed'] or k_model in part['missing']:
                            continue
                        try:
                            part[key](m)
                        except MissingField as exc:
                            part['missing'][k_model] = exc.field
                        except Exception as exc:
                            if NRANKS > 1:
                                raise
                            part['failed'] = f'{type(exc).__name__}: {exc}'
                    m.clear()
                m.active = None
                if IS_ROOT:
                    _builtin_print(f'  {m.label}: read piece {k + 1} of {len(m.rank_files)}{note} (rank 0)', flush=True)
            m.start_file(None)

    t0 = _clock()
    read_files('add', '')
    # a figure that needs a second look at the files (e.g. galaxies above a percentile found
    # in the first): between() sums up the first pass, then add2(m) sees every file again
    second = [part for part in parts if part['add2'] is not None and not part['failed']]
    if second:
        for part in second:
            part['between']()
        read_files('add2', ', second pass')
    READ_AHEAD.close()
    t_read_end = _clock()
    if NRANKS > 1:
        COMM.Barrier()    # (only to time the wait for the slowest task)
    t_draw_start = _clock()
    for part in parts:
        name = part['plot'].__name__
        missing = part['missing']
        if NRANKS > 1:
            missing = {k: f for d in COMM.allgather(missing) for k, f in d.items()}
        if part['failed']:
            print(f"  Skipping {name}: {part['failed']}\n")
            continue
        for k_model, field in sorted(missing.items()):
            print(f'  Leaving {models[k_model].label!r} out of {name}: no {field!r} in its output')
        use = [m for k_model, m in enumerate(models) if k_model not in missing]
        if not use:
            print(f'  Skipping {name}: no model has the fields it needs\n')
            continue
        try:
            part['draw'](use)
        except Exception as exc:
            if NRANKS > 1:
                raise
            print(f'  Skipping {name}: {type(exc).__name__}: {exc}\n')
        plt.close('all')
    report_timing(t0, t_read_end, t_draw_start, _clock())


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


def save_figure(name, fig=None, **kwargs):
    outputFile = OutputDir + name + OutputFormat
    (fig or plt.gcf()).savefig(outputFile, **kwargs)
    print('Saved file to', outputFile, '\n')
    plt.close('all')


def read_obs_data(obs_dir, filename):
    """Read observational data files"""
    filepath = os.path.join(obs_dir, filename)
    if not os.path.exists(filepath):
        print(f"  Warning: Observational data file {filename} not found at {filepath}")
        return None
    return np.loadtxt(filepath)


def find_snapshots_in_z_range(z_min, z_max, redshifts):
    """Find snapshot indices within redshift range"""
    return [i for i, z in enumerate(redshifts) if z_min <= z <= z_max]


# LOCAL PLOTS (single snapshot)
# ==================================================================

# ==================================================================
# Local (single-snapshot) plots, part A
# ==================================================================

def _component_label(models, i, text):
    """Label a coloured component on the first model only; the model legend names the rest."""
    if i > 0:
        return '_nolegend_'
    return f'{models[0].label} {text}' if len(models) == 1 else text


def _add_model_legend(ax, models, loc, linestyles=True):
    """Second legend naming the models, kept alongside the existing one."""
    if len(models) < 2:
        return
    ax.add_artist(ax.get_legend())
    leg = ax.legend(handles=model_legend_handles(models, linestyles=linestyles), loc=loc,
                    frameon=False)
    for t in leg.get_texts():
        t.set_fontsize('medium')


def _style_legend(leg):
    leg.draw_frame(False)  # Don't want a box frame
    for t in leg.get_texts():  # Reduce the size of the text
        t.set_fontsize('medium')
    return leg


def local_stellar_mass_function(models):
    hists = {m: (RangeHist(0.1), RangeHist(0.1), RangeHist(0.1)) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        SfrDisk = m.get(snap, 'SfrDisk')
        SfrBulge = m.get(snap, 'SfrBulge')
        w = np.where(StellarMass > 0.0)[0]
        mass = np.log10(StellarMass[w])
        sSFR = np.log10( (SfrDisk[w] + SfrBulge[w]) / StellarMass[w] )
        h_all, h_red, h_blu = hists[m]
        h_all.add(mass)
        h_red.add(mass[sSFR < sSFRcut])
        h_blu.add(mass[sSFR > sSFRcut])

    def draw(models):
        print('Plotting the stellar mass function, divided by sSFR')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        binwidth = 0.1  # mass function histogram bin width

        # Load GAMA morphological SMF data
        # Columns: log_M, E_HE, E_HE_err, cBD, cBD_err, dBD, dBD_err, D, D_err
        gama = np.genfromtxt(os.path.join(DataDir, 'smf', 'gama_smf_morph.ecsv'), comments='#', skip_header=1)
        gama_mass = gama[:, 0]
        gama_E_HE = gama[:, 1]
        gama_D = gama[:, 7]

        # Load Baldry et al. blue/red SMF data
        # Columns: SF_mass, SF_phi, Q_mass, Q_phi (all in log)
        baldry = np.genfromtxt(os.path.join(DataDir, 'morphology', 'baldry_blue_red.csv'), delimiter=',', skip_header=2)
        baldry_sf_mass = baldry[:, 0]
        baldry_sf_phi = baldry[:, 1]
        baldry_q_mass = baldry[:, 2]
        baldry_q_phi = baldry[:, 3]

        for i, m in enumerate(models):
            h_all, h_red, h_blu = hists[m]
            (counts, binedges) = h_all.total()
            xaxeshisto = binedges[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins
            (countsRED, binedges) = h_red.total(h_all.span)
            (countsBLU, binedges) = h_blu.total(h_all.span)

            volume = m.volume
            plt.plot(xaxeshisto, np.log10(counts / volume / binwidth), color='k', ls=m.ls, lw=4,
                     label=_component_label(models, i, 'Total'))
            plt.plot(xaxeshisto, np.log10(countsRED / volume / binwidth), color='firebrick', ls=m.ls, lw=4,
                     label=_component_label(models, i, 'Quiescent'))
            plt.plot(xaxeshisto, np.log10(countsBLU / volume / binwidth), color='dodgerblue', ls=m.ls, lw=4,
                     label=_component_label(models, i, 'Star Forming'))

        # Create shaded regions from observations (GAMA + Baldry combined)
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

        plt.fill_between(mass_grid, sf_lower, sf_upper, color='dodgerblue', alpha=0.3, edgecolor='none', label='Observations SF')
        plt.fill_between(mass_grid, q_lower, q_upper, color='firebrick', alpha=0.3, edgecolor='none', label='Observations Q')

        plt.axis([8, 12, -6, -1])
        ax.xaxis.set_major_locator(plt.MultipleLocator(1))
        ax.yaxis.set_major_locator(plt.MultipleLocator(1))

        plt.ylabel(r'$\log_{10}\ \phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$')
        plt.xlabel(r'$\log_{10} M_{\mathrm{*}}\ (M_{\odot})$')

        _style_legend(plt.legend(loc='lower left', numpoints=1, labelspacing=0.1))
        _add_model_legend(ax, models, 'upper right')

        plt.tight_layout()
        save_figure('StellarMassFunction')

    return add, draw


def local_baryonic_mass_function(models):
    hists = {m: (RangeHist(0.1), RangeHist(0.1), RangeHist(0.1)) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        ColdGas = m.get(snap, 'ColdGas')
        Type = m.get(snap, 'Type')
        w = np.where(StellarMass + ColdGas > 0.0)[0]
        mass = np.log10( (StellarMass[w] + ColdGas[w]) )
        h_all, h_cen, h_sat = hists[m]
        h_all.add(mass)
        h_cen.add(mass[Type[w] == 0])
        h_sat.add(mass[Type[w] >= 1])

    def draw(models):
        print('Plotting the baryonic mass function')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        binwidth = 0.1  # mass function histogram bin width

        # Bell et al. 2003 BMF (h=1.0 converted to the first model's h)
        Hubble_h = models[0].Hubble_h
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

        for i, m in enumerate(models):
            volume = m.volume
            h_all, h_cen, h_sat = hists[m]
            (counts, binedges) = h_all.total()
            xaxeshisto = binedges[:-1] + 0.5 * binwidth  # Set the x-axis values to be the centre of the bins
            (counts_centrals, binedges_centrals) = h_cen.total()
            xaxeshisto_centrals = binedges_centrals[:-1] + 0.5 * binwidth
            satellites = h_sat.total()
            if satellites is not None:
                (counts_satellites, binedges_satellites) = satellites
                xaxeshisto_satellites = binedges_satellites[:-1] + 0.5 * binwidth
            else:
                counts_satellites = np.array([])
                xaxeshisto_satellites = np.array([])

            # Overplot the model histograms
            plt.plot(xaxeshisto, counts / volume / binwidth, color='k', ls=m.ls,
                     label=_component_label(models, i, 'Model') if len(models) > 1 else 'Model')
            plt.plot(xaxeshisto_centrals, counts_centrals / volume / binwidth, color='b', ls=m.ls, lw=2,
                     label=_component_label(models, i, 'Centrals') if len(models) > 1 else 'Model - Centrals')
            if len(counts_satellites) > 0:
                plt.plot(xaxeshisto_satellites, counts_satellites / volume / binwidth, color='g', ls=m.ls, lw=1.5,
                         label=_component_label(models, i, 'Satellites') if len(models) > 1 else 'Model - Satellites')

        plt.yscale('log')
        plt.axis([8.0, 12.2, 1.0e-6, 1.0e-1])
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

        plt.ylabel(r'$\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$')  # Set the y...
        plt.xlabel(r'$\log_{10}\ M_{\mathrm{bar}}\ (M_{\odot})$')  # and the x-axis labels

        _style_legend(plt.legend(loc='lower left', numpoints=1, labelspacing=0.1))
        _add_model_legend(ax, models, 'upper right')

        plt.tight_layout()
        save_figure('BaryonicMassFunction')

    return add, draw


def local_gas_mass_function(models):
    hists = {m: (RangeHist(0.1), RangeHist(0.1), RangeHist(0.1)) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        ColdGas = m.get(snap, 'ColdGas')
        H2gas = m.get(snap, 'H2gas')
        H1gas = m.get(snap, 'H1gas')
        Type = m.get(snap, 'Type')
        w = np.where((ColdGas > 0.0) & (Type==0))[0]
        h_cold, h_h2, h_h1 = hists[m]
        h_cold.add(np.log10(ColdGas[w]))
        with np.errstate(divide='ignore'):
            h_h2.add(np.log10(H2gas[w]))
            h_h1.add(np.log10(H1gas[w]))  # read directly from model output

    def draw(models):
        print('Plotting the cold gas mass function')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        binwidth = 0.1  # mass function histogram bin width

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

        Hubble_h = models[0].Hubble_h
        ObrCold_xval = np.log10(10**(ObrCold[:, 0])  /Hubble_h/Hubble_h)
        ObrCold_yval = (10**(ObrCold[:, 1]) * Hubble_h*Hubble_h*Hubble_h)
        Zwaan_xval = np.log10(10**(Zwaan[:, 0]) /Hubble_h/Hubble_h)
        Zwaan_yval = (10**(Zwaan[:, 1]) * Hubble_h*Hubble_h*Hubble_h)
        ObrRaw_xval = np.log10(10**(ObrRaw[:, 0])  /Hubble_h/Hubble_h)
        ObrRaw_yval = (10**(ObrRaw[:, 1]) * Hubble_h*Hubble_h*Hubble_h)

        plt.plot(ObrCold_xval, ObrCold_yval, color='k', lw = 7, alpha=0.25, label='Obr. & Raw. 2009 (Cold Gas)')
        plt.plot(Zwaan_xval, Zwaan_yval, color='cyan', lw = 7, alpha=0.25, label='Zwaan et al. 2005 (HI)')
        plt.plot(ObrRaw_xval, ObrRaw_yval, color='magenta', lw = 7, alpha=0.25, label='Obr. & Raw. 2009 (H2)')

        for i, m in enumerate(models):
            volume = m.volume
            h_cold, h_h2, h_h1 = hists[m]
            (counts, binedges) = h_cold.total()
            xaxeshisto = binedges[:-1] + 0.5 * binwidth
            (counts_h2, binedges_h2) = h_h2.total(h_cold.span)
            xaxeshisto_h2 = binedges_h2[:-1] + 0.5 * binwidth
            (counts_h1, binedges_h1) = h_h1.total(h_cold.span)
            xaxeshisto_h1 = binedges_h1[:-1] + 0.5 * binwidth

            multi = len(models) > 1
            plt.plot(xaxeshisto_h2, counts_h2 / volume / binwidth, 'magenta', linestyle=m.ls,
                     label=_component_label(models, i, 'H2 Gas') if multi else 'Model - H2 Gas')
            plt.plot(xaxeshisto_h1, counts_h1 / volume / binwidth, 'cyan', linestyle=m.ls,
                     label=_component_label(models, i, 'HI Gas') if multi else 'Model - HI Gas')
            plt.plot(xaxeshisto, counts / volume / binwidth, color='k', linestyle=m.ls,
                     label=_component_label(models, i, 'Cold Gas') if multi else 'Model - Cold Gas')

        plt.yscale('log')
        plt.axis([8.0, 11.5, 1.0e-6, 1.0e-1])
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

        plt.ylabel(r'$\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{X}}\ (M_{\odot})$')  # and the x-axis labels

        _style_legend(plt.legend(loc='lower left', numpoints=1, labelspacing=0.1))
        _add_model_legend(ax, models, 'upper right')

        plt.tight_layout()
        save_figure('GasMassFunction')

    return add, draw


def local_baryonic_tully_fisher(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        ColdGas = m.get(snap, 'ColdGas')
        BulgeMass = m.get(snap, 'BulgeMass')
        Type = m.get(snap, 'Type')
        Vmax = m.get(snap, 'Vmax')
        w = np.where((Type == 0) & (StellarMass + ColdGas > 0.0) & (BulgeMass / StellarMass > 0.1) & (BulgeMass / StellarMass < 0.5))[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(Vmax[w]), np.log10(StellarMass[w] + ColdGas[w]))

    def draw(models):
        print('Plotting the baryonic TF relationship')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        for m in models:
            vel, mass = points[m].total()

            plt.scatter(vel, mass, marker='x', s=1, c=[m.color], alpha=0.9, label=f'{m.label} Sb/c galaxies')

        # overplot Stark, McGaugh & Swatters 2009 (assumes h=0.75? ... what IMF?)
        w = np.arange(0.5, 10.0, 0.5)
        TF = 3.94*w + 1.79
        TF_upper = TF + 0.26
        TF_lower = TF - 0.26

        plt.fill_between(w, TF_lower, TF_upper, color='blue', alpha=0.2)

        plt.ylabel(r'$\log_{10}\ M_{\mathrm{bar}}\ (M_{\odot})$')  # Set the y...
        plt.xlabel(r'$\log_{10}V_{max}\ (km/s)$')  # and the x-axis labels

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.axis([1.4, 2.9, 7.5, 12.0])

        _style_legend(plt.legend(loc='lower right', markerscale=6))

        plt.tight_layout()
        save_figure('BaryonicTullyFisher')

    return add, draw


def local_specific_star_formation_rate(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        SfrDisk = m.get(snap, 'SfrDisk')
        SfrBulge = m.get(snap, 'SfrBulge')
        w = np.where(StellarMass > 0.01)[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(StellarMass[w]), np.log10((SfrDisk[w] + SfrBulge[w]) / StellarMass[w]))

    def draw(models):
        print('Plotting the specific sSFR')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        for m in models:
            mass, sSFR = points[m].total()

            plt.scatter(mass, sSFR, marker='x', s=1, c=[m.color], alpha=0.9, label=f'{m.label} galaxies')

        # overplot dividing line between SF and passive
        w = np.arange(7.0, 13.0, 1.0)
        plt.plot(w, w/w*sSFRcut, 'b:', lw=2.0)

        plt.ylabel(r'$\log_{10}\ s\mathrm{SFR}\ (\mathrm{yr^{-1}})$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.axis([8.0, 12.0, -16.0, -8.0])

        _style_legend(plt.legend(loc='lower right', markerscale=6))

        plt.tight_layout()
        save_figure('SpecificStarFormationRate')

    return add, draw


def local_gas_fraction(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        ColdGas = m.get(snap, 'ColdGas')
        BulgeMass = m.get(snap, 'BulgeMass')
        w = np.where((StellarMass + ColdGas > 0.0) & (BulgeMass / StellarMass > 0.1) & (BulgeMass / StellarMass < 0.5))[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(StellarMass[w]), ColdGas[w] / (StellarMass[w] + ColdGas[w]))

    def draw(models):
        print('Plotting the gas fractions')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        for m in models:
            mass, fraction = points[m].total()

            plt.scatter(mass, fraction, marker='x', s=1, c=[m.color], alpha=0.9, label=f'{m.label} Sb/c galaxies')

        plt.ylabel(r'$\mathrm{Cold\ Mass\ /\ (Cold+Stellar\ Mass)}$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.axis([8.0, 12.0, 0.0, 1.0])

        _style_legend(plt.legend(loc='upper right', markerscale=6))

        plt.tight_layout()
        save_figure('GasFraction')

    return add, draw


def local_metallicity(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        ColdGas = m.get(snap, 'ColdGas')
        MetalsColdGas = m.get(snap, 'MetalsColdGas')
        Type = m.get(snap, 'Type')
        w = np.where((Type == 0) & (ColdGas / (StellarMass + ColdGas) > 0.1) & (StellarMass > mass_cut(1.0e8)))[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(StellarMass[w]), np.log10((MetalsColdGas[w]) / ColdGas[w] / 0.02) + 9.0)

    def draw(models):
        print('Plotting the metallicities')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        for m in models:
            mass, Z = points[m].total()

            plt.scatter(mass, Z, marker='x', s=1, c=[m.color], alpha=0.9, label=f'{m.label} galaxies')

        # Tremonti et al. 2004 - the primary observational reference
        try:
            tremonti_data = np.loadtxt(os.path.join(DataDir, 'metallicity', 'Tremonti04.dat'))
            tremonti_mass = tremonti_data[:, 0]
            tremonti_Z = tremonti_data[:, 1]
            tremonti_Z_err_low = tremonti_data[:, 2]
            tremonti_Z_err_high = tremonti_data[:, 3]
            # Tremonti+04 masses are Kroupa, per the file header.
            tremonti_mass_corrected = tremonti_mass + imf_shift('kroupa')
            ax.plot(tremonti_mass_corrected, tremonti_Z, '-', color='red', linewidth=1.5, alpha=0.7, label='Tremonti+04')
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
            # Tremonti+04 and Andrews & Martini+13 do.
            curti_mass = curti_data[:, 0] + imf_shift('kroupa')
            curti_Z = curti_data[:, 1]
            curti_Z_low = curti_data[:, 2]
            curti_Z_high = curti_data[:, 3]
            ax.plot(curti_mass, curti_Z, linestyle='-', color='blue', linewidth=2, label='Curti+20')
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

        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(1))

        plt.axis([8.0, 12.0, 8.0, 9.5])

        leg = _style_legend(plt.legend(loc='lower right'))
        for handle in leg.legend_handles[:len(models)]:  # model points are too small to see otherwise
            handle.set_sizes([30])

        plt.tight_layout()
        save_figure('Metallicity')

    return add, draw


def local_black_hole_bulge_relationship(models):
    points = {m: Points(dilute) for m in models}
    bh_counts = {m: Sum(2) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        BulgeMass = m.get(snap, 'BulgeMass')
        BlackHoleMass = m.get(snap, 'BlackHoleMass')
        w = np.where((BulgeMass > mass_cut(1.0e8)) & (BlackHoleMass > mass_cut(1.0e6)))[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(BulgeMass[w]), np.log10(BlackHoleMass[w]))
        BH = m.get(snap, 'BlackHoleMass')
        bh_counts[m].add([BH.size, np.count_nonzero(BH > 0)])

    def draw(models):
        print('Plotting the black hole-bulge relationship')

        plt.figure()  # New figure
        ax = plt.subplot(111)  # 1 plot on the figure

        for m in models:
            bulge, bh = points[m].total()

            plt.scatter(bulge, bh, marker='x', s=1, c=[m.color], alpha=0.9, label=f'{m.label} galaxies', zorder=10)

            # how many black holes are there in this plot?
            n_bh, n_bh_pos = (int(v) for v in bh_counts[m].total())
            print(f"{m.label}: number of model black holes plotted: {n_bh}")
            print(f"{m.label}: number of model black holes with mass > 0: {n_bh_pos}")

        # overplot Haring & Rix 2004
        w = 10. ** np.arange(20)
        BHdata = 10. ** (8.2 + 1.12 * np.log10(w / 1.0e11))
        plt.plot(np.log10(w), np.log10(BHdata), 'b-', label=r"Haring \& Rix 2004")

        # Observational points (h scaling from the first model)
        Hubble_h = models[0].Hubble_h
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

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.axis([8.0, 12.0, 6.0, 10.0])

        _style_legend(plt.legend(loc='upper left', markerscale=6))

        plt.tight_layout()
        save_figure('BlackHoleBulgeRelationship')

    return add, draw


def local_quiescent_fraction(models):
    groupscale = 12.5
    qf_edges = np.arange(mass_bins_from(9.5), 12.5, 0.1)
    qf = {m: {k: Hist(qf_edges) for k in ('all', 'allQ', 'cen', 'cenQ', 'sat', 'satQ', 'satQlo', 'satQhi')} for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        CentralMvir = m.get(snap, 'CentralMvir')
        Type = m.get(snap, 'Type')
        SfrDisk = m.get(snap, 'SfrDisk')
        SfrBulge = m.get(snap, 'SfrBulge')
        w = np.where(StellarMass > 0.0)[0]
        stars = np.log10(StellarMass[w])
        halo = np.log10(CentralMvir[w])
        galtype = Type[w]
        q = (SfrDisk[w] + SfrBulge[w]) / StellarMass[w] < 10.0**sSFRcut
        cen, sat = galtype == 0, galtype == 1
        for key, sel in (('all', None), ('allQ', q), ('cen', cen), ('cenQ', cen & q), ('sat', sat), ('satQ', sat & q),
                         ('satQlo', sat & q & (halo < groupscale)), ('satQhi', sat & q & (halo > groupscale))):
            qf[m][key].add(stars if sel is None else stars[sel])

    def draw(models):
        print('Plotting the quiescent fraction vs stellar mass')

        # One panel per model: the satellite lines already use linestyle for halo mass
        fig, axes = model_panels(models, sharex=True, sharey=True)

        for ax, m in zip(axes, models):
            n = {k: h.total() for k, h in qf[m].items()}
            Range = qf_edges
            Nbins = len(Range)

            def frac(top, bottom):
                return [top[i] / bottom[i] if bottom[i] > 0 else 0.0 for i in range(Nbins - 1)]

            Mass = [(Range[i] + Range[i+1]) / 2.0 for i in range(Nbins - 1)]
            Fraction = frac(n['allQ'], n['all'])
            CentralFraction = frac(n['cenQ'], n['cen'])
            SatelliteFraction = frac(n['satQ'], n['sat'])
            SatelliteFractionLo = frac(n['satQlo'], n['sat'])
            SatelliteFractionHi = frac(n['satQhi'], n['sat'])

            Mass = np.array(Mass)
            Fraction = np.array(Fraction)
            CentralFraction = np.array(CentralFraction)
            SatelliteFraction = np.array(SatelliteFraction)
            SatelliteFractionLo = np.array(SatelliteFractionLo)
            SatelliteFractionHi = np.array(SatelliteFractionHi)

            w = np.where(Fraction > 0)[0]
            ax.plot(Mass[w], Fraction[w], label='All')

            w = np.where(CentralFraction > 0)[0]
            ax.plot(Mass[w], CentralFraction[w], color='Blue', label='Centrals')

            w = np.where(SatelliteFraction > 0)[0]
            ax.plot(Mass[w], SatelliteFraction[w], color='Red', label='Satellites')

            w = np.where(SatelliteFractionLo > 0)[0]
            ax.plot(Mass[w], SatelliteFractionLo[w], 'r--', label='Satellites-Lo')

            w = np.where(SatelliteFractionHi > 0)[0]
            ax.plot(Mass[w], SatelliteFractionHi[w], 'r-.', label='Satellites-Hi')

            ax.set_xlabel(r'$\log_{10} M_{\mathrm{stellar}}\ (M_{\odot})$')  # Set the x-axis label

            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

            ax.axis([9.5, 12.5, 0.0, 1.05])

        axes[0].set_ylabel(r'$\mathrm{Quescient\ Fraction}$')  # Set the y-axis label
        _style_legend(axes[0].legend(loc='lower right'))

        plt.tight_layout()
        save_figure('QuiescentFraction', fig)

    return add, draw


def local_bulge_mass_fraction(models):
    mass_range_setup = np.arange(mass_bins_from(8.5)-0.25, 12.5+0.25, 0.5)
    stats = {m: (BinStats(mass_range_setup), BinStats(mass_range_setup)) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        BulgeMass = m.get(snap, 'BulgeMass')
        w = np.where(StellarMass > 0.0)[0]
        fBulge = BulgeMass[w] / StellarMass[w]
        mass = np.log10(StellarMass[w])
        stats[m][0].add(mass, fBulge)
        stats[m][1].add(mass, 1.0 - fBulge)

    def draw(models):
        print('Plotting the mass fraction of galaxies')

        plt.figure()
        ax = plt.subplot(111)

        binwidth = 0.5
        shift = binwidth/2.0
        mass_range = np.arange(mass_bins_from(8.5)-shift, 12.5+shift, binwidth)
        bins = len(mass_range)

        for k, m in enumerate(models):
            bulge_stats, disk_stats = stats[m]
            bulge_stats.total(); disk_stats.total()
            fBulge_ave = np.zeros(bins)
            fBulge_var = np.zeros(bins)
            fDisk_ave = np.zeros(bins)
            fDisk_var = np.zeros(bins)
            has = bulge_stats.n > 0
            fBulge_ave[:-1][has] = bulge_stats.mean()[has]
            fBulge_var[:-1][has] = bulge_stats.std()[has]**2
            fDisk_ave[:-1][has] = disk_stats.mean()[has]
            fDisk_var[:-1][has] = disk_stats.std()[has]**2

            multi = len(models) > 1
            w = np.where(fBulge_ave > 0.0)[0]
            plt.plot(mass_range[w]+shift, fBulge_ave[w], color='r', ls=m.ls,
                     label=_component_label(models, k, 'bulge') if multi else 'bulge')
            plt.fill_between(mass_range[w]+shift,
                fBulge_ave[w]+fBulge_var[w],
                fBulge_ave[w]-fBulge_var[w],
                facecolor='red', alpha=0.25)

            w = np.where(fDisk_ave > 0.0)[0]
            plt.plot(mass_range[w]+shift, fDisk_ave[w], color='k', ls=m.ls,
                     label=_component_label(models, k, 'disk stars') if multi else 'disk stars')
            plt.fill_between(mass_range[w]+shift,
                fDisk_ave[w]+fDisk_var[w],
                fDisk_ave[w]-fDisk_var[w],
                facecolor='k', alpha=0.25)

        plt.axis([8.5-shift, mass_range[bins-1], 0.0, 1.05])    # (lowered with resolution as the figure is saved)

        plt.ylabel(r'$\mathrm{Stellar\ Mass\ Fraction}$')  # Set the y...
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        _style_legend(plt.legend(loc='upper right', numpoints=1, labelspacing=0.1))
        _add_model_legend(ax, models, 'center right')

        plt.tight_layout()
        save_figure('BulgeMassFraction')

    return add, draw


def local_bulge_to_total(models):
    bt_edges = np.arange(mass_bins_from(8.5), 12.5 + 0.25, 0.25)
    stats = {m: (BinStats(bt_edges, value_range=(0.0, 1.0)), BinStats(bt_edges), BinStats(bt_edges)) for m in models}
    points = {m: Points(max_points) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        BulgeMass = m.get(snap, 'BulgeMass')
        MergerBulgeMass = m.get(snap, 'MergerBulgeMass')
        InstabilityBulgeMass = m.get(snap, 'InstabilityBulgeMass')
        w = np.where((StellarMass > 0.0) & (BulgeMass > 0.0))[0]
        mass = np.log10(StellarMass[w])
        BtoT = BulgeMass[w] / StellarMass[w]
        btot_stats, merger_stats, instab_stats = stats[m]
        btot_stats.add(mass, BtoT)
        merger_stats.add(mass, MergerBulgeMass[w] / StellarMass[w])
        instab_stats.add(mass, InstabilityBulgeMass[w] / StellarMass[w])
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, mass, BtoT)

    def draw(models):
        print('Plotting the bulge-to-total ratio')

        # One panel per model: the median, merger and instability lines already use linestyle
        fig, axes = model_panels(models, sharex=True, sharey=True)

        moffett = read_obs_data(os.path.join(DataDir, 'morphology'), 'Moffet16.dat')

        binwidth = 0.25
        bin_edges = np.arange(mass_bins_from(8.5), 12.5 + binwidth, binwidth)
        bin_centres = bin_edges[:-1] + binwidth / 2.0

        for ax, m in zip(axes, models):
            btot_stats, merger_stats, instab_stats = stats[m]
            btot_stats.total(); merger_stats.total(); instab_stats.total()

            BtoT_med = np.full(len(bin_centres), np.nan)
            BtoT_lo = np.full(len(bin_centres), np.nan)
            BtoT_hi = np.full(len(bin_centres), np.nan)
            merger_ave = np.full(len(bin_centres), np.nan)
            instab_ave = np.full(len(bin_centres), np.nan)

            enough = btot_stats.n >= 5    # too few galaxies for a meaningful percentile otherwise
            BtoT_med[enough] = btot_stats.percentile(50.0)[enough]
            BtoT_lo[enough] = btot_stats.percentile(16.0)[enough]
            BtoT_hi[enough] = btot_stats.percentile(84.0)[enough]
            merger_ave[enough] = merger_stats.mean()[enough]
            instab_ave[enough] = instab_stats.mean()[enough]

            good = np.isfinite(BtoT_med)
            ax.fill_between(bin_centres[good], BtoT_lo[good], BtoT_hi[good],
                facecolor='k', alpha=0.2, label='Model 16-84th percentile')
            ax.plot(bin_centres[good], BtoT_med[good], 'k-', lw=2, label='Model median')
            ax.plot(bin_centres[good], merger_ave[good], '--', color='firebrick', lw=1.5,
                label='Mean merger-driven')
            ax.plot(bin_centres[good], instab_ave[good], '-.', color='royalblue', lw=1.5,
                label='Mean instability-driven')

            pts_mass, pts_btot = points[m].total()   # medians above use every galaxy
            ax.scatter(pts_mass, pts_btot, color='k', s=0.5, zorder=10, alpha=0.45)  # points on top of lines

            # Moffett et al. (2016) GAMA bulge mass fractions
            if moffett is not None:
                obs_mass = moffett[:, 0] + imf_shift('chabrier')
                ax.errorbar(obs_mass, moffett[:, 1],
                    yerr=[moffett[:, 1] - moffett[:, 2], moffett[:, 3] - moffett[:, 1]],
                    fmt='o', ms=4, color='darkorange', mfc='darkorange', ecolor='darkorange',
                    elinewidth=1, capsize=2, zorder=5, label='Moffett et al. (2016)')

            ax.axis([8.5, 12.5, 0.0, 1.05])
            ax.set_xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')  # and the x-axis labels

        axes[0].set_ylabel(r'$M_{\mathrm{bulge}} / M_{\mathrm{stars}}$')  # Set the y...
        _style_legend(axes[0].legend(loc='upper left', numpoints=1, labelspacing=0.1))

        plt.tight_layout()
        save_figure('BulgeToTotal', fig)

    return add, draw


LOCAL_PLOTS_A = [
    local_stellar_mass_function,
    local_baryonic_mass_function,
    local_gas_mass_function,
    local_baryonic_tully_fisher,
    local_specific_star_formation_rate,
    local_gas_fraction,
    local_metallicity,
    local_black_hole_bulge_relationship,
    local_quiescent_fraction,
    local_bulge_mass_fraction,
    local_bulge_to_total,
]


# ------------------------------------------------------- local plots, part B

def _model_legend(ax, models, loc='best', **kwargs):
    """Add a second legend naming the models by linestyle, when there is more than one."""
    if len(models) > 1:
        first = ax.get_legend()
        leg = ax.legend(handles=model_legend_handles(models, linestyles=True), loc=loc,
                        frameon=False, **kwargs)
        if first is not None:
            ax.add_artist(first)
        return leg


def local_baryon_fraction(models):
    HaloBins = np.arange(mass_bins_from(11.0), 16.0 + 0.1, 0.1)
    reservoirs = ('StellarMass', 'ColdGas', 'HotGas', 'CGMgas', 'IntraClusterStars', 'BlackHoleMass', 'EjectedMass')
    halo_stats = {m: {name: BinStats(HaloBins) for name in reservoirs + ('Baryons',)} for m in models}
    mvir_stats = {m: BinStats(HaloBins) for m in models}

    def add(m):
        # Each reservoir summed over the galaxies of every halo (grouped by CentralGalaxyIndex; a
        # halo's galaxies are all in one file), as a fraction of its central's Mvir, by log Mvir.
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        Mvir = m.get(snap, 'Mvir')
        CentralGalaxyIndex = m.get(snap, 'CentralGalaxyIndex')
        cen = np.flatnonzero(m.get(snap, 'Type') == 0)
        if len(cen):
            cen_mvir = Mvir[cen]
            with np.errstate(divide='ignore'):
                log_mvir = np.log10(cen_mvir)
            mvir_stats[m].add(log_mvir, log_mvir)
            keys = np.unique(CentralGalaxyIndex)
            inverse = np.searchsorted(keys, CentralGalaxyIndex)
            halo_pos = np.searchsorted(keys, CentralGalaxyIndex[cen])    # each central's halo
            Baryons = None
            for name in reservoirs:
                arr = m.get(snap, name)
                halo_stats[m][name].add(log_mvir, np.bincount(inverse, weights=arr, minlength=len(keys))[halo_pos] / cen_mvir)
                Baryons = arr.copy() if Baryons is None else np.add(Baryons, arr, out=Baryons)
            halo_stats[m]['Baryons'].add(log_mvir, np.bincount(inverse, weights=Baryons, minlength=len(keys))[halo_pos] / cen_mvir)

    def draw(models):
        print('Plotting the average baryon fraction vs halo mass (can take time)')

        plt.figure()
        ax = plt.subplot(111)

        MinHalo, MaxHalo, Interval = mass_bins_from(11.0), 16.0, 0.1
        HaloBins = np.arange(MinHalo, MaxHalo + Interval, Interval)
        Nbins = len(HaloBins) - 1

        # (name, label, colour, linestyle in the single-model plot)
        components = [('Baryons', 'Total', 'k', '-'),
                      ('StellarMass', 'Stars', 'magenta', '--'),
                      ('ColdGas', 'Cold gas', 'blue', ':'),
                      ('HotGas', 'Hot gas', 'red', '-'),
                      ('CGMgas', 'Circumgalactic Medium', 'green', '-.'),
                      ('IntraClusterStars', 'Intracluster Stars', 'orange', '-.'),
                      ('BlackHoleMass', None, None, None),
                      ('EjectedMass', 'Ejected gas', 'yellow', '--')]

        for baryon_frac in sorted({m.BaryonFrac for m in models}):
            plt.axhline(y=baryon_frac, color='grey', linestyle='--', linewidth=1.0,
                        label='Baryon Fraction = {:.2f}'.format(baryon_frac))

        for k, m in enumerate(models):
            baryon_frac = m.BaryonFrac
            stats = halo_stats[m]
            for s in list(stats.values()) + [mvir_stats[m]]:
                s.total()
            good = np.flatnonzero(stats['Baryons'].n[:Nbins - 1] > 10)    # bins with more than 10 centrals
            MeanCentralHaloMass = mvir_stats[m].mean()[good]
            means = {name: s.mean()[good] for name, s in stats.items()}
            errs = {name: s.std()[good] / np.sqrt(s.n[good]) for name, s in stats.items()}

            print('  {}: total baryon fraction per halo mass bin (cosmic f_b = {:.3f}):'.format(m.label, baryon_frac))
            over_bins = 0
            for hm, bf in zip(MeanCentralHaloMass, means['Baryons']):
                flag = '  <-- ABOVE cosmic f_b' if bf > baryon_frac else ''
                if bf > baryon_frac:
                    over_bins += 1
                print('    log10(Mvir) = {:5.2f}   f_b = {:.4f}{}'.format(hm, bf, flag))
            if over_bins > 0:
                print('  WARNING: {} bin(s) exceed cosmic baryon fraction.'.format(over_bins))
            else:
                print('  All bins are below the cosmic baryon fraction.')

            for name, label, color, ls in components:
                if label is None:
                    continue
                lower = np.maximum(means[name] - errs[name], 1e-6)  # Prevent negative values on log scale
                plt.fill_between(MeanCentralHaloMass, lower, means[name] + errs[name], color=color, alpha=0.2)
                plt.plot(MeanCentralHaloMass, means[name], color=color,
                         linestyle=ls if len(models) == 1 else m.ls,
                         label=label if k == 0 else None)

        plt.xlabel(r'$\log_{10} M_{\mathrm{vir}}\ (M_{\odot})$')
        plt.ylabel(r'$\log_{10} \mathrm{Baryon\ Fraction}$')
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
        plt.axis([11.1, 15.0, 0.0, 0.2])

        leg = plt.legend(loc='upper right', numpoints=1, labelspacing=0.1, bbox_to_anchor=(1.0, 0.5))
        leg.draw_frame(False)
        for t in leg.get_texts():
            t.set_fontsize('medium')
        _model_legend(ax, models, loc='upper left')

        plt.tight_layout()
        save_figure('BaryonFraction')

    return add, draw


def local_mass_reservoir_scatter(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        Mvir = m.get(snap, 'Mvir')
        StellarMass = m.get(snap, 'StellarMass')
        w = np.where((m.get(snap, 'Type') == 0) & (Mvir > 0.0) & (StellarMass > 0.0))[0]
        with np.errstate(divide='ignore'):
            points[m].add(m.get(snap, 'GalaxyIndex')[w], w,
                          np.log10(Mvir[w]), np.log10(StellarMass[w]), np.log10(m.get(snap, 'ColdGas')[w]),
                          np.log10(m.get(snap, 'HotGas')[w]), np.log10(m.get(snap, 'EjectedMass')[w]),
                          np.log10(m.get(snap, 'IntraClusterStars')[w]), np.log10(m.get(snap, 'CGMgas')[w]))

    def draw(models):
        print('Plotting the mass in stellar, cold, hot, ejected, ICS reservoirs')

        fig, axes = model_panels(models, sharex=True, sharey=True)
        dilute_mass_reservoir = dilute
        for ax, m in zip(axes, models):
            HaloMass, StarsW, ColdW, HotW, EjectedW, ICSW, CGMW = points[m].total()
            with np.errstate(divide='ignore'):
                ax.scatter(HaloMass, StarsW, marker='x', s=0.3, c='w', alpha=0.5, label='Stars')
                ax.scatter(HaloMass, ColdW, marker='x', s=0.3, color='blue', alpha=0.5, label='Cold gas')
                ax.scatter(HaloMass, HotW, marker='x', s=0.3, color='red', alpha=0.5, label='Hot gas')
                ax.scatter(HaloMass, EjectedW, marker='x', s=0.3, color='green', alpha=0.5, label='Ejected gas')
                ax.scatter(HaloMass, ICSW, marker='x', s=0.3, color='yellow', alpha=0.5, label='Intracluster stars')
                ax.scatter(HaloMass, CGMW, marker='x', s=0.3, color='orange', alpha=0.5, label='CGM gas')

            ax.set_xlabel(r'$\log\ M_{\mathrm{vir}}\ (h^{-1}\ M_{\odot})$')
            ax.axis([10.0, 15.0, 7.5, 14.0])

        axes[0].set_ylabel(r'$\mathrm{stellar,\ cold,\ hot,\ ejected,\ CGM,\ ICS\ mass}$')
        leg = axes[0].legend(loc='upper left', markerscale=10)
        leg.draw_frame(False)
        for t in leg.get_texts():
            t.set_fontsize('medium')

        plt.tight_layout()
        save_figure('MassReservoirScatter', fig)

    return add, draw


def local_spatial_distribution(models):
    kde_points = {m: Points(dilute_kde) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        w = np.where((m.get(snap, 'Mvir') > 0.0) & (m.get(snap, 'StellarMass') > 1.0e9))[0]
        kde_points[m].add(m.get(snap, 'GalaxyIndex')[w], w, m.get(snap, 'Posx')[w], m.get(snap, 'Posy')[w], m.get(snap, 'Posz')[w])

    def draw(models):
        print('Plotting the spatial distribution of all galaxies')

        fig = plt.figure(figsize=(18, 5 * len(models)))

        for k, m in enumerate(models):
            BoxSize = m.BoxSize
            xx, yy, zz = kde_points[m].total()

            buff = BoxSize*0.1

            for j, (a, b, ylab, xlab) in enumerate([(xx, yy, 'x', 'y'), (xx, zz, 'x', 'z'), (yy, zz, 'y', 'z')]):
                ax = fig.add_subplot(len(models), 3, 3 * k + j + 1)
                ab = np.vstack([a, b])
                density = gaussian_kde(ab)(ab) if IS_ROOT else a    # (rank 0 holds the points)
                ax.scatter(a, b, marker='o', s=0.3, c=density, cmap='plasma', alpha=0.5)
                ax.axis([0.0-buff, BoxSize+buff, 0.0-buff, BoxSize+buff])
                ax.set_ylabel(r'$\mathrm{' + ylab + '}$')
                ax.set_xlabel(r'$\mathrm{' + xlab + '}$')
                if j == 1:
                    ax.set_title(m.label)

        # Set face color to black for all 2D plots
        for ax in fig.axes:
            ax.set_facecolor('black')
            ax.grid(False)
            ax.tick_params(axis='x', colors='w')
            ax.tick_params(axis='y', colors='w')

        plt.tight_layout()
        save_figure('SpatialDistribution', fig)

    return add, draw


def local_spatial_distribution_3d_box(models):
    kde_points = {m: Points(dilute_kde) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        w = np.where((m.get(snap, 'Mvir') > 0.0) & (m.get(snap, 'StellarMass') > 1.0e9))[0]
        kde_points[m].add(m.get(snap, 'GalaxyIndex')[w], w, m.get(snap, 'Posx')[w], m.get(snap, 'Posy')[w], m.get(snap, 'Posz')[w])

    def draw(models):
        print('Plotting the spatial distribution of all galaxies in 3D Box')

        fig, axes = model_panels(models, subplot_kw={'projection': '3d'})

        for ax, m in zip(axes, models):
            BoxSize = m.BoxSize
            xx, yy, zz = kde_points[m].total()

            xyz = np.vstack([xx,yy,zz])
            density = gaussian_kde(xyz)(xyz) if IS_ROOT else xx    # (rank 0 holds the points)
            ax.scatter(xx, yy, zz, s=0.3, c=density, cmap='plasma', alpha=0.8)

            # Draw the box edges
            points = np.array([[0,0,0], [BoxSize,0,0], [BoxSize,BoxSize,0], [0,BoxSize,0],
                               [0,0,BoxSize], [BoxSize,0,BoxSize], [BoxSize,BoxSize,BoxSize], [0,BoxSize,BoxSize]])
            edges = [[points[0], points[1]], [points[1], points[2]], [points[2], points[3]], [points[3], points[0]],
                     [points[4], points[5]], [points[5], points[6]], [points[6], points[7]], [points[7], points[4]],
                     [points[0], points[4]], [points[1], points[5]], [points[2], points[6]], [points[3], points[7]]]
            ax.add_collection3d(Line3DCollection(edges, colors='k'))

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

            ax.grid(False)
            ax.tick_params(axis='x', colors='k')
            ax.tick_params(axis='y', colors='k')
            ax.tick_params(axis='z', colors='k')

            ax.set_box_aspect([1,1,1])

        plt.tight_layout()
        save_figure('SpatialDistribution3D_Box', fig)

    return add, draw


def local_star_formation_rate(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        w2 = np.where(StellarMass > 0.01)[0]
        with np.errstate(divide='ignore'):
            points[m].add(m.get(snap, 'GalaxyIndex')[w2], w2, np.log10(StellarMass[w2]),
                          np.log10(m.get(snap, 'SfrDisk')[w2] + m.get(snap, 'SfrBulge')[w2]))

    def draw(models):
        print('Plotting the SFR')

        plt.figure()
        ax = plt.subplot(111)
        dilute_sfr = dilute
        for m in models:
            mass, log_sfr = points[m].total()

            with np.errstate(divide='ignore'):
                plt.scatter(mass, log_sfr, c=[m.color], marker='x', s=1, alpha=0.9, label=m.label)

        plt.ylabel(r'$\log_{10} \mathrm{SFR}\ (M_{\odot}\ \mathrm{yr^{-1}})$')
        plt.xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))

        plt.xlim(6.0, 12.2)
        plt.ylim(-5, 3)

        if len(models) > 1:
            plt.legend(loc='upper left', frameon=False, markerscale=10)

        plt.tight_layout()
        save_figure('StarFormationRate')

    return add, draw


def local_mass_loading_vs_vvir(models):
    points, n_sel = {m: Points(dilute) for m in models}, {m: Sum() for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        MassLoading = m.get(snap, 'MassLoading')
        w = np.where((m.get(snap, 'StellarMass') > 0.0) & (MassLoading > 0.0))[0]
        n_sel[m].add(len(w))
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(m.get(snap, 'Vvir')[w]), MassLoading[w])

    def draw(models):
        print('Plotting mass loading factor vs Vvir')

        plt.figure()
        plotted = False
        for m in models:
            log_vvir, mass_loading = points[m].total()
            if n_sel[m].total() == 0:
                print(f'  {m.label}: no galaxies with MassLoading > 0 (FIRE mass-loading mode off).')
                continue
            plt.scatter(log_vvir, mass_loading, c=[m.color], marker='x', s=1,
                        alpha=0.9, label=m.label)
            plotted = True

        if not plotted:
            print('  Skipping mass_loading_vs_vvir: no galaxies with MassLoading > 0 '
                  '(FIRE mass-loading mode off).\n')
            plt.close()
            return

        plt.xlabel(r'$\log_{10} V_{\mathrm{vir}}\ (\mathrm{km/s})$')
        plt.ylabel(r'$\eta_{\mathrm{reheat}} = \dot{M}_{\mathrm{reheat}} / \dot{M}_{\star}$')
        if len(models) > 1:
            plt.legend(loc='upper right', frameon=False, markerscale=10)

        plt.tight_layout()
        save_figure('mass_loading_vs_vvir')

    return add, draw


def local_stellar_vs_halo_mass_by_regime(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        Mvir = m.get(snap, 'Mvir')
        StellarMass = m.get(snap, 'StellarMass')
        w = np.where((Mvir > 0.0) & (StellarMass > 0.0))[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(Mvir[w]), np.log10(StellarMass[w]), m.get(snap, 'Regime')[w])

    def draw(models):
        print('Plotting stellar mass vs halo mass colored by regime')

        fig, axes = model_panels(models, sharex=True, sharey=True)

        for ax, m in zip(axes, models):
            log10_halo_mass, log10_stellar_mass, regime_values = points[m].total()

            cgm_regime = (regime_values == 0)
            hot_regime = (regime_values == 1)

            if np.any(cgm_regime):
                ax.scatter(log10_halo_mass[cgm_regime], log10_stellar_mass[cgm_regime],
                           c='blue', s=1, alpha=0.6, label='CGM Regime')
            if np.any(hot_regime):
                ax.scatter(log10_halo_mass[hot_regime], log10_stellar_mass[hot_regime],
                           c='red', s=1, alpha=0.6, label='Hot Regime')

            ax.set_xlabel(r'$\log_{10} M_{\mathrm{vir}}\ (M_{\odot})$')
            ax.set_xlim(10, 15)
            ax.set_ylim(8, 12)
            ax.legend(loc='upper left', frameon=False, markerscale=5)

        axes[0].set_ylabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$')
        plt.tight_layout()
        save_figure('stellar_vs_halo_mass_by_regime', fig)

    return add, draw


def local_plot_density_contours(ax, x, y, x_bins, y_bins, color, label, clip_above=None, clip_below=None):
    """Plot filled contours with 1, 2, 3 sigma levels"""
    from scipy.ndimage import gaussian_filter

    if gcount(x) < 10:
        return

    H, xedges, yedges = ghistogram2d(x, y, bins=[x_bins, y_bins])
    H = H.T  # Transpose for correct orientation

    H_smooth = gaussian_filter(H, sigma=1.5)

    y_centers = (yedges[:-1] + yedges[1:]) / 2
    if clip_above is not None:
        mask_2d = y_centers[:, np.newaxis] <= clip_above
        H_smooth = H_smooth * mask_2d
    if clip_below is not None:
        mask_2d = y_centers[:, np.newaxis] >= clip_below
        H_smooth = H_smooth * mask_2d

    sorted_H = np.sort(H_smooth.flatten())[::-1]
    sorted_H = sorted_H[sorted_H > 0]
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

    for i, (level, alpha) in enumerate(zip(levels, alphas)):
        if i == len(levels) - 1:
            ax.contourf(x_centers, y_centers, H_smooth,
                        levels=[level, H_smooth.max()],
                        colors=[color], alpha=alpha)
        else:
            ax.contourf(x_centers, y_centers, H_smooth,
                        levels=[level, levels[i+1] if i+1 < len(levels) else H_smooth.max()],
                        colors=[color], alpha=alpha)

    ax.contour(x_centers, y_centers, H_smooth,
               levels=levels, colors=color, linewidths=1.0, alpha=0.8)

    # contourf takes no legend label, so add an empty proxy patch for the legend
    ax.fill_between([], [], color=color, alpha=0.6, label=label)


def local_ssfr_vs_stellar_mass(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        StellarMass = m.get(snap, 'StellarMass')
        w2 = np.where(StellarMass > 0.0)[0]
        starformationrate = (m.get(snap, 'SfrDisk')[w2] + m.get(snap, 'SfrBulge')[w2])
        sSFR = np.full_like(starformationrate, -99.0)
        mask = (StellarMass[w2] > 0) & (starformationrate > 0)
        sSFR[mask] = np.log10(starformationrate[mask] / StellarMass[w2][mask])
        points[m].add(m.get(snap, 'GalaxyIndex')[w2], w2, np.log10(StellarMass[w2]), sSFR)

    def draw(models):
        print('Plotting specific SFR vs stellar mass')

        fig, axes = model_panels(models, panel_size=(10, 8), sharex=True, sharey=True)
        dilute_ssfr = dilute
        x_bins = np.linspace(mass_bins_from(8.0), 12.2, 100)
        y_bins = np.linspace(-13, -8, 100)

        for ax, m in zip(axes, models):
            mass, sSFR = points[m].total()

            sf_mask = (sSFR > sSFRcut) & (sSFR > -99.0)  # Star-forming
            q_mask = (sSFR <= sSFRcut) & (sSFR > -99.0)  # Quiescent

            if gcount(q_mask):
                local_plot_density_contours(ax, mass[q_mask], sSFR[q_mask], x_bins, y_bins,
                                            'firebrick', 'Quiescent', clip_above=sSFRcut)
            if gcount(sf_mask):
                local_plot_density_contours(ax, mass[sf_mask], sSFR[sf_mask], x_bins, y_bins,
                                            'dodgerblue', 'Star-forming', clip_below=sSFRcut)
            ax.axhline(y=sSFRcut, color='k', linestyle='--', linewidth=2,
                       label=f'sSFR cut = {sSFRcut}', zorder=10)

            ax.set_xlabel(r'$\log_{10} M_{\mathrm{stars}}\ (M_{\odot})$', fontsize=14)
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
            ax.set_xlim(8.0, 12.2)
            ax.set_ylim(-13, -8)
            ax.legend(loc='upper right', fontsize=12, frameon=False)

        axes[0].set_ylabel(r'$\log_{10} \mathrm{sSFR}\ (\mathrm{yr^{-1}})$', fontsize=14)
        plt.tight_layout()
        save_figure('specific_star_formation_rate', fig, dpi=150)

    return add, draw


def local_concentration_vs_mvir(models):
    points = {m: (Points(dilute), Points(dilute)) for m in models}
    mstar_range = {m: MinMax() for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        Type = m.get(snap, 'Type')
        Mvir = m.get(snap, 'Mvir')
        StellarMass = m.get(snap, 'StellarMass')
        Concentration = m.get(snap, 'Concentration')
        base = np.where((Concentration > 0) & (Mvir > 0) & (StellarMass > mass_cut(1.0e8)))[0]
        mstar_range[m].add(np.log10(StellarMass[base]))
        ids = m.get(snap, 'GalaxyIndex')
        for p, w in zip(points[m], (base[Type[base] == 0], base[Type[base] > 0])):
            p.add(ids[w], w, np.log10(Mvir[w]), Concentration[w], np.log10(StellarMass[w]))

    def draw(models):
        print('Plotting concentration vs Mvir colored by stellar mass (centrals & satellites)')

        fig, axes = plt.subplots(len(models), 2, figsize=(16, 7 * len(models)), sharey=True, squeeze=False)

        # Shared color limits across all models
        ranges = [mstar_range[m].total() for m in models]
        lows = [r[0] for r in ranges]
        highs = [r[1] for r in ranges]
        vmin = min(v for v in lows if np.isfinite(v))
        vmax = max(v for v in highs if np.isfinite(v))

        for row, m in zip(axes, models):
            snap = m.local_snap
            for ax, p, title in [(row[0], points[m][0], 'Centrals'), (row[1], points[m][1], 'Satellites')]:
                x_sel, c_sel, m_sel = p.total()
                sc = ax.scatter(x_sel, c_sel,
                                c=m_sel, s=3, alpha=0.4,
                                cmap='viridis', vmin=vmin, vmax=vmax, rasterized=True)
                ax.set_xlabel(r'$\log_{10} M_{\rm vir}\ [M_{\odot}]$', fontsize=14)
                ax.set_title(f'{m.label}: {title} — z = {m.redshift(snap):.2f}', fontsize=14)
                ax.set_xlim(9.5, 15.0)
                ax.set_ylim(0, 40)

            row[0].set_ylabel(r'Concentration $c$', fontsize=14)
            cbar = fig.colorbar(sc, ax=row[1], pad=0.02)
            cbar.set_label(r'$\log_{10} M_{\star}\ [M_{\odot}]$', fontsize=14)
            cbar.solids.set_alpha(1.0)

        plt.tight_layout()
        save_figure('concentration_vs_mvir', fig, dpi=150)

    return add, draw


def local_sfr_vs_halo_accretion_rate(models):
    points = {m: Points(dilute) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        SFR = m.get(snap, 'SfrDisk') + m.get(snap, 'SfrBulge')
        HaloAccretionRate = m.get(snap, 'mdot_cool') + m.get(snap, 'mdot_stream')
        w = np.where((m.get(snap, 'Type') == 0) & (SFR > 0.0) & (HaloAccretionRate > 0.0))[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(HaloAccretionRate[w]), np.log10(SFR[w]),
                      np.log10(np.maximum(m.get(snap, 'StellarMass')[w], 1.0)))

    def draw(models):
        print('Plotting SFR vs halo accretion rate')

        fig, axes = model_panels(models, sharex=True, sharey=True)

        for ax, m in zip(axes, models):
            snap = m.local_snap
            log_acc, log_sfr, log_mstar = points[m].total()
            sc = ax.scatter(log_acc, log_sfr, c=log_mstar, s=2, alpha=0.5,
                            cmap='viridis', rasterized=True)

            cbar = fig.colorbar(sc, ax=ax, pad=0.02)
            cbar.set_label(r'$\log_{10} M_{\star}\ [M_{\odot}]$')
            cbar.solids.set_alpha(1.0)

            x_ref = np.array([-4.0, 4.0])
            ax.plot(x_ref, x_ref, 'k--', lw=1.2, alpha=0.5, label='SFR = accretion rate')

            ax.set_xlabel(r'$\log_{10}\ \dot{M}_{\rm acc}\ (M_{\odot}\ \mathrm{yr}^{-1})$')
            ax.set_title(f'{m.label}: Centrals — z = {m.redshift(snap):.2f}')
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.25))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(0.25))
            ax.set_xlim(0.0, 4.0)
            ax.set_ylim(-6.0, 4.0)

            leg = ax.legend(loc='upper left')
            leg.draw_frame(False)
            for t in leg.get_texts():
                t.set_fontsize('medium')

        axes[0].set_ylabel(r'$\log_{10}\ \mathrm{SFR}\ (M_{\odot}\ \mathrm{yr}^{-1})$')
        plt.tight_layout()
        save_figure('sfr_vs_halo_accretion_rate', fig, dpi=150)

    return add, draw


def local_cooling_rate_vs_mvir(models):
    points = {m: Points(max_points) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        tcool = m.get(snap, 'CoolingRate')
        Mvir = m.get(snap, 'Mvir')
        w = np.where((m.get(snap, 'Type') == 0) & (Mvir > 0.0) & (tcool > 0.0) & (m.get(snap, 'Rvir') > 0.0))[0]
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, np.log10(Mvir[w]), tcool[w], m.get(snap, 'Regime')[w],
                      35.9 * m.get(snap, 'Vvir')[w]**2)

    def draw(models):
        print('Plotting cooling rate vs Mvir (centrals)')

        fig, axes = model_panels(models, sharex=True, sharey=True)

        for ax, m in zip(axes, models):
            snap = m.local_snap
            log_Mvir, tcool, Regime, Tvir = points[m].total()
            n_points = gcount(log_Mvir)

            print(f'  {m.label}: cooled gas rate vs Mvir sample stats:')
            if n_points > 0:
                if IS_ROOT:    # (rank 0 holds the points)
                    print(f'    cooled gas rate: {tcool.min():.2f} to {tcool.max():.2f}')
            else:
                print('    no positive cooled gas rates found; skipping statistics for this plot')

            cgm = Regime == 0
            hot = Regime == 1
            unclassified = ~(cgm | hot)
            if np.any(cgm):
                ax.scatter(log_Mvir[cgm], tcool[cgm], s=2, alpha=0.5,
                           color='tab:blue', label='CGM regime', rasterized=True)
            if np.any(hot):
                ax.scatter(log_Mvir[hot], tcool[hot], s=2, alpha=0.5,
                           color='tab:red', label='Hot regime', rasterized=True)
            if np.any(unclassified):
                temperature_points = ax.scatter(log_Mvir[unclassified], tcool[unclassified],
                                                s=2, alpha=0.5, c=Tvir[unclassified],
                                                cmap='viridis', norm=LogNorm(),
                                                label='Unclassified', rasterized=True)
                colorbar = fig.colorbar(temperature_points, ax=ax, pad=0.02)
                colorbar.set_label(r'$T_{\rm vir}$ (K)')
            ax.set_yscale('log')
            ax.set_xlabel(r'$\log_{10} M_{\rm vir}\ (M_{\odot})$')
            ax.legend(frameon=False, markerscale=5)

        axes[0].set_ylabel(r'$\mathrm{Cooling\ rate}\ (M_{\odot}\ \mathrm{Gyr}^{-1})$')
        save_figure('cooling_rate_vs_mvir', fig, dpi=150)

    return add, draw


def local_cgm_fraction_vs_mvir(models):
    points, cgm_range = {m: Points(max_points) for m in models}, {m: MinMax() for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        Mvir = m.get(snap, 'Mvir')
        with np.errstate(divide='ignore', invalid='ignore'):
            CGM_fraction = np.log10(m.get(snap, 'CGMgas') / (m.BaryonFrac * Mvir))
        cgm_range[m].add(CGM_fraction[np.isfinite(CGM_fraction)])
        pts = np.arange(len(CGM_fraction))
        with np.errstate(divide='ignore'):
            points[m].add(m.get(snap, 'GalaxyIndex'), pts, np.log10(Mvir), CGM_fraction)

    def draw(models):
        print('Plotting CGM fraction vs Mvir')

        plt.figure()
        ax = plt.subplot(111)

        for m in models:
            lo, hi = cgm_range[m].total()
            log_mvir, CGM_fraction = points[m].total()
            with np.errstate(divide='ignore', invalid='ignore'):
                print(f'  {m.label}: CGM fraction vs Mvir sample stats:')
                if np.isfinite(lo) or np.isnan(lo):
                    print(f'    CGM fraction: {lo:.4f} to {hi:.4f}')

                ax.scatter(log_mvir, CGM_fraction, s=2, alpha=0.5, color=m.color,
                           label=m.label, rasterized=True)

        ax.set_xlabel(r'$\log_{10} M_{\rm vir}\ (M_{\odot})$')
        ax.set_ylabel(r'$\log_{10}\ M_{\rm CGM} / (f_{\rm b} M_{\rm vir})$')
        ax.set_xlim(10.0, 12.0)
        ax.set_ylim(-2.5, 0.0)
        if len(models) > 1:
            ax.legend(frameon=False, markerscale=5)

        save_figure('cgm_fraction_vs_mvir', dpi=150)

    return add, draw


def local_ejection_efficiency_vs_vvir(models):
    points, n_sel = {m: Points(dilute) for m in models}, {m: Sum() for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        sfr = m.get(snap, 'SfrDisk') + m.get(snap, 'SfrBulge')
        MassLoading = m.get(snap, 'MassLoading')
        Vvir = m.get(snap, 'Vvir')
        w = np.where((sfr > 0.0) & (MassLoading > 0.0) & (Vvir > 0.0) & (m.get(snap, 'Mvir') > 0.0))[0]
        n_sel[m].add(len(w))
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, MassLoading[w], Vvir[w], sfr[w])

    def draw(models):
        print('Plotting ejection efficiency vs Vvir')

        plt.figure()
        ax = plt.subplot(111)

        # SAGE26 FIRE constants
        epsilon_disk = 2.9
        epsilon_halo = 0.3
        V_sn = 501.0  # km/s, characteristic supernova velocity

        plotted = False
        for m in models:
            MassLoading, Vvir, sfr = points[m].total()
            if n_sel[m].total() == 0:
                print(f'  {m.label}: no galaxies with SFR > 0, MassLoading > 0, and Vvir > 0.')
                continue
            reheat = MassLoading * sfr

            # Extract the pure scaling factor 'f' from eta_reheat (MassLoading)
            f_factor = MassLoading / epsilon_disk
            # Eq. 4: Feedback Energy (using f_factor, not MassLoading)
            E_fb = 0.5 * epsilon_halo * f_factor * sfr * (V_sn**2)
            # Eq. 5: Lifting Energy (using the full MassLoading / eta_reheat)
            E_lift = 0.5 * reheat * (Vvir**2)
            # Eq. 6: Ejected mass, which cannot be negative
            eject = np.maximum(0.0, (E_fb - E_lift) / (0.5 * Vvir**2))

            print(f'  {m.label}: ejection sample stats:')
            print(f'    Ejection energy: {gmin(eject):.4f} to {gmax(eject):.4f}')

            ejection_efficiency = (eject / sfr)
            print(f'    Ejection efficiency: {gmin(ejection_efficiency):.4f} to {gmax(ejection_efficiency):.4f}')

            with np.errstate(divide='ignore', invalid='ignore'):
                log_eff = np.log10(ejection_efficiency)
                ax.scatter(np.log10(Vvir), log_eff, s=2, alpha=0.5, color=m.color, rasterized=True)

                # Median line and 1-sigma shading
                bin_edges = np.arange(1.0, 3.0, 0.1)
                bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                digitized = np.digitize(np.log10(Vvir), bin_edges)
                medians = np.array([gmedian(log_eff[digitized == i]) for i in range(1, len(bin_edges))])
                stds = np.array([gstd(log_eff[digitized == i]) for i in range(1, len(bin_edges))])

            ax.fill_between(bin_centers, medians - stds, medians + stds, color=m.color, alpha=0.2, rasterized=True)
            ax.plot(bin_centers, medians, color=m.color, lw=2, label=f'{m.label}: median ± 1σ')
            plotted = True

        if not plotted:
            print('  Skipping ejection_efficiency_vs_vvir: no galaxies with SFR > 0, MassLoading > 0, and Vvir > 0.\n')
            plt.close()
            return

        ax.set_xlabel(r'$\log_{10} V_{\rm vir}\ (\mathrm{km/s})$')
        ax.set_ylabel(r'$\mathrm{Ejection\ Efficiency}$')
        ax.legend(frameon=False)

        save_figure('ejection_efficiency_vs_vvir', dpi=150)

    return add, draw


def local_disk_radius_vs_stellar_mass(models):
    points, n_sel = {m: Points(dilute) for m in models}, {m: Sum() for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        DiskRadius = m.get(snap, 'DiskRadius') * m.UnitLength_kpc * 1.68  # kpc/h, effective radius
        Rvir = m.get(snap, 'Rvir') * m.UnitLength_kpc  # kpc/h
        with np.errstate(divide='ignore'):
            logm = np.log10(m.get(snap, 'StellarMass'))
        w = np.where((Rvir > 0.0) & (DiskRadius > 0.0) & (logm > 9.3) & (logm < 11.3))[0]
        n_sel[m].add(len(w))
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, Rvir[w], DiskRadius[w])

    def draw(models):
        print('Plotting disk radii vs Rvir')

        plt.figure()
        ax = plt.subplot(111)

        rvir_min, rvir_max = np.inf, -np.inf
        for m in models:
            Rvir, DiskRadius = points[m].total()
            w = slice(None)
            if n_sel[m].total() == 0:
                print(f'  {m.label}: no galaxies with StellarMass > 0 and DiskRadius > 0.')
                continue
            ax.scatter(Rvir, DiskRadius, s=2, alpha=0.5, color=m.color, rasterized=True)

            # Median line and 1-sigma shading
            rvir_lo, rvir_hi = gmin(Rvir[w]), gmax(Rvir[w])
            bin_edges = np.logspace(np.log10(rvir_lo), np.log10(rvir_hi), 50)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            digitized = np.digitize(Rvir[w], bin_edges)
            medians = np.array([gmedian(DiskRadius[w][digitized == i]) for i in range(1, len(bin_edges))])
            stds = np.array([gstd(DiskRadius[w][digitized == i]) for i in range(1, len(bin_edges))])

            ax.fill_between(bin_centers, medians - stds, medians + stds, color=m.color, alpha=0.2, rasterized=True)
            ax.plot(bin_centers, medians, color=m.color, lw=2,
                    label=f'{m.label}: median ± 1σ (matching Somerville+18 selection)')
            rvir_min = min(rvir_min, rvir_lo)
            rvir_max = max(rvir_max, rvir_hi)

        if not np.isfinite(rvir_min):
            print('  Skipping disk_radius_vs_stellar_mass: no galaxies with StellarMass > 0 and DiskRadius > 0.\n')
            plt.close()
            return

        # Somerville et al. (2018), GAMA at z=0.1: the stellar-to-halo size ratio
        # SRHR = r_e / Rvir, tabulated in eight stellar mass bins from log(M*)=9.25 to 11.34.
        # Taken as published -- the model has already been converted to r_e above.
        # Both radii are kpc/h here, so the ratio carries no h and needs no correction.
        try:
            srhr = np.loadtxt(os.path.join(DataDir, 'SizesAndAM', 'RSRHSomerville.dat'))
            re_over_rvir = srhr[:, 1]
            rvir_ref = np.array([rvir_min, rvir_max])
            ax.fill_between(rvir_ref, re_over_rvir.min() * rvir_ref, re_over_rvir.max() * rvir_ref,
                            color='firebrick', alpha=0.25, zorder=5,
                            label=r'Somerville+18 SRHR (9.3 < $\log M_\star$ < 11.3)')
            ax.plot(rvir_ref, np.median(re_over_rvir) * rvir_ref, '--', color='firebrick',
                    lw=2, zorder=6)
        except Exception as e:
            print(f"Warning: Could not load RSRHSomerville.dat: {e}")

        ax.set_xlabel(r'$R_{\rm vir}\ (\mathrm{kpc}/h)$')
        ax.set_ylabel(r'$R_{\rm e,disk}\ (\mathrm{kpc}/h)$')
        ax.set_ylim(10**-2, 10**2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(loc='upper left', frameon=False, fontsize=11)

        save_figure('disk_radius_vs_stellar_mass', dpi=150)

    return add, draw


def local_half_mass_radius_vs_stellar_mass(models):
    points, n_sel = {m: Points(dilute) for m in models}, {m: Sum() for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        DiskRadius = m.get(snap, 'DiskRadius') * m.UnitLength_kpc * 1.68  # kpc/h, half-mass
        BulgeRadius = m.get(snap, 'BulgeRadius') * m.UnitLength_kpc        # kpc/h, half-mass
        StellarMass = m.get(snap, 'StellarMass')
        BulgeMass = m.get(snap, 'BulgeMass')
        SFR = m.get(snap, 'SfrDisk') + m.get(snap, 'SfrBulge')  # Msun/yr
        w = np.where((StellarMass > mass_cut(1.0e8)) & ((DiskRadius > 0.0) | (BulgeRadius > 0.0)))[0]
        n_sel[m].add(len(w))
        DiskMass = StellarMass[w] - BulgeMass[w]
        half_mass_radius = (DiskMass * DiskRadius[w] + BulgeMass[w] * BulgeRadius[w]) / StellarMass[w]
        log_ssfr = np.log10(np.maximum(SFR[w] / StellarMass[w], 1.0e-13))
        points[m].add(m.get(snap, 'GalaxyIndex')[w], w, StellarMass[w], half_mass_radius, log_ssfr)

    def draw(models):
        print('Plotting half-mass radius vs stellar mass coloured by sSFR')

        fig, axes = model_panels(models, sharex=True, sharey=True)

        for ax, m in zip(axes, models):
            mstar, half_mass_radius, log_ssfr = points[m].total()
            if n_sel[m].total() == 0:
                print(f'  {m.label}: no galaxies with M* > 1e8 and a size.')
                continue
            sc = ax.scatter(mstar, half_mass_radius, c=log_ssfr, cmap='jet_r',
                            vmin=-13, vmax=-9, s=2, alpha=0.5, rasterized=True)
            cbar = fig.colorbar(sc, ax=ax, pad=0.02)
            cbar.set_label(r'$\log_{10}\,\mathrm{sSFR}\ (\mathrm{yr}^{-1})$')
            cbar.solids.set_alpha(1.0)

            ax.set_xlabel(r'$M_{\rm stars}\ (M_{\odot})$')
            ax.set_xscale('log')
            ax.set_yscale('log')

        axes[0].set_ylabel(r'$R_{\rm 50}\ (\mathrm{kpc}/h)$')
        save_figure('half_mass_radius_vs_stellar_mass', fig, dpi=150)

    return add, draw


def local_h2_fraction_vs_stellar_mass(models):
    h2_edges = np.arange(mass_bins_from(8.0), 12.01, 0.2)
    h2_stats = {m: BinStats(h2_edges, value_range=(0.0, 1.0)) for m in models}
    counts = {m: Sum(2) for m in models}

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        H2Gas = m.get(snap, 'H2gas')
        HIGas = m.get(snap, 'H1gas')
        StellarMass = m.get(snap, 'StellarMass')
        w = np.where((StellarMass > mass_cut(1.0e8)) & (H2Gas + HIGas > 0.0))[0]
        counts[m].add([len(w), np.count_nonzero(H2Gas[w] > 0.0)])
        h2_stats[m].add(np.log10(StellarMass[w]), H2Gas[w] / (H2Gas[w] + HIGas[w]))

    def draw(models):
        print('Plotting H2 fraction vs stellar mass')

        plt.figure()
        ax = plt.subplot(111)

        # f_H2 = H2 / (HI + H2), the fraction the observations give: ColdGas also holds
        # helium and ionised gas.
        plotted = False
        for m in models:
            n_w, n_h2 = counts[m].total()
            stats = h2_stats[m].total()
            if n_w == 0 or not n_h2:
                print(f'  {m.label}: no galaxies with M* > 1e8 and H2.')
                continue

            bin_edges = np.arange(mass_bins_from(8.0), 12.01, 0.2)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            percentiles = np.full((3, len(bin_centers)), np.nan)
            enough = stats.n >= 10
            for row, q in enumerate((16, 50, 84)):
                percentiles[row, enough] = stats.percentile(q)[enough]
            ax.fill_between(bin_centers, percentiles[0], percentiles[2], color=m.color, alpha=0.2, lw=0)
            ax.plot(bin_centers, percentiles[1], color=m.color, ls=m.ls, lw=2.5, label=f'{m.label}: median ± 1σ')
            plotted = True

        if not plotted:
            print('  Skipping H2_fraction_vs_stellar_mass: no galaxies with M* > 1e8 and H2.\n')
            plt.close()
            return

        # The observations are median log(MH2/M*) and log(MHI/M*), so f_H2 = r / (1 + r)
        # with r their ratio. Bars: the 1-sigma scatters of the two in quadrature, as if
        # independent. Greys, as the colours are the models'.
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
            plot_observed_fraction(h2[:, 0], *h2[:, 1:].T, *hi[:, 1:].T, fmt='s', color='0.35',
                                   label='xGASS + xCOLD GASS')
        except Exception as e:
            print(f"Warning: Could not load the xGASS gas ratios: {e}")

        # Calette+18, by type. Columns 3 and 4 are the 1-sigma bounds. HI is interpolated
        # to the masses of the H2 points.
        for kind, name, marker in (('LTGs', 'late types', 'o'), ('ETGs', 'early types', 'D')):
            try:
                h2 = np.loadtxt(os.path.join(DataDir, 'Gas', f'RH2-Mstars_Callette18-{kind}.dat'))
                hi = np.loadtxt(os.path.join(DataDir, 'Gas', f'RHI-Mstars_Callette18-{kind}.dat'))
                hi = np.array([np.interp(h2[:, 0], hi[:, 0], hi[:, k]) for k in (1, 2, 3)])
                plot_observed_fraction(h2[:, 0], h2[:, 1], h2[:, 1] - h2[:, 2], h2[:, 3] - h2[:, 1],
                                       hi[0], hi[0] - hi[1], hi[2] - hi[0], fmt=marker, color='0.5',
                                       mfc='white', label=f'Calette+18 {name}')
            except Exception as e:
                print(f"Warning: Could not load the Calette+18 {kind} gas ratios: {e}")

        ax.set_xlabel(r'$\log_{10} M_{\rm stars}\ (M_{\odot})$')
        ax.set_ylabel(r'$f_{\rm H_2} = M_{\rm H_2} / (M_{\rm HI} + M_{\rm H_2})$')
        ax.set_xlim(8.0, 12.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=10)

        save_figure('H2_fraction_vs_stellar_mass', dpi=150, bbox_inches='tight')

    return add, draw


# The galaxy light (SED files, MentariSEDOn): models without them are left out.

def sed_models(models, name, fields):
    """The models whose SED files hold any of the fields."""
    use = []
    for m in models:
        if any(f in m.sed_fields for f in fields):
            use.append(m)
        else:
            print(f"  Leaving {m.label!r} out of {name}: "
                  + ('its SED files lack what it needs' if m.has_sed else 'no SED files (MentariSEDOn)'))
    if not use:
        print(f'  Skipping {name}: no model has the SED files it needs\n')
    return use


def sed_at_z0(m):
    return m.redshift(m.local_snap) < SED_Z0


def local_sed_luminosity_functions(models):
    use = [m for m in models if any(f'Mag_{b}' in m.sed_fields for b in SED_DRIVER)]
    mag_edges = {}
    for band in SED_DRIVER:
        lo, hi = -25.0, -13.0
        if any(sed_at_z0(m) for m in use):
            mag = sed_driver_mags(band)
            lo, hi = mag.min() - 1.0, mag.max() + 1.0
        mag_edges[band] = np.arange(lo, hi + 0.25, 0.5)
    lf = {(m, band, name): Hist(mag_edges[band]) for m in use for band in SED_DRIVER if f'Mag_{band}' in m.sed_fields
          for name in ('Mag', 'MagNoDust')}

    def add(m):
        if m.local_snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        for (mm, band, name), hist in lf.items():
            if mm is m:
                mags = m.get_sed(m.local_snap, f'{name}_{band}')
                hist.add(mags[np.isfinite(mags)] - 5 * np.log10(m.Hubble_h))

    def draw(models):
        print('Plotting the UV to near-infrared luminosity functions (SED files)')
        models = sed_models(models, 'sed_luminosity_functions', [f'Mag_{b}' for b in SED_DRIVER])
        if not models:
            return

        bands = [b for b in SED_DRIVER if any(f'Mag_{b}' in m.sed_fields for m in models)]
        ncol = min(len(bands), 5)
        nrow = -(-len(bands) // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow), sharey=True, squeeze=False)
        for ax in axes.flat[len(bands):]:
            ax.set_visible(False)
        for ax, band in zip(axes.flat, bands):
            lo, hi = -25.0, -13.0
            if any(sed_at_z0(m) for m in models):
                mag = sed_plot_driver(ax, band, 2.0, fmt='o', ms=3, color='0.45', capsize=2)  # per (Mpc/h)^3 per mag
                lo, hi = mag.min() - 1.0, mag.max() + 1.0
            for m in models:
                if f'Mag_{band}' not in m.sed_fields:
                    continue
                h = m.Hubble_h      # in h units, so that models with different h compare
                for name, style in (('Mag', dict(lw=2)), ('MagNoDust', dict(lw=1.3, ls='--'))):
                    sed_plot_counts(ax, lf[m, band, name].total(), mag_edges[band],
                                    m.volume * h**3, color=m.color, **style)
            ax.set_title(SED_DRIVER[band][0])
            ax.set_xlabel(r'$M_{\rm AB} - 5\log_{10}h$', fontsize=12)
            ax.set_xlim(hi, lo)
            ax.set_ylim(-6, -0.5)
        for ax in axes[:, 0]:
            ax.set_ylabel(r'$\log_{10}\phi\ (h^3\,\mathrm{Mpc}^{-3}\ \mathrm{mag}^{-1})$', fontsize=12)
        handles = axes[0, 0].get_legend_handles_labels()[0] + model_legend_handles(models) \
            + [Line2D([], [], color='grey', ls='--', lw=1.3, label='no dust')]
        axes[0, 0].legend(handles=handles, frameon=False, fontsize=9)

        fig.tight_layout()
        save_figure('sed_luminosity_functions', fig, dpi=150)

    return add, draw


def local_sed_infrared_luminosity_functions(models):
    use = [m for m in models if 'LIR' in m.sed_fields]
    n_lir = {m: Sum() for m in use}
    ir_edges = np.arange(6.0, 13.1, 0.25)
    ir = {(m, field): Hist(ir_edges) for m in use for field, _, _ in SED_VACCARI if field in m.sed_fields}

    def add(m):
        if m.local_snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        if m in n_lir:
            n_lir[m].add(np.count_nonzero(m.get_sed(m.local_snap, 'LIR') > 0))
            for field, wavelength, _ in SED_VACCARI:
                if (m, field) in ir:
                    ir[m, field].add(sed_log_luminosity(m.get_sed(m.local_snap, field), wavelength))

    def draw(models):
        print('Plotting the infrared luminosity functions (SED files)')
        models = sed_models(models, 'sed_infrared_luminosity_functions', ['LIR'])
        for m in list(models):
            if not n_lir[m].total():
                print(f'  Leaving {m.label!r} out: no dust in its SED files')
                models.remove(m)
        if not models:
            return

        panels = [p for p in SED_VACCARI if any(p[0] in m.sed_fields for m in models)]
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4), sharey=True, squeeze=False)
        for ax, (field, wavelength, column) in zip(axes[0], panels):
            if any(sed_at_z0(m) for m in models):
                sed_plot_vaccari(ax, column, fmt='o', ms=3, color='0.45', capsize=2)
            for m in models:
                if field in m.sed_fields:
                    sed_plot_counts(ax, ir[m, field].total(), ir_edges, m.volume, color=m.color, ls=m.ls, lw=2, label=m.label)
            ax.set_title('Total infrared' if wavelength is None else f'{wavelength:.0f} micron')
            ax.set_xlabel(r'$\log_{10}(L_{\rm IR}/L_\odot)$' if wavelength is None
                          else r'$\log_{10}(\nu L_\nu/L_\odot)$', fontsize=12)
            ax.set_xlim(7, 12)
            ax.set_ylim(-6, -1)
        axes[0, 0].legend(frameon=False, fontsize=9)
        axes[0, 0].set_ylabel(r'$\log_{10}\phi\ (\mathrm{Mpc}^{-3}\ \mathrm{dex}^{-1})$', fontsize=12)

        fig.tight_layout()
        save_figure('sed_infrared_luminosity_functions', fig, dpi=150)

    return add, draw


def local_sed_colours(models):
    needed_bands = {b for c in SED_COLOURS for b in c[:2]}
    use = [m for m in models if 'Mag_Sdss_r' in m.sed_fields and sed_at_z0(m)
           and all(f'Mag_{b}' in m.sed_fields for b in needed_bands)]
    colour_hists = {}
    for row, (blue, red, label, filename, width) in enumerate(SED_COLOURS):
        sdss = sed_sdss_colours(filename)
        for mr in sorted(sdss, reverse=True):
            obs = sdss[mr]
            edges = np.r_[obs[:, 0] - width / 2, obs[-1, 0] + width / 2]
            for m in use:
                for name in ('Mag', 'MagNoDust'):
                    colour_hists[m, row, mr, name] = Hist(edges)

    def add(m):
        if m.local_snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        for (mm, row, mr, name), hist in colour_hists.items():
            if mm is m:
                blue, red = SED_COLOURS[row][:2]
                m_r = m.get_sed(m.local_snap, f'{name}_{red}')
                colour = m.get_sed(m.local_snap, f'{name}_{blue}') - m_r
                w = np.isfinite(colour) & (np.abs(m_r - 5 * np.log10(m.Hubble_h) - mr) <= SED_MR_HALF_WIDTH)
                hist.add(colour[w])

    def draw(models):
        print('Plotting the u-r and g-r colours (SED files)')
        needed = {b for c in SED_COLOURS for b in c[:2]}
        models = [m for m in sed_models(models, 'sed_colours', ['Mag_Sdss_r'])
                  if sed_at_z0(m) and all(f'Mag_{b}' in m.sed_fields for b in needed)]
        if not models:
            print('  Skipping sed_colours: needs z = 0 and the Sdss_u, Sdss_g and Sdss_r bands\n')
            return

        # Petrosian colours in SDSS, total in the models
        fig, axes = plt.subplots(len(SED_COLOURS), 6, figsize=(20, 7), sharey='row')
        for row, (blue, red, label, filename, width) in enumerate(SED_COLOURS):
            sdss = sed_sdss_colours(filename)
            for ax, mr in zip(axes[row], sorted(sdss, reverse=True)):
                obs = sdss[mr]
                ax.fill_between(obs[:, 0], obs[:, 1], color='0.8', lw=0)
                edges = np.r_[obs[:, 0] - width / 2, obs[-1, 0] + width / 2]
                for m in models:
                    for name, style in (('Mag', dict(lw=2)), ('MagNoDust', dict(lw=1.2, ls='--'))):
                        counts = colour_hists[m, row, mr, name].total()
                        if counts.sum():
                            density = counts / counts.sum() / np.diff(edges)
                            ax.plot(obs[:, 0], density, color=m.color, **style)
                ax.set_title(rf'$M_r - 5\log h = {mr:+.2f}$', fontsize=10)
                ax.set_xlabel(label, fontsize=12)
            axes[row, 0].set_ylabel('Probability density', fontsize=12)
        axes[0, 0].legend(handles=[Patch(facecolor='0.8', label='SDSS (Blanton+05)')] + model_legend_handles(models)
                          + [Line2D([], [], color='grey', ls='--', lw=1.2, label='no dust')], frameon=False, fontsize=8)

        fig.tight_layout()
        save_figure('sed_colours', fig, dpi=150)

    return add, draw


def local_sed_spectra(models):
    spectra_bins = ((9.0, 9.5), (10.0, 10.5), (11.0, 11.5))
    picks = {(m, k): Points(50) for m in models if 'Spectrum' in m.sed_fields for k in range(len(spectra_bins))}   # at most 50 galaxies

    def add(m):
        snap = m.local_snap
        if snap != m.active:    # (run_plots reads one snapshot at a time)
            return
        for k, (lo, hi) in enumerate(spectra_bins):
            if (m, k) in picks:
                mass = m.get(snap, 'StellarMass')
                w = np.where((mass >= 10**lo) & (mass < 10**hi))[0]
                picks[m, k].add(m.get(snap, 'GalaxyIndex')[w], w, np.full(len(w), FILE_INDEX), m.rows(snap, w))

    def draw(models):
        print('Plotting the median spectra in bins of stellar mass (SED files)')
        models = sed_models(models, 'sed_spectra', ['Spectrum'])
        if not models:
            return

        mass_bins = ((9.0, 9.5), (10.0, 10.5), (11.0, 11.5))
        fig, axes = plt.subplots(1, len(mass_bins), figsize=(5.2 * len(mass_bins), 4.8), sharey=True)
        for k, (ax, (lo, hi)) in enumerate(zip(axes, mass_bins)):
            for m in models:
                snap = m.local_snap
                file_index, rows = picks[m, k].total()
                if gcount(rows) < 5:
                    continue
                wave, dusty, stars = m.get_spectra(snap, file_index, rows)    # (rank 0 reads them)
                if IS_ROOT:
                    ax.plot(wave, wave * np.median(dusty, axis=0), color=m.color, lw=1.5)
                    ax.plot(wave, wave * np.median(stars, axis=0), color=m.color, lw=1.0, ls=':')
            ax.set(xscale='log', yscale='log', xlim=(3e2, 1e7), ylim=(1e5, 1e12))
            ax.set_title(rf'${lo:.1f} < \log_{{10}} M_* < {hi:.1f}$')
            ax.set_xlabel(r'Rest-frame wavelength ($\AA$)', fontsize=12)
        axes[0].set_ylabel(r'Median $\lambda L_\lambda\ (L_\odot)$', fontsize=12)
        axes[0].legend(handles=model_legend_handles(models) + [Line2D([], [], color='grey', ls=':', label='no dust')],
                       loc='upper right', frameon=False, fontsize=9)

        fig.tight_layout()
        save_figure('sed_spectra', fig, dpi=150)

    return add, draw


LOCAL_PLOTS_B = [
    local_baryon_fraction,
    local_mass_reservoir_scatter,
    local_spatial_distribution,
    local_spatial_distribution_3d_box,
    local_star_formation_rate,
    local_mass_loading_vs_vvir,
    local_stellar_vs_halo_mass_by_regime,
    local_ssfr_vs_stellar_mass,
    local_concentration_vs_mvir,
    local_sfr_vs_halo_accretion_rate,
    local_cooling_rate_vs_mvir,
    local_cgm_fraction_vs_mvir,
    local_ejection_efficiency_vs_vvir,
    local_disk_radius_vs_stellar_mass,
    local_half_mass_radius_vs_stellar_mass,
    local_h2_fraction_vs_stellar_mass,
    local_sed_luminosity_functions,
    local_sed_infrared_luminosity_functions,
    local_sed_colours,
    local_sed_spectra,
]

# HISTORY PLOTS (redshift evolution)
# ==================================================================

# ========================== HISTORY PLOTS (A) ==========================

# Redshift bins shared by the binned-evolution plots
HISTORY_Z_BINS = [
    (0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2.0),
    (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5), (4.5, 5.5),
    (5.5, 6.5), (6.5, 7.5), (7.5, 8.5), (8.5, 10.0), (10.0, 12.0)
]


def history_snaps_in_z_range(m, z_min, z_max):
    """This model's history snapshots with z_min <= z <= z_max."""
    return [s for s in find_snapshots_in_z_range(z_min, z_max, m.redshifts) if s in m.history_snaps]


def add_model_linestyle_legend(ax, models, loc='upper right', fontsize=10):
    """Second legend naming the models by linestyle, kept alongside the existing one."""
    if len(models) < 2:
        return
    first = ax.get_legend()
    leg = ax.legend(handles=model_legend_handles(models, linestyles=True), loc=loc,
                    fontsize=fontsize, frameon=False)
    if first is not None:
        ax.add_artist(first)
    return leg


def history_rcool_to_rvir_above_mshock(models):
    rr_bins_setup = np.arange(0.0, 2.2, 0.05)
    rcool_counts = {(m, k): Sum(4) for m in models for k in range(3)}
    rcool_hist = {(m, k): Hist(rr_bins_setup) for m in models for k in range(3)}

    def add(m):
        for k, target_z in enumerate([0.0, 2.0, 6.0]):
            snap = int(np.argmin(np.abs(np.array(m.redshifts) - target_z)))
            if snap not in m.history_snaps or snap != m.active:
                continue
            Mvir = m.get(snap, 'Mvir')
            if Mvir.size == 0:
                continue
            rcool_ratio = m.get(snap, 'RcoolToRvir')
            sel = (Mvir > m.MShockMsun) & (rcool_ratio >= 0.0)
            r = rcool_ratio[sel]
            rcool_counts[m, k].add([Mvir.size, len(r), np.count_nonzero(r > 1.0), np.count_nonzero(r >= 1.0)])
            rcool_hist[m, k].add(np.clip(r, rr_bins_setup[0], rr_bins_setup[-1]))

    def draw(models):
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
        rr_bins = np.arange(0.0, 2.2, 0.05)    # the PDF's bins
        print('Measuring rcool > Rvir fraction for Mvir > Mshock haloes\n')

        measure_targets = [0.0, 2.0, 6.0]

        results = {}
        for m in models:
            Mshock_Msun = m.MShockMsun  # physical Msun, the run's MShockMsun parameter
            print(f'  [{m.label}]  Mshock = {Mshock_Msun:.2e} Msun (De Lucia & Blaizot 2006 eq. 38)')
            print(f'  {"z":>6} {"snap":>5} {"N(Mvir>Mshock)":>15} '
                  f'{"f(rcool>Rvir)":>14} {"f(rcool>=Rvir)":>15}')
            frac_strict = []
            actual_z = []
            selections = []
            for k, target_z in enumerate(measure_targets):
                snap = int(np.argmin(np.abs(np.array(m.redshifts) - target_z)))
                z_here = m.redshifts[snap]
                actual_z.append(z_here)
                n_all, N, n_strict, n_geq = (int(v) for v in rcool_counts[m, k].total())
                hist = rcool_hist[m, k].total()

                if snap not in m.history_snaps or n_all == 0:
                    print(f'  {target_z:>6.1f} {snap:>5} {"--":>15} {"--":>14} {"--":>15}')
                    frac_strict.append(np.nan)
                    selections.append(None)
                    continue
                if N == 0:
                    print(f'  {z_here:>6.2f} {snap:>5} {0:>15} {"--":>14} {"--":>15}')
                    frac_strict.append(np.nan)
                    selections.append(None)
                    continue

                f_strict = n_strict / N
                f_geq = n_geq / N
                frac_strict.append(f_strict)
                density = hist / hist.sum() / np.diff(rr_bins) if hist.sum() else hist * 0.0
                selections.append((density, N))
                print(f'  {z_here:>6.2f} {snap:>5} {N:>15} {f_strict:>14.3f} {f_geq:>15.3f}')
            results[m.label] = (frac_strict, actual_z, selections)
            print()

        # Quick visual: rcool/Rvir distribution for the Mvir > Mshock subset
        plt.figure()
        ax = plt.subplot(111)
        colors_m = plt.cm.viridis(np.linspace(0.15, 0.85, len(measure_targets)))
        for m in models:
            frac_strict, actual_z, selections = results[m.label]
            for k in range(len(measure_targets)):
                if selections[k] is None:
                    continue
                density, n_sel = selections[k]
                label = f'z = {actual_z[k]:.1f}  (N={n_sel}, f$_{{>1}}$={frac_strict[k]:.2f})'
                if len(models) > 1:
                    label = f'{m.label}: ' + label
                ax.hist(rr_bins[:-1], bins=rr_bins, weights=density,
                        histtype='step', lw=2, color=colors_m[k], ls=m.ls,
                        label=label)
        ax.axvline(1.0, color='k', ls='--', lw=1, alpha=0.7)
        ax.set_xlabel(r'$r_{\rm cool}\,/\,R_{\rm vir}$', fontsize=14)
        ax.set_ylabel('PDF', fontsize=14)
        ax.set_title(r'$M_{\rm vir} > M_{\rm shock}\ (6\times10^{11}\,M_\odot)$ haloes',
                     fontsize=13)
        ax.legend(loc='upper left', fontsize=10, frameon=False)
        plt.tight_layout()
        save_figure('RcoolToRvir_above_Mshock')

    return add, draw


def history_stellar_mass_function_z(models):
    def smf_snaps(m):
        return [m.LastSnap] + [int(np.argmin(np.abs(np.array(m.redshifts) - target_z))) for target_z in (1.39, 2.07, 3.06)]
    smf_hists = {(m, k): RangeHist(0.1) for m in models for k in range(4)}

    def add(m):
        for k, snap in enumerate(smf_snaps(m)):
            if snap != m.active:    # (run_plots reads one snapshot at a time)
                continue
            if snap in m.history_snaps:
                sm = m.get(snap, 'StellarMass')
                smf_hists[m, k].add(np.log10(sm[sm > 0.0]))

    def draw(models):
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

        # Model: z=0, 1.3, 2, 3 in black, blue, green, red; models told apart by linestyle
        snap_colors = ['k', 'b', 'g', 'r']
        binwidth = 0.1
        for mi_, m in enumerate(models):
            # Snapshot closest to each target z (the Millennium snaps 37, 32, 27), so every
            # simulation is drawn at matching redshifts
            SMFsnaps = smf_snaps(m)

            for k, snap in enumerate(SMFsnaps):
                if snap not in m.history_snaps:
                    continue
                total = smf_hists[m, k].total()
                if total is None:
                    continue
                (counts, binedges) = total
                xaxeshisto = binedges[:-1] + 0.5 * binwidth

                label = 'Model galaxies' if (k == 0 and mi_ == 0) else None
                plt.plot(xaxeshisto, counts / m.volume / binwidth, color=snap_colors[k], ls=m.ls, label=label)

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
        add_model_linestyle_legend(ax, models, loc='upper right', fontsize='medium')

        plt.tight_layout()
        save_figure('StellarMassFunction_z')

    return add, draw


def history_sfr_density(models):
    sfr_sums = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        sfr_sums[m].add([np.sum(m.get(s, 'SfrDisk') + m.get(s, 'SfrBulge'), dtype=np.float64) if s == m.active else 0.0
                         for s in m.history_snaps])

    def draw(models):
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

        for m in models:
            snaps = m.history_snaps
            SFR_density = sfr_sums[m].total() / m.volume
            z = np.array(m.redshifts[snaps])
            nonzero = np.where(SFR_density > 0.0)[0]
            plt.plot(z[nonzero], np.log10(SFR_density[nonzero]), color=m.color, lw=3.0, label=m.label)

        plt.ylabel(r'$\log_{10} \mathrm{SFR\ density}\ (M_{\odot}\ \mathrm{yr}^{-1}\ \mathrm{Mpc}^{-3})$')  # Set the y...
        plt.xlabel(r'$\mathrm{redshift}$')  # and the x-axis labels

        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.5))

        plt.axis([0.0, 8.0, -3.0, -0.4])
        plt.legend(loc='lower left', frameon=False)
        plt.tight_layout()
        save_figure('History-SFR-density')

    return add, draw


def history_stellar_mass_density(models):
    smd_sums = {m: (Sum(len(m.history_snaps)), Sum(len(m.history_snaps))) for m in models}

    def add(m):
        sums, counts = [], []
        for snap in m.history_snaps:
            sm = m.get(snap, 'StellarMass')
            sel = sm[(sm > 1.0e8) & (sm < 1.0e13)]
            sums.append(np.sum(sel, dtype=np.float64))
            counts.append(len(sel))
        smd_sums[m][0].add(sums)
        smd_sums[m][1].add(counts)

    def draw(models):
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

        for m in models:
            snaps = m.history_snaps
            mass_sum, n_sel = smd_sums[m][0].total(), smd_sums[m][1].total()
            smd = np.where(n_sel > 0, mass_sum / m.volume, 0.0)

            z = np.array(m.redshifts[snaps])
            nonzero = np.where(smd > 0.0)[0]
            plt.plot(z[nonzero], np.log10(smd[nonzero]), color=m.color, ls='-', lw=3.0, label=m.label)

        plt.ylabel(r'$\log_{10}\ \phi\ (M_{\odot}\ \mathrm{Mpc}^{-3})$')  # Set the y...
        plt.xlabel(r'$\mathrm{redshift}$')  # and the x-axis labels

        # Set the x and y axis minor ticks
        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.5))

        plt.axis([0.0, 4.2, 6.5, 9.0])
        plt.legend(loc='upper right', frameon=False)
        plt.tight_layout()
        save_figure('History-stellar-mass-density')

    return add, draw


def history_sfr_evolution(models):
    def sfr_mass_bins(i):
        if i >= len(HISTORY_Z_BINS) - 4:
            return np.arange(mass_bins_from(8.0), 12.5, 0.1)
        return np.arange(mass_bins_from(7.2), 12.5, 0.1)
    sfr_stats = {(m, i, s): BinStats(sfr_mass_bins(i)) for m in models
                 for i, (z_min, z_max) in enumerate(HISTORY_Z_BINS) for s in history_snaps_in_z_range(m, z_min, z_max)}
    sfr_count = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            sm = m.get(snap, 'StellarMass')
            sfr_total = m.get(snap, 'SfrDisk') + m.get(snap, 'SfrBulge')
            w = np.where((sm > 0.0) & (sfr_total > 0.0))[0]
            counts.append(len(w))
            masses, sfrs = np.log10(sm[w]), np.log10(sfr_total[w])
            for i in range(len(HISTORY_Z_BINS)):
                if (m, i, snap) in sfr_stats:
                    sfr_stats[m, i, snap].add(masses, sfrs)
        sfr_count[m].add(counts)

    def draw(models):
        print('Plotting SFR evolution with redshift bins')

        plt.figure(figsize=(10, 8))
        ax = plt.subplot(111)

        z_bins = HISTORY_Z_BINS

        # Define colormap - from dark to light/orange
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

        for mi_, m in enumerate(models):
            n_w = dict(zip(m.history_snaps, sfr_count[m].total()))
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                # Use same mass bins as above
                if i >= len(z_bins) - 4:
                    mass_bins = np.arange(mass_bins_from(8.0), 12.5, 0.1)
                else:
                    mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
                mass_centers = mass_bins[:-1] + 0.05

                sfr_snapshots = []
                for snap_idx in snap_indices:
                    # Only consider galaxies with positive stellar mass and SFR
                    stats = sfr_stats[m, i, snap_idx].total()
                    if n_w[snap_idx] > 0:
                        sfr_snapshots.append((stats.mean(), stats.std()))
                if len(sfr_snapshots) == 0:
                    continue
                # Stack and compute mean and error
                sfr_bin_means_stack = np.array([x[0] for x in sfr_snapshots])
                sfr_mean = np.nanmean(sfr_bin_means_stack, axis=0)
                sfr_err = np.nanstd(sfr_bin_means_stack, axis=0) / np.sqrt(len(sfr_bin_means_stack))
                valid = ~np.isnan(sfr_mean) & ~np.isnan(sfr_err)
                if not np.any(valid):
                    continue
                label = f'{z_min:.1f} < z < {z_max:.1f}' if mi_ == 0 else None
                ax.plot(mass_centers[valid], sfr_mean[valid], color=colors[i], linewidth=2, ls=m.ls, label=label)
                # Error bands on the first model only, so overlaid models stay readable
                if mi_ == 0:
                    ax.fill_between(mass_centers[valid], sfr_mean[valid] - sfr_err[valid], sfr_mean[valid] + sfr_err[valid], color=colors[i], alpha=0.3)

        ax.set_xlim(8.0, 12.2)
        ax.set_ylim(-4, 3)
        ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
        ax.set_ylabel(r'$\log_{{10}}\mathrm{{SFR}}\ [M_\odot/yr]$', fontsize=14)
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
        leg = ax.legend(loc='lower right', fontsize=10, frameon=False, ncol=3)
        for text in leg.get_texts():
            text.set_fontsize(10)
        add_model_linestyle_legend(ax, models, loc='upper left')

        plt.tight_layout()
        save_figure('SFR_evolution', dpi=300, bbox_inches='tight')

    return add, draw


def history_stellar_mass_halo_mass_relation(models):
    smhm_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
    smhm_stats = {(m, s): BinStats(smhm_bins) for m in models for s in m.history_snaps}
    smhm_count = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            sm = m.get(snap, 'StellarMass')
            mvir = m.get(snap, 'Mvir')
            w = np.where((sm > 0.0) & (mvir > 0.0))[0]
            counts.append(len(w))
            smhm_stats[m, snap].add(np.log10(mvir[w]), sm[w])
        smhm_count[m].add(counts)

    def draw(models):
        print('Plotting stellar mass-halo mass relation evolution')

        plt.figure()
        ax = plt.subplot(111)

        z_bins = HISTORY_Z_BINS

        # Colours mark the redshift bin. The original also cycled linestyles across the bins;
        # here the linestyle names the model instead.
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

        # Halo mass bins
        halo_mass_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
        halo_mass_centers = halo_mass_bins[:-1] + 0.05

        for mi_, m in enumerate(models):
            n_w = dict(zip(m.history_snaps, smhm_count[m].total()))
            for s in m.history_snaps:
                smhm_stats[m, s].total()
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                # Calculate SMHM relation for each snapshot separately
                stellar_mass_binned = []

                for snap_idx in snap_indices:
                    if n_w[snap_idx] > 0:
                        stellar_mass_binned.append(smhm_stats[m, snap_idx].mean())

                if len(stellar_mass_binned) == 0:
                    continue

                stellar_mass_binned = np.array(stellar_mass_binned)

                # Calculate mean and 1-sigma error across snapshots
                stellar_mass_mean = np.nanmean(stellar_mass_binned, axis=0)
                stellar_mass_err = np.nanstd(stellar_mass_binned, axis=0) / np.sqrt(len(stellar_mass_binned))

                # Only plot where we have valid data
                valid = ~np.isnan(stellar_mass_mean) & ~np.isnan(stellar_mass_err)
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}' if mi_ == 0 else None
                ax.plot(halo_mass_centers[valid], np.log10(stellar_mass_mean[valid]),
                        color=colors[i], linewidth=2, linestyle=m.ls, label=label)

                # Error bands on the first model only, so overlaid models stay readable
                if mi_ == 0:
                    ax.fill_between(halo_mass_centers[valid],
                                   np.log10(stellar_mass_mean[valid] - stellar_mass_err[valid]),
                                   np.log10(stellar_mass_mean[valid] + stellar_mass_err[valid]),
                                   color=colors[i], alpha=0.3)

        ax.set_xlim(10.0, 15.0)
        ax.set_ylim(7.0, 12.0)

        ax.set_xlabel(r'$\log_{10} M_{\rm vir}$ [$M_\odot$]', fontsize=14)
        ax.set_ylabel(r'$\log_{10} M_*$ [$M_\odot$]', fontsize=14)

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

        leg = ax.legend(loc='lower right', fontsize=10, frameon=False, ncol=2)
        for text in leg.get_texts():
            text.set_fontsize(10)
        add_model_linestyle_legend(ax, models, loc='upper left')

        plt.tight_layout()
        save_figure('StellarMassHaloMassRelation', dpi=300, bbox_inches='tight')

    return add, draw


def history_stellar_mass_function_evolution(models):
    def smf_mass_bins(i):
        if i >= len(HISTORY_Z_BINS) - 4:
            return np.arange(mass_bins_from(8.0), 12.5, 0.1)
        return np.arange(mass_bins_from(7.2), 12.5, 0.1)
    smf_hists = {(m, i, s): Hist(smf_mass_bins(i)) for m in models
                 for i, (z_min, z_max) in enumerate(HISTORY_Z_BINS) for s in history_snaps_in_z_range(m, z_min, z_max)}
    smf_count = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            sm = m.get(snap, 'StellarMass')
            masses = np.log10(sm[sm > 0.0])
            counts.append(len(masses))
            for i in range(len(HISTORY_Z_BINS)):
                if (m, i, snap) in smf_hists:
                    smf_hists[m, i, snap].add(masses)
        smf_count[m].add(counts)

    def draw(models):
        print('Plotting stellar mass function evolution with redshift bins')

        plt.figure(figsize=(10, 8))
        ax = plt.subplot(111)

        z_bins = HISTORY_Z_BINS

        # Define colormap - from dark to light/orange
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

        for mi_, m in enumerate(models):
            n_w = dict(zip(m.history_snaps, smf_count[m].total()))
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                # Use different mass bins for the last 4 redshift bins (highest z)
                if i >= len(z_bins) - 4:
                    mass_bins = np.arange(mass_bins_from(8.0), 12.5, 0.1)
                else:
                    mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)

                mass_centers = mass_bins[:-1] + 0.05

                # Calculate stellar mass function for each snapshot separately
                phi_snapshots = []
                bin_width = mass_bins[1] - mass_bins[0]

                for snap_idx in snap_indices:
                    counts = smf_hists[m, i, snap_idx].total()
                    if n_w[snap_idx] > 0:
                        phi_snapshots.append(counts / (m.volume * bin_width))

                if len(phi_snapshots) == 0:
                    continue

                phi_snapshots = np.array(phi_snapshots)

                # Calculate mean and 1-sigma error (standard error of the mean)
                phi = np.mean(phi_snapshots, axis=0)
                phi_err = np.std(phi_snapshots, axis=0) / np.sqrt(len(phi_snapshots))

                # Only plot where we have data
                valid = phi > 0  # a single snapshot per bin has phi_err = 0 and still gets a curve
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}' if mi_ == 0 else None
                ax.plot(mass_centers[valid], np.log10(phi[valid]),
                        color=colors[i], linewidth=2, ls=m.ls, label=label)

                # Error bands on the first model only, so overlaid models stay readable
                if mi_ == 0:
                    ax.fill_between(mass_centers[valid],
                                   np.log10(phi[valid] - phi_err[valid]),
                                   np.log10(phi[valid] + phi_err[valid]),
                                   color=colors[i], alpha=0.3)

        ax.set_xlim(7.2, 12.0)
        ax.set_ylim(-6, -1)

        ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
        ax.set_ylabel(r'$\log_{10}\phi$ [Mpc$^{-3}$ dex$^{-1}$]', fontsize=14)

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

        leg = ax.legend(loc='lower left', fontsize=10, frameon=False)
        for text in leg.get_texts():
            text.set_fontsize(10)
        add_model_linestyle_legend(ax, models, loc='upper right')

        plt.tight_layout()
        save_figure('StellarMassFunctionEvolution', dpi=300, bbox_inches='tight')

    return add, draw


def history_sfr_function_evolution(models):
    sfrf_bins = np.arange(mass_bins_from(-3.0), 3.5, 0.2)
    sfrf_hists = {(m, s): Hist(sfrf_bins) for m in models for s in m.history_snaps}
    sfrf_count = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            sfr_total = m.get(snap, 'SfrDisk') + m.get(snap, 'SfrBulge')
            log_sfr = np.log10(sfr_total[sfr_total > 0.0])
            counts.append(len(log_sfr))
            sfrf_hists[m, snap].add(log_sfr)
        sfrf_count[m].add(counts)

    def draw(models):
        print('Plotting star formation rate function evolution with redshift bins')

        plt.figure(figsize=(10, 8))
        ax = plt.subplot(111)

        z_bins = HISTORY_Z_BINS
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

        sfr_bins = np.arange(mass_bins_from(-3.0), 3.5, 0.2)
        sfr_centers = sfr_bins[:-1] + 0.1
        bin_width = sfr_bins[1] - sfr_bins[0]

        for mi_, m in enumerate(models):
            n_w = dict(zip(m.history_snaps, sfrf_count[m].total()))
            sfr_counts = {s: sfrf_hists[m, s].total() for s in m.history_snaps}
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                phi_snapshots = []
                for snap_idx in snap_indices:
                    if n_w[snap_idx] > 0:
                        phi_snapshots.append(sfr_counts[snap_idx] / (m.volume * bin_width))

                if len(phi_snapshots) == 0:
                    continue

                phi_snapshots = np.array(phi_snapshots)
                phi = np.mean(phi_snapshots, axis=0)
                phi_err = np.std(phi_snapshots, axis=0) / np.sqrt(len(phi_snapshots))

                valid = phi > 0  # a single snapshot per bin has phi_err = 0 and still gets a curve
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}' if mi_ == 0 else None
                ax.plot(sfr_centers[valid], np.log10(phi[valid]),
                        color=colors[i], linewidth=2, ls=m.ls, label=label)
                # Error bands on the first model only, so overlaid models stay readable
                if mi_ == 0:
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
        add_model_linestyle_legend(ax, models, loc='lower left')

        plt.tight_layout()
        save_figure('SFRFunctionEvolution', dpi=300, bbox_inches='tight')

    return add, draw


def history_black_hole_mass_function(models):
    bhmf_targets = [0.1, 1.0, 2.0, 4.0, 6.0, 8.0]
    bhmf_bins = np.arange(mass_bins_from(6.0), 11.5, 0.1)
    bhmf_hists = {(m, i): Hist(bhmf_bins) for m in models for i in range(len(bhmf_targets))}
    bhmf_count = {m: Sum(len(bhmf_targets)) for m in models}

    def add(m):
        counts = []
        for i, target_z in enumerate(bhmf_targets):
            snap_idx = int(np.argmin(np.abs(np.array(m.redshifts) - target_z)))
            n = 0
            if snap_idx in m.history_snaps and snap_idx == m.active:
                bh = m.get(snap_idx, 'BlackHoleMass')
                bh_masses = np.log10(bh[bh > 0.0])
                n = len(bh_masses)
                bhmf_hists[m, i].add(bh_masses)
            counts.append(n)
        bhmf_count[m].add(counts)

    def draw(models):
        # Black Hole Mass Function at specific redshifts
        print('Plotting black hole mass function at specific redshifts')

        plt.figure(figsize=(10, 8))
        ax = plt.subplot(111)

        # Define redshifts to plot (these correspond to the observation files)
        bhmf_redshifts = [0.1, 1.0, 2.0, 4.0, 6.0, 8.0]

        # Define colormap - plasma from dark to light
        colors_bhmf = plt.cm.plasma(np.linspace(0.1, 0.9, len(bhmf_redshifts)))

        # Define mass bins for BHMF
        bhmf_mass_bins = np.arange(mass_bins_from(6.0), 11.5, 0.1)
        bhmf_mass_centers = bhmf_mass_bins[:-1] + 0.05
        bin_width = bhmf_mass_bins[1] - bhmf_mass_bins[0]

        # Observations are dashed here, so the models skip '--'
        model_ls = [ls for ls in MODEL_LINESTYLES if ls != '--'] or ['-']

        # Plot SAGE model predictions for each redshift
        for mi_, m in enumerate(models):
            ls = model_ls[mi_ % len(model_ls)]
            n_w = bhmf_count[m].total()
            bh_counts = [bhmf_hists[m, i].total() for i in range(len(bhmf_redshifts))]
            for i, target_z in enumerate(bhmf_redshifts):
                # Map redshift to closest snapshot
                snap_idx = int(np.argmin(np.abs(np.array(m.redshifts) - target_z)))
                if snap_idx not in m.history_snaps:
                    continue
                actual_z = m.redshifts[snap_idx]
                if n_w[i] > 0:
                    phi = bh_counts[i] / (m.volume * bin_width)

                    valid = phi > 0
                    if np.any(valid):
                        name = 'SAGE' if len(models) == 1 else m.label
                        label = f'z = {actual_z:.1f} ({name})'
                        ax.plot(bhmf_mass_centers[valid], phi[valid],
                               color=colors_bhmf[i], linewidth=2, linestyle=ls, label=label)

        # Load and plot observational data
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
                obs_file = os.path.join(DataDir, obs_files[target_z])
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

        ax.set_yscale('log')
        ax.set_xlim(6.0, 11.0)
        ax.set_ylim(1e-5, 1e-1)

        ax.set_xlabel(r'$\log_{10} M_{\rm BH} [M_\odot]$', fontsize=14)
        ax.set_ylabel(r'$\phi$ [Mpc$^{-3}$ dex$^{-1}$]', fontsize=14)

        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.2))

        leg = ax.legend(loc='upper right', fontsize=9, frameon=False, ncol=2)
        for text in leg.get_texts():
            text.set_fontsize(9)

        plt.tight_layout()
        save_figure('BlackHoleMassFunction', dpi=300, bbox_inches='tight')

    return add, draw


HISTORY_PLOTS_A = [
    history_rcool_to_rvir_above_mshock,
    history_stellar_mass_function_z,
    history_sfr_density,
    history_stellar_mass_density,
    history_sfr_evolution,
    history_stellar_mass_halo_mass_relation,
    history_stellar_mass_function_evolution,
    history_sfr_function_evolution,
    history_black_hole_mass_function,
]


# --------------------------------------------------------
# History plots, part B: quenched fractions, HMF, concentration, metallicity, H2,
# star formation efficiency, central/satellite counts and fractions
# --------------------------------------------------------

def history_add_model_legend(ax, models, loc='lower right', fontsize=10):
    """Second legend naming the models by linestyle, kept alongside the existing one."""
    if len(models) < 2:
        return
    first = ax.get_legend()
    ax.legend(handles=model_legend_handles(models, linestyles=True), loc=loc,
              fontsize=fontsize, frameon=False)
    if first is not None:
        ax.add_artist(first)


def history_quenched_fraction_evolution(models):
    def qf_mass_bins(i):
        if i >= len(HISTORY_Z_BINS) - 4:
            return np.arange(mass_bins_from(8.0), 13.5, 0.1)
        return np.arange(mass_bins_from(7.2), 13.5, 0.1)
    QF_KEYS = ('all', 'allQ', 'cen', 'cenQ', 'sat', 'satQ')
    qf_hists = {(m, i, s): {key: Hist(qf_mass_bins(i)) for key in QF_KEYS} for m in models
                for i, (z_min, z_max) in enumerate(HISTORY_Z_BINS) for s in history_snaps_in_z_range(m, z_min, z_max)}
    qf_count = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            stellar_mass = m.get(snap, 'StellarMass')
            w = np.where(stellar_mass > 0.0)[0]
            counts.append(len(w))
            sfr_total = m.get(snap, 'SfrDisk')[w] + m.get(snap, 'SfrBulge')[w]
            masses = np.log10(stellar_mass[w])
            quenched = sfr_total / stellar_mass[w] < 10.0**sSFRcut
            gtype = m.get(snap, 'Type')[w]
            cen, sat = gtype == 0, gtype >= 1    # orphans (Type 2) are satellites too
            sels = {'all': None, 'allQ': quenched, 'cen': cen, 'cenQ': cen & quenched, 'sat': sat, 'satQ': sat & quenched}
            for i in range(len(HISTORY_Z_BINS)):
                if (m, i, snap) in qf_hists:
                    for key, sel in sels.items():
                        qf_hists[m, i, snap][key].add(masses if sel is None else masses[sel])
        qf_count[m].add(counts)

    def draw(models):
        # Quenched fraction as a function of StellarMass across the same redshift bins (centrals/satellites separated)
        print('Plotting quenched fraction as a function of StellarMass evolution with redshift bins (centrals/satellites)')

        z_bins = HISTORY_Z_BINS
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

        # Centrals and satellites are already told apart by linestyle, so each model gets a panel
        fig, axes = model_panels(models, sharey=True)

        for ax, m in zip(axes, models):
            n_w = dict(zip(m.history_snaps, qf_count[m].total()))
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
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
                for snap_idx in snap_indices:
                    n = {key: h.total() for key, h in qf_hists[m, i, snap_idx].items()}
                    if n_w[snap_idx] > 0:
                        with np.errstate(invalid='ignore', divide='ignore'):
                            all_frac = np.where(n['all'] > 0, n['allQ'] / n['all'], np.nan)
                            cen_frac = np.where(n['cen'] > 0, n['cenQ'] / n['cen'], np.nan)
                            sat_frac = np.where(n['sat'] > 0, n['satQ'] / n['sat'], np.nan)
                        all_snapshots.append(all_frac)
                        central_snapshots.append(cen_frac)
                        satellite_snapshots.append(sat_frac)

                if len(all_snapshots) == 0:
                    continue

                central_snapshots_arr = np.array(central_snapshots)
                cen_frac_mean = np.nanmean(central_snapshots_arr, axis=0)
                sat_frac_mean = np.nanmean(np.array(satellite_snapshots), axis=0)

                # 1-sigma for centrals
                cen_frac_std = np.nanstd(central_snapshots_arr, axis=0)
                valid_cen = ~np.isnan(cen_frac_mean)
                valid_sat = ~np.isnan(sat_frac_mean)

                label = f'{z_min:.1f} < z < {z_max:.1f}'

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
            ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
            leg = ax.legend(loc='upper left', fontsize=8, frameon=False, ncol=3)
            for text in leg.get_texts():
                text.set_fontsize(8)

        axes[0].set_ylabel('Quenched Fraction', fontsize=14)

        plt.tight_layout()
        save_figure('QuenchedFraction.StellarMassFunctionEvolution', fig, dpi=300, bbox_inches='tight')

    return add, draw


def history_halo_mass_function_evolution(models):
    hmf_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
    hmf_hists = {(m, s): Hist(hmf_bins) for m in models for s in m.history_snaps}
    hmf_count = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            halo_mass = m.get(snap, 'Mvir')
            halo_masses = halo_mass[(m.get(snap, 'Type') == 0) & (halo_mass > 0)]
            counts.append(len(halo_masses))
            hmf_hists[m, snap].add(np.log10(halo_masses))
        hmf_count[m].add(counts)

    def draw(models):
        print('Plotting halo mass function evolution')

        plt.figure(figsize=(10, 8))
        ax = plt.subplot(111)

        # Define redshift bins (same as stellar mass function evolution)
        z_bins = HISTORY_Z_BINS

        # Define colormap - from dark to light/orange (same as SMF)
        colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(z_bins)))

        # Mass bins for HMF
        mass_bins = np.arange(mass_bins_from(10.0), 15.0, 0.1)
        mass_centers = mass_bins[:-1] + 0.05
        bin_width = mass_bins[1] - mass_bins[0]

        for k, m in enumerate(models):
            n_w = dict(zip(m.history_snaps, hmf_count[m].total()))
            hmf_counts = {s: hmf_hists[m, s].total() for s in m.history_snaps}
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                # Calculate halo mass function for each snapshot separately
                phi_snapshots = []
                for snap_idx in snap_indices:
                    if n_w[snap_idx] > 0:
                        phi_snapshots.append(hmf_counts[snap_idx] / (m.volume * bin_width))

                if len(phi_snapshots) == 0:
                    continue

                phi_snapshots = np.array(phi_snapshots)

                # Calculate mean and 1-sigma error (standard error of the mean)
                phi = np.mean(phi_snapshots, axis=0)
                phi_err = np.std(phi_snapshots, axis=0) / np.sqrt(len(phi_snapshots))

                # Only plot where we have data
                valid = phi > 0  # a single snapshot per bin has phi_err = 0 and still gets a curve
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}' if k == 0 else None
                ax.plot(mass_centers[valid], np.log10(phi[valid]),
                        color=colors[i], linewidth=2, ls=m.ls, label=label)
                ax.fill_between(mass_centers[valid],
                               np.log10(phi[valid] - phi_err[valid]),
                               np.log10(phi[valid] + phi_err[valid]),
                               color=colors[i], alpha=0.3)

        ax.set_xlim(10.0, 15.0)
        ax.set_ylim(-6, -0.5)

        ax.set_xlabel(r'$\log_{10} M_{\rm vir}$ [$M_\odot$]', fontsize=14)
        ax.set_ylabel(r'$\log_{10}\phi$ [Mpc$^{-3}$ dex$^{-1}$]', fontsize=14)
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))

        leg = ax.legend(loc='upper right', fontsize=10, frameon=False)
        for text in leg.get_texts():
            text.set_fontsize(10)
        history_add_model_legend(ax, models, loc='lower left')

        plt.tight_layout()
        save_figure('HaloMassFunctionEvolution', dpi=300, bbox_inches='tight')

    return add, draw


def history_concentration_evolution(models):
    conc_edges = [1e10, 1e11, 1e12, 1e13, 1e15]    # the mass bins' edges (Msun)
    conc_stats = {(m, s): BinStats(conc_edges, value_range=(0.0, 100.0)) for m in models for s in m.history_snaps}
    conc_count = {m: Sum((len(m.history_snaps), 2)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            conc = m.get(snap, 'Concentration')
            mvir = m.get(snap, 'Mvir')
            counts.append((len(conc), len(mvir)))
            w = conc > 0
            conc_stats[m, snap].add(mvir[w], conc[w])
        conc_count[m].add(counts)

    def draw(models):
        print('Plotting median concentration vs redshift by mass bin')

        plt.figure(figsize=(10, 7))
        ax = plt.subplot(111)

        mass_bins = [
            (1e10, 1e11, r'$10^{10} - 10^{11}$'),
            (1e11, 1e12, r'$10^{11} - 10^{12}$'),
            (1e12, 1e13, r'$10^{12} - 10^{13}$'),
            (1e13, 1e15, r'$10^{13} - 10^{15}$'),
        ]
        colors_cm = ['dodgerblue', 'forestgreen', 'darkorange', 'firebrick']

        for k, m in enumerate(models):
            z_arr = []
            medians = {i: [] for i in range(len(mass_bins))}
            p16 = {i: [] for i in range(len(mass_bins))}
            p84 = {i: [] for i in range(len(mass_bins))}

            n_conc = conc_count[m].total()
            for k_snap, snap in enumerate(m.history_snaps):
                stats = conc_stats[m, snap].total()
                if n_conc[k_snap, 0] == 0 or n_conc[k_snap, 1] == 0:
                    continue

                z_arr.append(m.redshifts[snap])

                for i, (mlo, mhi, _) in enumerate(mass_bins):
                    if stats.n[i] >= 5:
                        lo_, mid_, hi_ = (stats.percentile(q)[i] for q in (16, 50, 84))
                        medians[i].append(mid_)
                        p16[i].append(lo_)
                        p84[i].append(hi_)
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
                    ax.plot(z_arr[valid], med[valid], color=colors_cm[i], lw=2.5, ls=m.ls,
                            label=label + r' $M_\odot$' if k == 0 else None)
                    ax.fill_between(z_arr[valid], lo[valid], hi[valid],
                                    color=colors_cm[i], alpha=0.15)

        ax.set_xlabel(r'Redshift $z$', fontsize=14)
        ax.set_ylabel(r'Concentration $c$', fontsize=14)
        ax.legend(loc='upper right', fontsize=12, frameon=False)
        history_add_model_legend(ax, models, loc='upper left', fontsize=12)
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 30)

        plt.tight_layout()
        save_figure('ConcentrationEvolution', dpi=300, bbox_inches='tight')

    return add, draw


def history_metallicity_evolution(models):
    metal_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
    metal_stats = {(m, s): BinStats(metal_bins) for m in models for s in m.history_snaps}
    metal_count = {m: Sum(len(m.history_snaps)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            stellar_mass = m.get(snap, 'StellarMass')
            metals = m.get(snap, 'MetalsStellarMass')
            w = np.where((stellar_mass > 0.0) & (metals > 0.0))[0]
            counts.append(len(w))
            metal_stats[m, snap].add(np.log10(stellar_mass[w]), np.log10(metals[w] / stellar_mass[w]))
        metal_count[m].add(counts)

    def draw(models):
        print('Plotting metallicity vs stellar mass at different redshifts')

        plt.figure(figsize=(10, 7))
        ax = plt.subplot(111)

        z_bins = HISTORY_Z_BINS
        colors_z = plt.cm.viridis(np.linspace(0.1, 0.9, len(z_bins)))

        mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
        mass_centers = mass_bins[:-1] + 0.05

        for k, m in enumerate(models):
            n_w = dict(zip(m.history_snaps, metal_count[m].total()))
            for s in m.history_snaps:
                metal_stats[m, s].total()
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                metallicity_snapshots = []
                for snap_idx in snap_indices:
                    if n_w[snap_idx] > 0:
                        metallicity_snapshots.append(metal_stats[m, snap_idx].mean())

                if len(metallicity_snapshots) == 0:
                    continue

                metallicity_means_stack = np.array(metallicity_snapshots)
                metallicity_mean = np.nanmean(metallicity_means_stack, axis=0)
                metallicity_err = np.nanstd(metallicity_means_stack, axis=0) / np.sqrt(len(metallicity_means_stack))
                valid = ~np.isnan(metallicity_mean) & ~np.isnan(metallicity_err)
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}' if k == 0 else None
                ax.plot(mass_centers[valid], metallicity_mean[valid], color=colors_z[i], linewidth=2, ls=m.ls, label=label)
                ax.fill_between(mass_centers[valid],
                               metallicity_mean[valid] - metallicity_err[valid],
                               metallicity_mean[valid] + metallicity_err[valid],
                               color=colors_z[i], alpha=0.3)

        ax.set_xlabel(r'$\log_{10} M_* [M_\odot]$', fontsize=14)
        ax.set_ylabel(r'$\log_{10} Z$', fontsize=14)
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
        leg = ax.legend(loc='upper left', fontsize=10, frameon=False)
        for text in leg.get_texts():
            text.set_fontsize(10)
        history_add_model_legend(ax, models)

        plt.tight_layout()
        save_figure('MetallicityEvolution', dpi=300, bbox_inches='tight')

    return add, draw


def history_h2_fraction_evolution(models):
    h2_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
    h2_stats = {(m, s): BinStats(h2_bins) for m in models for s in m.history_snaps}
    h2_count = {m: Sum((len(m.history_snaps), 2)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            mstar = m.get(snap, 'StellarMass')
            h2 = m.get(snap, 'H2gas')
            cold = m.get(snap, 'ColdGas')
            w = np.where((mstar > 0.0) & (cold > 0.0))[0]
            counts.append((len(mstar), len(w)))
            h2_stats[m, snap].add(np.log10(mstar[w]), np.clip(h2[w] / (cold[w] * 0.74), 0.0, 1.0))
        h2_count[m].add(counts)

    def draw(models):
        print('Plotting H2 fraction vs stellar mass at different redshifts')

        plt.figure(figsize=(10, 7))
        ax = plt.subplot(111)

        z_bins = HISTORY_Z_BINS
        colors_z = plt.cm.viridis(np.linspace(0.1, 0.9, len(z_bins)))

        HYDROGEN_MASS_FRAC = 0.74
        mass_bins = np.arange(mass_bins_from(7.2), 12.5, 0.1)
        mass_centers = mass_bins[:-1] + 0.05

        for k, m in enumerate(models):
            n_w = dict(zip(m.history_snaps, h2_count[m].total()))
            for s in m.history_snaps:
                h2_stats[m, s].total()
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                h2_fraction_snapshots = []
                for snap_idx in snap_indices:
                    n_all, n_sel = n_w[snap_idx]
                    if n_all == 0 or n_sel == 0:
                        continue
                    h2_fraction_snapshots.append(h2_stats[m, snap_idx].mean())

                if len(h2_fraction_snapshots) == 0:
                    continue

                h2_frac_means_stack = np.array(h2_fraction_snapshots)
                h2_frac_mean = np.nanmean(h2_frac_means_stack, axis=0)
                h2_frac_err = np.nanstd(h2_frac_means_stack, axis=0) / np.sqrt(len(h2_frac_means_stack))
                valid = ~np.isnan(h2_frac_mean) & ~np.isnan(h2_frac_err)
                if not np.any(valid):
                    continue

                label = f'{z_min:.1f} < z < {z_max:.1f}' if k == 0 else None
                ax.plot(mass_centers[valid], h2_frac_mean[valid], color=colors_z[i], linewidth=2, ls=m.ls, label=label)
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
        history_add_model_legend(ax, models)

        plt.tight_layout()
        save_figure('H2FractionEvolution', dpi=300, bbox_inches='tight')

    return add, draw


def history_z_to_age_gyr(z, OmegaM, OmegaL, Hubble_h):
    # Numerical integration of dt/dz for flat LCDM; 1/H0 in Gyr = 9.778/h
    z_int = np.linspace(z, 1000.0, 10000)
    E_z = np.sqrt(OmegaM * (1 + z_int)**3 + OmegaL)
    return (9.778 / Hubble_h) * np.trapezoid(1.0 / ((1 + z_int) * E_z), z_int)


def history_star_formation_efficiency(models):
    ALL = [-np.inf, np.inf]    # one bin holding every galaxy
    sfe_stats = {(m, s): BinStats(ALL, value_range=(-15.0, 5.0)) for m in models for s in m.history_snaps}
    sfe_count = {m: Sum((len(m.history_snaps), 2)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            mstar = m.get(snap, 'StellarMass')
            mvir = m.get(snap, 'Mvir')
            w = np.where((m.get(snap, 'Type') == 0) & (mstar > 0) & (mvir > 0))[0]
            counts.append((min(len(mstar), len(mvir)), len(w)))
            log_sfe = np.log10(mstar[w] / (mvir[w] * m.BaryonFrac))
            sfe_stats[m, snap].add(log_sfe, log_sfe)
        sfe_count[m].add(counts)

    def draw(models):
        print('Plotting star formation efficiency across cosmic time')

        plt.figure(figsize=(10, 7))
        ax = plt.subplot(111)

        t_today = 0.0
        for m in models:
            f_baryon = m.BaryonFrac  # Cosmological baryon fraction Omega_b / Omega_m
            OmegaM = m.Omega
            OmegaL = m.OmegaLambda

            t_arr_sfe = []
            med_sfe = []
            p16_sfe = []
            p84_sfe = []

            n_sfe = sfe_count[m].total()
            for k_snap, snap in enumerate(m.history_snaps):
                stats = sfe_stats[m, snap].total()
                if n_sfe[k_snap, 0] == 0 or n_sfe[k_snap, 1] < 5:
                    continue

                t_arr_sfe.append(history_z_to_age_gyr(m.redshifts[snap], OmegaM, OmegaL, m.Hubble_h))
                lo_, mid_, hi_ = (10.0**stats.percentile(q)[0] for q in (16, 50, 84))    # (percentiles of log sfe)
                med_sfe.append(mid_)
                p16_sfe.append(lo_)
                p84_sfe.append(hi_)

            # Sort by ascending cosmic time so the line and fill render correctly
            sort_idx = np.argsort(t_arr_sfe)
            t_arr_sfe = np.array(t_arr_sfe)[sort_idx]
            med_sfe = np.array(med_sfe)[sort_idx]
            p16_sfe = np.array(p16_sfe)[sort_idx]
            p84_sfe = np.array(p84_sfe)[sort_idx]

            t_today = max(t_today, history_z_to_age_gyr(0.0, OmegaM, OmegaL, m.Hubble_h))

            ax.plot(t_arr_sfe, med_sfe, color=m.color, lw=2.5, label=m.label)
            ax.fill_between(t_arr_sfe, p16_sfe, p84_sfe, color=m.color, alpha=0.3)

        ax.set_yscale('log')
        ax.set_xlim(t_today, 0.3)
        ax.set_ylim(1e-6, 1.0)
        ax.set_xlabel(r'Cosmic time [Gyr]', fontsize=14)
        ax.set_ylabel(r'$\varepsilon_* = M_* \,/\, (f_b \cdot M_{\rm vir})$', fontsize=14)
        ax.xaxis.set_minor_locator(plt.MultipleLocator(1))
        ax.legend(loc='lower left', fontsize=12, frameon=False)

        plt.tight_layout()
        save_figure('StarFormationEfficiency', dpi=300, bbox_inches='tight')

    return add, draw


def history_central_satellite_counts(models):
    cs_counts = {m: Sum((len(m.history_snaps), 2)) for m in models}

    def add(m):
        types = [m.get(snap, 'Type') if snap == m.active else np.zeros(0) for snap in m.history_snaps]
        cs_counts[m].add([(np.count_nonzero(t == 0), np.count_nonzero(t >= 1)) for t in types])

    def draw(models):
        print('Plotting histogram of Centrals with satellites overlaid as a function of redshift')

        z_bins = HISTORY_Z_BINS
        colors = plt.cm.cividis(np.linspace(0.1, 0.9, len(z_bins)))

        # Bar colour already means redshift bin, so each model gets a panel
        fig, axes = model_panels(models, ncols_max=2, panel_size=(10, 7), sharey=True)

        for ax, m in zip(axes, models):
            n_cs = dict(zip(m.history_snaps, cs_counts[m].total()))
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                central_counts = []
                satellite_counts = []
                for snap_idx in snap_indices:
                    central_counts.append(n_cs[snap_idx][0])
                    satellite_counts.append(n_cs[snap_idx][1])  # >= 1: orphans (Type 2) are satellites too

                central_mean = np.mean(central_counts)
                satellite_mean = np.mean(satellite_counts)
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.bar(i - 0.15, central_mean, width=0.3, color=colors[i])
                ax.bar(i + 0.15, satellite_mean, width=0.3, color=colors[i], alpha=0.5)

            ax.set_xlim(-0.5, len(z_bins) - 0.5)
            ax.set_xticks(range(len(z_bins)))
            ax.set_xticklabels([f'{z_min:.1f}-{z_max:.1f}' for z_min, z_max in z_bins], rotation=45, ha='right')
            ax.set_xlabel('Redshift range', fontsize=14)

        axes[0].set_ylim(0, 1.1 * max(axes[0].get_ylim()))
        axes[0].set_ylabel('Average Count', fontsize=14)
        # Bar colour follows the redshift bin (labelled on the x axis); the key only
        # distinguishes the solid central bars from the lighter satellite bars.
        key = [Patch(facecolor='grey', label='Centrals (left bar)'),
               Patch(facecolor='grey', alpha=0.5, label='Satellites (right bar)')]
        axes[0].legend(handles=key, loc='upper right', fontsize=10, frameon=False)

        plt.tight_layout()
        save_figure('CentralSatelliteCounts', fig, dpi=300, bbox_inches='tight')

    return add, draw


def history_central_satellite_fraction(models):
    csf_counts = {m: Sum((len(m.history_snaps), 3)) for m in models}

    def add(m):
        types = [m.get(snap, 'Type') if snap == m.active else np.zeros(0) for snap in m.history_snaps]
        csf_counts[m].add([(len(t), np.count_nonzero(t == 0), np.count_nonzero(t >= 1)) for t in types])

    def draw(models):
        print('Plotting central/satellite fraction as a function of redshift')

        plt.figure(figsize=(10, 7))
        ax = plt.subplot(111)

        z_max_all = 0.0
        for k, m in enumerate(models):
            z_arr_cs = []
            central_frac = []
            satellite_frac = []

            for snap, (n_total, n_cen, n_sat) in zip(m.history_snaps, csf_counts[m].total()):
                if n_total == 0:
                    continue
                z_arr_cs.append(m.redshifts[snap])
                central_frac.append(n_cen / n_total)
                satellite_frac.append(n_sat / n_total)

            sort_idx = np.argsort(z_arr_cs)
            z_arr_cs = np.array(z_arr_cs)[sort_idx]
            central_frac = np.array(central_frac)[sort_idx]
            satellite_frac = np.array(satellite_frac)[sort_idx]
            if len(z_arr_cs) > 0:
                z_max_all = max(z_max_all, z_arr_cs.max())

            ax.plot(z_arr_cs, central_frac, color='steelblue', lw=2.5, ls=m.ls, label='Centrals' if k == 0 else None)
            ax.plot(z_arr_cs, satellite_frac, color='firebrick', lw=2.5, ls=m.ls, label='Satellites' if k == 0 else None)

        ax.set_xlim(0, z_max_all if z_max_all > 0 else 12)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(r'Redshift $z$', fontsize=14)
        ax.set_ylabel('Fraction', fontsize=14)
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.5))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.legend(loc='center right', fontsize=12, frameon=False)
        history_add_model_legend(ax, models, loc='upper right', fontsize=12)

        plt.tight_layout()
        save_figure('CentralSatelliteFraction', dpi=300, bbox_inches='tight')

    return add, draw


def history_central_satellite_fraction_massive_quiescent(models):
    # The top 10% in stellar mass at each snapshot, M* >= its 90th percentile, found in two
    # looks at the files: the first counts galaxies in fine bins of log M* (all, and the
    # quiescent centrals and satellites); the second keeps the few galaxies in the bins that
    # hold the two order statistics either side of the percentile, which settle it exactly.
    ALL = [-np.inf, np.inf]    # one bin holding every galaxy
    MQ_KEYS = ('all', 'q_cen', 'q_sat')
    mq_stats = {(m, s): {key: BinStats(ALL, value_range=(-5.0, 15.0)) for key in MQ_KEYS} for m in models for s in m.history_snaps}
    mq_count = {m: Sum((len(m.history_snaps), 2)) for m in models}
    mq_window = {}             # (m, snap) -> (first bin, last bin, galaxies below the first bin, k0, k1, fraction)
    mq_edge = {}               # (m, snap) -> the window's galaxies: lists of M*, quiescent, type

    def mq_galaxies(m, snap):
        """log M* (as binned), M*, quiescent and type of the galaxies with M* > 0."""
        mstar = m.get(snap, 'StellarMass')
        w = np.where(mstar > 0.0)[0]
        z = m.redshifts[snap]
        inv_H0_yr = (9.778 / m.Hubble_h) * 1.0e9  # 1/H0 in years
        ssfr_thresh = 0.2 * np.sqrt(m.Omega * (1.0 + z)**3 + m.OmegaLambda) / inv_H0_yr
        quiescent = (m.get(snap, 'SfrDisk')[w] + m.get(snap, 'SfrBulge')[w]) / mstar[w] < ssfr_thresh
        return np.log10(mstar[w]), mstar[w], quiescent, m.get(snap, 'Type')[w], len(mstar)

    def add(m):
        counts = []
        for snap in m.history_snaps:
            log_m, _, quiescent, types, n_all = mq_galaxies(m, snap)
            counts.append((n_all, len(log_m)))
            for key, sel in (('all', None), ('q_cen', quiescent & (types == 0)), ('q_sat', quiescent & (types >= 1))):
                x = log_m if sel is None else log_m[sel]
                mq_stats[m, snap][key].add(x, x)
        mq_count[m].add(counts)

    def between():
        for m in models:
            for snap in m.history_snaps:
                stats = mq_stats[m, snap]
                for key in MQ_KEYS:
                    stats[key].total()
                n = int(round(stats['all'].n[0]))
                if n == 0:
                    continue
                pos = 0.9 * (n - 1)    # as np.percentile
                k0 = int(np.floor(pos))
                k1 = min(k0 + 1, n - 1)
                cum = np.cumsum(stats['all'].q[0])
                b0, b1 = (int(np.searchsorted(cum, k, side='right')) for k in (k0, k1))
                mq_window[m, snap] = (b0, b1, int(cum[b0 - 1]) if b0 > 0 else 0, k0, k1, pos - k0)
                mq_edge[m, snap] = ([], [], [])

    def add2(m):
        for snap in m.history_snaps:
            if (m, snap) not in mq_window:
                continue
            b0, b1 = mq_window[m, snap][:2]
            log_m, mstar, quiescent, types, _ = mq_galaxies(m, snap)
            lo_, hi_ = mq_stats[m, snap]['all'].value_range
            fine = mq_stats[m, snap]['all'].fine
            k = np.clip(((log_m.astype(np.float64) - lo_) / (hi_ - lo_) * fine).astype(np.int64), 0, fine - 1)    # as BinStats
            sel = (k >= b0) & (k <= b1)
            for store, values in zip(mq_edge[m, snap], (mstar[sel], quiescent[sel], types[sel])):
                store.append(values)

    def draw(models):
        print('Plotting central/satellite fraction of most massive quiescent galaxies vs redshift')

        plt.figure(figsize=(10, 7))
        ax = plt.subplot(111)

        z_max_all = 0.0
        for k, m in enumerate(models):
            OmegaM_cs = m.Omega
            OmegaL_cs = m.OmegaLambda
            inv_H0_yr = (9.778 / m.Hubble_h) * 1.0e9  # 1/H0 in years

            z_arr_mq = []
            central_frac_mq = []
            satellite_frac_mq = []

            n_mq = mq_count[m].total()
            for k_snap, snap in enumerate(m.history_snaps):
                if n_mq[k_snap, 0] == 0:
                    continue
                if n_mq[k_snap, 1] < 10:
                    continue

                # the 90th percentile from its two neighbouring order statistics, which lie in
                # the window of fine bins b0..b1 (every rank's galaxies there gathered)
                b0, b1, below, k0, k1, frac = mq_window[m, snap]
                parts = [np.concatenate(v) if v else np.array([]) for v in mq_edge[m, snap]]
                if NRANKS > 1:
                    gathered = COMM.allgather(parts)
                    parts = [np.concatenate([g[i] for g in gathered]) for i in range(3)]
                edge_mass, edge_q, edge_type = parts
                ordered = np.sort(edge_mass)
                mass_thresh = np.percentile([ordered[k0 - below], ordered[k1 - below]], 100.0 * frac)
                above = edge_mass >= mass_thresh
                stats = mq_stats[m, snap]
                n_massive = stats['all'].q[0, b1 + 1:].sum() + np.count_nonzero(above)
                if n_massive == 0:
                    continue

                z = m.redshifts[snap]
                q_above = above & edge_q.astype(bool)
                n_cen = stats['q_cen'].q[0, b1 + 1:].sum() + np.count_nonzero(q_above & (edge_type == 0))
                n_sat = stats['q_sat'].q[0, b1 + 1:].sum() + np.count_nonzero(q_above & (edge_type >= 1))  # >= 1: orphans (Type 2) are satellites too
                n_q = n_cen + n_sat
                if n_q == 0:
                    continue

                z_arr_mq.append(z)
                central_frac_mq.append(n_cen / n_q)
                satellite_frac_mq.append(n_sat / n_q)

            sort_idx = np.argsort(z_arr_mq)
            z_arr_mq = np.array(z_arr_mq)[sort_idx]
            central_frac_mq = np.array(central_frac_mq)[sort_idx]
            satellite_frac_mq = np.array(satellite_frac_mq)[sort_idx]
            if len(z_arr_mq) > 0:
                z_max_all = max(z_max_all, z_arr_mq.max())

            ax.plot(z_arr_mq, central_frac_mq, color='steelblue', lw=2.5, ls=m.ls, label='Centrals' if k == 0 else None)
            ax.plot(z_arr_mq, satellite_frac_mq, color='firebrick', lw=2.5, ls=m.ls, label='Satellites' if k == 0 else None)

        ax.set_xlim(0, z_max_all if z_max_all > 0 else 12)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(r'Redshift $z$', fontsize=14)
        ax.set_ylabel('Fraction (top 10% $M_*$, sSFR $< 0.2/t_{\\rm H}$)', fontsize=14)
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.5))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.05))
        ax.legend(loc='center right', fontsize=12, frameon=False)
        history_add_model_legend(ax, models, loc='upper right', fontsize=12)

        plt.tight_layout()
        save_figure('CentralSatelliteFraction_MassiveQuiescent', dpi=300, bbox_inches='tight')

    return add, draw, between, add2


def history_quenched_central_satellite_counts(models):
    qcs_counts = {m: Sum((len(m.history_snaps), 2)) for m in models}

    def add(m):
        counts = []
        for snap in m.history_snaps:
            types = m.get(snap, 'Type')
            with np.errstate(invalid='ignore', divide='ignore'):
                quenched = (m.get(snap, 'SfrDisk') + m.get(snap, 'SfrBulge')) / m.get(snap, 'StellarMass') < 10.0**sSFRcut
            counts.append((np.count_nonzero((types == 0) & quenched), np.count_nonzero((types >= 1) & quenched)))
        qcs_counts[m].add(counts)

    def draw(models):
        print('Plotting histogram of quiecent centrals with satellites overlaid as a function of redshift')

        z_bins = HISTORY_Z_BINS
        colors = plt.cm.cividis(np.linspace(0.1, 0.9, len(z_bins)))

        # Bar colour already means redshift bin, so each model gets a panel
        fig, axes = model_panels(models, ncols_max=2, panel_size=(10, 7), sharey=True)

        for ax, m in zip(axes, models):
            n_qcs = dict(zip(m.history_snaps, qcs_counts[m].total()))
            for i, (z_min, z_max) in enumerate(z_bins):
                snap_indices = history_snaps_in_z_range(m, z_min, z_max)
                if len(snap_indices) == 0:
                    continue

                quenched_central_counts = []
                quenched_satellite_counts = []
                for snap_idx in snap_indices:
                    quenched_central_counts.append(n_qcs[snap_idx][0])
                    quenched_satellite_counts.append(n_qcs[snap_idx][1])  # >= 1: orphans too

                central_mean = np.mean(quenched_central_counts)
                satellite_mean = np.mean(quenched_satellite_counts)
                label = f'{z_min:.1f} < z < {z_max:.1f}'
                ax.bar(i - 0.15, central_mean, width=0.3, color=colors[i])
                ax.bar(i + 0.15, satellite_mean, width=0.3, color=colors[i], alpha=0.5)

            ax.set_xlim(-0.5, len(z_bins) - 0.5)
            ax.set_xticks(range(len(z_bins)))
            ax.set_xticklabels([f'{z_min:.1f}-{z_max:.1f}' for z_min, z_max in z_bins], rotation=45, ha='right')
            ax.set_xlabel('Redshift range', fontsize=14)

        axes[0].set_ylim(0, 1.1 * max(axes[0].get_ylim()))
        axes[0].set_ylabel('Average Count', fontsize=14)
        # Bar colour follows the redshift bin (labelled on the x axis); the key only
        # distinguishes the solid central bars from the lighter satellite bars.
        key = [Patch(facecolor='grey', label='Quenched Centrals (left bar)'),
               Patch(facecolor='grey', alpha=0.5, label='Quenched Satellites (right bar)')]
        axes[0].legend(handles=key, loc='upper right', fontsize=10, frameon=False)

        plt.tight_layout()
        save_figure('QuenchedCentralSatelliteCounts', fig, dpi=300, bbox_inches='tight')

    return add, draw


def history_sed_evolution(models):
    ALL = [-np.inf, np.inf]    # one bin holding every galaxy
    use = [m for m in models if 'LIR' in m.sed_fields]
    common = sorted(set.intersection(*[{f for f in m.sed_fields if f.startswith('Mag_')} for m in use])) if use else []
    sed_mag_field = 'Mag_Sdss_r' if 'Mag_Sdss_r' in common else (common[0] if common else None)
    sed_ranges = {'LIR': (0.0, 16.0)}    # log10 L_IR; magnitudes (-40, 10)
    sed_stats = {(m, s, field): BinStats(ALL, value_range=sed_ranges.get(field, (-40.0, 10.0)))
                 for m in use for s in m.history_snaps for field in (sed_mag_field, 'LIR') if field is not None}

    def add(m):
        for snap in m.history_snaps:
            if snap != m.active:    # (run_plots reads one snapshot at a time)
                continue
            for field in (sed_mag_field, 'LIR'):
                if (m, snap, field) in sed_stats:
                    values = m.get_sed(snap, field)
                    if field == 'LIR':
                        values = np.log10(values[values > 0])
                    values = values[np.isfinite(values)]
                    sed_stats[m, snap, field].add(values, values)

    def draw(models):
        print('Plotting the evolution of magnitude and infrared luminosity (SED files)')
        models = sed_models(models, 'SEDEvolution', ['LIR'])
        if not models:
            return

        # The r band, or the first band every model has
        common = sorted(set.intersection(*[{f for f in m.sed_fields if f.startswith('Mag_')} for m in models]))
        mag_field = 'Mag_Sdss_r' if 'Mag_Sdss_r' in common else (common[0] if common else None)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, field in zip(axes, (mag_field, 'LIR')):
            if field is None:
                ax.text(0.5, 0.5, 'No band in common', ha='center', transform=ax.transAxes)
                continue
            for m in models:
                z, percentiles = [], []
                for snap in m.history_snaps:
                    stats = sed_stats[m, snap, field].total()
                    if stats.n[0] > 0:
                        z.append(m.redshift(snap))
                        percentiles.append([stats.percentile(q)[0] for q in (16, 50, 84)])
                if z:
                    low, median, high = np.transpose(percentiles)
                    ax.fill_between(z, low, high, color=m.color, alpha=0.2, lw=0)
                    ax.plot(z, median, color=m.color, lw=2, ls=m.ls, label=f'{m.label}: median, 16th-84th')
            ax.set_xlabel(r'Redshift $z$', fontsize=14)
            ax.legend(loc='best', fontsize=10, frameon=False)
        if mag_field is not None:
            axes[0].set_ylabel(f'Absolute AB magnitude ({mag_field[4:]})', fontsize=14)
            axes[0].invert_yaxis()    # brighter up
        axes[1].set_ylabel(r'$\log_{10} (L_{\rm IR} / L_\odot)$', fontsize=14)

        plt.tight_layout()
        save_figure('SEDEvolution', fig, dpi=300, bbox_inches='tight')

    return add, draw


HISTORY_PLOTS_B = [
    history_quenched_fraction_evolution,
    history_halo_mass_function_evolution,
    history_concentration_evolution,
    history_metallicity_evolution,
    history_h2_fraction_evolution,
    history_star_formation_efficiency,
    history_central_satellite_counts,
    history_central_satellite_fraction,
    history_central_satellite_fraction_massive_quiescent,
    history_quenched_central_satellite_counts,
    history_sed_evolution,
]


LOCAL_PLOTS = LOCAL_PLOTS_A + LOCAL_PLOTS_B
HISTORY_PLOTS = HISTORY_PLOTS_A + HISTORY_PLOTS_B

# ==================================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Plot SAGE26 local and history diagnostics for the models in MODELS')
    parser.add_argument('--local', action='store_true', help='Only the single-snapshot plots')
    parser.add_argument('--history', action='store_true', help='Only the redshift-evolution plots')
    parser.add_argument('--only', nargs='+', default=None, metavar='NAME',
                        help='Only the plot functions whose names contain one of these strings')
    parser.add_argument('--model', nargs='+', action='append', default=None,
                        metavar=('DIR', 'LABEL'),
                        help='A model to plot: its output directory (or a quoted model_*.hdf5 '
                             'glob) and an optional label. Repeat for several models; given, '
                             'they replace MODELS.')
    parser.add_argument('-o', '--output-dir', type=str, default=None,
                        help='Where the figures go (default: OUTPUT_DIR)')
    parser.add_argument('-s', '--snapshot', type=int, default=None,
                        help='Snapshot for the local plots (default: LOCAL_SNAP, else the latest)')
    args = parser.parse_args()
    for spec in args.model or []:
        if len(spec) > 2:
            parser.error(f'--model takes a directory and an optional label, not {spec}')
    return args


if __name__ == '__main__':

    print('Running allresults (compare)\n')
    args = parse_arguments()

    if args.model:
        MODELS = [{'dir': os.path.abspath(spec[0]),
                   'label': spec[1] if len(spec) > 1 else os.path.basename(os.path.normpath(spec[0]))}
                  for spec in args.model]
    if args.snapshot is not None:
        LOCAL_SNAP = args.snapshot
    if args.output_dir:
        OutputDir = os.path.abspath(args.output_dir)
    else:
        OutputDir = OUTPUT_DIR if os.path.isabs(OUTPUT_DIR) else os.path.join(TOP_DIR, OUTPUT_DIR)
    if not OutputDir.endswith(os.sep):
        OutputDir += os.sep
    os.makedirs(OutputDir, exist_ok=True)
    DataDir = DATA_DIR if DATA_DIR is not None else os.path.join(SCRIPT_DIR, '..', 'data')

    print(f'Cuts: Len >= {PARTICLE_LEN_CUT}, Mvir >= {MVIR_CUT:.3g} Msun, '
          f'sSFR cut = {sSFRcut}')
    print('Models:')
    colors = model_colors(len(MODELS))
    models = [Model(spec, colors[i], MODEL_LINESTYLES[i % len(MODEL_LINESTYLES)])
              for i, spec in enumerate(MODELS)]
    MASS_SHIFT = min(resolution_shift(m.PartMass) for m in models)    # down to the finest model's resolution
    print(f'Output directory: {OutputDir}\n')

    run_local = args.local or not args.history
    run_history = args.history or not args.local
    plots = (LOCAL_PLOTS if run_local else []) + (HISTORY_PLOTS if run_history else [])
    if args.only:
        plots = [p for p in plots if any(s in p.__name__ for s in args.only)]

    print(f'Drawing {len(plots)} plots on {NRANKS} rank(s), reading one file at a time\n')
    run_plots(plots, models)
