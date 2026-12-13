#!/usr/bin/env python
"""
paper3_plots.py -- Paper III (the intracluster stars, SAGE16 vs SAGE26): figures
and the numbers the text quotes.

Figures:
  1  f_ICS against halo mass at z = 0 (top) and for clusters against z (bottom),
     SAGE16 and SAGE26 against the observed ICL fractions
  2  The ICS mass function at eight redshifts, split by host halo mass
  3  Growth of the BCG's main progenitor against Lidman+12 and Lin+13
  4  (discussion) f_ICS against halo mass for SAGE26 at beta_clock = 0.5, 1, 2

Definitions:
  * f_ICS = m_ICS / (m_ICS + m*,halo), where m*,halo is the stellar mass of
    every galaxy in the FOF halo (central + satellites) and m_ICS is summed over
    the halo.  Haloes are grouped by CentralGalaxyIndex.
  * groups: 1e13 <= Mvir < 1e14 Msun; clusters: Mvir >= 1e14 Msun.
  * "as observed": f_ICS + delta, delta = -0.09 (band -0.13 to -0.05), floored
    at 0 -- the mean observed-minus-simulated ICL fraction of Brough et al.
    (2024, sec. 4.3, Table 3) for 1e14-1e14.5 Msun clusters at z ~ 0.  Treating
    the radius-less model ICS as their 100 kpc - 1 Mpc ICL is our assumption.
  * kinematic conversion (printed only): f_obs = f (0.36 - 0.23 f), Brough+24.
  * BCG main progenitor: the galaxy with the z = 0 central's GalaxyIndex, which
    SAGE keeps along the main branch.

The runs (input/paper3/*.par) are microUchuu with outputs only at the
snapshots used here: 49 44 39 34 32 27 23 17 13 10 9.  The z = 0 snapshot is
the last one (fix_flybys removed).

Usage (from anywhere; paths are relative to the SAGE26 root):
    python plotting/paper3_plots.py                 # microUchuu runs in output/paper3/
    python plotting/paper3_plots.py --box big       # miniUchuu runs: output/miniUchuu{,_vanilla,
                                                    #   _betaclock_05,_betaclock_10}/
                                                    #   -> figures in output/miniUchuu/paper3/
    python plotting/paper3_plots.py --figs 1 3      # only some figures
    python plotting/paper3_plots.py --replot        # redraw from the saved reductions
    python plotting/paper3_plots.py --run SAGE26=/path/to/run/ --run SAGE16=/path/

Runs that are missing are skipped.
"""

import os
import sys
import glob
import time
import pickle
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import h5py as h5

try:
    sys.stdout.reconfigure(line_buffering=True)   # batch jobs: show progress as it happens
except AttributeError:
    pass
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ========================== CONFIGURATION ==========================

# name -> (directory, colour, line style, beta_clock).  The first two are the
# paper's comparison; the beta_clock runs are for the discussion (figure 4).
RUNS = {
    'SAGE16':           ('./output/paper3/sage16/',         'purple',    '--', 2.0),
    'SAGE26':           ('./output/paper3/sage26/',         'steelblue', '-',  2.0),
    'SAGE26_beta1.0':   ('./output/paper3/sage26_beta1.0/', '#bf3984',   ':',  1.0),
    'SAGE26_beta0.5':   ('./output/paper3/sage26_beta0.5/', '#fb9f3a',   '-.', 0.5),
}
# --box big: the 400 Mpc/h miniUchuu runs (directory names on the supercomputer)
BIG_DIRS = {
    'SAGE16':         './output/miniUchuu_vanilla/',
    'SAGE26':         './output/miniUchuu/',
    'SAGE26_beta1.0': './output/miniUchuu_betaclock_10/',
    'SAGE26_beta0.5': './output/miniUchuu_betaclock_05/',
}
MAIN = ('SAGE16', 'SAGE26')          # figures 1-3
REFERENCE = 'SAGE16'                 # residual strips are run / SAGE16
BETA_RUNS = ('SAGE26_beta0.5', 'SAGE26_beta1.0', 'SAGE26')   # figure 4

OUT_DIR = './output/paper3/plots/'
REDUCTIONS = os.path.join(OUT_DIR, 'paper3_reductions.pkl')
FORMATS = ('.pdf', '.png')
WORKERS = 4

MSUN_G = 1.989e33
GROUP_LO, GROUP_HI, CLUSTER_LO = 1e13, 1e14, 1e14
MVIR_BINS = np.arange(11.0, 15.51, 0.25)
MIN_COUNT = 10                       # haloes needed in a mass bin
MIN_CLUSTERS = 3                     # clusters needed at a redshift
MF_EDGES = np.arange(4.5, 12.76, 0.25)
MF_BW = 0.25
MF_HALO_BINS = (10.0, 12.0, 14.0, 17.0)
MF_HALO_COLOURS = ('firebrick', 'green', 'slateblue')
MF_HALO_LABELS = (r'$10^{10} < M_{\rm vir} < 10^{12}\,{\rm M}_\odot$',
                  r'$10^{12} < M_{\rm vir} < 10^{14}\,{\rm M}_\odot$',
                  r'$M_{\rm vir} > 10^{14}\,{\rm M}_\odot$')
MF_TARGET_Z = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

# Brough et al. (2024): observed - simulated ICL fraction, centre and band edges
SB_DELTA, SB_EDGES = -0.09, (-0.13, -0.05)


def kinematic_to_observed(f):
    """Brough+24: observed ICL fraction from the kinematically defined one."""
    return f * (0.36 - 0.23 * f)


# Observed ICL fractions (fractions of all cluster stars), digitised.
ICL_OBS = (
    dict(label='Spavone+20', scale='cluster', z=(0,), f=(0.3408,)),
    dict(label='Kluge+21', scale='cluster', z=(0.03,), f=(0.1792,)),
    dict(label='Zibetti+05', scale='cluster', z=(0.243,), f=(0.1085,)),
    dict(label='Feldmeier+04', scale='cluster', z=(0.162, 0.162, 0.162, 0.185),
         f=(0.1521, 0.1215, 0.1026, 0.0731)),
    dict(label='Burke+15', scale='cluster',
         z=(0.403, 0.387, 0.397, 0.339, 0.344, 0.342, 0.291, 0.225, 0.218, 0.213, 0.195, 0.177),
         f=(0.0259, 0.0271, 0.033, 0.0554, 0.0601, 0.0719, 0.1297, 0.125, 0.1627, 0.1804,
            0.1686, 0.2311)),
    dict(label='Furnell+21', scale='cluster',
         z=(0.144, 0.127, 0.122, 0.081, 0.225, 0.215, 0.256, 0.306, 0.261, 0.294, 0.322, 0.342,
            0.372, 0.337, 0.377, 0.329, 0.496, 0.425, 0.109),
         f=(0.3856, 0.3066, 0.3101, 0.2889, 0.2653, 0.2358, 0.2854, 0.2972, 0.3255, 0.2748,
            0.2759, 0.2665, 0.1981, 0.1887, 0.1545, 0.1533, 0.1132, 0.0967, 0.316)),
    dict(label='Montes & Trujillo 18', scale='cluster',
         z=(0.301, 0.39, 0.342, 0.537, 0.537, 0.37, 0.043),
         f=(0.0767, 0.0861, 0.1309, 0.066, 0.0578, 0.0483, 0.1085)),
    dict(label='Presotto+14', scale='cluster', z=(0.435, 0.433), f=(0.1226, 0.0554)),
    dict(label='Ragusa+23', scale='cluster', z=(0.05,), f=(0.35,)),
    dict(label='Burke+12', scale='cluster', z=(0.947, 0.83, 0.795, 0.808, 1.223),
         f=(0.0142, 0.0259, 0.0377, 0.0153, 0.0236)),
    dict(label='Ko & Jee 18', scale='cluster', z=(1.238,), f=(0.0991,)),
    dict(label='XLSSC 122 (JWST)', scale='cluster', z=(1.98,), f=(0.17,)),
    dict(label='Ragusa+23', scale='group', z=(0.05,) * 16,
         f=(0.16, 0.05, 0.05, 0.17, 0.05, 0.27, 0.34, 0.17, 0.08, 0.35, 0.18, 0.07, 0.2, 0.22,
            0.28, 0.3)),
    dict(label='Ahad+25', scale='group', z=(0.12, 0.12, 0.12, 0.18, 0.18, 0.18, 0.24, 0.24, 0.24),
         f=(0.16, 0.1, 0.04, 0.15, 0.12, 0.08, 0.13, 0.15, 0.05)),
)
OBS_MARKERS = ('o', 's', '^', 'v', 'D', 'P', 'X', '<', '>', 'h', '*', 'p')

# BCG growth along the main progenitor, as published (Chabrier IMF).
#   Lidman+12 (MNRAS 427, 550): x1.8 +/- 0.3 from z = 0.9 to 0.2; matched z = 0
#     clusters of median M200c = 0.84e15 Msun (window +/- 0.15 dex is ours).
#   Lin+13 (ApJ 771, 61): x2.3 from z = 1.5 to 0.5 for z = 0 M200c = 2.5-4.5e14.
# Observed masses are M200c; converted to Mvir with NFW c200c = 5 (Lidman's).
BCG_OBS = (
    dict(label='Lidman+12', z_hi=0.9, z_lo=0.2, factor=1.8, err=0.3,
         m200c=(0.84e15 / 10 ** 0.15, 0.84e15 * 10 ** 0.15)),
    dict(label='Lin+13', z_hi=1.5, z_lo=0.5, factor=2.3, err=None, m200c=(2.5e14, 4.5e14)),
)
BCG_C200C = 5.0
BCG_MIN = 5                           # clusters needed in a window


# ========================== READING ==========================

def model_files(directory):
    return sorted(f for f in glob.glob(os.path.join(directory, 'model_*.hdf5'))
                  if os.path.basename(f) != 'model.hdf5')


def read_header(directory):
    files = model_files(directory)
    if not files:
        return None
    with h5.File(files[0], 'r') as f:
        sim, rt = f['Header/Simulation'].attrs, f['Header/Runtime'].attrs
        h = float(sim['hubble_h'])
        hdr = dict(files=files, hubble_h=h, box=float(sim['box_size']),
                   omega_m=float(sim['omega_matter']),
                   conv=float(rt['UnitMass_in_g']) / MSUN_G / h,
                   redshifts=np.array(f['Header/snapshot_redshifts'][:]),
                   snaps=sorted(int(s) for s in f['Header/output_snapshots'][:]),
                   beta=float(rt.get('MergerTimeFactor', np.nan)))
    fvp = 0.0
    for fp in files:
        with h5.File(fp, 'r') as f:
            fvp += float(f['Header/Runtime'].attrs['frac_volume_processed'])
    hdr['volume'] = (hdr['box'] / hdr['hubble_h']) ** 3 * fvp          # Mpc^3
    return hdr


def _read(files, snap, fields):
    out = {k: [] for k in fields}
    for fp in files:
        with h5.File(fp, 'r') as f:
            g = f.get(f'Snap_{snap}')
            if g is None or g['StellarMass'].shape[0] == 0:
                continue
            for k in fields:
                out[k].append(g[k][:])
    return {k: np.concatenate(v) if v else np.array([]) for k, v in out.items()}


def _pct(x, n_min):
    x = x[np.isfinite(x)]
    return np.percentile(x, (16, 50, 84)) if x.size >= n_min else np.full(3, np.nan)


def _binned_medians(x, f, edges, n_min, shifts):
    """Median of f in bins of x, for f itself and for clip(f + shift, 0, 1) for
    each shift.  One sort serves every variant, as f -> clip(f + shift) keeps the
    order; the median is the mean of the two middle values (as np.median)."""
    nb = len(edges) - 1
    k = np.searchsorted(edges, x, side='right') - 1
    ok = (k >= 0) & (k < nb) & np.isfinite(f)
    k, v = k[ok], f[ok]
    o = np.lexsort((v, k))
    k, v = k[o], v[o]
    n = np.bincount(k, minlength=nb)
    start = np.concatenate(([0], np.cumsum(n)[:-1]))
    g = n >= n_min
    lo, hi = start[g] + (n[g] - 1) // 2, start[g] + n[g] // 2
    out = np.full((1 + len(shifts), nb), np.nan)
    for i, e in enumerate((0.0,) + tuple(shifts)):
        out[i, g] = 0.5 * (np.clip(v[lo] + e, 0, 1) + np.clip(v[hi] + e, 0, 1))
    return out


def _lookup(gid, mass, ids):
    """mass of the galaxies with GalaxyIndex *ids* (0 where absent)."""
    m = np.zeros(ids.size)
    if gid.size and ids.size:
        o = np.argsort(gid)
        pos = np.clip(np.searchsorted(gid[o], ids), 0, gid.size - 1)
        hit = gid[o][pos] == ids
        m[hit] = mass[o][pos[hit]]
    return m


def reduce_snapshot(args):
    """Everything the figures need from one snapshot of one run.  With *ids*
    (the z = 0 clusters' BCGs), also their main-progenitor masses here."""
    files, snap, conv, ids = args
    t0 = time.time()
    d = _read(files, snap, ('StellarMass', 'IntraClusterStars', 'Mvir', 'Type',
                            'CentralGalaxyIndex', 'GalaxyIndex'))
    r = dict(snap=snap, ngal=int(d['StellarMass'].size))
    if d['StellarMass'].size == 0:
        r['prog'] = np.zeros(0 if ids is None else ids.size)
        return r
    if ids is not None:
        r['prog'] = _lookup(d['GalaxyIndex'], d['StellarMass'] * conv, ids)
    _, idx = np.unique(d['CentralGalaxyIndex'], return_inverse=True)
    n = idx.max() + 1
    mstar = np.bincount(idx, weights=d['StellarMass'], minlength=n) * conv
    ics = np.bincount(idx, weights=d['IntraClusterStars'], minlength=n) * conv
    cen = d['Type'] == 0
    r['n_cen'], r['n_sat'] = int(cen.sum()), int((d['Type'] == 1).sum())
    mvir = np.full(n, np.nan)
    mvir[idx[cen]] = d['Mvir'][cen] * conv
    bcg = np.full(n, np.nan)
    bcg[idx[cen]] = d['StellarMass'][cen] * conv
    bcg_id = np.full(n, -1, dtype=np.int64)
    bcg_id[idx[cen]] = d['GalaxyIndex'][cen]
    del d, idx, cen

    ok = np.isfinite(mvir) & (mstar + ics > 0)
    mvir, mstar, ics, bcg, bcg_id = mvir[ok], mstar[ok], ics[ok], bcg[ok], bcg_id[ok]
    lmv = np.log10(mvir)

    r['rho_ics'] = ics.sum()
    r['rho_star'] = mstar.sum()
    # ICS mass function counts per host-mass bin (+ all haloes)
    has = ics > 0
    lic, lmh = np.log10(ics[has]), lmv[has]
    r['mf'] = np.array([np.histogram(lic[(lmh >= a) & (lmh < b)], MF_EDGES)[0]
                        for a, b in zip(MF_HALO_BINS[:-1], MF_HALO_BINS[1:])]
                       + [np.histogram(lic, MF_EDGES)[0]])
    # everything below uses only haloes on the f_ICS mass axis
    big = lmv >= MVIR_BINS[0]
    mvir, mstar, ics, bcg, bcg_id, lmv = (x[big] for x in (mvir, mstar, ics, bcg, bcg_id, lmv))
    f = ics / (mstar + ics)
    # f_ICS against halo mass: median raw and through each edge of the Brough cut
    r['fm'] = _binned_medians(lmv, f, MVIR_BINS, MIN_COUNT, SB_EDGES)
    # f_ICS of groups and clusters (16/50/84), raw and through each cut edge
    cl, gr = mvir >= CLUSTER_LO, (mvir >= GROUP_LO) & (mvir < GROUP_HI)
    for key, sel, nmin in (('cl', cl, MIN_CLUSTERS), ('gr', gr, MIN_COUNT)):
        fs = f[sel]
        r['f_' + key] = np.array([_pct(x, nmin) for x in
                                  (fs, *[np.clip(fs + e, 0, 1) for e in SB_EDGES])])
        r['n_' + key] = int(sel.sum())
        r['fraw_' + key] = fs.astype(np.float32)               # per halo, for the report
        r['mvir_' + key] = mvir[sel].astype(np.float32)
        r['bcgshare_' + key] = (bcg[sel] / (mstar[sel] + ics[sel])).astype(np.float32)
    # clusters' BCGs, for the main-progenitor growth (used at z = 0)
    r['cl_bcg_id'], r['cl_mvir'], r['cl_bcg'] = bcg_id[cl], mvir[cl], bcg[cl]
    r['seconds'] = time.time() - t0
    return r


def _progenitors(files, snaps, conv, ids, pool):
    """Main-progenitor masses of *ids* at every snapshot (a second read; only
    needed when z = 0 has to fall back to the previous output)."""
    def one(s):
        d = _read(files, s, ('GalaxyIndex', 'StellarMass'))
        return s, _lookup(d['GalaxyIndex'], d['StellarMass'] * conv, ids)
    return dict(map(one, snaps))


# Redshifts the figures use: the ICS mass function panels, the BCG growth
# endpoints and the cluster f_ICS(z) line.  A run that wrote more snapshots is
# read only at the outputs nearest these.
NEEDED_Z = (0.0, 0.2, 0.5, 0.9, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)


def needed_snaps(hdr):
    """The output snapshots nearest NEEDED_Z, plus the output before z = 0 (for
    the fix_flybys check), latest first."""
    out = np.array(sorted(hdr['snaps']))
    zs = hdr['redshifts'][out]
    keep = {int(out[np.argmin(np.abs(zs - z))]) for z in NEEDED_Z}
    if out.size > 1:
        keep.add(int(out[-2]))
    return sorted(keep, reverse=True)


def reduce_run(name, directory, pool):
    hdr = read_header(directory)
    if hdr is None:
        print(f'  missing: {name} ({directory}) -- skipped')
        return None
    files, conv = hdr['files'], hdr['conv']
    order = needed_snaps(hdr)
    t0 = time.time()
    print(f'  {name}: {len(files)} files x {len(order)} snapshots in {directory}')
    # z = 0 first: its clusters' BCG ids are looked up in every other snapshot
    # during the same read
    z0 = order[0]
    r0 = reduce_snapshot((files, z0, conv, None))
    r0['prog'] = r0['cl_bcg']
    print(f'    Snap_{z0:<3d} {r0["ngal"]:>12,d} galaxies  {r0.get("n_cl", 0):>6,d} clusters  '
          f'[{time.time() - t0:6.0f} s]')
    snaps = {z0: r0}
    ids = r0['cl_bcg_id']
    futs = [pool.submit(reduce_snapshot, (files, s, conv, ids)) for s in order[1:]]
    for i, fu in enumerate(as_completed(futs)):
        r = fu.result()
        snaps[r['snap']] = r
        print(f'    Snap_{r["snap"]:<3d} {r["ngal"]:>12,d} galaxies  '
              f'[{i + 2}/{len(order)}, {time.time() - t0:6.0f} s]')
    prog = {s: r['prog'] for s, r in snaps.items()}
    # A run made before fix_flybys was removed has one central per forest at the
    # last snapshot: far fewer centrals than the output before it.  Use the
    # previous output as z = 0 then.
    # The satellite fraction changes slowly between outputs; a jump at the last
    # one means the trees reassigned centrals there (fix_flybys, or the last-
    # snapshot FOF merge in some tree formats).  That snapshot is dropped.
    def sat_frac(r):
        return r.get('n_sat', 0) / max(r.get('n_cen', 1), 1)
    if len(order) > 1 and sat_frac(snaps[z0]) > 1.3 * sat_frac(snaps[order[1]]):
        prev = order[1]
        print(f'  WARNING {name}: satellites per central {sat_frac(snaps[z0]):.3f} at Snap_{z0} '
              f'against {sat_frac(snaps[prev]):.3f} at Snap_{prev}: the trees reassign '
              f'centrals at the last snapshot.  Snap_{z0} is DROPPED and Snap_{prev} '
              f'(z = {hdr["redshifts"][prev]:.2f}) is used as z = 0 -- add the snapshot '
              f'before the last to the run\'s output list.')
        del snaps[z0]
        z0 = prev
        prog = _progenitors(files, order[1:], conv, snaps[z0]['cl_bcg_id'], pool)
    print(f'  {name}: done, {snaps[z0]["n_cl"]} clusters at z = 0 ({time.time() - t0:.0f} s)')
    return dict(name=name, directory=directory, hdr={k: v for k, v in hdr.items() if k != 'files'},
                z0=z0, snaps=snaps, prog=prog)


def load_reductions(runs, refresh, workers):
    cache = {}
    if os.path.exists(REDUCTIONS):
        with open(REDUCTIONS, 'rb') as f:
            cache = pickle.load(f)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, (directory, *_rest) in runs.items():
            files = model_files(directory)
            stamp = max((os.path.getmtime(f) for f in files), default=None)
            c = cache.get(name)
            if (not refresh and c is not None and c.get('stamp') == stamp
                    and c['directory'] == directory):
                continue
            r = reduce_run(name, directory, pool)
            if r is None:
                cache.pop(name, None)
                continue
            r['stamp'] = stamp
            cache[name] = r
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(REDUCTIONS, 'wb') as f:
        pickle.dump(cache, f)
    return {k: v for k, v in cache.items() if k in runs}


# ========================== STYLE ==========================

def setup_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Palatino', 'TeX Gyre Pagella', 'P052', 'URW Palladio L',
                       'Palatino Linotype', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'text.usetex': False,
        'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 8,
        'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 5, 'ytick.major.size': 5,
        'xtick.minor.size': 3, 'ytick.minor.size': 3,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'axes.linewidth': 1.0, 'lines.linewidth': 2.0,
        'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.dpi': 200,
    })


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(os.path.join(OUT_DIR, name + ext))
    print(f'  saved {OUT_DIR}{name}{{{",".join(FORMATS)}}}')
    plt.close(fig)


def label(name):
    beta = RUNS[name][3]
    return name if name in MAIN else rf'SAGE26, $\beta_{{\rm clock}} = {beta:g}$'


def style(name, **kw):
    _, colour, ls, _ = RUNS[name]
    return dict(color=colour, ls=ls, lw=2.6 if name == 'SAGE26' else 2.0, **kw)


def main_and_strip(fig, spec):
    inner = spec.subgridspec(2, 1, height_ratios=(3, 1), hspace=0.0)
    ax = fig.add_subplot(inner[0])
    rax = fig.add_subplot(inner[1], sharex=ax)
    ax.tick_params(labelbottom=False)
    return ax, rax


def ratio(a, b):
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.asarray(a, float) / np.asarray(b, float)
    return np.where(np.isfinite(r) & (r > 0), r, np.nan)


def obs(scale):
    return [dict(o, z=np.asarray(o['z']), f=np.asarray(o['f'])) for o in ICL_OBS
            if o['scale'] == scale]


def redshift(R, snap):
    return R['hdr']['redshifts'][snap]


def snap_near(R, z):
    s = np.array(sorted(R['snaps']))
    return int(s[np.argmin(np.abs(R['hdr']['redshifts'][s] - z))])


# ========================== FIGURE 1: f_ICS ==========================

def _fics_vs_mass(ax, rax, data, names, ref):
    centres = 0.5 * (MVIR_BINS[:-1] + MVIR_BINS[1:])
    for name in names:
        R = data[name]
        fm = R['snaps'][R['z0']]['fm']
        st = style(name)
        g = np.isfinite(fm[1]) & np.isfinite(fm[2])
        ax.fill_between(centres[g], fm[1][g], fm[2][g], color=st['color'], alpha=0.25, lw=0,
                        label=label(name) + ', as observed')
        ax.plot(centres, fm[0], label=label(name), **st)
        if ref is not None:
            rfm = data[ref]['snaps'][data[ref]['z0']]['fm']
            rax.plot(centres, ratio(fm[0], rfm[0]), **st)
            lo, hi = ratio(fm[1], rfm[1]), ratio(fm[2], rfm[2])
            g = np.isfinite(lo) & np.isfinite(hi)
            rax.fill_between(centres[g], lo[g], hi[g], color=st['color'], alpha=0.25, lw=0)
    for lo, hi, scale, colour in ((13.0, 14.0, 'group', '#c7c7c7'),
                                  (14.0, 15.0, 'cluster', '#8c8c8c')):
        f = np.concatenate([o['f'] for o in obs(scale)])
        p16, p84 = np.percentile(f, (16, 84))
        ax.fill_between([lo, hi], p16, p84, facecolor=colour, edgecolor=colour, alpha=0.35,
                        lw=1.0, zorder=1, label=f'observed {scale}s, 16-84th')
    ax.set_ylabel(r'$f_{\rm ICS} = m_{\rm ICS}/(m_{\rm ICS} + m_{\star,\rm halo})$')
    ax.set_xlim(11.5, 15.0)
    ax.set_ylim(0.0, 0.85)
    rax.set_xlabel(r'$\log_{10}(M_{\rm vir}\ [{\rm M}_\odot])$')


def _strip_axis(rax, ref):
    rax.set_yscale('log')
    rax.axhline(1.0, color='0.6', lw=0.7, zorder=0)
    rax.set_ylim(0.1, 4.0)
    rax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4])
    rax.set_yticklabels(['0.1', '0.25', '0.5', '1', '2', '4'])
    rax.minorticks_off()
    rax.set_ylabel(f'/ {label(ref)}', fontsize=9)


def plot_1_fics(data):
    print('Figure 1: f_ICS')
    names = [n for n in MAIN if n in data]
    ref = REFERENCE if REFERENCE in data else None
    fig = plt.figure(figsize=(6.0, 10.0))
    gs = fig.add_gridspec(2, 1, hspace=0.18)
    ax, rax = main_and_strip(fig, gs[0])
    _fics_vs_mass(ax, rax, data, names, ref)
    z0 = data[names[0]]['z0']
    ax.text(0.97, 0.96, rf'$z = {redshift(data[names[0]], z0):.2f}$', transform=ax.transAxes,
            ha='right', va='top')
    ax.legend(loc='upper left', ncol=1)
    _strip_axis(rax, ref)

    # clusters against redshift
    bx, rbx = main_and_strip(fig, gs[1])
    curves = {}
    for name in names:
        R = data[name]
        ss = sorted(R['snaps'])
        z = np.array([redshift(R, s) for s in ss])
        F = np.array([R['snaps'][s]['f_cl'] for s in ss])       # (snap, variant, pct)
        curves[name] = (z, F)
        st = style(name)
        g = np.isfinite(F[:, 1, 1]) & np.isfinite(F[:, 2, 1])
        bx.fill_between(z[g], F[g, 1, 1], F[g, 2, 1], color=st['color'], alpha=0.25, lw=0,
                        label=label(name) + ', as observed')
        g = np.isfinite(F[:, 0, 1])
        bx.plot(z[g], F[g, 0, 1], label=label(name), **st)
    if ref is not None:
        zr, Fr = curves[ref]
        for name in names:
            z, F = curves[name]
            st = style(name)
            rbx.plot(z, ratio(F[:, 0, 1], Fr[:, 0, 1]), **st)
            lo, hi = ratio(F[:, 1, 1], Fr[:, 1, 1]), ratio(F[:, 2, 1], Fr[:, 2, 1])
            g = np.isfinite(lo) & np.isfinite(hi)
            rbx.fill_between(z[g], lo[g], hi[g], color=st['color'], alpha=0.25, lw=0)
    handles = []
    for i, o in enumerate(obs('cluster')):
        h, = bx.plot(o['z'], o['f'], OBS_MARKERS[i % len(OBS_MARKERS)], ms=5, mfc='none',
                     mec='0.25', mew=0.9, ls='none', zorder=5, label=o['label'])
        handles.append(h)
    model_h, model_l = bx.get_legend_handles_labels()
    keep = [(h, l) for h, l in zip(model_h, model_l) if h not in handles]
    leg = bx.legend([h for h, _ in keep], [l for _, l in keep], loc='upper left')
    bx.add_artist(leg)
    bx.legend(handles, [h.get_label() for h in handles], loc='upper right', ncol=2, fontsize=7)
    bx.set_ylabel(r'$f_{\rm ICS}$, $M_{\rm vir} > 10^{14}\,{\rm M}_\odot$')
    bx.set_xlim(0.0, 2.2)
    bx.set_ylim(0.0, 1.0)
    rbx.set_xlabel(r'$z$')
    _strip_axis(rbx, ref)
    save(fig, 'fig1_fICS')


# ========================== FIGURE 2: ICS MASS FUNCTION ==========================

def plot_2_ics_mf(data):
    print('Figure 2: ICS mass function')
    names = [n for n in MAIN if n in data]
    ref = REFERENCE if REFERENCE in data else None
    R0 = data[names[0]]
    snaps = []
    for zt in MF_TARGET_Z:
        s = snap_near(R0, zt)
        if s not in snaps:
            snaps.append(s)
    ncols, nrows = 2, (len(snaps) + 1) // 2
    fig = plt.figure(figsize=(9.0, 3.4 * nrows))
    gs = fig.add_gridspec(nrows, ncols, hspace=0.12, wspace=0.05)
    centres = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
    for i, snap in enumerate(snaps):
        ax, rax = main_and_strip(fig, gs[i // ncols, i % ncols])
        for name in names:
            R = data[name]
            phi = R['snaps'][snap]['mf'] / R['hdr']['volume'] / MF_BW
            if ref is not None:
                Rr = data[ref]
                phr = Rr['snaps'][snap]['mf'] / Rr['hdr']['volume'] / MF_BW
            for b, c in enumerate(MF_HALO_COLOURS):
                g = phi[b] > 0
                ax.plot(centres[g], phi[b][g], color=c, ls=RUNS[name][2],
                        lw=2.2 if name == 'SAGE26' else 1.6)
                if ref is not None and name != ref:
                    r = ratio(phi[b], phr[b])
                    rax.plot(centres, np.log10(r), color=c, ls=RUNS[name][2], lw=1.6)
        ax.set_yscale('log')
        ax.set_xlim(5.5, 12.5)
        ax.set_ylim(1e-6, 1e-1)
        ax.text(0.95, 0.93, rf'$z = {redshift(R0, snap):.2f}$', transform=ax.transAxes,
                ha='right', va='top')
        rax.axhline(0.0, color='0.6', lw=0.7, zorder=0)
        rax.set_ylim(-1.5, 1.5)
        if i % ncols == 0:
            ax.set_ylabel(r'$\phi\ [{\rm Mpc}^{-3}\,{\rm dex}^{-1}]$')
            rax.set_ylabel(rf'$\log_{{10}}(\phi/\phi_{{\rm {ref}}})$', fontsize=9)
        else:
            ax.tick_params(labelleft=False)
            rax.tick_params(labelleft=False)
        if i // ncols == nrows - 1:
            rax.set_xlabel(r'$\log_{10}(m_{\rm ICS}\ [{\rm M}_\odot])$')
        else:
            rax.tick_params(labelbottom=False)
    handles = [Line2D([], [], color=c, lw=2, label=l)
               for c, l in zip(MF_HALO_COLOURS, MF_HALO_LABELS)]
    handles += [Line2D([], [], color='0.3', lw=2, ls=RUNS[n][2], label=label(n)) for n in names]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.06 / nrows))
    fig.subplots_adjust(bottom=0.06 + 0.15 / nrows)
    save(fig, 'fig2_ics_mass_function')


# ========================== FIGURE 3: BCG GROWTH ==========================

def m200c_to_mvir():
    """Mvir / M200c at z = 0 for an NFW halo of concentration BCG_C200C."""
    from colossus.cosmology import cosmology
    from colossus.halo import mass_defs
    cosmology.setCosmology('planck15')
    mvir, _, _ = mass_defs.changeMassDefinition(1e14, BCG_C200C, 0.0, '200c', 'vir')
    return mvir / 1e14


def bcg_growth(R, o, conv, nboot=1000, seed=1):
    """Median BCG main-progenitor mass at z_lo over that at z_hi (ratio of medians,
    as the observations compare sample medians), its bootstrap 16-84th, N."""
    z0 = R['snaps'][R['z0']]
    s_hi, s_lo = snap_near(R, o['z_hi']), snap_near(R, o['z_lo'])
    a, b = R['prog'][s_lo], R['prog'][s_hi]
    lo, hi = o['m200c'][0] * conv, o['m200c'][1] * conv
    sel = (z0['cl_mvir'] >= lo) & (z0['cl_mvir'] < hi) & (a > 0) & (b > 0)
    n = int(sel.sum())
    zz = (redshift(R, s_hi), redshift(R, s_lo))
    if n < BCG_MIN:
        return np.nan, (np.nan, np.nan), n, zz
    a, b = a[sel], b[sel]
    idx = np.random.default_rng(seed).integers(0, n, size=(nboot, n))
    boot = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)
    return np.median(a) / np.median(b), tuple(np.percentile(boot, (16, 84))), n, zz


def plot_3_bcg_growth(data):
    print('Figure 3: BCG growth')
    names = [n for n in MAIN if n in data]
    conv = m200c_to_mvir()
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    off = np.linspace(-0.2, 0.2, len(names) + 1)
    for j, o in enumerate(BCG_OBS):
        ax.errorbar([j + off[0]], [o['factor']],
                    yerr=None if o['err'] is None else [[o['err']], [o['err']]],
                    fmt='o', color='0.3', ms=7, mec='white', capsize=0,
                    label='observed' if j == 0 else None)
        for k, name in enumerate(names):
            g, (g16, g84), n, _ = bcg_growth(data[name], o, conv)
            if np.isfinite(g):
                ax.errorbar([j + off[k + 1]], [g], yerr=[[g - g16], [g84 - g]], fmt='s',
                            color=RUNS[name][1], ms=6, mec='white', capsize=0,
                            label=label(name) if j == 0 else None)
            else:
                ax.text(j + off[k + 1], 1.05, f'N={n}', color=RUNS[name][1], ha='center',
                        fontsize=7, rotation=90, va='bottom')
    ax.axhline(1.0, color='0.6', lw=0.7)
    ax.set_xticks(range(len(BCG_OBS)))
    ax.set_xticklabels([f'{o["label"]}\n$z = {o["z_hi"]:g}\\rightarrow{o["z_lo"]:g}$'
                        for o in BCG_OBS])
    ax.minorticks_off()
    ax.set_xlim(-0.6, len(BCG_OBS) - 0.4)
    ax.set_ylim(0.8, 3.5)
    ax.set_ylabel(r'$m_{\star,\rm BCG}(z_{\rm low}) / m_{\star,\rm BCG}(z_{\rm high})$')
    ax.legend(loc='upper left')
    save(fig, 'fig3_bcg_growth')


# ========================== FIGURE 4: beta_clock (discussion) ==========================

def plot_4_beta_clock(data):
    print('Figure 4: f_ICS for beta_clock = 0.5, 1, 2 (SAGE26)')
    names = [n for n in BETA_RUNS if n in data] + ([REFERENCE] if REFERENCE in data else [])
    if len(names) < 2:
        print('  skipped: beta_clock runs missing')
        return
    fig = plt.figure(figsize=(6.0, 5.0))
    ax, rax = main_and_strip(fig, fig.add_gridspec(1, 1)[0])
    ref = 'SAGE26' if 'SAGE26' in data else None
    _fics_vs_mass(ax, rax, data, names, ref)
    ax.legend(loc='upper left', fontsize=7)
    _strip_axis(rax, ref)
    rax.set_ylabel(r'/ SAGE26 ($\beta_{\rm clock} = 2$)', fontsize=9)
    save(fig, 'fig4_fICS_beta_clock')


# ========================== NUMBERS FOR THE TEXT ==========================

def report(data):
    print('\n' + '=' * 78 + '\nNumbers for the text\n' + '=' * 78)
    ob = {s: np.median(np.concatenate([o['f'] for o in obs(s)])) for s in ('group', 'cluster')}
    print(f'observed median ICL fraction: groups {ob["group"]:.3f}, clusters {ob["cluster"]:.3f}')
    for name, R in data.items():
        z0 = R['snaps'][R['z0']]
        print(f'\n{label(name)}  (z = {redshift(R, R["z0"]):.3f}, beta_clock = '
              f'{RUNS[name][3]:g}, V = {R["hdr"]["volume"]:.3g} Mpc^3)')
        for key, word in (('cl', 'clusters'), ('gr', 'groups')):
            f = z0['fraw_' + key].astype(float)
            if f.size == 0:
                continue
            print(f'  {word:8s} N = {f.size:6d}  median f_ICS = {np.median(f):.3f} '
                  f'[{np.percentile(f, 16):.3f}-{np.percentile(f, 84):.3f}]  '
                  f'as observed {z0["f_" + key][1, 1]:.3f}-{z0["f_" + key][2, 1]:.3f}  '
                  f'kinematic conv. {np.median(kinematic_to_observed(f)):.3f}  '
                  f'BCG share {np.median(z0["bcgshare_" + key]):.3f}')
        ss = sorted(R['snaps'])
        rho = np.array([R['snaps'][s].get('rho_ics', np.nan) for s in ss]) / R['hdr']['volume']
        zs = np.array([redshift(R, s) for s in ss])
        print('  ICS density [Msun/Mpc^3] by z: ' +
              ', '.join(f'z={z:.2f}: {r:.3g}' for z, r in zip(zs, rho)))
        s1 = snap_near(R, 1.0)
        print(f'  ICS in place after z = {redshift(R, s1):.2f}: '
              f'{1 - R["snaps"][s1]["rho_ics"] / z0["rho_ics"]:.3f} of today\'s')
        print(f'  ICS / (ICS + galaxy stars), whole box at z = 0: '
              f'{z0["rho_ics"] / (z0["rho_ics"] + z0["rho_star"]):.3f}')
        # ICS mass where phi of 1e12-1e14 haloes falls below 1e-4 / Mpc^3 / dex
        centres = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
        phi = z0['mf'][1] / R['hdr']['volume'] / MF_BW
        above = centres[phi >= 1e-4]
        if above.size:
            print(f'  1e12-1e14 haloes: phi >= 1e-4 up to log m_ICS = {above.max():.2f}')
    if all(n in data for n in MAIN):
        conv = m200c_to_mvir()
        print(f'\nBCG growth (Mvir/M200c = {conv:.3f}, c200c = {BCG_C200C:g}):')
        for o in BCG_OBS:
            for name in MAIN:
                g, (g16, g84), n, (zh, zl) = bcg_growth(data[name], o, conv)
                print(f'  {o["label"]:10s} {name}: z {zh:.2f} -> {zl:.2f}  x{g:.2f} '
                      f'[{g16:.2f}-{g84:.2f}]  N = {n}  (observed x{o["factor"]:g})')


# ========================== DRIVER ==========================

FIGS = {1: plot_1_fics, 2: plot_2_ics_mf, 3: plot_3_bcg_growth, 4: plot_4_beta_clock}


def main():
    global OUT_DIR, REDUCTIONS
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--figs', type=int, nargs='+', default=sorted(FIGS))
    p.add_argument('--replot', action='store_true', help='draw from the saved reductions only')
    p.add_argument('--refresh', action='store_true', help='re-read every run')
    p.add_argument('--box', choices=('small', 'big'), default='small',
                   help='small = microUchuu runs in output/paper3/; big = miniUchuu runs')
    p.add_argument('--run', action='append', default=[], metavar='NAME=DIR',
                   help='override a run directory, e.g. SAGE26=/path/')
    p.add_argument('--out', default=OUT_DIR)
    p.add_argument('--workers', type=int, default=WORKERS)
    a = p.parse_args()
    if a.box == 'big':
        for k, v in BIG_DIRS.items():
            RUNS[k] = (v,) + RUNS[k][1:]
        if a.out == OUT_DIR:
            a.out = './output/miniUchuu/paper3/'
    OUT_DIR = os.path.join(a.out, '')
    REDUCTIONS = os.path.join(OUT_DIR, 'paper3_reductions.pkl')
    for item in a.run:
        k, v = item.split('=', 1)
        if k not in RUNS:
            sys.exit(f'unknown run {k}; choose from {list(RUNS)}')
        RUNS[k] = (v,) + RUNS[k][1:]

    if a.replot:
        with open(REDUCTIONS, 'rb') as f:
            data = pickle.load(f)
    else:
        data = load_reductions(RUNS, a.refresh, a.workers)
    if not data:
        sys.exit('No runs found.')
    setup_style()
    for n in a.figs:
        FIGS[n](data)
    report(data)


if __name__ == '__main__':
    main()
