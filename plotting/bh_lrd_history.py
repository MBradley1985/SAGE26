#!/usr/bin/env python3
"""
bh_lrd_history.py
=================
Growth histories (and futures) of LRD candidates, as one figure:

    log M_BH, log M_star, log f_BH, log M_vir  and  log lambda_Edd of recorded events  vs  z

Galaxies are selected at one snapshot (--select-z) with the same three disjoint samples as
panel g of bh_lrd_analysis_multiz.py (own-snapshot accretion column, Mdot >= --bhar-floor):

    full     super-Eddington, f_BH >= 3%      (Chen & Mo 2026)
    partial  super-Eddington, f_BH <  3%      (Chen & Mo 2026)
    subedd   sub-Eddington,   f_BH >= 3%      (test sample)
    control  galaxies in none of the above, matched to the selected galaxies in M_star

and followed by GalaxyIndex, which SAGE keeps along a galaxy's main progenitor branch:
backwards to when it first appears (solid, "history") and forwards while the galaxy itself
survives (dashed, "future"; a galaxy drops out once it merges into another). Lines are
medians, bands 16-84%, drawn only where at least --min-n galaxies contribute.

Works with any set of Snap_N groups in the output: with every snapshot written
(NumOutputs = -1) the tracks are continuous; with a handful of outputs they are sampled
at those redshifts only. Only the needed fields are read, one snapshot at a time.

lambda_Edd = Mdot / Mdot_Edd of the accretion event SAGE recorded in each snapshot (the
snapshot's own history column; Mdot_Edd is for the BH mass at that event), shown only for
galaxies that had an event there. The other panels use the catalogue values of each snapshot.

Usage
-----
    python3 plotting/bh_lrd_history.py -i './output/millennium/model_*.hdf5'
    python3 plotting/bh_lrd_history.py --select-z 6.2 --bh-mass-def post
"""

import argparse
import glob
import sys
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from bh_lrd_analysis import (
    read_sim_params, read_actual_redshifts, mask_ungrown_seeds,
    UNIT_TIME_IN_S, SEC_PER_YEAR, LRD_BHAR_DEFAULT, LRD_FBHM_THRESH, SEED_GROWTH_THRESHOLD,
)
from bh_lrd_analysis_multiz import lrd_samples, DEFAULT_MIN_HALO_LEN

plt.rcParams.update({
    'figure.autolayout': False, 'font.family': 'serif', 'font.size': 12, 'axes.linewidth': 1.2,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.frameon': False,
})

SAMPLES = [  # key, label, colour
    ('full',    r'Full LRD (super-Edd, $f_{\rm BH}\geq3\%$)',   '#C10020'),
    ('partial', r'Partial (super-Edd, $f_{\rm BH}<3\%$)',       '#00538A'),
    ('subedd',  r'Partial test (sub-Edd, $f_{\rm BH}\geq3\%$)', '#E08E00'),
    ('control', r'$M_\star$-matched control',                   '#7F7F7F'),
]
PANELS = [  # key, y label, y range
    ('mbh',  r'$\log M_{\rm BH}\ [M_\odot]$',                 (4.0, 10.0)),
    ('ms',   r'$\log M_\star\ [M_\odot]$',                     (6.0, 12.0)),
    ('fbh',  r'$\log f_{\rm BH}$',                             (-4.5, 0.0)),
    ('mvir', r'$\log M_{\rm vir}\ [M_\odot]$',                 (9.5, 13.5)),
    ('lam',  r'$\log \lambda_{\rm Edd}$ (recorded events)',    (-5.0, 3.0)),
]
Z_TICKS = [0, 1, 2, 3, 4, 6, 8, 10, 15]
SCALAR_FIELDS = ['GalaxyIndex', 'StellarMass', 'BlackHoleMass', 'Mvir', 'Len', 'BHSeedMass']
HISTORY_FIELDS = ['BHMaxaccretionRate', 'BHEddingtonRateLimit', 'BHMassatAccretion']


def catalogue_snaps(files):
    with h5py.File(files[0], 'r') as hf:
        return sorted(int(k.split('_')[1]) for k in hf if k.startswith('Snap_'))


def read_snapshot(files, s):
    """Needed fields of Snap_<s> over all files; history arrays sliced at their own column s."""
    out = {k: [] for k in SCALAR_FIELDS + HISTORY_FIELDS}
    for f in files:
        with h5py.File(f, 'r') as hf:
            g = hf.get(f'Snap_{s}')
            if g is None or 'GalaxyIndex' not in g or g['GalaxyIndex'].shape[0] == 0:
                continue
            for k in SCALAR_FIELDS:
                out[k].append(g[k][()] if k in g else np.zeros(g['GalaxyIndex'].shape[0]))
            for k in HISTORY_FIELDS:
                out[k].append(g[k][:, s] if g[k].ndim == 2 else g[k][()])
    return {k: (np.concatenate(v) if v else np.array([])) for k, v in out.items()}


def physical(d, h_h, bh_mass_def):
    """Physical-unit arrays; M_BH for the LRD selection depends on bh_mass_def (see panel g)."""
    mc = 1e10 / h_h
    rc = mc / (UNIT_TIME_IN_S / SEC_PER_YEAR)
    p = {'ms': d['StellarMass'] * mc, 'mbh': d['BlackHoleMass'] * mc, 'mvir': d['Mvir'] * mc,
         'mdot': d['BHMaxaccretionRate'] * rc, 'medd': d['BHEddingtonRateLimit'] * rc,
         'pre': d['BHMassatAccretion'] * mc, 'seed': d['BHSeedMass'] * mc, 'len': d['Len']}
    if bh_mass_def == 'post':
        with np.errstate(invalid='ignore', divide='ignore'):
            p['medd_sel'] = p['medd'] * p['mbh'] / np.where(p['pre'] > 0, p['pre'], np.nan)
        p['bh_sel'] = p['mbh']
    else:
        p['medd_sel'] = p['medd']; p['bh_sel'] = p['pre']
    return p


def select(p, bhar_floor, min_len, mask_seeds, rng):
    ok = (p['ms'] > 0) & (p['mdot'] > 0) & (p['bh_sel'] > 0) & (p['len'] >= min_len)
    if mask_seeds:
        ok &= mask_ungrown_seeds(p['bh_sel'], p['seed'])
    idx = np.where(ok)[0]
    smp = lrd_samples(p['bh_sel'][idx], p['mdot'][idx], p['medd_sel'][idx], p['ms'][idx], bhar_floor)
    sel = {k: idx[m] for k, m in smp.items()}
    # M_star-matched control: one galaxy per selected galaxy from the same 0.1-dex M_star bin
    chosen = np.concatenate(list(sel.values()))
    pool = np.setdiff1d(np.where((p['ms'] > 0) & (p['len'] >= min_len))[0], chosen)
    b_pool = np.round(np.log10(p['ms'][pool]) / 0.1).astype(int)
    ctrl = []
    for b in np.round(np.log10(p['ms'][chosen]) / 0.1).astype(int):
        cand = pool[b_pool == b]
        if len(cand):
            ctrl.append(rng.choice(cand))
    sel['control'] = np.unique(np.array(ctrl, dtype=int))
    return sel


def build_tracks(files, snaps, h_h, ids_by_sample):
    """Per-sample [N, n_snap] arrays of each panel quantity, NaN where the galaxy is absent."""
    all_ids = np.unique(np.concatenate(list(ids_by_sample.values())))
    T = {k: {q: np.full((len(v), len(snaps)), np.nan) for q, _, _ in PANELS} for k, v in ids_by_sample.items()}
    for j, s in enumerate(snaps):
        d = read_snapshot(files, s)
        if len(d['GalaxyIndex']) == 0:
            continue
        keep = np.isin(d['GalaxyIndex'], all_ids)
        d = {k: v[keep] for k, v in d.items()}
        p = physical(d, h_h, 'post')
        order = np.argsort(d['GalaxyIndex']); gid = d['GalaxyIndex'][order]
        with np.errstate(invalid='ignore', divide='ignore'):
            q = {'mbh': np.log10(p['mbh']), 'ms': np.log10(p['ms']), 'fbh': np.log10(p['mbh'] / p['ms']),
                 'mvir': np.log10(p['mvir']),
                 'lam': np.where((p['mdot'] > 0) & (p['medd'] > 0), np.log10(p['mdot'] / p['medd']), np.nan)}
        for k, ids in ids_by_sample.items():
            if len(gid) == 0:
                continue
            pos = np.clip(np.searchsorted(gid, ids), 0, len(gid) - 1)
            hit = gid[pos] == ids
            rows = order[pos]
            for name in q:
                T[k][name][hit, j] = q[name][rows[hit]]
    return T


def xz(z):
    return np.log10(1.0 + np.asarray(z, dtype=float))


def draw(ax, x, Y, color, x_sel, min_n):
    n = np.sum(np.isfinite(Y), axis=0)
    good = n >= min_n
    if not good.any():
        return
    with np.errstate(all='ignore'):
        Yg = np.where(good[None, :], Y, np.nan)
        lo, med, hi = (np.nanpercentile(Yg, q, axis=0) for q in (16, 50, 84))
    for part, ls, alpha, lw in ((x >= x_sel - 1e-9, '-', 0.18, 2.0), (x <= x_sel + 1e-9, '--', 0.08, 1.6)):
        m = good & part
        ax.fill_between(x[m], lo[m], hi[m], color=color, alpha=alpha, lw=0)
        ax.plot(x[m], med[m], color=color, ls=ls, lw=lw)


def main():
    p = argparse.ArgumentParser(description='Growth histories/futures of LRD candidates (one figure).')
    p.add_argument('-i', '--input-pattern', default='./output/millennium/model_*.hdf5')
    p.add_argument('--select-z', type=float, default=6.0,
                   help='Select at the catalogue snapshot nearest this redshift (default 6.0).')
    p.add_argument('--bh-mass-def', choices=['pre', 'post'], default='pre',
                   help="M_BH used for the LRD selection: 'pre' = BHMassatAccretion (as panels a-c and "
                        "the solid lines of panel g), 'post' = BlackHoleMass at the end of the snapshot.")
    p.add_argument('--bhar-floor', type=float, default=LRD_BHAR_DEFAULT,
                   help=f'Mdot floor in M_sun/yr (default {LRD_BHAR_DEFAULT}).')
    p.add_argument('--min-halo-len', type=int, default=DEFAULT_MIN_HALO_LEN,
                   help=f'Minimum halo particle count at selection (default {DEFAULT_MIN_HALO_LEN}).')
    p.add_argument('--no-mask-seeds', action='store_true',
                   help=f'Keep events of BHs still within {SEED_GROWTH_THRESHOLD * 100:g}%% of their seed mass.')
    p.add_argument('--min-n', type=int, default=10,
                   help='Draw a median/band only where at least this many galaxies contribute (default 10).')
    p.add_argument('--seed', type=int, default=1, help='Random seed for the control sample.')
    p.add_argument('--outdir', default=None, help='Output directory (default: <input dir>/plots).')
    a = p.parse_args()

    files = sorted(glob.glob(a.input_pattern))
    if not files:
        print(f'ERROR: no files matched "{a.input_pattern}"'); sys.exit(1)
    h_h = read_sim_params(files[0]); zs = read_actual_redshifts(files[0])
    snaps = catalogue_snaps(files)
    c = min(snaps, key=lambda s: abs(zs[s] - a.select_z)); z_sel = float(zs[c])
    print(f'Files: {len(files)}   catalogue snapshots: {len(snaps)}   selection: snapshot {c} (z = {z_sel:.2f})')

    dc = read_snapshot(files, c)
    pc = physical(dc, h_h, a.bh_mass_def)
    gid_c = dc['GalaxyIndex']
    sel = select(pc, a.bhar_floor, a.min_halo_len, not a.no_mask_seeds, np.random.default_rng(a.seed))
    ids = {k: gid_c[v] for k, v in sel.items() if len(v)}
    for k, _, _ in SAMPLES:
        print(f'  {k:8s} N = {len(sel.get(k, []))}')

    T = build_tracks(files, snaps, h_h, ids)
    x = xz(zs[snaps]); x_sel = xz(z_sel)

    # 3 x 2 grid of identical panels (shared z-axis per column); bottom-right cell holds the legend
    fig = plt.figure(figsize=(10, 10.5))
    gs = fig.add_gridspec(3, 2, hspace=0.0, wspace=0.0, left=0.09, right=0.91, top=0.98, bottom=0.07)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 0])]
    leg_ax = fig.add_subplot(gs[2, 1]); leg_ax.axis('off')
    for ax, (key, ylab, ylim) in zip(axes, PANELS):
        for k, _, col in SAMPLES:
            if k in T:
                draw(ax, x, T[k][key], col, x_sel, a.min_n)
        ax.axvline(x_sel, color='k', lw=0.8, ls=':')
        if key == 'fbh':
            ax.axhline(np.log10(LRD_FBHM_THRESH), color='k', lw=0.8, ls='-.')
        if key == 'lam':
            ax.axhline(0.0, color='k', lw=0.8, ls='-.')
        ax.set_xlim(xz(15), xz(0)); ax.set_ylim(*ylim)
        ax.set_xticks(xz(Z_TICKS)); ax.set_xticklabels([str(t) for t in Z_TICKS])
        ax.minorticks_on(); ax.tick_params(axis='x', which='minor', bottom=False, top=False)
        ax.set_ylabel(ylab)
    # shared-edge tidy-up: right column labels on the right, inner x labels hidden
    for ax in (axes[1], axes[3]):
        ax.yaxis.tick_right(); ax.yaxis.set_label_position('right'); ax.tick_params(axis='y', which='both', left=True)
    for ax in axes[:3]:      # inner panels: no x tick labels
        ax.tick_params(labelbottom=False)
    for ax in (axes[3], axes[4]):   # bottom of each column
        ax.set_xlabel('$z$')
    axes[3].set_xticklabels([str(t) for t in Z_TICKS[:-1]] + [''])   # z=15 would sit on the shared edge
    for ax in axes:          # drop y tick labels sitting on a shared edge
        yt = ax.get_yticks(); ax.set_yticks(yt[(yt > ax.get_ylim()[0] + 1e-6) & (yt < ax.get_ylim()[1] - 1e-6)])

    handles = [Line2D([0], [0], color=col, lw=2, label=f'{lab} (N={len(sel.get(k, []))})')
               for k, lab, col in SAMPLES if k in T]
    handles += [Line2D([0], [0], color='k', lw=2, label='history'),
                Line2D([0], [0], color='k', lw=1.6, ls='--', label='future (galaxy itself)')]
    leg_ax.legend(handles=handles, loc='center', ncol=1, fontsize=10)

    outdir = Path(a.outdir) if a.outdir else Path(files[0]).parent / 'plots'
    outdir.mkdir(exist_ok=True, parents=True)
    out = outdir / f'lrd_history_tracks_snap{c:02d}.png'
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f'✓  Saved  →  {out}')


if __name__ == '__main__':
    main()
