#!/usr/bin/env python
"""
paper3_plots.py -- Paper III (the intracluster stars, SAGE16 vs SAGE26): the
paper's figures and the numbers the text quotes.

Figures:
  1  f_ICS against halo mass at z = 0 (top) and for clusters against z (bottom),
     SAGE16 and SAGE26 (median, 16-84th shaded) against the observed ICL fractions
  2  The ICS mass function at eight redshifts, split by host halo mass
  3  (discussion) What an observer would measure: for each observed system, the
     model analogues' f_ICS minus the observed fraction, as the model gives it,
     with the Brough+24 offset and with their kinematic conversion; and f_ICS
     against the BCG + ICS fraction (the definitions)

Definitions:
  * f_ICS = m_ICS / (m_ICS + m*,halo), where m*,halo is the stellar mass of
    every galaxy in the FOF halo (central + satellites) and m_ICS is summed over
    the halo.  Haloes are grouped by CentralGalaxyIndex.
  * groups: 1e13 <= Mvir < 1e14 Msun; clusters: Mvir >= 1e14 Msun.
  * Brough+24 offset: f_ICS + delta, delta = -0.09 (band -0.13 to -0.05),
    floored at 0 -- the mean observed-minus-simulated ICL fraction (their sec.
    4.3, Table 3) for 1e14-1e14.5 Msun clusters at z ~ 0.  Treating the
    radius-less model ICS as their ICL is our assumption.
  * Brough+24 kinematic conversion: f_obs = f (0.36 - 0.23 f).
  * BCG + ICS fraction: m_ICS / (m_ICS + m*,BCG), the BCG being the central.
  * BCG main progenitor: the galaxy with the z = 0 central's GalaxyIndex, which
    SAGE keeps along the main branch; tracked for z = 0 haloes above BCG_TRACK_LO.
    Its ICS is the galaxy's own IntraClusterStars.
  * Model analogues of an observed system: haloes at the output nearest its
    redshift within CAT_TOL dex of its mass converted to Mvir (the N nearest
    for a stack of N, all in the range for a sample), narrowed to those whose
    BCG mass matches where the paper gives one.

The reductions are the same as plotting/paper3_plots_explore.py (the
exploratory copies, kept out of git), so either script reads the other's pickle.

Usage (from anywhere; paths are relative to the SAGE26 root):
    python plotting/paper3_plots.py                 # microUchuu runs in output/paper3/
    python plotting/paper3_plots.py --box big       # miniUchuu runs: output/miniUchuu{,_vanilla}/
    python plotting/paper3_plots.py --figs 1 3      # only some figures
    python plotting/paper3_plots.py --replot        # redraw from the saved reductions
    python plotting/paper3_plots.py --reductions /path/paper3_reductions.pkl --replot
    python plotting/paper3_plots.py --run SAGE26=/path/to/run/ --run SAGE16=/path/
    python plotting/paper3_plots.py --make-runs     # par files + SLURM array for all the runs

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

# name -> (directory, colour, line style, beta_clock).
RUNS = {
    'SAGE16':           ('./output/paper3/sage16/',         'purple',    '--', 2.0),
    'SAGE26':           ('./output/paper3/sage26/',         'steelblue', '-',  2.0),
    'SAGE26_beta1.0':   ('./output/paper3/sage26_beta1.0/', 'steelblue', '-.', 1.0),
    'SAGE26_beta0.5':   ('./output/paper3/sage26_beta0.5/', 'steelblue', ':',  0.5),
    'SAGE16_beta1.0':   ('./output/paper3/sage16_beta1.0/', 'purple',    '-.', 1.0),
    'SAGE16_beta0.5':   ('./output/paper3/sage16_beta0.5/', 'purple',    ':',  0.5),
    'SAGE26_noCGM':     ('./output/paper3/sage26_nocgm/',   'steelblue', (0, (1, 3)), 2.0),
    # SAGE16 and SAGE26 on the full (500 Mpc/h)^3 Millennium trees, the trees SAGE16 was
    # calibrated on: numbers in the report only (same array, same reductions)
    'SAGE16_Millennium': ('./output/paper3/sage16_millennium/', 'purple',    '--', 2.0),
    'SAGE26_Millennium': ('./output/paper3/sage26_millennium/', 'steelblue', '-',  2.0),
}
# --box big: the 400 Mpc/h miniUchuu runs (directory names on the supercomputer)
BIG_DIRS = {k: f'./output/paper3_miniUchuu/{k}/' for k in RUNS}   # written by --make-runs
BETA_RUNS = ('SAGE26_beta1.0', 'SAGE26_beta0.5', 'SAGE16_beta1.0', 'SAGE16_beta0.5')   # beta_clock runs: numbers in the report only
MAIN = ('SAGE16', 'SAGE26')          # figures 1-3
REFERENCE = 'SAGE16'                 # residual strips are run / SAGE16

OUT_DIR = './output/paper3/plots/'
REDUCTIONS = os.path.join(OUT_DIR, 'paper3_reductions.pkl')
FORMATS = ('.pdf', '.png')
WORKERS = 4

MSUN_G = 1.989e33
GROUP_LO, GROUP_HI, CLUSTER_LO = 1e13, 1e14, 1e14
MVIR_BINS = np.arange(11.0, 15.51, 0.25)
MIN_COUNT = 10                       # haloes needed in a mass bin
MIN_CLUSTERS = 3                     # clusters needed at a redshift
MF_EDGES = np.arange(4.5, 14.01, 0.25)        # the big box reaches m_ICS ~ 10^13.5
MF_BW = 0.25
SMF_EDGES = np.arange(8.0, 12.81, 0.1)          # galaxy stellar mass function (report only)
SMF_BW = 0.1
MF_HALO_BINS = (10.0, 12.0, 14.0, 17.0)
MF_HALO_COLOURS = ('#1a9850', '#c8102e', '#1f5fbf')   # green, red, blue
MF_HALO_LABELS = (r'$10^{10} < M_{\rm vir} < 10^{12}\,{\rm M}_\odot$',
                  r'$10^{12} < M_{\rm vir} < 10^{14}\,{\rm M}_\odot$',
                  r'$M_{\rm vir} > 10^{14}\,{\rm M}_\odot$')
MF_TARGET_Z = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
# per-halo copies of the figures: haloes kept per snapshot and 0.1 dex of Mvir
# (all of them in a bin with fewer)
HALO_PER_BIN = 10_000

# Brough et al. (2024): observed - simulated ICL fraction, centre and band edges
SB_DELTA, SB_EDGES = -0.09, (-0.13, -0.05)


def kinematic_to_observed(f):
    """Brough+24: observed ICL fraction from the kinematically defined one."""
    return f * (0.36 - 0.23 * f)

OBS_MARKERS = ('o', 's', '^', 'v', 'D', 'P', 'X', '<', '>', 'h', '*', 'p', 'd', (4, 1, 0),
               '1', (6, 2, 0), '+')

# Per-object ICL fractions with each object's own halo mass, from the papers'
# tables (not digitised), for the model-matched copies of figures 1 and 4.
# f = ICL / (all stars in the system), as f_ICS.  Masses in Msun (h = 0.7
# applied where a paper quotes Msun/h); mdef: 'vir', '200c', '500c', '200m'.
# An entry with n = N is a stack of N systems (the model picks the N haloes
# nearest in mass); an entry with mrange is a sample spanning that mass range.
#   Spavone+20 (A&A 639 A14, sec. 4): Fornax, L_ICL/L_tot within R_vir; M_vir
#     from Drinkwater+01 (sec. 1).
#   Ragusa+23 (A&A 670 L20, Table 1): g band, L_ICL/L_tot; M_vir from the
#     literature (Table 1 notes); z from D with H0 = 73.
#   Kluge+21 (ApJS 252 27, Table 1): double-Sersic ICL / cluster, 18 +/- 17%
#     (mean of 49 BCGs); median z = 0.062 (Kluge+20 Table 1); virial-theorem
#     masses log M = 14.75 +/- 0.25 (sec. 2).
#   Ahad+25 (A&A 702 A271, Table 1): IGL / total group light, mid-point of the
#     p0 range; stacks of GAMA groups, mean log M200 from luminosity via
#     Viola+15 eq. 37 (200 x mean density); ~1/3 of 323, 393, 296 groups each.
#   Burke+15 (MNRAS 448 2, Tables 1, 5): light below mu_B = 25, / total; the
#     Table 1 masses are Merten+14 M_vir in 1e15 Msun/h (A1423: Dahle 06,
#     MACS0416: Zitrin+13, taken the same way).
#   Furnell+21 (MNRAS 502 2419, Tables 2, 4): mu_B > 25 within R500, / total;
#     M500c from T_X (Arnaud+05).
#   Burke+12 (MNRAS 425 2058, Tables 1, 3): mu_J > 22, / total within R500;
#     M200c from Stott+10.
#   Zibetti+05 (MNRAS 358 949, sec. 2.1, abstract): stack of 683 maxBCG clusters,
#     0.2 < z < 0.3, ICL / total within 500 kpc; mean M200m 7-8e13 (footnote 5).
#   Feldmeier+04 (ApJ 609 617, Table 5): V band, light below mu = 26.5 / all
#     detected light; M500c from MCXC (Piffaretti+11; A1234 has none, left out).
#   Presotto+14 (A&A 565 A126, sec. 4.3): MACS J1206, mu_V > 26.5 within R500;
#     dynamical M200c (sec. 3).
#   Montes & Trujillo 18 (MNRAS 474 917, Table 2): Frontier Fields, R < R500;
#     M500c from MCXC (Abell 370: PSZ2; MACS J0416 has neither, left out).
#   Ko & Jee 18 (ApJ 862 95, sec. 4.4): "> 10%" of the light within 110 kpc (a
#     lower limit, lower=True: drawn with an arrow); M500c from SZ (Brodwin+15 Table 3).
#   Joo+26 (ApJL 1002 L17; arXiv:2603.03427, sec. 3.2): XLSSC 122, mean of seven bands;
#     M200c = 2.6e14 from strong lensing (Finner+25, as quoted there).
#   Jimenez-Teja+18 (ApJ 857 79, Tables 1, 2) and de Oliveira+22 (arXiv:
#     2202.08289 = MNRAS 512 1916, Table 1; Abell 370, Abell S1063): CICLE, ICL / (ICL + members,
#     BCG a member) out to the ICL profile minimum; F814W (nearest rest V/r).
#     Mvir from Merten+15 (1e15 Msun/h) for CLASH clusters, else MCXC M500c,
#     else PSZ2 M500c (Abell 370).  MACSJ0416 has none: m = None.  The Bullet
#     cluster is left out (the paper names both subclusters as the one measured).
#   Jimenez-Teja+25 (A&A 694 A216, Table 2): Coma, r band, ICL / (ICL + members)
#     out to 1.59 Mpc; Mvir = 8.42e14 Msun/h, Okabe+14 Table 8 (weak lensing).
#   Ellien+25 (A&A 698 A45; arXiv:2504.01456, sec. 4.1): SMACS J0723 (JWST), ~28% within
#     400 kpc, flat F090W-F444W; M500c = 7.9e14 (Finner+23, sec. 2).
#   Joo & Jee 23 (Nature 613 37, Ext. Data Tables 1, 2): outer Sersic component /
#     (BCG + ICL + members) within 0.5 Mpc, the redder band (F140W or F160W).
#     Their weak-lensing masses have no stated definition or source and do not
#     match the published ones, so m = None: drawn against z only (all are
#     > 1e14 Msun by any of those masses), with no model analogues.
#     (Abell 85, Montes+21, is left out: 2-30% by band, method and radius.)
_H = 0.7
ICL_CAT = (
    [dict(paper='Spavone+20', name='Fornax', z=0.0, f=0.34, m=7e13, mdef='vir')]
    + [dict(paper='Ragusa+23', name=n, z=z, f=f, m=m * 1e13, mdef='vir') for n, z, f, m in (
        ('Antlia', 0.0097, 0.32, 26.3), ('HCG 86', 0.0200, 0.16, 0.85),
        ('NGC 596/584', 0.0066, 0.05, 1.55), ('NGC 1453', 0.0135, 0.05, 4.00),
        ('NGC 1553', 0.0042, 0.17, 5.89), ('NGC 3100', 0.0088, 0.05, 1.78),
        ('NGC 3258', 0.0100, 0.27, 1.17), ('NGC 3268', 0.0097, 0.34, 8.99),
        ('NGC 3379', 0.0025, 0.17, 1.26), ('NGC 3640', 0.0044, 0.08, 0.79),
        ('NGC 3923', 0.0056, 0.35, 2.69), ('NGC 4365', 0.0052, 0.18, 0.40),
        ('NGC 4636', 0.0049, 0.07, 3.02), ('NGC 4697', 0.0044, 0.20, 26.9),
        ('NGC 5044', 0.0078, 0.22, 6.31), ('NGC 5846', 0.0061, 0.28, 16.6),
        ('NGC 6868', 0.0100, 0.30, 2.69))]
    + [dict(paper='Kluge+21', name='49 BCGs', z=0.062, f=0.18, m=10 ** 14.75, mdef='vir',
            mrange=(10 ** 14.5, 10 ** 15.0), n=49)]
    + [dict(paper='Ahad+25', name=f'stack {i}', z=z, f=f, m=10 ** lm, mdef='200m', n=n)
       for i, (z, lm, f, n) in enumerate((
           (0.12, 12.79, 0.165, 108), (0.12, 13.11, 0.105, 108), (0.12, 13.53, 0.045, 108),
           (0.18, 13.03, 0.160, 131), (0.18, 13.40, 0.120, 131), (0.18, 13.85, 0.080, 131),
           (0.24, 13.38, 0.135, 99), (0.24, 13.71, 0.150, 99), (0.24, 13.94, 0.055, 99)))]
    + [dict(paper='Burke+15', name=n, z=z, f=f, m=m * 1e15 / _H, mdef='vir') for n, z, f, m in (
        ('Abell 383', 0.187, 0.2305, 1.04), ('Abell 209', 0.206, 0.1711, 1.17),
        ('Abell 1423', 0.213, 0.1797, 1.20), ('Abell 2261', 0.224, 0.1664, 1.76),
        ('RXJ2129', 0.234, 0.1289, 0.73), ('Abell 611', 0.288, 0.1302, 1.03),
        ('MS2137', 0.313, 0.0758, 1.26), ('RXJ1532', 0.345, 0.0744, 0.64),
        ('RXJ2248', 0.348, 0.0644, 1.40), ('MACSJ1115', 0.352, 0.0611, 1.13),
        ('MACSJ1720', 0.391, 0.0316, 0.88), ('MACSJ0416', 0.396, 0.0269, 2.50),
        ('MACSJ0429', 0.399, 0.0236, 0.96))]
    + [dict(paper='Furnell+21', name=n, z=z, f=f, m=m * 1e14, mdef='500c') for n, z, f, m in (
        ('J0224-0508', 0.084, 0.2896, 0.112), ('J1610+5406', 0.339, 0.1877, 0.457),
        ('J2331+0007', 0.224, 0.2628, 0.553), ('J2329-0048', 0.300, 0.2757, 1.611),
        ('J1611+5416', 0.337, 0.1540, 1.567), ('J0959+0255', 0.349, 0.2676, 1.836),
        ('J0959+0247', 0.501, 0.1148, 0.327), ('J1001+0225', 0.124, 0.3121, 0.424),
        ('J0957+0234', 0.373, 0.1567, 1.716), ('J0221-0545', 0.259, 0.2887, 0.595),
        ('J0221-0346', 0.432, 0.0972, 3.001), ('J0225-0414', 0.143, 0.3843, 0.602),
        ('J1000+0139', 0.221, 0.2385, 1.382), ('J0227-0432', 0.308, 0.2971, 1.438),
        ('J0225-0440', 0.264, 0.3276, 0.917), ('J0959+0140', 0.372, 0.1985, 0.734),
        ('J0224-0505', 0.324, 0.2762, 0.544), ('J0959+0146', 0.124, 0.3078, 0.339))]
    + [dict(paper='Burke+12', name=n, z=z, f=f, m=m * 1e14, mdef='200c') for n, z, f, m in (
        ('CL J0152', 0.83, 0.027, 4.5), ('XLSS J0223', 1.22, 0.025, 1.8),
        ('XLSS J0224', 0.81, 0.013, 2.3), ('RCS J0439', 0.95, 0.015, 0.5),
        ('MS 1054', 0.80, 0.038, 8.5), ('RDCS J1317', 0.81, 0.015, 2.7))]
    + [dict(paper='Zibetti+05', name='683 maxBCG', z=0.25, f=0.109, m=7.5e13, mdef='200m', n=683)]
    + [dict(paper='Feldmeier+04', name=n, z=z, f=f, m=m, mdef='500c') for n, z, f, m in (
        ('Abell 801', 0.1918, 0.069, 2.42e14), ('Abell 1553', 0.1652, 0.12, 4.34e14),
        ('Abell 1914', 0.1712, 0.15, 7.01e14))]
    + [dict(paper='Presotto+14', name='MACS J1206', z=0.44, f=0.125, m=1.41e15, mdef='200c')]
    + [dict(paper='Montes & Trujillo 18', name=n, z=z, f=f, m=m, mdef='500c') for n, z, f, m in (
        ('Abell 2744', 0.308, 0.077, 7.36e14), ('MACS J0717', 0.545, 0.057, 1.296e15),
        ('MACS J1149', 0.543, 0.066, 9.34e14), ('Abell S1063', 0.348, 0.131, 1.183e15),
        ('Abell 370', 0.375, 0.048, 7.65e14))]
    + [dict(paper='Ko & Jee 18', name='MOO J1014', z=1.24, f=0.10, m=3.4e14, mdef='500c',
            lower=True),
       dict(paper='Joo+26', name='XLSSC 122', z=1.98, f=0.17, m=2.6e14, mdef='200c')]
    + [dict(paper='Jim\u00e9nez-Teja+18, 22', name=n, z=z, f=f, m=m, mdef=d) for n, z, f, m, d in (
        ('Abell 383', 0.187, 0.0618, 1.04e15 / _H, 'vir'),
        ('Abell 611', 0.288, 0.0941, 1.03e15 / _H, 'vir'),
        ('MS2137', 0.313, 0.0486, 1.26e15 / _H, 'vir'),
        ('MACSJ1115', 0.352, 0.1099, 1.13e15 / _H, 'vir'),
        ('RXJ2129', 0.234, 0.0795, 0.73e15 / _H, 'vir'),
        ('Abell 209', 0.206, 0.1724, 1.17e15 / _H, 'vir'),
        ('Abell 2744', 0.307, 0.1930, 7.3614e14, '500c'),
        ('MACSJ0416', 0.396, 0.1129, None, None),
        ('MACSJ0717', 0.548, 0.1363, 1.29576e15, '500c'),
        ('MACSJ1149', 0.544, 0.1839, 9.3427e14, '500c'),
        ('Abell 370', 0.375, 0.138, 7.645e14, '500c'),
        ('Abell S1063', 0.348, 0.167, 1.40e15 / _H, 'vir'))]
    + [dict(paper='Jim\u00e9nez-Teja+25', name='Coma', z=0.0234, f=0.196, m=8.42e14 / _H,
            mdef='vir'),
       dict(paper='Ellien+25', name='SMACS J0723', z=0.3877, f=0.28, m=7.9e14, mdef='500c')]
    + [dict(paper='Joo & Jee 23', name=n, z=z, f=f, m=None, mdef=None) for n, z, f in (
        ('XMM1229', 0.98, 0.113), ('SPT2106', 1.1312, 0.145), ('MOO1142', 1.19, 0.168),
        ('RDCS1252', 1.237, 0.241), ('MOO1014', 1.24, 0.152), ('SPT0205', 1.322, 0.196),
        ('XMM2235', 1.39, 0.229), ('SpARCS1049', 1.71, 0.133), ('IDCS1426', 1.75, 0.222),
        ('JKCS041', 1.803, 0.123))]
)
# Analogues also match the BCG's stellar mass where a paper publishes it
# (entry key 'mbcg', Msun, Chabrier IMF): the central galaxy's stellar mass
# within BCG_TOL dex (or the CAT_MIN nearest in BCG mass, if fewer are).
# Without one, halo mass alone.  All drawn the same way.
BCG_TOL = 0.2                        # dex
IMF_TO_CHABRIER = {'Chabrier': 1.0, 'Kroupa': 0.63 / 0.67, 'Salpeter': 0.63}  # Madau & Dickinson 14
# Published BCG stellar masses (the BCG alone, not BCG + ICL), Msun, converted
# to a Chabrier IMF; one source per cluster, used by every entry of it.
#   Iodice+19 (A&A 623 A1, Table 4): NGC 1399, Chabrier.
#   Burke+15 (MNRAS 448 2, Table 5, 1e11): SED fits, Salpeter.
#   Morishita+17 (ApJ 846 139, Table 2): log M*, GALFIT magnitudes, Chabrier.
#   Lidman+12 (MNRAS 427 550, Table A3, 1e12): Ks MAG_AUTO, Chabrier (Stott+10
#     gives 2.5x more for the same BCGs, with M/L tuned to a semi-analytic
#     model, so not used).
#   Presotto+14 (A&A 565 A126, sec. 4.2): (4.0 +/- 2.1) 1e11, Chabrier.
#   Noordeh+21 (MNRAS 507 5272, Table B1, ID 529, the BCG by its position in
#     Willis+20): log M* = 11.97, Salpeter.
#   (MOO J1014 has only BCG + ICL masses, DeMaio+20: not used.)
_SAL = IMF_TO_CHABRIER['Salpeter']
MBCG = dict(
    [('Fornax', 27.5e10)]
    + [(n, m * 1e11 * _SAL) for n, m in (
        ('Abell 383', 1.51), ('Abell 209', 2.0), ('Abell 1423', 1.96), ('Abell 2261', 1.74),
        ('RXJ2129', 2.21), ('Abell 611', 3.45), ('MS2137', 8.38), ('RXJ1532', 2.20),
        ('RXJ2248', 5.33), ('MACSJ1115', 2.19), ('MACSJ1720', 3.83), ('MACSJ0416', 2.89),
        ('MACSJ0429', 4.68))]
    + [(n, 10 ** lm) for n, lm in (
        ('Abell 2744', 11.51), ('MACSJ0717', 11.72), ('MACS J0717', 11.72),
        ('MACSJ1149', 11.60), ('MACS J1149', 11.60), ('Abell 370', 11.75),
        ('Abell S1063', 11.60))]
    + [(n, m * 1e12) for n, m in (
        ('CL J0152', 0.23), ('XLSS J0223', 0.21), ('XLSS J0224', 0.34), ('RCS J0439', 0.14),
        ('MS 1054', 0.53), ('RDCS J1317', 0.17))]
    + [('MACS J1206', 4.0e11), ('XLSSC 122', 10 ** 11.97 * _SAL)]
)
for _e in ICL_CAT:
    if _e['name'] in MBCG:
        _e['mbcg'] = MBCG[_e['name']]


CAT_TOL = 0.1                        # dex: model haloes matched to one object
CAT_MIN = 3                          # analogues needed

# BCG growth along the main progenitor, as published (Chabrier IMF).
#   Zhang+16 (ApJ 816, 98, sec. V): the BCG within 32 kpc grows 0.13 +/- 0.11 dex
#     from z = 1.0 to 0, for haloes of M200c ~ 10^13.8 Msun at z = 1 followed in
#     the Millennium trees.  Model: the BCG alone, for z = 0 haloes whose main
#     progenitor's halo had that mass at z = 1.
#   DeMaio+20 (MNRAS 491, 3751, sec. 4.3, conclusion iii): the BCG + ICL within
#     10 < r < 100 kpc grows x3.8 since z = 1.5 (no error quoted), for a cluster
#     of M500c = 5e13 at z = 1.5 that grows to ~2e14 Msun at z = 0 (their
#     measured relation followed along the halo's growth from the Tinker mass
#     function).  Model: the BCG and its ICS (all radii), for
#     z = 0 haloes of that mass.
# Mass windows of +/- 0.15 dex are ours.  Masses are converted to Mvir at the
# selection redshift for an NFW halo of concentration BCG_C (ours).
BCG_OBS = (
    dict(label='Zhang+16', what='BCG', z_hi=1.0, z_lo=0.0, factor=10 ** 0.13,
         lo=10 ** 0.02, hi=10 ** 0.24, select='progenitor', mdef='200c',
         mass=(10 ** 13.65, 10 ** 13.95)),
    dict(label='DeMaio+20', what='BCG + ICL', z_hi=1.5, z_lo=0.0, factor=3.8,
         lo=None, hi=None, select='z0', mdef='500c',
         mass=(2e14 / 10 ** 0.15, 2e14 * 10 ** 0.15)),
)
# BCG growth from clusters more massive than the box holds (BCG alone, Chabrier
# IMF): growth from z_lo to each z_hi, drawn from the SAGE26 curve at z_lo.
#   Bellstedt+16 (MNRAS 460, 2862, Table 7): MAG_AUTO, clusters matched by evolved
#     M200, against the z = 0.18 bin.
#   Lin+17 (ApJ 851, 139, sec. 3.1): z = 0.96 -> 0.45, ~25% (cmodel) to 40-45%
#     (mag_auto); top 100 clusters, M200c = 2.0e14 at z = 0.96 (weak lensing).
#   Inagaki+15 (MNRAS 446, 1107, abstract and sec. 5): z ~ 0.4 -> 0.2, 2-14%;
#     Planck SZ clusters.
#   Lidman+12 (MNRAS 427, 550, abstract): x1.8 +/- 0.3 between z = 0.9 and 0.2,
#     clusters matched by mass extrapolated to z = 0 (Ks MAG_AUTO, Chabrier).
#   Bai+14 (ApJ 789, 134, sec. 5.2.3): at least x1.5 from z = 0.5 to 0.1
#     (isophotal, a lower limit: drawn with an arrow).
#   Cooke+19 (ApJ 881, 150, sec. 6): median mass up "by a factor of ~80%" over
#     0.35 < z < 2.0 (evolving number density, Chabrier).
BCG_SEGMENTS = (
    dict(label='Bellstedt+16', z_lo=0.18, z_hi=(0.32, 0.55, 0.95),
         factor=(0.86, 1.19, 1.52), err=(0.13, 0.19, 0.22), marker='D'),
    dict(label='Lin+17', z_lo=0.45, z_hi=(0.96,), factor=(1.35,), lo=(1.25,), hi=(1.45,),
         marker='s'),
    dict(label='Inagaki+15', z_lo=0.2, z_hi=(0.4,), factor=(1.08,), lo=(1.02,), hi=(1.14,),
         marker='^'),
    dict(label='Lidman+12', z_lo=0.2, z_hi=(0.9,), factor=(1.8,), err=(0.3,), marker='v'),
    dict(label='Bai+14', z_lo=0.1, z_hi=(0.5,), factor=(1.5,), lo=(1.5,), hi=(1.5,),
         marker='<', limit='lower'),
    dict(label='Cooke+19', z_lo=0.35, z_hi=(2.0,), factor=(1.8,), lo=(1.8,), hi=(1.8,),
         marker='>'),
)
# Growth since z = 0, as m(z) / m(z = 0) at one redshift, for each panel
# ('BCG' or 'BCG + ICL'); sim=True for simulations (drawn open).
#   Lin+13 (ApJ 771, 61, sec. 4.1): BCGs grew "by a factor of 2.7 or so since
#     z ~ 1.5" (4.5 micron, 32 kpc, Chabrier; M200c 2.5-4.5e14 at z = 0).
#   Zhao+17 (MNRAS 464, 1393, sec. 4.3.1): "a factor of ~2.5 since z ~ 2 from
#     log M* = 10.91 to 11.29" (groups and clusters, M200 > 10^13.55 /h at z = 0).
#   Collins+09 (Nature 458, 603): > 90% of the final mass in place by z ~ 1.3
#     (a lower limit, no progenitor matching).
#   Ragone-Figueroa+18 (MNRAS 479, 1125, Table 2; Dianoga zooms, M500 ~1.2e15
#     at z = 0): BCG within 50 kpc x1.6 +/- 0.2 (z 1 -> 0), x2.9 +/- 0.5
#     (z 2 -> 0); BCG + ICL within 0.1 R500 x3.6 +/- 0.6 and x11 +/- 2.
#   Montenegro-Taborda+23 (MNRAS 521, 800, abstract; TNG300): the central with
#     its ICL reaches half its z = 0 mass at z ~ 0.8 for M200c > 1e14.
BCG_POINTS = (
    dict(label='Lin+13', panel='BCG', z=(1.5,), factor=(2.7,), marker='h'),
    dict(label='Zhao+17', panel='BCG', z=(2.0,), factor=(10 ** 0.38,), marker='X'),
    dict(label='Collins+09', panel='BCG', z=(1.3,), factor=(1 / 0.9,), marker='P', limit='lower'),
    dict(label='Ragone-Figueroa+18 (sim)', panel='BCG', z=(1.0, 2.0), factor=(1.6, 2.9),
         err=(0.2, 0.5), marker='o', sim=True),
    dict(label='Ragone-Figueroa+18 (sim)', panel='BCG + ICL', z=(1.0, 2.0), factor=(3.6, 11.0),
         err=(0.6, 2.0), marker='o', sim=True),
    dict(label='Montenegro-Taborda+23 (sim)', panel='BCG + ICL', z=(0.8,), factor=(2.0,),
         marker='s', sim=True),
)
BCG_C = 5.0
BCG_MIN = 5                           # haloes needed in a window
BCG_TRACK_LO = 10 ** 13.5             # z = 0 haloes whose BCGs are followed back (Msun)


# ========================== READING ==========================

def model_files(directory):
    # model_<task>.hdf5 only: not model.hdf5 (the master file), the SED files
    # (model_sed_<task>) or Mentari's temporary histories
    return sorted(f for f in glob.glob(os.path.join(directory, 'model_*.hdf5'))
                  if os.path.basename(f)[6:-5].isdigit())


def read_header(directory):
    files = model_files(directory)
    if not files:
        return None
    with h5.File(files[0], 'r') as f:
        sim, rt = f['Header/Simulation'].attrs, f['Header/Runtime'].attrs
        h = float(sim['hubble_h'])
        hdr = dict(files=files, hubble_h=h, box=float(sim['box_size']),
                   omega_m=float(sim['omega_matter']), omega_l=float(sim['omega_lambda']),
                   baryon_frac=float(rt.get('BaryonFrac', np.nan)),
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


OPTIONAL_FIELDS = ('ICS_lost', 'ICS_accrete',   # written only by the ics-lost-output branch
                   'BulgeMass', 'MergerBulgeMass', 'InstabilityBulgeMass', 'SfrDisk', 'SfrBulge')


def _read(files, snap, fields):
    out = {k: [] for k in fields}
    for fp in files:
        with h5.File(fp, 'r') as f:
            g = f.get(f'Snap_{snap}')
            if g is None or g['StellarMass'].shape[0] == 0:
                continue
            for k in fields:
                if k in OPTIONAL_FIELDS and k not in g:
                    continue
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


def _prog(d, conv, ids):
    """Stellar mass, ICS and halo mass (0 unless a central) of the galaxies with
    GalaxyIndex *ids* (0 where absent), and, for centrals, the stellar mass and
    ICS summed over their FoF halo (for f_ICS of the main progenitors)."""
    cen = d['Type'] == 0
    _, idx = np.unique(d['CentralGalaxyIndex'], return_inverse=True)
    halo = {k: np.bincount(idx, weights=d[f], minlength=idx.max() + 1)[idx]
            for k, f in (('mstar_halo', 'StellarMass'), ('ics_halo', 'IntraClusterStars'))}
    return {k: _lookup(d['GalaxyIndex'], v * conv, ids) for k, v in
            (('m', d['StellarMass']), ('ics', d['IntraClusterStars']),
             ('mvir', np.where(cen, d['Mvir'], 0.0)),
             ('mstar_halo', np.where(cen, halo['mstar_halo'], 0.0)),
             ('ics_halo', np.where(cen, halo['ics_halo'], 0.0)))}


# Satellites destroyed in the step that ends at an output snapshot are written
# there with mergeType 1 or 2 (merged into the central) or 4 (disrupted into the
# ICS).  Counts and stellar mass per FATE_EDGES bin of log10 m*, only from the
# output snapshots, so a sample of all events.
FATE_EDGES = np.array([8.0, 9.0, 10.0, 11.0, 13.0])


def _fates(files, snap, conv):
    """[merged, disrupted] x [count, stellar mass] per FATE_EDGES bin, or None if
    the run did not write mergeType."""
    out = np.zeros((2, 2, FATE_EDGES.size - 1))
    for fp in files:
        with h5.File(fp, 'r') as f:
            g = f.get(f'Snap_{snap}')
            if g is None or g['StellarMass'].shape[0] == 0:
                continue
            if 'mergeType' not in g:
                return None
            mt = g['mergeType'][:]
            sel = np.flatnonzero(mt > 0)
            if sel.size == 0:
                continue
            m = g['StellarMass'][:][sel] * conv
            mt = mt[sel]
            lm = np.log10(np.maximum(m, 1e-30))
            for i, keep in enumerate(((mt == 1) | (mt == 2), mt == 4)):
                out[i, 0] += np.histogram(lm[keep], FATE_EDGES)[0]
                out[i, 1] += np.histogram(lm[keep], FATE_EDGES, weights=m[keep])[0]
    return out


def reduce_snapshot(args):
    """Everything the figures need from one snapshot of one run.  With *ids*
    (the z = 0 clusters' BCGs), also their main-progenitor masses here."""
    files, snap, conv, ids = args
    t0 = time.time()
    d = _read(files, snap, ('StellarMass', 'IntraClusterStars', 'Mvir', 'Type',
                            'CentralGalaxyIndex', 'GalaxyIndex', 'ICS_lost', 'ICS_accrete',
                            'BulgeMass', 'MergerBulgeMass', 'InstabilityBulgeMass', 'SfrDisk', 'SfrBulge'))
    r = dict(snap=snap, ngal=int(d['StellarMass'].size))
    if d['StellarMass'].size:                   # galaxy stellar mass function (counts per SMF_BW dex)
        with np.errstate(divide='ignore'):
            r['smf'] = np.histogram(np.log10(d['StellarMass'] * conv), SMF_EDGES)[0]
    r['fate'] = _fates(files, snap, conv)
    if d['StellarMass'].size == 0:
        z = np.zeros(0 if ids is None else ids.size)
        r['prog'] = dict(m=z, ics=z, mvir=z)
        return r
    if ids is not None:
        r['prog'] = _prog(d, conv, ids)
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
    bcg_ics = np.zeros(n)
    bcg_ics[idx[cen]] = d['IntraClusterStars'][cen] * conv
    # ICS from satellites whose subhalo the halo finder lost (branch runs only)
    lost = (np.bincount(idx, weights=d['ICS_lost'], minlength=n) * conv
            if d['ICS_lost'].size == d['StellarMass'].size else None)
    # How the cluster central galaxies were built (runs that wrote the bulge split): medians of
    # the disc share (stars formed in the disc), the merger-bulge share (satellite stars and
    # merger bursts), the instability-bulge share, and the specific star formation rate
    if d['MergerBulgeMass'].size == d['StellarMass'].size and d['SfrDisk'].size == d['StellarMass'].size:
        cl = (d['Type'] == 0) & (d['Mvir'] * conv >= 1e14) & (d['StellarMass'] > 0)
        if cl.any():
            ms = d['StellarMass'][cl]
            r['bcg_parts'] = dict(
                n=int(cl.sum()),
                disc=float(np.median((ms - d['BulgeMass'][cl]) / ms)),
                merger=float(np.median(d['MergerBulgeMass'][cl] / ms)),
                instability=float(np.median(d['InstabilityBulgeMass'][cl] / ms)),
                ssfr=float(np.median((d['SfrDisk'][cl] + d['SfrBulge'][cl]) / (ms * conv))))
    # ICS that arrived already formed with infalling haloes (branch runs only)
    acc = (np.bincount(idx, weights=d['ICS_accrete'], minlength=n) * conv
           if d['ICS_accrete'].size == d['StellarMass'].size else None)
    del d, idx, cen

    ok = np.isfinite(mvir) & (mstar + ics > 0)
    mvir, mstar, ics, bcg, bcg_id = mvir[ok], mstar[ok], ics[ok], bcg[ok], bcg_id[ok]
    bcg_ics = bcg_ics[ok]
    if lost is not None:
        lost = lost[ok]
        lmv_all = np.log10(mvir)
        # summed share of the ICS from lost subhaloes, per 0.5 dex of Mvir from 10^10
        r['lost_share'] = np.array([[a, lost[s].sum() / ics[s].sum() if ics[s].sum() > 0 else np.nan,
                                     int(s.sum())] for a in np.arange(10.0, 15.6, 0.5)
                                    for s in [(lmv_all >= a) & (lmv_all < a + 0.5)]])
    if acc is not None:
        acc = acc[ok]
        la = np.log10(mvir)
        # share of the ICS that arrived with infalling haloes: summed and median per halo,
        # for groups and clusters
        r['acc_share'] = {}
        for key, lo, hi in (('gr', 13.0, 14.0), ('cl', 14.0, 16.0)):
            s_ = (la >= lo) & (la < hi) & (ics > 0)
            if s_.any():
                q = acc[s_] / ics[s_]
                r['acc_share'][key] = (acc[s_].sum() / ics[s_].sum(), np.median(q),
                                       np.percentile(q, 16), np.percentile(q, 84), int(s_.sum()))
    lmv = np.log10(mvir)
    # per-halo values for the halo-by-halo figures: every halo in a 0.1 dex bin
    # of Mvir with at most HALO_PER_BIN of them, a random HALO_PER_BIN otherwise
    keep = np.flatnonzero(lmv >= MF_HALO_BINS[0])
    kb = np.floor(lmv[keep] * 10).astype(int)
    order = np.random.default_rng(snap).permutation(keep.size)
    keep, kb = keep[order], kb[order]
    o = np.argsort(kb, kind='stable')
    keep, kb = keep[o], kb[o]
    rank = np.arange(kb.size) - np.searchsorted(kb, kb, side='left')
    keep = np.sort(keep[rank < HALO_PER_BIN])
    r['h_lmv'] = lmv[keep].astype(np.float32)
    r['h_ics'] = ics[keep].astype(np.float32)
    r['h_f'] = (ics[keep] / (mstar[keep] + ics[keep])).astype(np.float32)
    r['h_bcg'] = np.nan_to_num(bcg[keep]).astype(np.float32)
    # BCGs followed back for the growth figure (z = 0)
    tr = mvir >= BCG_TRACK_LO
    r['tr_bcg_id'] = bcg_id[tr]
    r['tr_prog'] = dict(m=bcg[tr], ics=bcg_ics[tr], mvir=mvir[tr])

    r['rho_ics'] = ics.sum()
    r['rho_star'] = mstar.sum()
    # ICS mass function counts per host-mass bin (+ all haloes)
    has = ics > 0
    lic, lmh = np.log10(ics[has]), lmv[has]
    r['mf'] = np.array([np.histogram(lic[(lmh >= a) & (lmh < b)], MF_EDGES)[0]
                        for a, b in zip(MF_HALO_BINS[:-1], MF_HALO_BINS[1:])]
                       + [np.histogram(lic, MF_EDGES)[0]])
    # BCG + ICS mass function counts, the same host-mass bins
    bi = np.nan_to_num(bcg) + ics
    hb = bi > 0
    lbi, lmb = np.log10(bi[hb]), lmv[hb]
    r['mf_bi'] = np.array([np.histogram(lbi[(lmb >= a) & (lmb < b)], MF_EDGES)[0]
                           for a, b in zip(MF_HALO_BINS[:-1], MF_HALO_BINS[1:])])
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
    r['seconds'] = time.time() - t0
    return r


def _progenitors(files, snaps, conv, ids, pool):
    """Main-progenitor masses of *ids* at every snapshot (a second read; only
    needed when z = 0 has to fall back to the previous output)."""
    def one(s):
        d = _read(files, s, ('GalaxyIndex', 'StellarMass', 'IntraClusterStars', 'Mvir', 'Type',
                             'CentralGalaxyIndex'))
        return s, _prog(d, conv, ids)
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
    r0['prog'] = r0['tr_prog']
    print(f'    Snap_{z0:<3d} {r0["ngal"]:>12,d} galaxies  {r0.get("n_cl", 0):>6,d} clusters  '
          f'[{time.time() - t0:6.0f} s]')
    snaps = {z0: r0}
    ids = r0['tr_bcg_id']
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
        prog = _progenitors(files, order[1:], conv, snaps[z0]['tr_bcg_id'], pool)
        prog[z0] = snaps[z0]['tr_prog']
        for s, pr in prog.items():           # the per-snapshot copies follow the new z = 0
            if s in snaps:
                snaps[s]['prog'] = pr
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
    if name in MAIN:
        return name
    if name.endswith('_noCGM'):
        return f'{name.split("_")[0]}, no CGM'
    if name.endswith('_Millennium'):
        return f'{name.split("_")[0]}, Millennium'
    return rf'{name.split("_")[0]}, $\beta_{{\rm clock}} = {beta:g}$'


def style(name, **kw):
    """Median lines: the model's colour (SAGE16 purple, SAGE26 blue) and line style."""
    ls = RUNS[name][2]
    return dict(color=RUNS[name][1], ls=ls, lw=1.8 if name == 'SAGE26' else 1.4, **kw)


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


def redshift(R, snap):
    return R['hdr']['redshifts'][snap]


def snap_near(R, z):
    s = np.array(sorted(R['snaps']))
    return int(s[np.argmin(np.abs(R['hdr']['redshifts'][s] - z))])


# ========================== FIGURE 1: f_ICS ==========================

FICS_LABEL = r'$f_{\rm ICS} = m_{\rm ICS}/(m_{\rm ICS} + m_{\star,\rm halo})$'


def cluster_note(ax, y=0.04, va='bottom'):
    """The f vs z panels show clusters only: say so in the panel."""
    ax.text(0.97, y, r'$M_{\rm vir} > 10^{14}\,{\rm M}_\odot$', transform=ax.transAxes,
            ha='right', va=va, fontsize=8)


def fics_mass_pct(R):
    """Median f_ICS (all haloes, from the reductions) and the 16-84th (from the
    stored haloes, a random subset where a 0.1 dex bin holds many) per Mvir bin."""
    c = 0.5 * (MVIR_BINS[:-1] + MVIR_BINS[1:])
    r = R['snaps'][R['z0']]
    k = np.digitize(r['h_lmv'], MVIR_BINS) - 1
    lo, hi = np.full(c.size, np.nan), np.full(c.size, np.nan)
    for i in range(c.size):
        f = r['h_f'][k == i]
        if f.size >= MIN_COUNT:
            lo[i], hi[i] = np.percentile(f, (16, 84))
    return c, r['fm'][0], lo, hi


def _fics_vs_mass(ax, rax, data, names, ref):
    centres = 0.5 * (MVIR_BINS[:-1] + MVIR_BINS[1:])
    out = (centres < OBS_LM[0]) | (centres > OBS_LM[1])
    for name in names:
        R = data[name]
        _, med, lo, hi = fics_mass_pct(R)
        med, lo, hi = (np.where(out, np.nan, v) for v in (med, lo, hi))
        st = style(name)
        g = np.isfinite(lo) & np.isfinite(hi)
        if g.any():
            ax.fill_between(centres[g], lo[g], hi[g], color=RUNS[name][1], alpha=0.2,
                            lw=0, label=label(name) + r', $16-84^{\rm th}$')
        ax.plot(centres, med, label=label(name) + ', median', **st)
        if ref is not None:
            rmed = np.where(out, np.nan, fics_mass_pct(data[ref])[1])
            rax.plot(centres, ratio(med, rmed), **st)
    ho = obs_points(ax, zcolour=True)
    ax.set_ylabel(FICS_LABEL)
    ax.set_xlim(12.4, 15.7)
    ax.set_ylim(0.0, 0.85)
    rax.set_xlabel(r'$\log_{10}(M_{\rm vir}\ [{\rm M}_\odot])$')
    return ho


_MDEF = {'vir': r'$M_{\rm vir}$', '200c': r'$M_{\rm 200c}$', '500c': r'$M_{\rm 500c}$',
         '200m': r'$M_{\rm 200m}$'}


def lmvir(e):
    """log10 Mvir of a catalogue entry (its quoted mass converted), nan if none."""
    return np.nan if e['m'] is None else np.log10(e['m'] * to_mvir(e['mdef'], e['z']))


def is_cluster(e):
    """A system for the f vs z panels: Mvir > CLUSTER_LO, or no usable mass
    (those entries are all clusters, see the notes)."""
    return e['m'] is None or lmvir(e) >= np.log10(CLUSTER_LO)


def obs_label(p):
    """Legend label: paper, its quoted mass definitions, 'z only' when it has no
    usable mass, and 'lower limit'."""
    es = [e for e in ICL_CAT if e['paper'] == p]
    d = ', '.join(_MDEF[m] for m in dict.fromkeys(e['mdef'] for e in es if e['mdef']))
    tags = [t for t in (d or 'no mass', 'lower limit' if es[0].get('lower') else '') if t]
    name = {'Jiménez-Teja+18, 22': 'Jiménez-Teja+18, de Oliveira+22',
            'Ellien+25': 'Ellien 25'}.get(p, p)                # single author
    return f"{name} ({', '.join(tags)})"


OBS_Z = 50                            # observations are drawn above everything else


def obs_mark(ax, e, x, marker, colour, ms=7.5, zorder=OBS_Z, k=1.0, alpha=1.0):
    """One observed system at x: open marker, the mass range of a sample as a
    bar (the range times k, as the mass is), an arrow for a lower limit."""
    xerr = None
    if 'mrange' in e and x > 5:                      # on a mass axis
        lo, hi = np.log10(e['mrange'][0] * k), np.log10(e['mrange'][1] * k)
        xerr = [[x - lo], [hi - x]]
    ax.errorbar(x, e['f'], xerr=xerr, yerr=0.04 if e.get('lower') else None,
                lolims=bool(e.get('lower')), fmt='', marker=marker, ls='none', ms=ms,
                mfc='none', mec=colour,
                ecolor=colour, mew=0.9, lw=0.8, capsize=3 if e.get('lower') else 0,
                zorder=zorder, alpha=alpha)


OBS_ZCMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    'ylorrd_dark', plt.get_cmap('YlOrRd')(np.linspace(0.35, 1.0, 256)))   # clear of the model purple and blue
OBS_ZNORM = matplotlib.colors.Normalize(0.0, 2.0)
OBS_FADE_Z = 0.5                      # Fig. 1 top: systems above this redshift are faded


def obs_points(ax, colour='0.25', zcolour=False):
    """The catalogue: each system's f as published, at the paper's quoted mass
    (definition given in the legend) converted to Mvir, as in the matched
    figures; with zcolour, each marker coloured by its redshift.  Returns the
    legend handles."""
    mk = _cat_markers()
    for e in ICL_CAT:
        if e['m'] is not None:
            c = OBS_ZCMAP(OBS_ZNORM(e['z'])) if zcolour else obs_colour(e['paper'], colour)
            fade = zcolour and e['z'] > OBS_FADE_Z          # far from the model's z = 0.02
            obs_mark(ax, e, lmvir(e), mk[e['paper']], c, k=to_mvir(e['mdef'], e['z']),
                     alpha=0.75 if fade else 1.0)
    if zcolour:
        return [Line2D([], [], marker=mk[p], ls='none', mfc='none', mec=colour, mew=0.9,
                       label=obs_label(p)) for p in legend_order(mk)]
    return [Line2D([], [], marker=mk[p], ls='none', mfc='none', mec=obs_colour(p, colour), mew=0.9,
                   label=obs_label(p)) for p in legend_order(mk)]


def obs_handles(colour='0.25'):
    """Legend handles of the catalogue, in the order of Fig. 1."""
    mk = _cat_markers()
    return [Line2D([], [], marker=mk[p], ls='none', mfc='none', mec=obs_colour(p, colour), mew=0.9,
                   label=obs_label(p)) for p in legend_order(mk)]


def obs_clusters_z(ax, colour='0.25'):
    """The catalogue's clusters (Mvir > CLUSTER_LO, the quoted mass converted to
    Mvir only to choose them) at their redshift, f as published."""
    mk = _cat_markers()
    for e in ICL_CAT:
        if is_cluster(e):
            obs_mark(ax, e, e['z'], mk[e['paper']], obs_colour(e['paper'], colour))


def _strip_axis(rax, ref):
    rax.set_yscale('log')
    rax.axhline(1.0, color='0.6', lw=0.7, zorder=0)
    rax.set_ylim(0.3, 1.5)                           # the model ratios lie at 0.4-1
    rax.set_yticks([0.4, 0.6, 1])                    # no label at the top edge,
    rax.set_yticklabels(['0.4', '0.6', '1'])         # where the panel above ends
    rax.minorticks_off()
    rax.set_ylabel(r'ratio')                         # SAGE26 over the reference run


def plot_1_fics(data):
    print('Figure 1: f_ICS')
    names = [n for n in MAIN if n in data]
    ref = REFERENCE if REFERENCE in data else None
    fig = plt.figure(figsize=(6.0, 12.6))
    gs = fig.add_gridspec(2, 1, hspace=0.12, height_ratios=(1, 1.5))
    ax, rax = main_and_strip(fig, gs[0])
    ho = _fics_vs_mass(ax, rax, data, names, ref)
    z0 = data[names[0]]['z0']
    ax.text(0.03, 0.96, rf'$z = {redshift(data[names[0]], z0):.2f}$', transform=ax.transAxes,
            ha='left', va='top')                     # the colour bar is at the top right
    for h in ho:                                     # mass definitions are in Table 2
        h.set_label(h.get_label().split(' (')[0] + (' (lower limit)' if 'lower limit' in h.get_label()
                    else ' (no mass)' if 'no mass' in h.get_label() else ''))
    ax.legend(handles=[Line2D([], [], label=label(n) + ', median', **style(n)) for n in names],
              loc='upper left', bbox_to_anchor=(0.01, 0.90), fontsize=8.5)
    cax = ax.inset_axes([0.70, 0.90, 0.26, 0.025])      # observed redshift, below z = 0.02
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(OBS_ZNORM, OBS_ZCMAP), cax=cax,
                      orientation='horizontal', ticks=[0, 0.5, 1, 1.5, 2])
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label('observed redshift', fontsize=7, labelpad=1)

    ax.set_xlim(12.4, 15.7)
    ax.set_xticks(np.arange(12.5, 15.6, 0.5))
    ax.set_ylim(0.0, 1.0)
    _strip_axis(rax, ref)

    # clusters against redshift
    low = gs[1].subgridspec(3, 1, height_ratios=(3, 1, 2), hspace=0.0)
    bx = fig.add_subplot(low[0])
    rbx = fig.add_subplot(low[1], sharex=bx)
    cx = fig.add_subplot(low[2], sharex=bx)              # shares z with the panel above
    bx.tick_params(labelbottom=False)
    rbx.tick_params(labelbottom=False)
    curves = {}
    for name in names:
        R = data[name]
        ss = sorted(R['snaps'])
        z = np.array([redshift(R, s) for s in ss])
        F = np.array([R['snaps'][s]['f_cl'] for s in ss])       # (snap, variant, pct)
        curves[name] = (z, F)
        st = style(name)
        g = np.isfinite(F[:, 0, 1])
        bx.fill_between(z[g], F[g, 0, 0], F[g, 0, 2], color=RUNS[name][1], alpha=0.2,
                        lw=0, label=label(name) + r', $16-84^{\rm th}$')
        bx.plot(z[g], F[g, 0, 1], label=label(name) + ', median', **st)
        eb = []                                       # bootstrap errors of the medians
        for s in ss:
            r = R['snaps'][s]
            cl = r['h_lmv'] >= np.log10(CLUSTER_LO)
            eb.append(boot_median(r['h_f'][cl]) if cl.sum() >= MIN_CLUSTERS else (np.nan, np.nan))
        eb = np.array(eb)
        bx.errorbar(z[g], F[g, 0, 1], yerr=[F[g, 0, 1] - eb[g, 0], eb[g, 1] - F[g, 0, 1]],
                    fmt='none', ecolor=RUNS[name][1], elinewidth=1.0, capsize=2, zorder=4)
    if ref is not None:
        zr, Fr = curves[ref]
        for name in names:
            z, F = curves[name]
            st = style(name)
            rbx.plot(z, ratio(F[:, 0, 1], Fr[:, 0, 1]), **st)
    R0 = data[names[0]]
    zlast, gap = -1.0, 0.0
    for s0 in sorted(R0['snaps'], key=lambda q: redshift(R0, q)):
        nc, zz = R0['snaps'][s0].get('n_cl', 0), redshift(R0, s0)
        if nc >= MIN_CLUSTERS and zz - zlast > gap:       # no overlapping labels
            first = zlast < 0
            gap = 0.3 if first else 0.15                  # the first carries 'N ='
            rbx.text(zz, 1.45, (r'$N = $' if first else '') + f'{nc}', ha='left' if first else 'center',
                     va='center', fontsize=9, color='0.3')
            zlast = zz
    # thin grey line: SAGE26 without its CGM treatment
    if 'SAGE26_noCGM' in data:
        R = data['SAGE26_noCGM']
        ss = sorted(R['snaps'])
        z = np.array([redshift(R, s) for s in ss])
        F = np.array([R['snaps'][s]['f_cl'] for s in ss])
        g = np.isfinite(F[:, 0, 1])
        bx.plot(z[g], F[g, 0, 1], color='0.3', ls='-', lw=1.3, label='SAGE26, no CGM')
    for name in names:                                # main progenitors of the z = 0 clusters
        z, f = prog_fics(data[name])
        bx.plot(z, f, color=RUNS[name][1], ls=':', lw=1.4, marker='o', ms=3,
                label=label(name) + ', progenitors')
    obs_clusters_z(bx)
    bx.legend(loc='upper left', ncol=2, fontsize=7.5, columnspacing=1.0, handlelength=1.8)
    bx.set_ylabel(FICS_LABEL)
    cluster_note(bx, 0.96, 'top')
    bx.set_xlim(-0.05, 2.2)
    bx.set_ylim(0.0, 1.0)
    _strip_axis(rbx, ref)
    rbx.set_ylim(0.3, 2.3)                           # room for the cluster counts

    # the cluster medians of the two terms of f_ICS against redshift
    for name in names:
        R = data[name]
        ss = sorted(R['snaps'], key=lambda s: redshift(R, s))
        z, mi, mc, msat, err = [], [], [], [], []
        for s in ss:
            r = R['snaps'][s]
            if r.get('n_cl', 0) < MIN_COUNT:
                continue
            # every cluster is kept in the h_ arrays, in the order of the per-cluster arrays
            cl = r['h_lmv'] >= np.log10(CLUSTER_LO)
            ics = r['h_ics'][cl].astype(float)
            tot = ics / r['h_f'][cl]                      # all stars in the halo
            cen = r['bcgshare_cl'].astype(float) * tot
            z.append(redshift(R, s))
            mi.append(np.median(ics))
            mc.append(np.median(cen))
            msat.append(np.median(tot - ics - cen))
            err.append([boot_median(v) for v in (ics, cen, tot - ics - cen)])
        st = style(name)
        err = np.array(err)                              # (snap, term, lo/hi)
        for k, (m, c) in enumerate(((mi, 'k'), (mc, CENTRAL_COLOUR), (msat, '0.6'))):
            m = np.array(m)
            cx.plot(z, m, **dict(st, color=c))
            cx.errorbar(z, m, yerr=[m - err[:, k, 0], err[:, k, 1] - m], fmt='none', ecolor=c,
                        elinewidth=1.0, capsize=2)
    cx.legend(handles=[Line2D([], [], color='k', lw=1.6, label=r'ICS'),
                       Line2D([], [], color=CENTRAL_COLOUR, lw=1.6, label=r'central galaxy'),
                       Line2D([], [], color='0.6', lw=1.6, label=r'satellites')],
              loc='upper center', ncol=3, fontsize=8, handlelength=1.8, columnspacing=1.2)
    cx.set_yscale('log')
    cx.set_ylim(5e10, 1.0e13)                         # no tick label at the joined top edge
    cx.set_yticks([1e11, 1e12])
    cx.set_yticklabels([r'$10^{11}$', r'$10^{12}$'])
    cx.minorticks_off()
    cx.set_ylabel(r'median stellar mass [${\rm M}_\odot$]')
    cx.set_xlabel('Redshift')
    cx.add_artist(cx.get_legend())                    # keep the ICS/central/satellites legend
    cx.legend(handles=ho, loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=8.2,
              handletextpad=0.2, columnspacing=0.8, labelspacing=0.25, borderaxespad=0.0,
              markerscale=1.0)                         # observations: below the bottom panel
    save(fig, 'fig1_fICS')


def prog_fics(R, n_min=MIN_CLUSTERS):
    """Median f_ICS of the FoF haloes of the main progenitors of the z = 0
    clusters, against redshift.  Exact with reductions that store the
    progenitors' halo sums; older ones match each progenitor to its stored halo
    by Mvir and ICS, which misses the haloes that have just accreted a group
    (the stored halo ICS still includes the newcomer's), so is provisional."""
    z0 = R['snaps'][R['z0']]
    cl = np.asarray(z0['tr_prog']['mvir']) >= CLUSTER_LO
    zs, fs = [redshift(R, R['z0'])], [np.median(z0['fraw_cl'])]
    for s in sorted(R['snaps'], key=lambda q: redshift(R, q)):
        r = R['snaps'][s]
        if s == R['z0'] or 'prog' not in r:
            continue
        p = {k: np.asarray(v, float)[cl] for k, v in r['prog'].items()}
        if 'mstar_halo' in p:
            ok = (p['mvir'] > 0) & (p['mstar_halo'] + p['ics_halo'] > 0)
            f = p['ics_halo'][ok] / (p['mstar_halo'][ok] + p['ics_halo'][ok])
        else:
            hl, hi, hf = (r[k].astype(float) for k in ('h_lmv', 'h_ics', 'h_f'))
            o = np.argsort(hl)
            hl, hi, hf = hl[o], hi[o], hf[o]
            f = []
            for i, v in zip(p['ics'], p['mvir']):
                if v <= 0:
                    continue
                lv = np.log10(v)
                a, b = np.searchsorted(hl, lv - 1e-5), np.searchsorted(hl, lv + 1e-5)
                if b > a:
                    k = a + np.argmin(np.abs(hi[a:b] - i))
                    if abs(hi[k] - i) <= 1e-3 * max(i, 1e6):
                        f.append(hf[k])
            f = np.array(f)
        if f.size >= n_min and redshift(R, s) < 2.3:
            zs.append(redshift(R, s))
            fs.append(np.median(f))
    return np.array(zs), np.array(fs)


# ========================== FIGURE 2: ICS MASS FUNCTION ==========================

MF_MIN_N = 10       # ratio strips: only bins with at least this many haloes in both models


def mf_bcg_ics(r):
    """BCG + ICS mass function counts per host-mass bin.  Exact if the reduction
    has them ('mf_bi'); otherwise estimated from the stored haloes, which are all
    kept up to HALO_PER_BIN per 0.1 dex of Mvir: each 0.1 dex bin is weighted by its
    halo count, interpolated from the counts per 0.5 dex in 'lost_share'."""
    if 'mf_bi' in r:
        return r['mf_bi'].astype(float)
    if 'lost_share' not in r or 'h_bcg' not in r:
        return None
    ls = np.asarray(r['lost_share'], float)                 # rows: [lo edge, share, N]
    c5, n5 = ls[:, 0] + 0.25, np.maximum(ls[:, 2], 0.5)
    lmv = r['h_lmv'].astype(float)
    kb = np.floor(lmv * 10 + 1e-6).astype(int)
    w = np.ones(lmv.size)
    for k in np.unique(kb):
        sel = kb == k
        n_kept = sel.sum()
        if n_kept < HALO_PER_BIN:
            continue                                        # complete bin
        lo = k / 10.0
        # dN/dlogM from the 0.5 dex counts, log-linear in log Mvir
        dens = 10 ** np.interp(lo + 0.05, c5, np.log10(n5 / 0.5))
        w[sel] = dens * 0.1 / n_kept
    bi = r['h_bcg'].astype(float) + r['h_ics'].astype(float)
    ok = bi > 0
    return np.array([np.histogram(np.log10(bi[ok & (lmv >= a) & (lmv < b)]), MF_EDGES,
                                  weights=w[ok & (lmv >= a) & (lmv < b)])[0]
                     for a, b in zip(MF_HALO_BINS[:-1], MF_HALO_BINS[1:])])


def _mf_panel(ax, rax, data, names, ref, snap, kind):
    """One row of Figure 2: the ICS ('ics') or BCG + ICS ('bi') mass function by
    host-mass bin, with the ratio strip of each model to the reference."""
    centres = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
    def counts(R):
        r = R['snaps'][snap]
        return r['mf'][:len(MF_HALO_COLOURS)].astype(float) if kind == 'ics' else mf_bcg_ics(r)
    nr = counts(data[ref]) if ref is not None else None
    for name in names:
        R = data[name]
        n_h = counts(R)
        if n_h is None:
            continue
        phi = n_h / R['hdr']['volume'] / MF_BW
        cen = centres[:phi.shape[1]]
        # all haloes together, thin and light, so the host-mass cuts can be seen
        r_ = R['snaps'][snap]
        n_all = (r_['mf'][len(MF_HALO_COLOURS)].astype(float) if kind == 'ics'
                 else n_h.sum(axis=0))
        p_all = n_all / R['hdr']['volume'] / MF_BW
        g = p_all > 0
        ax.plot(centres[:p_all.size][g], p_all[g], color='k', ls=RUNS[name][2], lw=0.8,
                zorder=1)
        for b, c in enumerate(MF_HALO_COLOURS):
            g = phi[b] > 0
            ax.plot(cen[g], phi[b][g], color=c, ls=RUNS[name][2],
                    lw=1.5 if name == 'SAGE26' else 1.1, alpha=0.55 if b == 0 else 1.0)
            if b == len(MF_HALO_COLOURS) - 1:                 # clusters: Poisson errors
                e = np.sqrt(n_h[b]) / R['hdr']['volume'] / MF_BW
                ax.fill_between(cen[g], np.maximum(phi[b][g] - e[g], 1e-9), phi[b][g] + e[g],
                                color=c, alpha=0.18, lw=0)
            if nr is not None and name != ref:
                r = ratio(n_h[b], nr[b])                    # same volume: ratio of counts
                r = np.where((n_h[b] < MF_MIN_N) | (nr[b] < MF_MIN_N), np.nan, r)
                rax.plot(cen, np.log10(r), color=c, ls=RUNS[name][2], lw=1.1,
                         alpha=0.55 if b == 0 else 1.0)


FIG2_CLOCK_RUNS = ('SAGE16_beta0.5', 'SAGE26_beta0.5')   # Fig. 2 right: all haloes at beta = 0.5
FIG2_CLOCK_LS = {'SAGE16_beta0.5': (0, (1, 1.5)), 'SAGE26_beta0.5': '-.'}   # black, off the plasma colours


def boot_median(x, n=1000, seed=0):
    """16th and 84th percentiles of the median of x over n bootstrap resamples."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.median(x[rng.integers(0, x.size, (n, x.size))], axis=1)
    return np.percentile(m, (16, 84))


def plot_5_mf_z1(data, z=1.03):
    """The massive end of the BCG + ICS mass function of all haloes at z ~ 1: both
    models at the fiducial clock, at beta_clock = 0.5, and SAGE26 without its CGM
    treatment; strip, ratio to SAGE16 at the fiducial clock."""
    print('Figure 5: massive end of the BCG + ICS mass function at z ~ 1')
    runs = [n for n in list(MAIN) + list(FIG2_CLOCK_RUNS) + ['SAGE26_noCGM'] if n in data]
    fig = plt.figure(figsize=(5.0, 4.6))
    ax, rax = main_and_strip(fig, fig.add_gridspec(1, 1)[0])
    cen = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
    ref = None
    for name in runs:
        R = data[name]
        n_h = mf_bcg_ics(R['snaps'][snap_near(R, z)])
        if n_h is None:
            continue
        n1 = n_h.sum(axis=0)
        p = n1 / R['hdr']['volume'] / MF_BW
        c = cen[:p.size]
        g = p > 0
        if name in FIG2_CLOCK_LS:
            kw = dict(color='k', ls=FIG2_CLOCK_LS[name], lw=1.3)
        elif name == 'SAGE26_noCGM':
            kw = dict(color='0.6', ls='-', lw=1.3)
        else:
            kw = dict(color=RUNS[name][1], ls=RUNS[name][2], lw=1.7)
        ax.plot(c[g], p[g], label=label(name), **kw)
        if name == REFERENCE:
            ref = n1
        if ref is not None:
            m = min(ref.size, n1.size)
            r = np.where((n1[:m] < MF_MIN_N) | (ref[:m] < MF_MIN_N), np.nan, ratio(n1[:m], ref[:m]))
            rax.plot(c[:m], np.log10(r), **kw)
    ax.set_yscale('log')
    ax.set_xlim(11.0, 13.0)
    ax.set_ylim(1e-7, 3e-3)
    ax.set_ylabel(r'$\phi\ [{\rm Mpc}^{-3}\,{\rm dex}^{-1}]$')
    ax.text(0.95, 0.93, rf'$z = {z:.2f}$', transform=ax.transAxes, ha='right', va='top')
    ax.legend(fontsize=8.5, loc='lower left')
    ax.tick_params(labelbottom=False)
    rax.axhline(0.0, color='0.6', lw=0.7, zorder=0)
    rax.set_ylim(-1.0, 1.0)
    rax.set_yticks([-0.5, 0, 0.5])
    rax.set_ylabel(r'$\log_{10}$ ratio')
    rax.set_xlabel(r'$\log_{10}((m_{\rm ICS} + m_{\star,\rm BCG})\ [{\rm M}_\odot])$')
    save(fig, 'fig5_bcg_ics_z1')


def _mf_clock_lines(ax, rax, data, snap_z):
    """BCG + ICS mass function of all haloes for the shortest clock, thin dash-dot
    in each model's colour, at the snapshot nearest snap_z."""
    for name in FIG2_CLOCK_RUNS:
        if name not in data:
            continue
        R = data[name]
        r = R['snaps'][snap_near(R, snap_z)]
        n_h = mf_bcg_ics(r)
        if n_h is None:
            continue
        p = n_h.sum(axis=0) / R['hdr']['volume'] / MF_BW
        cen = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])[:p.size]
        g = p > 0
        ax.plot(cen[g], p[g], color='k', ls=FIG2_CLOCK_LS[name], lw=1.3, zorder=2)
        if REFERENCE in data:                          # strip: over SAGE16 at its fiducial clock, all haloes
            R0 = data[REFERENCE]
            n0 = mf_bcg_ics(R0['snaps'][snap_near(R0, snap_z)]).sum(axis=0)
            n1 = n_h.sum(axis=0)
            m = min(n0.size, n1.size)
            r = ratio(n1[:m], n0[:m])
            r = np.where((n1[:m] < MF_MIN_N) | (n0[:m] < MF_MIN_N), np.nan, r)
            rax.plot(cen[:m], np.log10(r), color='k', ls=FIG2_CLOCK_LS[name], lw=1.2)


def plot_2_ics_mf(data):
    """Rows: redshifts; left column the ICS mass function, right column the BCG + ICS
    mass function of the same host-mass bins."""
    print('Figure 2: ICS and BCG + ICS mass functions')
    names = [n for n in MAIN if n in data]
    ref = REFERENCE if REFERENCE in data else None
    R0 = data[names[0]]
    snaps = []
    for zt in MF_TARGET_Z[::2]:
        s_ = snap_near(R0, zt)
        if s_ not in snaps:
            snaps.append(s_)
    nrows = len(snaps)
    fig = plt.figure(figsize=(9.0, 3.05 * nrows))
    outer = fig.add_gridspec((nrows + 1) // 2, 1, hspace=0.06)
    blocks = [outer[k].subgridspec(2, 2, hspace=0.07, wspace=0.05) for k in range((nrows + 1) // 2)]
    for i, snap in enumerate(snaps):
        for col, kind in enumerate(('ics', 'bi')):
            ax, rax = main_and_strip(fig, blocks[i // 2][i % 2, col])
            _mf_panel(ax, rax, data, names, ref, snap, kind)
            if kind == 'bi':
                _mf_clock_lines(ax, rax, data, redshift(R0, snap))
            ax.set_yscale('log')
            ax.set_xlim(5.5, 13.6)
            ax.set_ylim(1e-6, 1e-1)
            ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
            ax.text(0.95, 0.93, rf'$z = {redshift(R0, snap):.2f}$', transform=ax.transAxes,
                    ha='right', va='top', fontsize=14)
            for a_ in (ax, rax):                       # printed at ~0.7 of its size
                a_.tick_params(labelsize=13)
            if i == 0:
                ax.set_title('ICS' if kind == 'ics' else 'BCG + ICS', fontsize=15)
            rax.axhline(0.0, color='0.6', lw=0.7, zorder=0)
            rax.set_ylim(-1.5, 2.0)
            rax.set_yticks([-1, 0, 1])
            if col == 0:
                ax.set_ylabel(r'$\phi\ [{\rm Mpc}^{-3}\,{\rm dex}^{-1}]$', fontsize=15)
                rax.set_ylabel(r'$\log_{10}$ ratio', fontsize=12)
            else:
                ax.tick_params(labelleft=False)
                rax.tick_params(labelleft=False)
            if i == nrows - 1:
                rax.set_xlabel(r'$\log_{10}(m_{\rm ICS}\ [{\rm M}_\odot])$' if kind == 'ics' else
                               r'$\log_{10}((m_{\rm ICS} + m_{\star,\rm BCG})\ [{\rm M}_\odot])$',
                               fontsize=15)
            elif i % 2 == 0:
                rax.tick_params(labelbottom=False)
    handles = [Line2D([], [], color=c, lw=1.5, alpha=0.55 if i == 0 else 1.0,
                      label=l + (' (not converged)' if i == 0 else ''))
               for i, (c, l) in enumerate(zip(MF_HALO_COLOURS, MF_HALO_LABELS))]
    handles += [Line2D([], [], color='k', lw=0.8, label='all haloes')]
    handles += [Line2D([], [], color='0.3', lw=1.5, ls=RUNS[n][2], label=label(n)) for n in names]
    handles += [Line2D([], [], color='k', lw=1.3, ls=FIG2_CLOCK_LS[n],
                       label=label(n) + ', all haloes') for n in FIG2_CLOCK_RUNS if n in data]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=10.5,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.8, columnspacing=0.9, frameon=False)
    fig.subplots_adjust(bottom=0.105, top=0.975)
    save(fig, 'fig2_ics_mass_function')


# ========================== FIGURE 3: BCG GROWTH ==========================

def to_mvir(mdef, z):
    """Mvir / M_mdef at redshift z for an NFW halo of concentration BCG_C."""
    from colossus.cosmology import cosmology
    from colossus.halo import mass_defs
    cosmology.setCosmology('planck15')
    mvir, _, _ = mass_defs.changeMassDefinition(1e14, BCG_C, z, mdef, 'vir')
    return mvir / 1e14


# The observed mass range in log10 Mvir: the model in the f_ICS vs mass panels
# is drawn only inside it.
_lm = [lmvir(e) for e in ICL_CAT if e['m'] is not None]
OBS_LM = (min(_lm), max(_lm))


def bcg_growth(R, o, nboot=1000, seed=1):
    """Median main-progenitor mass (the BCG, or the BCG and its ICS) at z_lo over
    that at z_hi (ratio of medians, as the observations compare sample medians),
    its bootstrap 16-84th, N.  Haloes are picked by mass at z = 0, or by the
    progenitor's halo mass at z_hi."""
    s_hi, s_lo = snap_near(R, o['z_hi']), snap_near(R, o['z_lo'])
    p_hi, p_lo = R['prog'][s_hi], R['prog'][s_lo]
    s_sel = R['z0'] if o['select'] == 'z0' else s_hi
    k = to_mvir(o['mdef'], redshift(R, s_sel))
    halo = R['prog'][s_sel]['mvir']
    sel = (halo >= o['mass'][0] * k) & (halo < o['mass'][1] * k) & (p_hi['m'] > 0) & (p_lo['m'] > 0)
    n = int(sel.sum())
    zz = (redshift(R, s_hi), redshift(R, s_lo))
    if n < BCG_MIN:
        return np.nan, (np.nan, np.nan), n, zz
    ics = o['what'] != 'BCG'
    a = (p_lo['m'] + ics * p_lo['ics'])[sel]
    b = (p_hi['m'] + ics * p_hi['ics'])[sel]
    idx = np.random.default_rng(seed).integers(0, n, size=(nboot, n))
    boot = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)
    return np.median(a) / np.median(b), tuple(np.percentile(boot, (16, 84))), n, zz


BCG_RUNS = MAIN + BETA_RUNS            # the report gives the beta runs' growth too


def bcg_track(R, o, ics, z_max=2.1, nboot=500, seed=1):
    """Median main-progenitor mass (the BCG, with its ICS if *ics*) at each
    snapshot over that at z = 0, for the haloes *o* selects; bootstrap 16-84th."""
    s_hi = snap_near(R, o['z_hi'])
    s_sel = R['z0'] if o['select'] == 'z0' else s_hi
    k = to_mvir(o['mdef'], redshift(R, s_sel))
    halo = R['prog'][s_sel]['mvir']
    p0 = R['prog'][R['z0']]
    sel = (halo >= o['mass'][0] * k) & (halo < o['mass'][1] * k) \
        & (R['prog'][s_hi]['m'] > 0) & (p0['m'] > 0)
    n = int(sel.sum())
    snaps = [s for s in sorted(R['prog']) if redshift(R, s) <= z_max]
    if n < BCG_MIN:
        return None
    idx = np.random.default_rng(seed).integers(0, n, size=(nboot, n))
    b = (p0['m'] + ics * p0['ics'])[sel]
    z, g, lo, hi = [], [], [], []
    for s in snaps:
        a = (R['prog'][s]['m'] + ics * R['prog'][s]['ics'])[sel]
        boot = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)
        z.append(redshift(R, s))
        g.append(np.median(a) / np.median(b))
        lo.append(np.percentile(boot, 16))
        hi.append(np.percentile(boot, 84))
    o_ = np.argsort(z)
    return tuple(np.asarray(v)[o_] for v in (z, g, lo, hi)) + (n,)


def _bcg_obs(ax, o, anchor, ms=15):
    """The observations for panel *o*: its star, and in the BCG panel the
    segments (growth from z_lo), each starting from *anchor* (z, median) at z_lo."""
    y = 1.0 / o['factor']
    yerr = None if o['lo'] is None else [[y - 1.0 / o['hi']], [1.0 / o['lo'] - y]]
    ax.errorbar([o['z_hi']], [y], yerr=yerr, fmt='*', color='k', ms=ms, mec='white',
                mew=0.8, capsize=0, zorder=OBS_Z, label=o['label'])
    for pt in BCG_POINTS:
        if pt['panel'] != o['what']:
            continue
        f, z = np.asarray(pt['factor']), np.asarray(pt['z'])
        y = 1.0 / f
        if 'err' in pt:
            e = np.asarray(pt['err'])
            yerr = [y - 1.0 / (f + e), 1.0 / (f - e) - y]
        else:
            yerr = None
        kw = dict(mfc='none', mec='0.35', mew=1.0) if pt.get('sim') else dict(mec='white', mew=0.6)
        ax.errorbar(z, y, yerr=yerr, fmt=pt['marker'], color='0.35', ms=6, capsize=0, zorder=OBS_Z,
                    label=pt['label'], **kw)
        if pt.get('limit') == 'lower':           # m(z) / m(0) at least y: arrow up
            ax.errorbar(z, y, yerr=[np.zeros_like(y), 0.15 * y], lolims=True, fmt='none',
                        color='0.35', capsize=3, zorder=OBS_Z)
    if o['what'] != 'BCG' or anchor is None:
        return
    for sg in BCG_SEGMENTS:
        y0 = np.exp(np.interp(sg['z_lo'], anchor[0], np.log(anchor[1])))
        f = np.asarray(sg['factor'])
        lo = f - np.asarray(sg['err']) if 'err' in sg else np.asarray(sg['lo'])
        hi = f + np.asarray(sg['err']) if 'err' in sg else np.asarray(sg['hi'])
        y, zh = y0 / f, np.asarray(sg['z_hi'])
        ax.plot(np.r_[sg['z_lo'], zh], np.r_[y0, y], color='0.35', lw=0.8, zorder=OBS_Z - 1)
        ax.errorbar(zh, y, yerr=[y - y0 / hi, y0 / lo - y], fmt=sg['marker'],
                    color='0.35', ms=6, mec='white', mew=0.6, capsize=0, zorder=OBS_Z,
                    label=sg['label'])
        if sg.get('limit') == 'lower':           # growth at least f: m(z_hi) at most y
            ax.errorbar(zh, y, yerr=[0.15 * y, np.zeros_like(y)], uplims=True, fmt='none',
                        color='0.35', capsize=3, zorder=OBS_Z)
        ax.plot([sg['z_lo']], [y0], 'o', color='0.35', ms=3, zorder=OBS_Z)



# ========================== HALO-BY-HALO COPIES ==========================
# The same figures with every halo (or every BCG track) drawn; the medians are
# drawn over them (not over the BCG tracks).  On big boxes the reductions keep a random HALO_PER_BIN
# haloes per 0.1 dex of Mvir.

PTS_ALPHA = (0.9, 0.15)              # point alpha from the sparsest to the densest: fainter where they pile up


def _pts(ax, x, y, colour):
    """Haloes as points, each with an alpha set by the number density around it
    (its cell of a grid over the points, on a log scale; the grid has ~sqrt(N)/2
    cells a side, 8 to 40, so a few points are not each alone in a cell)."""
    from matplotlib.colors import to_rgba
    if x.size == 0:
        return
    nbins = int(np.clip(np.sqrt(x.size) / 2, 8, 40))
    h, xe, ye = np.histogram2d(x, y, bins=nbins)
    i = np.clip(np.digitize(x, xe) - 1, 0, nbins - 1)
    j = np.clip(np.digitize(y, ye) - 1, 0, nbins - 1)
    n = np.log10(h[i, j])
    t = n / n.max() if n.max() > 0 else np.ones_like(n)
    rgba = np.tile(to_rgba(colour), (x.size, 1))
    rgba[:, 3] = PTS_ALPHA[0] + (PTS_ALPHA[1] - PTS_ALPHA[0]) * t
    ax.scatter(x, y, s=3 if x.size > 5000 else 5, c=rgba, lw=0, rasterized=True)


def _even(r, n_max=1500, width=0.1, seed=0):
    """Haloes to draw: at most n_max per *width* dex of Mvir, picked at random,
    so the scatter shows the spread at each mass at the same density everywhere;
    the medians use every stored halo."""
    k = np.floor(r['h_lmv'] / width).astype(int)
    order = np.random.default_rng(seed).permutation(k.size)
    ks = k[order]
    o = np.argsort(ks, kind='stable')
    ks = ks[o]
    rank = np.arange(ks.size) - np.searchsorted(ks, ks, side='left')
    keep = np.zeros(k.size, bool)
    keep[order[o[rank < n_max]]] = True
    return keep


def _median_line(ax, x, y, edges, n_min, **kw):
    c = 0.5 * (edges[:-1] + edges[1:])
    k = np.digitize(x, edges) - 1
    m = np.array([np.median(y[k == i]) if (k == i).sum() >= n_min else np.nan
                  for i in range(len(c))])
    ax.plot(c, m, **kw)



# ========================== MODEL MATCHED TO THE OBSERVATIONS ==========================
# Each observed system gets model analogues at the output nearest its redshift:
# haloes within CAT_TOL dex of its mass (converted to Mvir), the N nearest for a
# stack of N, or all haloes in the range for a sample.

def h_bcg(r):
    """BCG stellar mass of each stored halo: written by the reduction, or rebuilt
    for groups and clusters (stored in full, in the order of their per-halo
    arrays) from the BCG share; nan below groups in older reductions."""
    if 'h_bcg' in r:
        return r['h_bcg'].astype(float)
    out = np.full(r['h_lmv'].size, np.nan)
    tot = r['h_ics'].astype(float) / r['h_f'].astype(float)
    lc = np.log10(CLUSTER_LO)
    for key, sel in (('gr', (r['h_lmv'] >= lc - 1) & (r['h_lmv'] < lc)),
                     ('cl', r['h_lmv'] >= lc)):
        if sel.sum() == len(r['bcgshare_' + key]):
            out[sel] = r['bcgshare_' + key] * tot[sel]
    return out


def analogues(R, e, kind='f'):
    """f_ICS (kind 'f') or ICS / (ICS + BCG) (kind 'bcg') of the model analogues
    of catalogue entry *e* (None if too few, or if it has no usable mass)."""
    if e['m'] is None:
        return None
    snap = snap_near(R, e['z'])
    r = R['snaps'][snap]
    k = to_mvir(e['mdef'], redshift(R, snap))
    lmv = r['h_lmv']
    if 'mrange' in e:
        sel = np.flatnonzero((lmv >= np.log10(e['mrange'][0] * k)) &
                             (lmv < np.log10(e['mrange'][1] * k)))
    else:
        d = np.abs(lmv - np.log10(e['m'] * k))
        if 'n' in e:
            sel = np.argsort(d)[:e['n']]
            sel = sel[d[sel] < 3 * CAT_TOL]
        else:
            sel = np.flatnonzero(d < CAT_TOL)
    if e.get('mbcg') and 'h_bcg' in r and sel.size > CAT_MIN:
        # best match: the haloes whose BCG is within BCG_TOL dex of the
        # published one, or the CAT_MIN nearest in BCG mass if fewer are
        with np.errstate(divide='ignore'):
            db = np.abs(np.log10(r['h_bcg'][sel]) - np.log10(e['mbcg']))
        o = np.argsort(db)
        sel = sel[o[:max(int((db < BCG_TOL).sum()), CAT_MIN)]]
    if kind == 'bcg':
        ics = r['h_ics'][sel].astype(float)
        v = ics / (ics + h_bcg(r)[sel])
        v = v[np.isfinite(v)]
        return v if v.size >= CAT_MIN else None
    if sel.size < CAT_MIN:
        return None
    return r['h_f'][sel]


# Space-telescope (JWST / Euclid) observations are drawn in gold.
SPACE_PAPERS = ('Joo+26', 'Ellien+25')
SPACE_COLOUR = '#c9a000'
CENTRAL_COLOUR = 'darkorange'   # Fig. 1: the central galaxy's stars


def obs_colour(p, colour):
    return SPACE_COLOUR if p in SPACE_PAPERS else colour


LEGEND_FIRST = ('Montes & Trujillo 18', 'Ko & Jee 18', 'Jim\u00e9nez-Teja+18, 22')


def legend_order(mk):
    """Papers in legend order: the long labels (LEGEND_FIRST) at the top."""
    return [p for p in LEGEND_FIRST if p in mk] + [p for p in mk if p not in LEGEND_FIRST]


def _cat_markers():
    papers = list(dict.fromkeys(e['paper'] for e in ICL_CAT))
    return {p: OBS_MARKERS[i % len(OBS_MARKERS)] for i, p in enumerate(papers)}


def _cat_model(data, names):
    """Per catalogue entry: log Mvir, z and, per run, the analogues' median f,
    16-84th."""
    rows = []
    for e in ICL_CAT:
        row = dict(e, lm=lmvir(e), model={})
        for name in names:
            f = analogues(data[name], e)
            if f is not None:
                row['model'][name] = (np.median(f), *np.percentile(f, (16, 84)))
        rows.append(row)
    return rows


# ========================== NUMBERS FOR THE TEXT ==========================

def report(data):
    print('\n' + '=' * 78 + '\nNumbers for the text\n' + '=' * 78)
    lmv = np.array([lmvir(e) for e in ICL_CAT])
    fo = np.array([e['f'] for e in ICL_CAT])
    lc = np.log10(CLUSTER_LO)
    cl = np.array([is_cluster(e) for e in ICL_CAT])
    ob = {'group': np.median(fo[(lmv >= lc - 1) & (lmv < lc)]), 'cluster': np.median(fo[cl])}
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
                  f'kinematic conv. of ICS/(ICS+BCG) {np.median(kinematic_to_observed(f / (f + z0["bcgshare_" + key]))):.3f}  '
                  f'BCG share {np.median(z0["bcgshare_" + key]):.3f}')
        for zt in (1.0, 2.0):                  # cluster f_ICS at earlier times
            r = R['snaps'].get(snap_near(R, zt), {})
            f = np.asarray(r.get('fraw_cl', []), float)
            if f.size:
                print(f'  clusters at z = {redshift(R, snap_near(R, zt)):.2f}: N = {f.size}  '
                      f'median f_ICS = {np.median(f):.3f}  BCG share {np.median(r["bcgshare_cl"]):.3f}')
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
        above = centres[:phi.size][phi >= 1e-4]
        if above.size:
            print(f'  1e12-1e14 haloes: phi >= 1e-4 up to log m_ICS = {above.max():.2f}')
    if all(n in data for n in MAIN):
        print(f'\nBCG growth along the main progenitor (NFW c = {BCG_C:g} for the mass windows):')
        for o in BCG_OBS:
            for name in [n for n in BCG_RUNS if n in data]:
                g, (g16, g84), n, (zh, zl) = bcg_growth(data[name], o)
                print(f'  {o["label"]:10s} {o["what"]:9s} {name}: z {zh:.2f} -> {zl:.2f}  x{g:.2f} '
                      f'[{g16:.2f}-{g84:.2f}]  N = {n}  (observed x{o["factor"]:.2f})')


# ========================== FIGURE 3: WHAT AN OBSERVER SEES ==========================

# The model f_ICS as each comparison treats it
# (title, function of the analogues' fraction, which fraction): the Brough+24
# kinematic fraction is of the BCG + ICL stars, so the conversion takes ICS / (ICS + BCG)
VIEWS = (
    ('as the model gives it', lambda f: f, 'f'),
    ('with the Brough+24 kinematic conversion', kinematic_to_observed, 'bcg'),
)
# Kluge+21 (ApJS 252 27): the ICL share of the BCG + ICL light with their four methods,
# a surface-brightness cut (34%), the excess over a de Vaucouleurs fit (48%), a double-
# Sersic fit (52%) and a luminosity cut (71%) (their sample of 49 BCGs, log Mvir 14.5-15
# as in ICL_CAT).
KLUGE_BCG_ICL = ((0.34, 'Kluge+21, SB cut'), (0.48, 'Kluge+21, dV excess'),
                 (0.52, 'Kluge+21, double S\u00e9rsic'), (0.71, 'Kluge+21, luminosity cut'))
# Observed (BCG + ICL) share of all the stars: Gonzalez+07 (ApJ 666 147) 40% within
# r500 for M500 = 6e13-1e15 (log M500 given here, converted to Mvir in the panel);
# Kluge+21 28 +/- 17% for their clusters (log Mvir 14.5-15).
BCG_ICL_SHARE_OBS = ((0.40, None, np.log10(6e13), 15.0, 's', 'Gonzalez+07, BCG + ICL'),
                     (0.28, 0.17, 14.5, 15.0, 'D', 'Kluge+21, BCG + ICL'),
                     # Zhang+19 (ApJ 874, 165): CG + ICL, 44 +/- 17% of the light within 1 Mpc;
                     # mean mass ~2.5e14 Msun from richness (definition not stated), drawn
                     # as given; x range = mean masses of their richness bins (h = 0.7)
                     (0.44, 0.17, 14.24, 14.77, 'o', 'Zhang+19, BCG + ICL'))


def matched_residuals(data, names, view, kind='f'):
    """Per catalogue entry with analogues: (paper, log Mvir, {run: (median, 16th,
    84th) of the analogues' view(f) minus the observed f})."""
    out = []
    for e in ICL_CAT:
        lm = lmvir(e)
        if not np.isfinite(lm):
            continue
        m = {}
        for name in names:
            f = analogues(data[name], e, kind)
            if f is not None:
                d = view(f.astype(float)) - e['f']
                m[name] = (np.median(d), *np.percentile(d, (16, 84)))
        if m:
            out.append((e['paper'], lm, m))
    return out


def _residual_panel(ax, data, names, view, title, text_top=False, kind='f'):
    mk = _cat_markers()
    off = dict(zip(names, np.linspace(-0.015, 0.015, len(names))))
    rows = matched_residuals(data, names, view, kind)
    k = np.log10(to_mvir('200c', 0.1))               # Brough+24: M200c = 10^14-14.5
    for paper, lm, m in rows:
        inside = 14.0 + k <= lm < 14.5 + k           # filled: within their mass range
        for name, (d, lo, hi) in m.items():
            c = RUNS[name][1]
            ax.errorbar(lm + off[name], d, yerr=[[d - lo], [hi - d]], marker=mk[paper], ls='none',
                        ms=4.5, mfc=c if inside else 'none', mec=c, ecolor=c, mew=0.8, lw=0.5,
                        alpha=0.9 if inside else 0.45)
    for i, name in enumerate(names):
        med = np.median([m[name][0] for _, _, m in rows if name in m])
        y = 0.82 - 0.07 * i if text_top else 0.05 + 0.07 * (len(names) - 1 - i)
        ax.text(0.97, y, rf'{label(name)}: median ${med:+.2f}$', transform=ax.transAxes,
                ha='right', va='top' if text_top else 'bottom', fontsize=8, color=RUNS[name][1])
    ax.axhline(0.0, color='0.4', lw=0.8, zorder=0)
    if kind == 'bcg':                                # scatter between their methods
        ax.axhspan(-BROUGH_OBS[1], BROUGH_OBS[1], color='0.85', lw=0, zorder=-1, alpha=0.6)
    ax.axvspan(14.0 + k, 14.5 + k, color='0.92', lw=0, zorder=-1)
    ax.set_xlim(12.4, 15.7)
    ax.set_ylim(-0.35, 0.75)
    ax.set_title(title, fontsize=9.5)


def _bcg_ics_fraction(R):
    """Per stored halo at z0: log Mvir, f_ICS, m_ICS / (m_ICS + m*,BCG) and the
    BCG's share of all the halo's stars.  Without per-halo BCG masses (older
    reductions), the haloes above BCG_TRACK_LO are matched by Mvir to the BCGs
    kept for the growth figure; the rest get nan."""
    r = R['snaps'][R['z0']]
    ics = r['h_ics'].astype(float)
    if 'h_bcg' in r:
        bcg = r['h_bcg'].astype(float)
    else:
        tp = r['tr_prog']
        lt = np.log10(tp['mvir']).astype(np.float32)
        o = np.argsort(lt)
        i = np.clip(np.searchsorted(lt[o], r['h_lmv']), 0, lt.size - 1)
        hit = lt[o][i] == r['h_lmv']
        bcg = np.where(hit, tp['m'][o][i], np.nan)
    with np.errstate(all='ignore'):
        fb = ics / (ics + bcg)
        share = bcg * r['h_f'] / ics
    return r['h_lmv'], r['h_f'], fb, share


def _definitions_panel(ax, data, names):
    edges = MVIR_BINS
    c = 0.5 * (edges[:-1] + edges[1:])
    for name in names:
        lmv, f, fb, share = _bcg_ics_fraction(data[name])
        k = np.digitize(lmv, edges) - 1
        for y, ls, lw in ((f, '-', 1.5), (fb, ':', 1.5), (f + share, '--', 1.3)):
            med = np.array([np.nanmedian(y[k == i]) if np.isfinite(y[k == i]).sum() >= MIN_COUNT
                            else np.nan for i in range(c.size)])
            ax.plot(c, med, color=RUNS[name][1], ls=ls, lw=lw)
    for (y, lab), mk in zip(KLUGE_BCG_ICL, ('v', '<', '^', '>')):     # ICL / (BCG + ICL)
        ax.errorbar([14.70], [y], xerr=[0.20], fmt=mk, ms=6, mfc='white', mec='0.25',
                    ecolor='0.25', lw=1.0, label=lab, zorder=OBS_Z)
    k5 = np.log10(to_mvir('500c', 0.1))
    for (y, ey, lo, hi, mk, lab) in BCG_ICL_SHARE_OBS:       # (BCG + ICL) / all stars
        lo, hi = (lo + k5, hi + k5) if lab.startswith('Gonzalez') else (lo, hi)
        x = 14.82 if lab.startswith('Kluge') else 14.40 if lab.startswith('Zhang') else 0.5 * (lo + hi)
        ax.errorbar([x], [y], xerr=[[x - lo], [hi - x]], yerr=[ey] if ey else None,
                    fmt=mk, ms=6, color='0.25', lw=1.0, label=lab, zorder=OBS_Z)
    h = [Line2D([], [], color='0.3', ls='-', lw=2,
                label=r'$m_{\rm ICS}/(m_{\rm ICS} + m_{\star,\rm halo})$'),
         Line2D([], [], color='0.3', ls=':', lw=2,
                label=r'$m_{\rm ICS}/(m_{\rm ICS} + m_{\star,\rm BCG})$'),
         Line2D([], [], color='0.3', ls='--', lw=2,
                label=r'$(m_{\rm ICS} + m_{\star,\rm BCG})/(m_{\rm ICS} + m_{\star,\rm halo})$')]
    for x, y, t in ((13.62, 1.03, r'$m_{\rm ICS}/(m_{\rm ICS} + m_{\star,\rm BCG})$ (dotted)'),
                    (12.45, 1.03, r'BCG + ICS share (dashed)'),
                    (12.5, 0.07, r'$m_{\rm ICS}/(m_{\rm ICS} + m_{\star,\rm halo})$ (solid)')):
        ax.text(x, y, t, fontsize=8.5, color='0.2', ha='left', va='center')   # curves labelled
    hs, ls_ = ax.get_legend_handles_labels()
    opn = [i for i, l in enumerate(ls_) if any(l == k[1] for k in KLUGE_BCG_ICL)]
    fil = [i for i in range(len(ls_)) if i not in opn]
    kw = dict(loc='upper left', fontsize=7.5, labelspacing=0.25, title_fontsize=7.5,
              alignment='left', frameon=False)             # below the panel, side by side
    lg = ax.legend([hs[i] for i in opn], [ls_[i] for i in opn], bbox_to_anchor=(0.02, -0.17),
                   title=r'open: ICL/(BCG + ICL), compare with dotted', **kw)
    ax.add_artist(lg)
    ax.legend([hs[i] for i in fil], [ls_[i] for i in fil], bbox_to_anchor=(0.52, -0.17),
              title=r'filled: (BCG + ICL)/all stars, compare with dashed', **kw)
    ax.set_xlim(12.4, 15.7)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel('fraction of stars')
    ax.set_title('definitions of the ICS fraction, and the BCG + ICS share', fontsize=9.5)


# Brough+24 (MNRAS 528 771): mock observations of their simulated clusters give
# a mean observed ICL fraction of 0.13 +/- 0.05 (Table 3), against a mean
# kinematic fraction of 0.65 +/- 0.13 (Section 4.1); Eq. 1 is fitted to these.
BROUGH_KIN, BROUGH_OBS = (0.65, 0.13), (0.13, 0.05)


def _conversion_panel(ax, data, names):
    """The Brough+24 conversion f_obs(f_kin), with the model and observed
    cluster ranges: every f_kin above ~0.4 lands in a narrow band of f_obs."""
    x = np.linspace(0, 1, 201)
    ax.plot(x, kinematic_to_observed(x), color='k', lw=1.3, zorder=5)
    obs = np.array([e['f'] for e in ICL_CAT if is_cluster(e)])
    lo, med, hi = np.percentile(obs, (16, 50, 84))
    ax.axhspan(lo, hi, color='0.85', zorder=0, lw=0)
    ax.axhline(med, color='0.5', lw=0.9, ls='--', zorder=1)
    ax.text(0.02, med + 0.006, 'observed clusters', fontsize=7.5, color='0.35')
    for name in names:
        r = data[name]['snaps'][data[name]['z0']]
        cl = r['h_lmv'] >= np.log10(CLUSTER_LO)
        ics = r['h_ics'][cl].astype(float)
        f = ics / (ics + h_bcg(r)[cl])                # of BCG + ICS, as the kinematic fraction
        a, m, b = np.percentile(f, (16, 50, 84))
        ax.axvspan(a, b, color=RUNS[name][1], alpha=0.2, lw=0, zorder=0)
        ax.axvline(m, color=RUNS[name][1], ls=RUNS[name][2], lw=1.3, zorder=2)
    ax.errorbar([BROUGH_KIN[0]], [BROUGH_OBS[0]], xerr=[BROUGH_KIN[1]], yerr=[BROUGH_OBS[1]],
                fmt='o', mfc='white', mec='k', ecolor='k', ms=6, lw=0.9, zorder=6)
    h = [Line2D([], [], color='k', lw=1.3, label='Brough+24 conversion'),
         Line2D([], [], marker='o', mfc='white', mec='k', ls='none',
                label='Brough+24 simulated clusters'),
         Line2D([], [], color=RUNS['SAGE16'][1], ls=RUNS['SAGE16'][2], lw=1.3, label='SAGE16 clusters (median)'),
         Line2D([], [], color=RUNS['SAGE26'][1], ls=RUNS['SAGE26'][2], lw=1.3, label='SAGE26 clusters (median)')]
    ax.legend(handles=h, loc='upper left', fontsize=7.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.4)
    ax.set_xlabel(r'$f_{\rm kin}$, or $m_{\rm ICS}/(m_{\rm ICS}+m_{\star,{\rm BCG}})$')
    ax.set_ylabel(r'$f_{\rm obs}$')
    ax.set_title('the Brough+24 kinematic conversion', fontsize=9.5)


def plot_3_observer(data):
    """One column, in the order of Sec. 4.1: the conversion, then the residuals
    unchanged and converted and the definitions, joined on one Mvir axis."""
    print('Figure 3: what an observer would see')
    names = [n for n in MAIN if n in data]
    fig = plt.figure(figsize=(5.4, 9.4))
    gs = fig.add_gridspec(2, 1, height_ratios=(1, 2.3), hspace=0.15,
                          top=0.975, bottom=0.045, left=0.16, right=0.97)
    ax0 = fig.add_subplot(gs[0])
    _conversion_panel(ax0, data, names)
    ax0.set_title('(a) ' + ax0.get_title(), fontsize=ax0.title.get_fontsize())
    low = gs[1].subgridspec(2, 1, hspace=0.0, height_ratios=(1, 1.25))
    axes = [fig.add_subplot(low[0])]
    axes += [fig.add_subplot(low[1], sharex=axes[0])]
    for ax, (title, view, kind), top in zip(axes[:1], VIEWS, (False,)):
        _residual_panel(ax, data, names, view, title, text_top=top, kind=kind)
        ax.set_ylabel(r'$f_{\rm ICS,\,analogues} - f_{\rm ICL,\,observed}$')
        ax.set_ylim(-0.35, 0.85)
        ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    _definitions_panel(axes[1], data, names)
    axes[1].set_ylim(0.0, 1.3)
    axes[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for ax, letter in zip(axes, ('(b)', '(c)')):
        t = letter + ' ' + ax.get_title()
        ax.set_title('')
        ax.text(0.5, 0.97, t, transform=ax.transAxes, ha='center', va='top', fontsize=9)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlim(12.4, 15.7)
    axes[1].set_xlabel(r'$\log_{10}(M_{\rm vir}\ [{\rm M}_\odot])$')
    h = [Line2D([], [], marker='o', ls='none', mfc='none', mec=RUNS[n][1], label=label(n))
         for n in names]
    axes[0].legend(handles=h, loc='lower left', fontsize=8)          # clear of the panel titles
    save(fig, 'fig3_observer')


# ========================== MORE NUMBERS FOR THE TEXT ==========================

# Growth factors of the matched samples quoted in the text: clusters picked by
# their mass at z = 0 (M200c, converted to Mvir), the BCG alone.
#   Lidman+12: x1.8 +/- 0.3 between z = 0.9 and 0.2, M200c = 0.84e15 (+/- 0.15 dex, ours).
#   Lin+13: x2.3 between z = 1.5 and 0.5, M200c = 2.5-4.5e14.
GROWTH_SAMPLES = (
    dict(label='Lidman+12', what='BCG', z_hi=0.9, z_lo=0.2, factor=1.8, select='z0', mdef='200c',
         mass=(0.84e15 / 10 ** 0.15, 0.84e15 * 10 ** 0.15)),
    dict(label='Lin+13', what='BCG', z_hi=1.5, z_lo=0.5, factor=2.3, select='z0', mdef='200c',
         mass=(2.5e14, 4.5e14)),
)


def report_round6(data):
    """Numbers that need the --refresh reductions: the share of the ICS from lost
    subhaloes (exp-ics-lost-route runs), the z = 0 stellar mass function of the
    beta runs against their fiducial run, and f_ICS of the clusters' progenitors."""
    print('\n' + '=' * 78 + '\nICS route, SMF against beta, progenitor f_ICS\n' + '=' * 78)
    for name, R in data.items():
        z0 = R['snaps'][R['z0']]
        if 'lost_share' in z0:
            print(f'{name}: share of the ICS from lost subhaloes by log Mvir (summed): ' + ', '.join(
                f'{a:.1f}: {f:.3f} (N={int(n)})' for a, f, n in z0['lost_share'] if n))
        else:
            print(f'{name}: no ICS_lost in the output (run the exp-ics-lost-route branch)')
        for zt in (1.5, 0.0):                          # how the cluster central galaxies were built
            bp = R['snaps'][snap_near(R, zt)].get('bcg_parts')
            if bp:
                print(f'{name}: cluster centrals at z = {redshift(R, snap_near(R, zt)):.2f} (N={bp["n"]}), '
                      f'median shares: disc {bp["disc"]:.2f}, merger bulge {bp["merger"]:.2f}, '
                      f'instability bulge {bp["instability"]:.2f}; sSFR {bp["ssfr"]:.2e} /yr')
        if 'acc_share' in z0:
            print(f'{name}: ICS arrived with infalling haloes (summed, median [16-84], N): ' + '; '.join(
                f'{k}: {a:.3f}, {m:.3f} [{lo:.2f}-{hi:.2f}], {N}' for k, (a, m, lo, hi, N) in z0['acc_share'].items()))
        z, f = prog_fics(R)
        print('  progenitor f_ICS: ' + ', '.join(f'z={a:.2f}: {b:.3f}' for a, b in zip(z, f)))
    # central galaxies of clusters matched to DeMaio+20 at z ~ 1.5 (M500c 1.4-5.7e14),
    # and cluster f_ICS at z ~ 1.5 and 2: the no-CGM run against SAGE26
    for name, R in data.items():
        s15 = snap_near(R, 1.5)
        r, z = R['snaps'][s15], redshift(R, s15)
        k = to_mvir('500c', z)
        sel = (r['h_lmv'] >= np.log10(1.4e14 * k)) & (r['h_lmv'] < np.log10(5.7e14 * k))
        b = h_bcg(r)[sel]
        b = b[np.isfinite(b)]
        out = [f'{name}: z = {z:.2f} DeMaio-mass clusters N = {b.size}']
        if b.size:
            out.append(f'central {np.median(b):.3g} [{np.percentile(b, 16):.3g}-{np.percentile(b, 84):.3g}]')
        for zt in (1.5, 2.0):
            rr = R['snaps'][snap_near(R, zt)]
            f = np.asarray(rr.get('fraw_cl', []), float)
            if f.size:
                out.append(f'cluster f_ICS z={redshift(R, snap_near(R, zt)):.2f}: {np.median(f):.3f} (N={f.size})')
        print('  '.join(out))
    c = 0.5 * (SMF_EDGES[:-1] + SMF_EDGES[1:])
    for name in [n for n in data if '_beta' in n or '_noCGM' in n]:
        base = name.split('_')[0]
        a, b = data[name]['snaps'][data[name]['z0']], data.get(base, {}).get('snaps', {})
        if 'smf' not in a or not b or 'smf' not in b[data[base]['z0']]:
            print(f'{name}: no SMF in the reductions (--refresh)')
            continue
        r = a['smf'] / np.maximum(b[data[base]['z0']]['smf'], 1)
        print(f'{name} / {base} z = 0 SMF: ' + ', '.join(
            f'log m* {x:.1f}: {r[np.argmin(np.abs(c - x))]:.2f}' for x in (10.0, 10.5, 11.0, 11.5, 12.0)))
        print('    galaxies above log m* 11 | 11.5 | 12: ' + ' | '.join(
            f"{int(b[data[base]['z0']]['smf'][c > x].sum())} -> {int(a['smf'][c > x].sum())}"
            for x in (11.0, 11.5, 12.0)))


TABLE_MASS_BINS = ((14.0, 14.2), (14.9, 15.1))   # "10^14" and "10^15" in the text


def report_table(data):
    """The summary table of the paper, as LaTeX rows: medians over groups and
    clusters of f_ICS, ICS/(ICS+BCG) and the (BCG+ICS) share, and the median
    log BCG, BCG + ICS, satellite and total stellar mass at Mvir = 10^14 and 10^15."""
    print('\nSummary table (groups | clusters; masses at log Mvir 14.0-14.2 and 14.9-15.1):')
    for name in data:
        r = data[name]['snaps'][data[name]['z0']]
        with np.errstate(all='ignore'):
            ics, bcg, f = (r[k].astype(float) for k in ('h_ics', 'h_bcg', 'h_f'))
            tot = ics / f                                   # ICS + all the halo's stars
            kin, share, sat = ics / (ics + bcg), (bcg + ics) / tot, tot - ics - bcg
        cells = []
        for q in (f, kin, share):
            for lo, hi in ((13.0, 14.0), (14.0, 16.0)):
                s = (r['h_lmv'] >= lo) & (r['h_lmv'] < hi)
                cells.append(f'{np.nanmedian(q[s]):.2f}')
        for q in (bcg, bcg + ics, sat, tot):
            for lo, hi in TABLE_MASS_BINS:
                s = (r['h_lmv'] >= lo) & (r['h_lmv'] < hi) & (q > 0)
                cells.append(f'{np.log10(np.median(q[s])):.2f}')
        print(f'{label(name)} & ' + ' & '.join(cells) + r' \\')


def report_mf_table(data):
    """The appendix tables: log10 phi [Mpc^-3 dex^-1] of the ICS and of the BCG + ICS
    mass functions of all haloes (as the thin grey lines of Figure 2), per MF_EDGES
    bin, for each model at the redshifts of Figure 2."""
    names = [n for n in MAIN if n in data]
    R0 = data[names[0]]
    snaps = []
    for zt in MF_TARGET_Z[::2]:
        s_ = snap_near(R0, zt)
        if s_ not in snaps:
            snaps.append(s_)
    cen = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
    for kind, title in (('ics', 'ICS'), ('bi', 'BCG + ICS')):
        cols = []
        for snap in snaps:
            for name in names:
                R = data[name]
                r = R['snaps'][snap]
                if kind == 'ics':
                    n_all = r['mf'][len(MF_HALO_COLOURS)].astype(float)
                else:
                    n_h = mf_bcg_ics(r)
                    n_all = np.full(cen.size, np.nan) if n_h is None else n_h.sum(axis=0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    cols.append(np.log10(n_all / R['hdr']['volume'] / MF_BW))
        cols = np.array(cols)
        keep = np.isfinite(cols).any(axis=0) & (cen >= 5.5)
        print(f'\n{title} mass function table (all haloes; columns: ' + ', '.join(
            f'z={redshift(R0, s):.2f} {n}' for s in snaps for n in names) + '):')
        for j in np.flatnonzero(keep):
            print(f'{cen[j]:.3f} & ' + ' & '.join(f'{c:.2f}' if np.isfinite(c) else '--'
                                                  for c in cols[:, j]) + r' \\')


# BCG + ICS within 100 kpc, as Contini & Gu (2020, ApJ 901, 128) do it: the ICS follows an
# NFW profile with c_ICS = gamma c_DM, truncated at R200c; the BCG lies within 100 kpc.
# c_DM from Diemer & Joyce (2019) via COLOSSUS (ours).  Compared with DeMaio+20 (MNRAS 491,
# 3751, Chabrier): r < 100 kpc at z = 0.40, log M* = 0.37 log(M500c / 2e14) + 11.92 (their
# Fig. 4), and the z ~ 1.5 clusters of M500c = 1.4-5.7e14 Msun.
M100_GAMMA = (3.0, 5.0)


def set_run_cosmology(hdr):
    """COLOSSUS cosmology of a run from its header (Omega_m, Omega_Lambda, h, baryon fraction).
    sigma8 and n_s, which the header does not carry, come from the COLOSSUS cosmology
    closest in (Omega_m, h)."""
    from colossus.cosmology import cosmology
    om, h = hdr['omega_m'], hdr['hubble_h']
    near = min(cosmology.cosmologies, key=lambda k: (cosmology.cosmologies[k]['Om0'] - om) ** 2 +
               (cosmology.cosmologies[k]['H0'] / 100 - h) ** 2)
    base = cosmology.cosmologies[near]
    fb = hdr.get('baryon_frac', np.nan)
    params = dict(flat=abs(om + hdr['omega_l'] - 1) < 1e-3, H0=100 * h, Om0=om, Ode0=hdr['omega_l'],
                  Ob0=fb * om if np.isfinite(fb) else base['Ob0'], sigma8=base['sigma8'], ns=base['ns'])
    cosmology.addCosmology('run', **params)
    return cosmology.setCosmology('run')


def report_m100(data):
    """Model BCG + ICS within 100 kpc against DeMaio+20."""
    from colossus.halo import mass_adv
    mu = lambda y: np.log1p(y) - y / (1 + y)
    print('\nBCG + ICS within 100 kpc (Contini & Gu 2020 profile) against DeMaio+20:')
    for name, R in data.items():
        hh = R['hdr']['hubble_h']
        set_run_cosmology(R['hdr'])
        for zt in (0.4, 1.55):
            s_ = snap_near(R, zt)
            z, r = redshift(R, s_), R['snaps'][s_]
            sel = r['h_lmv'] >= 13.9
            if not sel.any():
                print(f'  {name} z={z:.2f}: no clusters')
                continue
            mv = 10 ** r['h_lmv'][sel].astype(float) * hh
            _, r200, c200 = mass_adv.changeMassDefinitionCModel(mv, z, 'vir', '200c', c_model='diemer19')
            m500, _, _ = mass_adv.changeMassDefinitionCModel(mv, z, 'vir', '500c', c_model='diemer19')
            m500 = m500 / hh
            x = np.minimum(100.0 / (r200 / hh), 1.0)
            b, i = r['h_bcg'][sel].astype(float), r['h_ics'][sel].astype(float)
            out = []
            for g in M100_GAMMA:
                m = b + i * mu(g * c200 * x) / mu(g * c200)
                if zt < 1:
                    w = (m500 >= 1e14) & (m500 < 1e15)
                    res = np.median(np.log10(m[w]) - (0.37 * np.log10(m500[w] / 2e14) + 11.92))
                    out.append(f'gamma {g:.0f}: x{10 ** res:.2f} of the relation (N={w.sum()})')
                else:
                    w = (m500 >= 1.4e14) & (m500 < 5.7e14)
                    out.append(f'gamma {g:.0f}: {np.median(m[w]):.2g} (N={w.sum()})')
            print(f'  {name} z={z:.2f}: ' + '; '.join(out))


def report_fates(data):
    """Merged against disrupted satellites, summed over the output snapshots."""
    print('Destroyed satellites at the output snapshots (merged | disrupted, '
          'fraction disrupted by number and by stellar mass), per log10 m* bin:')
    for name in MAIN:
        if name not in data:
            continue
        fs = [r['fate'] for r in data[name]['snaps'].values() if r.get('fate') is not None]
        if not fs:
            print(f'  {name}: no mergeType in the reductions (re-reduce with --refresh)')
            continue
        t = np.sum(fs, axis=0)
        cells = []
        for k in range(FATE_EDGES.size - 1):
            nm, nd = t[0, 0, k], t[1, 0, k]
            mm, md = t[0, 1, k], t[1, 1, k]
            fn = nd / (nm + nd) if nm + nd else np.nan
            fm = md / (mm + md) if mm + md else np.nan
            cells.append(f'{FATE_EDGES[k]:.0f}-{FATE_EDGES[k + 1]:.0f}: {nm:.0f} | {nd:.0f} '
                         f'({fn:.2f} by N, {fm:.2f} by m*)')
        N = t[:, 0].sum(axis=1); M = t[:, 1].sum(axis=1)
        print(f'  {name}: ' + '; '.join(cells) +
              f'; all: {N[1] / N.sum():.2f} by N, {M[1] / M.sum():.2f} by m*')


def report_more(data):
    print('\n' + '=' * 78 + '\nMore numbers for the text\n' + '=' * 78)
    for name, R in data.items():
        print(f'\n{label(name)}')
        ss = sorted(R['snaps'], key=lambda s: redshift(R, s))
        print('  median f_ICS by z (clusters N | groups N): ' + ', '.join(
            f'z={redshift(R, s):.2f}: {R["snaps"][s]["f_cl"][0, 1]:.3f} ({R["snaps"][s]["n_cl"]}) | '
            f'{R["snaps"][s]["f_gr"][0, 1]:.3f} ({R["snaps"][s]["n_gr"]})' for s in ss))
        z0 = R['snaps'][R['z0']]
        tot = np.median(z0['bcgshare_cl'] + z0['fraw_cl'])
        print(f'  clusters, BCG + ICS share of all stars: median {tot:.3f}')
        lmv, f, fb, share = _bcg_ics_fraction(R)
        for a, b in ((13, 14), (13.5, 14), (14, 15.5)):
            g = (lmv >= a) & (lmv < b)
            print(f'  log Mvir {a}-{b}: median ICS/(ICS + BCG) = {np.nanmedian(fb[g]):.3f} '
                  f'({np.isfinite(fb[g]).sum()} haloes), BCG share {np.nanmedian(share[g]):.3f}, '
                  f'f_ICS = {np.median(f[g]):.3f}')
        centres = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
        for s in ss:
            mf = R['snaps'][s]['mf']
            pk = ['-' if mf[b].sum() == 0 else f'{centres[np.argmax(mf[b])]:.2f}' for b in range(3)]
            print(f'  ICS MF peak (log m_ICS) at z={redshift(R, s):.2f}, by halo bin: ' + ' / '.join(pk))
    print('\nBCG growth of the matched samples (BCG alone, ratio of medians, bootstrap 16-84th):')
    for o in GROWTH_SAMPLES:
        for name in data:
            g, (g16, g84), n, (zh, zl) = bcg_growth(data[name], o)
            print(f'  {o["label"]:10s} {name:15s}: z {zh:.2f} -> {zl:.2f}  x{g:.2f} '
                  f'[{g16:.2f}-{g84:.2f}]  N = {n}  (observed x{o["factor"]:g})')
    names = [n for n in MAIN if n in data]
    print('\nModel analogues minus observed ICL fraction (median over systems; groups = '
          'log Mvir < 14 | clusters):')
    k = np.log10(to_mvir('200c', 0.1))
    for title, view, kind in VIEWS:
        rows = matched_residuals(data, names, view, kind)
        for name in names:                           # within the Brough+24 mass range
            v = np.array([m[name][0] for _, lm, m in rows
                          if name in m and 14.0 + k <= lm < 14.5 + k])
            if v.size:
                print(f'    {name} in range: N = {v.size}  median {np.median(v):+.3f}  '
                      f'std {v.std():.3f}')
        out = []
        for name in names:
            d = np.array([(lm, m[name][0]) for _, lm, m in rows if name in m])
            if d.size:
                gr, cl = d[d[:, 0] < 14, 1], d[d[:, 0] >= 14, 1]
                out.append(f'{name} {np.median(d[:, 1]):+.3f} ({len(d)} systems; '
                           f'{np.median(gr) if gr.size else np.nan:+.3f} | '
                           f'{np.median(cl) if cl.size else np.nan:+.3f})')
        print(f'  {title}: ' + '; '.join(out))


# ========================== THE RUNS (par files and SLURM array) ==========================
# --make-runs writes one par file per run from the miniUchuu templates, makes the
# output directories and writes a SLURM array that runs them all.  Each run writes
# only what this script reads: the snapshots nearest NEEDED_Z (plus z = 0.19, the
# fallback before z = 0), the fields below, no histories, no Mentari, compressed,
# over the full volume.  The binary must include the ICS_lost field, and write
# ICS_accrete when OutputFields names it (both on the ics-lost-output branch).
PAR_TEMPLATES = {'SAGE26': 'input/miniuchuu.par', 'SAGE16': 'input/miniuchuu_vanilla.par'}
RUN_SNAPS = (48, 44, 39, 34, 32, 27, 23, 17, 13, 10, 9)    # miniUchuu, if its snapshot list is not found
RUN_FIELDS = ('StellarMass', 'IntraClusterStars', 'ICS_lost', 'ICS_accrete', 'Mvir', 'Type',
              'CentralGalaxyIndex', 'GalaxyIndex', 'mergeType',
              'BulgeMass', 'MergerBulgeMass', 'InstabilityBulgeMass', 'SfrDisk', 'SfrBulge')
RUN_COMMON = dict(FirstFile='000', LastFile='511', OutputFormat='sage_hdf5',
                  SaveFullSFH=0, SaveFullMH=0, SaveFullICS=0,
                  MentariSEDOn=0, MentariOutput=0, MentariICSOn=0,
                  DarkSAGEMode=0, DustySAGEMode=0, CompressOutputOn=1,
                  OutputFields=','.join(RUN_FIELDS))
RUN_EXTRA = {'SAGE26_noCGM': dict(CGMrecipeOn=0)}          # Paper I's toggle, no recalibration
VANILLA_EXTRA = dict(FeedbackReheatingEpsilon='3.0')        # every SAGE16 run, whatever its template says
SLURM_FILE = 'run_paper3.slurm'
# The two full Millennium runs use the miniUchuu templates (the same models) with the
# Millennium simulation in place of miniUchuu: its cosmology, particle mass, box and the
# 512 tree files in MILL_SIM_DIR (as in the NT Millennium par file).  RadioModeEfficiency
# is 0.08 h in both models, so it is scaled by h.
MILL_SNAPS = (63, 55, 48, 42, 41, 36, 32, 27, 24, 21, 18)  # Millennium, if its snapshot list is not found
MILL_SIM = dict(Omega='0.25', OmegaLambda='0.75', BaryonFrac='0.17', Hubble_h='0.73',
                PartMass='0.0860657', BoxSize='500', LastSnapShotNr='63',
                FirstFile='0', LastFile='511', NumSimulationTreeFiles='512',
                TreeName='trees_063', TreeType='lhalo_binary')
MILL_SIM_DIR = '/fred/oz004/simulations/Millennium'       # the full Millennium trees on NT
MILL_SNAP_LIST = 'millennium.alist'
SLURM_HEAD = '''#!/bin/bash
#SBATCH --job-name=SAGE26_miniUchuu_ICS_paper
#SBATCH --array=0-{last}
#SBATCH --ntasks=64
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1GB
#SBATCH --time=02:00:00

module purge
ml restore basic

cd "$SLURM_SUBMIT_DIR"

# List of config files to run (written by plotting/paper3_plots.py --make-runs)
CONFIG_FILES=(
{configs}
)

CONFIG_FILE=${{CONFIG_FILES[$SLURM_ARRAY_TASK_ID]}}
if [[ -z "$CONFIG_FILE" || ! -f "$CONFIG_FILE" ]]; then
  echo "No config for array index $SLURM_ARRAY_TASK_ID" >&2
  exit 1
fi

# SAGE writes into OutputDir but does not create it
OUTPUT_DIR=$(awk '$1 == "OutputDir" {{print $2}}' "$CONFIG_FILE")
mkdir -p "$OUTPUT_DIR"

export OMP_NUM_THREADS=1
echo "Running SAGE on $SLURM_NTASKS ranks with config: $CONFIG_FILE (output: $OUTPUT_DIR)"

srun ./sage "$CONFIG_FILE"
'''


def _par_keys():
    """The parameter names this SAGE26 accepts (from its source), or None."""
    src = 'src/core_read_parameter_file.c'
    if not os.path.exists(src):
        return None
    import re
    return {k.lower() for k in re.findall(r'REG\("([A-Za-z0-9_]+)"', open(src).read())}


def par_value(template, key):
    """The value of *key* in a par file (first occurrence), or None."""
    for line in open(template).read().splitlines():
        w = line.split()
        if w and w[0] == key and len(w) > 1:
            return w[1]
    return None


def snaps_for(template, values, fallback):
    """The output snapshots nearest NEEDED_Z and the one before the last, from the run's
    own snapshot list (scale factors, as SAGE reads them) up to its last snapshot;
    *fallback* if the list is not found."""
    path = values.get('FileWithSnapList') or par_value(template, 'FileWithSnapList')
    last = values.get('LastSnapShotNr') or par_value(template, 'LastSnapShotNr') or par_value(template, 'LastSnapshotNr')
    if not path or not os.path.exists(path):
        print(f'warning: snapshot list {path} not found; using {fallback}')
        return fallback
    a = np.loadtxt(path, ndmin=1)
    a = a[:int(last) + 1] if last else a
    z = 1.0 / a - 1.0
    keep = {int(np.argmin(np.abs(z - t))) for t in NEEDED_Z}
    keep.add(z.size - 2)            # the snapshot before the last: the reader falls back to it
    return tuple(sorted(keep, reverse=True))   # if the trees reassign centrals at the last one


def write_par(template, path, values, snaps=RUN_SNAPS):
    """Copy *template* with each key in *values* set (existing lines replaced in
    place, new keys appended) and the snapshot list set to *snaps*."""
    left = {k.lower(): (k, v) for k, v in values.items()}       # SAGE reads keys case-blind
    out, seen = [], set()
    for line in open(template).read().splitlines():
        key = line.split()[0] if line.strip() and not line.lstrip().startswith(('%', ';')) else None
        lk = key.lower() if key else None
        if lk is not None and key != '->' and lk in seen:      # SAGE rejects a key set twice
            out.append('% ' + line)
            continue
        seen.add(lk)
        if key == '->':
            line = '-> ' + ' '.join(map(str, snaps))
        elif key == 'NumOutputs':
            line = f'NumOutputs        {len(snaps)}'
        elif lk in left:
            line = f'{key:<27} {left.pop(lk)[1]}'
        out.append(line)
    if left:
        out += ['', '% set by plotting/paper3_plots.py --make-runs']
        out += [f'{k:<27} {v}' for k, v in left.values()]
    with open(path, 'w') as f:
        f.write('\n'.join(out) + '\n')


def make_runs(par_dir='input/paper3'):
    """Par files, output directories and the SLURM array for every run in RUNS."""
    for t in PAR_TEMPLATES.values():
        if not os.path.exists(t):
            sys.exit(f'missing template {t} (run from the SAGE26 root)')
    sim_dir = os.path.join(MILL_SIM_DIR, '')
    for f in ('trees_063.0', MILL_SNAP_LIST):
        if not os.path.exists(sim_dir + f):
            print(f'warning: {sim_dir + f} not found (MILL_SIM_DIR)')
    known = _par_keys()
    os.makedirs(par_dir, exist_ok=True)
    configs = []
    for name in RUNS:
        model, beta = name.split('_')[0], RUNS[name][3]
        mill = name.endswith('_Millennium')
        values = dict(RUN_COMMON, OutputDir=BIG_DIRS[name], MergerTimeFactor=f'{beta:.1f}',
                      **RUN_EXTRA.get(name, {}), **(VANILLA_EXTRA if model == 'SAGE16' else {}))
        template = PAR_TEMPLATES[model]
        if mill:                                      # the full Millennium simulation instead
            values.update(MILL_SIM, SimulationDir=sim_dir, FileWithSnapList=sim_dir + MILL_SNAP_LIST)
            eff, h0 = par_value(template, 'RadioModeEfficiency'), par_value(template, 'Hubble_h')
            if eff and h0:                            # 0.08 h in both models
                values['RadioModeEfficiency'] = f'{float(eff) * float(MILL_SIM["Hubble_h"]) / float(h0):.4f}'
        unknown = sorted(k for k in values if k.lower() not in known) if known is not None else []
        if unknown:
            sys.exit(f'{name}: this SAGE26 does not know {unknown}')
        path = os.path.join(par_dir, ('' if mill else 'miniuchuu_') + f'{name.lower().replace(".", "")}.par')
        write_par(template, path, values, snaps_for(template, values, MILL_SNAPS if mill else RUN_SNAPS))
        os.makedirs(BIG_DIRS[name], exist_ok=True)
        configs.append(path)
        print(f'{name:16s} {path}  ->  {BIG_DIRS[name]}')
    with open(SLURM_FILE, 'w') as f:
        f.write(SLURM_HEAD.format(last=len(configs) - 1,
                                  configs='\n'.join(f'  "{c}"' for c in configs)))
    print(f'wrote {SLURM_FILE}: sbatch {SLURM_FILE}, then '
          f'python3 plotting/paper3_plots.py --box big --refresh')


# ========================== FIGURE 4: THE SATELLITES THAT BUILD THE ICS ==========================

# Satellites destroyed in the interval before an output snapshot are written there with
# mergeType = 4 (disrupted into the ICS), their stellar mass, infallMvir and CentralMvir (the
# FoF host).  The microUchuu runs (same particle mass as miniUchuu) are used.
SOURCES_DIRS = {'SAGE16': './output/paper3/sage16/', 'SAGE26': './output/paper3/sage26/'}
SOURCES_HOSTS = (('groups', 1e13, 1e14), ('clusters', 1e14, 1e18))


def read_disrupted(d):
    """Stellar mass, host Mvir and infall particle number of every disrupted satellite
    written at the output snapshots of the run in d (masses in Msun)."""
    ms, mh, npart, nloss = [], [], [], []
    for fp in sorted(glob.glob(os.path.join(d, 'model_*.hdf5'))):
        with h5.File(fp, 'r') as f:
            sim = f['Header/Simulation'].attrs
            conv, pm = 1e10 / sim['hubble_h'], sim['particle_mass']
            for k in (k for k in f if k.startswith('Snap_')):
                g = f[k]
                if g['StellarMass'].shape[0] == 0:
                    continue
                sel = g['mergeType'][:] == 4
                ms.append(g['StellarMass'][:][sel] * conv)
                mh.append(g['CentralMvir'][:][sel] * conv)
                npart.append(g['infallMvir'][:][sel] / pm)
                nloss.append(g['Len'][:][sel])          # last snapshot with a subhalo
    return np.concatenate(ms), np.concatenate(mh), np.concatenate(npart), np.concatenate(nloss)


def _share_above(x, w):
    i = np.argsort(x)
    x, w = x[i], w[i]
    return x, 1 - np.cumsum(w) / w.sum() + w / w.sum()


def plot_4_sources(data=None):
    """Share of the ICS of groups and clusters deposited by satellites above a given
    stellar mass (a) and infall particle number (b)."""
    print('Figure 4: the satellites that build the ICS')
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.6), gridspec_kw=dict(wspace=0.22))
    fig.subplots_adjust(bottom=0.17, left=0.07, right=0.98, top=0.96)
    for name, d in SOURCES_DIRS.items():
        if not glob.glob(os.path.join(d, 'model_*.hdf5')):
            print(f'  {name}: no output in {d}')
            continue
        ms, mh, npart, nloss = read_disrupted(d)
        for k, (t, lo, hi) in enumerate(SOURCES_HOSTS):
            sel = (mh >= lo) & (mh < hi) & (ms > 0)
            m, n_, nl = ms[sel], np.maximum(npart[sel], 1), np.maximum(nloss[sel], 1)
            kw = dict(color=RUNS[name][1], ls=RUNS[name][2], lw=1.7 if k else 1.1, alpha=1 if k else 0.55)
            axs[0].plot(*_share_above(np.log10(m), m), label=f'{name}, {t}', **kw)
            axs[1].plot(*_share_above(np.log10(n_), m), **kw)
            axs[2].plot(*_share_above(np.log10(nl), m), **kw)
            if k and name == 'SAGE26':                 # without the heaviest satellite
                keep = np.arange(m.size) != np.argmax(m)
                kw2 = dict(color=RUNS[name][1], ls=':', lw=1.7)
                axs[0].plot(*_share_above(np.log10(m[keep]), m[keep]), label=f'{name}, {t}, without heaviest', **kw2)
                axs[1].plot(*_share_above(np.log10(n_[keep]), m[keep]), **kw2)
                axs[2].plot(*_share_above(np.log10(nl[keep]), m[keep]), **kw2)
            print(f'  {name} {t}: share from >= 100 | 1000 particles at loss: '
                  f'{m[nl >= 100].sum() / m.sum():.2f} | {m[nl >= 1000].sum() / m.sum():.2f}')
            print(f'  {name} {t}: N = {sel.sum()}, share from m* > 10^10.5: {m[m >= 10 ** 10.5].sum() / m.sum():.2f},'
                  f' < 10^9: {m[m < 1e9].sum() / m.sum():.2f}; from >= 100 | 1000 particles at infall: '
                  f'{m[n_ >= 100].sum() / m.sum():.2f} | {m[n_ >= 1000].sum() / m.sum():.2f}')
    a, b = axs[0], axs[1]
    a.set_xlabel(r'$\log_{10}(m_{\star,\rm sat}\ [{\rm M}_\odot])$')
    a.set_ylabel('share of ICS from satellites above')
    a.set_xlim(8, 12.3)
    a.axvline(10.5, color='0.6', lw=0.7, ls=':')
    b.legend(*a.get_legend_handles_labels(), fontsize=8, loc='lower left')
    b.set_xlabel(r'$\log_{10}(N_{\rm p})$ at infall')
    axs[2].set_xlabel(r'$\log_{10}(N_{\rm p})$ before loss')
    for x in axs[1:]:
        x.set_xlim(0, 5.5)
        for v in (2, 3):
            x.axvline(v, color='0.6', lw=0.7, ls=':')
    for x, t in zip(axs, ('(a)', '(b)', '(c)')):
        x.set_ylim(0, 1.03)
        x.text(0.96, 0.95, t, transform=x.transAxes, ha='right', va='top')
    save(fig, 'fig4_ics_sources')


# ========================== DRIVER ==========================

FIGS = {1: (plot_1_fics,), 2: (plot_2_ics_mf,), 3: (plot_3_observer,)}   # plot_4_sources, plot_5_mf_z1: numbers for the text only


def main():
    global OUT_DIR, REDUCTIONS
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--figs', type=int, nargs='+', default=sorted(FIGS))
    p.add_argument('--replot', action='store_true', help='draw from the saved reductions only')
    p.add_argument('--refresh', action='store_true', help='re-read every run')
    p.add_argument('--box', choices=('small', 'big'), default='small',
                   help='small = microUchuu runs in output/paper3/; big = the miniUchuu (and full Millennium) runs')
    p.add_argument('--run', action='append', default=[], metavar='NAME=DIR',
                   help='override a run directory, e.g. SAGE26=/path/')
    p.add_argument('--out', default=OUT_DIR, help='directory for the figures')
    p.add_argument('--reductions', default=None,
                   help='the reductions pickle (default: <out>/paper3_reductions.pkl)')
    p.add_argument('--workers', type=int, default=WORKERS)
    p.add_argument('--make-runs', action='store_true',
                   help='write the par files, output directories and SLURM array for every run, then stop')
    a = p.parse_args()
    if a.make_runs:
        make_runs()
        return
    if a.box == 'big':
        for k, v in BIG_DIRS.items():
            RUNS[k] = (v,) + RUNS[k][1:]
        if a.out == OUT_DIR:
            a.out = './output/miniUchuu/paper3/'
    OUT_DIR = os.path.join(a.out, '')
    REDUCTIONS = a.reductions or os.path.join(OUT_DIR, 'paper3_reductions.pkl')
    for item in a.run:
        k, v = item.split('=', 1)
        if k not in RUNS:
            sys.exit(f'unknown run {k}; choose from {list(RUNS)}')
        RUNS[k] = (v,) + RUNS[k][1:]

    if a.replot:
        with open(REDUCTIONS, 'rb') as f:
            data = pickle.load(f)
        data = {k: v for k, v in data.items() if k in RUNS}
    else:
        data = load_reductions(RUNS, a.refresh, a.workers)
    if not data:
        sys.exit('No runs found.')
    setup_style()
    for n in a.figs:
        for fn in FIGS[n]:
            fn(data)
    report(data)
    report_more(data)
    report_fates(data)
    report_table(data)
    report_mf_table(data)
    report_m100(data)
    report_round6(data)


if __name__ == '__main__':
    main()
