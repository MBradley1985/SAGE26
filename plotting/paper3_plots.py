#!/usr/bin/env python
"""
paper3_plots.py -- Paper III (the intracluster stars of SAGE16 and SAGE26): the runs,
the figures and the numbers the text quotes.

The models:
  SAGE16  the SAGE16 code, sage-home/sage-model (github.com/sage-home/sage-model), run with
          its own parameter file (input/millennium.par of that repository).  Set SAGE16_DIR
          to the repository (default ../SAGE-VANILLA/sage-model next to SAGE26).
  SAGE26  this repository, with its own parameter files.
Both runs of a simulation take the simulation settings (trees, cosmology, particle mass,
baryon fraction) from the same SAGE26 parameter file, so they differ only in the model.

The simulations:
  --box small   microUchuu (the base) and mini-Millennium, run locally
  --box big     miniUchuu (the base) and Millennium, run on NT
The base simulation (Uchuu: 2.4 times finer mass resolution than Millennium) carries the main
results; the second one, the simulation both models were calibrated on, is discussed.  The Uchuu
boxes use the z = 0.02 snapshot as the present day (their last one is not used).

Figures:
  1  f_ICS against halo mass today (observed systems at z <= 0.3) and for clusters against
     redshift, with the observed ICL fractions
  2  the ICS mass function at z ~ 3, 1 and 0, split by host halo mass
  3  (a) the m_ICS-Mvir relation at z ~ 3 and today; (b) the median ICS of the main
     progenitors of present-day groups and clusters, SAGE26 over SAGE16, in both simulations
Files: ics_mass_function.txt (the base simulation) and numbers.txt (every number the text quotes).

Definitions:
  * haloes are FoF groups, found by CentralGalaxyIndex; Mvir is that of the central galaxy
  * m_ICS is summed over the halo; f_ICS = m_ICS / (m_ICS + m*,gal), m*,gal the stellar mass
    of every galaxy in the halo
  * groups 1e13 <= Mvir < 1e14 Msun, clusters Mvir >= 1e14 Msun
  * main progenitor of a present-day halo: the halo whose galaxy has the GalaxyIndex of the
    present-day central (SAGE keeps it along the main branch)

Usage (from the SAGE26 root):
    python3 plotting/paper3_plots.py --make-runs --box small   # par files + run_paper3_small.sh
    ./run_paper3_small.sh
    python3 plotting/paper3_plots.py --box small               # read the runs, draw, write the numbers
    python3 plotting/paper3_plots.py --make-runs --box big     # par files + run_paper3.slurm (NT)
    sbatch run_paper3.slurm
    python3 plotting/paper3_plots.py --box big
    python3 plotting/paper3_plots.py --box big --replot        # redraw from the saved reductions
"""

import os
import sys
import glob
import pickle
import argparse
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import h5py as h5
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

# ========================== THE RUNS ==========================

SAGE16_DIR = os.environ.get('SAGE16_DIR', os.path.join(os.path.dirname(ROOT), 'SAGE-VANILLA', 'sage-model'))
SAGE16_TEMPLATE = os.path.join(SAGE16_DIR, 'input', 'millennium.par')
MILL_DIR = '/fred/oz004/simulations/Millennium/'          # the full Millennium trees on NT
UCHUU_DIR = '/fred/oz004/simulations/uchuu_suite/'
MINIU_DIR = '/fred/oz004/msinha/simulations/uchuu_suite/U400/trees/Uchuu400Planck2016_C50/lhalo/'   # the miniUchuu trees on NT

SIMS = {
    'minimillennium': dict(label='mini-Millennium', par='input/millennium.par', present=63),
    'microuchuu': dict(label='microUchuu', par='input/microuchuu.par', present=48),
    'millennium': dict(label='Millennium', par='input/millennium.par', present=63,
                       sim=dict(SimulationDir=MILL_DIR, FileWithSnapList=MILL_DIR + 'millennium.alist',
                                FirstFile='0', LastFile='511', NumSimulationTreeFiles='512',
                                BoxSize='500')),
    'miniuchuu': dict(label='miniUchuu', par='input/miniuchuu.par', present=48,
                      sim=dict(SimulationDir=MINIU_DIR, FileWithSnapList=UCHUU_DIR + 'U400/Uchuu400_scalefactor.txt',
                               TreeName='lhalotree.bin', TreeType='lhalo_binary',
                               FirstFile='0', LastFile='511', NumSimulationTreeFiles='512')),
}
BOXES = {'small': ('microuchuu', 'minimillennium'), 'big': ('miniuchuu', 'millennium')}   # (base, second)
SIM_KEYS = ('TreeName', 'TreeType', 'SimulationDir', 'FileWithSnapList', 'FirstFile', 'LastFile',
            'NumSimulationTreeFiles', 'LastSnapShotNr', 'Omega', 'OmegaLambda', 'BaryonFrac',
            'Hubble_h', 'PartMass', 'BoxSize')
# SAGE26: only the outputs this script reads, no spectra or extra modes
SAGE26_EXTRA = dict(OutputFormat='sage_hdf5', SaveFullSFH='0', SaveFullMH='0', SaveFullICS='0',
                    MentariSEDOn='0', MentariOutput='0', MentariICSOn='0', DarkSAGEMode='0',
                    DustySAGEMode='0', CompressOutputOn='1',
                    OutputFields='StellarMass,IntraClusterStars,Mvir,Type,CentralGalaxyIndex,GalaxyIndex,mergeType')
BETA_RUNS = (4.0, 1.0, 0.5)          # SAGE26 with a longer or shorter clock, on the base simulation
BETA_LS = {4.0: (0, (6, 1.5, 1.5, 1.5, 1.5, 1.5)), 1.0: '-.', 0.5: ':'}
BETA_COL = {4.0: '#2a9d8f', 1.0: '#e76f51', 0.5: '#8c564b'}
SWITCH_RUNS = {'noFIRE': dict(FIREmodeOn='0'),   # SAGE26 with one change switched off, base simulation
               'noESF': dict(EnhancedStarFormationOn='0'), 'noCGM': dict(CGMrecipeOn='0')}
# ICS channels (ICS_disrupt, ICS_accrete; present day only). SAGE16 writes no channels and neither code is
# changed, so SAGE16 is stood in for by SAGE26 with its new physics switched off and SAGE16's feedback
# parameters ('SAGE16mode'); the saving flags leave every galaxy bit-identical.
CHANNEL_OUT = dict(SaveFullSFH='1', SaveFullICS='1',
                   OutputFields=SAGE26_EXTRA['OutputFields'] + ',ICS_disrupt,ICS_accrete')
SAGE16_MODE = dict(SFprescription='0', CGMrecipeOn='0', FIREmodeOn='0', EnhancedStarFormationOn='0',
                   FeedbackReheatingEpsilon='3.0', ReIncorporationFactor='0.15')
CHANNEL_RUNS = {'SAGE26_channels': CHANNEL_OUT, 'SAGE16mode_channels': dict(CHANNEL_OUT, **SAGE16_MODE)}
TARGET_Z = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
OUT_ROOT = 'output/paper3'
SMALL_NPROCS = 6


def runs_of(box):
    """(name, model, sim, beta) of every run of a box."""
    base, second = BOXES[box]
    out = []
    for sim in (base, second):
        out += [(f'SAGE16_{sim}', 'SAGE16', sim, 2.0, {}), (f'SAGE26_{sim}', 'SAGE26', sim, 2.0, {})]
    out += [(f'SAGE26_beta{b:g}_{base}', 'SAGE26', base, b, {}) for b in BETA_RUNS]
    out += [(f'SAGE26_{k}_{base}', 'SAGE26', base, 2.0, v) for k, v in SWITCH_RUNS.items()]
    out += [(f'{k}_{base}', 'SAGE26', base, 2.0, v) for k, v in CHANNEL_RUNS.items()]
    return out


def run_dir(name):
    return os.path.join(OUT_ROOT, name.lower().replace('.', ''), '')


def par_items(path):
    """The key-value pairs of a par file (comments dropped)."""
    out = {}
    for line in open(path):
        w = line.split('%')[0].split(';')[0].split()
        if len(w) >= 2 and not w[0].startswith('->'):
            out[w[0]] = w[1]
    return out


def snap_redshifts(snap_list):
    a = np.loadtxt(snap_list)
    return 1.0 / a - 1.0


def output_snaps(z, present):
    snaps = {present}
    for zt in TARGET_Z[1:]:
        cand = np.arange(present + 1)
        snaps.add(int(cand[np.argmin(np.abs(z[cand] - zt))]))
    return sorted(snaps, reverse=True)


def write_par(template, path, values, snaps):
    """The template with each key of values replaced (appended if absent) and the output list."""
    vals, lines = dict(values), []
    for line in open(template):
        w = line.split()
        if w and w[0].startswith('->'):
            continue
        if w and w[0] in vals:
            line = f'{w[0]:24s} {vals.pop(w[0])}\n'
            if w[0] == 'NumOutputs':
                line += '-> ' + ' '.join(str(s) for s in snaps) + '\n'
        lines.append(line if line.endswith('\n') else line + '\n')
    lines += [f'{k:24s} {v}\n' for k, v in vals.items()]
    open(path, 'w').writelines(lines)


def make_runs(box):
    par_dir = os.path.join('input', 'paper3', box)
    os.makedirs(par_dir, exist_ok=True)
    if not os.path.exists(SAGE16_TEMPLATE):
        sys.exit(f'no SAGE16 parameter file at {SAGE16_TEMPLATE}: set SAGE16_DIR')
    jobs = []
    for name, model, sim, beta, extra in runs_of(box):
        S = SIMS[sim]
        simvals = {k: v for k, v in par_items(S['par']).items() if k in SIM_KEYS}
        simvals.update(S.get('sim', {}))
        for k in ('SimulationDir', 'FileWithSnapList'):
            simvals[k] = os.path.abspath(simvals[k])
        simvals['SimulationDir'] = os.path.join(simvals['SimulationDir'], '')
        try:
            snaps = output_snaps(snap_redshifts(simvals['FileWithSnapList']), S['present'])
        except OSError:
            sys.exit(f'{name}: snapshot list {simvals["FileWithSnapList"]} not found')
        if 'SaveFullICS' in extra:                    # channel runs: the present day only
            snaps = [S['present']]
        out = os.path.abspath(run_dir(name))
        values = dict(simvals, OutputDir=os.path.join(out, ''), NumOutputs=str(len(snaps)))
        if model == 'SAGE26':
            values.update(SAGE26_EXTRA, MergerTimeFactor=f'{beta:g}', **extra)
            template, exe = S['par'], os.path.abspath('sage')
        else:
            template, exe = SAGE16_TEMPLATE, os.path.join(SAGE16_DIR, 'sage')
        path = os.path.join(par_dir, f'{name.lower().replace(".", "")}.par')
        write_par(template, path, values, snaps)
        os.makedirs(out, exist_ok=True)
        jobs.append((model, exe, path))
        print(f'{name:32s} {path} -> {out} (snapshots {snaps})')
    if box == 'small':
        script = 'run_paper3_small.sh'
        with open(script, 'w') as f:
            f.write('#!/bin/bash\n# written by plotting/paper3_plots.py --make-runs --box small\n'
                    'set -e\ncd "$(dirname "$0")"\nexport OMP_NUM_THREADS=1\n')
            for model, exe, path in jobs:      # this SAGE16 build is serial; SAGE26 uses MPI
                cmd = f'mpirun -np {SMALL_NPROCS} {exe}' if model == 'SAGE26' else exe
                f.write(f'echo "== {path}"\n{cmd} {path} > {path[:-4]}.log 2>&1\n')
        os.chmod(script, 0o755)
    else:
        script = 'run_paper3.slurm'
        with open(script, 'w') as f:
            f.write(SLURM.format(last=len(jobs) - 1, mem=MEM_PER_CPU,
                                 jobs='\n'.join(f'  "{exe} {path}"' for _, exe, path in jobs)))
    print(f'wrote {script}')


MEM_PER_CPU = '2GB'                  # the channel runs also hold per-galaxy histories
SLURM = '''#!/bin/bash
#SBATCH --job-name=paper3
#SBATCH --array=0-{last}
#SBATCH --ntasks=64
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu={mem}
#SBATCH --time=02:00:00
# written by plotting/paper3_plots.py --make-runs --box big
# Both codes need an MPI build here (SAGE16: make in SAGE16_DIR with CC=mpicc).
module purge
ml restore basic
cd "$SLURM_SUBMIT_DIR"
JOBS=(
{jobs}
)
srun ${{JOBS[$SLURM_ARRAY_TASK_ID]}}
'''

# ========================== READING THE RUNS ==========================

GROUP_LO, CLUSTER_LO = 1e13, 1e14
KEEP_LO = 10 ** 11.5                  # haloes kept individually (Msun); smaller ones only counted
TRACK_LO = 10 ** 13.5                 # present-day haloes whose main progenitors are followed
MF_EDGES = np.arange(4.5, 14.01, 0.25)
MF_BW = 0.25
HOST_EDGES = (0.0, 1e10, 1e12, 1e13, 1e14, 1e18)     # first bin: counted in the total only
FIELDS = ('StellarMass', 'IntraClusterStars', 'Mvir', 'Type', 'CentralGalaxyIndex', 'GalaxyIndex')
SMF_EDGES = np.arange(8.0, 12.61, 0.1)   # stellar mass function of all galaxies (log10 Msun)
DESTROY_HOSTS = (1e13, 1e14, 1e18)       # groups, clusters: destroyed satellites by host mass


def model_files(d):
    return sorted(f for f in glob.glob(os.path.join(d, 'model_*.hdf5'))
                  if os.path.basename(f)[6:-5].isdigit())


def read_header(d):
    files = model_files(d)
    if not files:
        return None
    with h5.File(files[0], 'r') as f:
        sim, rt = f['Header/Simulation'].attrs, f['Header/Runtime'].attrs
        h = float(sim['hubble_h'])
        hdr = dict(files=files, h=h, box=float(sim['box_size']),
                   conv=float(rt['UnitMass_in_g']) / 1.989e33 / h,
                   z=np.array(f['Header/snapshot_redshifts'][:]),
                   snaps=sorted((int(s) for s in f['Header/output_snapshots'][:]), reverse=True))
    fvp = sum(float(h5.File(fp, 'r')['Header/Runtime'].attrs['frac_volume_processed']) for fp in files)
    hdr['volume'] = (hdr['box'] / h) ** 3 * fvp          # Mpc^3
    return hdr


def haloes(g, conv):
    """Per FoF halo of one snapshot of one file: Mvir, m_ICS, m*,gal, the central's
    GalaxyIndex, and the halo of every galaxy."""
    d = {k: g[k][:] for k in FIELDS}
    mt = g['mergeType'][:] if 'mergeType' in g else None
    _, idx = np.unique(d['CentralGalaxyIndex'], return_inverse=True)
    n = idx.max() + 1
    cen = d['Type'] == 0
    mvir = np.zeros(n)
    mvir[idx[cen]] = d['Mvir'][cen] * conv
    cid = np.full(n, -1, dtype=np.int64)
    cid[idx[cen]] = d['GalaxyIndex'][cen]
    mcen = np.zeros(n)
    mcen[idx[cen]] = d['StellarMass'][cen] * conv
    chan = {k: np.bincount(idx, g[f][:], n) * conv
            for k, f in (('ics_dis', 'ICS_disrupt'), ('ics_acc', 'ICS_accrete')) if f in g}
    return dict(mvir=mvir, cid=cid, mcen=mcen, **chan,
                ics=np.bincount(idx, d['IntraClusterStars'], n) * conv,
                mgal=np.bincount(idx, d['StellarMass'], n) * conv,
                gid=d['GalaxyIndex'], gidx=idx,
                smf=np.histogram(np.log10(np.maximum(d['StellarMass'] * conv, 1e-30)), SMF_EDGES)[0],
                destroyed=destroyed(d, mt, idx, mvir, conv))


def destroyed(d, mt, idx, mvir, conv):
    """Stellar mass of the satellites flagged to merge (mergeType 1, 2) or to be disrupted (4) during
    the next snapshot interval, in groups and in clusters (SAGE writes the flag on the last output
    of a destroyed galaxy). None if the run has no mergeType."""
    if mt is None:
        return None
    out = np.zeros((len(DESTROY_HOSTS) - 1, 2))
    host = np.digitize(mvir[idx], DESTROY_HOSTS) - 1
    for j, sel in enumerate((np.isin(mt, (1, 2)), mt == 4)):
        for k in range(len(DESTROY_HOSTS) - 1):
            out[k, j] = d['StellarMass'][sel & (d['Type'] > 0) & (host == k)].sum() * conv
    return out


def reduce_file(args):
    """Everything the figures need from one output file, at every output snapshot."""
    fp, snaps, conv = args
    out = {}
    with h5.File(fp, 'r') as f:
        groups = {s: f.get(f'Snap_{s}') for s in snaps}
        H = {s: haloes(g, conv) for s, g in groups.items() if g is not None and g['Mvir'].shape[0]}
    track = None
    if snaps[0] in H:                                   # present-day haloes to follow back
        h0 = H[snaps[0]]
        sel = h0['mvir'] >= TRACK_LO
        track = dict(id=h0['cid'][sel], mvir0=h0['mvir'][sel])
    for s in snaps:
        r = dict(mf=np.zeros((len(HOST_EDGES) - 1, MF_EDGES.size - 1)))
        if s in H:
            h = H[s]
            r['smf'] = h['smf']
            if h['destroyed'] is not None:
                r['destroyed'] = h['destroyed']
            ok = h['ics'] > 0
            host = np.digitize(h['mvir'], HOST_EDGES) - 1
            for k in range(len(HOST_EDGES) - 1):
                r['mf'][k] = np.histogram(np.log10(h['ics'][ok & (host == k)]), MF_EDGES)[0]
            keep = h['mvir'] >= KEEP_LO
            r.update({k: h[k][keep].astype(np.float32) for k in ('mvir', 'ics', 'mgal', 'mcen', 'ics_dis', 'ics_acc')
                      if k in h})
            if track is not None and track['id'].size:
                pos = {g: i for i, g in enumerate(h['gid'])}
                j = np.array([pos.get(g, -1) for g in track['id']])
                hi = np.where(j >= 0, h['gidx'][np.maximum(j, 0)], -1)
                r['prog_ics'] = np.where(hi >= 0, h['ics'][np.maximum(hi, 0)], np.nan)
                r['prog_mvir'] = np.where(hi >= 0, h['mvir'][np.maximum(hi, 0)], np.nan)
        out[s] = r
    return out, track


def reduce_run(name, workers):
    hdr = read_header(run_dir(name))
    if hdr is None:
        return None
    print(f'  reading {name}: {len(hdr["files"])} files, snapshots {hdr["snaps"]}')
    jobs = [(fp, hdr['snaps'], hdr['conv']) for fp in hdr['files']]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(reduce_file, jobs))
    R = dict(hdr={k: v for k, v in hdr.items() if k != 'files'}, snaps={})
    for s in hdr['snaps']:
        rs = [p[0][s] for p in parts]
        r = dict(mf=sum(x['mf'] for x in rs) / hdr['volume'] / MF_BW)       # Mpc^-3 dex^-1
        sm = [x['smf'] for x in rs if 'smf' in x]
        if sm:
            r['smf'] = sum(sm) / hdr['volume'] / (SMF_EDGES[1] - SMF_EDGES[0])  # Mpc^-3 dex^-1
        de = [x['destroyed'] for x in rs if 'destroyed' in x]
        if de:
            r['destroyed'] = sum(de)
        for k in ('mvir', 'ics', 'mgal', 'mcen', 'prog_ics', 'prog_mvir', 'ics_dis', 'ics_acc'):
            v = [x[k] for x in rs if k in x]
            if not v and k in ('ics_dis', 'ics_acc'):
                continue
            r[k] = np.concatenate(v) if v else np.array([])
        R['snaps'][s] = r
    tr = [p[1] for p in parts if p[1] is not None]
    R['track_mvir0'] = np.concatenate([t['mvir0'] for t in tr]) if tr else np.array([])
    return R


# ========================== HELPERS ==========================

def present(R):
    return R['hdr']['snaps'][0]


def zof(R, s):
    return float(R['hdr']['z'][s])


def snap_near(R, zt):
    s = np.array(R['hdr']['snaps'])
    return int(s[np.argmin(np.abs(R['hdr']['z'][s] - zt))])


def fics(r):
    with np.errstate(invalid='ignore', divide='ignore'):
        return r['ics'] / (r['ics'] + r['mgal'])


def binned(x, y, edges, n_min=10, q=(16, 50, 84)):
    k = np.digitize(x, edges) - 1
    out = np.full((edges.size - 1, len(q)), np.nan)
    for i in range(edges.size - 1):
        v = y[(k == i) & np.isfinite(y)]
        if v.size >= n_min:
            out[i] = np.percentile(v, q)
    return out


def median_in(r, lo, hi, y=None):
    y = fics(r) if y is None else y
    s = (r['mvir'] >= lo) & (r['mvir'] < hi)
    return float(np.median(y[s])) if s.any() else np.nan, int(s.sum())


def prog_medians(R):
    """Median progenitor m_ICS of the present-day groups (10^13.5-14) and clusters, per snapshot."""
    m0 = R['track_mvir0']
    out = {}
    for lab, lo, hi in (('groups', TRACK_LO, CLUSTER_LO), ('clusters', CLUSTER_LO, 1e18)):
        sel = (m0 >= lo) & (m0 < hi)
        out[lab] = {s: float(np.nanmedian(R['snaps'][s]['prog_ics'][sel])) if sel.any() else np.nan
                    for s in R['hdr']['snaps']}
    return out


# ========================== OBSERVATIONS ==========================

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
#     M500c from MCXC (Abell 370: PSZ2; MACS J0416: Umetsu+14 Table 6, 7.0e14 Msun).
#   Ko & Jee 18 (ApJ 862 95, sec. 4.4): "> 10%" of the light within 110 kpc (a
#     lower limit, lower=True: drawn with an arrow); M500c from SZ (Brodwin+15 Table 3).
#   Joo+26 (ApJL 1002 L17; arXiv:2603.03427, sec. 3.2): XLSSC 122, mean of seven bands;
#     M200c = 2.6e14 from strong lensing (Finner+25, as quoted there).
#   Jimenez-Teja+18 (ApJ 857 79, Tables 1, 2) and de Oliveira+22 (arXiv:
#     2202.08289 = MNRAS 512 1916, Table 1; Abell 370, Abell S1063): CICLE, ICL / (ICL + members,
#     BCG a member) out to the ICL profile minimum; F814W (nearest rest V/r).
#     Mvir from Merten+15 (1e15 Msun/h) for CLASH clusters, else MCXC M500c,
#     else PSZ2 M500c (Abell 370); MACSJ0416: Umetsu+14 (ApJ 795 163, Table 6) weak-lensing
#     M_vir = 12.4e14 Msun (h = 0.7).  The Bullet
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
        ('Abell 370', 0.375, 0.048, 7.65e14), ('MACS J0416', 0.396, 0.086, 7.0e14))]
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
        ('MACSJ0416', 0.396, 0.1129, 1.24e15, 'vir'),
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

BCG_C = 5.0                          # NFW concentration for converting the quoted masses
# Published uncertainties on the ICL fractions (fraction units; (minus, plus) where asymmetric), from
# the tables cited above; Furnell+21 Table 4, Burke+15 Table 4, Burke+12 Table 3, Feldmeier+04 Table 5
# (mu_V = 26.5), Presotto+14 sec. 4.3, Montes & Trujillo 18 Table 2, Ragusa+23 Table 1 col. 10,
# Ahad+25 Table 1 (half the lower-upper range), Zibetti+05 (total), Spavone+20 sec. 4, Joo & Jee 23
# Extended Data Table 2 (r = 0.5 Mpc), Jimenez-Teja+18 Table 2, de Oliveira+22 Table 1,
# Jimenez-Teja+25 Table 2.  None given: Kluge+21 (its 0.17 is the scatter of 49 BCGs), Ko & Jee 18,
# Joo+26 (only per band), Ellien+25 (only in a figure).  Surface-brightness errors are photometric only.
_JT = 'Jim\u00e9nez-Teja+18, 22'
FERR = {
    **{('Furnell+21', n): s for n, s in zip(
        ('J0224-0508', 'J1610+5406', 'J2331+0007', 'J2329-0048', 'J1611+5416', 'J0959+0255', 'J0959+0247',
         'J1001+0225', 'J0957+0234', 'J0221-0545', 'J0221-0346', 'J0225-0414', 'J1000+0139', 'J0227-0432',
         'J0225-0440', 'J0959+0140', 'J0224-0505', 'J0959+0146'),
        (0.0009, 0.0099, 0.0010, 0.0009, 0.0006, 0.0012, 0.0017, 0.0007, 0.0007, 0.0012, 0.0008, 0.0008,
         0.0006, 0.0009, 0.0012, 0.0012, 0.0024, 0.0008))},
    **{('Burke+15', n): s for n, s in zip(
        ('Abell 383', 'Abell 209', 'Abell 1423', 'Abell 2261', 'RXJ2129', 'Abell 611', 'MS2137', 'RXJ1532',
         'RXJ2248', 'MACSJ1115', 'MACSJ1720', 'MACSJ0416', 'MACSJ0429'),
        (0.0073, 0.0077, 0.0073, 0.0078, 0.0111, 0.0023, 0.0165, 0.0017, 0.0010, 0.0029, 0.0006, 0.0010, 0.0013))},
    **{('Burke+12', n): s for n, s in zip(
        ('CL J0152', 'XLSS J0223', 'XLSS J0224', 'RCS J0439', 'MS 1054', 'RDCS J1317'),
        (0.004, 0.004, 0.004, 0.007, 0.002, 0.004))},
    ('Feldmeier+04', 'Abell 801'): 0.042, ('Feldmeier+04', 'Abell 1553'): 0.15, ('Feldmeier+04', 'Abell 1914'): 0.14,
    ('Presotto+14', 'MACS J1206'): 0.006,
    **{('Montes & Trujillo 18', n): s for n, s in zip(
        ('Abell 2744', 'MACS J0717', 'MACS J1149', 'Abell S1063', 'Abell 370', 'MACS J0416'),
        (0.031, 0.016, 0.020, 0.028, 0.017, 0.056))},
    **{('Ragusa+23', n): s for n, s in zip(
        ('Antlia', 'HCG 86', 'NGC 596/584', 'NGC 1453', 'NGC 1553', 'NGC 3100', 'NGC 3258', 'NGC 3268',
         'NGC 3379', 'NGC 3640', 'NGC 3923', 'NGC 4365', 'NGC 4636', 'NGC 4697', 'NGC 5044', 'NGC 5846',
         'NGC 6868'),
        (0.03, 0.03, 0.01, 0.01, 0.02, 0.01, 0.03, 0.03, 0.02, 0.01, 0.03, 0.02, 0.02, 0.02, 0.03, 0.03, 0.03))},
    **{('Ahad+25', f'stack {i}'): s for i, s in enumerate(
        (0.025, 0.055, 0.025, 0.05, 0.05, 0.02, 0.015, 0.04, 0.015))},
    ('Zibetti+05', '683 maxBCG'): 0.050, ('Spavone+20', 'Fornax'): 0.20,
    **{('Joo & Jee 23', n): s for n, s in zip(
        ('XMM1229', 'SPT2106', 'MOO1142', 'RDCS1252', 'MOO1014', 'SPT0205', 'XMM2235', 'SpARCS1049',
         'IDCS1426', 'JKCS041'),
        ((0.004, 0.003), (0.023, 0.021), 0.037, (0.019, 0.021), (0.030, 0.031), (0.007, 0.008),
         (0.029, 0.037), (0.029, 0.038), 0.009, (0.020, 0.013)))},
    **{(_JT, n): s for n, s in zip(
        ('Abell 383', 'Abell 611', 'MS2137', 'MACSJ1115', 'RXJ2129', 'Abell 209', 'Abell 2744', 'MACSJ0416',
         'MACSJ0717', 'MACSJ1149', 'Abell 370', 'Abell S1063'),
        (0.0533, 0.0095, 0.0280, 0.0379, 0.0753, 0.0404, 0.0118, 0.0160, 0.0360, 0.0591, 0.007, 0.031))},
    ('Jim\u00e9nez-Teja+25', 'Coma'): 0.006,
}


OBS_METHODS = (                      # observed systems are marked by how the ICL was separated
    ('surface-brightness cut', 'o', ('Feldmeier+04', 'Burke+12', 'Presotto+14', 'Burke+15', 'Furnell+21')),
    ('profile fit', 's', ('Kluge+21', 'Joo & Jee 23')),
    ('wavelets (CICLE, DAWIS)', '^', ('Jim\u00e9nez-Teja+18, 22', 'Jim\u00e9nez-Teja+25', 'Ellien+25')),
    ('other', 'D', ()),
)
OBS_TOP_ZMAX = 0.3                   # Fig. 1 top: observed systems near the present day


def to_mvir(mdef, z):
    """Mvir / M_mdef at redshift z for an NFW halo of concentration BCG_C."""
    from colossus.cosmology import cosmology
    from colossus.halo import mass_defs
    cosmology.setCosmology('planck15')
    return mass_defs.changeMassDefinition(1e14, BCG_C, z, mdef, 'vir')[0] / 1e14


def lmvir(e):
    return np.nan if e['m'] is None else np.log10(e['m'] * to_mvir(e['mdef'], e['z']))


def obs_marker(p):
    return next((m for _, m, papers in OBS_METHODS if p in papers), OBS_METHODS[-1][1])


def obs_mark(ax, e, x, k=1.0, colour='0.25'):
    xerr = None
    if 'mrange' in e and x > 5:
        lo, hi = np.log10(e['mrange'][0] * k), np.log10(e['mrange'][1] * k)
        xerr = [[x - lo], [hi - x]]
    s = FERR.get((e['paper'], e['name']))
    if s is not None and not e.get('lower'):                # the published uncertainty, thin
        lo, hi = s if isinstance(s, tuple) else (s, s)
        ax.errorbar(x, e['f'], yerr=[[lo], [hi]], ls='none', marker='none', ecolor=colour, lw=0.6,
                    alpha=0.7, zorder=49)
    ax.errorbar(x, e['f'], xerr=xerr, yerr=0.04 if e.get('lower') else None,
                lolims=bool(e.get('lower')), marker=obs_marker(e['paper']), ls='none', ms=7,
                mfc='none', mec=colour, ecolor=colour, mew=1.1, lw=0.8,
                capsize=3 if e.get('lower') else 0, zorder=50)


def obs_handles(colour='0.25', lower=True):
    h = [Line2D([], [], marker=m, ls='none', mfc='none', mec=colour, mew=0.9, label=lab)
         for lab, m, _ in OBS_METHODS]
    if lower:
        h.append(Line2D([], [], marker=r'$\uparrow$', ls='none', mec=colour, mfc=colour, ms=7,
                        label='lower limit'))
    return h


# ========================== FIGURES ==========================

COLOUR = {'SAGE16': 'purple', 'SAGE26': 'steelblue'}
LS = {'SAGE16': '--', 'SAGE26': '-'}
LW = {'SAGE16': 1.1, 'SAGE26': 2.2}      # SAGE16 thinner, so the two models separate at a glance
MF_SECOND = '#17becf'                     # Fig. 2: all haloes of the second simulation
FAINT = 0.4                               # alpha of the second simulation's lines in Figs 1 and 2
MVIR_EDGES = np.arange(11.5, 15.51, 0.25)
FICS_LABEL = r'$f_{\rm ICS} = m_{\rm ICS}/(m_{\rm ICS} + m_{\star,\rm gal})$'
MF_HOSTS = ((1, '#ff7f0e', r'$10^{10} \leq M_{\rm vir} < 10^{12}\,{\rm M}_\odot$'),
            (2, '#d62728', r'$10^{12} \leq M_{\rm vir} < 10^{13}\,{\rm M}_\odot$'),
            (3, '#2ca02c', r'groups, $10^{13} \leq M_{\rm vir} < 10^{14}\,{\rm M}_\odot$'),
            (4, '#1f77b4', r'clusters, $M_{\rm vir} \geq 10^{14}\,{\rm M}_\odot$'))
MF_VALID_LOG = 10.5                  # above this, unresolved haloes supply < 1% (checked in numbers.txt)
MF_XLIM, MF_YLIM = (10.0, 13.6), (1e-6, 3e-3)
OUT_DIR = 'output/paper3/plots/'


def setup_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Palatino', 'TeX Gyre Pagella', 'P052', 'URW Palladio L', 'STIXGeneral'],
        'mathtext.fontset': 'stix', 'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 8.5,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.dpi': 200})


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ('.pdf', '.png'):
        fig.savefig(os.path.join(OUT_DIR, name + ext))
    plt.close(fig)
    print(f'  saved {OUT_DIR}{name}.pdf')


def main_and_strip(fig, spec, ratios=(3, 1)):
    inner = spec.subgridspec(2, 1, height_ratios=ratios, hspace=0.0)
    ax = fig.add_subplot(inner[0])
    rax = fig.add_subplot(inner[1], sharex=ax)
    ax.tick_params(labelbottom=False)
    return ax, rax


def ratio_axis(rax, lo=0.3, hi=1.5, ticks=(0.4, 0.6, 1.0), label=r'$\mathcal{R}(f_{\rm ICS})$'):
    rax.set_yscale('log')
    rax.axhline(1.0, color='0.6', lw=0.7, zorder=0)
    rax.set_ylim(lo, hi)
    rax.set_yticks(ticks)
    rax.set_yticklabels([f'{t:g}' for t in ticks])
    rax.minorticks_off()
    rax.set_ylabel(label, fontsize=9)


def plot_1(D, base, fname='fig1_fICS', second=None):
    """f_ICS against halo mass today, and for clusters against redshift."""
    fig = plt.figure(figsize=(6.0, 10.2))
    gs = fig.add_gridspec(2, 1, hspace=0.12)
    ax, rax = main_and_strip(fig, gs[0])
    c = 0.5 * (MVIR_EDGES[:-1] + MVIR_EDGES[1:])
    lms = [lmvir(e) for e in ICL_CAT if e['m'] is not None]
    inside = (c >= min(lms)) & (c <= max(lms))               # the model over the observed range
    med, med2 = {}, {}
    for m in ('SAGE16', 'SAGE26'):
        R = D[f'{m}_{base}']
        r = R['snaps'][present(R)]
        p = binned(np.log10(r['mvir']), fics(r), MVIR_EDGES)
        p[~inside] = np.nan
        med[m] = p[:, 1]
        ax.fill_between(c, p[:, 0], p[:, 2], color=COLOUR[m], alpha=0.2, lw=0)
        ax.plot(c, p[:, 1], color=COLOUR[m], ls=LS[m], lw=LW[m], label=m)
        if second and f'{m}_{second}' in D:                   # the other simulation, faint
            R2 = D[f'{m}_{second}']
            p2 = binned(np.log10(R2['snaps'][present(R2)]['mvir']), fics(R2['snaps'][present(R2)]), MVIR_EDGES)
            p2[~inside] = np.nan
            med2[m] = p2[:, 1]
            ax.plot(c, p2[:, 1], color=COLOUR[m], ls=LS[m], lw=LW[m], alpha=FAINT)
    rax.plot(c, med['SAGE26'] / med['SAGE16'], color='k', lw=1.5)
    if len(med2) == 2:                                        # the other simulation's ratio, faint
        rax.plot(c, med2['SAGE26'] / med2['SAGE16'], color='k', lw=1.5, alpha=FAINT)
    for e in ICL_CAT:
        if e['m'] is not None and e['z'] <= OBS_TOP_ZMAX:
            obs_mark(ax, e, lmvir(e), k=to_mvir(e['mdef'], e['z']))
    R0 = D[f'SAGE26_{base}']
    ax.text(0.03, 0.96, rf'$z = {zof(R0, present(R0)):.2f}$', transform=ax.transAxes, va='top')
    ax.text(0.97, 0.96, rf'observed: $z \leq {OBS_TOP_ZMAX:g}$', transform=ax.transAxes,
            ha='right', va='top', fontsize=9, color='0.3')
    h = ax.get_legend_handles_labels()[0]
    if second and f'SAGE26_{second}' in D:
        h.append(Line2D([], [], color='0.3', lw=2.0, alpha=FAINT, label=f'faint: {SIMS[second]["label"]}'))
    ax.legend(handles=h, loc='upper left', bbox_to_anchor=(0.01, 0.9))
    ax.set_ylabel(FICS_LABEL)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(12.4, 15.7)
    ratio_axis(rax)
    rax.set_xlabel(r'$\log_{10}(M_{\rm vir}\ [{\rm M}_\odot])$')

    bx, rbx = main_and_strip(fig, gs[1])
    med, med2 = {}, {}
    for m in ('SAGE16', 'SAGE26'):
        R = D[f'{m}_{base}']
        z, p, ncl = [], [], []
        for s in R['hdr']['snaps']:
            r = R['snaps'][s]
            cl = r['mvir'] >= CLUSTER_LO
            z.append(zof(R, s))
            ncl.append(cl.sum())
            p.append(np.percentile(fics(r)[cl], (16, 50, 84)) if cl.sum() >= 3 else [np.nan] * 3)
        z, p = np.array(z), np.array(p)
        med[m] = p[:, 1]
        bx.fill_between(z, p[:, 0], p[:, 2], color=COLOUR[m], alpha=0.2, lw=0)
        bx.plot(z, p[:, 1], color=COLOUR[m], ls=LS[m], lw=LW[m])
        if second and f'{m}_{second}' in D:                   # the other simulation, faint
            R2 = D[f'{m}_{second}']
            z2, p2 = [], []
            for s in R2['hdr']['snaps']:
                cl = R2['snaps'][s]['mvir'] >= CLUSTER_LO
                z2.append(zof(R2, s))
                p2.append(np.median(fics(R2['snaps'][s])[cl]) if cl.sum() >= 3 else np.nan)
            med2[m] = np.array(p2)
            bx.plot(z2, p2, color=COLOUR[m], ls=LS[m], lw=LW[m], alpha=FAINT)
    rbx.plot(z, med['SAGE26'] / med['SAGE16'], color='k', lw=1.5)
    if len(med2) == 2:                                        # same trees, same snapshots in both models
        rbx.plot(z2, med2['SAGE26'] / med2['SAGE16'], color='k', lw=1.5, alpha=FAINT)
    for zz, n in zip(z, ncl):                                 # clusters at each redshift (same trees)
        if n >= 3 and zz <= 2.2:
            bx.text(max(zz, 0.0), 0.86, f'{n}', ha='left' if zz < 0.1 else 'center', va='bottom',
                    fontsize=8.5, color='0.35')
    for e in ICL_CAT:
        if e['m'] is None or lmvir(e) >= np.log10(CLUSTER_LO):
            obs_mark(bx, e, e['z'])
    bx.text(0.97, 0.96, r'clusters, $M_{\rm vir} \geq 10^{14}\,{\rm M}_\odot$', transform=bx.transAxes,
            ha='right', va='top', fontsize=9)
    bx.set_ylabel(FICS_LABEL)
    bx.set_ylim(0.0, 1.0)
    bx.set_xlim(-0.05, 2.2)
    ratio_axis(rbx)
    rbx.set_xlabel('Redshift')
    fig.legend(handles=obs_handles(), loc='upper center', bbox_to_anchor=(0.53, 0.06), ncol=3, fontsize=8.5)
    save(fig, fname)


def mf_curves(R, s):
    mf = R['snaps'][s]['mf']
    return mf, mf.sum(axis=0)


def plot_2(D, base, fname='fig2_ics_mf', second=None):
    """The ICS mass function: (a) all haloes at z ~ 3, 1 and 0; (b)-(d) split by host halo mass."""
    R16, R26 = D[f'SAGE16_{base}'], D[f'SAGE26_{base}']
    c = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
    zts = (0.0, 1.0, 3.0)
    Q = ((D[f'SAGE16_{second}'], D[f'SAGE26_{second}'])
         if second and f'SAGE16_{second}' in D and f'SAGE26_{second}' in D else None)

    def second_ratio(rax, Q, zt, k, col):
        """log10 R(phi) on the other simulation (all haloes if k is None), thin and dotted."""
        q16, q26 = Q
        a_, b_ = [mf_curves(q, snap_near(q, zt))[0 if k is not None else 1] for q in (q16, q26)]
        if k is not None:
            a_, b_ = a_[k], b_[k]
        n2 = 10 / (q16['hdr']['volume'] * MF_BW)
        ok_ = (a_ >= n2) & (b_ >= n2)
        rax.plot(c[ok_], np.log10(b_[ok_] / a_[ok_]), color=col, lw=0.9, ls=':')
        return list(np.log10(b_[ok_] / a_[ok_]))

    fig = plt.figure(figsize=(5.6, 12.0))
    gs = fig.add_gridspec(4, 1, hspace=0.08)
    n_min = 10 / (R16['hdr']['volume'] * MF_BW)                # at least 10 haloes in both
    axes, raxes, ys = [], [], [-1.05, 1.65]                    # strip range: every plotted ratio, shared
    for i in range(4):
        ax, rax = main_and_strip(fig, gs[i])
        axes.append(ax)
        raxes.append(rax)
    ax, rax = axes[0], raxes[0]                                # (a) all haloes, darker = later
    zcol = {3.0: '0.72', 1.0: '0.42', 0.0: 'k'}
    for zt in zts:
        s16, s26 = snap_near(R16, zt), snap_near(R26, zt)
        for m, R, s in (('SAGE16', R16, s16), ('SAGE26', R26, s26)):
            tot = mf_curves(R, s)[1]
            err = np.sqrt(tot * R['hdr']['volume'] * MF_BW) / (R['hdr']['volume'] * MF_BW)   # Poisson
            ax.fill_between(c, np.where(tot > 0, tot - err, np.nan), np.where(tot > 0, tot + err, np.nan),
                            color=zcol[zt], alpha=0.2, lw=0)
            ax.plot(c, np.where(tot > 0, tot, np.nan), color=zcol[zt], ls=LS[m], lw=0.8 * LW[m])
        a, b = mf_curves(R16, s16)[1], mf_curves(R26, s26)[1]
        ok = (a >= n_min) & (b >= n_min)
        rax.plot(c[ok], np.log10(b[ok] / a[ok]), color=zcol[zt], lw=1.4)
        ys += list(np.log10(b[ok] / a[ok]))
        if Q:                                                  # the other simulation: thin, dotted
            ys += second_ratio(rax, Q, zt, None, zcol[zt])
    ax.text(0.95, 0.93, '(a) all haloes', transform=ax.transAxes, ha='right', va='top')
    ax.legend(handles=[Line2D([], [], color=zcol[zt], lw=1.8, label=rf'$z = {zof(R26, snap_near(R26, zt)):.2f}$')
                       for zt in zts], loc='upper right', bbox_to_anchor=(0.99, 0.87), fontsize=9, frameon=False)
    for i, zt in enumerate(zts):                               # (b)-(d) by host halo mass
        ax, rax = axes[i + 1], raxes[i + 1]
        s16, s26 = snap_near(R16, zt), snap_near(R26, zt)
        for m, R, s in (('SAGE16', R16, s16), ('SAGE26', R26, s26)):
            mf = mf_curves(R, s)[0]
            for k, col, _ in MF_HOSTS:
                ax.plot(c, np.where(mf[k] > 0, mf[k], np.nan), color=col, ls=LS[m], lw=0.8 * LW[m],
                        alpha=0.5 if k == 1 else 1.0)
        for k, col, _ in MF_HOSTS[1:]:
            a, b = mf_curves(R16, s16)[0][k], mf_curves(R26, s26)[0][k]
            ok = (a >= n_min) & (b >= n_min)
            rax.plot(c[ok], np.log10(b[ok] / a[ok]), color=col, lw=1.4)
            ys += list(np.log10(b[ok] / a[ok]))
            if Q:
                ys += second_ratio(rax, Q, zt, k, col)
        ax.text(0.95, 0.93, '(%s) ' % 'bcd'[i] + rf'$z = {zof(R26, s26):.2f}$', transform=ax.transAxes, ha='right', va='top')
    for i, (ax, rax) in enumerate(zip(axes, raxes)):
        for a_ in (ax, rax):
            a_.axvspan(MF_XLIM[0], MF_VALID_LOG, color='0.88', lw=0, zorder=0)
        rax.axhline(0.0, color='0.6', lw=0.7, zorder=0)
        ax.set_yscale('log')
        ax.set_xlim(*MF_XLIM)
        ax.set_ylim(*MF_YLIM)
        rax.set_ylim(min(ys) - 0.15, max(ys) + 0.15)
        rax.set_yticks([-1, 0, 1])
        ax.set_yticks([1e-5, 1e-4, 1e-3])
        ax.set_ylabel(r'$\phi\ [{\rm Mpc}^{-3}\,{\rm dex}^{-1}]$')
        rax.set_ylabel(r'$\log_{10}\mathcal{R}(\phi)$', fontsize=9)
        if i == 3:
            rax.set_xlabel(r'$\log_{10}(m_{\rm ICS}\ [{\rm M}_\odot])$')
        else:
            rax.tick_params(labelbottom=False)
    h = [Line2D([], [], color=col, lw=1.6, alpha=0.5 if k == 1 else 1.0, label=lab) for k, col, lab in MF_HOSTS]
    h += [Line2D([], [], color='0.6', ls='-', lw=LW['SAGE26'], label='SAGE26'),
          Line2D([], [], color='0.6', ls='--', lw=LW['SAGE16'], label='SAGE16')]
    if Q:
        h.append(Line2D([], [], color='0.6', ls=':', lw=0.9, label=f'ratio on {SIMS[second]["label"]}'))
    h.append(Patch(color='0.88', label=r'$M_{\rm vir} < 10^{12}\,{\rm M}_\odot$ haloes: $> 1\%$ of the total'))
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.075), ncol=2, fontsize=9)
    save(fig, fname)


def plot_3(D, base, second):
    """(a) the m_ICS-Mvir relation; (b) the ICS of the main progenitors, SAGE26 / SAGE16."""
    fig = plt.figure(figsize=(11.0, 4.6))
    gs = fig.add_gridspec(1, 2, wspace=0.28)
    ax, rax = main_and_strip(fig, gs[0], (1.5, 1))
    c = 0.5 * (MVIR_EDGES[:-1] + MVIR_EDGES[1:])
    keys = []
    for zt, lw in ((0.0, 2.0), (1.0, 1.5), (3.0, 1.0)):
        med = {}
        for m in ('SAGE16', 'SAGE26'):
            R = D[f'{m}_{base}']
            r = R['snaps'][snap_near(R, zt)]
            with np.errstate(divide='ignore'):
                p = binned(np.log10(r['mvir']), np.log10(r['ics']), MVIR_EDGES, n_min=20)
            med[m] = p[:, 1]
            ax.fill_between(c, p[:, 0], p[:, 2], color=COLOUR[m], alpha=0.15, lw=0)
            ax.plot(c, p[:, 1], color=COLOUR[m], ls=LS[m], lw=lw * LW[m] / LW['SAGE26'])
        rax.plot(c, 10 ** (med['SAGE26'] - med['SAGE16']), color='k', lw=lw)
        keys.append(Line2D([], [], color='k', lw=lw, label=rf'$z = {zof(R, snap_near(R, zt)):.2f}$'))
    for a_ in (ax, rax):                                    # haloes whose ICS depends on resolution
        a_.axvspan(11.0, 12.0, color='0.92', lw=0, zorder=0)
    ax.legend(handles=[Line2D([], [], color=COLOUR[m], ls=LS[m], lw=LW[m], label=m) for m in COLOUR], loc='upper left')
    rax.legend(handles=keys, loc='lower right', fontsize=8.5)
    ax.set_ylabel(r'$\log_{10}(m_{\rm ICS}\ [{\rm M}_\odot])$')
    ax.set_xlim(11.5, 15.6)
    ax.text(0.97, 0.05, '(a)', transform=ax.transAxes, ha='right')
    ratio_axis(rax, 0.15, 1.6, (0.2, 0.3, 0.5, 1.0), r'$\mathcal{R}(m_{\rm ICS})$')
    rax.set_xlabel(r'$\log_{10}(M_{\rm vir}\ [{\rm M}_\odot])$')

    bx = fig.add_subplot(gs[1])
    for sim, ls in ((base, '-'), (second, '-.')):
        if f'SAGE16_{sim}' not in D or f'SAGE26_{sim}' not in D:
            continue
        P16, P26 = prog_medians(D[f'SAGE16_{sim}']), prog_medians(D[f'SAGE26_{sim}'])
        R = D[f'SAGE26_{sim}']
        z = np.array([zof(R, s) for s in R['hdr']['snaps']])
        for lab, col in (('groups', '#2ca02c'), ('clusters', 'k')):
            rr = [P26[lab][s] / P16[lab][s] for s in R['hdr']['snaps']]
            bx.plot(z, rr, color=col, ls=ls, lw=2.0 if ls == '-' else 1.3, marker='o' if ls == '-' else None, ms=3.5)
    SW_STYLE = {'noFIRE': dict(ls=':', lw=1.6, label='without FIRE feedback'),        # the switch-off runs
                'noESF': dict(ls='-', lw=0.9, marker='^', mfc='white', ms=4, label='without efficient star formation'),
                'noCGM': dict(ls='-', lw=0.9, marker='s', mfc='white', ms=4, label='without CGM treatment')}
    for k, st in SW_STYLE.items():
        nf = f'SAGE26_{k}_{base}'
        if nf not in D:
            continue
        P16, Pnf = prog_medians(D[f'SAGE16_{base}']), prog_medians(D[nf])
        z = np.array([zof(D[nf], s) for s in D[nf]['hdr']['snaps']])
        for lab, col in (('groups', '#2ca02c'), ('clusters', 'k')):
            bx.plot(z, [Pnf[lab][s] / P16[lab][s] for s in D[nf]['hdr']['snaps']], color=col,
                    **{q: v for q, v in st.items() if q != 'label'}, mec=col)
    bx.axhline(1.0, color='0.6', lw=0.7, zorder=0)
    bx.set_yscale('log')
    bx.set_ylim(0.15, 1.5)
    bx.set_yticks([0.2, 0.3, 0.5, 1.0])
    bx.set_yticklabels(['0.2', '0.3', '0.5', '1'])
    bx.minorticks_off()
    bx.set_xlim(-0.05, 4.1)
    bx.set_xlabel('Redshift')
    bx.set_ylabel(r'$\mathcal{R}(m_{\rm ICS})$ of the main progenitors')
    bx.text(0.97, 0.95, '(b)', transform=bx.transAxes, ha='right', va='top')
    l1 = bx.legend(handles=[Line2D([], [], color='#2ca02c', lw=2, label=r'groups, $M_{\rm vir,0} = 10^{13.5-14}\,{\rm M}_\odot$'),
                            Line2D([], [], color='k', lw=2, label='clusters')], loc='upper left')
    bx.add_artist(l1)
    mh = [Line2D([], [], color='0.3', lw=2, marker='o', ms=3.5, label=f'SAGE26, {SIMS[base]["label"]}'),
          Line2D([], [], color='0.3', lw=1.3, ls='-.', label=f'SAGE26, {SIMS[second]["label"]}')]
    mh += [Line2D([], [], color='0.3', mec='0.3', **{q: v for q, v in st.items() if q != 'label'},
                  label=f'SAGE26 {st["label"]}') for k, st in SW_STYLE.items() if f'SAGE26_{k}_{base}' in D]
    bx.legend(handles=mh, loc='lower left', fontsize=8.5)
    save(fig, 'fig3_relation_progenitors')


def plot_4(D, base):
    """f_ICS against halo mass today for SAGE26 with beta_clock = 2, 1, 0.5 and SAGE16,
    with the observed fractions."""
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    c = 0.5 * (MVIR_EDGES[:-1] + MVIR_EDGES[1:])
    lines = [(f'SAGE16_{base}', 'SAGE16', COLOUR['SAGE16'], '--', LW['SAGE16']),
             (f'SAGE26_beta4_{base}', r'SAGE26, $\beta_{\rm clock} = 4$', BETA_COL[4.0], BETA_LS[4.0], 1.6),
             (f'SAGE26_{base}', r'SAGE26, $\beta_{\rm clock} = 2$', COLOUR['SAGE26'], '-', 2.2)]
    lines += [(f'SAGE26_beta{b:g}_{base}', rf'SAGE26, $\beta_{{\rm clock}} = {b:g}$', BETA_COL[b], BETA_LS[b], 1.6)
              for b in (1.0, 0.5)]
    for name, lab, col, ls, lw in lines:
        if name not in D:
            continue
        R = D[name]
        r = R['snaps'][present(R)]
        p = binned(np.log10(r['mvir']), fics(r), MVIR_EDGES)
        if name == f'SAGE26_{base}':
            ax.fill_between(c, p[:, 0], p[:, 2], color=col, alpha=0.2, lw=0)
        ax.plot(c, p[:, 1], color=col, ls=ls, lw=lw, label=lab)
    for e in ICL_CAT:
        if e['m'] is not None and e['z'] <= OBS_TOP_ZMAX:
            obs_mark(ax, e, lmvir(e), k=to_mvir(e['mdef'], e['z']))
    l1 = ax.legend(loc='upper left', fontsize=8.5)
    ax.add_artist(l1)
    low = any(e.get('lower') and e['m'] is not None and e['z'] <= OBS_TOP_ZMAX for e in ICL_CAT)
    ax.legend(handles=obs_handles(lower=low), loc='upper right', fontsize=7.5, title=rf'observed, $z \leq {OBS_TOP_ZMAX:g}$',
              title_fontsize=7.5)
    ax.set_xlim(12.4, 15.7)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r'$\log_{10}(M_{\rm vir}\ [{\rm M}_\odot])$')
    ax.set_ylabel(FICS_LABEL)
    save(fig, 'fig4_beta_clock')


def plot_smf(D, base, second):
    """The present-day stellar mass function of both models on both simulations."""
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    c = 0.5 * (SMF_EDGES[:-1] + SMF_EDGES[1:])
    for sim, lw in ((base, 2.0), (second, 1.2)):
        for m in ('SAGE16', 'SAGE26'):
            n = f'{m}_{sim}'
            if n not in D or 'smf' not in D[n]['snaps'][present(D[n])]:
                continue
            phi = D[n]['snaps'][present(D[n])]['smf']
            ax.plot(c, np.where(phi > 0, phi, np.nan), color=COLOUR[m], ls=LS[m] if lw > 1.5 else ':', lw=lw,
                    label=f'{m}, {SIMS[sim]["label"]}')
    ax.set_yscale('log')
    ax.set_xlim(8.0, 12.5)
    ax.set_ylim(1e-6, 1e-1)
    ax.set_xlabel(r'$\log_{10}(m_\star\ [{\rm M}_\odot])$')
    ax.set_ylabel(r'$\phi\ [{\rm Mpc}^{-3}\,{\rm dex}^{-1}]$')
    ax.legend(loc='lower left', fontsize=9)
    save(fig, 'figB3_smf')


BROUGH24 = ((0.58, 0.14, 'simulated'), (0.51, 0.12, 'mock observed'))   # BCG+ICL fractions within 1 Mpc,
BROUGH24_M200C = (14.0, 14.5)                                         # 61 clusters (Brough et al. 2024)


def plot_5(D, base):
    """The fraction of the stars in the BCG and ICS together, against halo mass today."""
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    c = 0.5 * (MVIR_EDGES[:-1] + MVIR_EDGES[1:])
    lines = [(f'SAGE16_{base}', 'SAGE16', COLOUR['SAGE16'], '--', LW['SAGE16']),
             (f'SAGE26_beta4_{base}', r'SAGE26, $\beta_{\rm clock} = 4$', BETA_COL[4.0], BETA_LS[4.0], 1.4),
             (f'SAGE26_{base}', r'SAGE26, $\beta_{\rm clock} = 2$', COLOUR['SAGE26'], '-', 2.2)]
    lines += [(f'SAGE26_beta{b:g}_{base}', rf'SAGE26, $\beta_{{\rm clock}} = {b:g}$', BETA_COL[b], BETA_LS[b], 1.4)
              for b in (1.0, 0.5)]
    for name, lab, col, ls, lw in lines:
        if name not in D:
            continue
        r = D[name]['snaps'][present(D[name])]
        with np.errstate(invalid='ignore', divide='ignore'):
            f = (r['mcen'] + r['ics']) / (r['mgal'] + r['ics'])
        p = binned(np.log10(r['mvir']), f, MVIR_EDGES)
        p[c < 12.4] = np.nan
        if name in (f'SAGE16_{base}', f'SAGE26_{base}'):
            ax.fill_between(c, p[:, 0], p[:, 2], color=col, alpha=0.18, lw=0)
        ax.plot(c, p[:, 1], color=col, ls=ls, lw=lw, label=lab)
    lo, hi = (np.log10(10 ** m * to_mvir('200c', 0.0)) for m in BROUGH24_M200C)
    mid, dx = 0.5 * (lo + hi), 0.04                     # mean +/- s.d., offset so the two do not overlap
    for (f, s, lab), (mk, fc, off) in zip(BROUGH24, (('o', 'white', -dx), ('s', '0.25', dx))):
        ax.errorbar(mid + off, f, yerr=s, xerr=[[0.5 * (hi - lo) + off], [0.5 * (hi - lo) - off]],
                    fmt=mk, mfc=fc, mec='0.25', ecolor='0.25', ms=7, lw=1.0, capsize=3, zorder=5,
                    label=f'Brough et al. (2024), {lab}')
    ax.legend(loc='lower left', fontsize=8.5)
    ax.set_xlim(12.4, 15.7)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r'$\log_{10}(M_{\rm vir}\ [{\rm M}_\odot])$')
    ax.set_ylabel(r'$(m_{\rm BCG} + m_{\rm ICS})/(m_{\rm ICS} + m_{\star,\rm gal})$')
    save(fig, 'fig5_bcg_ics')


# ========================== FILES AND NUMBERS ==========================

def write_mf_file(D, bases):
    c = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
    path = os.path.join(OUT_DIR, 'ics_mass_function.txt')
    with open(path, 'w') as f:
      for base in bases:
        if f'SAGE16_{base}' not in D or f'SAGE26_{base}' not in D:
            continue
        R16, R26 = D[f'SAGE16_{base}'], D[f'SAGE26_{base}']
        f.write(f'# ICS mass function of all haloes, {SIMS[base]["label"]}: phi in Mpc^-3 dex^-1, '
                f'bins of {MF_BW} dex in log10 m_ICS [Msun].\n'
                f'# resolved = 1 above m_ICS = 10^{MF_VALID_LOG:g} Msun, where haloes of Mvir < 10^12 Msun '
                f'supply at most 1% of the total (on {SIMS[base]["label"]}).\n')
        for zt in TARGET_Z:
            s16, s26 = snap_near(R16, zt), snap_near(R26, zt)
            a, b = R16['snaps'][s16]['mf'].sum(0), R26['snaps'][s26]['mf'].sum(0)
            va, vb = R16['hdr']['volume'] * MF_BW, R26['hdr']['volume'] * MF_BW
            f.write(f'# z = {zof(R26, s26):.2f}\n# log10_mICS  phi_SAGE16  err_SAGE16  phi_SAGE26  err_SAGE26  '
                    f'resolved   (err: Poisson)\n')
            for j in np.flatnonzero((a > 0) | (b > 0)):
                f.write(f'{c[j]:6.3f}  {a[j]:.4e}  {np.sqrt(a[j] * va) / va:.4e}  {b[j]:.4e}  '
                        f'{np.sqrt(b[j] * vb) / vb:.4e}  {int(c[j] >= MF_VALID_LOG)}\n')
    print(f'  wrote {path}')


def numbers(D, base, second, out):
    """Every number the text quotes, from the base simulation unless stated."""
    lines = []
    say = lines.append
    bins = (('groups', GROUP_LO, CLUSTER_LO), ('clusters', CLUSTER_LO, 1e18))
    for sim in (base, second):
        if f'SAGE16_{sim}' not in D:
            continue
        say(f'== {SIMS[sim]["label"]}')
        for m in ('SAGE16', 'SAGE26'):
            R = D[f'{m}_{sim}']
            r = R['snaps'][present(R)]
            cells = []
            for lab, lo, hi in bins:
                f_, n = median_in(r, lo, hi)
                ics, _ = median_in(r, lo, hi, r['ics'])
                gal, _ = median_in(r, lo, hi, r['mgal'])
                cen, _ = median_in(r, lo, hi, r['mcen'])
                sat, _ = median_in(r, lo, hi, r['mgal'] - r['mcen'])
                cells.append(f'{lab} (N {n}): median f {f_:.3f}, m_ICS {ics:.3e}, m*,gal {gal:.3e}, '
                             f'BCG {cen:.3e}, satellites {sat:.3e}')
            say(f'  {m} z={zof(R, present(R)):.2f}: ' + '; '.join(cells))
        R16, R26 = D[f'SAGE16_{sim}'], D[f'SAGE26_{sim}']
        say('  median cluster f by z (SAGE16, SAGE26): ' + ', '.join(
            f'z={zof(R26, s):.2f}: {median_in(R16["snaps"][s], CLUSTER_LO, 1e18)[0]:.2f}, '
            f'{median_in(R26["snaps"][s], CLUSTER_LO, 1e18)[0]:.2f}' for s in R26['hdr']['snaps']))
        P16, P26 = prog_medians(R16), prog_medians(R26)
        for lab in ('groups', 'clusters'):
            say(f'  progenitor median m_ICS ratio S26/S16, {lab}: ' + ', '.join(
                f'z={zof(R26, s):.2f}: {P26[lab][s] / P16[lab][s]:.2f}' for s in R26['hdr']['snaps']))
        r16, r26 = R16['snaps'][present(R16)], R26['snaps'][present(R26)]
        say(f'  total ICS S26/S16 today, haloes above 10^11.5: {r26["ics"].sum() / r16["ics"].sum():.2f}')
        c = 0.5 * (MF_EDGES[:-1] + MF_EDGES[1:])
        for zt in (3.0, 1.0, 0.0):
            s = snap_near(R26, zt)
            for m, R in (('SAGE16', R16), ('SAGE26', R26)):
                mf = R['snaps'][s]['mf']
                tot = mf.sum(0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    share = (mf[0] + mf[1]) / tot
                above = c >= MF_VALID_LOG
                say(f'  z={zof(R26, s):.2f} {m}: max share of the MF from Mvir < 10^12 above 10^{MF_VALID_LOG:g}: '
                    f'{np.nanmax(np.where(above, share, np.nan)):.3f}; haloes with m_ICS > 10^11: '
                    f'{(tot[c > 11] * R["hdr"]["volume"] * MF_BW).sum():.0f}')
            a, b = R16['snaps'][s]['mf'].sum(0), R26['snaps'][s]['mf'].sum(0)
            ok = (a > 0) & (b > 0) & (c >= MF_VALID_LOG)
            say(f'  z={zof(R26, s):.2f} total MF log10(S26/S16) above 10^{MF_VALID_LOG:g}: ' +
                ' '.join(f'{c[j]:.2f}:{np.log10(b[j] / a[j]):+.2f}' for j in np.flatnonzero(ok)))
    # comparisons for the discussion (base simulation, today)
    say(f'== discussion ({SIMS[base]["label"]}, today)')
    k500 = to_mvir('500c', 0.0)
    for m in ('SAGE16', 'SAGE26'):
        R = D[f'{m}_{base}']
        r = R['snaps'][present(R)]
        m500 = r['mvir'] / k500
        s = np.abs(np.log10(m500) - 14.5) < 0.1
        f_cl = median_in(r, CLUSTER_LO, 1e18)[0]
        say(f'  {m}: m_ICS / M500c at M500c = 10^14.5 (N {s.sum()}): {np.median(r["ics"][s] / m500[s]):.4f}; '
            f'cluster median f {f_cl:.3f}, with the Brough+24 offset {f_cl - 0.09:.3f} '
            f'({f_cl - 0.13:.3f}-{f_cl - 0.05:.3f})')
    for b in BETA_RUNS:
        n = f'SAGE26_beta{b:g}_{base}'
        if n in D:
            r, r0 = D[n]['snaps'][present(D[n])], D[f'SAGE26_{base}']['snaps'][present(D[n])]
            say(f'  SAGE26 beta_clock {b:g}: median f groups {median_in(r, GROUP_LO, CLUSTER_LO)[0]:.3f}, '
                f'clusters {median_in(r, CLUSTER_LO, 1e18)[0]:.3f} (beta 2: '
                f'{median_in(r0, GROUP_LO, CLUSTER_LO)[0]:.3f}, {median_in(r0, CLUSTER_LO, 1e18)[0]:.3f}); '
                f'total ICS / beta 2: {r["ics"].sum() / r0["ics"].sum():.2f}')
    say('== referee round 1')
    for name in sorted(D):
        R = D[name]
        r = R['snaps'][present(R)]
        with np.errstate(invalid='ignore', divide='ignore'):
            fb = (r['mcen'] + r['ics']) / (r['mgal'] + r['ics'])
        lm = np.log10(r['mvir'])
        k = (lm >= 14) & (lm < 14.5)
        say(f'  {name}: median (BCG+ICS)/(ICS+m*,gal) at Mvir 10^14-14.5: {np.median(fb[k]):.2f} '
            f'[{np.percentile(fb[k], 16):.2f}, {np.percentile(fb[k], 84):.2f}]')
        de = [(zof(R, s), R['snaps'][s]['destroyed']) for s in R['hdr']['snaps']
              if 'destroyed' in R['snaps'][s] and R['snaps'][s]['destroyed'].sum() > 0]
        if de:
            tot = sum(x[1] for x in de)
            say(f'    disrupted share of destroyed satellite stellar mass (all output snapshots): '
                f'groups {tot[0, 1] / tot[0].sum():.2f}, clusters {tot[1, 1] / tot[1].sum():.2f}; by z: ' +
                ', '.join(f'z={z:.2f} {x[:, 1].sum() / max(x.sum(), 1e-30):.2f}' for z, x in de))
        if 'smf' in r:
            cc = 0.5 * (SMF_EDGES[:-1] + SMF_EDGES[1:])
            say(f'    SMF today at log m* = 9, 10, 10.5, 11, 11.5: ' +
                ', '.join(f'{np.interp(x, cc, np.log10(np.maximum(r["smf"], 1e-30))):.2f}' for x in (9, 10, 10.5, 11, 11.5)))
    say('== referee round 4')
    for sim in sorted({n.split('_')[-1] for n in D}):
        a, b = D.get(f'SAGE16_{sim}'), D.get(f'SAGE26_{sim}')
        if a is None or b is None:
            continue
        ra, rb = a['snaps'][present(a)], b['snaps'][present(b)]
        for lab, lo, hi in (('groups 10^13-14', 1e13, 1e14), ('clusters', CLUSTER_LO, 1e18)):
            q = [float(np.median(y(rb)[(rb['mvir'] >= lo) & (rb['mvir'] < hi)]) /
                       np.median(y(ra)[(ra['mvir'] >= lo) & (ra['mvir'] < hi)]))
                 for y in (lambda r: r['mcen'], lambda r: r['mgal'] - r['mcen'], lambda r: r['ics'])]
            say(f'  {sim} {lab}: median SAGE26/SAGE16 central {q[0]:.2f}, satellites {q[1]:.2f}, ICS {q[2]:.2f}')
    say('== referee round 2 (round 2 report): central, summed satellites, ICS, as medians SAGE26/SAGE16')
    A = D.get(f'SAGE16_{base}')
    for name, zts in ((f'SAGE26_noFIRE_{base}', (0.0,)), (f'SAGE26_{base}', (1.5, 2.0))):
        if A is None or name not in D:
            continue
        B = D[name]
        for zt in zts:
            ra, rb = A['snaps'][snap_near(A, zt)], B['snaps'][snap_near(B, zt)]
            for lab, lo, hi in (('groups 10^13-14', 1e13, 1e14), ('clusters', CLUSTER_LO, 1e18)):
                sa, sb = (ra['mvir'] >= lo) & (ra['mvir'] < hi), (rb['mvir'] >= lo) & (rb['mvir'] < hi)
                if sa.sum() < 10 or sb.sum() < 10:
                    continue
                q = [float(np.median(y(rb)[sb]) / np.median(y(ra)[sa]))
                     for y in (lambda r: r['mcen'], lambda r: r['mgal'] - r['mcen'], lambda r: r['ics'])]
                say(f'  {name} z={zof(B, snap_near(B, zt)):.2f} {lab} (N {sb.sum()}): '
                    f'central {q[0]:.2f}, satellites {q[1]:.2f}, ICS {q[2]:.2f}')
    nf = f'SAGE26_noFIRE_{base}'
    if nf in D:
        R = D[nf]
        say('  median cluster f without FIRE by z: ' + ', '.join(
            f'z={zof(R, s):.2f}: {median_in(R["snaps"][s], CLUSTER_LO, 1e18)[0]:.2f}' for s in R['hdr']['snaps']
            if median_in(R['snaps'][s], CLUSTER_LO, 1e18)[1] >= 10))
        P16, Pnf = prog_medians(D[f'SAGE16_{base}']), prog_medians(D[nf])
        for lab in ('groups', 'clusters'):
            say(f'  progenitor median m_ICS SAGE26 without FIRE / SAGE16, {lab}: ' +
                ', '.join(f'z={zof(D[nf], s):.2f}: {Pnf[lab][s] / P16[lab][s]:.2f}' for s in D[nf]['hdr']['snaps']))
    say('== bootstrap errors (1000 resamples) on the medians, base simulation')
    rng = np.random.default_rng(1)

    def boot(x, y=None):
        """Median of x (or ratio of medians x / y) and its bootstrap standard deviation."""
        mx = np.median(x[rng.integers(0, x.size, (1000, x.size))], axis=1)
        if y is None:
            return np.median(x), np.std(mx)
        my = np.median(y[rng.integers(0, y.size, (1000, y.size))], axis=1)
        return np.median(x) / np.median(y), np.std(mx / my)

    def inbin(r, lo, hi, v):
        return v[(r['mvir'] >= lo) & (r['mvir'] < hi)]

    R16, R26 = D[f'SAGE16_{base}'], D[f'SAGE26_{base}']
    for s_ in R26['hdr']['snaps']:
        a16, a26 = R16['snaps'][s_], R26['snaps'][s_]
        f16, f26 = inbin(a16, CLUSTER_LO, 1e18, fics(a16)), inbin(a26, CLUSTER_LO, 1e18, fics(a26))
        if f26.size >= 3:
            say(f'  cluster f z={zof(R26, s_):.2f} (N {f26.size}): SAGE16 %.3f +- %.3f, SAGE26 %.3f +- %.3f'
                % (*boot(f16), *boot(f26)))
    rows = [(base, base, None), (second, second, None), (base, base, 1.5)]
    rows += [(base, f'{k}_{base}', zt) for k in SWITCH_RUNS for zt in (None, 1.5)]
    for s16, s26, zt in rows:
        k16, k26 = f'SAGE16_{s16}', (f'SAGE26_{s26}')
        if k16 not in D or k26 not in D:
            continue
        A, B = D[k16], D[k26]
        sa = snap_near(A, zt) if zt else present(A)
        sb = snap_near(B, zt) if zt else present(B)
        for lab, lo, hi in bins:
            a, b = A['snaps'][sa], B['snaps'][sb]
            cells = [boot(inbin(b, lo, hi, b[q] if q != 'sat' else b['mgal'] - b['mcen']),
                          inbin(a, lo, hi, a[q] if q != 'sat' else a['mgal'] - a['mcen']))
                     for q in ('mcen', 'sat', 'ics')]
            m16 = [np.median(inbin(a, lo, hi, a[q] if q != 'sat' else a['mgal'] - a['mcen']))
                   for q in ('mcen', 'sat', 'ics')]
            say(f'  Table 1 {k26} z={zof(B, sb):.2f} {lab}: R(BCG), R(sat), R(ICS) = ' +
                ', '.join('%.2f +- %.2f' % c for c in cells) +
                '; SAGE16 medians (BCG, sat, ICS) = ' + ', '.join('%.3g' % m for m in m16))
    say('== Fig 3a at z~3: haloes per Mvir bin (bins drawn need >= 20 in each model)')
    for m in ('SAGE16', 'SAGE26'):
        R = D[f'{m}_{base}']
        r = R['snaps'][snap_near(R, 3.0)]
        n, _ = np.histogram(np.log10(r['mvir']), MVIR_EDGES)
        say(f'  {m} z={zof(R, snap_near(R, 3.0)):.2f}: ' + ', '.join(
            f'{lo:.2f}: {k}' for lo, k in zip(MVIR_EDGES[:-1], n) if k))
    say('== SAGE26 with one change switched off: median cluster f and central galaxy mass, against SAGE16 and SAGE26')
    for k in ('SAGE16', 'SAGE26') + tuple(f'SAGE26_{x}' for x in SWITCH_RUNS):
        R = D.get(f'{k}_{base}')
        if R is None:
            continue
        cells = []
        for s_ in R['hdr']['snaps']:
            r = R['snaps'][s_]
            f_ = inbin(r, CLUSTER_LO, 1e18, fics(r))
            if f_.size >= 10:
                mc = inbin(r, CLUSTER_LO, 1e18, r['mcen'])
                cells.append(f'z={zof(R, s_):.2f}: f %.3f +- %.3f, BCG %.2e' % (*boot(f_), np.median(mc)))
        say(f'  {k}: ' + '; '.join(cells))
    c16, c26 = f'SAGE16mode_channels_{base}', f'SAGE26_channels_{base}'
    if c16 in D and c26 in D:
        say('== ICS channels today (ICS_disrupt: disrupted into this halo; ICS_accrete: brought in by '
            'infalling haloes), SAGE16 mode = SAGE26 with its new physics off and SAGE16 feedback')
        a, b = D[c16]['snaps'][present(D[c16])], D[c26]['snaps'][present(D[c26])]
        p16 = R16['snaps'][present(R16)]
        for lab, lo, hi in bins:
            fa, fp = median_in(a, lo, hi)[0], median_in(p16, lo, hi)[0]
            say(f'  {lab}: median f SAGE16 mode {fa:.3f} against public SAGE16 {fp:.3f}')
            share = [inbin(x, lo, hi, x['ics_acc']).sum() / inbin(x, lo, hi, x['ics']).sum() for x in (a, b)]
            say(f'    accreted share of the summed ICS: SAGE16 mode {share[0]:.2f}, SAGE26 {share[1]:.2f}')
            for q, nm in (('ics', 'all'), ('ics_dis', 'disrupted'), ('ics_acc', 'accreted')):
                xa, xb = inbin(a, lo, hi, a[q]), inbin(b, lo, hi, b[q])
                say(f'    {nm}: summed SAGE26 / SAGE16 mode {xb.sum() / xa.sum():.2f}')
    text = '\n'.join(lines) + '\n'
    print(text)
    with open(out, 'w') as f:
        f.write(text)


# ========================== MAIN ==========================

def main():
    global OUT_DIR, OUT_ROOT
    p = argparse.ArgumentParser(description='Paper III runs, figures and numbers')
    p.add_argument('--box', choices=('small', 'big'), default='small')
    p.add_argument('--make-runs', action='store_true', help='write the par files and the run script, then stop')
    p.add_argument('--replot', action='store_true', help='draw from the saved reductions')
    p.add_argument('--add', action='store_true', help='reduce only the runs missing from the saved reductions')
    p.add_argument('--out', default=None, help='directory for figures, files and reductions')
    p.add_argument('--runs', default=OUT_ROOT, help='directory holding the run outputs')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    OUT_ROOT = a.runs
    if a.make_runs:
        make_runs(a.box)
        return
    base, second = BOXES[a.box]
    OUT_DIR = os.path.join(a.out or os.path.join(OUT_ROOT, f'plots_{a.box}'), '')
    pkl = os.path.join(OUT_DIR, 'paper3_reductions.pkl')
    if a.replot:
        D = pickle.load(open(pkl, 'rb'))
    else:
        D = pickle.load(open(pkl, 'rb')) if a.add else {}
        for name, *_ in runs_of(a.box):
            if name in D:
                continue
            R = reduce_run(name, a.workers)
            if R is None:
                print(f'  {name}: no output in {run_dir(name)}')
            else:
                D[name] = R
        os.makedirs(OUT_DIR, exist_ok=True)
        pickle.dump(D, open(pkl, 'wb'))
    for m in ('SAGE16', 'SAGE26'):
        if f'{m}_{base}' not in D:
            sys.exit(f'{m}_{base} is needed')
    setup_style()
    plot_1(D, base, second=second)
    plot_2(D, base, second=second)
    plot_3(D, base, second)
    plot_4(D, base)
    plot_5(D, base)
    if f'SAGE16_{second}' in D and f'SAGE26_{second}' in D:      # the second simulation (appendix)
        plot_1(D, second, 'figB1_fICS_second')
        plot_2(D, second, 'figB2_ics_mf_second')
    plot_smf(D, base, second)
    write_mf_file(D, (base, second))
    numbers(D, base, second, os.path.join(OUT_DIR, 'numbers.txt'))


if __name__ == '__main__':
    main()
