#!/bin/bash
# The allresults plotting scripts as an MPI batch job, NT, for outputs too big for a login node
# (Uchuu, Shin-Uchuu: ~2 TB each).
#
# Submit from the SAGE26 directory, with what you would give the scripts on the command line:
#   sbatch run_allresults.slurm output/uchuu
#   sbatch run_allresults.slurm output/uchuu -s 48 -o output/uchuu/plots
#
# SCRIPTS picks which scripts run, in order (default: local history):
#   sbatch --export=ALL,SCRIPTS="local" run_allresults.slurm output/uchuu
# compare takes its own options from COMPARE_ARGS (none: the models in MODELS at the top of
# plotting/allresults-compare.py). Its figures have the same names as local's and history's,
# so give it its own output directory:
#   sbatch --export=ALL,SCRIPTS=compare,COMPARE_ARGS="--model output/uchuu Uchuu --model output/miniuchuu miniUchuu -o output/compare_uchuu" run_allresults.slurm
#
# MPI, as SAGE26 runs: every task takes its own run of the model_N.hdf5 files (whole files,
# split so each task has about the same number of galaxies) and reads them one at a time,
# adding each file's share to every figure's running totals before the next is read; task 0
# combines the totals and draws. So a task's memory is about one file's galaxies, whatever
# the size of the run.
#
# Within a file each snapshot is read once and every figure uses it before the next.
#
# The job has 1 CPU.
# local: 1 task, with ALLRESULTS_READERS (default 6) reader processes beside it that read the
# next piece while it works on this one. Measured on NT: 82-92% CPU.
# history: HISTORY_TASKS (default 4) tasks sharing the one CPU, each reading its own files,
# readers off. Measured on NT compute nodes (Dec 2026, Shin-Uchuu files not read before):
# history's 11 fields lie scattered through each file, and each file sits on one storage server
# that gives ~14 MB/s of them however they are asked for (8 or 32 requests in flight: 14, 18
# MB/s); 4 files at once gave 31 MB/s. History's work needs ~28 MB/s to keep 1 CPU busy, so
# it reads 4 files at once. Its readers made it slower there (360 s against 174 s a file).
# Reading files front to back (129 MB/s) does not help: history needs ~10% of each file.
# Big files are read in pieces (cut between halos), so memory is set by the piece size. Size
# each run first, on the login node (reads only the file headers, a few seconds):
#   bash run_allresults.slurm --size Full_Sims/ShinUchuu
#   SCRIPTS=local bash run_allresults.slurm --size Full_Sims/Uchuu
# and submit the sbatch line it prints.
# The sacct line at the end gives each script's peak memory per task and CPU time: size the
# next run from it.
#
# Needs mpi4py in the Python used (pip install --user mpi4py, with the MPI module SAGE26 was
# built with loaded); without it a multi-task run stops at once rather than draw every figure
# in every task.
#SBATCH --job-name=SAGE26_allresults
#SBATCH --output=%x_%j.out
#SBATCH --partition=milan
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3900M
#SBATCH --time=02:00:00

if command -v module >/dev/null 2>&1; then
  module purge
  ml restore basic
fi
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# bash run_allresults.slurm --size DIR: on the login node, read the files' headers only and
# print the sbatch line with the memory and time this run needs. Files are read in pieces of
# at most ALLRESULTS_PIECE_GALAXIES (default 4e6) galaxies, so a task's memory is set by the
# largest piece. Measured on NT (Dec 2026, Shin-Uchuu local, 4e6-galaxy pieces, 12 readers):
# peak 2.72 GB for the task and its readers; each reader ~0.125 GB. So local 0.6 GB + 170 B per
# galaxy of the piece, compare (not yet measured on NT) 1.0 GB + 350 B, each + 0.15 GB per
# reader; history, without readers, 0.35 GB + 80 B per galaxy of the piece per task (measured
# on NT: 0.59 GB, 3.6e6-galaxy pieces), times HISTORY_TASKS. The timing table at the end of
# each script gives the task's and the largest reader's peak.
# Time from the values read (4 B each): local 34 fields at its snapshot, history 11 at each
# snapshot, at 12 CPU-s per GB, x1.5 (history x2: its disk only just keeps up), + 15 min.
if [[ "$1" == "--size" ]]; then
  shift
  SCRIPTS=${SCRIPTS:-"local history"} exec "${PYTHON:-python3}" - "$@" <<'PY'
import glob, math, os, sys
import h5py
d = sys.argv[1]
scripts = os.environ['SCRIPTS'].split()
files = sorted(glob.glob(os.path.join(d, 'model_[0-9]*.hdf5')))
if not files:
    sys.exit(f'no model_N.hdf5 files in {d}')
n = {}    # (file, snap) -> galaxies
for f in files:
    with h5py.File(f, 'r') as h:
        for g in h:
            if g.startswith('Snap_') and 'GalaxyIndex' in h[g]:
                n[f, int(g[5:])] = h[g]['GalaxyIndex'].shape[0]
snaps = sorted({s for _, s in n})
local = int(os.environ.get('SNAP', snaps[-1]))
piece = int(float(os.environ.get('ALLRESULTS_PIECE_GALAXIES', 4e6)))
n_local = [n.get((f, local), 0) for f in files]
n_file_max = [max(n.get((f, s), 0) for s in snaps) for f in files]
# pieces per file, as the scripts cut them: local by its snapshot, history by the largest
K_local = [max(1, math.ceil(m / piece)) for m in n_local]
K = [max(1, math.ceil(m / piece)) for m in n_file_max]
p_local = max(math.ceil(a / k) for a, k in zip(n_local, K_local))
p_any = max(math.ceil(a / k) for a, k in zip(n_file_max, K))
readers = int(os.environ.get('ALLRESULTS_READERS', 6))
ntasks = int(os.environ.get('NTASKS', 1))
htasks = int(os.environ.get('HISTORY_TASKS', 4))
mem = {'local': 600 + 150 * readers + 170e-6 * p_local,
       'history': htasks * (350 + 80e-6 * p_any),
       'compare': 1000 + 150 * readers + 350e-6 * p_any}
slack = {'local': 1.5, 'history': 2.0, 'compare': 2.0}
gb = {'local': 136e-9 * sum(n_local),               # GB of values read
      'history': 44e-9 * sum(n.values()),
      'compare': 136e-9 * sum(n_local) + 44e-9 * sum(n.values())}
need = max(mem[s] for s in scripts) * 1.15
need = int(math.ceil(need / 100.0) * 100)
hours = sum(gb[s] * slack[s] for s in scripts) * 12 / ntasks / 3600.0 + 0.25
minutes = int(math.ceil(hours * 4)) * 15
print(f'{len(files)} files; snapshots {snaps[0]}-{snaps[-1]} ({len(snaps)}); local snapshot {local}')
print(f'galaxies at snapshot {local}: {sum(n_local):.4g} (largest file {max(n_local):.4g}); '
      f'largest file at any snapshot {max(n_file_max):.4g}')
print(f'read in pieces of at most {piece:.3g} galaxies: local {sum(K_local)} (largest {p_local:.4g}), '
      f'history {sum(K)} (largest {p_any:.4g})')
for s in scripts:
    how = f'{htasks} tasks, no readers' if s == 'history' else f'per task, {readers} readers'
    print(f'  {s}: ~{mem[s] / 1000:.1f} GB ({how}); reads ~{gb[s]:.0f} GB of values, '
          f'~{gb[s] * 12 / ntasks / 60:.0f} min on {ntasks} CPU(s)')
if need > 3900:
    print(f'  {need}M is more than one CPU\'s share on NT (3900M): use fewer HISTORY_TASKS or '
          f'smaller pieces (ALLRESULTS_PIECE_GALAXIES)')
extra = '' if scripts == ['local', 'history'] else f'--export=ALL,SCRIPTS="{" ".join(scripts)}" '
tasks = '' if ntasks == 1 else f'--ntasks={ntasks} '
print(f'sbatch {tasks}--mem-per-cpu={need}M --time={minutes // 60:02d}:{minutes % 60:02d}:00 {extra}run_allresults.slurm {d}')
PY
fi

SCRIPTS=${SCRIPTS:-"local history"}
PYTHON=${PYTHON:-python3}
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1   # print progress to the log as it happens
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ALLRESULTS_READERS=${ALLRESULTS_READERS:-6}
HISTORY_TASKS=${HISTORY_TASKS:-4}
export OMPI_MCA_mpi_yield_when_idle=1   # tasks sharing a CPU give it up while they wait

if [[ $# -eq 0 && "$SCRIPTS" != "compare" ]]; then
  echo "Give the model directory or files, e.g. sbatch run_allresults.slurm output/uchuu" >&2
  exit 1
fi

status=0
for s in $SCRIPTS; do
  script=plotting/allresults-$s.py
  if [[ ! -f "$script" ]]; then
    echo "No $script" >&2
    status=1
    continue
  fi
  if [[ "$s" == "history" ]]; then
    # several tasks on the job's CPU, each reading its own files, readers off (see the top)
    echo "=== allresults-$s on $HISTORY_TASKS tasks sharing ${SLURM_CPUS_ON_NODE:-1} CPU(s) ($(date))"
    ALLRESULTS_READ_AHEAD=0 srun --ntasks="$HISTORY_TASKS" --overcommit "$PYTHON" "$script" "$@" || status=1
    echo "=== allresults-$s done ($(date))"
    continue
  fi
  echo "=== allresults-$s on ${SLURM_NTASKS:-1} tasks ($(date))"
  if [[ "$s" == "compare" ]]; then
    # shellcheck disable=SC2086
    srun "$PYTHON" "$script" $COMPARE_ARGS || status=1
  else
    srun "$PYTHON" "$script" "$@" || status=1
  fi
  echo "=== allresults-$s done ($(date))"
done
# peak memory of each script's tasks, when the accounting is there
sacct -j "$SLURM_JOB_ID" --format=JobID,NTasks,MaxRSS,AveRSS,Elapsed,TotalCPU 2>/dev/null
exit $status
