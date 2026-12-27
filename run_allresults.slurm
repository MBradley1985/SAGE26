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
# 1 task (1 CPU), with ALLRESULTS_READERS (default 12) reader processes beside it that read
# the next piece while it works on this one. Measured on NT (Dec 2026, Shin-Uchuu, local's 34
# fields): the readers read SAGE26's compressed chunks in large blocks and unpack them, ~10
# CPU-s per GB of values; the task's own work is ~4 CPU-s per GB; 12 readers delivered 118 MB/s
# even on the login node. One CPU can use only ~70 MB/s (14 CPU-s per GB), so the disk keeps it
# busy all the time. (With 4 tasks and h5py's small reads the CPUs sat at 11-14%.) More CPUs
# only pay if the disk delivers more than ~70 MB/s per CPU: NTASKS=2 with --size adds
# --ntasks=2 (the scripts split the work SAGE26's way over any number of tasks).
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
# largest piece. Measured on NT (Dec 2026, peak per task with 1 reader): Uchuu local 1.35 GB,
# Shin-Uchuu history 0.78 GB, with 4e6-galaxy pieces; each reader adds ~0.125 GB (Python,
# h5py, its read buffer: Shin-Uchuu local with 12 readers peaked at 2.68 GB). So local 0.6 GB +
# 170 B per galaxy of the piece, history 0.45 GB + 90 B, compare (not yet measured on NT)
# 1.0 GB + 350 B, each + 0.15 GB per reader.
# Time from the values read (4 B each): local 34 fields at its snapshot, history ~52 at each
# snapshot, at 14.4 CPU-s per GB on 1 CPU per task, x1.3, + 15 min.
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
readers = int(os.environ.get('ALLRESULTS_READERS', 12))
ntasks = int(os.environ.get('NTASKS', 1))
mem = {'local': 600 + 150 * readers + 170e-6 * p_local,
       'history': 450 + 150 * readers + 90e-6 * p_any,
       'compare': 1000 + 150 * readers + 350e-6 * p_any}
gb = {'local': 136e-9 * sum(n_local),               # GB of values read
      'history': 208e-9 * sum(n.values()),
      'compare': 136e-9 * sum(n_local) + 208e-9 * sum(n.values())}
need = max(mem[s] for s in scripts) * 1.15
need = int(math.ceil(need / 100.0) * 100)
hours = sum(gb[s] for s in scripts) * 14.4 / ntasks / 3600.0 * 1.3 + 0.25
minutes = int(math.ceil(hours * 4)) * 15
print(f'{len(files)} files; snapshots {snaps[0]}-{snaps[-1]} ({len(snaps)}); local snapshot {local}')
print(f'galaxies at snapshot {local}: {sum(n_local):.4g} (largest file {max(n_local):.4g}); '
      f'largest file at any snapshot {max(n_file_max):.4g}')
print(f'read in pieces of at most {piece:.3g} galaxies: local {sum(K_local)} (largest {p_local:.4g}), '
      f'history {sum(K)} (largest {p_any:.4g})')
for s in scripts:
    print(f'  {s}: ~{mem[s] / 1000:.1f} GB per task with {readers} readers; reads ~{gb[s]:.0f} GB of values, '
          f'~{gb[s] * 14.4 / ntasks / 60:.0f} min on {ntasks} CPU(s)')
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
export ALLRESULTS_READERS=${ALLRESULTS_READERS:-12}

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
