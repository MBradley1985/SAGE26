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
# MPI, as SAGE26 runs: every task reads its own run of the model_N.hdf5 files (whole files,
# split so each task has about the same number of galaxies), works out its part of every
# figure, and task 0 combines the parts and draws. Memory is shared out the same way.
#
# Sizes, from timing mini-Millennium (local ~11 us of CPU per galaxy, history ~1.5 us per
# galaxy per snapshot) and ~45-65 bytes per galaxy for the largest plot, shared by the tasks.
# 4 tasks (4 CPUs) in every case; only the memory and time change:
#   Shin-Uchuu (<=5.1e8 galaxies a snapshot, 8 snapshots), local + history: ~35 GB, ~3 CPU-h
#     -> the defaults: 4 tasks, 40G, 2 h
#   Uchuu (4.2e9 galaxies at Snap_48), local: ~200-270 GB, ~13 CPU-h (~3.5 h on 4 tasks):
#     sbatch --mem=250G --time=06:00:00 --export=ALL,SCRIPTS=local run_allresults.slurm output/uchuu ...
# Use no more tasks than the run has model_N.hdf5 files (a task holds whole files).
# The sacct line at the end gives each script's peak memory per task and CPU time: size the
# next run from it.
#
# Needs mpi4py in the Python used (pip install --user mpi4py, with the MPI module SAGE26 was
# built with loaded); without it a multi-task run stops at once rather than draw every figure
# in every task.
#SBATCH --job-name=SAGE26_allresults
#SBATCH --output=%x_%j.out
#SBATCH --partition=milan
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH --time=02:00:00

module purge
ml restore basic
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

SCRIPTS=${SCRIPTS:-"local history"}
PYTHON=${PYTHON:-python3}
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1   # print progress to the log as it happens
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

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
