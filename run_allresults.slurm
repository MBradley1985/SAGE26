#!/bin/bash
# The allresults plotting scripts as a batch job, NT, for outputs too big for a login node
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
# Memory: every script reads a field when a plot first uses it and drops it after that plot,
# so the peak is one plot's fields, not the whole output. Peaks per galaxy (at the largest
# snapshot for history): local and compare ~45 bytes, compare's history plots ~65; history
# holds a field over all snapshots, ~21 bytes per galaxy per snapshot. Add ~5 GB. So:
#   Uchuu (4.2e9 galaxies at Snap_48, local):        sbatch --mem=230G ...
#   Shin-Uchuu (8 snapshots, <=5.1e8 each, local + history): the default 100G
# Peak memory is printed per script when /usr/bin/time works there (GNU time).
#
# CPUs: each field is read from the files by as many processes as cpus-per-task (the
# plotting itself runs on one), which is where the time goes on /fred.
#SBATCH --job-name=SAGE26_allresults
#SBATCH --output=%x_%j.out
#SBATCH --partition=milan
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00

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

TIMER=()
/usr/bin/time -f "" true 2>/dev/null && TIMER=(/usr/bin/time -f "  %C: %e s, peak memory %M kB")

status=0
for s in $SCRIPTS; do
  script=plotting/allresults-$s.py
  if [[ ! -f "$script" ]]; then
    echo "No $script" >&2
    status=1
    continue
  fi
  echo "=== allresults-$s ($(date))"
  if [[ "$s" == "compare" ]]; then
    # shellcheck disable=SC2086
    "${TIMER[@]}" "$PYTHON" "$script" $COMPARE_ARGS || status=1
  else
    "${TIMER[@]}" "$PYTHON" "$script" "$@" || status=1
  fi
done
exit $status
