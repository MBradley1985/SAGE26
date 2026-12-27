#!/bin/bash
# SAGE26 on the full Uchuu box (2000 Mpc/h), NT.
# Par file: uchuu.par (this folder). Trees: LHalo binary, 384 files, 18.9 TB
#   /fred/oz004/simulations/uchuu_suite/U2000/lhalo-binary-mergertree/Uchuu2000_Planck.{0..383}
#
# Estimate from the miniUchuu run (8 min on 64 ranks, 27.5 GB peak in total, 40 GB output for
# 11 snapshots): Uchuu is ~125x the volume -> ~17 h on 64 ranks (~8-9 h on 128), ~3-4 TB output
# for 8 snapshots.
#
# milan nodes: 64 cores, 256.5 GB each. 2 full nodes = 128 ranks at 3900 MB each.
# (The default partition, skylake, has 36-core / 191 GB nodes.)
#
# Submit from the SAGE26 directory:   sbatch run_sage_uchuu.slurm
#SBATCH --job-name=SAGE26_Uchuu
#SBATCH --output=%x_%j.out
#SBATCH --partition=milan
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3900M
#SBATCH --time=3-00:00:00

module purge
ml restore basic
cd "$SLURM_SUBMIT_DIR"

PAR=uchuu.par
if [[ ! -f "$PAR" ]]; then
  echo "Missing $PAR" >&2
  exit 1
fi

# SAGE does not create OutputDir itself
OUTDIR=$(awk '$1=="OutputDir"{print $2}' "$PAR")
mkdir -p "$OUTDIR"

export OMP_NUM_THREADS=1
echo "Running SAGE on $SLURM_NTASKS ranks with $PAR -> $OUTDIR"
srun ./sage "$PAR"
