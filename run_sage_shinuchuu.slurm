#!/bin/bash
# SAGE26 on Shin-Uchuu (140 Mpc/h), NT. Par file: shinuchuu.par (this folder).
#
# milan nodes: 64 cores, 256.5 GB each. (The default partition, skylake, has
# 36-core / 191 GB nodes.)
#
# Memory: the largest forest (1.26e8 haloes) needs ~135 GB on the one rank that
# holds it (960 B per galaxy + halo data), so the node's memory is one pool
# (--mem) rather than a fixed share per rank, and 32 ranks leave room for it.
#
# Submit from the SAGE26 directory:   sbatch run_sage_shinuchuu.slurm
#SBATCH --job-name=SAGE26_ShinUchuu
#SBATCH --output=%x_%j.out
#SBATCH --partition=milan
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=250G
#SBATCH --time=3-00:00:00

module purge
ml restore basic
cd "$SLURM_SUBMIT_DIR"

PAR=shinuchuu.par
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
