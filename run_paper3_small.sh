#!/bin/bash
# written by plotting/paper3_plots.py --make-runs --box small
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
echo "== input/paper3/small/sage16_microuchuu.par"
/Users/mbradley/Documents/PhD/SAGE-VANILLA/sage-model/sage input/paper3/small/sage16_microuchuu.par > input/paper3/small/sage16_microuchuu.log 2>&1
echo "== input/paper3/small/sage26_microuchuu.par"
mpirun -np 6 /Users/mbradley/Documents/PhD/SAGE26/sage input/paper3/small/sage26_microuchuu.par > input/paper3/small/sage26_microuchuu.log 2>&1
echo "== input/paper3/small/sage16_minimillennium.par"
/Users/mbradley/Documents/PhD/SAGE-VANILLA/sage-model/sage input/paper3/small/sage16_minimillennium.par > input/paper3/small/sage16_minimillennium.log 2>&1
echo "== input/paper3/small/sage26_minimillennium.par"
mpirun -np 6 /Users/mbradley/Documents/PhD/SAGE26/sage input/paper3/small/sage26_minimillennium.par > input/paper3/small/sage26_minimillennium.log 2>&1
echo "== input/paper3/small/sage26_beta4_microuchuu.par"
mpirun -np 6 /Users/mbradley/Documents/PhD/SAGE26/sage input/paper3/small/sage26_beta4_microuchuu.par > input/paper3/small/sage26_beta4_microuchuu.log 2>&1
echo "== input/paper3/small/sage26_beta1_microuchuu.par"
mpirun -np 6 /Users/mbradley/Documents/PhD/SAGE26/sage input/paper3/small/sage26_beta1_microuchuu.par > input/paper3/small/sage26_beta1_microuchuu.log 2>&1
echo "== input/paper3/small/sage26_beta05_microuchuu.par"
mpirun -np 6 /Users/mbradley/Documents/PhD/SAGE26/sage input/paper3/small/sage26_beta05_microuchuu.par > input/paper3/small/sage26_beta05_microuchuu.log 2>&1
echo "== input/paper3/small/sage26_nofire_microuchuu.par"
mpirun -np 6 /Users/mbradley/Documents/PhD/SAGE26/sage input/paper3/small/sage26_nofire_microuchuu.par > input/paper3/small/sage26_nofire_microuchuu.log 2>&1
