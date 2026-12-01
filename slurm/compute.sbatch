#!/bin/bash
# A worker per array element: it runs every N-th task of tasks/compute.txt in turn, N the size of the array, and
# starts none after STOP_AFTER hours (default 12), so that it ends within the time limit (submitted by
# slurm/submit.sh). Pass --list to run another list.
#SBATCH --job-name=tq-compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/compute-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python main.py task --list tasks/compute.txt --threads "$SLURM_CPUS_PER_TASK" --stop-after "${STOP_AFTER:-12}" "$@"
