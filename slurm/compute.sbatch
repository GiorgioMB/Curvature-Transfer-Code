#!/bin/bash
# A batch of tasks of tasks/compute.txt per array element: the line SLURM_ARRAY_TASK_ID of the batch file that
# slurm/submit.sh passes with --batches (python main.py batches writes them: about half an hour of work, or
# one longer task; submit.sh sets a longer time limit for those).
#SBATCH --job-name=tq-compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/compute-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python main.py task --list tasks/compute.txt --threads "$SLURM_CPUS_PER_TASK" "$@"
