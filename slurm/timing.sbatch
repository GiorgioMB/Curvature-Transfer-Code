#!/bin/bash
# A batch of tasks of tasks/timing.txt per array element: the line SLURM_ARRAY_TASK_ID of the batch file that
# slurm/submit.sh passes with --batches (python main.py batches writes them: about half an hour of work, or
# one longer task; submit.sh sets a longer time limit for those).
# Each runs on a whole node, so that no other job runs beside a timing, in one partition, so that all
# reported times come from one processor type. Triton refuses --mem=0, hence the explicit memory
# request; `sinfo -p batch-csl -o "%c %m"` lists cores and memory (MB) of its nodes.
#SBATCH --job-name=tq-timing
#SBATCH --exclusive
#SBATCH --partition=batch-csl
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=logs/timing-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
THREADS=${TIMING_THREADS:-32}
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg NUMBA_NUM_THREADS=$THREADS
.venv/bin/python main.py task --list tasks/timing.txt --threads "$THREADS" "$@"
