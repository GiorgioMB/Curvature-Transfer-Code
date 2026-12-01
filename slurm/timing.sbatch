#!/bin/bash
# A worker per array element, on a whole node so that no other job runs beside a timing: it runs every N-th
# task of tasks/timing.txt in turn and starts none after STOP_AFTER hours (default 12) (submitted by
# slurm/submit.sh). Every timing task runs in one partition, so that all reported times
# come from one processor type. Triton refuses --mem=0, so the memory request is explicit; `sinfo -p batch-csl
# -o "%c %m"` lists the cores and memory (MB) of the nodes. Options given to sbatch override these, for
# example: sbatch -p batch-milan --mem=200G --array=... slurm/timing.sbatch
#SBATCH --job-name=tq-timing
#SBATCH --exclusive
#SBATCH --partition=batch-csl
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/timing-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
THREADS=${TIMING_THREADS:-32}
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg NUMBA_NUM_THREADS=$THREADS
.venv/bin/python main.py task --list tasks/timing.txt --stop-after "${STOP_AFTER:-12}" --threads "$THREADS" "$@"
