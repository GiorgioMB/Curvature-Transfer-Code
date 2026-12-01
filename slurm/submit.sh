#!/bin/bash
# Plan the tasks, compile the kernels and fetch the networks on this (login) node, then submit the batches of
# the compute and timing tasks and the gather, which runs once they have finished.
#
#   slurm/submit.sh                 the experiments of the paper
#   slurm/submit.sh --quick         a smoke run
#   slurm/submit.sh --range-chunk-edges 200          plan options pass through (python main.py plan -h)
#
# The tasks without output are grouped in batches (python main.py batches): about half an hour of estimated work
# each (BATCH_MINUTES, default 30), so that jobs are few and short enough to schedule, and a batch of its own for
# each longer task, in a second array with a longer limit (LONG_COMPUTE_TIME, default 08:00:00, LONG_TIMING_TIME,
# default 12:00:00). TIMING_THREADS (default 32) sets the threads of the timing tasks. Rerunning this script
# resumes: only tasks without output are submitted.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ -x "$PY" ] || { echo "first run: uv sync --extra experiments"; exit 1; }
mkdir -p logs
quick=""
for a in "$@"; do [ "$a" = "--quick" ] && quick="--quick"; done
$PY main.py plan "$@"
$PY main.py warmup
$PY main.py download $quick
$PY main.py batches --minutes "${BATCH_MINUTES:-30}"
deps=""
submit() {                  # list, kind (short or long), time limit
  local f="tasks/$1-$2.txt"; local nb; nb=$(wc -l < "$f")
  [ "$nb" -gt 0 ] || return 0
  local j; j=$(sbatch --parsable --array=0-$((nb - 1)) --time="$3" "slurm/$1.sbatch" --batches "$f")
  deps="$deps:$j"; echo "$1, $2 batches: job $j, $nb jobs"
}
submit compute short 01:30:00
submit compute long "${LONG_COMPUTE_TIME:-08:00:00}"
submit timing short 01:30:00
submit timing long "${LONG_TIMING_TIME:-12:00:00}"
[ -n "$deps" ] || { echo "nothing to run: every task has its output; python main.py check"; exit 0; }
JG=$(sbatch --parsable --dependency=afterany"$deps" slurm/gather.sbatch)
echo "gather: job $JG, after the arrays; then python main.py check --paper <manuscript>.tex"
