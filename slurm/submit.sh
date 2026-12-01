#!/bin/bash
# Plan the tasks, compile the kernels and fetch the networks on this (login) node, then submit the compute
# array, the timing array, and the gather, which runs once both arrays have finished.
#
#   slurm/submit.sh                 the experiments of the paper
#   slurm/submit.sh --quick         a smoke run
#   slurm/submit.sh --range-chunk-edges 200          plan options pass through (python main.py plan -h)
#
# COMPUTE_WORKERS (default 100) and TIMING_WORKERS (default 8) are the jobs of the two arrays; each runs many
# tasks in turn, so that jobs last long (Triton asks for at least ten minutes each). TIMING_THREADS (default 32)
# sets the threads of the timing tasks. Rerunning this script resumes: tasks whose output exists are skipped.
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
NC=$(wc -l < tasks/compute.txt); NT=$(wc -l < tasks/timing.txt)
deps=""
if [ "$NC" -gt 0 ]; then
  WC=$(( NC < ${COMPUTE_WORKERS:-100} ? NC : ${COMPUTE_WORKERS:-100} ))
  JC=$(sbatch --parsable --array=0-$((WC - 1)) slurm/compute.sbatch)
  deps="$deps:$JC"; echo "compute array: job $JC, $WC workers for $NC tasks"
fi
if [ "$NT" -gt 0 ]; then
  WT=$(( NT < ${TIMING_WORKERS:-8} ? NT : ${TIMING_WORKERS:-8} ))
  JT=$(sbatch --parsable --array=0-$((WT - 1)) slurm/timing.sbatch)
  deps="$deps:$JT"; echo "timing array: job $JT, $WT workers for $NT tasks"
fi
JG=$(sbatch --parsable --dependency=afterany"$deps" slurm/gather.sbatch)
echo "gather: job $JG, after both arrays; then copy generated/ and figures_paper/ next to the manuscript"
