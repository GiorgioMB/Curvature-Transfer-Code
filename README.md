# From Proxy to Guarantee: code of the experiments

Code of the experiments (Section 6) of

> Giorgio Micaletto and Tebe Nigrelli. *From Proxy to Guarantee: Two-Sided Ollivier–Ricci Bounds from Balanced
> Forman Curvature.* 2026.

The library `tqbound` computes TQ, the bound of Theorem 5.3, for one-step measures; the attainable range of
Theorem 5.2; and the baselines BM (Bhattacharya and Mukherjee) and TLW (Tian, Lubberts and Weber), whose theorems
`tqbound/baselines.py` cites. The native backend (Rust) of [orcut](https://github.com/GiorgioMB/faster-or-curvature)
(`faster-or-curvature` on PyPI, at the version pinned in `pyproject.toml`) gives the reference curvatures, in integer
arithmetic, and the baseline of every timing; it also computes the bound of the lazy measure in integers
(`orcut.tq_bound`), screen-then-solve (`orcut.screen`, Algorithm 1), and BF (`orcut.balanced_forman`), which the
timings use. `main.py` runs every experiment and writes the numbers, tables, and figures that the manuscript reads.
The Lean formalization of the theorems is [BF-OR-Lean](https://github.com/GiorgioMB/BF-OR-Lean), at the commit that
Appendix C of the paper pins.

## Where each result comes from

| Paper | Task (`experiments/steps.py`) | Implementation (`tqbound/`, `orcut`) |
|---|---|---|
| Table 2: settled signs and widths, non-lazy measure; the sign errors of BF | `tightness`, `range` | `tq_general`, `bm_tlw`, `attainable_range`, `orcut.balanced_forman` |
| Table 3: the most curved edges | `tightness` (`recovery`) | `tq_general`, `bm_tlw`, `orcut.balanced_forman` |
| Tables 6 and 7: the lazy measure, idleness 1/2, and a degree-biased walk | `measures` | `tq_general`, `attainable_range` |
| The attainable range as a stage of Algorithm 1 (after Theorem 5.2) | `kstar` | `orcut.tq_bound`, `attainable_range` |
| Table 4: screen-then-solve at ϑ = 0 | `screening` | `orcut.screen`, `orcut.tq_bound` |
| Figure 4: runtimes | `benchmark` | `orcut.tq_bound`, `orcut.balanced_forman` |
| Figure 5: every threshold ϑ in [−2, 1] | `sweep` | `tq_general`, `bm_tlw` |
| Code Availability | the provenance of every task | |

`generated/INDEX.md`, written with the numbers, says what each `\res` key is and which results it comes from.

## Install and check

```bash
uv sync --frozen --extra experiments --extra dev      # or: pip install -e ".[experiments,dev]"
uv run python -m pytest -q tests                       # the first run also compiles the Numba kernels
```

`tests/test_tq.py` checks the bounds against orcut in integer arithmetic, and that `tq_general` and
`orcut.tq_bound`, two implementations of the bound of the lazy measure, agree on every edge. `tests/test_graphs.py` checks that the
generators are seeded (the same seed gives the same graph, in any process), that they sample the models they
claim, and that the random graphs of the paper match their pinned hashes.

## Run

Without Slurm, `python main.py all --quick` runs a smoke version of every task in one process, and
`python main.py all` runs the experiments of the paper. On a Slurm cluster (Triton), from a login node:

```bash
slurm/submit.sh --quick          # smoke run
slurm/submit.sh                  # the experiments of the paper
```

`submit.sh` plans the tasks (`tasks/compute.txt`, `tasks/timing.txt`), compiles the kernels, and downloads the
large networks on the login node (the first task that loads a network parses it). It then groups the tasks without
output into batches of about half an hour of work, estimated from the times of earlier runs (also of runs set aside
as `results-*/`), gives each longer task a batch of its own, and submits the batches as job arrays with a gather
that runs after them. Compute tasks are throughput: the tightness of every graph, and the attainable range and the
other measures on chunks of edges (`python main.py plan -h` lists the sizes), so that the integer programs at hubs
spread over many tasks; `python main.py task -h` lists their time limits. Timing tasks, whose times the paper
reports, run on exclusive nodes with a fixed number of threads. The `slurm/*.sbatch` files set the resources.
Rerunning `submit.sh` resumes: only tasks without output are submitted. To recompute chosen tasks, delete their
outputs with `forget` (with `--unsolved`, the chunks whose integer programs did not all finish), then rerun it:

```bash
python main.py forget --list tasks/compute.txt --unsolved
slurm/submit.sh
```

To give the integer programs that did not finish more time without recomputing the rest of their chunks, list
those chunks (`--only` restricts the list to some graphs) and rerun them with `--resolve` and longer limits, one
chunk per job:

```bash
python main.py unsolved --write tasks/resolve.txt
sbatch --array=0-$(( $(wc -l < tasks/resolve.txt) - 1 )) --time=24:00:00 slurm/compute.sbatch \
    --list tasks/resolve.txt --batches tasks/resolve-long.txt --resolve --milp-time-limit 21600 --range-budget 72000
```

A rerun records its own provenance, and the captions give the longest time per program that each graph's chunks
had.

When the gather has run, `python main.py check --paper path/to/manuscript.tex` reports every task without output,
every problem that the gather found, a `generated/numbers.tex` older than the results, and every number, table or
figure that the manuscript reads and the results do not give; it exits with status 1 if any of these fails.

The gather writes `generated/numbers.tex` (every `\res` and `\resrows` key), `generated/INDEX.md`, and
`figures_paper/`; copy both directories next to the manuscript. It refuses to write if any check failed: a
bound violated on some edge (checked against orcut in integer arithmetic), the chain of Theorem 5.2 broken
(beyond the solver's tolerance for the degree-biased walk, which is evaluated in floating point), an
answer of screen-then-solve that differs from that of full evaluation, or tasks run with different software.
Every task records its provenance in `results/_tasks/` (times, cores, memory, node, processor, cluster, Slurm
ids, versions), which gives the keys of the Code Availability section. The numbers of the paper come from one
run of the commit that the paper pins.

## Layout

| Path | Contents |
|---|---|
| `tqbound/tq_general.py` | TQ for one-step measures (lazy, uniform idleness, idleness w_j, degree-biased), in float64 |
| `tqbound/attainable_range.py` | the attainable range of Theorem 5.2 |
| `tqbound/baselines.py` | BM and TLW (non-lazy measure) |
| `experiments/graphs.py` | every graph: the registry of Tables 2 and 3, the networks of Table 4, the families of Figure 4 |
| `experiments/steps.py` | the experiments, one function per task |
| `experiments/paper.py` | the numbers, tables, and figures of the paper |
| `main.py`, `slurm/` | planning, running, and gathering the tasks |
| `tests/test_tq.py`, `tests/test_graphs.py` | checks against orcut; seeded generators, the models they sample, pinned graphs |
