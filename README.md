# Local Limits and Fast Bounds for Ollivier–Ricci Curvature: code of the experiments

> **Coming from the NeurIPS 2026 GDDL poster (*Scalable Graph Curvature*)?**
> The paper has grown since the workshop deadline. This branch holds the code for the upcoming v7 of [arXiv:2603.13535](https://arxiv.org/abs/2603.13535) (currently v6, *From Proxy to Certificate*); earlier versions are in the git history. You can also try the local-data bounds interactively in your browser at [giorgiomb.github.io/projects/local-data](https://giorgiomb.github.io/projects/local-data/).

Code of the experiments (Section 7) of

> Giorgio Micaletto and Tebe Nigrelli. *Local Limits and Fast Bounds for Ollivier–Ricci Curvature.* 2026.

The library `tqbound` computes TQ, the bound of Theorem 5.3, for one-step measures; the attainable range of
Theorem 5.2; and the baselines BM (Bhattacharya and Mukherjee) and TLW (Tian, Lubberts and Weber), whose theorems
`tqbound/baselines.py` cites. The native backend (Rust) of [faster-or-curvature](https://github.com/GiorgioMB/faster-or-curvature) v1.4.0 (on PyPI,
pinned in `pyproject.toml`, and imported as `orcut`) gives the reference curvatures, in integer
arithmetic, and the baseline of every timing; it also computes the bound of the lazy measure in integers
(`orcut.tq_bound`), screen-then-solve (`orcut.screen`, Algorithm 1), and BF (`orcut.balanced_forman`), which the
timings use. `main.py` runs every experiment and writes the numbers, tables, and figures that the manuscript reads.
The Lean formalization of the theorems is [BF-OR-Lean](https://github.com/GiorgioMB/BF-OR-Lean), at the commit that
Appendix C of the paper pins.

## Where each result comes from

| Paper | Task (`experiments/steps.py`) | Implementation (`tqbound/`, `orcut`) |
|---|---|---|
| Table 3: settled signs and widths, non-lazy measure; the sign errors of BF | `tightness`, `range` | `tq_general`, `bm_tlw`, `attainable_range`, `orcut.balanced_forman` |
| Table 4: the most curved edges | `tightness` (`recovery`) | `tq_general`, `bm_tlw`, `orcut.balanced_forman` |
| Tables 12 and 13: the lazy measure, idleness 1/2, and a degree-biased walk | `measures` | `tq_general`, `attainable_range` |
| The attainable range as a stage of Algorithm 1 (after Theorem 5.2) | `kstar` | `orcut.tq_bound`, `attainable_range` |
| Table 5: screen-then-solve at ϑ = 0 | `screening` | `orcut.screen`, `orcut.tq_bound` |
| Figure 5: runtimes | `benchmark` | `orcut.tq_bound`, `orcut.balanced_forman` |
| Figure 6: every threshold ϑ in [−2, 1] | `sweep` | `tq_general`, `bm_tlw` |
| Table 6: the over-squashing regime on the node-classification benchmarks (graphs from `experiments/data/make_benchmarks.py`) | `bottleneck` | `orcut.curvature`, `tq_general`, `bm_tlw`, `orcut.balanced_forman` |
| Table 7: dominated edges at temperature 0, against the limit model | `hrg`, `hrglimit` (`experiments/hrg.py`) | `hrg.classes`, `hrg.dominance_zero` |
| Table 8: temperature at a fixed mean degree | `hrg`, `hrglimit`, `range` | `hrg.classes`, `hrg.dominance_soft`, `attainable_range` |
| Table 9: the HRGs of Table 3 at every temperature | `hrg`, `range` | `hrg.classes`, `attainable_range` |
| Table 10: the mean degree at temperature 1 | `hrg` | `hrg.classes` |
| Figure 7: the limit model over the density, with the native HRGs of Tables 7 and 8 | `hrglimit` (`curve_*`), `hrgclosed`, `hrg` | `hrg.dominance_zero`, `hrg.dominance_soft`, `hrg.closed_zero` |
| Code Availability | the provenance of every task | |

`generated/INDEX.md`, written with the numbers, says what each `\res` key is and which results it comes from.

## Install and check

```bash
uv sync --frozen --extra experiments --extra dev      # or: pip install -e ".[experiments,dev]"
uv run python -m pytest -q tests                       # the first run also compiles the Numba kernels
```

`tests/test_tq.py` checks the bounds against faster-or-curvature in integer arithmetic, and that `tq_general` and
`orcut.tq_bound`, two implementations of the bound of the lazy measure, agree on every edge. `tests/test_graphs.py` checks that the
generators are seeded (the same seed gives the same graph, in any process), that they sample the models they
claim, and that the random graphs of the paper match their pinned hashes. `tests/test_hrg.py` checks the classes of the
edges of experiments/hrg.py against a direct implementation of their definitions, that dominated and visibly
closed edges have a single-point attainable range (Lemma 6.1) in integer fractions, the quadrature and the Monte
Carlo of the limit model against what is known in closed form, the bound of Theorem 6.2 (iv) against Monte Carlo,
that the simulation of Figure 7 classifies typical edges as `hrg.classes` does, that Figure 7 is drawn from a smoke
run, and pins the hyperbolic random graphs of Tables 7 to 10.

## Run

Without Slurm, `python main.py all --quick` runs a smoke version of every task in one process, and
`python main.py all` runs the experiments of the paper. On a Slurm cluster (Triton), from a login node:

The hyperbolic random graphs of Section 7 (Tables 7 to 10, `experiments/hrg.py`) are planned with the rest:
`python main.py plan --hrg only` (or `all --hrg only`, or `slurm/submit.sh --hrg only`) plans them alone, and `--hrg without` leaves them out.
Their attainable ranges are `range` tasks like those of Table 3, so `status`, `forget`, `unsolved` and `--resolve`
treat them alike; they are planned whatever `--only` and `--range-max-edges`, since Tables 8 and 9 report every edge.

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
| `experiments/graphs.py` | every graph: the registry of Tables 3 and 4, the networks of Table 5, the families of Figure 4 |
| `experiments/steps.py` | the experiments, one function per task |
| `experiments/hrg.py` | the hyperbolic random graphs of Section 7: classes of the edges, limit model, checks |
| `experiments/paper.py` | the numbers, tables, and figures of the paper |
| `main.py`, `slurm/` | planning, running, and gathering the tasks |
| `tests/test_tq.py`, `tests/test_graphs.py` | checks against orcut; seeded generators, the models they sample, pinned graphs |
| `tests/test_hrg.py` | classes against their definitions, Lemma 6.1, the limit model, pinned hyperbolic random graphs |
