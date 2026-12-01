"""The experiments of the paper (Section 6), as independent tasks for Slurm job arrays.

  python main.py plan [--quick] [--only ...]             write tasks/compute.txt and tasks/timing.txt
  python main.py task --list tasks/compute.txt --index 7  run one task (in an array, the index comes from Slurm)
  python main.py gather                                   merge the chunks, write generated/ and figures_paper/
  python main.py all [--quick]                            plan, run every task in this process, gather
  python main.py warmup                                   compile the kernels once, before the arrays
  python main.py download [--quick]                       fetch the networks of Table 4 (needs internet)

Compute tasks are throughput; timing tasks are those whose times the paper reports, run one per dedicated
node. Every task resumes (its output is kept unless --force) and records its provenance in results/_tasks/
(times, cores, memory, node, processor, cluster, Slurm ids, versions), which feeds the code availability
statement. experiments/steps.py says what each task computes.
"""
import argparse
import json
import math
import os
import platform
import resource
import socket
import time

import numba
import numpy as np

from experiments import graphs, paper, steps as S

TASKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks")
BENCH_SIZES, BENCH_SIZES_QUICK = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000], [1_000, 3_000, 10_000]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------- plan
def plan(quick=False, only=None, range_chunk_edges=500, range_max_edges=100_000, measures_chunk_edges=500,
         measures_max_edges=10_000, sizes=None):
    """Write the task lists, one tab-separated task per line; returns their lengths."""
    compute, timing = [], []
    for s in graphs.specs(only, quick):
        m = len(graphs.load(s)[1])
        compute.append(("tightness", s.tag))
        if not range_max_edges or m <= range_max_edges:
            K = max(1, math.ceil(m / range_chunk_edges))
            compute += [("range", s.tag, str(c), str(K)) for c in range(K)]
        if m <= measures_max_edges:
            K = max(1, math.ceil(m / measures_chunk_edges))
            compute += [("measures", s.tag, name, str(c), str(K)) for name, _, _ in S.MEASURES for c in range(K)]
        timing.append(("kstar", s.tag))
    nets = [("large", s.tag) for s in graphs.large_specs(quick)]
    nets += [] if quick else [("registry", s.tag) for s in graphs.specs(["PubMed", "Arxiv"])]
    timing += [("screening", *t) for t in nets] + [("sweep", *t) for t in nets]
    timing += [("benchmark", f, str(n)) for f in graphs.FAMILIES for n in sizes or (BENCH_SIZES_QUICK if quick else BENCH_SIZES)]
    os.makedirs(TASKS, exist_ok=True)
    for name, lst in (("compute", compute), ("timing", timing)):
        with open(os.path.join(TASKS, f"{name}.txt"), "w") as fh:
            fh.write("".join("\t".join(t) + "\n" for t in lst))
    with open(os.path.join(TASKS, "plan.json"), "w") as fh:
        json.dump({"quick": quick, "only": only, "range_chunk_edges": range_chunk_edges, "range_max_edges": range_max_edges,
                   "measures_chunk_edges": measures_chunk_edges, "measures_max_edges": measures_max_edges,
                   "sizes": sizes}, fh, indent=1)
    return len(compute), len(timing)


def read_list(path):
    with open(path) as fh:
        return [ln.rstrip("\n").split("\t") for ln in fh if ln.strip()]


# -------------------------------------------------------------------------------------------- one task
def _spec(tag):
    return graphs.specs([tag])[0]


def _network(src, tag):
    """(name, (n, edges)) of a network of Table 4: from LARGE, or a registry graph."""
    if src == "large":
        s = next(s for s in graphs.LARGE if s.tag == tag)
        return s.name, graphs.load_large(s)
    return _spec(tag).name, graphs.load(_spec(tag))


def _dispatch(t, threads, reps, limit, budget, force):
    """Run task t; returns True if it ran (False if its output existed)."""
    step = t[0]
    if step == "range":
        return S.range_chunk(_spec(t[1]), int(t[2]), int(t[3]), threads, limit, budget, force)
    if step == "measures":
        return S.measures_chunk(_spec(t[1]), t[2], int(t[3]), int(t[4]), threads, limit, budget, force)
    if step == "benchmark":
        return S.benchmark_point(t[1], int(t[2]), threads, reps, force)
    if step not in ("tightness", "kstar", "screening", "sweep"):
        raise ValueError(f"unknown task {t}")
    tag = t[-1]
    before = S.done(step, tag)
    if step == "tightness":
        S.tightness(_spec(tag), threads, force)
    elif step == "kstar":
        sp = _spec(tag)
        S.kstar(tag, sp.name, *graphs.load(sp), threads, reps, force)
    else:
        name, (n, E) = _network(t[1], tag)
        getattr(S, step)(tag, name, n, E, threads, reps, force)
    return force or not before


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            return next(ln.split(":", 1)[1].strip() for ln in fh if ln.lower().startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def run(task_list, index, threads, reps=5, limit=S.MILP_LIMIT, budget=S.MILP_BUDGET, force=False):
    """Run one task of a list and record its provenance; returns True if it ran."""
    import orcut
    import scipy
    t = read_list(task_list)[index]
    t0 = time.time(); r0 = resource.getrusage(resource.RUSAGE_SELF)
    ran = _dispatch(t, threads, reps, limit, budget, force)
    t1 = time.time(); r1 = resource.getrusage(resource.RUSAGE_SELF); rc = resource.getrusage(resource.RUSAGE_CHILDREN)
    if ran:
        rec = {"task": t, "list": os.path.basename(task_list), "start": t0, "end": t1, "wall": t1 - t0,
               "cpu": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime) + rc.ru_utime + rc.ru_stime,
               "cores": int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE") or threads),
               "threads": int(threads), "reps": int(reps),
               "maxrss_gb": max(r1.ru_maxrss, rc.ru_maxrss) / 1e6,          # Linux: kilobytes
               "host": socket.gethostname(), "cpu_model": _cpu_model(), "cluster": os.environ.get("SLURM_CLUSTER_NAME", ""),
               "slurm": {k: os.environ.get(k, "") for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                                                            "SLURM_JOB_PARTITION")},
               "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                            "numba": numba.__version__, "orcut": orcut.__version__}}
        os.makedirs(os.path.join(S.RESULTS, "_tasks"), exist_ok=True)
        with open(os.path.join(S.RESULTS, "_tasks", "-".join(t).replace("/", "_") + ".json"), "w") as fh:
            json.dump(rec, fh, indent=1)
    return ran


# ---------------------------------------------------------------------------- gather, warmup, download
def gather():
    for s in graphs.REGISTRY:
        S.merge_range(s); S.merge_measures(s)
    for f in graphs.FAMILIES:
        S.merge_benchmark(f)
    return paper.write()


def warmup():
    """Compile every kernel on a small graph, so that the tasks share the numba cache instead of racing."""
    from tqbound import bf, bm_tlw, lower_and_relaxed, screen_then_solve, tq_lazy, upper_end
    graphs.warmup()
    n, E = graphs.barabasi_albert(60, 3, 1)
    g, ge, ip, ix = S.build(n, np.array(E, np.int64))
    tq_lazy(ip, ix, ge); bf(ip, ix, ge); bm_tlw(ip, ix, ge)
    for mode in ((0, 0.0, 0), (1, 0.0, 0), (2, 0.0, 0), (0, 0.0, 1)):
        S.tq(ip, ix, ge, mode, 2)
    adj, deg = S.adjacency(ip, ix)
    edges = [(int(a), int(b)) for a, b in ge[:10]]
    lower_and_relaxed(adj, deg, edges, 0.0, fractions=True)
    upper_end(adj, deg, 0.0, *edges[0])
    screen_then_solve(g, 0)


def download(quick=False):
    for s in graphs.large_specs(quick):
        n, E = graphs.load_large(s)
        print(f"{s.name}: n={n} |E|={len(E)}", flush=True)


# ------------------------------------------------------------------------------------------------ CLI
def split_names(text):
    """Split a comma-separated list of graph names, keeping the commas inside parentheses ("BA(800, 2)")."""
    out, depth, cur = [], 0, ""
    for ch in text + ",":
        if ch == "," and depth == 0:
            out.append(cur.strip()); cur = ""
            continue
        depth += (ch == "(") - (ch == ")")
        cur += ch
    return [x for x in out if x]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_plan, p_task, p_all = sub.add_parser("plan"), sub.add_parser("task"), sub.add_parser("all")
    for p in (p_plan, p_all):
        p.add_argument("--quick", action="store_true", help="small graphs and sizes (a smoke run)")
        p.add_argument("--only", default=None, help="comma-separated graph names or tags of the registry")
        p.add_argument("--range-chunk-edges", type=int, default=500, help="edges per attainable-range task")
        p.add_argument("--range-max-edges", type=int, default=100_000, help="no attainable range above this size (0: none)")
        p.add_argument("--measures-chunk-edges", type=int, default=500)
        p.add_argument("--measures-max-edges", type=int, default=10_000)
        p.add_argument("--sizes", default=None, help="comma-separated sizes of the runtime benchmark")
    p_task.add_argument("--list", required=True)
    p_task.add_argument("--index", type=int, default=None)
    for p in (p_task, p_all):
        p.add_argument("--threads", type=int, default=None, help="threads (default: Slurm's cores, else numba's)")
        p.add_argument("--reps", type=int, default=5, help="timing repetitions")
        p.add_argument("--milp-time-limit", type=float, default=S.MILP_LIMIT,
                       help="seconds per integer program (default: %(default)s)")
        p.add_argument("--range-budget", type=float, default=S.MILP_BUDGET,
                       help="seconds of integer programs per task; edges beyond are left unsolved (default: %(default)s)")
        p.add_argument("--force", action="store_true", help="recompute outputs that exist")
    sub.add_parser("gather"); sub.add_parser("warmup")
    sub.add_parser("download").add_argument("--quick", action="store_true")
    a = ap.parse_args()

    if a.cmd in ("plan", "all"):
        nc, nt = plan(a.quick, split_names(a.only) if a.only else None, a.range_chunk_edges, a.range_max_edges or None,
                      a.measures_chunk_edges, a.measures_max_edges, [int(x) for x in a.sizes.split(",")] if a.sizes else None)
        log(f"plan: {nc} compute tasks (tasks/compute.txt), {nt} timing tasks (tasks/timing.txt)")
    if a.cmd in ("task", "all"):
        th = a.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or numba.get_num_threads()
        numba.set_num_threads(min(th, numba.config.NUMBA_NUM_THREADS))
        jobs = [(a.list, a.index if a.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"]))] if a.cmd == "task" \
            else [(os.path.join(TASKS, f"{lst}.txt"), i) for lst in ("compute", "timing")
                  for i in range(len(read_list(os.path.join(TASKS, f"{lst}.txt"))))]
        for path, idx in jobs:
            ran = run(path, idx, th, a.reps, a.milp_time_limit, a.range_budget, a.force)
            log(f"{os.path.basename(path)[:-4]} {idx} {' '.join(read_list(path)[idx])}: {'done' if ran else 'already done'}")
    if a.cmd in ("gather", "all"):
        keys, rows, figs, _ = gather()
        log(f"gather: {len(keys)} numbers, {len(rows)} tables, {len(figs)} figures -> generated/, figures_paper/")
    if a.cmd == "warmup":
        warmup(); log("warmup: kernels compiled")
    if a.cmd == "download":
        download(a.quick)


if __name__ == "__main__":
    main()
