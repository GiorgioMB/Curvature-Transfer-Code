"""The experiments of the paper (Section 7), as independent tasks for Slurm job arrays.

  python main.py plan [--quick] [--only ...] [--hrg H]   write tasks/compute.txt and tasks/timing.txt; H: with (the
                                                          default), without or only the hyperbolic random graphs
  python main.py task --list tasks/compute.txt --index 7  run one task
  python main.py batches [--minutes 30]                   group the tasks without output into batches of about
                                                          30 minutes, and the longer tasks one per batch
  python main.py task --list L --batches B [--batch k]    run the tasks of line k of the batch file B (in an
                                                          array, k comes from Slurm)
  python main.py forget --list L [--unsolved]             delete the outputs of the tasks of L (or of those whose
                                                          integer programs did not all finish), so that they rerun
  python main.py status [--write rerun.txt]               the groups of tasks that need a partial or total rerun
  python main.py check [--paper submission.tex]           every task ran, the gather is current, and every key,
                                                          table and figure the manuscript reads is there
  python main.py gather                                   merge the chunks, write generated/ and figures_paper/
  python main.py all [--quick] [--hrg H]                  plan, run every task in this process, gather
  python main.py warmup                                   compile the kernels once, before the arrays
  python main.py download [--quick]                       fetch the networks of Table 5 (needs internet)

Compute tasks are throughput; timing tasks are those whose times the paper reports, run on dedicated nodes.
Each job of an array runs a batch of tasks, about half an hour of work. Every task resumes (its output is kept
unless --force, or until forget deletes it) and records its provenance in results/_tasks/
(times, cores, memory, node, processor, cluster, Slurm ids, versions), which feeds the code availability
statement. experiments/steps.py says what each task computes, and experiments/hrg.py what the tasks of the hyperbolic
random graphs of Section 7 compute (Tables 7 to 10 and Figure 7).
"""
import argparse
import glob
import json
import math
import os
import platform
import resource
import socket
import time

import numba
import numpy as np

from experiments import graphs, hrg as H, paper, steps as S

ROOT = os.path.dirname(os.path.abspath(__file__))
TASKS = os.path.join(ROOT, "tasks")
BENCH_SIZES, BENCH_SIZES_QUICK = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000], [1_000, 3_000, 10_000]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------- plan
def plan(quick=False, only=None, range_chunk_edges=500, range_max_edges=None, measures_chunk_edges=500,
         measures_max_edges=10_000, sizes=None, hrg="with"):
    """Write the task lists, one tab-separated task per line; returns their lengths. hrg: plan the hyperbolic
    random graphs of Section 7 with the rest ("with"), leave them out ("without"), or plan them alone ("only")."""
    compute, timing = [], []
    if hrg != "only":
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
        swept = [t for t in nets if t[0] == "registry" or next(s for s in graphs.LARGE if s.tag == t[1]).sweep]
        timing += [("screening", *t) for t in nets] + [("sweep", *t) for t in swept]
        timing += [("benchmark", f, str(n)) for f in graphs.FAMILIES for n in sizes or (BENCH_SIZES_QUICK if quick else BENCH_SIZES)]
        compute += [("bottleneck", s.tag) for s in graphs.bench_specs(quick) if not only or s.name in only or s.tag in only]
    if hrg != "without":
        planned = set(compute)
        compute += [t for t in hrg_tasks(quick, range_chunk_edges) if t not in planned]
    os.makedirs(TASKS, exist_ok=True)
    for name, lst in (("compute", compute), ("timing", timing)):
        with open(os.path.join(TASKS, f"{name}.txt"), "w") as fh:
            fh.write("".join("\t".join(t) + "\n" for t in lst))
    with open(os.path.join(TASKS, "plan.json"), "w") as fh:
        json.dump({"quick": quick, "only": only, "range_chunk_edges": range_chunk_edges, "range_max_edges": range_max_edges,
                   "measures_chunk_edges": measures_chunk_edges, "measures_max_edges": measures_max_edges,
                   "sizes": sizes, "hrg": hrg}, fh, indent=1)
    return len(compute), len(timing)


def hrg_tasks(quick=False, range_chunk_edges=500):
    """The tasks of Section 7: the classes of every graph of graphs.hrg_specs, the attainable range of those whose
    table reports it (the HRGs of Table 3 included, whatever --only and --range-max-edges, since Tables 8 and 9 report
    every edge), and the limit model (the points of Tables 7 and 8, and the curves of Figure 7, among them the
    simulated share of dominated or visibly closed edges). plan leaves out the
    tasks that the rest of the plan already holds."""
    out = []
    for s in graphs.hrg_specs(quick):
        out.append(("hrg", s.tag))
        if getattr(s, "attainable", False) or s.group == "random":
            K = max(1, math.ceil(len(graphs.load(s)[1]) / range_chunk_edges))
            out += [("range", s.tag, str(c), str(K)) for c in range(K)]
    return out + [("hrglimit", p["key"], str(p["samples"])) for p in H.limit_points(quick)] \
        + [("hrgclosed", p["key"], str(p["samples"])) for p in H.closed_points(quick)]


def read_list(path):
    with open(path) as fh:
        return [ln.rstrip("\n").split("\t") for ln in fh if ln.strip()]


# -------------------------------------------------------------------------------------------- one task
def _spec(tag):
    return graphs.spec(tag)


def _network(src, tag):
    """(name, (n, edges)) of a network of Table 5: from LARGE, or a registry graph."""
    if src == "large":
        s = next(s for s in graphs.LARGE if s.tag == tag)
        return s.name, graphs.load_large(s)
    return _spec(tag).name, graphs.load(_spec(tag))


def outputs(t):
    """The files that task t writes (results and provenance)."""
    step, tag = t[0], t[1]
    key = {"range": lambda: f"{int(t[2]):05d}of{int(t[3]):05d}", "measures": lambda: f"{t[2]}-{int(t[3]):05d}of{int(t[4]):05d}",
           "benchmark": lambda: f"{int(t[2]):09d}"}.get(step, lambda: None)()
    tag = t[-1] if step in ("screening", "sweep") else tag
    base = S.path(step, tag, key)[:-5]
    return [base + ".json", base + ".npz", os.path.join(S.RESULTS, "_tasks", "-".join(t).replace("/", "_") + ".json"), _marker(t)]


def forget(task_list, unsolved=False, write=None):
    """Delete the outputs of the tasks of a list (with unsolved: only of the attainable-range and measures chunks
    whose integer programs did not all finish), so that the next submission recomputes them; write the forgotten tasks to a list."""
    gone = []
    for t in read_list(task_list):
        files = outputs(t)
        if not os.path.exists(files[0]):
            continue
        if unsolved and not (t[0] in ("range", "measures") and not np.load(files[1])["solved"].all()):
            continue
        for f in files:
            if os.path.exists(f):
                os.remove(f)
        gone.append(t)
    if write:
        with open(write, "w") as fh:
            fh.write("".join("\t".join(t) + "\n" for t in gone))
    return gone


# Estimated seconds of a task never run before (a task that started and did not finish counts as long)
DEFAULT_SECONDS = {"tightness": 60, "range": 600, "measures": 300, "kstar": 300, "benchmark": 300,
                   "screening": 7200, "sweep": 7200, "hrg": 120, "hrglimit": 600, "hrgclosed": 3600, "bottleneck": 120}


def _marker(t):
    return os.path.join(S.RESULTS, "_tasks", "-".join(t).replace("/", "_") + ".started")


def _group(t):
    """Tasks whose times are alike: one step on one graph (and measure)."""
    return (t[0], t[2]) if t[0] in ("screening", "sweep") else tuple(t[:3]) if t[0] == "measures" else tuple(t[:2])


def batches(task_list, minutes=30.0):
    """Group the tasks of a list that have no output into batches, a line of task indices each: short batches of
    about `minutes` of estimated work (<list>-short.txt), and a batch of its own for each task estimated longer
    (<list>-long.txt). A task's estimate is its last wall time, from results/_tasks or from earlier runs set
    aside as results-*/_tasks, else the median of its group, else DEFAULT_SECONDS."""
    walls, groups = {}, {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results*", "_tasks", "*.json"))):   # results/ sorts last
        try:
            r = json.load(open(p)); walls[tuple(r["task"])] = float(r["wall"])
        except (OSError, ValueError, KeyError):
            pass
    for t, w in walls.items():
        groups.setdefault(_group(list(t)), []).append(w)
    med = {g: float(np.median(v)) for g, v in groups.items()}

    def estimate(t):
        if os.path.exists(_marker(t)):
            return math.inf
        w = walls.get(tuple(t))
        return w if w is not None else med.get(_group(t), DEFAULT_SECONDS[t[0]])
    tasks, target = read_list(task_list), 60 * minutes
    todo = [(estimate(t), i) for i, t in enumerate(tasks) if not os.path.exists(outputs(t)[0])]
    short = []                                               # first fit, longest first
    for e, i in sorted(((e, i) for e, i in todo if e <= target), reverse=True):
        for b in short:
            if b[0] + e <= target:
                b[0] += e; b[1].append(i); break
        else:
            short.append([e, [i]])
    for kind, bs in (("short", [b[1] for b in short]), ("long", [[i] for e, i in todo if e > target])):
        with open(f"{task_list[:-4]}-{kind}.txt", "w") as fh:
            fh.write("".join(" ".join(map(str, sorted(b))) + "\n" for b in bs))
    return len(short), len(todo) - sum(len(b[1]) for b in short)


def run_batch(task_list, batch_file, line, threads, reps, limit, budget, force, resolve=False):
    """Run in turn the tasks of one line of a batch file."""
    with open(batch_file) as fh:
        idx = [int(x) for x in fh.read().splitlines()[line].split()]
    tasks = read_list(task_list)
    for i in idx:
        ran = run(task_list, i, threads, reps, limit, budget, force, resolve)
        log(f"{os.path.basename(task_list)[:-4]} {i} {' '.join(tasks[i])}: {'done' if ran else 'already done'}")


def unsolved(write, only=None):
    """List the chunks of tasks/compute.txt (of the graphs ``only``, tags or names) whose integer programs did not
    all finish, in ``write``, with a batch file of one chunk per line next to it (<write>-long.txt)."""
    tags = {graphs.spec(x).tag for x in only} if only else None
    tasks = [t for t in read_list(os.path.join(TASKS, "compute.txt"))
             if t[0] in ("range", "measures") and (tags is None or t[1] in tags)]
    out = [t for t in tasks if os.path.exists(outputs(t)[1]) and not np.load(outputs(t)[1])["solved"].all()]
    with open(write, "w") as fh:
        fh.write("".join("\t".join(t) + "\n" for t in out))
    with open(write[:-4] + "-long.txt", "w") as fh:
        fh.write("".join(f"{i}\n" for i in range(len(out))))
    return len(out)


def status(write=None):
    """Every planned task, grouped by step and graph (and measure): done; done with integer programs that did not
    finish (a partial rerun: task --resolve, see unsolved); started and not finished (running now, or killed); or
    not started (both a total rerun: slurm/submit.sh). Prints the groups that need a rerun and writes every such
    task, with its status, to ``write``."""
    groups, rerun = {}, []
    for lst in ("compute", "timing"):
        p = os.path.join(TASKS, f"{lst}.txt")
        if not os.path.exists(p):
            continue
        for t in read_list(p):
            out = outputs(t)
            graph = t[2] if t[0] in ("screening", "sweep") else t[1]
            g = groups.setdefault((lst, t[0], graph, t[2] if t[0] == "measures" else ""), [0, 0, 0, 0, 0, 0])
            g[0] += 1                        # planned, done, partial, unsolved programs, started, not started
            if os.path.exists(out[0]):
                u = int((~np.load(out[1])["solved"]).sum()) if t[0] in ("range", "measures") else 0
                if u:
                    g[2] += 1; g[3] += u; rerun.append((lst, "partial", u, t))
                else:
                    g[1] += 1
            elif os.path.exists(out[3]):
                g[4] += 1; rerun.append((lst, "started, not finished", 0, t))
            else:
                g[5] += 1; rerun.append((lst, "not started", 0, t))
    need = [(k, v) for k, v in groups.items() if v[1] < v[0]]
    print(f"{'list':8s} {'step':10s} {'graph':16s} {'measure':8s} {'planned':>7s} {'done':>6s} {'partial (programs)':>19s} "
          f"{'started':>8s} {'not started':>11s}")
    for (lst, step, graph, ms), v in need:
        print(f"{lst:8s} {step:10s} {graph:16s} {ms:8s} {v[0]:7d} {v[1]:6d} {v[2]:8d} ({v[3]:>8,d}) {v[4]:8d} {v[5]:11d}")
    print(f"status: {len(groups) - len(need)} of {len(groups)} groups complete; {len(rerun)} tasks need a rerun "
          f"({sum(r[1] == 'partial' for r in rerun)} partial, {sum(r[1] != 'partial' for r in rerun)} total)")
    if write:
        with open(write, "w") as fh:
            fh.write("".join(f"{lst}\t{st}\t{u}\t" + "\t".join(t) + "\n" for lst, st, u, t in rerun))
    return rerun


def check(paper_tex=None):
    """Whether the run is complete: every planned task has its output, the gather finds no problem, and
    generated/numbers.tex is current; with paper_tex, also every key, table and figure that the manuscript reads.
    Prints a report and returns the number of failures."""
    import collections
    import re
    fails, warns = [], []
    for lst in ("compute", "timing"):
        p = os.path.join(TASKS, f"{lst}.txt")
        if not os.path.exists(p):
            fails.append(f"no tasks/{lst}.txt: run python main.py plan"); continue
        tasks = read_list(p)
        miss = [t for t in tasks if not os.path.exists(outputs(t)[0])]
        if miss:
            by = collections.Counter(t[0] for t in miss)
            fails.append(f"{lst}: {len(miss)} of {len(tasks)} tasks have no output ("
                         + ", ".join(f"{v} {k}" for k, v in sorted(by.items())) + "); slurm/submit.sh runs them")
        uns = [t for t in tasks if t[0] in ("range", "measures") and os.path.exists(outputs(t)[1])
               and not np.load(outputs(t)[1])["solved"].all()]
        if uns:
            warns.append(f"{lst}: {len(uns)} chunks have integer programs that did not finish (the captions say so; "
                         f"python main.py forget --list tasks/{lst}.txt --unsolved, then slurm/submit.sh, reruns them)")
    keys, rows, _, problems = paper.build()
    fails += [f"gather would refuse: {x}" for x in problems]
    gen = os.path.join(ROOT, "generated", "numbers.tex")
    if not os.path.exists(gen):
        fails.append("no generated/numbers.tex: run python main.py gather")
    else:
        disk = dict(re.findall(r"\\csname res@(\w+)\\endcsname\{(.*?)\}\n", open(gen, encoding="utf-8").read()))
        stale = [k for k in keys if disk.get(k) != keys[k]]
        if stale:
            fails.append(f"generated/numbers.tex is older than the results ({len(stale)} keys differ): run python main.py gather")
    if paper_tex:
        tex = open(paper_tex, encoding="utf-8").read()
        allowed_empty = {"RangeMissing", "MeasMissing"}          # sentences that are empty when nothing is missing
        for name, used, have in (("number", set(re.findall(r"\\res\{(\w+)\}", tex)), keys),
                                 ("table", set(re.findall(r"\\resrows\{(\w+)\}", tex)), rows)):
            gone = sorted(used - set(have))
            if gone:
                fails.append(f"the manuscript reads {len(gone)} {name} keys that the results do not give: {', '.join(gone)}")
        empty = sorted(k for k in set(re.findall(r"\\res\{(\w+)\}", tex)) & set(keys) if keys[k] == "" and k not in allowed_empty)
        if empty:
            fails.append(f"empty keys: {', '.join(empty)}")
        figs = [f for f in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", tex)
                if not any(os.path.exists(os.path.join(ROOT, f + x)) for x in ("", ".pdf", ".png"))]
        if figs:
            fails.append(f"missing figures: {', '.join(figs)}")
        if "\\pending{" in tex:
            warns.append(f"{tex.count(chr(92) + 'pending{')} values are still marked \\pending in the manuscript")
    for w in warns:
        print("warning:", w)
    for f in fails:
        print("FAIL:", f)
    print("check: " + ("every task ran and every key is there" if not fails else f"{len(fails)} failures"))
    return len(fails)


def _dispatch(t, threads, reps, limit, budget, force, resolve=False):
    """Run task t; returns True if it ran (False if its output existed)."""
    step = t[0]
    if step == "range":
        return S.range_chunk(_spec(t[1]), int(t[2]), int(t[3]), threads, limit, budget, force, resolve)
    if step == "measures":
        return S.measures_chunk(_spec(t[1]), t[2], int(t[3]), int(t[4]), threads, limit, budget, force, resolve)
    if step == "benchmark":
        return S.benchmark_point(t[1], int(t[2]), threads, reps, force)
    if step == "hrg":
        return H.classify(_spec(t[1]), force)
    if step == "hrglimit":
        return H.limit(t[1], int(t[2]), force)
    if step == "hrgclosed":
        return H.closed(t[1], int(t[2]), force)
    if step == "bottleneck":
        return S.bottleneck(_spec(t[1]), threads, force)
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


def run(task_list, index, threads, reps=5, limit=S.MILP_LIMIT, budget=S.MILP_BUDGET, force=False, resolve=False):
    """Run one task of a list and record its provenance (a rerun of unsolved integer programs, with resolve, in a
    record of its own); returns True if it ran."""
    import orcut
    import scipy
    t = read_list(task_list)[index]
    os.makedirs(os.path.join(S.RESULTS, "_tasks"), exist_ok=True)
    open(_marker(t), "w").close()                            # left behind if the task does not finish
    t0 = time.time(); r0 = resource.getrusage(resource.RUSAGE_SELF)
    ran = _dispatch(t, threads, reps, limit, budget, force, resolve)
    t1 = time.time(); r1 = resource.getrusage(resource.RUSAGE_SELF); rc = resource.getrusage(resource.RUSAGE_CHILDREN)
    if ran:
        rec = {"task": t, "list": os.path.basename(task_list), "start": t0, "end": t1, "wall": t1 - t0,
               "cpu": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime) + rc.ru_utime + rc.ru_stime,
               "cores": int(os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_CPUS_ON_NODE") or threads),
               "threads": int(threads), "reps": int(reps), "resolve": bool(resolve),
               "milp_time_limit": float(limit), "range_budget": float(budget),
               "maxrss_gb": max(r1.ru_maxrss, rc.ru_maxrss) / 1e6,          # Linux: kilobytes
               "host": socket.gethostname(), "cpu_model": _cpu_model(), "cluster": os.environ.get("SLURM_CLUSTER_NAME", ""),
               "slurm": {k: os.environ.get(k, "") for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                                                            "SLURM_JOB_PARTITION")},
               "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                            "numba": numba.__version__, "orcut": orcut.__version__}}
        os.makedirs(os.path.join(S.RESULTS, "_tasks"), exist_ok=True)
        name = "-".join(t).replace("/", "_") + (f"-resolve-{int(t0)}" if resolve else "")
        with open(os.path.join(S.RESULTS, "_tasks", name + ".json"), "w") as fh:
            json.dump(rec, fh, indent=1)
    os.remove(_marker(t))
    return ran


# ---------------------------------------------------------------------------- gather, warmup, download
def gather():
    for s in graphs.REGISTRY:
        S.merge_range(s); S.merge_measures(s)
    for s in graphs.HRG + graphs.HRG_QUICK:
        S.merge_range(s)
    for s in graphs.hrg_specs() + graphs.hrg_specs(quick=True):
        H.check(s)
    for f in graphs.FAMILIES:
        S.merge_benchmark(f)
    return paper.write()


def warmup():
    """Compile every kernel on a small graph, so that the tasks share the numba cache instead of racing."""
    from tqbound import bm_tlw, lower_and_relaxed, upper_end
    graphs.warmup(); H.warmup()
    n, E = graphs.barabasi_albert(60, 3, 1)
    g, ge, ip, ix = S.build(n, np.array(E, np.int64))
    bm_tlw(ip, ix, ge)
    for mode in ((0, 0.0, 0), (1, 0.0, 0), (2, 0.0, 0), (0, 0.0, 1)):
        S.tq(ip, ix, ge, mode, 2)
    adj, deg = S.adjacency(ip, ix)
    edges = [(int(a), int(b)) for a, b in ge[:10]]
    lower_and_relaxed(adj, deg, edges, 0.0, fractions=True)
    upper_end(adj, deg, 0.0, *edges[0])


def download(quick=False):
    """Fetch the raw files of the networks of Table 5; the first task that loads one parses and caches it."""
    for s in graphs.large_specs(quick):
        print(f"{s.name}: {os.path.getsize(graphs.fetch_large(s)) / 1e6:.0f} MB", flush=True)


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
        p.add_argument("--range-max-edges", type=int, default=0, help="no attainable range above this size (0: no limit)")
        p.add_argument("--measures-chunk-edges", type=int, default=500)
        p.add_argument("--measures-max-edges", type=int, default=10_000)
        p.add_argument("--sizes", default=None, help="comma-separated sizes of the runtime benchmark")
        p.add_argument("--hrg", choices=("with", "without", "only"), default="with",
                       help="the hyperbolic random graphs of Section 7: with the rest, without them, or only them")
    p_task.add_argument("--list", required=True)
    p_task.add_argument("--index", type=int, default=None, help="run this one task")
    p_task.add_argument("--batches", default=None, help="a batch file of python main.py batches")
    p_task.add_argument("--batch", type=int, default=None, help="its line (default: SLURM_ARRAY_TASK_ID)")
    p_task.add_argument("--resolve", action="store_true",
                        help="rerun only the integer programs that an existing chunk did not finish")
    for p in (p_task, p_all):
        p.add_argument("--threads", type=int, default=None, help="threads (default: Slurm's cores, else numba's)")
        p.add_argument("--reps", type=int, default=5, help="timing repetitions")
        p.add_argument("--milp-time-limit", type=float, default=S.MILP_LIMIT,
                       help="seconds per integer program (default: %(default)s)")
        p.add_argument("--range-budget", type=float, default=S.MILP_BUDGET,
                       help="seconds of integer programs per task; edges beyond are left unsolved (default: %(default)s)")
        p.add_argument("--force", action="store_true", help="recompute outputs that exist")
    p_forget = sub.add_parser("forget")
    p_forget.add_argument("--list", required=True)
    p_forget.add_argument("--unsolved", action="store_true", help="only chunks whose integer programs did not all finish")
    p_forget.add_argument("--write", default=None, help="write the forgotten tasks to this list")
    sub.add_parser("batches").add_argument("--minutes", type=float, default=30.0, help="work per short batch")
    sub.add_parser("status").add_argument("--write", default=None, help="the tasks that need a rerun, with their status")
    p_uns = sub.add_parser("unsolved")
    p_uns.add_argument("--write", required=True, help="the list of chunks with unsolved integer programs")
    p_uns.add_argument("--only", default=None, help="comma-separated graph names or tags")
    sub.add_parser("check").add_argument("--paper", default=None, help="the manuscript, to check the keys it reads")
    sub.add_parser("gather"); sub.add_parser("warmup")
    sub.add_parser("download").add_argument("--quick", action="store_true")
    a = ap.parse_args()

    if a.cmd in ("plan", "all"):
        nc, nt = plan(a.quick, split_names(a.only) if a.only else None, a.range_chunk_edges, a.range_max_edges or None,
                      a.measures_chunk_edges, a.measures_max_edges, [int(x) for x in a.sizes.split(",")] if a.sizes else None,
                      a.hrg)
        log(f"plan: {nc} compute tasks (tasks/compute.txt), {nt} timing tasks (tasks/timing.txt)")
    if a.cmd in ("task", "all"):
        th = a.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or numba.get_num_threads()
        numba.set_num_threads(min(th, numba.config.NUMBA_NUM_THREADS))
        if a.cmd == "task" and a.index is not None:
            ran = run(a.list, a.index, th, a.reps, a.milp_time_limit, a.range_budget, a.force)
            log(f"{os.path.basename(a.list)[:-4]} {a.index} {' '.join(read_list(a.list)[a.index])}: {'done' if ran else 'already done'}")
        elif a.cmd == "task":
            if not a.batches:
                ap.error("task needs --index or --batches")
            line = a.batch if a.batch is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
            run_batch(a.list, a.batches, line, th, a.reps, a.milp_time_limit, a.range_budget, a.force, a.resolve)
        else:
            for lst in ("compute", "timing"):
                path = os.path.join(TASKS, f"{lst}.txt")
                for i in range(len(read_list(path))):
                    run(path, i, th, a.reps, a.milp_time_limit, a.range_budget, a.force)
    if a.cmd in ("gather", "all"):
        keys, rows, figs, _ = gather()
        log(f"gather: {len(keys)} numbers, {len(rows)} tables, {len(figs)} figures -> generated/, figures_paper/")
    if a.cmd == "warmup":
        warmup(); log("warmup: kernels compiled")
    if a.cmd == "download":
        download(a.quick)
    if a.cmd == "batches":
        for lst in ("compute", "timing"):
            ns, nl = batches(os.path.join(TASKS, f"{lst}.txt"), a.minutes)
            log(f"batches: {lst}, {ns} short (tasks/{lst}-short.txt) and {nl} long (tasks/{lst}-long.txt)")
    if a.cmd == "status":
        status(a.write)
    if a.cmd == "unsolved":
        log(f"unsolved: {unsolved(a.write, split_names(a.only) if a.only else None)} chunks, listed in {a.write}")
    if a.cmd == "check":
        raise SystemExit(1 if check(a.paper) else 0)
    if a.cmd == "forget":
        log(f"forget: {len(forget(a.list, a.unsolved, a.write))} tasks" + (f", listed in {a.write}" if a.write else ""))


if __name__ == "__main__":
    main()
