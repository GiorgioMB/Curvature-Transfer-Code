"""The paper's files, from results/: generated/numbers.tex (every \\res and \\resrows key of the manuscript),
generated/INDEX.md (what each number is and where it comes from), and figures_paper/ (Figures 4 and 5).
Refuses to write if any check in the results failed: a bound violated on some edge, the chain of Theorem 5.2
broken, an answer of screen-then-solve that differs from full evaluation, or tasks run with different
software."""
import datetime as dt
import glob
import json
import os
import re

import numpy as np

from . import graphs
from .steps import MILP_LIMIT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS, GEN, FIG = (os.path.join(ROOT, d) for d in ("results", "generated", "figures_paper"))
TIMING = ("kstar", "screening", "sweep", "benchmark")


def _all(step):
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, step, "*.json"))):
        with open(p) as fh:
            out.append(json.load(fh))
    return out


def f1(x):
    return f"{x:.1f}"


def f3(x):
    return f"{x:.3f}"


def fw(x):
    """A mean width: 0 if every edge has width 0, and <0.001 if it is positive but rounds to 0.000."""
    return "0" if x == 0 else "<0.001" if x < 0.0005 else f"{x:.3f}"


def fint(x):
    return f"{int(x):,}"


def fsec(x):
    return f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cpu(name):
    """'Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz' -> 'Intel Xeon Gold 6248'."""
    for junk in ("(R)", "(TM)", "(tm)", " CPU", " Processor"):
        name = name.replace(junk, "")
    return " ".join(re.sub(r"\b\d+-Core\b", "", re.sub(r"@.*$", "", name)).split())


def _months(starts):
    a, b = (dt.datetime.fromtimestamp(x) for x in (min(starts), max(starts)))
    fa, fb = a.strftime("%B %Y"), b.strftime("%B %Y")
    return fa if fa == fb else f"{a.strftime('%B')}--{fb}" if a.year == b.year else f"{fa}--{fb}"


def _limits():
    """The longest time per integer program (seconds) with which the chunks of each step and graph ran."""
    out = {}
    for p in glob.glob(os.path.join(RESULTS, "_tasks", "*.json")):
        with open(p) as fh:
            r = json.load(fh)
        t = r["task"]
        if t[0] in ("range", "measures"):
            k = tuple(t[:2]) if t[0] == "range" else tuple(t[:3])
            out[k] = max(out.get(k, 0.0), r.get("milp_time_limit", MILP_LIMIT))
    return out


def _dur(sec):
    return f"{sec / 60:g} minutes" if sec < 7200 else f"{sec / 3600:g} hours"


def compute_keys():
    """The keys of the code availability statement, from the provenance of every task (results/_tasks)."""
    recs = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "_tasks", "*.json"))):
        with open(p) as fh:
            recs.append(json.load(fh))
    if not recs:
        return {}, [], []
    keys, problems = {}, []
    core_h = sum(r["wall"] * r["cores"] for r in recs) / 3600
    mem = max(r["maxrss_gb"] for r in recs)
    clusters = sorted({r["cluster"] for r in recs if r["cluster"]})
    keys.update(NumTasks=fint(sum(not r.get("resolve") for r in recs)), CoreHours=fint(round(core_h)) if core_h >= 100 else f"{core_h:.1f}",
                MaxTaskHours=f"{max(r['wall'] for r in recs) / 3600:.1f}",
                PeakMemGB=f"{mem:.1f}" if mem < 10 else f"{mem:.0f}",
                ClusterName=_join([c.capitalize() for c in clusters]) if clusters else "a single machine",
                RunMonth=_months([r["start"] for r in recs]),
                CPUModels=_join(sorted({_cpu(r["cpu_model"]) for r in recs})))
    timing = [r for r in recs if r["task"][0] in TIMING]
    if timing:
        th, rp = sorted({r["threads"] for r in timing}), sorted({r["reps"] for r in timing})
        keys.update(TimingCPU=_join(sorted({_cpu(r["cpu_model"]) for r in timing})),
                    Threads=_join([str(x) for x in th]), Reps=_join([str(x) for x in rp]))
        if len(th) > 1 or len(rp) > 1:
            problems.append(f"timing tasks used different threads {th} or repetitions {rp}")
    for name, key in (("python", "PythonVersion"), ("numpy", "NumpyVersion"), ("scipy", "ScipyVersion"),
                      ("numba", "NumbaVersion"), ("orcut", "OrcutVersion")):
        vs = sorted({r["versions"][name] for r in recs})
        keys[key] = vs[0]
        if len(vs) > 1:
            problems.append(f"tasks ran with different {name} versions: {vs}")
    index = [f"NumTasks, CoreHours (allocated cores x wall time), MaxTaskHours, PeakMemGB, ClusterName, RunMonth, "
             f"CPUModels, TimingCPU (the timing tasks: {', '.join(TIMING)}), Threads, Reps, and the versions: the "
             f"provenance of the {len(recs)} tasks in results/_tasks"]
    return keys, index, problems


def build():
    keys, rows, index, problems = {}, {}, [], []
    order = {s.tag: t for t, s in enumerate(graphs.REGISTRY)}
    prose = {s.tag: (s.prose or s.name) for s in graphs.REGISTRY}

    # ---- Table 2: tightness and the attainable range (non-lazy measure), and the sign errors of BF
    tight = sorted(_all("tightness"), key=lambda r: order.get(r["tag"], 999))
    rng = {r["tag"]: r for r in _all("range")}
    problems += [f"tightness {r['name']}: violations {r['violations']}" for r in tight if any(r["violations"].values())]
    problems += [f"range {r['name']}: {r['violations']} violations of the chain" for r in rng.values() if r["violations"]]
    lines = []
    for r in tight:
        fr = rng.get(r["tag"])
        tail = f"{f1(fr['range_sign'])} & {fw(fr['range_width'])}" if fr and fr["complete"] else "-- & --"
        cells = " & ".join(f"{f1(r[b + '_sign'])} & {fw(r[b + '_width'])}" for b in ("bm", "tlw", "tq"))
        bfw = f1(r["bf_wrong"]) if "bf_wrong" in r else "--"
        lines.append(f"{prose[r['tag']]} & {fint(r['m'])} & {bfw} & {cells} & {tail} \\\\")
    rows["TightnessRows"] = "\n".join(lines)
    if tight:
        keys.update(NumSynthetic=str(sum(r["group"] == "random" for r in tight)),
                    NumReal=str(sum(r["group"] == "real" for r in tight)), NumGraphs=str(len(tight)))
        for k, b in (("TQ", "tq"), ("BM", "bm"), ("TLW", "tlw")):
            keys[f"{k}SignMin"] = f1(min(r[f"{b}_sign"] for r in tight))
            keys[f"{k}SignMax"] = f1(max(r[f"{b}_sign"] for r in tight))
        bfs = [r for r in tight if "bf_errors" in r]
        if bfs:
            neg = sum(r["bf_errors"]["bf_negative"] for r in bfs); nonneg = sum(r["bf_errors"]["bf_nonnegative"] for r in bfs)
            keys.update(BFWrongMin=f1(min(r["bf_wrong"] for r in bfs)), BFWrongMax=f1(max(r["bf_wrong"] for r in bfs)),
                        BFErrCount=fint(neg + nonneg), BFErrNonneg=fint(nonneg))
        index.append("NumSynthetic, NumReal, NumGraphs, TQSign*, BMSign*, TLWSign*, BFWrong*: results/tightness, the "
                     "non-lazy measure on the graphs of Table 2; sign = share of edges whose sign the interval settles, "
                     "decided in integers on the grid 1/(d_i d_j); BFWrong = share of edges on which BF < 0 and "
                     "kappa < 0 disagree; BFErrCount = number of such edges, BFErrNonneg = those with BF >= 0 > kappa")
    comp = [rng[r["tag"]] for r in tight if r["tag"] in rng and rng[r["tag"]]["complete"]]
    zero = [(r, rng[r["tag"]]) for r in tight if r["tag"] in rng and rng[r["tag"]]["complete"]
            and rng[r["tag"]].get("positive_width") == 0]
    if zero:                                         # the local data determines kappa on every edge
        keys.update(ZeroWidthGraphs=_join([prose[r["tag"]] for r, _ in zero]),
                    ZeroWidthSignGap=f1(max(g["range_sign"] - g["tq_sign"] for _, g in zero)),
                    ZeroWidthGapLo=f3(float(np.mean([g["gap_lo"] for _, g in zero]))),
                    ZeroWidthGapHi=f3(float(np.mean([g["gap_hi"] for _, g in zero]))))
        index.append("ZeroWidth*: the graphs whose attainable range has width 0 on every edge, the largest difference "
                     "of settled signs between it and TQ there, and the mean gaps of the two ends of TQ (results/range)")
    if comp:
        keys.update(GapLoMean=f3(np.mean([c["gap_lo"] for c in comp])), GapHiMean=f3(np.mean([c["gap_hi"] for c in comp])),
                    SignGapMax=f1(max(c["range_sign"] - c["tq_sign"] for c in comp)))
        index.append(f"GapLoMean, GapHiMean: non-lazy measure; mean over the {len(comp)} graphs with a complete "
                     "attainable range of the per-graph mean gap between TQ and its ends; SignGapMax: largest difference "
                     "of settled signs, in percentage points (results/range)")
    try:
        with open(os.path.join(ROOT, "tasks", "plan.json")) as fh:
            plan_ = json.load(fh)
    except OSError:
        plan_ = {}
    cap = plan_.get("range_max_edges") or float("inf")
    above = [prose[r["tag"]] for r in tight if r["tag"] not in rng and r["m"] > cap]
    absent = [prose[r["tag"]] for r in tight if r["tag"] not in rng and r["m"] <= cap]
    lim, unsolved = _limits(), {}
    for r in tight:                                  # grouped by the longest time each graph's programs had
        if r["tag"] in rng and not rng[r["tag"]]["complete"]:
            unsolved.setdefault(_dur(lim.get(("range", r["tag"]), MILP_LIMIT)), []).append(prose[r["tag"]])
    clauses = ([f"on {_join(above)}, with more than {fint(cap)} edges, they were not run"] if above else []) \
        + [f"on {_join(g)} some did not finish within {d}" for d, g in unsolved.items()] \
        + ([f"on {_join(absent)} they have not been run"] if absent else [])
    keys["RangeMissing"] = (" The attainable range is missing where its integer programs were not all solved: "
                            + "; ".join(clauses) + ".") if clauses else ""             # a sentence, or nothing
    if plan_.get("measures_max_edges"):
        keys["MeasMaxEdges"] = fint(plan_["measures_max_edges"])
    index.append("RangeMissing: why Table 2 lacks the attainable range of some graphs (the plan's range_max_edges, and "
                 "the longest time per integer program in the provenance, else MILP_LIMIT of experiments/steps.py); "
                 "MeasMaxEdges: the plan's measures_max_edges")

    # ---- Table 3: the most curved edges (non-lazy measure, the graphs of Table 2), with the ranking of BF
    rec = [r for r in tight if "recovery" in r]      # results from before this experiment lack it
    if rec:
        qs = ("1", "5", "10")
        cases = [(side, label, q) for side, label in (("bottom", "Most negative"), ("top", "Most positive")) for q in qs]

        def mean(b, q, side, what):                  # None if some graph lacks it (results of an older commit)
            v = [r["recovery"][b][q][side][what] for r in rec if b in r["recovery"] and what in r["recovery"][b][q][side]]
            return float(np.mean(v)) if len(v) == len(rec) else None

        def cell(x):
            return f1(x) if x is not None else "--"
        rows["RecoveryRows"] = "\n".join(
            f"{label} {q}\\% & {cell(mean('bf', q, side, 'ranked'))} & " + " & ".join(
                f"{cell(mean(b, q, side, 'decided'))} & {cell(mean(b, q, side, 'ranked'))}" for b in ("bm", "tlw", "tq"))
            + " \\\\" for side, label, q in cases)
        wins = sum(mean("tq", q, side, "ranked") >= max(x for x in (mean(b, q, side, "ranked") for b in ("bm", "tlw", "bf"))
                                                       if x is not None) for side, _, q in cases)
        keys.update(RecTopTQMin=f1(min(mean("tq", q, "top", "decided") for q in qs)),
                    RecTopBaseMax=f1(max(mean(b, q, "top", "decided") for b in ("bm", "tlw") for q in qs)),
                    RecBotTQMax=f1(max(mean("tq", q, "bottom", "decided") for q in qs)),
                    RecRankRows="all six rows" if wins == len(cases) else f"{wins} of the six rows")
        alls = [mean("tq", q, side, "all_decided") for side, _, q in cases]
        if None not in alls:
            keys.update(RecAllTQMin=f1(min(alls)), RecAllTQMax=f1(max(alls)))
        bw = [mean("tq", q, "bottom", "width") for q in qs]
        if None not in bw:
            keys.update(RecBotWidthMin=f3(min(bw)), RecBotWidthMax=f3(max(bw)),
                        TQWidthMean=f3(float(np.mean([r["tq_width"] for r in rec]))))
        base = [prose[r["tag"]] for r in rec if any(r["recovery"][b][q]["bottom"]["decided"] > 0 for b in ("bm", "tlw") for q in qs)]
        keys["RecBotBaseGraphs"] = _join(base) if base else "no graph"
        index.append(f"RecoveryRows, RecTopTQMin, RecTopBaseMax, RecBotTQMax, RecRankRows, RecAllTQ*, RecBotBaseGraphs: "
                     f"the q% most negatively and most positively curved edges (non-lazy measure), mean over the "
                     f"{len(rec)} graphs of Table 2 of the share each bound decides given the threshold, of the share "
                     f"recovered by ranking on the midpoint of the interval (BF: on BF), and of the share of all edges "
                     f"decided at that threshold; RecBotWidth*: the mean width of TQ on the most negative q% (TQWidthMean: "
                     f"on all edges); RecBotBaseGraphs: the graphs on which BM or TLW decide any of the most negative "
                     f"edges (results/tightness)")

    # ---- Figure 5: every threshold (Algorithm 1, non-lazy measure)
    sw = _all("sweep")
    problems += [f"sweep {r['name']}: answer differs from full evaluation at threshold {c['theta']}"
                 for r in sw for c in r["checks"] if not c["same_answer"]]
    if sw:
        for b, kb in (("tq", "TQ"), ("bm", "BM"), ("tlw", "TLW")):
            keys[f"Sweep{kb}DecMin"] = f1(min(r[b]["decided_min"] for r in sw))
            keys[f"Sweep{kb}SpeedMed"] = f1(float(np.median([r[b]["speedup_bulk_median"] for r in sw])))
        keys["SweepTQSpeedMin"] = f1(min(r["tq"]["speedup_min"] for r in sw))
        keys["SweepMaxEdges"] = fint(max(r["m"] for r in sw))
        index.append(f"Sweep*DecMin (smallest share decided at any threshold k/1000 in [-2, 1] and any network), "
                     f"Sweep*SpeedMed (median over networks of the median measured speedup over the thresholds k/20 "
                     f"between the 1% and 99% quantiles of kappa), SweepTQSpeedMin (smallest measured speedup): "
                     f"results/sweep, {len(sw)} networks")

    # ---- the other measures (after Table 2; Tables 6 and 7)
    meas = sorted(_all("measures"), key=lambda r: order.get(r["tag"], 999))
    if meas:
        gl, gh, sg = [], [], []
        for name in ("lazy", "half", "degree"):
            problems += [f"measures {m['name']} {name}: {m[name]['violations']} violations" for m in meas
                         if m[name]["violations"]]
            ok = [m[name] for m in meas if m[name]["complete"]]
            if ok:
                gl.append(np.mean([o["gap_lo"] for o in ok])); gh.append(np.mean([o["gap_hi"] for o in ok]))
                sg.append(max(o["range_sign"] - o["tq_sign"] for o in ok))
        keys.update(MeasGapLo=f3(max(gl)), MeasGapHi=f3(max(gh)), MeasSignGap=f1(max(sg)))
        label = {"lazy": "the lazy measure", "half": "idleness~$1/2$", "degree": "the degree-biased walk"}
        lim, miss = _limits(), []
        for nm in ("lazy", "half", "degree"):
            by = {}
            for m in meas:
                if not m[nm]["complete"]:
                    by.setdefault(_dur(lim.get(("measures", m["tag"], nm), MILP_LIMIT)), []).append(prose[m["tag"]])
            miss += [f"for {label[nm]} on {_join(g)} some did not finish within {d}" for d, g in by.items()]
        keys["MeasMissing"] = (" The attainable range is missing where its integer programs were not all solved: "
                               + "; ".join(miss) + ".") if miss else ""

        def mcell(mr, name, what):
            o, fmt = mr[name], (f1 if what == "sign" else fw)
            return f"{fmt(o['tq_' + what])} & " + (fmt(o["range_" + what]) if o["complete"] else "--")
        for what, key in (("sign", "MeasuresSignRows"), ("width", "MeasuresWidthRows")):
            rows[key] = "\n".join(f"{prose[mr['tag']]} & {fint(mr['m'])} & "
                                  + " & ".join(mcell(mr, n, what) for n in ("lazy", "half", "degree")) + " \\\\"
                                  for mr in meas)
        index.append(f"MeasGapLo, MeasGapHi, MeasSignGap, MeasuresSignRows, MeasuresWidthRows: the lazy measure, "
                     f"idleness 1/2 (computed at w_j and rescaled by Corollary 5.4) and the degree-biased walk, on "
                     f"{len(meas)} graphs: the largest mean gaps and sign difference, and per graph the settled signs "
                     f"and mean widths of TQ and the attainable range (results/measures)")

    # ---- the attainable range as a stage of Algorithm 1 (the paragraph after Theorem 5.2)
    ks = [k for k in _all("kstar") if k.get("undecided", 0) >= 100]
    if ks:
        keys.update(KStarDecMin=f1(min(k["decided_by_kstar"] for k in ks)),
                    KStarDecMax=f1(max(k["decided_by_kstar"] for k in ks)),
                    KStarSlowMin=f1(min(k["slowdown"] for k in ks)), KStarSlowMax=f1(max(k["slowdown"] for k in ks)))
        index.append(f"KStarDec*, KStarSlow*: {len(ks)} graphs with at least 100 edges left undecided by TQ; share of "
                     "them decided by the lower end of the attainable range and its relaxation without free degrees, and the time of "
                     "TQ -> attainable range -> orcut over that of TQ -> orcut (solve times; building the local graphs is "
                     "not counted, which favors this stage) (results/kstar)")

    # ---- Table 4: screen-then-solve
    scr = sorted(_all("screening"), key=lambda r: r["m"])
    problems += [f"screening {r['name']}: the answer differs from full evaluation" for r in scr if not r["same_answer"]]
    if scr:
        rows["ScreeningRows"] = "\n".join(
            f"{r['name']} & {fint(r['m'])} & {fint(r['dmax'])} & {fsec(r['t_full'])} & {fsec(r['t_tq'])} & "
            f"{f1(r['decided'])} & {f1(r['speedup'])}$\\times$ \\\\" for r in scr)
        sp = [r["speedup"] for r in scr]
        keys.update(MaxEdges=fint(max(r["m"] for r in scr)), TQFracMin=f1(min(r["tq_frac"] for r in scr)),
                    TQFracMax=f1(max(r["tq_frac"] for r in scr)), DecMin=f1(min(r["decided"] for r in scr)),
                    DecMax=f1(max(r["decided"] for r in scr)), STSSpeedMin=f1(min(sp)), STSSpeedMax=f1(max(sp)),
                    STSSpeedMed=f1(float(np.median(sp))))
        index.append(f"ScreeningRows, MaxEdges, TQFrac*, Dec*, STSSpeed*: {len(scr)} networks (results/screening); "
                     "full evaluation and the transport solver use orcut in integer arithmetic; times are medians")

    ck, cidx, cprob = compute_keys()
    keys.update(ck); index += cidx; problems += cprob
    return keys, rows, index, problems


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    return plt


STYLE = {"t_full": dict(color="0.3", marker="o", label="full evaluation"), "tq": dict(color="C0", marker="s", label="TQ"),
         "bf": dict(color="C2", marker="^", label="BF"), "bm": dict(color="C1", marker="v", label="BM"),
         "tlw": dict(color="C3", marker="D", label="TLW")}     # one color and marker per method, in every figure
STYLE["t_tq"], STYLE["t_bf"] = STYLE["tq"], STYLE["bf"]


def runtime_figures():
    """Figure 4: total time of full evaluation, TQ, and BF against |E|, one panel per family, all panels on the
    same axes."""
    plt = _plt()
    from matplotlib.ticker import NullFormatter
    names = {"er": "Erd\u0151s\u2013R\u00e9nyi", "ba": "Barab\u00e1si\u2013Albert", "rgg": "random geometric",
             "ws": "Watts\u2013Strogatz"}
    bench = _all("benchmark")
    keys = ("t_full", "t_tq", "t_bf")
    ms = [p["m"] for b in bench for p in b["points"]]
    ts = [p[k] for b in bench for p in b["points"] for k in keys]
    made = []
    for b in bench:
        pts = b["points"]
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        for k in keys:
            ax.loglog([p["m"] for p in pts], [p[k] for p in pts], lw=1, ms=3, **STYLE[k])
        ax.set_xlim(min(ms) / 1.5, max(ms) * 1.5); ax.set_ylim(min(ts) / 2, max(ts) * 2)
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())   # no collisions
        ax.set_xlabel("$|E|$"); ax.set_ylabel("time (s)"); ax.set_title(names.get(b["family"], b["family"]), fontsize=9)
        ax.grid(True, which="both", lw=0.3, alpha=0.5); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
        fig.tight_layout()
        made.append(os.path.join(FIG, f"runtime_scaling_{b['family']}.pdf"))
        fig.savefig(made[-1]); plt.close(fig)
    return made


def sweep_figure():
    """Figure 5: share decided (left) and measured speedup (right) against the threshold, median over the
    networks with the range shaded."""
    files = sorted(glob.glob(os.path.join(RESULTS, "sweep", "*.npz")))
    if not files:
        return []
    plt = _plt()
    data = [np.load(f) for f in files]
    th, tm = data[0]["theta"], data[0]["theta_measured"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for b in ("tq", "bm", "tlw"):
        st = STYLE[b]
        Y = np.vstack([d[f"decided_{b}"] for d in data])
        axes[0].plot(th, np.median(Y, axis=0), lw=1, color=st["color"], label=st["label"])
        axes[0].fill_between(th, Y.min(axis=0), Y.max(axis=0), color=st["color"], alpha=0.15, lw=0)
        M = np.vstack([d[f"speedup_measured_{b}"] for d in data])
        axes[1].plot(tm, np.median(M, axis=0), lw=1, ms=3, color=st["color"], marker=st["marker"])
        axes[1].fill_between(tm, M.min(axis=0), M.max(axis=0), color=st["color"], alpha=0.15, lw=0)
    axes[0].set_ylabel("decided (%)"); axes[1].set_ylabel("speedup"); axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel(r"threshold $\vartheta$"); ax.grid(True, lw=0.3, alpha=0.5)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = os.path.join(FIG, "sweep.pdf")
    fig.savefig(path); plt.close(fig)
    return [path]


def write():
    keys, rows, index, problems = build()
    if problems:
        raise SystemExit("refusing to write the paper's numbers:\n  " + "\n  ".join(problems))
    os.makedirs(GEN, exist_ok=True)
    out = ["% generated by experiments/paper.py; do not edit"]
    out += [f"\\expandafter\\def\\csname res@{k}\\endcsname{{{keys[k]}}}" for k in sorted(keys)]
    out += [f"\\expandafter\\def\\csname resrows@{k}\\endcsname{{%\n{rows[k].rstrip()}\n}}" for k in sorted(rows)]
    with open(os.path.join(GEN, "numbers.tex"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    figs = runtime_figures() + sweep_figure()
    with open(os.path.join(GEN, "INDEX.md"), "w") as fh:
        fh.write("# Provenance of the numbers in generated/numbers.tex\n\n" + "".join(f"- {x}\n" for x in index))
        fh.write("\n## Values\n\n| Key | Value |\n|---|---|\n" + "".join(f"| {k} | {keys[k]} |\n" for k in sorted(keys)))
        fh.write(f"\nFigures: {', '.join(os.path.relpath(f, ROOT) for f in figs) or 'none'}\n")
    return keys, rows, figs, problems
