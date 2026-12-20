"""The paper's files, from results/: generated/numbers.tex (every \\res and \\resrows key of the manuscript),
generated/INDEX.md (what each number is and where it comes from), and figures_paper/ (Figures 5 to 7).
Refuses to write if any check in the results failed: a bound violated on some edge, the chain of Theorem 5.2
broken, an answer of screen-then-solve that differs from full evaluation, or tasks run with different
software."""
import datetime as dt
import glob
import json
import math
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

def range_missing(total, per_table):
    """The sentence RangeMissing of Section 7: where the integer program for the upper end did not finish, what the
    entries marked with a dagger give. per_table: (label, number of such edges) for each table that reports them."""
    if not total:
        return ""
    parts = [f"{fint(n)} in Table~\\ref{{{lab}}}" for lab, n in per_table if n]
    if len(parts) == 1:
        parts = [f"all in Table~\\ref{{{next(lab for lab, n in per_table if n)}}}"]
    return (f" The upper end $\\overline\\kappa^\\star$ comes from one integer program per edge, which ran with a time "
            f"limit and did not finish on {fint(total)} edges ({_join(parts)}). On such an edge the lower end "
            "$\\underline\\kappa^\\star$, a minimum cut, is still exact, and $\\overline\\kappa^\\star$ lies between "
            "it and the smaller of two upper bounds that need no integer program: the relaxation without free degrees "
            "and $\\overline\\kappa_{\\rm TQ}$. Entries marked~$^\\dagger$, and the matching intervals in the text, "
            "give the range that these bounds leave for each statistic: an unsolved edge counts at one end as a "
            "single point of width~$0$ with a settled sign, and at the other as no single point, as wide as the bounds "
            "allow, and with a settled sign only if $\\underline\\kappa^\\star\\ge0$ or TQ settles it.")


def _bracket(lo, hi, fmt, mark=""):
    a, b = fmt(lo), fmt(hi)
    return f"{a}{mark}" if a == b else f"{a}--{b}{mark}"



def fint(x):
    return f"{int(x):,}"


def fnum(x):
    """An integer with {,} between thousands, which reads the same in text and in math."""
    return f"{int(x):,}".replace(",", "{,}")


def fpct(x):
    """A percentage: one decimal, two below 1."""
    return f"{x:.1f}" if x >= 1 or x == 0 else f"{x:.2f}"


def fsig(x):
    """x > 0 to one significant figure, with {,} between thousands: 5011.9 -> 5{,}000."""
    e = math.floor(math.log10(x))
    v = round(x / 10 ** e) * 10 ** e
    return fnum(v) if v >= 1 else f"{v:.{-e}f}"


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

    # ---- Table 3: tightness and the attainable range (non-lazy measure), and the sign errors of BF
    tight = sorted(_all("tightness"), key=lambda r: order.get(r["tag"], 999))
    rng = {r["tag"]: r for r in _all("range")}
    problems += [f"tightness {r['name']}: violations {r['violations']}" for r in tight if any(r["violations"].values())]
    problems += [f"range {r['name']}: {r['violations']} violations of the chain" for r in rng.values() if r["violations"]]
    lines = []
    for r in tight:
        fr = rng.get(r["tag"])
        if fr and fr["complete"]:
            tail = f"{f1(fr['range_sign'])} & {fw(fr['range_width'])}"
        elif fr and fr.get("chunks_done") == fr.get("chunks") and "range_sign_lo" in fr:
            tail = f"{_bracket(fr['range_sign_lo'], fr['range_sign_hi'], f1, '$^\\dagger$')} & {_bracket(fr['range_width_lo'], fr['range_width_hi'], f3, '$^\\dagger$')}"
        else:
            tail = "-- & --"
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
                     "non-lazy measure on the graphs of Table 3; sign = share of edges whose sign the interval settles, "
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
    tot_uns = sum(r["unsolved"] for r in rng.values())
    disk_tags = {graphs.spec(name).tag for name in graphs.SMALL_DISK.values()} \
        | {s.tag for s in graphs.HRG if "small disk" in s.roles}
    per_table = [("tab:tightness", {r["tag"] for r in tight}),
                 ("tab:hrg-temp", {s.tag for s in graphs.HRG if "temperature" in s.roles}), ("tab:hrg-small", disk_tags)]
    keys["RangeMissing"] = range_missing(tot_uns, [(lab, sum(rng[t]["unsolved"] for t in tags if t in rng))
                                                   for lab, tags in per_table])
    index.append("RangeMissing: a sentence, or nothing if every integer program finished; the number of edges whose "
                 "upper end did not finish, by table (results/range, unsolved), and how the entries marked with a "
                 "dagger bracket them (steps.merge_range: range_sign_lo/hi, range_width_lo/hi)")
    if plan_.get("measures_max_edges"):
        keys["MeasMaxEdges"] = fint(plan_["measures_max_edges"])
    index.append("RangeMissing: why Table 3 lacks the attainable range of some graphs (the plan's range_max_edges, and "
                 "the longest time per integer program in the provenance, else MILP_LIMIT of experiments/steps.py); "
                 "MeasMaxEdges: the plan's measures_max_edges")

    # ---- Table 4: the most curved edges (non-lazy measure, the graphs of Table 3), with the ranking of BF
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
                     f"{len(rec)} graphs of Table 3 of the share each bound decides given the threshold, of the share "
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

    # ---- the other measures (after Table 3; Tables 12 and 13)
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

    # ---- Table 5: screen-then-solve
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
    _bottleneck(keys, rows, index, problems)
    _hrg(keys, rows, index, problems)
    _limit_curves(keys, index, problems)
    return keys, rows, index, problems


# ---- Table 6: the over-squashing regime on the node-classification benchmarks (steps.bottleneck)
def _bottleneck(keys, rows, index, problems):
    """BottleneckRows and Bottleneck*: Table 6, from results/bottleneck, in the order of graphs.bench_specs; gather
    refuses to write if TQ, BM or TLW misses kappa on an edge."""
    from . import steps as S
    res = {r["tag"]: r for r in _all("bottleneck")}
    rs = [res[s.tag] for s in graphs.bench_specs() if s.tag in res]
    if not rs:
        return
    problems += [f"bottleneck {r['name']}: {b.upper()} misses kappa on {v} edges"
                 for r in rs for b, v in r["violations"].items() if v]
    ds, bounds = [str(d) for d in S.BOTTLENECK_DELTAS], ("bm", "tlw", "tq")
    names = {"1/4": "Quarter", "1": "One"}

    def inside(r, d):
        return 100 * r["deltas"][d]["inside"] / r["m"]

    def decided(r, d, b):
        return 100 * (r["deltas"][d][f"{b}_in"] + r["deltas"][d][f"{b}_out"]) / r["m"]

    rows["BottleneckRows"] = "\n".join(
        f"{r['name']} & {fint(r['m'])} & ${r['kappa_min']:.2f}$ & {f1(100 * r['bf_above_kappa'] / r['m'])} & "
        + " & ".join(f"{f1(inside(r, d))} & " + " & ".join(f1(decided(r, d, b)) for b in bounds) for d in ds)
        + " \\\\" for r in rs)
    keys.update(BottleneckGraphs=str(len(rs)), BottleneckKappaMin=f"{min(r['kappa_min'] for r in rs):.2f}",
                BottleneckBFAboveMax=f1(max(100 * r["bf_above_kappa"] / r["m"] for r in rs)),
                BottleneckBFMiss=fint(sum(v["bf_miss"] for r in rs for v in r["deltas"].values())))
    for d in ds:
        keys[f"BottleneckIn{names[d]}Max"] = f1(max(inside(r, d) for r in rs))
        keys[f"BottleneckTQGain{names[d]}Max"] = f1(max(decided(r, d, "tq") - decided(r, d, "bm") for r in rs))
        for b in bounds:
            keys[f"Bottleneck{b.upper()}{names[d]}Min"] = f1(min(decided(r, d, b) for r in rs))
    index.append("BottleneckRows, Bottleneck*: Table 6, results/bottleneck; non-lazy measure; per graph, the edges, the "
                 "smallest kappa, the share of edges with BF > kappa, and for delta = 1/4 and 1 the share of edges with "
                 "kappa <= -2 + delta and the shares for which BM, TLW and TQ decide it (%). In*Max: the largest share in "
                 "the regime; BM*Min, TLW*Min, TQ*Min: the smallest share a bound decides; TQGain*Max: the largest "
                 "difference over the graphs, in percentage points, between the shares TQ and BM decide; BFMiss: the edges, "
                 "over all graphs and both deltas, that BF puts out of the regime although kappa is in it")


# ---- Tables 7 to 10: the hyperbolic random graphs of Section 7 (experiments/hrg.py)
_T_NAMES = {0.0: "Zero", 0.25: "Quarter", 0.5: "Half", 0.75: "ThreeQ", 0.9: "NineT", 1.0: "One"}
_FRACTIONS = {0.75: "3/4"}


def _hrg(keys, rows, index, problems):
    """The keys of Tables 7 to 10, from results/hrg, hrglimit, range and hrgcheck; none before the classes exist."""
    cls = {r["tag"]: r for r in _all("hrg")}
    lim = {r["key"]: r for r in _all("hrglimit")}
    rng = {r["tag"]: r for r in _all("range")}
    problems += [f"hrg {r['name']}: {r['violations']} dominated or visibly closed edges with a relaxation above the "
                 "lower end (Lemma 6.1)" for r in _all("hrgcheck") if r["violations"]]
    problems += [f"hrglimit {r['key']}: the condition of Theorem 6.2 (i) holds on {r['condition']:.5f} of the typical "
                 f"edges, more than 5 standard errors from c(alpha) = {r['c_alpha']:.5f}"
                 for r in lim.values() if "condition" in r and abs(r["condition"] - r["c_alpha"]) > 5 * r["condition_se"]]
    if not cls:
        return

    def share(c, k):
        return fpct(100 * c[k])

    def limit_value(s):                          # D_0 or D_T at the density of s, or None
        r = lim.get(f"a{s.alpha:g}_T{s.T:g}") or lim.get(f"quick_a{s.alpha:g}_T{s.T:g}")
        return None if r is None or s.T >= 1 else r["D"][min(range(len(r["nus"])), key=lambda t: abs(r["nus"][t] - s.nu))]

    def limit_cell(s):
        v = limit_value(s)
        return "--" if v is None else fpct(100 * v)

    def attainable(tag, mark=""):                # share of edges whose attainable range is a point, mean width
        g = rng.get(tag)
        if not g:
            return ("--", "--")
        if g["complete"]:
            return (fpct(100 * (1 - g["positive_width"] / g["m"])), fw(g["range_width"]))
        if g.get("chunks_done") == g.get("chunks") and "range_width_lo" in g:
            p_lo = 100 * (1 - (g["positive_width"] + g["unsolved"]) / g["m"])
            p_hi = 100 * (1 - g["positive_width"] / g["m"])
            return (_bracket(p_lo, p_hi, fpct, mark), _bracket(g["range_width_lo"], g["range_width_hi"], f3, mark))
        return ("--", "--")

    pool = [s for s in graphs.HRG if s.tag in cls] or [s for s in graphs.HRG_QUICK if s.tag in cls]   # or a smoke run

    def graphs_of(role):
        return [s for s in pool if role in s.roles]

    # Table 7: density at T = 0, alpha = 1 by increasing nu, then alpha = 3/4
    dens = sorted(graphs_of("density"), key=lambda s: (s.alpha != 1, s.nu))
    rows["HRGDensityRows"] = "\n".join(
        (f"$\\nu={s.nu:.4g}$" if s.alpha == 1 else f"$\\alpha={_FRACTIONS.get(s.alpha, f'{s.alpha:g}')}$, $\\nu={s.nu:.4g}$")
        + f" & {f1(cls[s.tag]['mean_degree'])} & {limit_cell(s)} & {share(cls[s.tag], 'dominated')} & "
        f"{share(cls[s.tag], 'visibly_closed')} & {share(cls[s.tag], 'open')} \\\\" for s in dens)
    for key, group in (("HRGDensityMaxDev", [s for s in dens if s.alpha == 1]), ("HRGAlphaDev", [s for s in dens if s.alpha != 1])):
        dev = [abs(cls[s.tag]["dominated"] - limit_value(s)) for s in group if limit_value(s) is not None]
        if dev:
            keys[key] = f1(100 * max(dev))
    one = [s for s in dens if s.alpha == 1]
    if one:
        keys.update(HRGSparseN=fnum(one[0].n), HRGNuZero=f"{graphs.NU0:g}", HRGDensityDegFirst=f1(cls[one[0].tag]["mean_degree"]),
                    HRGDensityDegLast=f"{cls[one[-1].tag]['mean_degree']:.0f}", HRGDensityOpenLast=share(cls[one[-1].tag], "open"))
    for suffix, pts in (("Zero", [r for r in lim.values() if r["T"] == 0]), ("T", [r for r in lim.values() if r["T"] > 0])):
        if pts:
            keys[f"HRGMCSamples{suffix}"] = fnum(min(r["samples"] for r in pts))
            keys[f"HRGLimitSE{suffix}"] = f"{100 * max(max(r['se']) for r in pts):.2g}"

    # Table 8: temperature at the mean degree of T = 0
    temp = sorted(graphs_of("temperature"), key=lambda s: s.T)
    lines = []
    for s in temp:
        c = cls[s.tag]
        point, width = attainable(s.tag, "$^\\dagger$")
        lines.append(f"$T={s.T:g}$ & {s.nu:.3g} & {f1(c['mean_degree'])} & {limit_cell(s)} & {share(c, 'dominated')} & "
                     f"{share(c, 'visibly_closed')} & {share(c, 'open')} & {point} & {width} \\\\")
        name = _T_NAMES.get(s.T)
        if name:
            p_prose, w_prose = attainable(s.tag)
            keys.update({f"HRGDominated{name}": share(c, "dominated"), f"HRGVisiblyClosed{name}": share(c, "visibly_closed"),
                         f"HRGSinglePoint{name}": p_prose, f"HRGWidth{name}": w_prose})
    rows["HRGTemperatureRows"] = "\n".join(lines)
    by_T = {s.T: s for s in temp}
    if 0.0 in by_T:
        keys["HRGFixedDegree"] = f1(cls[by_T[0.0].tag]["mean_degree"])
    if 0.9 in by_T:
        keys["HRGNineTDeg"] = f1(cls[by_T[0.9].tag]["mean_degree"])
    if 1.0 in by_T:
        keys.update(HRGTOneR=f"{graphs.T_ONE_R:.2f}", HRGTOneNu=f"{graphs.NU_ONE:.2f}")

    # Table 10: the growth of the mean degree with n at T = 1
    grow = sorted(graphs_of("growth"), key=lambda s: s.n)
    rows["HRGTOneRows"] = "\n".join(
        f"$n={fnum(s.n)}$ & {f1(cls[s.tag]['mean_degree'])} & {share(cls[s.tag], 'dominated')} & "
        f"{share(cls[s.tag], 'visibly_closed')} & {share(cls[s.tag], 'open')} \\\\" for s in grow)
    if grow:
        a, b = cls[grow[0].tag], cls[grow[-1].tag]
        keys.update(HRGTOneNSmall=fnum(grow[0].n), HRGTOneNLarge=fnum(grow[-1].n), HRGTOneDegSmall=f1(a["mean_degree"]),
                    HRGTOneDegLarge=f1(b["mean_degree"]), HRGTOneDominatedSmall=share(a, "dominated"),
                    HRGTOneDominatedLarge=share(b, "dominated"))

    # Table 9: the small disk of Table 3 at five temperatures
    disk = {T: graphs.spec(name) for T, name in graphs.SMALL_DISK.items()}
    disk.update({s.T: s for s in graphs_of("small disk")})
    disk = {T: s for T, s in sorted(disk.items()) if s.tag in cls}
    lines = []
    for T, s in disk.items():
        c = cls[s.tag]
        point, width = attainable(s.tag, "$^\\dagger$")
        lines.append(f"$T={T:g}$ & {c['mean_degree']:.0f} & {share(c, 'open_pairs')} & {share(c, 'dominated')} & "
                     f"{share(c, 'visibly_closed')} & {share(c, 'open')} & {point} & {width} \\\\")
        name = _T_NAMES.get(T)
        if name in ("Zero", "Half", "One"):
            keys.update({f"HRGSmallDiskDeg{name}": f"{c['mean_degree']:.0f}", f"HRGSmallDiskDominated{name}": share(c, "dominated"),
                         f"HRGSmallDiskVisiblyClosed{name}": share(c, "visibly_closed"),
                         f"HRGSmallDiskOpen{name}": share(c, "open"), f"HRGSmallDiskOpenPairs{name}": share(c, "open_pairs")})
    rows["HRGSmallDiskRows"] = "\n".join(lines)
    ref = next((s for s in graphs.HRG if "small disk" in s.roles), None)
    if disk and ref:
        keys.update(HRGSmallDiskN=fnum(ref.n), HRGSmallDiskR=f"{ref.R:g}", HRGSmallDiskNu=f"{ref.nu:.0f}")

    # the large disk: open edges at T = 0 and 0.5
    large = sorted(graphs_of("large disk"), key=lambda s: s.T)
    if large:
        keys.update(HRGLargeDiskN=fnum(large[0].n), HRGLargeDiskNu=f"{large[0].nu:g}", HRGLargeDiskR=f"{large[0].R:.1f}")
        keys.update({f"HRGLargeDiskOpen{_T_NAMES[s.T]}": share(cls[s.tag], "open") for s in large})
    keys["HRGUnsolved"] = fint(sum(rng[s.tag]["unsolved"] for s in [*temp, *disk.values()] if s.tag in rng))
    index.append("HRG*: Tables 7 to 10, experiments/hrg.py. Dominated, visibly closed, open: results/hrg, the classes of "
                 "every edge from its local data (shares of all edges, in %); open pairs: the mean over open edges of the "
                 "share of the pairs of U_i x U_j that are open; mean degree: 2m over the vertices with an edge. D_0, "
                 "D_T: results/hrglimit, Monte Carlo over typical edges of the limit model; HRGLimitSE*: the largest "
                 "standard error, in percentage points. Single point and width: results/range, the attainable range of "
                 "every edge for the non-lazy measure, as in Table 3 ('--' until every integer program has finished; "
                 "HRGUnsolved counts the edges whose program has not). gather refuses to write if a dominated or "
                 "visibly closed edge has a relaxation above its lower end (results/hrgcheck), or if the share of "
                 "typical edges that meets the condition of Theorem 6.2 (i) is more than 5 standard errors from c(alpha)")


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
    """Figure 5: total time of full evaluation, TQ, and BF against |E|, one panel per family, all panels on the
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
    """Figure 6: share decided (left) and measured speedup (right) against the threshold, median over the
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


# ---- Figure 7: the limit model over the density (experiments/hrg.py, the points curve_*)
_CURVE_COLORS = {0.75: "#6baed6", 1.0: "#1f77b4", 1.5: "#08306b"}   # light to dark with alpha; #1f77b4 is the Accent


def _curves():
    """The points curve_* of results/hrglimit by (alpha, T), or those of a smoke run if there are none."""
    lim = _all("hrglimit")
    for prefix in ("curve_", "quick_curve_"):
        got = {(r["alpha"], r["T"]): r for r in lim if r["key"].startswith(prefix)}
        if got:
            return got
    return {}


def _closed():
    """The points closed_* of results/hrgclosed by alpha, sorted by density, or those of a smoke run if there are none."""
    pts = _all("hrgclosed")
    for prefix in ("closed_", "quick_closed_"):
        got = sorted((r for r in pts if r["key"].startswith(prefix)), key=lambda r: r["nu"])
        if got:
            out = {}
            for r in got:
                out.setdefault(r["alpha"], []).append(r)
            return out
    return {}


def _d0_at(alpha, nu):
    """D_0 and its standard error at (alpha, nu) from a point of results/hrglimit that holds nu, or None."""
    for r in _all("hrglimit"):
        if r["T"] == 0 and r["alpha"] == alpha:
            for k, x in enumerate(r["nus"]):
                if abs(x - nu) <= 1e-6 * max(1.0, nu):
                    return r["D"][k], r["se"][k]
    return None


def _limit_curves(keys, index, problems):
    """HRGBoundCrossNu: the smallest density of the grid at which, for alpha = 1 and T = 0, the bound of the proof
    of Theorem 6.2 (iv) on the share of dominated or visibly closed edges reaches D_0. HRGClosed*: the simulated share
    of dominated or visibly closed edges of the right of Figure 7, whose share of dominated edges must agree with D_0
    within five standard errors, or gather refuses to write."""
    r = _curves().get((1.0, 0.0))
    if r and "at_most_two" in r:
        bound, d = 1 - 2 * np.array(r["at_most_two"]), np.array(r["D"])
        above = np.nonzero(bound >= d)[0]
        if len(above):
            keys["HRGBoundCrossNu"] = fsig(r["nus"][above[0]])
        index.append("HRGBoundCrossNu: results/hrglimit/curve_a1_T0; the first density of the grid (one significant "
                     "figure) at which 1 - 2 P(Q holds at most two points), the bound of the proof of Theorem 6.2 (iv), "
                     "is at least D_0")
    clo = _closed()
    if not clo:
        return
    allp = [q for rs in clo.values() for q in rs]
    from . import hrg as H
    keys.update(HRGClosedSamples=fnum(min(q["samples"] for q in allp)), HRGClosedCap=fnum(H.CLOSED_CAP),
                HRGClosedSE=f"{100 * max(q['closed_se'] for q in allp):.2g}",
                HRGClosedUnresolved=f"{100 * max(q['unresolved'] for q in allp):.2g}")
    for q in allp:
        d0 = _d0_at(q["alpha"], q["nu"])
        if d0 and abs(q["dominated"] - d0[0]) > 5 * math.hypot(math.sqrt(d0[0] * (1 - d0[0]) / q["samples"]), d0[1]) \
                + 1 / q["samples"]:                          # the standard error if the share is D_0; continuity
            problems.append(f"hrgclosed {q['key']}: the simulated share of dominated edges, {q['dominated']:.4f}, is "
                            f"not within five standard errors of D_0 = {d0[0]:.4f}")
    cls = {c["tag"]: c for c in _all("hrg")}
    dev = []
    for s in graphs.HRG:
        if s.tag in cls and s.T == 0 and "density" in s.roles and s.alpha == 1:
            q = next((q for q in clo.get(s.alpha, []) if abs(q["nu"] - s.nu) <= 1e-6 * max(1.0, s.nu)), None)
            if q:
                dev.append(abs(cls[s.tag]["dominated"] + cls[s.tag]["visibly_closed"] - q["closed"]))
    if dev:
        keys["HRGClosedMaxDev"] = f1(100 * max(dev))
    index.append("HRGClosedSamples, HRGClosedSE, HRGClosedUnresolved, HRGClosedCap: Figure 7 right, results/hrgclosed; "
                 "typical edges per density, the largest standard error (percentage points), and the largest share (%) "
                 "of typical edges left unresolved (more than HRGClosedCap points joined to the lower endpoint), which the shares "
                 "leave out. HRGClosedMaxDev: the largest difference (percentage points), over the native HRGs of "
                 "Table 7 with alpha = 1, between their share of dominated or visibly closed edges and the simulation at "
                 "their density. Figure 7: the points curve_* of results/hrglimit (D_0, D_T), the points closed_* of "
                 "results/hrgclosed, and the classes of the native HRGs of Tables 7 and 8 (results/hrg)")


def limit_figure():
    """Figure 7: the limit model over the density. Left: D_0 (solid) and D_{1/2} (dashed) for each alpha of
    hrg.CURVE_ALPHAS, c(alpha) dotted, and the share of dominated edges of the native HRGs of Table 7 (filled) and of
    Table 8 at T = 1/2 (open). Right, T = 0: the share of dominated or visibly closed edges, simulated in the limit
    model (solid; hrg.closed_zero), its dominated part D_0 (dash-dot), and that share in the native HRGs of Table 7."""
    cur, clo = _curves(), _closed()
    if not cur:
        return []
    from matplotlib.lines import Line2D
    from . import hrg as H
    plt = _plt()
    cls = {r["tag"]: r for r in _all("hrg")}
    native = [s for s in graphs.HRG if s.tag in cls] or [s for s in graphs.HRG_QUICK if s.tag in cls]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for c in sorted({H.c_alpha(a) for a in H.CURVE_ALPHAS}):
        axes[0].axhline(100 * c, color="0.55", lw=0.6, ls=":")
    for a in H.CURVE_ALPHAS:
        col, zero, half = _CURVE_COLORS[a], cur.get((a, 0.0)), cur.get((a, 0.5))
        if zero:
            axes[0].plot(zero["nus"], 100 * np.array(zero["D"]), color=col, lw=1)
            axes[1].plot(zero["nus"], 100 * np.array(zero["D"]), color=col, lw=1, ls="-.")
        if clo.get(a):
            axes[1].plot([q["nu"] for q in clo[a]], [100 * q["closed"] for q in clo[a]], color=col, lw=1)
        if half:
            axes[0].plot(half["nus"], 100 * np.array(half["D"]), color=col, lw=1, ls="--")
        for s in native:
            c = cls[s.tag]
            if s.alpha != a:
                continue
            if s.T == 0 and "density" in s.roles:                                        # Table 7
                axes[0].plot(s.nu, 100 * c["dominated"], "o", ms=3.5, color=col)
                axes[1].plot(s.nu, 100 * (c["dominated"] + c["visibly_closed"]), "o", ms=3.5, color=col)
            elif s.T == 0.5 and "temperature" in s.roles:                                # Table 8
                axes[0].plot(s.nu, 100 * c["dominated"], "o", ms=3.5, color=col, mfc="white")
    alphas = [Line2D([], [], color=_CURVE_COLORS[a], lw=1, label=rf"$\alpha={_FRACTIONS.get(a, f'{a:g}')}$")
              for a in H.CURVE_ALPHAS]
    axes[0].legend(handles=alphas + [Line2D([], [], color="0.3", lw=1, label="$T=0$"),
                                     Line2D([], [], color="0.3", lw=1, ls="--", label="$T=1/2$"),
                                     Line2D([], [], color="0.3", ls="", marker="o", ms=3.5, label="native HRG")],
                   fontsize=6.5, frameon=False, loc="upper right")
    axes[1].legend(handles=[Line2D([], [], color="0.3", lw=1, label="limit model"),
                            Line2D([], [], color="0.3", lw=1, ls="-.", label="$D_0$"),
                            Line2D([], [], color="0.3", ls="", marker="o", ms=3.5, label="native HRG")],
                   fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.04))
    tops = (H.CURVE_DECADES[1], max(hi for _, hi in H.CLOSED_DECADES.values()) + 0.6)
    for ax, title, top in zip(axes, ("dominated", "dominated or visibly closed"), tops):
        ax.set_xscale("log"); ax.set_xlim(10.0 ** H.CURVE_DECADES[0], 10.0 ** top); ax.set_ylim(0, 102)
        ax.set_xlabel(r"density $\nu$"); ax.set_title(title, fontsize=9); ax.grid(True, lw=0.3, alpha=0.5)
    axes[0].set_ylabel("edges (%)")
    fig.tight_layout()
    path = os.path.join(FIG, "hrg_limit.pdf")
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
    figs = runtime_figures() + sweep_figure() + limit_figure()
    with open(os.path.join(GEN, "INDEX.md"), "w") as fh:
        fh.write("# Provenance of the numbers in generated/numbers.tex\n\n" + "".join(f"- {x}\n" for x in index))
        fh.write("\n## Values\n\n| Key | Value |\n|---|---|\n" + "".join(f"| {k} | {keys[k]} |\n" for k in sorted(keys)))
        fh.write(f"\nFigures: {', '.join(os.path.relpath(f, ROOT) for f in figs) or 'none'}\n")
    return keys, rows, figs, problems
