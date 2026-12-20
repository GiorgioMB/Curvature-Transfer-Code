"""The experiments of Section 7, one function per task (main.py plans and runs them).

  tightness  (graph)                  non-lazy measure: reference curvature, TQ, BM, TLW and BF  Tables 3, 4
  range      (graph, chunk)           non-lazy measure: the attainable range of Theorem 5.2      Table 3
  measures   (graph, measure, chunk)  lazy, idleness 1/2 (Corollary 5.4), degree-biased walk:
                                      TQ and the attainable range                                Tables 12, 13
  kstar      (graph)                  lazy measure: the attainable range as a stage of Algorithm 1
                                                                                                 after Theorem 5.2
  screening  (network)                lazy measure: Algorithm 1 at ϑ = 0, against full evaluation       Table 5
  sweep      (network)                non-lazy measure: Algorithm 1 at every threshold in [-2, 1]       Figure 6
  benchmark  (family, size)           lazy measure: times of full evaluation, TQ, and BF                Figure 5
  bottleneck (graph)                  non-lazy measure: the over-squashing regime kappa <= -2 + delta, and
                                      which edges TQ, BM and TLW decide, on the node-classification
                                      benchmarks (graphs.bench_specs)                                    Table 6

Chunk c of K holds the edges c, c + K, c + 2K, ... (round robin, so the edges at hubs spread over the
chunks). A task writes results/<step>/<tag>.json, or results/<step>/<tag>/<key>.json and .npz for a chunk,
and is skipped if its output exists unless force; merge_* assemble the chunks. Reference curvatures come
from orcut in integer arithmetic, and every decision compares integers on the grid of a bound's denominators.
"""
import glob
import json
import os
import time
from fractions import Fraction
from multiprocessing import get_context

import numpy as np
import orcut
from orcut.measures import Walk

from tqbound import bm_tlw, chunks_by_size, local_batch, lower_and_relaxed, snap, tq_general, upper_end

from . import graphs

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


# --------------------------------------------------------------------------------------------- results
def path(step, tag, key=None, ext="json"):
    d = os.path.join(RESULTS, step, tag) if key else os.path.join(RESULTS, step)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{key or tag}.{ext}")


def done(step, tag, key=None):
    return os.path.exists(path(step, tag, key))


def save(step, tag, obj, arrays=None, key=None):
    if arrays is not None:
        np.savez_compressed(path(step, tag, key, "npz"), **arrays)
    with open(path(step, tag, key), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def load_json(step, tag):
    with open(path(step, tag)) as fh:
        return json.load(fh)


def parts(step, tag, prefix=""):
    """(metadata, arrays) of every chunk of a graph whose key starts with ``prefix``."""
    out = []
    for pj in sorted(glob.glob(os.path.join(RESULTS, step, tag, f"{prefix}*.json"))):
        with open(pj) as fh:
            out.append((json.load(fh), np.load(pj[:-5] + ".npz", allow_pickle=True)))
    return out


# --------------------------------------------------------------------------------------------- helpers
def build(n, E):
    """orcut graph (sorted CSR, canonical edges) and the arrays that the kernels read."""
    g = orcut.Graph.from_edges(np.asarray(E, np.int64), num_nodes=n)
    return g, *(np.ascontiguousarray(np.asarray(x), np.int64) for x in (g.edges, g.indptr, g.indices))


def adjacency(ip, ix):
    return [set(ix[ip[v]:ip[v + 1]].tolist()) for v in range(len(ip) - 1)], np.diff(ip)


def median_time(f, reps):
    """Median wall time of ``reps`` calls of f, and the result of the last one."""
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def tq(ip, ix, E, mode, threads):
    """TQ for the edges E with tq_general, mode = (idleness mode, p, weight mode): columns lower, upper, tau,
    cost."""
    o = np.empty((len(E), 4))
    tq_general(ip, ix, np.ascontiguousarray(E[:, 0]), np.ascontiguousarray(E[:, 1]), *mode, o,
               max(1, min(len(E), 8 * threads)))
    return o


def grid(measure, a, b):
    """Common denominator of the masses on an edge with degrees a <= b (None: no small one), so that
    decisions compare integers after snap."""
    return {"nonlazy": a * b, "lazy": (a + 1) * (b + 1), "half": a * (b + 1)}.get(measure)   # half: at w_j


def violations(lo_n, up_n, D, num, den):
    """Number of edges whose reference curvature 1 - num/den lies outside [lo_n/D, up_n/D] (in integers)."""
    lo_n, up_n, D = (np.asarray(x).astype(object) for x in (lo_n, up_n, D))
    return int(np.sum((lo_n * den > (den - num) * D) | (up_n * den < (den - num) * D)))


# ----------------------------------------------------------------------------- tightness (Tables 3, 4)
def recovery(score, num, den, lo_n=None, up_n=None, D=None, qs=(1, 5, 10)):
    """Table 4. For the q% most negatively (bottom) and most positively (top) curved edges: the share recovered by
    ranking the edges on ``score``. For an interval [lo_n/D, up_n/D] also: the share it decides given the threshold
    (bottom: upper end at most the q-quantile of kappa; top: lower end at least the (100-q)-quantile), the share of
    all edges whose side of the threshold it decides, and its mean width on the q% edges. Decisions compare
    integers: kappa = (den - num)/den and the ends are integers over D."""
    m = len(score)
    kn = (den - num).astype(object); kd = den.astype(object)
    order = np.argsort((den - num) / den, kind="stable")
    out = {}
    for q in qs:
        mq = max(1, int(np.ceil(q * m / 100)))
        res = {}
        for side in ("bottom", "top"):
            below = side == "bottom"
            e = order[mq - 1] if below else order[m - mq]
            tn, td = kn[e], kd[e]                                   # the threshold tn / td
            member = np.asarray(kn * td <= tn * kd if below else kn * td >= tn * kd, bool)
            ranked = np.argsort(score if below else -score, kind="stable")[:mq]
            res[side] = {"size": int(member.sum()), "ranked": 100 * float(member[ranked].sum() / mq)}
            if lo_n is not None:
                lo, up, Do = lo_n.astype(object), up_n.astype(object), D.astype(object)
                inside = np.asarray(up * td <= tn * Do if below else lo * td >= tn * Do, bool)
                outside = np.asarray(lo * td > tn * Do if below else up * td < tn * Do, bool)
                res[side].update(decided=100 * float(inside.sum() / member.sum()),
                                 all_decided=100 * float((inside | outside).mean()),
                                 width=float(np.mean(((up_n - lo_n) / D)[member])))
        out[str(q)] = res
    return out


def tightness(spec, threads, force=False):
    """Non-lazy measure: the share of edges whose sign each bound settles, the mean width, the violations
    (checked in integers against orcut), the most curved edges of Table 4, and the share of edges on which the
    sign of BF differs from that of kappa. BF is rational with denominator at most d_i d_j gamma_max, so its
    values above -1e-12 are nonnegative."""
    if done("tightness", spec.tag) and not force:
        return load_json("tightness", spec.tag)
    n, E = graphs.load(spec)
    g, ge, ip, ix = build(n, E)
    deg = np.diff(ip)
    r = orcut.curvature(g, measure=Fraction(0), exact_fraction=True, n_jobs=threads)
    k, num, den = r["curvature"], r["w1_num"].astype(object), r["w1_den"].astype(object)
    o = tq(ip, ix, ge, (1, 0.0, 0), threads)
    B = bm_tlw(ip, ix, ge)
    D = B["den"]
    ends = {"tq": (snap(o[:, 0], D), snap(o[:, 1], D)), "bm": (snap(B["bm_lower"], D), snap(B["upper"], D)),
            "tlw": (snap(B["tlw_lower"], D), snap(B["upper"], D))}
    res = {"name": spec.name, "tag": spec.tag, "group": spec.group, "n": int(n), "m": int(len(ge)),
           "dmax": int(deg.max())}
    for b, (lo, up) in ends.items():
        res[f"{b}_sign"] = 100 * float(np.mean((lo >= 0) | (up < 0)))
        res[f"{b}_width"] = float(np.mean((up - lo) / D))
    res["violations"] = {b: violations(lo, up, D, num, den) for b, (lo, up) in ends.items()}
    res["recovery"] = {b: recovery((lo + up) / (2.0 * D), num, den, lo, up, D) for b, (lo, up) in ends.items()}
    bfv = orcut.balanced_forman(g, n_jobs=threads)
    neg, bneg = np.asarray(num > den, bool), bfv < -1e-12
    res["bf_wrong"] = 100 * float(np.mean(bneg != neg))
    res["bf_errors"] = {"bf_negative": int((bneg & ~neg).sum()), "bf_nonnegative": int((~bneg & neg).sum())}
    res["recovery"]["bf"] = recovery(bfv, num, den)
    save("tightness", spec.tag, res, {"edges": ge, "k": k, "num": num, "den": den, "D": D, "tq_lo": ends["tq"][0],
                                      "tq_up": ends["tq"][1], "bm_lo": ends["bm"][0], "tlw_lo": ends["tlw"][0],
                                      "base_up": ends["bm"][1], "bf": bfv})
    return res


# ---------------------------------------------------------------- the over-squashing regime (Table 6)
BOTTLENECK_DELTAS = (Fraction(1, 4), Fraction(1))   # kappa <= -2 + delta (Nguyen et al., 2023)


def bottleneck(spec, threads, force=False):
    """Non-lazy measure, on a node-classification benchmark of graphs.bench_specs: for each delta of
    BOTTLENECK_DELTAS, the edges with kappa <= -2 + delta, the regime in which Nguyen et al. (2023) show that an edge
    causes over-squashing; for TQ, BM and TLW, those that the bound places in it (upper end <= -2 + delta) and out of it
    (lower end > -2 + delta); and those that BF puts out of it although kappa is in it, which an argument from
    kappa >= BF would miss. kappa and the bounds are decided in integers (the bounds on the grid 1/(d_i d_j)); BF,
    rational with denominator at most d_i d_j gamma_max, with a tolerance of 1e-12. Each bound must enclose kappa on
    every edge."""
    if done("bottleneck", spec.tag) and not force:
        return load_json("bottleneck", spec.tag)
    n, E = graphs.load(spec)
    g, ge, ip, ix = build(n, E)
    deg = np.diff(ip)
    r = orcut.curvature(g, measure=Fraction(0), exact_fraction=True, n_jobs=threads)
    num, den = r["w1_num"].astype(object), r["w1_den"].astype(object)
    o = tq(ip, ix, ge, (1, 0.0, 0), threads)
    B = bm_tlw(ip, ix, ge)
    D = B["den"]                                                     # d_i d_j, the grid of all three bounds
    ends = {"tq": (snap(o[:, 0], D), snap(o[:, 1], D)), "bm": (snap(B["bm_lower"], D), snap(B["upper"], D)),
            "tlw": (snap(B["tlw_lower"], D), snap(B["upper"], D))}
    bf = orcut.balanced_forman(g, n_jobs=threads)
    kappa = 1.0 - np.asarray(num, float) / np.asarray(den, float)
    res = {"name": spec.name, "tag": spec.tag, "n": int(n), "m": int(len(ge)), "dmax": int(deg.max()),
           "kappa_min": float(kappa.min()), "bf_min": float(bf.min()),
           "bf_above_kappa": int(np.sum(bf > kappa + 1e-12)),
           "violations": {b: violations(lo, up, D, num, den) for b, (lo, up) in ends.items()}, "deltas": {}}
    Do = D.astype(object)
    for d in BOTTLENECK_DELTAS:
        th, c = Fraction(-2) + d, Fraction(3) - d                    # theta = -2 + delta = 1 - c
        inside = np.array([a * c.denominator >= c.numerator * b for a, b in zip(num, den)], bool)   # W1 >= c
        bf_out = bf > float(th) + 1e-12
        row = {"inside": int(inside.sum()), "bf_out": int(bf_out.sum()), "bf_miss": int((bf_out & inside).sum())}
        for b, (lo, up) in ends.items():
            row[f"{b}_in"] = int(np.sum(np.asarray(up.astype(object) * th.denominator <= th.numerator * Do, bool)))
            row[f"{b}_out"] = int(np.sum(np.asarray(lo.astype(object) * th.denominator > th.numerator * Do, bool)))
        res["deltas"][str(d)] = row
    save("bottleneck", spec.tag, res, {"edges": ge, "num": num, "den": den, "D": D, "bf": bf,
                                       **{f"{b}_{e}": v for b, ends_b in ends.items() for e, v in zip(("lo", "up"), ends_b)}})
    return res


# ---------------------------------------------------------------------------- attainable range (Table 3)
MILP_LIMIT, MILP_BUDGET = 1800.0, 18000.0   # seconds per integer program, and of integer programs per task
DEGREE_TOL = 1e-6   # HiGHS meets the constraints to 1e-7 and integrality to 1e-6: the chain tolerance for the
                    # degree-biased walk, the one measure evaluated in floating point (1e-9 for the others)
_W = {}


def _milp(args):
    t, u, v, measure, limit = args
    return (t, *upper_end(_W["adj"], _W["deg"], measure, u, v, time_limit=limit))


def _upper_ends(adj, deg, edges, idx, measure, threads, limit, budget=None):
    """The upper end of Theorem 5.2 for the edges idx, by the integer program (at most ``limit`` seconds each,
    in parallel); edges left after ``budget`` seconds stay unsolved. Returns (values, solved)."""
    vals = np.full(len(idx), np.nan); ok = np.zeros(len(idx), bool)
    if len(idx) == 0:
        return vals, ok
    _W["adj"], _W["deg"] = adj, deg
    jobs = [(t, edges[e][0], edges[e][1], measure, limit) for t, e in enumerate(idx)]
    t0 = time.perf_counter()
    pool = get_context("fork").Pool(threads) if threads > 1 else None
    try:
        for t, val, solved in (pool.imap_unordered(_milp, jobs, chunksize=1) if pool else map(_milp, jobs)):
            vals[t] = val; ok[t] = solved
            if budget and time.perf_counter() - t0 > budget:
                break
    finally:
        if pool:
            pool.terminate()
    return vals, ok


def _attainable_range(adj, deg, edges, measure, up_tq, threads, limit, fractions, budget=None, known=None):
    """Lower end, relaxation without free degrees, and upper end of every edge; the integer program runs only
    where the upper end can differ from the lower end, that is, where both the relaxation and TQ exceed it, and,
    given known = (upper ends, solved) of an earlier run, only where that run did not solve it."""
    r = lower_and_relaxed(adj, deg, edges, measure, n_jobs=threads, fractions=fractions)
    lo_s, hi_f = r[0], r[1]
    need = np.flatnonzero((hi_f - lo_s > 1e-12) & (up_tq - lo_s > 1e-12))
    hi_s = lo_s.copy(); solved = np.ones(len(edges), bool); n_need = len(need)
    if known is not None:
        keep = need[known[1][need]]
        hi_s[keep] = known[0][keep]
        need = need[~known[1][need]]
    hi_s[need], ok = _upper_ends(adj, deg, edges, need, measure, threads, limit, budget)
    solved[need] = ok
    return lo_s, hi_s, hi_f, solved, (r[2] if fractions else None), n_need


def _chain_violations(lo, lo_s, k, hi_s, hi_f, up, solved, tol=1e-9):
    """Edges where the chain TQ lower <= lower end <= kappa <= upper end <= relaxation, TQ upper fails by more
    than tol."""
    return int(np.sum(((lo > lo_s + tol) | (lo_s > k + tol) | (k > hi_s + tol) | (hi_s > hi_f + tol)
                       | (hi_s > up + tol))[solved]))


def _earlier(step, tag, key, resolve):
    """With resolve, the (upper ends, solved) of the existing chunk if some of its integer programs did not finish."""
    if not resolve or not done(step, tag, key):
        return None
    z = np.load(path(step, tag, key)[:-5] + ".npz")
    return None if z["solved"].all() else (z["hi_s"], z["solved"])


def range_chunk(spec, c, K, threads, time_limit=MILP_LIMIT, budget=MILP_BUDGET, force=False, resolve=False):
    """The attainable range of Theorem 5.2 for the non-lazy measure on chunk c of K of the edges of a graph; with
    resolve, only the integer programs that the existing chunk did not finish are run again."""
    key = f"{c:05d}of{K:05d}"
    known = _earlier("range", spec.tag, key, resolve)
    if done("range", spec.tag, key) and not force and known is None:
        return False
    n, E = graphs.load(spec)
    g, ge, ip, ix = build(n, E)
    adj, deg = adjacency(ip, ix)
    idx = np.arange(c, len(ge), K, dtype=np.int64)
    sub = ge[idx]
    k = orcut.curvature(g, measure=Fraction(0), edges=idx, n_jobs=threads)
    o = tq(ip, ix, sub, (1, 0.0, 0), threads)
    D = np.minimum(deg[sub[:, 0]], deg[sub[:, 1]]) * np.maximum(deg[sub[:, 0]], deg[sub[:, 1]])
    lo, up = o[:, 0], o[:, 1]
    lo_n, up_n = snap(lo, D), snap(up, D)
    edges = [(int(u), int(v)) for u, v in sub]
    lo_s, hi_s, hi_f, solved, lo_frac, nmilp = _attainable_range(adj, deg, edges, 0.0, up, threads, time_limit, True,
                                                                 budget, known)
    hi_n = np.zeros(len(idx), np.int64)
    hi_n[solved] = snap(hi_s[solved], D[solved])
    settled_tq = (lo_n >= 0) | (up_n < 0)
    settled_r = (lo_frac[:, 0] <= lo_frac[:, 1]) | (hi_n < 0)          # in integers: lower end >= 0, upper end < 0
    save("range", spec.tag, {"name": spec.name, "tag": spec.tag, "c": c, "K": K, "m_part": int(len(idx)),
                             "milp_edges": int(nmilp),
                             "violations": _chain_violations(lo, lo_s, k, hi_s, hi_f, up, solved)},
         {"idx": idx, "lo": lo, "up": up, "lo_s": lo_s, "hi_s": hi_s, "hi_f": hi_f, "solved": solved,
          "settled_tq": settled_tq, "settled_r": settled_r}, key=key)
    return True


def _mean(x, sv):
    return float(np.mean(x[sv])) if sv.any() else float("nan")


def merge_range(spec):
    """Assemble the chunks of a graph into results/range/<tag>.json (None if there are none)."""
    ps = parts("range", spec.tag)
    if not ps:
        return None
    K = ps[0][0]["K"]
    have = {meta["c"] for meta, _ in ps}
    cat = {key: np.concatenate([a[key] for _, a in ps]) for key in
           ("lo", "up", "lo_s", "hi_s", "hi_f", "solved", "settled_tq", "settled_r")}
    sv = cat["solved"].astype(bool)
    w_lo = np.where(sv, cat["hi_s"] - cat["lo_s"], 0.0)
    w_hi = np.where(sv, cat["hi_s"] - cat["lo_s"], np.maximum(0.0, np.minimum(cat["hi_f"], cat["up"]) - cat["lo_s"]))
    def_set = np.where(sv, cat["settled_r"], cat["settled_r"] | cat["settled_tq"])
    res = {"name": spec.name, "tag": spec.tag, "m": int(sum(meta["m_part"] for meta, _ in ps)),
           "chunks": int(K), "chunks_done": len(have), "complete": bool(len(have) == K and sv.all()),
           "unsolved": int((~sv).sum()), "milp_edges": int(sum(meta["milp_edges"] for meta, _ in ps)),
           "tq_sign": 100 * float(cat["settled_tq"].mean()),
           "range_sign": 100 * _mean(cat["settled_r"], sv) if sv.any() else float("nan"),
           "range_sign_lo": 100 * float(def_set.mean()),
           "range_sign_hi": 100 * float((def_set | ~sv).mean()),
           "range_width": _mean(cat["hi_s"] - cat["lo_s"], sv),
           "range_width_lo": float(w_lo.mean()),
           "range_width_hi": float(w_hi.mean()),
           "gap_lo": _mean(cat["lo_s"] - cat["lo"], sv),
           "gap_hi": _mean(cat["up"] - cat["hi_s"], sv),
           "positive_width": int(np.sum((cat["hi_s"] - cat["lo_s"])[sv] > 1e-12)),
           "free_degrees_bind": int(np.sum(np.abs(cat["hi_f"] - cat["hi_s"])[sv] > 1e-9)),
           "violations": int(sum(meta["violations"] for meta, _ in ps))}
    save("range", spec.tag, res)
    return res


# ------------------------------------------------------------------------------------- other measures
MEASURES = (("lazy", "lazy", (0, 0.0, 0)), ("half", "wj", (2, 0.0, 0)), ("degree", "degree", (0, 0.0, 1)))
# name, measure of attainable_range, mode of tq_general; "half" is computed at the idleness w_j of each edge


def measures_chunk(spec, name, c, K, threads, time_limit=MILP_LIMIT, budget=MILP_BUDGET, force=False, resolve=False):
    """TQ and the attainable range for one measure on chunk c of K of the edges of a graph; with resolve, only the
    integer programs that the existing chunk did not finish are run again."""
    key = f"{name}-{c:05d}of{K:05d}"
    known = _earlier("measures", spec.tag, key, resolve)
    if done("measures", spec.tag, key) and not force and known is None:
        return False
    fr_measure, mode = {m[0]: (m[1], m[2]) for m in MEASURES}[name]
    n, E = graphs.load(spec)
    g, ge, ip, ix = build(n, E)
    adj, deg = adjacency(ip, ix)
    idx = np.arange(c, len(ge), K, dtype=np.int64)
    sub = ge[idx]
    if name == "degree":
        ms = Walk(weights=1.0 / deg[np.asarray(g.indices)], idleness="lazy")
    else:
        ms = {"lazy": "lazy", "half": Fraction(1, 2)}[name]
    k = orcut.curvature(g, measure=ms, edges=idx, n_jobs=threads)
    o = tq(ip, ix, sub, mode, threads)
    lo, up = o[:, 0], o[:, 1]
    edges = [(int(u), int(v)) for u, v in sub]
    a_ = np.minimum(deg[sub[:, 0]], deg[sub[:, 1]]); b_ = np.maximum(deg[sub[:, 0]], deg[sub[:, 1]])
    if known is not None and name == "half":        # stored rescaled by Corollary 5.4; solved at idleness w_j
        known = (known[0] / (0.5 / (1.0 - 1.0 / (b_ + 1.0))), known[1])
    lo_s, hi_s, hi_f, solved, _, _ = _attainable_range(adj, deg, edges, fr_measure, up, threads, time_limit, False,
                                                       budget, known)
    D = grid(name, a_, b_)
    if D is not None:                   # decisions in integers on the grid of the measure
        settled_tq = (snap(lo, D) >= 0) | (snap(up, D) < 0)
        settled_r = (snap(np.where(solved, lo_s, 0.0), D) >= 0) | (snap(np.where(solved, hi_s, 0.0), D) < 0)
    else:                               # no small common denominator: the same conservative rule for both
        settled_tq = (lo > 1e-9) | (up < -1e-9)
        settled_r = (lo_s > 1e-9) | (hi_s < -1e-9)
    if name == "half":                  # Corollary 5.4: kappa_{1/2} = (1/2)/(1 - w_j) kappa_{w_j}
        cf = 0.5 / (1.0 - 1.0 / (b_ + 1.0))
        lo, up, lo_s, hi_s, hi_f = cf * lo, cf * up, cf * lo_s, cf * hi_s, cf * hi_f
    save("measures", spec.tag, {"name": spec.name, "tag": spec.tag, "measure": name, "c": c, "K": K,
                                "m_part": int(len(idx)),
                                "violations": _chain_violations(lo, lo_s, k, hi_s, hi_f, up, solved,
                                                                DEGREE_TOL if name == "degree" else 1e-9)},
         {"lo": lo, "up": up, "lo_s": lo_s, "hi_s": hi_s, "solved": solved, "settled_tq": settled_tq, "settled_r": settled_r}, key=key)
    return True


def merge_measures(spec):
    """Assemble the chunks of a graph into results/measures/<tag>.json (None if there are none)."""
    res = {"name": spec.name, "tag": spec.tag}
    for name, _, _ in MEASURES:
        ps = parts("measures", spec.tag, prefix=f"{name}-")
        if not ps:
            continue
        have = {meta["c"] for meta, _ in ps}
        cat = {key: np.concatenate([a[key] for _, a in ps]) for key in ("lo", "up", "lo_s", "hi_s", "solved", "settled_tq", "settled_r")}
        sv = cat["solved"].astype(bool)
        res["m"] = int(sum(meta["m_part"] for meta, _ in ps))
        res[name] = {"complete": bool(len(have) == ps[0][0]["K"] and sv.all()),
                     "violations": int(sum(meta["violations"] for meta, _ in ps)),
                     "gap_lo": _mean(cat["lo_s"] - cat["lo"], sv), "gap_hi": _mean(cat["up"] - cat["hi_s"], sv),
                     "tq_sign": 100 * float(cat["settled_tq"].mean()), "tq_width": float(np.mean(cat["up"] - cat["lo"])),
                     "range_width": _mean(cat["hi_s"] - cat["lo_s"], sv),
                     "range_sign": 100 * _mean(cat["settled_r"], sv) if sv.any() else float("nan")}
    if len(res) == 2:
        return None
    save("measures", spec.tag, res)
    return res


# ---------------------------------------- the attainable range as a stage of Algorithm 1 (after Theorem 5.2)
def kstar(tag, name, n, E, threads, reps, force=False):
    """Lazy measure: on the edges that TQ leaves undecided at ϑ = 0, the share that the lower end of the
    attainable range and its relaxation without free degrees decide, and the time of TQ -> attainable range ->
    orcut over that of TQ -> orcut (solve times; building the local graphs is not timed)."""
    if done("kstar", tag) and not force:
        return load_json("kstar", tag)
    g, ge, ip, ix = build(n, E)
    b = orcut.tq_bound(g, n_jobs=threads)
    L, Wu, Wl = b["L"], b["W_up"], b["W_lo"]
    und = np.flatnonzero(~((Wl > L) | (Wu <= L)))
    res = {"name": name, "tag": tag, "m": int(len(ge)), "undecided": int(len(und))}
    if len(und) == 0:
        save("kstar", tag, res)
        return res
    orcut.curvature(g, edges=und[:1], n_jobs=threads)
    t_skip, _ = median_time(lambda: orcut.curvature(g, edges=und, exact_fraction=True, n_jobs=threads), reps)
    adj, deg = adjacency(ip, ix)
    edges = [(int(ge[e, 0]), int(ge[e, 1])) for e in und]
    t_lo = t_hi = 0.0
    dec = np.zeros(len(und), bool)
    for ch in chunks_by_size(adj, deg, edges):                      # batches that fit in memory
        sub = [edges[c] for c in ch]
        ga, ida, _ = local_batch(adj, deg, sub, relaxed=False)
        gf, idf, _ = local_batch(adj, deg, sub, relaxed=True)
        ta, ra = median_time(lambda: orcut.curvature(ga, edges=ida, exact_fraction=True, n_jobs=threads), reps)
        tf, rf = median_time(lambda: orcut.curvature(gf, edges=idf, exact_fraction=True, n_jobs=threads), reps)
        t_lo += ta; t_hi += tf
        dec[np.array(ch)] = (ra["w1_num"] <= ra["w1_den"]) | (rf["w1_num"] > rf["w1_den"])
    rest = und[~dec]
    t_rest = 0.0
    if len(rest):
        t_rest, _ = median_time(lambda: orcut.curvature(g, edges=rest, exact_fraction=True, n_jobs=threads), reps)
    res.update({"decided_by_kstar": 100 * float(dec.mean()), "t_orcut_undecided": t_skip, "t_kstar": t_lo + t_hi,
                "t_orcut_rest": t_rest, "slowdown": (t_lo + t_hi + t_rest) / t_skip})
    save("kstar", tag, res)
    return res


# ------------------------------------------------------------------------------- screening (Table 5)
def screening(tag, name, n, E, threads, reps, force=False):
    """Lazy measure: Algorithm 1 for {kappa < 0} (orcut.screen, bound and solver in one pass) against full
    evaluation, and the bound alone (orcut.tq_bound); times are medians of reps."""
    if done("screening", tag) and not force:
        return load_json("screening", tag)
    g, ge, ip, ix = build(n, E)
    orcut.curvature(g, edges=np.arange(min(5, len(ge))), n_jobs=threads)
    t_full, rf = median_time(lambda: orcut.curvature(g, exact_fraction=True, n_jobs=threads), reps)
    t_tq, _ = median_time(lambda: orcut.tq_bound(g, n_jobs=threads), reps)
    t_sts, r = median_time(lambda: orcut.screen(g, 0, n_jobs=threads), reps)
    truth = rf["w1_num"] > rf["w1_den"]
    res = {"name": name, "tag": tag, "n": int(n), "m": int(len(ge)), "dmax": int(np.diff(ip).max()),
           "t_full": t_full, "t_tq": t_tq, "t_screen": t_sts, "decided": 100 * float(r["decided"].mean()),
           "tq_frac": 100 * t_tq / t_full, "speedup": t_full / t_sts,
           "same_answer": bool(np.array_equal(r["below"], truth)), "negative_edges": int(truth.sum())}
    save("screening", tag, res)
    return res


# --------------------------------------------------------------------------- every threshold (Figure 5)
SCALE, K0, K1, EVERY = 1000, -2000, 1000, 50    # thresholds k/1000 for k in [-2000, 1000]; timed every 0.05


def _first_k_above(num, D):
    """Smallest integer k with num/D < k/SCALE, in integer arithmetic."""
    return np.floor_divide(SCALE * num.astype(np.int64), D.astype(np.int64)) + 1


def sweep(tag, name, n, E, threads, reps, force=False):
    """Non-lazy measure: Algorithm 1 with TQ, BM and TLW at every threshold ϑ = k/1000 in [-2, 1]. The share
    of edges each bound decides is computed in integers at all 3001 thresholds; the end-to-end speedup is
    measured at the 61 thresholds k/20, solving the undecided edges and checking the answer against full
    evaluation. (A per-edge cost model does not predict the time of the transport solver, which shares work
    between the edges of one call.)"""
    if done("sweep", tag) and not force:
        return load_json("sweep", tag)
    g, ge, ip, ix = build(n, E)
    m = len(ge)
    zero = Fraction(0)
    orcut.curvature(g, measure=zero, edges=np.arange(min(5, m)), n_jobs=threads)
    t_full, rf = median_time(lambda: orcut.curvature(g, measure=zero, exact_fraction=True, n_jobs=threads), reps)
    knum = (rf["w1_den"] - rf["w1_num"]).astype(np.int64); kden = rf["w1_den"].astype(np.int64)
    tq(ip, ix, ge, (1, 0.0, 0), threads); bm_tlw(ip, ix, ge[:5])          # compile before timing
    t_tq, o = median_time(lambda: tq(ip, ix, ge, (1, 0.0, 0), threads), reps)
    t_bt, B = median_time(lambda: bm_tlw(ip, ix, ge), reps)
    D = B["den"]
    ends = {"tq": (snap(o[:, 0], D), snap(o[:, 1], D)), "bm": (snap(B["bm_lower"], D), snap(B["upper"], D)),
            "tlw": (snap(B["tlw_lower"], D), snap(B["upper"], D))}
    t_bound = {"tq": t_tq, "bm": t_bt, "tlw": t_bt}
    ks, k_meas = np.arange(K0, K1 + 1), np.arange(K0, K1 + 1, EVERY)
    k_true = _first_k_above(knum, kden)                      # kappa < k/SCALE  <=>  k >= k_true
    q1, q99 = np.quantile(knum / kden, [0.01, 0.99])         # the bulk of the curvature distribution
    bulk, bulk_meas = ((x / SCALE >= q1) & (x / SCALE <= q99) for x in (ks, k_meas))
    arrays = {"theta": ks / SCALE, "theta_measured": k_meas / SCALE}
    res = {"name": name, "tag": tag, "n": int(n), "m": int(m), "t_full": t_full, "t_bound": t_bound, "checks": []}
    for b, (lo_n, up_n) in ends.items():
        k_lo, k_up = _first_k_above(lo_n, D), _first_k_above(up_n, D)   # undecided iff k_lo <= k < k_up
        a = np.clip(k_lo, K0, K1 + 1) - K0; z = np.clip(k_up, K0, K1 + 1) - K0
        und = np.zeros(K1 - K0 + 2)
        np.add.at(und, a[a < z], 1); np.add.at(und, z[a < z], -1)
        decided = 100 * (1 - np.cumsum(und)[:-1] / m)
        meas = []
        for kc in k_meas:
            U = np.flatnonzero((k_lo <= kc) & (kc < k_up))
            below = k_up <= kc                                  # upper end < ϑ: in the answer
            t_solve = 0.0
            if len(U):
                t0 = time.perf_counter()
                rs = orcut.curvature(g, measure=zero, edges=U, exact_fraction=True, n_jobs=threads)
                t_solve = time.perf_counter() - t0
                below[U] = _first_k_above((rs["w1_den"] - rs["w1_num"]).astype(np.int64),
                                          rs["w1_den"].astype(np.int64)) <= kc
            res["checks"].append({"bound": b, "theta": kc / SCALE, "undecided": int(len(U)),
                                  "solve_measured": t_solve, "same_answer": bool(np.array_equal(below, k_true <= kc))})
            meas.append(t_full / (t_bound[b] + t_solve))
        meas = np.array(meas)
        arrays[f"decided_{b}"], arrays[f"speedup_measured_{b}"] = decided, meas
        res[b] = {"decided_min": float(decided.min()), "decided_bulk_median": float(np.median(decided[bulk])),
                  "speedup_min": float(meas.min()), "speedup_bulk_median": float(np.median(meas[bulk_meas])),
                  "speedup_max": float(meas.max())}
    save("sweep", tag, res, arrays)
    return res


# ------------------------------------------------------------------------------- benchmark (Figure 4)
def benchmark_point(family, n, threads, reps, force=False):
    """Lazy measure: median times of full evaluation (orcut), TQ, and BF on one graph of a family."""
    key = f"{n:09d}"
    if done("benchmark", family, key) and not force:
        return False
    nn, E = graphs.largest_component(*graphs.FAMILIES[family](n, 0))
    g, ge, ip, ix = build(nn, E)
    orcut.curvature(g, edges=np.arange(min(5, len(ge))), n_jobs=threads)
    t_full, _ = median_time(lambda: orcut.curvature(g, n_jobs=threads), reps)
    t_tq, _ = median_time(lambda: orcut.tq_bound(g, n_jobs=threads), reps)
    t_bf, _ = median_time(lambda: orcut.balanced_forman(g, n_jobs=threads), reps)
    save("benchmark", family, {"family": family, "n": int(n), "m": int(len(ge)), "t_full": t_full, "t_tq": t_tq,
                               "t_bf": t_bf}, {"n": np.array([n])}, key=key)
    return True


def merge_benchmark(family):
    ps = parts("benchmark", family)
    if not ps:
        return None
    res = {"family": family, "points": sorted((meta for meta, _ in ps), key=lambda p: p["n"])}
    save("benchmark", family, res)
    return res
