"""Checks of tqbound and of the native functions of orcut that the experiments use, against orcut's exact
curvature: containment in integer arithmetic for the lazy measure (orcut.tq_bound) and containment for every
one-step measure (tq_general, Theorem 5.3), both ends equal to the curvature where Appendix B says so, the two
implementations of the lazy bound agreeing, the chain of Theorem 5.2, BF against its definition, the baselines on
their grid, and screen-then-solve (orcut.screen, Algorithm 1)."""
import random

import networkx as nx
import numpy as np
import orcut
import pytest
from orcut.measures import Walk

from tqbound.attainable_range import lower_and_relaxed, upper_end
from tqbound.tq_general import tq_general
from tqbound.baselines import bm_tlw, snap
from fractions import Fraction


def _graph(G):
    G = nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())
    g = orcut.Graph.from_edges(np.array(G.edges(), np.int64), num_nodes=G.number_of_nodes())
    ge = np.ascontiguousarray(np.asarray(g.edges), np.int64)
    ip = np.ascontiguousarray(np.asarray(g.indptr), np.int64); ix = np.ascontiguousarray(np.asarray(g.indices), np.int64)
    return G, g, ge, ip, ix


def _graphs(k, seed):
    rnd = random.Random(seed)
    for s in range(k):
        yield rnd.choice([lambda: nx.powerlaw_cluster_graph(rnd.randint(15, 50), rnd.randint(1, 4), rnd.uniform(.1, .9), seed=s),
                          lambda: nx.watts_strogatz_graph(rnd.randint(15, 50), 4, rnd.uniform(0, .4), seed=s),
                          lambda: nx.barabasi_albert_graph(rnd.randint(15, 50), rnd.randint(1, 3), seed=s),
                          lambda: nx.random_geometric_graph(rnd.randint(15, 50), rnd.uniform(.2, .4), seed=s)])()


def _tq(g):
    """(L, W_up, W_lo) per edge of the bound of the lazy measure, from orcut's native backend."""
    b = orcut.tq_bound(g)
    return np.stack([b["L"], b["W_up"], b["W_lo"]], axis=1)


def _violations(out, r):
    L, Wu, Wl = (out[:, c].astype(object) for c in range(3))
    num, den = r["w1_num"].astype(object), r["w1_den"].astype(object)
    return int(np.sum((num * L > Wu * den) | (Wl * den > num * L)))


def test_lazy_containment_in_integers():
    for G in _graphs(25, 1):
        G, g, ge, ip, ix = _graph(G)
        assert _violations(_tq(g), orcut.curvature(g, exact_fraction=True)) == 0


@pytest.mark.parametrize("name,G", [("K8", nx.complete_graph(8)), ("Q5", nx.hypercube_graph(5))])
def test_both_ends_equal_kappa(name, G):
    G, g, ge, ip, ix = _graph(G)
    out = _tq(g); r = orcut.curvature(g, exact_fraction=True)
    L, Wu, Wl = (out[:, c].astype(object) for c in range(3))
    num, den = r["w1_num"].astype(object), r["w1_den"].astype(object)
    assert np.all(num * L == Wu * den) and np.all(Wl * den == num * L)


def test_lower_end_equals_kappa_without_short_cycles():
    for G in (nx.random_labeled_tree(40, seed=2), nx.cycle_graph(9)):
        G, g, ge, ip, ix = _graph(G)
        out = _tq(g); r = orcut.curvature(g, exact_fraction=True)
        assert np.all(r["w1_num"].astype(object) * out[:, 0].astype(object) == out[:, 1].astype(object) * r["w1_den"].astype(object))


@pytest.mark.parametrize("mode,measure", [((0, 0.0, 0), "lazy"), ((1, 0.0, 0), 0.0), ((1, 0.5, 0), 0.5), ((0, 0.0, 1), "degree")])
def test_general_kernel_contains(mode, measure):
    for G in _graphs(12, 2):
        G, g, ge, ip, ix = _graph(G)
        if measure == "degree":
            deg = np.diff(ip); k = orcut.curvature(g, measure=Walk(weights=1.0 / deg[np.asarray(g.indices)], idleness="lazy"))
        else:
            k = orcut.curvature(g, measure=measure)
        o = np.empty((len(ge), 4)); tq_general(ip, ix, ge[:, 0].copy(), ge[:, 1].copy(), *mode, o, 1)
        assert np.all(o[:, 0] <= k + 1e-9) and np.all(k <= o[:, 1] + 1e-9)


@pytest.mark.parametrize("measure", ["lazy", 0.0])
def test_attainable_range_chain(measure):
    for G in _graphs(4, 3):
        G, g, ge, ip, ix = _graph(G)
        adj = [set(G[v]) for v in range(G.number_of_nodes())]; deg = np.array([len(a) for a in adj])
        edges = [(int(a), int(b)) for a, b in ge]
        k = orcut.curvature(g) if measure == "lazy" else orcut.curvature(g, measure=0.0)
        mode = (0, 0.0, 0) if measure == "lazy" else (1, 0.0, 0)
        o = np.empty((len(ge), 4)); tq_general(ip, ix, ge[:, 0].copy(), ge[:, 1].copy(), *mode, o, 1)
        lo_s, hi_f = lower_and_relaxed(adj, deg, edges, measure)
        hi_s = np.array([upper_end(adj, deg, measure, u, v)[0] for u, v in edges])
        t = 1e-9
        assert np.all(o[:, 0] <= lo_s + t) and np.all(lo_s <= k + t) and np.all(k <= hi_s + t)
        assert np.all(hi_s <= hi_f + t) and np.all(hi_s <= o[:, 1] + t)


def test_bf_matches_definition():
    G, g, ge, ip, ix = _graph(nx.karate_club_graph())
    b = orcut.balanced_forman(g)
    for e, (u, v) in enumerate(ge):
        a, c = G.degree(u), G.degree(v)
        if a > c:
            u, v, a, c = v, u, c, a
        Nu, Nv = set(G[u]), set(G[v]); C = Nu & Nv; Ui = Nu - Nv - {v}; Uj = Nv - Nu - {u}
        hx = {x: len(set(G[x]) & Uj) for x in Ui}; hy = {y: len(set(G[y]) & Ui) for y in Uj}
        gm = max(list(hx.values()) + list(hy.values()) + [0])
        box = sum(1 for x in hx if hx[x]) + sum(1 for y in hy if hy[y])
        ref = 0.0 if a <= 1 else 2 / a + 2 / c - 2 + (2 / c + 1 / a) * len(C) + (box / (gm * c) if gm else 0.0)
        assert abs(b[e] - ref) < 1e-12


def test_baselines_contain_and_lie_on_the_grid():
    for G in _graphs(15, 4):
        G, g, ge, ip, ix = _graph(G)
        r = orcut.curvature(g, measure=Fraction(0), exact_fraction=True)
        num, den = r["w1_num"].astype(object), r["w1_den"].astype(object)
        B = bm_tlw(ip, ix, ge); D = B["den"].astype(object)
        up = snap(B["upper"], B["den"]).astype(object)
        for low in (B["bm_lower"], B["tlw_lower"]):
            lo = snap(low, B["den"]).astype(object)
            assert not np.any(lo * den > (den - num) * D) and not np.any(up * den < (den - num) * D)


def test_two_implementations_of_the_lazy_bound_agree():
    """tq_general (this package, float64, any one-step measure) and orcut.tq_bound (Rust, integers) on the lazy
    measure: the same ends on every edge, to rounding."""
    for G in _graphs(15, 6):
        G, g, ge, ip, ix = _graph(G)
        o = np.empty((len(ge), 4))
        tq_general(ip, ix, ge[:, 0].copy(), ge[:, 1].copy(), 0, 0.0, 0, o, 1)
        b = orcut.tq_bound(g)
        assert np.allclose(o[:, 0], b["lower"], rtol=0, atol=1e-12) and np.allclose(o[:, 1], b["upper"], rtol=0, atol=1e-12)


def test_screen_then_solve_matches_full_evaluation():
    for G in _graphs(6, 5):
        G, g, ge, ip, ix = _graph(G)
        r = orcut.curvature(g, exact_fraction=True)
        for theta in (0, Fraction(1, 10), Fraction(-1, 5)):
            out = orcut.screen(g, theta)
            a, b = Fraction(theta).numerator, Fraction(theta).denominator
            truth = b * (r["w1_den"].astype(object) - r["w1_num"].astype(object)) < a * r["w1_den"].astype(object)
            assert np.array_equal(out["below"], np.asarray(truth, bool))


def test_bottleneck_double_star(tmp_path, monkeypatch):
    """Two centers with 15 leaves each: the central edge has kappa = -2 + 4/16, on the threshold of delta = 1/4 and so in
    the regime for every delta (decided in integers), and BF equals kappa there; the pendant edges have kappa = 0, and
    BF puts them out of the regime, where they are, so it misses nothing."""
    from experiments import graphs as G, steps as S
    monkeypatch.setattr(S, "RESULTS", str(tmp_path / "results"))
    edges = [(0, 1)] + [(0, 2 + k) for k in range(15)] + [(1, 17 + k) for k in range(15)]
    spec = G.Spec("double star", "test_double_star", "benchmark", lambda s: (32, edges))
    r = S.bottleneck(spec, 1)
    assert r["m"] == 31 and not any(r["violations"].values()) and r["kappa_min"] == pytest.approx(-1.75)
    for d in r["deltas"].values():
        assert d["inside"] == 1 and d["bf_miss"] == 0
        for b in ("tq", "bm", "tlw"):
            assert d[f"{b}_in"] <= 1 and d[f"{b}_in"] + d[f"{b}_out"] <= 31     # no bound places a pendant edge in it
    assert r["bf_above_kappa"] == 0
