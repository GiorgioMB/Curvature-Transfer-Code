"""Checks of experiments/hrg.py and of the hyperbolic random graphs of Section 7. The classes of the edges agree with a
direct implementation of their definitions (Section 6). On every dominated or visibly closed edge the attainable range
is a single point (Lemma 6.1), in integer fractions, for the non-lazy and the lazy measure, and the hidden 5-cycle of
Figure 3 is open, with a range that is not a point. The quadrature of the limit model gives the expected degree where
it is known in closed form, the share of typical edges that meets the condition of Theorem 6.2 (i) is c(alpha), and the
estimates are monotone in nu. The bound of the proof of Theorem 6.2 (iv) agrees with Monte Carlo, the curves of
Figure 7 leave the points of Tables 7 and 8 as they are, and Figure 7 is drawn from a smoke run. The simulation of
dominated or visibly closed typical edges classifies as classes() does on the same points, and its share of dominated
edges is D_0. hyperbolic(zeta=1) is the model of curvature -1, and the radius at T = 1 and the graphs of
Tables 7 to 10 are pinned."""
import math
import random

import networkx as nx
import numpy as np
import pytest

from experiments import graphs as G, hrg as H, steps as S
from tqbound.attainable_range import lower_and_relaxed


def _csr(n, E):
    """(edges, indptr, indices) of steps.build, the order in which hrg.classify stores the classes."""
    _, ge, ip, ix = S.build(n, np.asarray(E, np.int64).reshape(-1, 2))
    return ge, ip, ix


def _reference(adj, deg, a, b):
    """(class, open pairs, pairs of U_i x U_j) of the edge (a, b), from the definitions of Section 6."""
    i, j = (a, b) if (deg[a], a) <= (deg[b], b) else (b, a)
    Ui, Uj = adj[i] - adj[j] - {j}, adj[j] - adj[i] - {i}
    if not Ui or not Uj:
        return H.DOMINATED, 0, 0
    opened = sum(1 for x in Ui for y in Uj if y not in adj[x] and not adj[x] & adj[y] & adj[i])
    return (H.VISIBLY_CLOSED if opened == 0 else H.OPEN), opened, len(Ui) * len(Uj)


def _small_graphs(k, seed):
    """k small graphs of four kinds: clustered power law, small world, geometric and complete bipartite."""
    rnd = random.Random(seed)
    for s in range(k):
        kind, n = rnd.randrange(4), rnd.randint(20, 60)
        if kind == 0:
            yield nx.powerlaw_cluster_graph(n, rnd.randint(1, 4), rnd.uniform(0.1, 0.9), seed=s)
        elif kind == 1:
            yield nx.watts_strogatz_graph(n, 6, rnd.uniform(0, 0.3), seed=s)
        elif kind == 2:
            yield nx.random_geometric_graph(n, rnd.uniform(0.2, 0.4), seed=s)
        else:
            yield nx.complete_bipartite_graph(rnd.randint(2, 6), rnd.randint(2, 6))


def _arrays(Gx):
    Gx = nx.convert_node_labels_to_integers(Gx)
    return Gx.number_of_nodes(), np.array(Gx.edges(), np.int64).reshape(-1, 2)


def _adjacency(ip, ix):
    return [set(ix[ip[v]:ip[v + 1]].tolist()) for v in range(len(ip) - 1)]


# ------------------------------------------------------------------------------------------------- classes
def test_classes_match_the_definitions():
    hyperbolic = [nx.Graph(G.hyperbolic(150, 7.0, 1.0, T, 3)[1].tolist()) for T in (0.0, 0.5)]
    for Gx in [*_small_graphs(40, 0), *hyperbolic]:
        ge, ip, ix = _csr(*_arrays(Gx))
        adj, deg = _adjacency(ip, ix), np.diff(ip)
        cls, n_open, n_pairs = H.classes(ip, ix, ge)
        ref = [_reference(adj, deg, int(a), int(b)) for a, b in ge]
        assert cls.tolist() == [r[0] for r in ref]
        assert n_open.tolist() == [r[1] for r in ref] and n_pairs.tolist() == [r[2] for r in ref]


@pytest.mark.parametrize("measure", [0.0, "lazy"])
def test_dominated_and_visibly_closed_edges_are_determined(measure):
    """Lemma 6.1: on these edges the relaxation without free degrees, which allows every hidden pair, has the W1 of
    the lower end, as integer fractions."""
    checked = 0
    for Gx in _small_graphs(30, 1):
        ge, ip, ix = _csr(*_arrays(Gx))
        cls = H.classes(ip, ix, ge)[0]
        edges = [(int(a), int(b)) for (a, b), c in zip(ge, cls, strict=True) if c != H.OPEN]
        if edges:
            _, _, lo, hi = lower_and_relaxed(_adjacency(ip, ix), np.diff(ip), edges, measure, fractions=True)
            assert all(lo[k, 0] * hi[k, 1] == hi[k, 0] * lo[k, 1] for k in range(len(edges)))
            checked += len(edges)
    assert checked > 200


def test_the_hidden_five_cycle_is_open():
    """Figure 3 (a): i, j, k, x, z, y_1, y_2 are 0, ..., 6. The pair (x, y_2) is at distance 2 through z, which the
    local data of (i, j) does not list, so the edge is open, and for the lazy measure its range is not a point."""
    n, E = 7, [(0, 1), (0, 2), (1, 2), (2, 5), (0, 3), (3, 4), (1, 5), (1, 6), (4, 6)]
    ge, ip, ix = _csr(n, E)
    e = next(t for t, (a, b) in enumerate(ge) if (a, b) == (0, 1))
    assert H.classes(ip, ix, ge)[0][e] == H.OPEN
    _, _, lo, hi = lower_and_relaxed(_adjacency(ip, ix), np.diff(ip), [(0, 1)], "lazy", fractions=True)
    assert lo[0, 0] * hi[0, 1] > hi[0, 0] * lo[0, 1]          # the relaxation moves mass more cheaply


# --------------------------------------------------------------------------------------------- limit model
@pytest.mark.parametrize("alpha", [0.75, 1.0])
def test_far_endpoint_gives_the_expected_degree_at_temperature_zero(alpha):
    """With the upper endpoint far away, Phi is the expected degree of the lower one per unit nu,
    2 (alpha / pi) e^{y/2} / (alpha - 1/2)."""
    phi, _ = H.lune_measures(np.array([0.3]), np.array([1.2]), np.array([1e30]), alpha)
    assert phi[0] == pytest.approx(2 * alpha / math.pi * math.exp(0.15) / (alpha - 0.5), rel=1e-7)


@pytest.mark.parametrize("T", [0.5, 0.75])
def test_far_endpoint_gives_the_expected_degree_at_positive_temperature(T):
    """The same at T > 0: (alpha / pi) C_T e^{y/2} / (alpha - 1/2), with C_T = 2 pi T / sin(pi T) (alpha = 1)."""
    l12, l21 = H.soft_measures(np.array([0.3]), np.array([1.2]), np.array([1e30]), 1.0, T)
    c_t = 2 * math.pi * T / math.sin(math.pi * T)
    assert l12[0] == pytest.approx(c_t * math.exp(0.15) / (0.5 * math.pi), rel=2e-3)
    assert l21[0] == pytest.approx(c_t * math.exp(0.6) / (0.5 * math.pi), rel=2e-3)


def test_the_condition_has_probability_c_alpha():
    """Theorem 6.2 (i) by Monte Carlo, and the values and the maximum of c(alpha) that it states."""
    for alpha in (0.75, 1.0, 1.5):
        _, _, met, se = H.dominance_zero(alpha, [1.0], 200_000, seed=2)
        assert abs(met - H.c_alpha(alpha)) < 5 * se
    assert H.c_alpha(0.75) == pytest.approx(1 / 3) and H.c_alpha(1.0) == pytest.approx(1 / 3)
    best = (2 + math.sqrt(2)) / 4
    assert H.c_alpha(best) == pytest.approx(6 - 4 * math.sqrt(2))
    assert all(H.c_alpha(a) <= H.c_alpha(best) for a in np.linspace(0.51, 3.0, 500))


def test_estimates_are_monotone_in_nu():
    """The same typical edges for every nu: D is non-increasing in nu, tends to 1 as nu -> 0, and at T = 0 is at
    least the share of the condition, as Theorems 6.2 (iii) and 6.3 (ii) state."""
    nus = [1e-4, 0.25, 1.0, 4.0, 16.0, 64.0]
    d0, _, met, _ = H.dominance_zero(1.0, nus, 20_000, seed=3)
    assert np.all(np.diff(d0) <= 0) and d0[-1] >= met and d0[0] > 0.99
    dt, _ = H.dominance_soft(1.0, nus, 0.5, 300, seed=3)
    assert np.all(np.diff(dt) <= 0) and dt[0] > 0.99


def test_offsets_at_half_temperature_are_half_cauchy():
    """At T = 1/2 the offset density is proportional to 1 / (1 + s^2): a half-Cauchy distribution, median 1."""
    assert abs(np.median(H.offsets(0.5, 40_000, np.random.default_rng(4))) - 1) < 0.03


def test_at_most_two_matches_monte_carlo():
    """The bound of the proof of Theorem 6.2 (iv): the quadrature of at_most_two against Monte Carlo over typical
    edges, whose heights sum to y_lo + y_hi; it is 1 at nu = 0 and decreases to 0."""
    rng = np.random.default_rng(5)
    nus = np.array([1.0, 1e2, 1e4, 1e6])
    for alpha in (0.75, 1.0, 1.5):
        y = rng.exponential(1 / (alpha - 0.5), (2, 400_000)).sum(axis=0)
        m = np.outer(nus, (2 / math.pi) * 3.0 ** (-2 * alpha) * np.exp(-alpha * y))
        p = np.exp(-m) * (1 + m + m * m / 2)
        assert np.all(np.abs(H.at_most_two(alpha, nus) - p.mean(axis=1)) < 5 * p.std(axis=1) / math.sqrt(y.size) + 1e-12)
        assert H.at_most_two(alpha, [1e-12])[0] == pytest.approx(1.0, abs=1e-9)
        assert np.all(np.diff(H.at_most_two(alpha, np.logspace(-2, 8, 41))) <= 0)
    assert H.at_most_two(1.0, [1e12])[0] < 1e-3


def test_the_curves_are_points_of_their_own():
    """Figure 7: a point per alpha and T of the curves, on the grid of curve_nus, under keys that leave the points of
    Tables 7 and 8, and so their outputs, as they are."""
    tables = {False: {"a0.75_T0", "a1_T0", "a1_T0.25", "a1_T0.5", "a1_T0.75", "a1_T0.9"}, True: {"quick_a1_T0", "quick_a1_T0.5"}}
    for quick in (False, True):
        pts, pre, n = {p["key"]: p for p in H.limit_points(quick)}, "quick_" if quick else "", H.SAMPLES_QUICK if quick else H.SAMPLES
        assert {k for k in pts if "curve_" not in k} == tables[quick]
        for a in H.CURVE_ALPHAS:
            for T in H.CURVE_TS:
                p = pts[f"{pre}curve_a{a:g}_T{T:g}"]
                assert p["nus"] == H.curve_nus(quick) and p["samples"] == n["zero" if T == 0 else "soft"]


def test_limit_figure_from_a_smoke_run(tmp_path, monkeypatch):
    """The curves of Figure 7 from small quick tasks: paper.limit_figure draws it, and the density at which the bound
    of Theorem 6.2 (iv) reaches D_0 is on the grid."""
    from experiments import paper as P
    for mod in (S, P):
        monkeypatch.setattr(mod, "RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(P, "FIG", str(tmp_path / "figures_paper"))
    for a in H.CURVE_ALPHAS:
        for T in H.CURVE_TS:
            assert H.limit(f"quick_curve_a{a:g}_T{T:g}", 2_000 if T == 0 else 20)
    for p in H.closed_points(quick=True):
        assert H.closed(p["key"], 40)
    assert P.limit_figure() == [str(tmp_path / "figures_paper" / "hrg_limit.pdf")]
    assert (tmp_path / "figures_paper" / "hrg_limit.pdf").stat().st_size > 0
    keys, index, problems = {}, [], []
    P._limit_curves(keys, index, problems)
    assert keys["HRGBoundCrossNu"] in {"3{,}000", "10{,}000"} and index and not problems
    assert keys["HRGClosedSamples"] == "40" and float(keys["HRGClosedUnresolved"]) >= 0


def test_range_missing():
    """The sentence on unsolved integer programs: nothing without them, the tables that hold them otherwise."""
    from experiments import paper as P
    assert P.range_missing(0, [("tab:tightness", 0)]) == ""
    one = P.range_missing(547, [("tab:tightness", 0), ("tab:hrg-temp", 547)])
    assert "on 547 edges (all in Table~\\ref{tab:hrg-temp})" in one and "$^\\dagger$" in one
    two = P.range_missing(3254, [("tab:tightness", 2707), ("tab:hrg-temp", 547), ("tab:hrg-small", 0)])
    assert "(2,707 in Table~\\ref{tab:tightness} and 547 in Table~\\ref{tab:hrg-temp})" in two and "hrg-small" not in two


def _explicit_typical(alpha, nu, rng):
    """A typical edge at T = 0 with every point joined to an endpoint, those outside R(p) included."""
    beta = alpha - 0.5
    L, G, V = rng.exponential(1 / (2 * beta)), rng.exponential(1 / beta), rng.random()
    ylo, yhi, delta = L, L + G, V * math.exp((2 * L + G) / 2)
    lam = 2 * alpha / (math.pi * beta)
    h = rng.exponential(1 / beta, rng.poisson(nu * lam * math.exp(ylo / 2)))
    t = (2 * rng.random(len(h)) - 1) * np.exp((ylo + h) / 2)
    hq = rng.exponential(1 / beta, rng.poisson(nu * lam * math.exp(yhi / 2)))
    tq = delta + (2 * rng.random(len(hq)) - 1) * np.exp((yhi + hq) / 2)
    out = np.abs(tq) > np.exp((ylo + hq) / 2)
    return ylo, yhi, delta, t, h, np.abs(t - delta) <= np.exp((yhi + h) / 2), tq[out], hq[out]


def test_classify_typical_agrees_with_classes():
    """On the same points, the classifier of the simulation and classes() of the native graphs give the same class:
    the graph on the endpoints (indices 0 and 1, so a tie of degrees gives i = p) and every point joined to one."""
    rng = np.random.default_rng(7)
    seen = set()
    for alpha, nu, reps in ((1.0, 2.0, 120), (0.75, 4.0, 80), (1.5, 12.0, 60)):
        for _ in range(reps):
            ylo, yhi, delta, t, h, in_c, tq, hq = _explicit_typical(alpha, nu, rng)
            if len(t) + len(tq) > 1500:
                continue
            X = np.concatenate([[0.0, delta], t, tq]); Y = np.concatenate([[ylo, yhi], h, hq])
            adj = np.abs(X[:, None] - X[None, :]) <= np.exp((Y[:, None] + Y[None, :]) / 2)
            np.fill_diagonal(adj, False)
            g, ge, ip, ix = S.build(len(X), np.argwhere(np.triu(adj, 1)))
            k = int(np.nonzero((ge[:, 0] == 0) & (ge[:, 1] == 1))[0][0])
            native = int(H.classes(ip, ix, ge)[0][k])
            assert H.classify_typical(ylo, yhi, delta, t, h, in_c, len(tq), tq, hq, alpha, True, 10**9) == native
            seen.add(native)
    assert seen == {H.DOMINATED, H.VISIBLY_CLOSED, H.OPEN}


def test_phi2_zero_and_the_simulated_dominated_share():
    """phi2_zero, in closed form, is the Phi' of lune_measures; and the simulation's share of dominated typical edges
    is D_0 of Theorem 6.2 (ii), within five standard errors."""
    ylo, yhi, delta = np.array([0.3, 0.0, 0.5, 1.0]), np.array([1.2, 2.0, 0.6, 3.0]), np.array([0.4, 3.0, 1.9, 0.0])
    for alpha in (0.75, 1.0, 1.5):
        ref = H.lune_measures(ylo, yhi, delta, alpha)[1]
        got = np.array([H.phi2_zero(a, b, c, alpha) for a, b, c in zip(ylo, yhi, delta)])
        assert np.allclose(got, ref, rtol=1e-4)
    for alpha, nu in ((1.0, 1.0), (1.5, 8.0)):
        r = H.closed_zero(alpha, nu, 3_000, seed=3)
        D, se, _, _ = H.dominance_zero(alpha, [nu], 100_000, seed=1)
        assert abs(r["dominated"] - D[0]) < 5 * math.hypot(r["dominated_se"], se[0])
        assert r["closed"] >= r["dominated"] and r["unresolved"] == 0.0


def test_closed_points():
    """The right of Figure 7: five densities per decade for each alpha, its densities of Table 7 among them."""
    pts = H.closed_points()
    for alpha in H.CURVE_ALPHAS:
        nus = [p["nu"] for p in pts if p["alpha"] == alpha]
        lo, hi = H.CLOSED_DECADES[alpha]
        assert min(nus) == pytest.approx(10 ** lo) and max(nus) == pytest.approx(10 ** hi)
        table = {round(s.nu, 9) for s in G.hrg_specs() if isinstance(s, G.HRGSpec) and s.T == 0 and s.alpha == alpha
                 and "density" in s.roles}
        assert table <= set(nus)
    assert len({p["key"] for p in pts}) == len(pts) and all(p["samples"] == H.CLOSED_SAMPLES for p in pts)


# ------------------------------------------------------------------------------------------------- graphs
def test_zeta_alpha_is_the_default():
    assert np.array_equal(G.hyperbolic(300, 6.0, 0.8, 0.5, 4)[1], G.hyperbolic(300, 6.0, 0.8, 0.5, 4, zeta=0.8)[1])


def test_zeta_one_is_curvature_minus_one():
    """zeta = 1, T = 0: an edge if and only if the distance in the plane of curvature -1 is at most R, computed here
    from the same draws; pairs within 1e-9 of the threshold may go either way."""
    n, R, alpha = 700, 12.0, 0.75
    rng = np.random.default_rng(9)
    angle = rng.random(n) * (2.0 * np.pi)
    r = np.arccosh(1.0 + rng.random(n) * (np.cosh(alpha * R) - 1.0)) / alpha
    cosh_d = np.outer(np.cosh(r), np.cosh(r)) - np.outer(np.sinh(r), np.sinh(r)) * np.cos(angle[:, None] - angle[None, :])
    near = np.abs(cosh_d / np.cosh(R) - 1) < 1e-9
    want = np.triu(cosh_d <= np.cosh(R), k=1)
    E = G.hyperbolic(n, R, alpha, 0.0, 9, zeta=1.0)[1]
    got = np.zeros((n, n), bool); got[E[:, 0], E[:, 1]] = True
    assert len(E) > 0 and np.array_equal(got & ~near, want & ~near)


def test_radius_at_temperature_one():
    """T_ONE_R gives, at T = 1, the mean degree of the graph of Table 8 at T = 0 (hrg.calibrate_radius)."""
    zero = next(s for s in G.HRG if "temperature" in s.roles and s.T == 0)
    assert H.calibrate_radius(10_000, 1.0, 1.0, 1, H.mean_degree(*G.load(zero))) == G.T_ONE_R


PINNED_HRG = {   # tag: (n, m, digest) in the environment of uv.lock
    'hrg_n10000_R18.4207_a1_T0_s1': (10000, 13663, 'bf6fb7769bbdf925'),
    'hrg_n10000_R17.0344_a1_T0_s1': (10000, 27253, '06a6c0b1672ee7bc'),
    'hrg_n10000_R15.6849_a1_T0_s1': (10000, 53145, '22fe564ac70e065b'),
    'hrg_n10000_R14.2618_a1_T0_s1': (10000, 108487, '71d799761580a4ff'),
    'hrg_n10000_R12.8755_a1_T0_s1': (10000, 215488, '2bf294b401ff5773'),
    'hrg_n10000_R10.0505_a1_T0_s1': (10000, 840883, '5c7248f54035fbc6'),
    'hrg_n10000_R17.0344_a0.75_T0_z1_s3': (10000, 52754, '12252bd1bfb71e67'),
    'hrg_n10000_R15.8949_a1_T0.25_s1': (10000, 53316, 'ce12ce08563701d8'),
    'hrg_n10000_R16.5881_a1_T0.5_s1': (10000, 53014, '77bf7d1b2873f3b0'),
    'hrg_n10000_R18.0922_a1_T0.75_s1': (10000, 48515, 'e2d485311e1fdabc'),
    'hrg_n10000_R20.1124_a1_T0.9_s1': (10000, 32311, 'b8b2cb9fddda0a34'),
    'hrg_n10000_R19.9531_a1_T1_s1': (10000, 52931, '9208b03652ff7298'),
    'hrg_n2500_R17.1805_a1_T1_s2': (2500, 10921, '4ec6b9e1fa9b2e2c'),
    'hrg_n5000_R18.5668_a1_T1_s2': (5000, 24433, 'b89402a0882cafa3'),
    'hrg_n10000_R19.9531_a1_T1_s2': (10000, 50795, '29a3a2f6a1732e33'),
    'hrg_n20000_R21.3394_a1_T1_s2': (20000, 108835, 'f639c2e8517dd68d'),
    'hrg_n800_R5.0000_a1_T0.25_s0_lcc': (800, 64250, '4fae4fa92769f0eb'),
    'hrg_n800_R5.0000_a1_T0.75_s0_lcc': (800, 90647, '0ad3ee4fff51e439'),
    'hrg_n800_R5.0000_a1_T1_s0_lcc': (800, 101897, 'dc1d9cc513e5f395'),
    'hrg_n5000_R10.1029_a1_T0_s4': (5000, 202495, 'ea8c8c2f9e5c5b24'),
    'hrg_n5000_R10.1029_a1_T0.5_s4': (5000, 307870, '349788782ff7354a'),
}


def test_pinned_hrg_graphs():
    """The graphs of Tables 7 to 10."""
    assert {s.tag: (n, len(E), G.digest(n, E)) for s in G.HRG for n, E in [G.load(s)]} == PINNED_HRG
