"""The generators of experiments/graphs.py. Seeded: the same seed gives the same graph, whatever was generated
before and in a fresh process, and different seeds give different graphs. Correct: canonical simple graphs, the
structure each model fixes, and the distribution it claims (decided on fixed seeds, so the checks are
deterministic). Pinned: the random graphs of Tables 3 and 4 and of Figure 4 by a hash, so that a change of the
generators, or of the NumPy and Numba versions in uv.lock, shows up here before it shows up in the results."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from experiments import graphs as G

GENERATORS = {
    "erdos_renyi": lambda s: G.erdos_renyi(300, 0.03, s),
    "watts_strogatz": lambda s: G.watts_strogatz(300, 6, 0.3, s),
    "barabasi_albert": lambda s: G.barabasi_albert(300, 3, s),
    "random_geometric": lambda s: G.random_geometric(300, 0.1, s),
    "random_regular": lambda s: G.random_regular(300, 5, s),
    "sbm": lambda s: G.sbm([100, 120, 80], 0.05, 0.01, s),
    "hyperbolic": lambda s: G.hyperbolic(300, 6.0, 0.8, 0.5, s),
}


def digest(n, E):
    return hashlib.sha256(np.int64(n).tobytes() + np.ascontiguousarray(E, np.int64).tobytes()).hexdigest()[:16]


def digests(seed):
    return {name: digest(*f(seed)) for name, f in GENERATORS.items()}


# ---------------------------------------------------------------------------------------------- seeded
@pytest.mark.parametrize("name", GENERATORS)
def test_seeded(name):
    (n1, a), (n2, b), (_, c) = GENERATORS[name](1), GENERATORS[name](1), GENERATORS[name](2)
    assert n1 == n2 and np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_no_hidden_state():
    """A graph depends only on its arguments: not on what was generated before, in this process or another."""
    first = digests(3)
    for f in reversed(list(GENERATORS.values())):
        f(4)
    assert digests(3) == first
    code = (f"import importlib.util as u; s = u.spec_from_file_location('t', {os.path.abspath(__file__)!r}); "
            "t = u.module_from_spec(s); s.loader.exec_module(t); import json; print(json.dumps(t.digests(3)))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env={**os.environ, "PYTHONPATH": root},
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out.strip().splitlines()[-1]) == first


# ---------------------------------------------------------------------------------------------- correct
@pytest.mark.parametrize("name", GENERATORS)
def test_canonical_simple_graph(name):
    n, E = GENERATORS[name](5)
    assert E.dtype == np.int64 and E.ndim == 2 and E.shape[1] == 2 and len(E) > 0
    assert np.all((0 <= E[:, 0]) & (E[:, 0] < E[:, 1]) & (E[:, 1] < n))
    assert np.all(np.diff(E[:, 0] * n + E[:, 1]) > 0)          # unique, in lexicographic order


def test_canon_matches_numpy():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 300))
        e = rng.integers(0, n, size=(int(rng.integers(0, 2000)), 2))
        lo, hi = e.min(axis=1), e.max(axis=1)
        ref = np.unique(np.stack((lo, hi), axis=1)[lo != hi], axis=0)
        assert np.array_equal(G._canon(n, e[:, 0], e[:, 1]), ref.reshape(-1, 2))
    star = np.stack((np.arange(1, 4001), np.zeros(4000, np.int64)), axis=1)    # one long row
    assert np.array_equal(G._canon(4001, star[:, 0], star[:, 1]), star[:, ::-1])


def test_erdos_renyi_is_gnp():
    n = 40
    N = n * (n - 1) // 2
    assert np.array_equal(G.erdos_renyi(n, 1.0, 0)[1], np.array([(u, v) for u in range(n) for v in range(u + 1, n)]))
    assert len(G.erdos_renyi(n, 0.0, 0)[1]) == 0
    p, S = 0.2, 400
    count, sizes = np.zeros((n, n)), []
    for s in range(S):
        E = G.erdos_renyi(n, p, s)[1]
        count[E[:, 0], E[:, 1]] += 1
        sizes.append(len(E))
    freq = count[np.triu_indices(n, 1)] / S                  # every pair with probability p
    assert abs(freq.mean() - p) < 0.005 and np.abs(freq - p).max() < 5 * np.sqrt(p * (1 - p) / S)
    assert abs(np.mean(sizes) - N * p) < 4 * np.sqrt(N * p * (1 - p) / S)
    assert 0.7 < np.var(sizes) / (N * p * (1 - p)) < 1.35   # independent pairs: binomial variance


def test_sbm_blocks_and_rates():
    sizes = [30, 40, 20]
    block = np.repeat(np.arange(3), sizes)
    within, between = sum(s * (s - 1) // 2 for s in sizes), 30 * 40 + 30 * 20 + 40 * 20
    E = G.sbm(sizes, 1.0, 0.0, 0)[1]                           # disjoint cliques
    assert len(E) == within and np.all(block[E[:, 0]] == block[E[:, 1]])
    E = G.sbm(sizes, 0.0, 1.0, 0)[1]                           # complete multipartite
    assert len(E) == between and np.all(block[E[:, 0]] != block[E[:, 1]])
    w = b = 0
    for s in range(200):
        E = G.sbm(sizes, 0.3, 0.05, s)[1]
        same = block[E[:, 0]] == block[E[:, 1]]
        w += same.sum(); b += (~same).sum()
    assert abs(w / (200 * within) - 0.3) < 0.005 and abs(b / (200 * between) - 0.05) < 0.002


def test_random_geometric_is_exact():
    n, r = 400, 0.08
    for s in range(3):
        x = np.random.default_rng(s).random((n, 2))         # the points the generator draws
        dx, dy = x[:, None, 0] - x[None, :, 0], x[:, None, 1] - x[None, :, 1]
        u, v = np.nonzero(np.triu(dx * dx + dy * dy < r * r, k=1))
        assert np.array_equal(G.random_geometric(n, r, s)[1], np.stack((u, v), axis=1))


def test_hyperbolic_threshold_is_exact():
    """At T = 0 the tiles reproduce the full matrix: an edge if and only if cosh(alpha d) <= cosh(alpha R)."""
    n, R, alpha = 700, 6.0, 0.8                                # several tiles of 128
    rng = np.random.default_rng(9)
    angle = rng.random(n) * (2.0 * np.pi)
    cR = np.cosh(alpha * R)
    ca = 1.0 + rng.random(n) * (cR - 1.0)
    sa = np.sinh(np.arccosh(ca))
    c, s_ = np.cos(angle), np.sin(angle)
    cosh_ad = np.outer(ca, ca) - np.outer(sa, sa) * (np.outer(c, c) + np.outer(s_, s_))
    u, v = np.nonzero(np.triu(cosh_ad <= cR, k=1))
    assert np.array_equal(G.hyperbolic(n, R, alpha, 0.0, 9)[1], np.stack((u, v), axis=1))


def test_barabasi_albert_structure():
    n, m = 2000, 4
    E = G.barabasi_albert(n, m, 0)[1]
    deg = np.bincount(E.ravel(), minlength=n)
    assert len(E) == m * (m + 1) // 2 + (n - m - 1) * m
    assert np.all(np.bincount(E[:, 1], minlength=n)[m + 1:] == m)    # m edges to earlier vertices each
    assert deg.min() >= m and deg.max() > 10 * m                       # preferential attachment: hubs


def test_watts_strogatz_structure():
    n, k = 500, 6
    ring = {(min(u, (u + d) % n), max(u, (u + d) % n)) for u in range(n) for d in range(1, k // 2 + 1)}
    assert set(map(tuple, G.watts_strogatz(n, k, 0.0, 0)[1].tolist())) == ring
    for beta in (0.1, 0.5, 1.0):
        E = G.watts_strogatz(n, k, beta, 1)[1]
        assert len(E) == n * k // 2                            # a rewiring removes one edge and adds one
        rewired = 1 - len(ring & set(map(tuple, E.tolist()))) / len(ring)
        assert abs(rewired - beta) < 0.06


def test_random_regular_structure():
    for n, d in ((100, 3), (51, 4), (1000, 8)):
        E = G.random_regular(n, d, 0)[1]
        assert len(E) == n * d // 2 and np.all(np.bincount(E.ravel(), minlength=n) == d)
    with pytest.raises(ValueError):
        G.random_regular(5, 3, 0)


# ---------------------------------------------------------------------------------------------- pinned
PINNED = {   # name: (n, m, digest) in the environment of uv.lock
    'BA(800, 2)': (800, 1597, 'd8e2e1d94c3f6c7d'),
    'BA(800, 5)': (800, 3985, 'cb2405b25c787425'),
    'BA(1600, 2)': (1600, 3197, 'c85ac9b2b3afbdd5'),
    'BA(1600, 5)': (1600, 7985, '87f0dd4284e0edfe'),
    'ER(800, 0.0100125)': (800, 3155, 'a3b98c1c08fa4127'),
    'ER(1600, 0.0050031)': (1600, 6426, 'fb8ee89c9801595a'),
    'RGG(800, 0.056419)': (798, 3044, 'bb370f94dc680969'),
    'RGG(1600, 0.039894)': (1600, 6173, '5e981f9b6b98eb90'),
    'HRG(800, 5.0, 1.0, 0.0)': (800, 59231, '59e1ca2fef434b99'),
    'HRG(800, 5.0, 1.0, 0.5)': (800, 77050, '1b36736bb3a29d8b'),
    'WS(800, 10, 0.05)': (800, 4000, '214c19cca75a2dc8'),
    'WS(800, 10, 0.2)': (800, 4000, 'c6c5e0d718ce9b85'),
    'WS(1600, 10, 0.05)': (1600, 8000, 'd5e2cbaf16e41144'),
    'WS(1600, 10, 0.2)': (1600, 8000, 'f927cdbea8a5de3c'),
    'SBM(2x500, 0.012, 0.004)': (1000, 3950, 'ed9bbcd531923baf'),
    'SBM(2x500, 0.004, 0.012)': (1000, 3921, 'c02317238efa3c99'),
    'RReg(1000, 8)': (1000, 4000, '31c8339ccea22770'),
    'RReg(2000, 8)': (2000, 8000, 'd9700a401b29f9e1'),
    'er(1000)': (1000, 4907, 'add5844f883cd532'),
    'er(10000)': (10000, 49965, '027336664e704ea3'),
    'ba(1000)': (1000, 4985, 'b50e182463da79b4'),
    'ba(10000)': (10000, 49985, '671e8627e05dc22e'),
    'rgg(1000)': (1000, 4712, 'eef9f1ae9203df25'),
    'rgg(10000)': (9989, 49759, 'bd5d4839383dc1c4'),
    'ws(1000)': (1000, 5000, 'cf9fa1ccaa9c0ad7'),
    'ws(10000)': (10000, 50000, 'ffb7aae18e5a5d31'),
}


def test_pinned_graphs():
    """The random graphs of Tables 3 and 4 and the families of Figure 4 at two sizes."""
    got = {s.name: (n, len(E), digest(n, E)) for s in G.REGISTRY if s.group == "random" for n, E in [G.load(s)]}
    for f in G.FAMILIES:
        for size in (1_000, 10_000):
            n, E = G.largest_component(*G.FAMILIES[f](size, 0))
            got[f"{f}({size})"] = (n, len(E), digest(n, E))
    assert got == PINNED


def test_benchmarks():
    """The node-classification benchmarks of Table 6: the components of Topping et al. (2022), with the node counts that
    Tori et al. (2025) report, and the Planetoid components of REGISTRY."""
    nodes = {"Texas": 135, "Cornell": 140, "Wisconsin": 184, "Chameleon": 832, "Squirrel": 2186, "Actor": 4388,
             "Cora": 2485, "CiteSeer": 2120, "PubMed": 19717}
    specs = G.bench_specs()
    assert [s.name for s in specs] == list(nodes)
    for s in specs:
        n, E = G.load(s)
        assert n == nodes[s.name] and len(E) > 0 and G.spec(s.tag) is s
    assert {s.name for s in G.bench_specs(quick=True)} == G.BENCH_QUICK
