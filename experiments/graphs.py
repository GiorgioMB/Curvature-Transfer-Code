"""The graphs of Section 7. Every graph is undirected and simple, and the generators are seeded, so a name always
denotes the same edge set; the graphs of REGISTRY, LARGE and FAMILIES are restricted to their largest connected
component.

  REGISTRY   the random graphs and real networks of Tables 3 and 4 (and of the paragraph after Theorem 5.2)
  LARGE      the networks of Table 5 and Figure 5, downloaded once into experiments/data/large/
  FAMILIES   the four random families of Figure 4
  HRG        the hyperbolic random graphs of Tables 7 to 10, with every edge (the theorems of Section 6 count every
             edge), except the small-disk ones, which are like those of Table 3
"""
import csv
import gzip
import hashlib
import io
import math
import os
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ------------------------------------------------------------------------------------------- generators
# Every generator is seeded: the same arguments and seed give the same graph, through NumPy's default_rng or, in
# the compiled loops, Numba's generator seeded at the start of the call. Each returns (n, edges): an (m, 2) int64
# array of unique pairs (u, v), u < v, in lexicographic order. tests/test_graphs.py checks all of this.
@njit(cache=True)
def _canon_sorted(n, u, v):
    cnt = np.zeros(n + 1, np.int64)                       # counting sort by the smaller endpoint
    for t in range(len(u)):
        if u[t] != v[t]:
            cnt[min(u[t], v[t]) + 1] += 1
    for x in range(n):
        cnt[x + 1] += cnt[x]
    hi, pos = np.empty(cnt[n], np.int64), cnt[:n].copy()
    for t in range(len(u)):
        if u[t] != v[t]:
            a = min(u[t], v[t])
            hi[pos[a]] = max(u[t], v[t]); pos[a] += 1
    out, e = np.empty((cnt[n], 2), np.int64), 0
    for a in range(n):                                    # then each row: insertion sort, or np.sort for hubs
        r = hi[cnt[a]:cnt[a + 1]]
        if len(r) > 32:
            r[:] = np.sort(r)
        else:
            for t in range(1, len(r)):
                x, s = r[t], t - 1
                while s >= 0 and r[s] > x:
                    r[s + 1] = r[s]; s -= 1
                r[s + 1] = x
        for t in range(len(r)):
            if t == 0 or r[t] != r[t - 1]:
                out[e, 0] = a; out[e, 1] = r[t]; e += 1
    return out[:e]


def _canon(n, u, v):
    """Unique pairs (min, max) of the pairs (u, v) without loops, in lexicographic order (linear time)."""
    return _canon_sorted(int(n), np.ascontiguousarray(u, np.int64), np.ascontiguousarray(v, np.int64))


def _bernoulli(N, p, rng):
    """Sorted positions of the successes among N independent Bernoulli(p) trials, drawn as geometric gaps
    (Batagelj and Brandes), in time proportional to the successes."""
    if p <= 0 or N <= 0:
        return np.empty(0, np.int64)
    out, last = [], -1
    while True:
        pos = last + np.cumsum(rng.geometric(min(p, 1.0), int(N * p + 6 * math.sqrt(N * p) + 16)))
        out.append(pos[pos < N])
        if pos[-1] >= N:
            return np.concatenate(out)
        last = int(pos[-1])


def _pairs(k, n):
    """The pairs (u, v), u < v, at the positions k of the row-major list of the pairs of 0..n-1."""
    u = np.arange(n, dtype=np.int64)
    first = u * n - u * (u + 1) // 2                     # position of (u, u + 1)
    u = np.searchsorted(first, k, side="right") - 1
    return np.stack((u, k - first[u] + u + 1), axis=1)


def erdos_renyi(n, p, seed=0):
    """G(n, p): every pair independently with probability p."""
    return n, _pairs(_bernoulli(n * (n - 1) // 2, p, np.random.default_rng(seed)), n)


def sbm(sizes, p_in, p_out, seed=0):
    """Stochastic block model: probability p_in within a block and p_out between blocks."""
    rng = np.random.default_rng(seed)
    off = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    parts = []
    for a, sa in enumerate(sizes):
        parts.append(off[a] + _pairs(_bernoulli(sa * (sa - 1) // 2, p_in, rng), sa))
        for b in range(a + 1, len(sizes)):
            k = _bernoulli(sa * sizes[b], p_out, rng)
            parts.append(np.stack((off[a] + k // sizes[b], off[b] + k % sizes[b]), axis=1))
    E = np.vstack(parts)
    return int(off[-1]), _canon(int(off[-1]), E[:, 0], E[:, 1])


def random_geometric(n, r, seed=0):
    """Points uniform in the unit square, joined at Euclidean distance below r (pairs found by a k-d tree)."""
    x = np.random.default_rng(seed).random((n, 2))
    e = cKDTree(x).query_pairs(r * (1 + 1e-9), output_type="ndarray").reshape(-1, 2)
    d = x[e[:, 0]] - x[e[:, 1]]
    e = e[d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] < r * r]
    return n, _canon(n, e[:, 0], e[:, 1])


@njit(cache=True)
def _barabasi_albert(n, m, seed):
    np.random.seed(seed)
    E = np.empty((m * (m + 1) // 2 + (n - m - 1) * m, 2), np.int64)
    e = 0
    for u in range(m + 1):                                # the initial clique
        for v in range(u + 1, m + 1):
            E[e, 0] = u; E[e, 1] = v; e += 1
    T = np.empty(m, np.int64)
    for new in range(m + 1, n):
        t = 0
        while t < m:                                      # an endpoint of a uniform edge: degree-proportional
            z = np.random.randint(0, 2 * e)
            x = E[z >> 1, z & 1]
            if not np.any(T[:t] == x):
                T[t] = x; t += 1
        for s in range(m):
            E[e, 0] = T[s]; E[e, 1] = new; e += 1
    return E


def barabasi_albert(n, m, seed=0):
    """Preferential attachment from a clique on m + 1 vertices: every new vertex joins m distinct earlier
    vertices, each chosen with probability proportional to its degree."""
    E = _barabasi_albert(n, m, seed)
    return n, _canon(n, E[:, 0], E[:, 1])


@njit(cache=True)
def _watts_strogatz(n, k, beta, seed):
    np.random.seed(seed)
    E = set()
    for u in range(n):
        for d in range(1, k // 2 + 1):
            E.add(min(u, (u + d) % n) * n + max(u, (u + d) % n))
    for u in range(n):
        for d in range(1, k // 2 + 1):
            if np.random.random() < beta:
                E.discard(min(u, (u + d) % n) * n + max(u, (u + d) % n))
                while True:
                    w = np.random.randint(0, n)
                    if w != u and min(u, w) * n + max(u, w) not in E:
                        E.add(min(u, w) * n + max(u, w))
                        break
    keys = np.empty(len(E), np.int64)
    for t, key in enumerate(E):
        keys[t] = key
    return keys


def watts_strogatz(n, k, beta, seed=0):
    """Ring with k/2 neighbors on each side; each ring edge (u, u + d) is rewired with probability beta to
    (u, w), w uniform among the vertices that create no loop or multiple edge."""
    keys = np.sort(_watts_strogatz(n, k, beta, seed))
    return n, np.stack((keys // n, keys % n), axis=1)


@njit(cache=True)
def _random_regular(n, d, seed):
    np.random.seed(seed)
    for attempt in range(1000):
        S = np.repeat(np.arange(n), d)
        np.random.shuffle(S)
        E = set()
        top = n * d
        while top > 0:                                    # pair the last stub with a suitable one
            u, j = S[top - 1], -1
            for trial in range(32):
                c = np.random.randint(0, top - 1)
                if S[c] != u and min(u, S[c]) * n + max(u, S[c]) not in E:
                    j = c
                    break
            if j < 0:
                for c in range(top - 1):
                    if S[c] != u and min(u, S[c]) * n + max(u, S[c]) not in E:
                        j = c
                        break
            if j < 0:
                break                                     # a dead end: start again
            E.add(min(u, S[j]) * n + max(u, S[j]))
            S[j] = S[top - 2]
            top -= 2
        if top == 0:
            keys = np.empty(len(E), np.int64)
            for t, key in enumerate(E):
                keys[t] = key
            return keys
    return np.empty(0, np.int64)


def random_regular(n, d, seed=0):
    """Random d-regular graph: the stubs, in random order, are paired with random partners that create no loop
    or multiple edge, starting again on a dead end."""
    if (n * d) % 2 or d >= n:
        raise ValueError("a d-regular graph on n vertices needs n d even and d < n")
    keys = np.sort(_random_regular(n, d, seed))
    if len(keys) != n * d // 2:
        raise RuntimeError("no simple d-regular graph after 1000 attempts")
    return n, np.stack((keys // n, keys % n), axis=1)


def hyperbolic(n, R, alpha, T, seed=0, zeta=None):
    """Native hyperbolic random graph (Krioukov et al.): uniform angles, cosh(alpha r) uniform in
    [1, cosh(alpha R)], and edges with probability 1 / (1 + exp((d - R) / 2T)) (T = 0: d <= R), where d is the
    distance in the hyperbolic plane of curvature -zeta^2. The default zeta = alpha is the parametrization of Table 3,
    with power-law exponent 3; zeta = 1 is the model of Section 6, with exponent 2 alpha + 1. Pairs are drawn in
    tiles of the upper triangle, one random stream per tile, so the tile size is fixed."""
    rng = np.random.default_rng(seed)
    angle = rng.random(n) * (2.0 * np.pi)
    cos_t, sin_t = np.cos(angle), np.sin(angle)
    cR = np.cosh(alpha * R)
    ca = 1.0 + rng.random(n) * (cR - 1.0)                     # cosh(alpha r)
    sa = np.sinh(np.arccosh(ca))
    z = alpha
    if zeta is not None and zeta != alpha:                    # cosh and sinh of zeta r, the radii unchanged
        r = np.arccosh(ca) / alpha
        z, cR, ca, sa = zeta, np.cosh(zeta * R), np.cosh(zeta * r), np.sinh(zeta * r)
    bs = max(128, int(math.ceil(n / 8)))
    parts = []
    for i0 in range(0, n, bs):
        for j0 in range(i0, n, bs):
            I, J = slice(i0, i0 + bs), slice(j0, j0 + bs)
            cosh_ad = np.outer(ca[I], ca[J]) - np.outer(sa[I], sa[J]) * (np.outer(cos_t[I], cos_t[J])
                                                                       + np.outer(sin_t[I], sin_t[J]))
            if T <= 0.0:
                mask = cosh_ad <= cR
            else:
                p = 1.0 / (1.0 + np.exp((np.arccosh(np.maximum(1.0, cosh_ad)) / z - R) / (2.0 * T)))
                tile = np.random.default_rng(np.uint64((seed ^ 0x9E3779B97F4A7C15) + i0 * 13091204281 + j0 * 334214459))
                mask = tile.random(size=p.shape) < p
            ii, jj = np.nonzero(np.triu(mask, k=1) if i0 == j0 else mask)
            parts.append(np.stack((i0 + ii, j0 + jj), axis=1))
    E = np.vstack(parts)
    return n, _canon(n, E[:, 0], E[:, 1])


def warmup():
    """Compile the generators that Numba compiles, so that tasks share the cache instead of racing to write it."""
    for f in (lambda: barabasi_albert(30, 2, 0), lambda: watts_strogatz(30, 4, 0.2, 0), lambda: random_regular(30, 4, 0)):
        largest_component(*f())


# -------------------------------------------------------------------------------- largest component
def largest_component(n, edges):
    """Largest connected component, relabeled 0..n'-1, with unique edges (u, v), u < v."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    e = _canon(n, e[:, 0], e[:, 1])
    if len(e) == 0:
        return 0, e
    _, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    remap = -np.ones(n, np.int64)
    remap[keep] = np.arange(len(keep))
    e = remap[e]
    return len(keep), e[(e[:, 0] >= 0) & (e[:, 1] >= 0)]


# ------------------------------------------------------------------------ the graphs of Tables 3 and 4
def edgelist(name):
    """A network of experiments/data: one edge "u,v" per line; other lines are skipped."""
    edges = []
    with open(os.path.join(DATA, f"{name}.csv"), newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            try:
                u, v = int(row[0]), int(row[1])
            except (ValueError, IndexError):
                continue
            if u != v:
                edges.append((min(u, v), max(u, v)))
    e = np.unique(np.array(edges, dtype=np.int64).reshape(-1, 2), axis=0)
    return int(e.max()) + 1, e


@dataclass(frozen=True)
class Spec:
    name: str                                     # name in the results and the tables
    tag: str                                      # file name in results/
    group: str                                    # random | real
    make: Callable = field(compare=False, repr=False)   # seed -> (n, edges)
    prose: str = ""                               # LaTeX name in Table 3 (default: name)


def _random(name, tag, make, prose):
    return Spec(name, tag, "random", make, prose)


def _real(name, file):
    return Spec(name, f"real_{file}", "real", lambda s: edgelist(file))


def _hrg(T):
    return lambda s: hyperbolic(800, 5.0, 1.0, T, s)


REGISTRY = [
    _random("BA(800, 2)", "ba_n800_m2", lambda s: barabasi_albert(800, 2, s), "BA$(800,2)$"),
    _random("BA(800, 5)", "ba_n800_m5", lambda s: barabasi_albert(800, 5, s), "BA$(800,5)$"),
    _random("BA(1600, 2)", "ba_n1600_m2", lambda s: barabasi_albert(1600, 2, s), "BA$(1600,2)$"),
    _random("BA(1600, 5)", "ba_n1600_m5", lambda s: barabasi_albert(1600, 5, s), "BA$(1600,5)$"),
    _random("ER(800, 0.0100125)", "er_n800_p0.0100125", lambda s: erdos_renyi(800, 0.0100125, s), "ER$(800)$"),
    _random("ER(1600, 0.0050031)", "er_n1600_p0.0050031", lambda s: erdos_renyi(1600, 0.0050031, s), "ER$(1600)$"),
    _random("RGG(800, 0.056419)", "rg_n800_r0.056419", lambda s: random_geometric(800, 0.056419, s), "RGG$(800)$"),
    _random("RGG(1600, 0.039894)", "rg_n1600_r0.039894", lambda s: random_geometric(1600, 0.039894, s),
            "RGG$(1600)$"),
    _random("HRG(800, 5.0, 1.0, 0.0)", "hrg_n800_R5.0_a1.0_T0.0", _hrg(0.0), "HRG ($T=0$)"),
    _random("HRG(800, 5.0, 1.0, 0.5)", "hrg_n800_R5.0_a1.0_T0.5", _hrg(0.5), "HRG ($T=0.5$)"),
    _random("WS(800, 10, 0.05)", "ws_n800_k10_b0.05", lambda s: watts_strogatz(800, 10, 0.05, s), "WS$(800,p=0.05)$"),
    _random("WS(800, 10, 0.2)", "ws_n800_k10_b0.2", lambda s: watts_strogatz(800, 10, 0.2, s), "WS$(800,p=0.2)$"),
    _random("WS(1600, 10, 0.05)", "ws_n1600_k10_b0.05", lambda s: watts_strogatz(1600, 10, 0.05, s),
            "WS$(1600,p=0.05)$"),
    _random("WS(1600, 10, 0.2)", "ws_n1600_k10_b0.2", lambda s: watts_strogatz(1600, 10, 0.2, s),
            "WS$(1600,p=0.2)$"),
    _random("SBM(2x500, 0.012, 0.004)", "sbm2_n1000_pin0.012018_pout0.004006",
            lambda s: sbm([500, 500], 0.012018, 0.004006, s), "SBM (assortative)"),
    _random("SBM(2x500, 0.004, 0.012)", "sbm2_n1000_pin0.004002_pout0.012006",
            lambda s: sbm([500, 500], 0.004002, 0.012006, s), "SBM (disassortative)"),
    _random("RReg(1000, 8)", "rreg_n1000_d8", lambda s: random_regular(1000, 8, s), "RReg$(1000,8)$"),
    _random("RReg(2000, 8)", "rreg_n2000_d8", lambda s: random_regular(2000, 8, s), "RReg$(2000,8)$"),
    _real("Arxiv", "arxiv"), _real("Jazz", "jazz"), _real("Karate", "karate"), _real("Power Grid", "power_grid"),
    _real("Yeast", "yeast"), _real("Cora", "cora"), _real("CiteSeer", "citeseer"), _real("PubMed", "pubmed"),
]
QUICK = ["BA(800, 2)", "ER(800, 0.0100125)", "WS(800, 10, 0.2)", "Karate", "Yeast"]   # --quick: a smoke run
assert len({s.name for s in REGISTRY} | {s.tag for s in REGISTRY}) == 2 * len(REGISTRY), "duplicate name or tag"


def specs(only=None, quick=False):
    """Registry entries in table order; ``only``: names or tags."""
    out = [s for s in REGISTRY if not quick or s.name in QUICK]
    if only:
        keep = {x.strip() for x in only}
        out = [s for s in out if s.name in keep or s.tag in keep]
        if keep - {s.name for s in out} - {s.tag for s in out}:
            raise SystemExit(f"unknown graph(s): {sorted(keep - {s.name for s in out} - {s.tag for s in out})}")
    return out


def load(spec):
    """(n, edges) of a graph of REGISTRY or HRG: the largest connected component of a registry graph, and for an HRG
    every edge (or its largest component, with whole = False)."""
    if isinstance(spec, HRGSpec):
        n, E = hyperbolic(spec.n, spec.R, spec.alpha, spec.T, spec.seed, spec.zeta)
        return (n, E) if spec.whole else largest_component(n, E)
    return largest_component(*spec.make(0))


def digest(n, E):
    """A short hash of a graph, by which tests/ pin the random graphs."""
    return hashlib.sha256(np.int64(n).tobytes() + np.ascontiguousarray(E, np.int64).tobytes()).hexdigest()[:16]


# --------------------------------------------------------------- the hyperbolic random graphs of Section 7
@dataclass(frozen=True)
class HRGSpec:
    """A graph hyperbolic(n, R, alpha, T, seed, zeta) of Tables 7 to 10."""
    name: str                                     # name in the results
    tag: str                                      # file name in results/
    n: int
    R: float
    alpha: float
    T: float
    seed: int
    zeta: float | None = None                     # curvature -zeta^2; None: zeta = alpha, as in Table 3
    whole: bool = True                            # every edge; False: the largest connected component
    roles: tuple = ()                             # its rows: density, temperature, growth, small disk, large disk
    attainable: bool = False                      # its table reports the attainable range of every edge
    group: str = "hrg"

    @property
    def nu(self):
        """The density nu of R = 2 log(n / nu)."""
        return self.n * math.exp(-self.R / 2)


NU0 = 3.927                       # T = 0, alpha = 1: mean degree 10 in the limit model
T_ONE_R = 19.953125               # T = 1: the R of n = 10,000 with the mean degree of T = 0 (hrg.calibrate_radius)
NU_ONE = 10_000 * math.exp(-T_ONE_R / 2)


def nu_at(T):
    """The density with the mean degree of the limit model at T = 0: C_T nu = C_0 NU0, C_T = 2 pi T / sin(pi T)."""
    return NU0 if T == 0 else NU0 * math.sin(math.pi * T) / (math.pi * T)


def _hrg7(n=10_000, nu=None, R=None, T=0.0, alpha=1.0, zeta=None, seed=1, whole=True, roles=(), attainable=False):
    R = 2 * math.log(n / nu) if R is None else R
    z = "" if zeta is None else f", zeta {zeta:g}"
    name = f"HRG({n}, {R:.4f}, {alpha:g}, {T:g}{z}, seed {seed}{'' if whole else ', largest component'})"
    tag = f"hrg_n{n}_R{R:.4f}_a{alpha:g}_T{T:g}{'' if zeta is None else f'_z{zeta:g}'}_s{seed}{'' if whole else '_lcc'}"
    return HRGSpec(name, tag, n, R, alpha, T, seed, zeta, whole, roles, attainable)


HRG = [
    *[_hrg7(nu=nu, roles=("density", "temperature") if nu == NU0 else ("density",), attainable=nu == NU0)
      for nu in (1.0, 2.0, NU0, 8.0, 16.0, 65.7)],                                  # Table 7, and T = 0 of Table 8
    _hrg7(nu=2.0, alpha=0.75, zeta=1.0, seed=3, roles=("density",)),                # Table 7: alpha = 3/4
    *[_hrg7(nu=nu_at(T), T=T, roles=("temperature",), attainable=True) for T in (0.25, 0.5, 0.75, 0.9)],   # Table 8
    _hrg7(R=T_ONE_R, T=1.0, roles=("temperature",), attainable=True),
    *[_hrg7(n=n, R=2 * math.log(n / NU_ONE), T=1.0, seed=2, roles=("growth",)) for n in (2_500, 5_000, 10_000, 20_000)],
    *[_hrg7(n=800, R=5.0, T=T, seed=0, whole=False, roles=("small disk",), attainable=True) for T in (0.25, 0.75, 1.0)],
    *[_hrg7(n=5_000, nu=32.0, T=T, seed=4, roles=("large disk",)) for T in (0.0, 0.5)],
]
SMALL_DISK = {0.0: "HRG(800, 5.0, 1.0, 0.0)", 0.5: "HRG(800, 5.0, 1.0, 0.5)"}   # the HRGs of Table 3, by T
HRG_QUICK = [_hrg7(n=2_000, nu=NU0, roles=("temperature",), attainable=True),        # --quick: a smoke run
             _hrg7(n=2_000, nu=nu_at(0.5), T=0.5, roles=("temperature",), attainable=True)]
assert len({s.tag for s in HRG + HRG_QUICK + REGISTRY}) == len(HRG) + len(HRG_QUICK) + len(REGISTRY), "duplicate tag"


def hrg_specs(quick=False):
    """The graphs that Section 7 classifies: those of HRG and the two HRGs of Table 3 (--quick: HRG_QUICK)."""
    return list(HRG_QUICK) if quick else HRG + specs(list(SMALL_DISK.values()))


# ---------------------------------------------- the node-classification benchmarks of Table 6 (over-squashing)
def _bench(name, file):
    return Spec(name, f"bench_{file}", "benchmark", lambda s: edgelist(file))


BENCHMARKS = [_bench("Texas", "texas"), _bench("Cornell", "cornell"), _bench("Wisconsin", "wisconsin"),
              _bench("Chameleon", "chameleon"), _bench("Squirrel", "squirrel"), _bench("Actor", "actor")]
BENCH_QUICK = {"Texas", "Cora"}


def bench_specs(quick=False):
    """The node-classification benchmarks of the curvature-based rewiring of Topping et al. (2022), as Tori et al. (2025)
    use them: the six graphs of BENCHMARKS (experiments/data/make_benchmarks.py) and the Planetoid graphs of REGISTRY,
    which are the same components."""
    out = BENCHMARKS + [s for s in REGISTRY if s.tag in ("real_cora", "real_citeseer", "real_pubmed")]
    return [s for s in out if not quick or s.name in BENCH_QUICK]


def spec(tag):
    """The entry of REGISTRY, BENCHMARKS or HRG with this tag or name."""
    for s in REGISTRY + BENCHMARKS + HRG + HRG_QUICK:
        if tag in (s.tag, s.name):
            return s
    raise SystemExit(f"unknown graph: {tag}")


# ---------------------------------------------------------------- the networks of Table 5 and Figure 5
SNAP, GH = "https://snap.stanford.edu/data/", "https://raw.githubusercontent.com/"
MUSAE, GNN = GH + "benedekrozemberczki/MUSAE/master/input/edges/", GH + "shchur/gnn-benchmark/master/data/npz/"


@dataclass(frozen=True)
class LargeSpec:
    name: str
    tag: str
    url: str
    fmt: str          # snap: whitespace edge list with '#' comments; csv: header id_1,id_2; npz: CSR of gnn-benchmark
    min_edges: int    # the parsed graph must have at least this many edges (below the size of the source)
    sweep: bool = True                # also in Figure 5 (every threshold)


LARGE = [  # by number of edges; source: the citation key of the paper
    LargeSpec("Deezer", "deezer_europe", GH + "benedekrozemberczki/karateclub/master/dataset/node_level/deezer/"
              "edges.csv", "csv", 90_000),                                          # rozemberczki_characteristic_2020
    LargeSpec("Facebook", "facebook_pages", MUSAE + "facebook_edges.csv", "csv", 165_000),    # rozemberczki_multiscale_2021
    LargeSpec("Enron", "email_enron", SNAP + "email-Enron.txt.gz", "snap", 180_000),          # leskovec_community_2009
    LargeSpec("AstroPh", "ca_astroph", SNAP + "ca-AstroPh.txt.gz", "snap", 190_000),          # leskovec_graph_2007
    LargeSpec("Brightkite", "loc_brightkite", SNAP + "loc-brightkite_edges.txt.gz", "snap", 210_000),  # cho_friendship_2011
    LargeSpec("Amazon-Photo", "amazon_photo", GNN + "amazon_electronics_photo.npz", "npz", 115_000),   # shchur_pitfalls_2018
    LargeSpec("Twitch-DE", "twitch_de", MUSAE + "DE_edges.csv", "csv", 150_000),              # rozemberczki_multiscale_2021
    LargeSpec("Crocodile", "wiki_crocodile", MUSAE + "crocodile_edges.csv", "csv", 165_000),  # rozemberczki_multiscale_2021
    LargeSpec("Squirrel", "wiki_squirrel", MUSAE + "squirrel_edges.csv", "csv", 195_000),     # rozemberczki_multiscale_2021
    LargeSpec("Amazon-Comp.", "amazon_computers", GNN + "amazon_electronics_computers.npz", "npz", 240_000),  # shchur
    LargeSpec("Coauthor-Phys.", "coauthor_physics", GNN + "ms_academic_phy.npz", "npz", 240_000),             # shchur
    LargeSpec("GitHub", "musae_github", MUSAE + "git_edges.csv", "csv", 285_000),             # rozemberczki_multiscale_2021
    LargeSpec("Epinions", "soc_epinions1", SNAP + "soc-Epinions1.txt.gz", "snap", 400_000),   # richardson_trust_2003
    LargeSpec("Amazon", "com_amazon", SNAP + "bigdata/communities/com-amazon.ungraph.txt.gz", "snap", 900_000),  # yang_defining_2012
    LargeSpec("DBLP", "com_dblp", SNAP + "bigdata/communities/com-dblp.ungraph.txt.gz", "snap", 1_000_000),      # yang_defining_2012
    # larger networks, in Table 5 only: Figure 5 solves the undecided edges at 183 thresholds and bounds
    LargeSpec("Youtube", "com_youtube", SNAP + "bigdata/communities/com-youtube.ungraph.txt.gz", "snap", 2_800_000, False),  # yang_defining_2012
    LargeSpec("Wiki-Talk", "wiki_talk", SNAP + "wiki-Talk.txt.gz", "snap", 4_000_000, False),      # leskovec_signed_2010
    LargeSpec("Skitter", "as_skitter", SNAP + "as-skitter.txt.gz", "snap", 10_500_000, False),     # leskovec_graphs_2005
    LargeSpec("Pokec", "soc_pokec", SNAP + "soc-pokec-relationships.txt.gz", "snap", 20_000_000, False),  # takac_data_2012
    LargeSpec("LiveJournal", "com_lj", SNAP + "bigdata/communities/com-lj.ungraph.txt.gz", "snap", 33_000_000, False),  # yang_defining_2012
    LargeSpec("Orkut", "com_orkut", SNAP + "bigdata/communities/com-orkut.ungraph.txt.gz", "snap", 110_000_000, False),  # yang_defining_2012
]
LARGE_QUICK = ["Deezer"]


def large_specs(quick=False):
    return [s for s in LARGE if not quick or s.name in LARGE_QUICK]


def _download(url, path, retries=4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tqbound/2.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            os.replace(path + ".part", path)
            return
        except Exception as err:                      # network errors: retry with backoff
            last = err
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}: {last}")


def _parse(spec, raw):
    """(n, edges) of the raw file: self-loops dropped, directions and duplicates merged, ids relabeled."""
    if spec.fmt == "snap":
        e = np.loadtxt(io.BytesIO(gzip.decompress(raw) if spec.url.endswith(".gz") else raw), comments="#",
                       dtype=np.int64, usecols=(0, 1))
    elif spec.fmt == "csv":
        e = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1, dtype=np.int64, usecols=(0, 1))
    else:
        z = np.load(io.BytesIO(raw), allow_pickle=True)
        A = sp.csr_matrix((z["adj_data"], z["adj_indices"], z["adj_indptr"]), shape=tuple(z["adj_shape"])).tocoo()
        e = np.stack([A.row, A.col], axis=1)
    e = np.asarray(e, dtype=np.int64).reshape(-1, 2)
    e = e[e[:, 0] != e[:, 1]]
    ids, inv = np.unique(e, return_inverse=True)
    return int(len(ids)), np.unique(np.sort(inv.reshape(-1, 2).astype(np.int64), axis=1), axis=0)


def fetch_large(spec):
    """The raw file of a network of LARGE, downloaded on first use."""
    d = os.path.join(DATA, "large")
    os.makedirs(d, exist_ok=True)
    base = os.path.basename(spec.url)
    src = os.path.join(d, f"{spec.tag}.raw" + (".txt.gz" if base.endswith(".txt.gz") else os.path.splitext(base)[1]))
    if not os.path.exists(src):
        print(f"downloading {spec.url}", flush=True)
        _download(spec.url, src)
    return src


def load_large(spec):
    """(n, edges) of the largest connected component of a network of LARGE, parsed and cached on first use."""
    cache = os.path.join(DATA, "large", f"{spec.tag}.npz")
    if not os.path.exists(cache):
        src = fetch_large(spec)
        with open(src, "rb") as fh:
            n0, e0 = _parse(spec, fh.read())
        if len(e0) < spec.min_edges:
            raise RuntimeError(f"{spec.name}: {len(e0)} edges, expected at least {spec.min_edges}; delete {src}")
        n, e = largest_component(n0, e0)
        tmp = f"{cache}.{os.getpid()}.tmp.npz"                      # tasks on other nodes may parse it too
        np.savez_compressed(tmp, n=n, edges=e, raw_nodes=n0, raw_edges=len(e0))
        os.replace(tmp, cache)
    z = np.load(cache)
    return int(z["n"]), z["edges"]


# --------------------------------------------------------------------------- the families of Figure 4
FAMILIES = {
    "er": lambda n, s: erdos_renyi(n, 10.0 / n, s),
    "ba": lambda n, s: barabasi_albert(n, 5, s),
    "rgg": lambda n, s: random_geometric(n, (10.0 / (np.pi * n)) ** 0.5, s),
    "ws": lambda n, s: watts_strogatz(n, 10, 0.2, s),
}
