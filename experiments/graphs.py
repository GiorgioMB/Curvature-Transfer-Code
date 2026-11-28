"""The graphs of Section 6. Every graph is undirected, simple, and restricted to its largest connected
component; the generators are seeded, so a name always denotes the same edge set.

  REGISTRY   the random graphs and real networks of Table 2 (and of Table 3 and the kappa* stage)
  LARGE      the networks of Table 4 and Figure 5, downloaded once into experiments/data/large/
  FAMILIES   the four random families of Figure 4
"""
import csv
import gzip
import io
import math
import os
import random
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


# ------------------------------------------------------------------------------------------- generators
def erdos_renyi(n, p, seed=0):
    rnd = random.Random(seed)
    return n, [(u, v) for u in range(n) for v in range(u + 1, n) if rnd.random() < p]


def watts_strogatz(n, k, beta, seed=0):
    """Ring with k/2 neighbors on each side; each ring edge is rewired with probability beta."""
    rnd = random.Random(seed)
    edges = {(min(u, (u + d) % n), max(u, (u + d) % n)) for u in range(n) for d in range(1, k // 2 + 1)}
    for u in range(n):
        for d in range(1, k // 2 + 1):
            if rnd.random() < beta:
                edges.discard(tuple(sorted((u, (u + d) % n))))
                while True:
                    w = rnd.randrange(n)
                    if w != u and (min(u, w), max(u, w)) not in edges:
                        edges.add((min(u, w), max(u, w)))
                        break
    return n, sorted(edges)


def barabasi_albert(n, m, seed=0):
    """Preferential attachment from a clique on m + 1 vertices, m edges per new vertex."""
    rnd = random.Random(seed)
    edges = {(u, v) for u in range(m + 1) for v in range(u + 1, m + 1)}
    mult = [u for u in range(m + 1) for _ in range(m)]        # every vertex, once per unit of degree
    for new in range(m + 1, n):
        targets = set()
        while len(targets) < m:
            t = mult[rnd.randrange(len(mult))]
            if t != new:
                targets.add(t)
        for t in targets:
            edges.add((min(new, t), max(new, t)))
            mult += [t, new]
    return n, sorted(edges)


def random_geometric(n, r, seed=0):
    """Points uniform in the unit square, joined at Euclidean distance below r."""
    rnd = random.Random(seed)
    pts = [(rnd.random(), rnd.random()) for _ in range(n)]
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            dx = pts[u][0] - pts[v][0]; dy = pts[u][1] - pts[v][1]
            if dx * dx + dy * dy < r * r:
                edges.append((u, v))
    return n, edges


def random_regular(n, d, seed=0):
    """Configuration model with rejection: pair the stubs, restart on a dead end."""
    rnd = random.Random(seed)
    for _ in range(128):
        stubs = [u for u in range(n) for _ in range(d)]
        rnd.shuffle(stubs)
        edges = set()
        while stubs:
            u = stubs.pop()
            k = next((k for k, v in enumerate(stubs) if v != u and (min(u, v), max(u, v)) not in edges), None)
            if k is None:
                break
            v = stubs.pop(k)
            edges.add((min(u, v), max(u, v)))
        else:
            if len(edges) == n * d // 2:
                return n, sorted(edges)
    raise RuntimeError("no simple d-regular graph after 128 attempts")


def sbm(sizes, p_in, p_out, seed=0):
    """Stochastic block model: probability p_in within a block and p_out between blocks."""
    rnd = random.Random(seed)
    off = [0]
    for s in sizes:
        off.append(off[-1] + s)
    edges = []
    for a in range(len(sizes)):
        for b in range(a, len(sizes)):
            p = p_in if a == b else p_out
            for u in range(off[a], off[a + 1]):
                for v in range(u + 1 if a == b else off[b], off[b + 1]):
                    if rnd.random() < p:
                        edges.append((u, v))
    return off[-1], sorted(edges)


def hyperbolic(n, R, alpha, T, seed=0):
    """Native hyperbolic random graph (Krioukov et al.): uniform angles, cosh(alpha r) uniform in
    [1, cosh(alpha R)], and edges with probability 1 / (1 + exp((d - R) / 2T)) (T = 0: d <= R). Pairs are
    drawn in tiles of the upper triangle, one random stream per tile, so the tile size is fixed."""
    rng = np.random.default_rng(seed)
    theta = rng.random(n) * (2.0 * np.pi)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cR = np.cosh(alpha * R)
    ca = 1.0 + rng.random(n) * (cR - 1.0)                     # cosh(alpha r)
    sa = np.sinh(np.arccosh(ca))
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
                p = 1.0 / (1.0 + np.exp((np.arccosh(np.maximum(1.0, cosh_ad)) / alpha - R) / (2.0 * T)))
                tile = np.random.default_rng(np.uint64((seed ^ 0x9E3779B97F4A7C15) + i0 * 13091204281 + j0 * 334214459))
                mask = tile.random(size=p.shape) < p
            ii, jj = np.nonzero(np.triu(mask, k=1) if i0 == j0 else mask)
            parts.append(np.stack((i0 + ii, j0 + jj), axis=1))
    return n, np.vstack(parts)


# -------------------------------------------------------------------------------- largest component
def largest_component(n, edges):
    """Largest connected component, relabeled 0..n'-1, with unique edges (u, v), u < v."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    if len(e) == 0:
        return 0, e
    _, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    remap = -np.ones(n, np.int64)
    remap[keep] = np.arange(len(keep))
    e = remap[e]
    return len(keep), e[(e[:, 0] >= 0) & (e[:, 1] >= 0)]


# ------------------------------------------------------------------------ the graphs of Tables 2 and 3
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
    prose: str = ""                               # LaTeX name in Table 2 (default: name)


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
    """(n, edges) of the largest connected component of a registry graph."""
    return largest_component(*spec.make(0))


# ---------------------------------------------------------------- the networks of Table 4 and Figure 5
SNAP, GH = "https://snap.stanford.edu/data/", "https://raw.githubusercontent.com/"
MUSAE, GNN = GH + "benedekrozemberczki/MUSAE/master/input/edges/", GH + "shchur/gnn-benchmark/master/data/npz/"


@dataclass(frozen=True)
class LargeSpec:
    name: str
    tag: str
    url: str
    fmt: str          # snap: whitespace edge list with '#' comments; csv: header id_1,id_2; npz: CSR of gnn-benchmark
    min_edges: int    # the parsed graph must have at least this many edges (below the size of the source)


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
    LargeSpec("Amazon", "com_amazon", SNAP + "bigdata/communities/com-amazon.ungraph.txt.gz", "snap", 900_000),  # yang
    LargeSpec("DBLP", "com_dblp", SNAP + "bigdata/communities/com-dblp.ungraph.txt.gz", "snap", 1_000_000),      # yang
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


def load_large(spec):
    """(n, edges) of the largest connected component of a network of LARGE, downloaded and cached on first use."""
    d = os.path.join(DATA, "large")
    os.makedirs(d, exist_ok=True)
    cache = os.path.join(d, f"{spec.tag}.npz")
    if not os.path.exists(cache):
        base = os.path.basename(spec.url)
        src = os.path.join(d, f"{spec.tag}.raw" + (".txt.gz" if base.endswith(".txt.gz") else os.path.splitext(base)[1]))
        if not os.path.exists(src):
            print(f"downloading {spec.url}", flush=True)
            _download(spec.url, src)
        with open(src, "rb") as fh:
            n0, e0 = _parse(spec, fh.read())
        if len(e0) < spec.min_edges:
            raise RuntimeError(f"{spec.name}: {len(e0)} edges, expected at least {spec.min_edges}; delete {src}")
        n, e = largest_component(n0, e0)
        np.savez_compressed(cache + ".tmp.npz", n=n, edges=e, raw_nodes=n0, raw_edges=len(e0))
        os.replace(cache + ".tmp.npz", cache)
    z = np.load(cache)
    return int(z["n"]), z["edges"]


# --------------------------------------------------------------------------- the families of Figure 4
FAMILIES = {
    "er": lambda n, s: erdos_renyi(n, 10.0 / n, s),
    "ba": lambda n, s: barabasi_albert(n, 5, s),
    "rgg": lambda n, s: random_geometric(n, (10.0 / (np.pi * n)) ** 0.5, s),
    "ws": lambda n, s: watts_strogatz(n, 10, 0.2, s),
}
