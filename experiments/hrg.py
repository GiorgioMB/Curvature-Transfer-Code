"""The experiments of Section 7 on hyperbolic random graphs (Section 6), one function per task. main.py plans them
with the rest; --hrg without leaves them out, and --hrg only plans them alone.

  hrg       (graph)          dominated, visibly closed and open edges, and the open pairs           Tables 7 to 10
  hrglimit  (point)          the limit model: D_0 or D_T by Monte Carlo over typical edges, and at
                             T = 0 the share of them that meets the condition of Theorem 6.2 (i)    Tables 7, 8
                             and the bound of the proof of Theorem 6.2 (iv); the points curve_*
                             give the same on a grid of densities                                   Figure 7
  range     (graph, chunk)   the attainable range of every edge, non-lazy measure, as for Table 3
                             (steps.range_chunk)                                                    Tables 8, 9
  hrgclosed (point)          the limit model at T = 0: the share of typical edges that are dominated
                             or visibly closed, simulating the points joined to their endpoints      Figure 7

An edge (i, j), i the endpoint of lower degree (ties: lower index), is dominated if U_i is empty, visibly closed if
every pair of U_i x U_j is a cross edge or has a common neighbor in C u U_i (the neighbors of i other than j, as no
point of U_i is joined to j), and open otherwise; by Lemma 6.1 the
attainable range of a dominated or visibly closed edge is a single point. The classes come from the local data
alone, in bitsets. check() compares them with the attainable range: on every dominated or visibly closed edge the
relaxation without free degrees must equal the lower end, and gather refuses to write if one does not.

In the limit model, under the Palm distribution, the heights of the endpoints of the typical edge are independent
Exp(alpha - 1/2) and their offset has density proportional to q_T; given them, the edge is dominated with
probability 1 - (1 - e^{-nu Phi})(1 - e^{-nu Phi'}) (Theorems 6.2 and 6.3). Phi and Phi' integrate over the height
(T = 0: an interval at each height) or over the height and the offset (T > 0: a logarithmic grid with the exact
tail), by Simpson's rule in the height. A task uses the same typical edges for all of its nu, so its estimates are
non-increasing in nu, like D_T.

Whether the typical edge is visibly closed depends on the points joined to its endpoints, which closed_zero simulates:
the points joined to the lower endpoint p, and the number of those joined to the upper one p' and not to p, which is
Poisson of mean nu Phi' (phi2_zero) and gives the degrees, so i is the endpoint of lower degree (ties: a fair coin,
since the indices of the native graphs are independent of the positions). If i = p, the points joined to p' and not to
p, possibly very many, are drawn one at a time and the edge is open at the first one that some x of U_i cannot reach
in two steps through C u U_i; a point of C u U_i whose interval contains that of p' at every height reaches all of
them at once. If i = p', those points are fewer than U_p and are all drawn.
"""
import math

import numba as nb
import numpy as np

from . import graphs, steps as S

DOMINATED, VISIBLY_CLOSED, OPEN = 0, 1, 2
SAMPLES = {"zero": 1_000_000, "soft": 20_000}           # typical edges per task, at T = 0 and at T > 0
SAMPLES_QUICK = {"zero": 20_000, "soft": 200}
CURVE_ALPHAS = (0.75, 1.0, 1.5)                          # Figure 7: alpha = 3/4 and 1 are those of Table 7
CURVE_TS = (0.0, 0.5)
CURVE_DECADES = (-2, 6)                                  # nu from 1e-2 to 1e6, ten per decade (--quick: two)
CLOSED_DECADES = {0.75: (-2.0, 1.8), 1.0: (-2.0, 2.4), 1.5: (-2.0, 2.4)}   # Figure 7, right: five per decade; for
                                                         # alpha = 3/4 the lower endpoints are heavier-tailed, and
                                                         # above 10^1.8 more than 0.25% of edges exceed CLOSED_CAP
CLOSED_SAMPLES, CLOSED_SAMPLES_QUICK = 20_000, 300       # typical edges per density
CLOSED_CAP = 50_000                                      # more points joined to p than this: the edge is unresolved


# ----------------------------------------------------------------------------------------------- classes
@nb.njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@nb.njit(cache=True)
def _bit(row, v):
    return (row[v >> 6] >> np.uint64(v & 63)) & np.uint64(1)


@nb.njit(cache=True)
def _bitsets(ip, ix):
    n = len(ip) - 1
    B = np.zeros((n, (n + 63) // 64), np.uint64)
    for v in range(n):
        for k in range(ip[v], ip[v + 1]):
            B[v, ix[k] >> 6] |= np.uint64(1) << np.uint64(ix[k] & 63)
    return B


@nb.njit(parallel=True, cache=True)
def _classes(ip, ix, eu, ev, B):
    m, W = len(eu), B.shape[1]
    cls = np.zeros(m, np.int8); n_open = np.zeros(m, np.int64); n_pairs = np.zeros(m, np.int64)
    for e in nb.prange(m):
        i, j = eu[e], ev[e]
        if ip[j + 1] - ip[j] < ip[i + 1] - ip[i] or (ip[j + 1] - ip[j] == ip[i + 1] - ip[i] and j < i):
            i, j = j, i
        Ui = B[i] & ~B[j]                                      # U_i = N(i) \ N[j] and U_j = N(j) \ N[i]
        Uj = B[j] & ~B[i]
        Ui[j >> 6] &= ~(np.uint64(1) << np.uint64(j & 63))
        Uj[i >> 6] &= ~(np.uint64(1) << np.uint64(i & 63))
        ci, cj = 0, 0
        for w in range(W):
            ci += _popcount(Ui[w]); cj += _popcount(Uj[w])
        if ci == 0 or cj == 0:
            continue                                           # dominated
        n_pairs[e] = ci * cj
        reach = np.empty(W, np.uint64)
        for k in range(ip[i], ip[i + 1]):
            x = ix[k]
            if _bit(Ui, x) == 0:
                continue
            for w in range(W):                                 # y in U_j within distance 2 of x through N(i):
                reach[w] = B[x, w] & Uj[w]                     # a cross edge, or
            for kk in range(ip[x], ip[x + 1]):
                z = ix[kk]
                if _bit(B[i], z) == 1:                         # a common neighbor z in N(i)
                    for w in range(W):
                        reach[w] |= B[z, w] & Uj[w]
            for w in range(W):
                n_open[e] += _popcount(Uj[w] & ~reach[w])
        cls[e] = VISIBLY_CLOSED if n_open[e] == 0 else OPEN
    return cls, n_open, n_pairs


def classes(ip, ix, E):
    """(class, number of open pairs, number of pairs of U_i x U_j) of every edge of E in the CSR graph (ip, ix)."""
    return _classes(ip, ix, np.ascontiguousarray(E[:, 0]), np.ascontiguousarray(E[:, 1]), _bitsets(ip, ix))


def mean_degree(n, E):
    """2m over the number of vertices with an edge (the graphs of HRG keep the vertices without one)."""
    return 2 * len(E) / max(1, np.count_nonzero(np.bincount(np.asarray(E).ravel(), minlength=n)))


def classify(spec, force=False):
    """The classes of every edge of a graph, in the edge order of steps.build, which the range chunks index:
    results/hrg/<tag>.json (shares of the classes, and open_pairs: the mean, over open edges, of the share of the
    pairs of U_i x U_j that are open) and .npz (per edge: cls, n_open, n_pairs)."""
    if S.done("hrg", spec.tag) and not force:
        return False
    n, E = graphs.load(spec)
    g, ge, ip, ix = S.build(n, E)
    cls, n_open, n_pairs = classes(ip, ix, ge)
    op = cls == OPEN
    S.save("hrg", spec.tag, {"name": spec.name, "tag": spec.tag, "n": int(n), "m": int(len(ge)),
                             "digest": graphs.digest(n, E), "mean_degree": mean_degree(n, E),
                             "dominated": float(np.mean(cls == DOMINATED)),
                             "visibly_closed": float(np.mean(cls == VISIBLY_CLOSED)), "open": float(np.mean(op)),
                             "open_pairs": float(np.mean(n_open[op] / n_pairs[op])) if op.any() else 0.0},
           {"cls": cls, "n_open": n_open, "n_pairs": n_pairs})
    return True


def check(spec):
    """Lemma 6.1 against the attainable range: on every dominated or visibly closed edge, the relaxation without
    free degrees must equal the lower end. results/hrgcheck/<tag>.json; None without classes or range chunks."""
    ps = S.parts("range", spec.tag)
    if not S.done("hrg", spec.tag) or not ps:
        return None
    cls = np.load(S.path("hrg", spec.tag)[:-5] + ".npz")["cls"]
    idx, lo, relaxed = (np.concatenate([a[k] for _, a in ps]) for k in ("idx", "lo_s", "hi_f"))
    det = cls[idx] <= VISIBLY_CLOSED
    res = {"name": spec.name, "tag": spec.tag, "edges": int(len(idx)), "determined": int(det.sum()),
           "violations": int(np.sum(det & (relaxed - lo > 1e-12)))}
    S.save("hrgcheck", spec.tag, res)
    return res


def calibrate_radius(n, T, alpha, seed, target, lo=14.0, hi=30.0, steps=9):
    """The R, by bisection on [lo, hi], at which hyperbolic(n, R, alpha, T, seed) has mean degree ``target``
    (graphs.T_ONE_R comes from it)."""
    for _ in range(steps):
        R = (lo + hi) / 2
        lo, hi = (R, hi) if mean_degree(*graphs.hyperbolic(n, R, alpha, T, seed)) > target else (lo, R)
    return (lo + hi) / 2


# ------------------------------------------------------------------------------------------- limit model
def c_alpha(alpha):
    """Theorem 6.2 (i): the probability (2 alpha - 1) / (alpha (4 alpha - 1)) of the condition on the positions."""
    return (2 * alpha - 1) / (alpha * (4 * alpha - 1))


def curve_nus(quick=False):
    """The densities of the curves of Figure 7: logarithmically spaced over CURVE_DECADES, ten per decade (two)."""
    lo, hi = CURVE_DECADES
    return [round(float(x), 9) for x in np.logspace(lo, hi, (2 if quick else 10) * (hi - lo) + 1)]


def at_most_two(alpha, nus, k=4001, top=60.0):
    """Theorem 6.2 (iv): for every nu of nus, the probability that the region Q of the typical edge, the points within
    horizontal distance 1 of an endpoint and above height y_lo + y_hi + 2 log 3, holds at most two points. Given the
    heights their number is Poisson of mean nu psi, psi = (2 / pi) 3^{-2 alpha} e^{-alpha (y_lo + y_hi)}, and under
    the Palm distribution y_lo + y_hi is Gamma(2, alpha - 1/2): Simpson's rule in y_lo + y_hi, whose weight beyond
    top / (alpha - 1/2) is (1 + top) e^{-top}. The regions at the two endpoints hold at most two points with this
    probability each, so the typical edge is dominated or visibly closed with probability at least 1 - 2 at_most_two."""
    beta = alpha - 0.5
    s, w = _simpson(0.0, top / beta, k)
    m = np.outer(np.asarray(nus, float), (2 / math.pi) * 3.0 ** (-2 * alpha) * np.exp(-alpha * s))
    return (np.exp(-m) * (1 + m + m * m / 2)) @ (beta * beta * s * np.exp(-beta * s) * w)


def _simpson(a, b, k):
    """Nodes and weights of Simpson's rule on [a, b], k (odd) nodes."""
    y = np.linspace(a, b, k)
    w = np.full(k, 2.0); w[1::2] = 4.0; w[0] = w[-1] = 1.0
    return y, w * (y[1] - y[0]) / 3


def lune_measures(ylo, yhi, delta, alpha, k=1201, top=60.0):
    """T = 0: Phi and Phi' (per unit nu) for the lower endpoint at offset 0 and the upper one at delta >= 0. At height
    h the points joined to an endpoint form an interval, and the integrand is the length of one interval outside the
    other. Heights above top / alpha are left out; their weight is e^{-top (1 - 1/(2 alpha))}."""
    y, w = _simpson(0.0, top / alpha, k)
    a = np.exp((np.asarray(ylo)[:, None] + y) / 2)
    b = np.exp((np.asarray(yhi)[:, None] + y) / 2)
    d = np.asarray(delta)[:, None]
    overlap = np.clip(np.minimum(a, d + b) - np.maximum(-a, d - b), 0.0, None)
    dens = (alpha / np.pi) * np.exp(-alpha * y) * w
    return (2 * a - overlap) @ dens, (2 * b - overlap) @ dens


def dominance_zero(alpha, nus, samples, seed=0, batch=4_000):
    """Theorem 6.2 (ii): D_0(alpha, nu) for every nu of nus, with standard errors; and the share of typical edges that
    meet the condition of (i), with its standard error."""
    rng = np.random.default_rng(seed)
    nus = np.asarray(nus, float)
    s1, s2, met, done = np.zeros(len(nus)), np.zeros(len(nus)), 0, 0
    while done < samples:
        k = min(batch, samples - done)
        y = rng.exponential(1 / (alpha - 0.5), (2, k))
        ylo, yhi = y.min(axis=0), y.max(axis=0)
        delta = rng.random(k) * np.exp((ylo + yhi) / 2)
        cond = delta <= np.exp(yhi / 2) - np.exp(ylo / 2)       # Phi = 0: dominated whatever the other points
        phi, phi2 = lune_measures(ylo, yhi, delta, alpha)
        p = 1 - (1 - np.exp(-np.outer(nus, phi))) * (1 - np.exp(-np.outer(nus, phi2)))
        p[:, cond] = 1.0
        s1 += p.sum(axis=1); s2 += (p * p).sum(axis=1); met += int(cond.sum()); done += k
    mean, g = s1 / samples, met / samples
    return mean, np.sqrt(np.maximum(s2 / samples - mean ** 2, 0.0) / samples), g, math.sqrt(g * (1 - g) / samples)


@nb.njit(cache=True)
def _q(s, inv_t):
    return 1.0 / (1.0 + s ** inv_t)


@nb.njit(parallel=True, cache=True)
def _soft(y1, y2, delta, alpha, T, yg, yw, tg, tw, out):
    """out[s] = (Lambda_12, Lambda_21) per unit nu: the expected numbers of points joined to one endpoint and not to
    the other, for endpoints at offsets 0 and delta[s]. Lambda depends on the offset only through |delta|."""
    inv_t = 1.0 / T
    tail = tg[-1] ** (1.0 - inv_t) / (inv_t - 1.0)               # int beyond the grid of t^{-1/T}, in units of a
    for s in nb.prange(len(y1)):
        for side in range(2):
            yv = y1[s] if side == 0 else y2[s]
            yu = y2[s] if side == 0 else y1[s]
            lam = 0.0
            for k in range(len(yg)):
                a = math.exp((yv + yg[k]) / 2)
                b = math.exp((yu + yg[k]) / 2)
                J = 2.0 * a * tail                               # far points: joined to v with q ~ t^{-1/T}, not to u
                for q in range(len(tg)):
                    x = a * tg[q]
                    J += tw[q] * a * _q(tg[q], inv_t) * ((1.0 - _q(abs(x - delta[s]) / b, inv_t))
                                                         + (1.0 - _q((x + delta[s]) / b, inv_t)))
                lam += yw[k] * (alpha / math.pi) * math.exp(-alpha * yg[k]) * J
            out[s, side] = lam


def soft_measures(y1, y2, delta, alpha, T, ky=121, kt=1601):
    """T > 0: (Lambda_12, Lambda_21) per unit nu for endpoints at heights y1, y2 and offsets 0, delta. Heights up
    to 40 / alpha by Simpson's rule (ky nodes), offsets on a logarithmic grid from 1e-9 to 1e9 times the scale
    e^{(y_v + h)/2} (kt nodes), and beyond it the exact tail."""
    yg, yw = _simpson(0.0, 40.0 / alpha, ky)
    lt = np.linspace(math.log(1e-9), math.log(1e9), kt)
    tg = np.exp(lt); tw = tg * (lt[1] - lt[0]); tw[[0, -1]] /= 2
    out = np.empty((len(y1), 2))
    _soft(np.asarray(y1, float), np.asarray(y2, float), np.asarray(delta, float), alpha, T, yg, yw, tg, tw, out)
    return out[:, 0], out[:, 1]


def offsets(T, size, rng):
    """S >= 0 with density proportional to 1 / (1 + s^{1/T}) (0 < T < 1): the inverse of its distribution function on
    a logarithmic grid, and beyond the grid that of the tail s^{-1/T}."""
    s = np.concatenate([[0.0], np.logspace(-8, 8, 40_001)])
    f = 1 / (1 + s ** (1 / T))
    cdf = np.concatenate([[0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(s))])
    total = cdf[-1] + s[-1] ** (1 - 1 / T) / (1 / T - 1)
    u = rng.random(size) * total
    out = np.interp(u, cdf, s)
    far = u > cdf[-1]
    out[far] = ((total - u[far]) * (1 / T - 1)) ** (1 / (1 - 1 / T))
    return out


def dominance_soft(alpha, nus, T, samples, seed=0, ky=121, kt=1601):
    """Theorem 6.3: D_T(alpha, nu) for every nu of nus (0 < T < 1), with standard errors."""
    rng = np.random.default_rng(seed)
    y1, y2 = rng.exponential(1 / (alpha - 0.5), (2, samples))
    delta = offsets(T, samples, rng) * np.exp((y1 + y2) / 2)
    l12, l21 = soft_measures(y1, y2, delta, alpha, T, ky, kt)
    nus = np.asarray(nus, float)
    p = 1 - (1 - np.exp(-np.outer(nus, l12))) * (1 - np.exp(-np.outer(nus, l21)))
    return p.mean(axis=1), p.std(axis=1) / math.sqrt(samples)


def limit_points(quick=False):
    """The tasks of the limit model: D_0 at the densities of each alpha of Table 7, and D_T at each temperature
    0 < T < 1 of Table 8 with the density of its graph. Keys a<alpha>_T<T>. The graphs have curvature -1 (zeta = 1,
    or alpha = 1), as the limit model assumes. The curves of Figure 7 are points of their own, keys
    curve_a<alpha>_T<T> on the densities of curve_nus, so that the tasks of the tables keep their outputs."""
    pts = {}
    for s in graphs.hrg_specs(quick):
        if isinstance(s, graphs.HRGSpec) and s.T < 1 and {"density", "temperature"} & set(s.roles):
            key = f"{'quick_' if quick else ''}a{s.alpha:g}_T{s.T:g}"
            pts.setdefault(key, {"key": key, "alpha": s.alpha, "T": s.T, "nus": set()})["nus"].add(round(s.nu, 9))
    for alpha in CURVE_ALPHAS:
        for T in CURVE_TS:
            key = f"{'quick_' if quick else ''}curve_a{alpha:g}_T{T:g}"
            pts[key] = {"key": key, "alpha": alpha, "T": T, "nus": set(curve_nus(quick))}
    n = SAMPLES_QUICK if quick else SAMPLES
    return [dict(p, nus=sorted(p["nus"]), samples=n["zero" if p["T"] == 0 else "soft"]) for p in pts.values()]


def limit(key, samples, force=False):
    """D_0 or D_T of one point of limit_points: results/hrglimit/<key>.json."""
    if S.done("hrglimit", key) and not force:
        return False
    p = next((q for q in limit_points(key.startswith("quick_")) if q["key"] == key), None)
    if p is None:
        raise SystemExit(f"unknown point of the limit model: {key}")
    if p["T"] == 0:
        mean, se, met, met_se = dominance_zero(p["alpha"], p["nus"], samples)
        extra = {"condition": met, "condition_se": met_se, "c_alpha": c_alpha(p["alpha"]),
                 "at_most_two": at_most_two(p["alpha"], p["nus"]).tolist()}
    else:
        (mean, se), extra = dominance_soft(p["alpha"], p["nus"], p["T"], samples), {}
    S.save("hrglimit", key, {"key": key, "alpha": p["alpha"], "T": p["T"], "nus": p["nus"], "samples": int(samples),
                             "D": mean.tolist(), "se": se.tolist(), **extra})
    return True


# ------------------------------------------------------------------- dominated or visibly closed, T = 0
@nb.njit(cache=True)
def _seg(alpha, f0, lo, hi):
    """The integral over [max(lo, 1), max(hi, 1)] of u^{-2 alpha} (f0 False) or u^{-2 alpha - 1} (f0 True)."""
    lo, hi = max(lo, 1.0), max(hi, 1.0)
    e = -2.0 * alpha if f0 else 1.0 - 2.0 * alpha
    vh = 0.0 if math.isinf(hi) else hi ** e / e
    return vh - lo ** e / e


@nb.njit(cache=True)
def phi2_zero(ylo, yhi, delta, alpha):
    """T = 0: Phi' (per unit nu), the measure of the points joined to the upper endpoint (delta, yhi) and not to the
    lower one (0, ylo), in closed form: with u = e^{h/2}, the length outside at height h is 2 e^{yhi/2} u below
    u1 = delta / (2 e^{ylo/2} + D), D u + delta between u1 and u2 = delta / D, and 2 D u above, D = e^{yhi/2} - e^{ylo/2}."""
    e0, e1 = math.exp(ylo / 2.0), math.exp(yhi / 2.0)
    d = e1 - e0
    u1 = delta / (2.0 * e0 + d)
    u2 = delta / d if d > 0.0 else math.inf
    tot = 2.0 * e1 * _seg(alpha, False, 1.0, u1) + d * _seg(alpha, False, u1, u2) + delta * _seg(alpha, True, u1, u2)
    if d > 0.0:
        tot += 2.0 * d * _seg(alpha, False, u2, math.inf)
    return (2.0 * alpha / math.pi) * tot


@nb.njit(cache=True)
def _joined(ta, ha, tb, hb):
    return abs(ta - tb) <= math.exp((ha + hb) / 2.0)


@nb.njit(cache=True)
def _servers(t, h, conn, xs):
    """For each connector w (indices conn), the positions in xs of the x that w reaches in one step (itself, or a
    neighbor), as CSR."""
    nw, nx = len(conn), len(xs)
    cnt = np.zeros(nw + 1, np.int64)
    for a in range(nw):
        w = conn[a]
        for b in range(nx):
            x = xs[b]
            if w == x or _joined(t[w], h[w], t[x], h[x]):
                cnt[a + 1] += 1
    for a in range(nw):
        cnt[a + 1] += cnt[a]
    idx = np.empty(cnt[nw], np.int64)
    fill = cnt[:-1].copy()
    for a in range(nw):
        w = conn[a]
        for b in range(nx):
            x = xs[b]
            if w == x or _joined(t[w], h[w], t[x], h[x]):
                idx[fill[a]] = b
                fill[a] += 1
    return cnt, idx


@nb.njit(cache=True)
def _reaches_all(ty, hy, t, h, conn, cnt, idx, need, mark, stamp):
    """Whether every x with need[b] is reached by the target (ty, hy) through some connector joined to it."""
    left = 0
    for b in range(len(need)):
        if need[b]:
            left += 1
    if left == 0:
        return True
    for a in range(len(conn)):
        w = conn[a]
        if _joined(t[w], h[w], ty, hy):
            for k in range(cnt[a], cnt[a + 1]):
                b = idx[k]
                if need[b] and mark[b] != stamp:
                    mark[b] = stamp
                    left -= 1
                    if left == 0:
                        return True
    return False


@nb.njit(cache=True)
def _draw_outside(c_in, y_in, c_out, y_out, beta):
    """A point joined to (c_out, y_out) and not to (c_in, y_in), by rejection; None-like (nan) after 10^6 tries."""
    for _ in range(1_000_000):
        hh = np.random.exponential(1.0 / beta)
        b = math.exp((y_out + hh) / 2.0)
        tt = c_out + (2.0 * np.random.random() - 1.0) * b
        if abs(tt - c_in) > math.exp((y_in + hh) / 2.0):
            return tt, hh
    return math.nan, math.nan


@nb.njit(cache=True)
def classify_typical(ylo, yhi, delta, t, h, in_c, n_q, tq, hq, alpha, coin, cap):
    """0 dominated, 1 visibly closed, 2 open, 3 unresolved: the typical edge with endpoints p = (0, ylo) and
    p' = (delta, yhi), the points (t, h) joined to p (in_c: also joined to p'), and n_q points joined to p' and not
    to p: those of (tq, hq) if it holds n_q of them, else drawn here when needed. coin breaks a tie of degrees in
    favor of p."""
    given = len(tq) == n_q and n_q > 0
    beta = alpha - 0.5
    n = len(t)
    n_c = 0
    for k in range(n):
        if in_c[k]:
            n_c += 1
    n_up = n - n_c
    if n_up < n_q or (n_up == n_q and coin):                 # i = p, the targets drawn one at a time
        if n_up == 0:
            return 0
        conn = np.arange(n)
        xs = np.empty(n_up, np.int64)
        b = 0
        for k in range(n):
            if not in_c[k]:
                xs[b] = k
                b += 1
        cnt, idx = _servers(t, h, conn, xs)
        need = np.ones(n_up, np.bool_)                       # an x reached by a connector that covers p' needs nothing
        e1 = math.exp(yhi / 2.0)
        for a in range(n):
            w = conn[a]
            if h[w] > yhi and abs(t[w] - delta) <= math.exp(h[w] / 2.0) - e1:
                for k in range(cnt[a], cnt[a + 1]):
                    need[idx[k]] = False
        if not need.any():
            return 1
        mark = np.zeros(n_up, np.int64)
        for s in range(n_q):
            if s >= cap:
                return 3
            if given:
                ty, hy = tq[s], hq[s]
            else:
                ty, hy = _draw_outside(0.0, ylo, delta, yhi, beta)
                if math.isnan(ty):
                    return 3
            if not _reaches_all(ty, hy, t, h, conn, cnt, idx, need, mark, s + 1):
                return 2
        return 1
    if n_q == 0:                                             # i = p'
        return 0
    m = n + n_q
    tt = np.empty(m); hh = np.empty(m)
    tt[:n] = t; hh[:n] = h
    for s in range(n_q):
        if given:
            ty, hy = tq[s], hq[s]
        else:
            ty, hy = _draw_outside(0.0, ylo, delta, yhi, beta)
            if math.isnan(ty):
                return 3
        tt[n + s] = ty; hh[n + s] = hy
    conn = np.empty(n_c + n_q, np.int64)
    b = 0
    for k in range(n):
        if in_c[k]:
            conn[b] = k
            b += 1
    for s in range(n_q):
        conn[b] = n + s
        b += 1
    xs = np.arange(n, m)
    cnt, idx = _servers(tt, hh, conn, xs)
    need = np.ones(n_q, np.bool_)
    mark = np.zeros(n_q, np.int64)
    s = 0
    for k in range(n):
        if not in_c[k]:
            s += 1
            if not _reaches_all(t[k], h[k], tt, hh, conn, cnt, idx, need, mark, s):
                return 2
    return 1


_NONE = np.empty(0)


@nb.njit(cache=True)
def _closed_zero(alpha, nu, samples, seed, cap):
    np.random.seed(seed)
    beta = alpha - 0.5
    lam = 2.0 * alpha / (math.pi * beta)                     # points joined to a point at height y: lam nu e^{y/2}
    out = np.zeros(4, np.int64)
    for _ in range(samples):
        L = np.random.exponential(1.0 / (2.0 * beta))
        G = np.random.exponential(1.0 / beta)
        ylo, yhi = L, L + G
        delta = np.random.random() * math.exp((2.0 * L + G) / 2.0)
        n = np.random.poisson(nu * lam * math.exp(ylo / 2.0))
        if n > cap:
            out[3] += 1
            continue
        t = np.empty(n); h = np.empty(n); in_c = np.zeros(n, np.bool_)
        for k in range(n):
            hk = np.random.exponential(1.0 / beta)
            t[k] = (2.0 * np.random.random() - 1.0) * math.exp((ylo + hk) / 2.0)
            h[k] = hk
            in_c[k] = _joined(t[k], hk, delta, yhi)
        n_q = np.random.poisson(nu * phi2_zero(ylo, yhi, delta, alpha))
        coin = np.random.random() < 0.5
        out[classify_typical(ylo, yhi, delta, t, h, in_c, n_q, _NONE, _NONE, alpha, coin, cap)] += 1
    return out


def closed_zero(alpha, nu, samples, seed=0, cap=CLOSED_CAP):
    """Theorem 6.2 at a finite density nu: the shares of typical edges that are dominated and that are dominated or
    visibly closed, with standard errors, and the share left unresolved (more than cap points joined to an endpoint
    to examine), which these shares leave out."""
    c = _closed_zero(float(alpha), float(nu), int(samples), int(seed), int(cap)) / samples
    dom, closed = c[0], c[0] + c[1]
    return {"dominated": float(dom), "dominated_se": math.sqrt(dom * (1 - dom) / samples),
            "closed": float(closed), "closed_se": math.sqrt(closed * (1 - closed) / samples), "unresolved": float(c[3])}


def closed_points(quick=False):
    """The tasks of the right of Figure 7: one per alpha of CURVE_ALPHAS and density, on five densities per decade
    over CLOSED_DECADES[alpha] (--quick: one) and at the densities of Table 7 for that alpha. Keys
    closed_a<alpha>_nu<nu>."""
    per = 1 if quick else 5
    pts = []
    for alpha in CURVE_ALPHAS:
        lo, hi = CLOSED_DECADES[alpha]
        grid = {round(float(x), 9) for x in np.logspace(lo, hi, int(round((hi - lo) * per)) + 1)}
        nus = set(grid) | {round(s.nu, 9) for s in graphs.hrg_specs(quick) if isinstance(s, graphs.HRGSpec)
                           and s.T == 0 and s.alpha == alpha and "density" in s.roles}
        for nu in sorted(nus):
            key = f"{'quick_' if quick else ''}closed_a{alpha:g}_nu{nu:g}"
            pts.append({"key": key, "alpha": alpha, "nu": nu,
                        "samples": CLOSED_SAMPLES_QUICK if quick else CLOSED_SAMPLES})
    return pts


def closed(key, samples, force=False):
    """One point of closed_points: results/hrgclosed/<key>.json."""
    if S.done("hrgclosed", key) and not force:
        return False
    p = next((q for q in closed_points(key.startswith("quick_")) if q["key"] == key), None)
    if p is None:
        raise SystemExit(f"unknown point of the limit model: {key}")
    seed = int(np.random.SeedSequence([int(1000 * p["alpha"]), int(round(1e6 * p["nu"]))]).generate_state(1)[0] % 2**31)
    S.save("hrgclosed", key, {"key": key, "alpha": p["alpha"], "T": 0.0, "nu": p["nu"], "samples": int(samples),
                              "seed": seed, **closed_zero(p["alpha"], p["nu"], samples, seed)})
    return True


def warmup():
    """Compile the kernels of this module on a small graph, so that the tasks share the numba cache."""
    n, E = graphs.barabasi_albert(60, 3, 1)
    g, ge, ip, ix = S.build(n, E)
    classes(ip, ix, ge)
    soft_measures(np.zeros(2), np.ones(2), np.ones(2), 1.0, 0.5, ky=5, kt=9)
    closed_zero(1.0, 1.0, 5)
