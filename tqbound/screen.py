"""Screen-then-solve (Algorithm 1): the edges with lazy OR curvature below a threshold. The bound decides
the edges it can, and the transport solver (orcut, in integer arithmetic) the others. Every decision compares
integers."""
import time
from fractions import Fraction

import numpy as np
import orcut

from .tq_lazy import tq_lazy


def screen_then_solve(graph, theta=0, n_jobs=None):
    """For an ``orcut.Graph``, the mask of its edges (in ``graph.edges`` order) with kappa < theta, for a
    rational threshold ``theta`` (an int, a Fraction, or a float, read as the rational it represents). Returns
    a dict with the mask, the edges the bound decided, and the times of the bound and of the transport solver."""
    th = Fraction(theta)
    a, b = th.numerator, th.denominator                     # kappa < theta  <=>  b (den - num) < a den
    ge = np.ascontiguousarray(np.asarray(graph.edges), np.int64)
    ip = np.ascontiguousarray(np.asarray(graph.indptr), np.int64)
    ix = np.ascontiguousarray(np.asarray(graph.indices), np.int64)
    t0 = time.perf_counter()
    out = tq_lazy(ip, ix, ge)
    L, Wu, Wl = out[:, 0], out[:, 1], out[:, 2]
    if max(abs(a), b) * 4 * int(np.abs(out).max(initial=0)) >= 2 ** 63:      # int64 could overflow: Python integers
        L, Wu, Wl = (x.astype(object) for x in (L, Wu, Wl))
    below = np.asarray(b * (L - Wl) < a * L, bool)           # upper end 1 - Wl/L < theta
    above = np.asarray(b * (L - Wu) >= a * L, bool)          # lower end 1 - Wu/L >= theta
    decided = below | above
    mask = below.copy()
    und = np.flatnonzero(~decided)
    t1 = t2 = time.perf_counter()
    if len(und):
        r = orcut.curvature(graph, edges=und, exact_fraction=True, n_jobs=n_jobs)
        t2 = time.perf_counter()
        num, den = r["w1_num"].astype(object), r["w1_den"].astype(object)
        mask[und] = np.asarray(b * (den - num) < a * den, bool)
    return {"below": mask, "decided": decided, "t_bound": t1 - t0, "t_solve": t2 - t1}
