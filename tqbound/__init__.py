"""TQ, the bound of Theorem 5.3 on the Ollivier-Ricci curvature of every edge, for one-step measures; the attainable
range of Theorem 5.2; and the baselines BM and TLW. The bound of the lazy measure in integers, screen-then-solve
(Algorithm 1), BF, and the reference curvatures come from orcut (faster-or-curvature, native backend)."""
from .baselines import bm_tlw, snap
from .attainable_range import chunks_by_size, local_batch, lower_and_relaxed, upper_end
from .tq_general import tq_general

__all__ = ["bm_tlw", "chunks_by_size", "local_batch", "lower_and_relaxed", "snap", "tq_general", "upper_end"]
__version__ = "2.0.0"
