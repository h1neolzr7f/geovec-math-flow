"""
Wave-2B Verified Spatial Indexing, Linear-Memory Optimal Transport, and
Exact Edge-Integrated Zernike / Quaternion Shape Moments for GeoVec-Math-Flow.

Grounds three formally verified DeepMind `formal-papers` results in production-ready
NumPy / optional C99-ctypes code:

1. **Repaired Pointerless Left-Balanced k-d Tree (`arXiv:2211.00120`, Ingo Wald)**:
   - Exact O(1) `subtree_size_left_balanced(s, N)` (`ss`) and `segment_begin_left_balanced(s, l, N)` (`sb`).
   - Exact Wald parallel tag-sort builder repairing the Section 7.1 prefix-skipping bug:
     skipping `[0, F(l))` during step `l`'s sort corrupts the 2-point dataset `[10, 5]`
     into `[5, 10]` (left child `10 > 5`); the sharp repair skips `[0, F(l-1))` for `l >= 1`
     (`0` at `l = 0`) during sort and `[0, F(l))` during tag update.
   - Exact $O(N \\log N)$ pointerless partition builder (Wald Observation 2.1) and exact
     stackless/iterative pointerless k-NN traversal (ZERO child pointers, ZERO recursion stack),
     with an optional self-contained C99/ctypes accelerator (`gcc -O3`).

2. **Linear-Memory $O(N)$ Annealed Sinkhorn / Dual O-BDRS Optimal Transport (`arXiv:2609.33814`)**:
   - Standalone log-domain Dual O-BDRS (`lam in [1, 2)`, recovering Dual BDRS / Annealed
     Sinkhorn with Momentum at `lam = 1.0`) using tiled matrix-free log-sum-exp so peak
     memory is $O(m + n + B^2)$ instead of $O(m n)$.
   - Anytime certified primal-dual bounds `L <= p* <= <C, Z_hat> <= U` using exact
     column-max-shifted log-domain evaluation (`1 <= D_j <= m`, zero denominator underflow),
     one-sided column repair `Z_hat in Pi(r, c)`, and running-best certified stopping.
   - Linear-memory barycentric projection guaranteed inside the source convex hull.

3. **Repaired Edge-Integrated High-Order Zernike & Quaternion Moments (`arXiv:2607.11158`)**:
   - Fixes all 7 localized discrepancies identified during formalization:
     (1) no duplicate `sqrt((n+1)/pi)` in completeness/reconstruction;
     (2) exact Jacobi parameter order `(|m|, 0)` (not swapped `(0, |m|)`);
     (3) restores signed triangle area `C_AB = 0.5*(x_A*y_B - y_A*x_B)` in `A_n^m(t)`;
     (4) removes double-counted orientation sign `eps_AB = sign(C_AB)`;
     (5) consistent `sqrt((n+1)/pi)` normalization for discrete pixel moments & QZM;
     (6) algebraic Jacobi recurrence valid on closed disk `r = 1` (`R_n^{|m|}(1) = 1`),
         avoiding Noll's discontinuous Bessel integral at `r = 1`;
     (7) restores `sqrt((n+1)/pi)` prefactor in 1D edge reduction.
   - Exact Clenshaw-Curtis quadrature on closed vector polygon boundaries (zero rasterization!),
     exact rotation-invariant descriptors `I_n^m = |M_n^m|`, and right-sided RGB Quaternion
     Zernike Moments (QZM) over multi-region colored vector scenes.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


# =============================================================================
# PART 1: REPAIRED POINTERLESS LEFT-BALANCED k-d TREE (arXiv:2211.00120)
# =============================================================================


def kd_parent(s: int) -> int:
    """0-based heap parent index of node `s > 0`."""
    if s <= 0:
        raise ValueError("Root node 0 has no parent.")
    return (s - 1) >> 1


def kd_lchild(s: int) -> int:
    """0-based left child index `2*s + 1`."""
    return (s << 1) + 1


def kd_rchild(s: int) -> int:
    """0-based right child index `2*s + 2`."""
    return (s << 1) + 2


def kd_level(s: int) -> int:
    """0-based tree level `floor(log2(s + 1))` of node `s >= 0`."""
    if s < 0:
        raise ValueError("Node index must be non-negative.")
    return (s + 1).bit_length() - 1


def kd_num_levels(n: int) -> int:
    """Number of levels `ceil(log2(n + 1))` in a left-balanced tree of `n` nodes."""
    if n < 0:
        raise ValueError("Tree size n must be non-negative.")
    return n.bit_length()


def kd_full_tree_size(level: int) -> int:
    """`F(l) = 2^l - 1`: number of nodes strictly above level `l`."""
    if level < 0:
        raise ValueError("Level must be non-negative.")
    return (1 << level) - 1


def sort_skip_count(level: int) -> int:
    """Repaired Section 7.1 prefix-skip count for step `l`'s sort (`arXiv:2211.00120`).

    Before step `l`'s sort, only nodes on levels `< l - 1` (indices `[0, F(l-1))`)
    are settled in their final positions; level `l - 1`'s pivots remain at their
    segment pivot positions inside `[F(l-1), N)` until step `l`'s sort places them
    into `[F(l-1), F(l))`.
    """
    if level <= 0:
        return 0
    return kd_full_tree_size(level - 1)


def subtree_size_left_balanced(s: int, n: int) -> int:
    """Constant-time exact subtree cardinality `ss(s, N)` (`arXiv:2211.00120` §4.1).

    Uses the exact identity `fllc(s) = (s + 1) * 2^m - 1` (bitwise `~((~s) << m)`),
    where `m = (L - 1) - level(s)` and `L = numLevels(N)`.
    """
    if s < 0 or s >= n or n <= 0:
        return 0
    L = n.bit_length()
    ls = (s + 1).bit_length() - 1
    m = (L - 1) - ls
    pow2m = 1 << m
    fllc = ((s + 1) << m) - 1
    bottom = n - fllc
    if bottom <= 0:
        bottom = 0
    elif bottom > pow2m:
        bottom = pow2m
    return (pow2m - 1) + bottom


def subtree_size_left_balanced_vec(s: np.ndarray, n: int) -> np.ndarray:
    """Vectorized exact `ss(s, N)` over an integer array of node indices `s`."""
    s_arr = np.asarray(s, dtype=np.int64)
    out = np.zeros_like(s_arr, dtype=np.int64)
    if n <= 0:
        return out
    valid = (s_arr >= 0) & (s_arr < n)
    if not np.any(valid):
        return out
    sv = s_arr[valid]
    L = int(n).bit_length()
    # level(s) = floor(log2(s + 1)) computed exactly via frexp on float64 (exact up to 2^53)
    _, exp = np.frexp((sv + 1).astype(np.float64))
    ls = exp.astype(np.int64) - 1
    m = (L - 1) - ls
    pow2m = np.left_shift(np.int64(1), m)
    fllc = np.left_shift(sv + 1, m) - 1
    bottom = np.clip(n - fllc, 0, pow2m)
    out[valid] = (pow2m - 1) + bottom
    return out


def segment_begin_left_balanced(s: int, level: int, n: int) -> int:
    """Constant-time exact segment start `sb(s, l, N)` (`arXiv:2211.00120` §4.2).

    Equals `F(l) + sum_{i=F(l)}^{s-1} ss(i, N)` for node `s` on level `level`.
    """
    if n <= 0:
        return 0
    L = n.bit_length()
    fl = (1 << level) - 1
    i_rel = s - fl
    if i_rel <= 0:
        return fl
    m = (L - 1) - level
    nls = n - ((1 << (L - 1)) - 1)
    bottom_before = min(i_rel << m, nls)
    return fl + i_rel * ((1 << m) - 1) + bottom_before


def segment_begin_left_balanced_vec(s: np.ndarray, level: int, n: int) -> np.ndarray:
    """Vectorized exact `sb(s, level, N)` for all nodes `s` on `level`."""
    s_arr = np.asarray(s, dtype=np.int64)
    if n <= 0:
        return np.zeros_like(s_arr, dtype=np.int64)
    L = int(n).bit_length()
    fl = (1 << level) - 1
    i_rel = np.maximum(s_arr - fl, 0)
    m = (L - 1) - level
    nls = n - ((1 << (L - 1)) - 1)
    bottom_before = np.minimum(np.left_shift(i_rel, m), nls)
    return fl + i_rel * ((1 << m) - 1) + bottom_before


@dataclass
class LeftBalancedKDTree:
    """Pointerless flat-array left-balanced k-d tree (`arXiv:2211.00120`).

    Stores ONLY flat arrays (`points` and `orig_indices`), ZERO child/parent pointers.
    Node `s` splits along dimension `level(s) % D` (round-robin).
    """

    points: np.ndarray  # (N, D) contiguous float64
    orig_indices: np.ndarray  # (N,) contiguous int32
    n_levels: int
    backend: str = "numpy"

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def dim(self) -> int:
        return int(self.points.shape[1])

    @property
    def memory_bytes(self) -> int:
        return int(self.points.nbytes + self.orig_indices.nbytes)


def is_valid_left_balanced_kdtree(
    points: np.ndarray,
    atol: float = 0.0,
) -> bool:
    """Verify exact round-robin left-balanced k-d tree invariant for every node.

    For every node `s` with split dimension `d = level(s) % D`, every descendant
    `u` in `lChild(s)`'s subtree satisfies `points[u, d] <= points[s, d] + atol`
    and every descendant `v` in `rChild(s)`'s subtree satisfies
    `points[v, d] >= points[s, d] - atol`.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    n, d_tot = pts.shape
    if n <= 1:
        return True
    # Check each node's bounding box bottom-up in O(N * D) exact time!
    mins = pts.copy()
    maxs = pts.copy()
    for s in range(n - 1, -1, -1):
        dim = kd_level(s) % d_tot
        lc = (s << 1) + 1
        rc = lc + 1
        if lc < n:
            if maxs[lc, dim] > pts[s, dim] + atol:
                return False
            mins[s] = np.minimum(mins[s], mins[lc])
            maxs[s] = np.maximum(maxs[s], maxs[lc])
        if rc < n:
            if mins[rc, dim] < pts[s, dim] - atol:
                return False
            mins[s] = np.minimum(mins[s], mins[rc])
            maxs[s] = np.maximum(maxs[s], maxs[rc])
    return True


# -----------------------------------------------------------------------------
# Optional Self-Contained C99/ctypes Pointerless k-d Tree Accelerator
# -----------------------------------------------------------------------------

_C99_LBKD_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

static inline int bit_length_i32(int32_t x) {
    if (x <= 0) return 0;
    return 32 - __builtin_clz((uint32_t)x);
}

static inline int32_t kd_level_i32(int32_t s) {
    return bit_length_i32(s + 1) - 1;
}

static inline int32_t ss_left_balanced(int32_t s, int32_t n, int32_t n_levels) {
    if (s < 0 || s >= n) return 0;
    int32_t ls = kd_level_i32(s);
    int32_t m = (n_levels - 1) - ls;
    int32_t pow2m = 1 << m;
    int64_t fllc = ((int64_t)(s + 1) << m) - 1;
    int64_t bottom = (int64_t)n - fllc;
    if (bottom < 0) bottom = 0;
    else if (bottom > pow2m) bottom = pow2m;
    return (pow2m - 1) + (int32_t)bottom;
}

static inline void swap_i32(int32_t *a, int32_t *b) {
    int32_t t = *a;
    *a = *b;
    *b = t;
}

/* Floyd-Rivest / Introselect-style quickselect on index array `idx[lo..hi]`
   so `idx[k]` is the k-th smallest along `pts[idx * dim + split_dim]`. */
static void quickselect_idx(
    const double *pts,
    int32_t dim,
    int32_t *idx,
    int32_t lo,
    int32_t hi,
    int32_t k,
    int32_t split_dim
) {
    while (hi > lo) {
        int32_t mid = lo + ((hi - lo) >> 1);
        double vlo = pts[(int64_t)idx[lo] * dim + split_dim];
        double vmid = pts[(int64_t)idx[mid] * dim + split_dim];
        double vhi = pts[(int64_t)idx[hi] * dim + split_dim];
        /* Median-of-three pivot into idx[mid] */
        if (vmid < vlo) { swap_i32(&idx[lo], &idx[mid]); double t = vlo; vlo = vmid; vmid = t; }
        if (vhi < vlo)  { swap_i32(&idx[lo], &idx[hi]);  double t = vlo; vlo = vhi;  vhi = t; }
        if (vhi < vmid) { swap_i32(&idx[mid], &idx[hi]); double t = vmid; vmid = vhi; vhi = t; }
        double pivot = vmid;
        swap_i32(&idx[mid], &idx[hi]);

        /* 3-way Dutch National Flag partition handles heavy duplicates in O(N) */
        int32_t lt = lo;
        int32_t i = lo;
        int32_t gt = hi;
        while (i <= gt) {
            double v = pts[(int64_t)idx[i] * dim + split_dim];
            if (v < pivot) {
                swap_i32(&idx[lt], &idx[i]);
                lt++;
                i++;
            } else if (v > pivot) {
                swap_i32(&idx[i], &idx[gt]);
                gt--;
            } else {
                i++;
            }
        }
        if (k < lt) {
            hi = lt - 1;
        } else if (k > gt) {
            lo = gt + 1;
        } else {
            return;
        }
    }
}

typedef struct {
    int32_t node;
    int32_t lo;
    int32_t hi;
    int32_t depth;
} BuildTask;

/* Exact O(N log N) pointerless left-balanced k-d tree construction (Wald Obs 2.1).
   Writes flat heap-ordered `out_pts[N*dim]` and `out_orig_idx[N]`. */
int lbkd_build_partition_nd(
    const double *in_pts,
    int32_t n,
    int32_t dim,
    double *out_pts,
    int32_t *out_orig_idx
) {
    if (n <= 0 || dim <= 0) return 0;
    int32_t *work = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!work) return -1;
    for (int32_t i = 0; i < n; ++i) work[i] = i;

    int32_t n_levels = bit_length_i32(n);
    BuildTask stack[64];
    int top = 0;
    stack[top++] = (BuildTask){0, 0, n - 1, 0};

    while (top > 0) {
        BuildTask t = stack[--top];
        int32_t s = t.node;
        if (t.lo == t.hi) {
            int32_t oid = work[t.lo];
            out_orig_idx[s] = oid;
            memcpy(&out_pts[(int64_t)s * dim], &in_pts[(int64_t)oid * dim], (size_t)dim * sizeof(double));
            continue;
        }
        int32_t lc = (s << 1) + 1;
        int32_t rc = lc + 1;
        int32_t left_sz = ss_left_balanced(lc, n, n_levels);
        int32_t pivot_pos = t.lo + left_sz;
        int32_t split_dim = t.depth % dim;
        quickselect_idx(in_pts, dim, work, t.lo, t.hi, pivot_pos, split_dim);

        int32_t oid = work[pivot_pos];
        out_orig_idx[s] = oid;
        memcpy(&out_pts[(int64_t)s * dim], &in_pts[(int64_t)oid * dim], (size_t)dim * sizeof(double));

        if (rc < n && pivot_pos + 1 <= t.hi) {
            stack[top++] = (BuildTask){rc, pivot_pos + 1, t.hi, t.depth + 1};
        }
        if (lc < n && t.lo <= pivot_pos - 1) {
            stack[top++] = (BuildTask){lc, t.lo, pivot_pos - 1, t.depth + 1};
        }
    }
    free(work);
    return 0;
}

/* Exact Wald stackless pointerless k-NN traversal (ZERO pointers, ZERO traversal stack!).
   Uses only (curr, prev) parent/child state transitions + a fixed k-element max-heap. */
int lbkd_knn_stackless_nd(
    const double *tree_pts,
    const int32_t *tree_orig_idx,
    int32_t n,
    int32_t dim,
    const double *queries,
    int32_t n_queries,
    int32_t k,
    double *out_dists,
    int32_t *out_indices
) {
    if (n <= 0 || n_queries <= 0 || k <= 0 || dim <= 0) return 0;
    if (k > n) k = n;

    double *heap_d2 = (double *)malloc((size_t)k * sizeof(double));
    int32_t *heap_id = (int32_t *)malloc((size_t)k * sizeof(int32_t));
    if (!heap_d2 || !heap_id) {
        free(heap_d2);
        free(heap_id);
        return -1;
    }

    for (int32_t qi = 0; qi < n_queries; ++qi) {
        const double *q = &queries[(int64_t)qi * dim];
        int32_t heap_sz = 0;
        double worst_d2 = DBL_MAX;

        /* Stackless state machine: curr = current node, prev = previously visited node */
        int32_t curr = 0;
        int32_t prev = -1;
        int32_t depth = 0;

        while (curr >= 0) {
            int32_t parent = (curr == 0) ? -1 : ((curr - 1) >> 1);
            int32_t split_dim = depth % dim;
            const double *p = &tree_pts[(int64_t)curr * dim];

            if (prev == parent) {
                /* Entering `curr` from its parent: evaluate distance to `curr` */
                double d2 = 0.0;
                if (dim == 2) {
                    double dx = p[0] - q[0];
                    double dy = p[1] - q[1];
                    d2 = dx * dx + dy * dy;
                } else {
                    for (int32_t d = 0; d < dim; ++d) {
                        double diff = p[d] - q[d];
                        d2 += diff * diff;
                    }
                }

                if (heap_sz < k) {
                    /* Push into max-heap */
                    int32_t idx = heap_sz++;
                    heap_d2[idx] = d2;
                    heap_id[idx] = tree_orig_idx[curr];
                    while (idx > 0) {
                        int32_t par = (idx - 1) >> 1;
                        if (heap_d2[par] < heap_d2[idx]) {
                            double td = heap_d2[par]; heap_d2[par] = heap_d2[idx]; heap_d2[idx] = td;
                            int32_t ti = heap_id[par]; heap_id[par] = heap_id[idx]; heap_id[idx] = ti;
                            idx = par;
                        } else {
                            break;
                        }
                    }
                    if (heap_sz == k) worst_d2 = heap_d2[0];
                } else if (d2 < worst_d2) {
                    /* Replace root of max-heap and sift down */
                    heap_d2[0] = d2;
                    heap_id[0] = tree_orig_idx[curr];
                    int32_t idx = 0;
                    for (;;) {
                        int32_t l = (idx << 1) + 1;
                        int32_t r = l + 1;
                        int32_t best = idx;
                        if (l < k && heap_d2[l] > heap_d2[best]) best = l;
                        if (r < k && heap_d2[r] > heap_d2[best]) best = r;
                        if (best == idx) break;
                        double td = heap_d2[idx]; heap_d2[idx] = heap_d2[best]; heap_d2[best] = td;
                        int32_t ti = heap_id[idx]; heap_id[idx] = heap_id[best]; heap_id[best] = ti;
                        idx = best;
                    }
                    worst_d2 = heap_d2[0];
                }
            }

            int32_t lc = (curr << 1) + 1;
            int32_t rc = lc + 1;
            int has_l = (lc < n);
            int has_r = (rc < n);
            double delta = q[split_dim] - p[split_dim];
            int32_t near_c = (delta <= 0.0) ? lc : rc;
            int32_t far_c  = (delta <= 0.0) ? rc : lc;
            int has_near = (delta <= 0.0) ? has_l : has_r;
            int has_far  = (delta <= 0.0) ? has_r : has_l;

            if (prev == parent) {
                /* First visit: descend near child if present, else far if within radius, else ascend */
                if (has_near) {
                    prev = curr;
                    curr = near_c;
                    depth++;
                } else if (has_far && (heap_sz < k || delta * delta <= worst_d2)) {
                    prev = curr;
                    curr = far_c;
                    depth++;
                } else {
                    prev = curr;
                    curr = parent;
                    depth--;
                }
            } else if (prev == near_c) {
                /* Returned from near child: check far child if within current radius */
                if (has_far && (heap_sz < k || delta * delta <= worst_d2)) {
                    prev = curr;
                    curr = far_c;
                    depth++;
                } else {
                    prev = curr;
                    curr = parent;
                    depth--;
                }
            } else {
                /* Returned from far child: ascend to parent */
                prev = curr;
                curr = parent;
                depth--;
            }
        }

        /* Heapsort extract into ascending order */
        for (int32_t end = heap_sz - 1; end > 0; --end) {
            double td = heap_d2[0]; heap_d2[0] = heap_d2[end]; heap_d2[end] = td;
            int32_t ti = heap_id[0]; heap_id[0] = heap_id[end]; heap_id[end] = ti;
            int32_t idx = 0;
            for (;;) {
                int32_t l = (idx << 1) + 1;
                int32_t r = l + 1;
                int32_t best = idx;
                if (l < end && heap_d2[l] > heap_d2[best]) best = l;
                if (r < end && heap_d2[r] > heap_d2[best]) best = r;
                if (best == idx) break;
                double dtmp = heap_d2[idx]; heap_d2[idx] = heap_d2[best]; heap_d2[best] = dtmp;
                int32_t itmp = heap_id[idx]; heap_id[idx] = heap_id[best]; heap_id[best] = itmp;
                idx = best;
            }
        }

        double *od = &out_dists[(int64_t)qi * k];
        int32_t *oi = &out_indices[(int64_t)qi * k];
        for (int32_t j = 0; j < heap_sz; ++j) {
            od[j] = sqrt(heap_d2[j]);
            oi[j] = heap_id[j];
        }
    }

    free(heap_d2);
    free(heap_id);
    return 0;
}
"""

_C99_LIB_CACHE: Optional[ctypes.CDLL] = None
_C99_TRIED: bool = False


def get_c99_lbkd_lib() -> Optional[ctypes.CDLL]:
    """Lazily compile and load the optional C99 pointerless k-d tree accelerator."""
    global _C99_LIB_CACHE, _C99_TRIED
    if _C99_TRIED:
        return _C99_LIB_CACHE
    _C99_TRIED = True
    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if cc is None:
        return None
    digest = hashlib.sha256(_C99_LBKD_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "geovec_lbkd_c99_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libgeovec_lbkd_{digest}.so"
    c_path = cache_dir / f"geovec_lbkd_{digest}.c"
    if not so_path.is_file():
        tmp_so = cache_dir / f"libgeovec_lbkd_{digest}_{os.getpid()}.so"
        c_path.write_text(_C99_LBKD_SOURCE, encoding="utf-8")
        res = subprocess.run(
            [cc, "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(tmp_so)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            # Retry without -march=native for maximum portability
            res = subprocess.run(
                [cc, "-O3", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(tmp_so)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                return None
        os.replace(tmp_so, so_path)
    try:
        lib = ctypes.CDLL(str(so_path))
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        lib.lbkd_build_partition_nd.argtypes = [
            c_dbl_p, ctypes.c_int32, ctypes.c_int32, c_dbl_p, c_i32_p
        ]
        lib.lbkd_build_partition_nd.restype = ctypes.c_int
        lib.lbkd_knn_stackless_nd.argtypes = [
            c_dbl_p, c_i32_p, ctypes.c_int32, ctypes.c_int32,
            c_dbl_p, ctypes.c_int32, ctypes.c_int32, c_dbl_p, c_i32_p,
        ]
        lib.lbkd_knn_stackless_nd.restype = ctypes.c_int
        _C99_LIB_CACHE = lib
    except OSError:
        _C99_LIB_CACHE = None
    return _C99_LIB_CACHE


def build_left_balanced_kdtree(
    points: np.ndarray,
    method: str = "auto",
    skip_buggy_fl: bool = False,
    use_c_accel: bool = True,
) -> LeftBalancedKDTree:
    """Build a pointerless left-balanced k-d tree (`arXiv:2211.00120`).

    Parameters
    ----------
    points : array-like of shape `(N, D)` (or `(N,)` for 1D).
    method : {"auto", "wald_tag_sort", "exact_partition"}
        - `"wald_tag_sort"`: Exact Wald parallel tag-sort algorithm (`O(N log^2 N)`
          serial work, `O(N)` tag storage) implementing the repaired Section 7.1
          prefix-skipping bound `sort_skip_count(l)` (`F(l-1)` for `l >= 1`).
        - `"exact_partition"`: Exact `O(N log N)` CPU builder using Wald Observation 2.1
          (`pivot = ss(lChild(s), N)`), using the optional C99 accelerator if enabled.
        - `"auto"`: Uses `"exact_partition"` unless `skip_buggy_fl=True` is requested.
    skip_buggy_fl : bool
        Diagnostic reproducer for the `arXiv:2211.00120` §7.1 bug! When `True`
        (forces `"wald_tag_sort"`), omits sorting on `[0, F(l))` instead of
        `[0, F(l-1))`, reproducing the exact `[10, 5] -> [5, 10]` corruption.
    use_c_accel : bool
        If True and `method != "wald_tag_sort"`, uses the optional C99/ctypes
        accelerator when `gcc` is available.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = np.ascontiguousarray(pts[:, None], dtype=np.float64)
    n, dim = pts.shape
    n_levels = kd_num_levels(n)
    if n == 0:
        return LeftBalancedKDTree(
            points=np.empty((0, dim), dtype=np.float64),
            orig_indices=np.empty((0,), dtype=np.int32),
            n_levels=0,
            backend="empty",
        )
    if n == 1:
        return LeftBalancedKDTree(
            points=pts.copy(),
            orig_indices=np.zeros((1,), dtype=np.int32),
            n_levels=1,
            backend="trivial",
        )

    if skip_buggy_fl:
        method = "wald_tag_sort"
    elif method == "auto":
        method = "exact_partition"

    if method == "wald_tag_sort":
        arr = pts.copy()
        orig = np.arange(n, dtype=np.int32)
        tags = np.zeros(n, dtype=np.int64)
        for level in range(n_levels):
            split_dim = level % dim
            skip = kd_full_tree_size(level) if skip_buggy_fl else sort_skip_count(level)
            if skip < n:
                # Lexicographic sort of [skip, n) by primary=tags, secondary=coord[:, split_dim]
                order = np.lexsort((arr[skip:, split_dim], tags[skip:]))
                arr[skip:] = arr[skip:][order]
                orig[skip:] = orig[skip:][order]
                tags[skip:] = tags[skip:][order]

            # §7.1 optimization (`parallelKDTreeBuildOpt`): lowest level needs no tag update
            if level + 1 < n_levels:
                fl = kd_full_tree_size(level)
                if fl < n:
                    idx = np.arange(fl, n, dtype=np.int64)
                    s_tags = tags[fl:]
                    sb = segment_begin_left_balanced_vec(s_tags, level, n)
                    left_sz = subtree_size_left_balanced_vec((s_tags << 1) + 1, n)
                    pivots = sb + left_sz
                    new_tags = s_tags.copy()
                    left_mask = idx < pivots
                    right_mask = idx > pivots
                    new_tags[left_mask] = (s_tags[left_mask] << 1) + 1
                    new_tags[right_mask] = (s_tags[right_mask] << 1) + 2
                    tags[fl:] = new_tags

        return LeftBalancedKDTree(
            points=np.ascontiguousarray(arr, dtype=np.float64),
            orig_indices=np.ascontiguousarray(orig, dtype=np.int32),
            n_levels=n_levels,
            backend="wald_tag_sort_buggy_Fl" if skip_buggy_fl else "wald_tag_sort_repaired",
        )

    if method == "exact_partition":
        if use_c_accel:
            lib = get_c99_lbkd_lib()
            if lib is not None:
                out_pts = np.empty((n, dim), dtype=np.float64)
                out_orig = np.empty((n,), dtype=np.int32)
                rc = lib.lbkd_build_partition_nd(
                    pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.c_int32(n),
                    ctypes.c_int32(dim),
                    out_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_orig.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                if rc == 0:
                    return LeftBalancedKDTree(
                        points=out_pts,
                        orig_indices=out_orig,
                        n_levels=n_levels,
                        backend="c99_exact_partition",
                    )

        # Pure NumPy O(N log N) exact partition fallback
        work = np.arange(n, dtype=np.int32)
        out_pts = np.empty((n, dim), dtype=np.float64)
        out_orig = np.empty((n,), dtype=np.int32)
        stack: List[Tuple[int, int, int, int]] = [(0, 0, n - 1, 0)]
        while stack:
            s, lo, hi, depth = stack.pop()
            if lo == hi:
                oid = int(work[lo])
                out_orig[s] = oid
                out_pts[s] = pts[oid]
                continue
            lc = (s << 1) + 1
            rc = lc + 1
            left_sz = subtree_size_left_balanced(lc, n)
            split_dim = depth % dim
            sub_idx = work[lo : hi + 1]
            part = np.argpartition(pts[sub_idx, split_dim], left_sz)
            work[lo : hi + 1] = sub_idx[part]
            pivot_pos = lo + left_sz
            oid = int(work[pivot_pos])
            out_orig[s] = oid
            out_pts[s] = pts[oid]
            if rc < n and pivot_pos + 1 <= hi:
                stack.append((rc, pivot_pos + 1, hi, depth + 1))
            if lc < n and lo <= pivot_pos - 1:
                stack.append((lc, lo, pivot_pos - 1, depth + 1))

        return LeftBalancedKDTree(
            points=out_pts,
            orig_indices=out_orig,
            n_levels=n_levels,
            backend="numpy_exact_partition",
        )

    raise ValueError(f"Unknown method={method!r}; choose 'auto', 'wald_tag_sort', or 'exact_partition'.")


def knn_query_left_balanced(
    tree: LeftBalancedKDTree,
    queries: np.ndarray,
    k: int = 1,
    use_c_accel: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact stackless pointerless k-NN query on a `LeftBalancedKDTree`.

    Traverses the flat heap-ordered array with ZERO child pointers and ZERO
    explicit recursion/traversal stack (tracking only `(curr, prev)` indices).

    Returns `(distances, indices)` of shape `(M, k)` (or `(M,)` if `k == 1` is not squeezed —
    always returns 2D `(M, k)` for clean API consistency).
    """
    q_arr = np.ascontiguousarray(queries, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = np.ascontiguousarray(q_arr[None, :], dtype=np.float64)
    m, dim = q_arr.shape
    n = tree.n_points
    if dim != tree.dim:
        raise ValueError(f"Query dim {dim} != tree dim {tree.dim}.")
    if k <= 0 or k > n:
        raise ValueError(f"k={k} must satisfy 1 <= k <= N={n}.")

    if use_c_accel:
        lib = get_c99_lbkd_lib()
        if lib is not None:
            out_d = np.empty((m, k), dtype=np.float64)
            out_i = np.empty((m, k), dtype=np.int32)
            rc = lib.lbkd_knn_stackless_nd(
                tree.points.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                tree.orig_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int32(n),
                ctypes.c_int32(dim),
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(m),
                ctypes.c_int32(k),
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            if rc == 0:
                return out_d, out_i

    # Pure-Python exact stackless pointerless traversal fallback
    import heapq

    pts = tree.points
    orig = tree.orig_indices
    out_d = np.empty((m, k), dtype=np.float64)
    out_i = np.empty((m, k), dtype=np.int32)

    for qi in range(m):
        q = q_arr[qi]
        heap: List[Tuple[float, int]] = []  # max-heap storing (-d2, orig_idx)
        worst_d2 = float("inf")
        curr = 0
        prev = -1
        depth = 0
        while curr >= 0:
            parent = -1 if curr == 0 else ((curr - 1) >> 1)
            sdim = depth % dim
            p = pts[curr]
            if prev == parent:
                diff = p - q
                d2 = float(np.dot(diff, diff))
                if len(heap) < k:
                    heapq.heappush(heap, (-d2, int(orig[curr])))
                    if len(heap) == k:
                        worst_d2 = -heap[0][0]
                elif d2 < worst_d2:
                    heapq.heapreplace(heap, (-d2, int(orig[curr])))
                    worst_d2 = -heap[0][0]

            lc = (curr << 1) + 1
            rc = lc + 1
            delta = float(q[sdim] - p[sdim])
            if delta <= 0.0:
                near_c, far_c = lc, rc
            else:
                near_c, far_c = rc, lc

            if prev == parent:
                if near_c < n:
                    prev, curr, depth = curr, near_c, depth + 1
                elif far_c < n and (len(heap) < k or delta * delta <= worst_d2):
                    prev, curr, depth = curr, far_c, depth + 1
                else:
                    prev, curr, depth = curr, parent, depth - 1
            elif prev == near_c:
                if far_c < n and (len(heap) < k or delta * delta <= worst_d2):
                    prev, curr, depth = curr, far_c, depth + 1
                else:
                    prev, curr, depth = curr, parent, depth - 1
            else:
                prev, curr, depth = curr, parent, depth - 1

        pairs = sorted((-neg_d2, idx) for neg_d2, idx in heap)
        for j, (d2, idx) in enumerate(pairs):
            out_d[qi, j] = math.sqrt(max(d2, 0.0))
            out_i[qi, j] = idx
    return out_d, out_i


# =============================================================================
# PART 2: LINEAR-MEMORY O(N) ANNEALED SINKHORN / DUAL O-BDRS (arXiv:2609.33814)
# =============================================================================


@dataclass
class PrimalDualCertificate:
    """Anytime certified primal-dual bounds `L <= p* <= repaired_cost <= U`."""

    lower_bound: float
    repaired_primal_cost: float
    upper_bound: float
    duality_gap: float
    raw_primal_cost: float
    l1_row_error: float
    min_col_denom: float
    max_col_denom: float


@dataclass
class DualOBDRSResult:
    """Result of linear-memory Dual O-BDRS / Annealed Sinkhorn with Momentum."""

    alpha: np.ndarray  # (m,) log row scaling at best/final column-feasible iterate
    beta: np.ndarray  # (n,) log col scaling at best/final column-feasible iterate
    gamma: float  # effective inverse temperature at certified iterate
    cost_scale: float  # normalization factor applied internally to C (bounds returned in original scale)
    best_lower_bound: float
    best_upper_bound: float
    best_repaired_cost: float
    duality_gap: float
    n_iters: int
    converged: bool
    certificate: PrimalDualCertificate
    history: List[Tuple[int, float, float, float]]  # (iter, L_best, U_best, gap)


def _tiled_sqdist_block(
    X_b: np.ndarray,
    x2_b: np.ndarray,
    Y_b: np.ndarray,
    y2_b: np.ndarray,
    inv_scale: float,
) -> np.ndarray:
    """Compute scaled squared Euclidean cost tile `(B_x, B_y)` via BLAS GEMM."""
    C_b = x2_b[:, None] + y2_b[None, :] - 2.0 * (X_b @ Y_b.T)
    np.maximum(C_b, 0.0, out=C_b)
    if inv_scale != 1.0:
        C_b *= inv_scale
    return C_b


def _estimate_cost_scale_tiled(
    X: np.ndarray,
    Y: np.ndarray,
    tile_size: int = 256,
) -> float:
    """Exact max squared Euclidean cost `C_max` in $O(m + n + B^2)$ memory."""
    x2 = np.sum(X * X, axis=1)
    y2 = np.sum(Y * Y, axis=1)
    m, n = X.shape[0], Y.shape[0]
    c_max = 0.0
    for i0 in range(0, m, tile_size):
        i1 = min(i0 + tile_size, m)
        X_b, x2_b = X[i0:i1], x2[i0:i1]
        for j0 in range(0, n, tile_size):
            j1 = min(j0 + tile_size, n)
            C_b = _tiled_sqdist_block(X_b, x2_b, Y[j0:j1], y2[j0:j1], 1.0)
            bm = float(np.max(C_b))
            if bm > c_max:
                c_max = bm
    return max(c_max, 1e-12)


def tiled_cost_lse_cols(
    X: np.ndarray,
    x2: np.ndarray,
    Y: np.ndarray,
    y2: np.ndarray,
    alpha: np.ndarray,
    gamma: float,
    inv_scale: float = 1.0,
    tile_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `LSE_i(alpha_i - gamma * C_ij)` and column maxima `M_j` in O(m+n+B^2) RAM.

    Returns `(lse_cols, col_max)` of shape `(n,)`.
    """
    m, n = X.shape[0], Y.shape[0]
    col_max = np.full(n, -np.inf, dtype=np.float64)
    col_sum = np.zeros(n, dtype=np.float64)
    for j0 in range(0, n, tile_size):
        j1 = min(j0 + tile_size, n)
        Y_b, y2_b = Y[j0:j1], y2[j0:j1]
        m_j = np.full(j1 - j0, -np.inf, dtype=np.float64)
        s_j = np.zeros(j1 - j0, dtype=np.float64)
        for i0 in range(0, m, tile_size):
            i1 = min(i0 + tile_size, m)
            C_b = _tiled_sqdist_block(X[i0:i1], x2[i0:i1], Y_b, y2_b, inv_scale)
            logits = alpha[i0:i1, None] - gamma * C_b
            bmax = np.max(logits, axis=0)
            new_m = np.maximum(m_j, bmax)
            s_j = s_j * np.exp(m_j - new_m) + np.sum(np.exp(logits - new_m[None, :]), axis=0)
            m_j = new_m
        col_max[j0:j1] = m_j
        col_sum[j0:j1] = s_j
    return col_max + np.log(col_sum), col_max


def tiled_cost_lse_rows(
    X: np.ndarray,
    x2: np.ndarray,
    Y: np.ndarray,
    y2: np.ndarray,
    beta: np.ndarray,
    gamma: float,
    inv_scale: float = 1.0,
    tile_size: int = 256,
) -> np.ndarray:
    """Compute `LSE_j(beta_j - gamma * C_ij)` in O(m+n+B^2) RAM."""
    m, n = X.shape[0], Y.shape[0]
    out = np.empty(m, dtype=np.float64)
    for i0 in range(0, m, tile_size):
        i1 = min(i0 + tile_size, m)
        X_b, x2_b = X[i0:i1], x2[i0:i1]
        m_i = np.full(i1 - i0, -np.inf, dtype=np.float64)
        s_i = np.zeros(i1 - i0, dtype=np.float64)
        for j0 in range(0, n, tile_size):
            j1 = min(j0 + tile_size, n)
            C_b = _tiled_sqdist_block(X_b, x2_b, Y[j0:j1], y2[j0:j1], inv_scale)
            logits = beta[None, j0:j1] - gamma * C_b
            bmax = np.max(logits, axis=1)
            new_m = np.maximum(m_i, bmax)
            s_i = s_i * np.exp(m_i - new_m) + np.sum(np.exp(logits - new_m[:, None]), axis=1)
            m_i = new_m
        out[i0:i1] = m_i + np.log(s_i)
    return out


def compute_primal_dual_certificate_tiled(
    X: np.ndarray,
    x2: np.ndarray,
    Y: np.ndarray,
    y2: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    alpha: np.ndarray,
    gamma: float,
    cost_scale: float = 1.0,
    tile_size: int = 256,
) -> PrimalDualCertificate:
    """Compute exact anytime primal-dual certificate in O(m + n + B^2) memory (`arXiv:2609.33814` §3.4).

    Guarantees `lower_bound <= p* <= repaired_primal_cost <= upper_bound` in original
    unscaled cost units, with exact column-max-shifted stabilized denominators `1 <= D_j <= m`.
    """
    m, n = X.shape[0], Y.shape[0]
    inv_scale = 1.0 / cost_scale
    if gamma <= 0.0:
        raise ValueError("gamma must be strictly positive for primal-dual certification.")

    # Pass 1: column maxima M_j, Kantorovich dual g_j = min_i (C_ij - f0_i), and C_max
    f0 = alpha / gamma  # scaled units
    col_max = np.full(n, -np.inf, dtype=np.float64)
    g_dual = np.full(n, np.inf, dtype=np.float64)
    c_max_scaled = 0.0
    for j0 in range(0, n, tile_size):
        j1 = min(j0 + tile_size, n)
        Y_b, y2_b = Y[j0:j1], y2[j0:j1]
        m_j = np.full(j1 - j0, -np.inf, dtype=np.float64)
        g_j = np.full(j1 - j0, np.inf, dtype=np.float64)
        for i0 in range(0, m, tile_size):
            i1 = min(i0 + tile_size, m)
            C_b = _tiled_sqdist_block(X[i0:i1], x2[i0:i1], Y_b, y2_b, inv_scale)
            bm = float(np.max(C_b))
            if bm > c_max_scaled:
                c_max_scaled = bm
            logits = alpha[i0:i1, None] - gamma * C_b
            m_j = np.maximum(m_j, np.max(logits, axis=0))
            g_j = np.minimum(g_j, np.min(C_b - f0[i0:i1, None], axis=0))
        col_max[j0:j1] = m_j
        g_dual[j0:j1] = g_j

    # Pass 2: stabilized column denominators 1 <= D_j <= m, column mean costs, row sums s_i,
    # and tightened c-transform dual f_i = min_j (C_ij - g_j) >= f0_i (still exact dual feasible!)
    col_denom = np.zeros(n, dtype=np.float64)
    col_num_cost = np.zeros(n, dtype=np.float64)
    f_dual = np.full(m, np.inf, dtype=np.float64)
    for j0 in range(0, n, tile_size):
        j1 = min(j0 + tile_size, n)
        Y_b, y2_b = Y[j0:j1], y2[j0:j1]
        m_j = col_max[j0:j1]
        g_j = g_dual[j0:j1]
        d_j = np.zeros(j1 - j0, dtype=np.float64)
        nc_j = np.zeros(j1 - j0, dtype=np.float64)
        for i0 in range(0, m, tile_size):
            i1 = min(i0 + tile_size, m)
            C_b = _tiled_sqdist_block(X[i0:i1], x2[i0:i1], Y_b, y2_b, inv_scale)
            f_dual[i0:i1] = np.minimum(f_dual[i0:i1], np.min(C_b - g_j[None, :], axis=1))
            w_b = np.exp((alpha[i0:i1, None] - gamma * C_b) - m_j[None, :])
            d_j += np.sum(w_b, axis=0)
            nc_j += np.sum(w_b * C_b, axis=0)
        col_denom[j0:j1] = d_j
        col_num_cost[j0:j1] = nc_j

    # Dual lower bound L = <f_dual, r> + <g_dual, c> <= p* (unconditionally feasible!)
    lower_scaled = float(np.dot(f_dual, r) + np.dot(g_dual, c))
    raw_primal_scaled = float(np.dot(c, col_num_cost / col_denom))

    # Pass 3: exact row sums s_i of column-feasible plan Z
    row_sums = np.zeros(m, dtype=np.float64)
    c_over_d = c / col_denom
    for i0 in range(0, m, tile_size):
        i1 = min(i0 + tile_size, m)
        X_b, x2_b = X[i0:i1], x2[i0:i1]
        a_b = alpha[i0:i1]
        s_b = np.zeros(i1 - i0, dtype=np.float64)
        for j0 in range(0, n, tile_size):
            j1 = min(j0 + tile_size, n)
            C_b = _tiled_sqdist_block(X_b, x2_b, Y[j0:j1], y2[j0:j1], inv_scale)
            w_b = np.exp((a_b[:, None] - gamma * C_b) - col_max[None, j0:j1])
            s_b += w_b @ c_over_d[j0:j1]
        row_sums[i0:i1] = s_b

    # Exact one-sided column repair Z_hat = diag(rho) Z + (1/Delta) e_r e_c^T in Pi(r, c)
    rho = np.ones(m, dtype=np.float64)
    over = row_sums > r
    rho[over] = r[over] / row_sums[over]
    e_r = np.maximum(r - rho * row_sums, 0.0)
    delta = float(np.sum(e_r))
    l1_err = float(np.sum(np.abs(row_sums - r)))

    # Analytic upper bound U = <C, Z> + C_max * delta >= <C, Z_hat> >= p*
    upper_scaled = raw_primal_scaled + c_max_scaled * delta

    # Exact repaired plan cost <C, Z_hat> also in O(m+n+B^2) memory
    if delta > 1e-15:
        e_c = np.zeros(n, dtype=np.float64)
        scaled_cost_zprime = 0.0
        for j0 in range(0, n, tile_size):
            j1 = min(j0 + tile_size, n)
            Y_b, y2_b = Y[j0:j1], y2[j0:j1]
            m_j = col_max[j0:j1]
            cod_j = c_over_d[j0:j1]
            c_prime_j = np.zeros(j1 - j0, dtype=np.float64)
            for i0 in range(0, m, tile_size):
                i1 = min(i0 + tile_size, m)
                C_b = _tiled_sqdist_block(X[i0:i1], x2[i0:i1], Y_b, y2_b, inv_scale)
                z_b = np.exp((alpha[i0:i1, None] - gamma * C_b) - m_j[None, :]) * cod_j[None, :]
                z_p = z_b * rho[i0:i1, None]
                c_prime_j += np.sum(z_p, axis=0)
                scaled_cost_zprime += float(np.sum(z_p * C_b))
            e_c[j0:j1] = np.maximum(c[j0:j1] - c_prime_j, 0.0)
        # <C, e_r e_c^T / delta> in O(m+n) via algebraic expansion of squared Euclidean!
        sum_er = float(np.sum(e_r))
        sum_ec = float(np.sum(e_c))
        rank1_cost = (
            float(np.dot(e_r, x2)) * sum_ec
            + sum_er * float(np.dot(e_c, y2))
            - 2.0 * float(np.dot(e_r @ X, e_c @ Y))
        ) * inv_scale
        repaired_scaled = scaled_cost_zprime + max(rank1_cost, 0.0) / delta
    else:
        repaired_scaled = raw_primal_scaled

    lower = lower_scaled * cost_scale
    repaired = repaired_scaled * cost_scale
    upper = max(upper_scaled * cost_scale, repaired)
    gap = max(upper - lower, 0.0)
    return PrimalDualCertificate(
        lower_bound=lower,
        repaired_primal_cost=repaired,
        upper_bound=upper,
        duality_gap=gap,
        raw_primal_cost=raw_primal_scaled * cost_scale,
        l1_row_error=l1_err,
        min_col_denom=float(np.min(col_denom)),
        max_col_denom=float(np.max(col_denom)),
    )


def dual_obdrs_ot(
    X: np.ndarray,
    Y: np.ndarray,
    r: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    eta: float = 0.1,
    lam: float = 1.4,
    max_iter: int = 80,
    tol: float = 1e-3,
    tile_size: int = 256,
    cert_every: int = 10,
    normalize_cost: bool = True,
) -> DualOBDRSResult:
    """Linear-memory $O(N)$ Dual O-BDRS / Annealed Sinkhorn with Momentum (`arXiv:2609.33814`).

    - At `lam = 1.0`, recovers exact Dual BDRS (Annealed Sinkhorn with Momentum,
      unit inertial extrapolation in log column scalings).
    - For `lam in [1.0, 2.0)`, applies overrelaxed Bregman Douglas-Rachford
      splitting with effective inverse temperature `gamma_k = lam * k / eta`
      and row/column geometric overrelaxation.
    - Materializes ONLY `(tile_size, tile_size)` blocks (never the full `m x n`
      cost matrix!), achieving $O(m + n + B^2)$ memory.
    - Evaluates the exact anytime primal-dual certificate `L <= p* <= U` every
      `cert_every` iterations and stops early once `best_upper - best_lower <= tol * cost_scale`.
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    Y_arr = np.ascontiguousarray(Y, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    m, n = X_arr.shape[0], Y_arr.shape[0]
    if not (1.0 <= lam < 2.0):
        raise ValueError(f"Relaxation parameter lam={lam} must satisfy 1.0 <= lam < 2.0.")
    if eta <= 0.0:
        raise ValueError("Step size eta must be > 0.")

    if r is None:
        r_arr = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        r_arr = np.asarray(r, dtype=np.float64)
        r_arr = r_arr / np.sum(r_arr)
    if c is None:
        c_arr = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        c_arr = np.asarray(c, dtype=np.float64)
        c_arr = c_arr / np.sum(c_arr)

    log_r = np.log(np.maximum(r_arr, 1e-300))
    log_c = np.log(np.maximum(c_arr, 1e-300))

    x2 = np.sum(X_arr * X_arr, axis=1)
    y2 = np.sum(Y_arr * Y_arr, axis=1)
    cost_scale = _estimate_cost_scale_tiled(X_arr, Y_arr, tile_size) if normalize_cost else 1.0
    inv_scale = 1.0 / cost_scale

    # Initialize shadow dual variables (log_alpha, log_beta) at product plan r c^T
    alpha = log_r.copy()
    beta = log_c.copy()
    gamma = 0.0

    best_lower = -np.inf
    best_upper = np.inf
    best_repaired = np.inf
    best_alpha = alpha.copy()
    best_beta = beta.copy()
    best_gamma = 1.0 / eta
    last_cert: Optional[PrimalDualCertificate] = None
    history: List[Tuple[int, float, float, float]] = []
    converged = False
    n_done = 0

    for k in range(max_iter):
        n_done = k + 1
        # Step 1: Exact column projection Y^k (exact col sum = c) at inverse temp gamma
        if k == 0:
            beta_hat = log_c.copy()
        else:
            lse_c, _ = tiled_cost_lse_cols(X_arr, x2, Y_arr, y2, alpha, gamma, inv_scale, tile_size)
            beta_hat = log_c - lse_c

        # Step 2: Reflected / inertial extrapolated log column scaling
        beta_tilde = 2.0 * beta_hat - beta

        # Step 3: Exact row projection at inverse temp gamma + 1/eta
        gamma_row = gamma + 1.0 / eta
        lse_r = tiled_cost_lse_rows(X_arr, x2, Y_arr, y2, beta_tilde, gamma_row, inv_scale, tile_size)
        alpha_hat = log_r - lse_r

        # Step 4: Overrelaxed shadow update (exact Dual BDRS when lam = 1.0)
        alpha = (1.0 - lam) * alpha + lam * alpha_hat
        beta = (1.0 - lam) * beta + lam * beta_hat
        gamma = gamma + lam / eta

        # Recenter additive gauge freedom (alpha += const, beta -= const) for numerical stability
        shift = float(np.mean(alpha))
        alpha -= shift
        beta += shift

        # Anytime Primal-Dual Certification on column-feasible iterate at current gamma
        if (n_done % cert_every == 0) or (n_done == max_iter):
            cert = compute_primal_dual_certificate_tiled(
                X_arr, x2, Y_arr, y2, r_arr, c_arr, alpha, gamma, cost_scale, tile_size
            )
            last_cert = cert
            if cert.lower_bound > best_lower:
                best_lower = cert.lower_bound
            if cert.upper_bound < best_upper:
                best_upper = cert.upper_bound
                best_repaired = cert.repaired_primal_cost
                lse_c_best, _ = tiled_cost_lse_cols(
                    X_arr, x2, Y_arr, y2, alpha, gamma, inv_scale, tile_size
                )
                best_alpha = alpha.copy()
                best_beta = log_c - lse_c_best
                best_gamma = gamma
            gap = max(best_upper - best_lower, 0.0)
            history.append((n_done, best_lower, best_upper, gap))
            if gap <= tol * cost_scale:
                converged = True
                break

    assert last_cert is not None
    return DualOBDRSResult(
        alpha=best_alpha,
        beta=best_beta,
        gamma=best_gamma,
        cost_scale=cost_scale,
        best_lower_bound=best_lower,
        best_upper_bound=best_upper,
        best_repaired_cost=best_repaired,
        duality_gap=max(best_upper - best_lower, 0.0),
        n_iters=n_done,
        converged=converged,
        certificate=last_cert,
        history=history,
    )


def barycentric_projection_tiled(
    X: np.ndarray,
    Y: np.ndarray,
    alpha: np.ndarray,
    gamma: float,
    cost_scale: float = 1.0,
    tile_size: int = 256,
) -> np.ndarray:
    """Linear-memory $O(m + n)$ barycentric projection mapping target points `Y` into `conv(X)`.

    Computes `X_hat[j] = sum_i w_{ij} X[i]` where `w_{ij} = exp(alpha_i - gamma*C_ij - M_j) / D_j`
    is a column-stochastic convex combination (`sum_i w_{ij} = 1, w_{ij} >= 0`),
    guaranteeing `X_hat[j] in conv(X)` (`barycentricProjection_mem_of_convex`).
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    Y_arr = np.ascontiguousarray(Y, dtype=np.float64)
    m, d = X_arr.shape
    n = Y_arr.shape[0]
    x2 = np.sum(X_arr * X_arr, axis=1)
    y2 = np.sum(Y_arr * Y_arr, axis=1)
    inv_scale = 1.0 / cost_scale

    out = np.zeros((n, d), dtype=np.float64)
    for j0 in range(0, n, tile_size):
        j1 = min(j0 + tile_size, n)
        Y_b, y2_b = Y_arr[j0:j1], y2[j0:j1]
        # Pass A: exact column max for overflow/underflow-free weights
        m_j = np.full(j1 - j0, -np.inf, dtype=np.float64)
        for i0 in range(0, m, tile_size):
            i1 = min(i0 + tile_size, m)
            C_b = _tiled_sqdist_block(X_arr[i0:i1], x2[i0:i1], Y_b, y2_b, inv_scale)
            m_j = np.maximum(m_j, np.max(alpha[i0:i1, None] - gamma * C_b, axis=0))
        # Pass B: accumulate numerator and denominator 1 <= D_j <= m
        denom = np.zeros(j1 - j0, dtype=np.float64)
        num = np.zeros((j1 - j0, d), dtype=np.float64)
        for i0 in range(0, m, tile_size):
            i1 = min(i0 + tile_size, m)
            C_b = _tiled_sqdist_block(X_arr[i0:i1], x2[i0:i1], Y_b, y2_b, inv_scale)
            w_b = np.exp((alpha[i0:i1, None] - gamma * C_b) - m_j[None, :])
            denom += np.sum(w_b, axis=0)
            num += w_b.T @ X_arr[i0:i1]
        out[j0:j1] = num / denom[:, None]
    return out


def standard_sinkhorn_ot(
    X: np.ndarray,
    Y: np.ndarray,
    r: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    reg: float = 0.02,
    max_iter: int = 80,
    tol: float = 1e-6,
    normalize_cost: bool = True,
) -> Dict[str, Union[float, int, np.ndarray]]:
    """Standard dense $O(N^2)$ log-domain Sinkhorn baseline for memory/speed A/B comparison."""
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    Y_arr = np.ascontiguousarray(Y, dtype=np.float64)
    m, n = X_arr.shape[0], Y_arr.shape[0]
    r_arr = np.full(m, 1.0 / m, dtype=np.float64) if r is None else np.asarray(r, dtype=np.float64)
    r_arr = r_arr / np.sum(r_arr)
    c_arr = np.full(n, 1.0 / n, dtype=np.float64) if c is None else np.asarray(c, dtype=np.float64)
    c_arr = c_arr / np.sum(c_arr)

    # Full O(m*n) dense cost matrix materialization
    x2 = np.sum(X_arr * X_arr, axis=1)
    y2 = np.sum(Y_arr * Y_arr, axis=1)
    C = np.maximum(x2[:, None] + y2[None, :] - 2.0 * (X_arr @ Y_arr.T), 0.0)
    scale = float(np.max(C)) if normalize_cost else 1.0
    scale = max(scale, 1e-12)
    C_scaled = C / scale
    K_log = -C_scaled / reg

    log_r = np.log(np.maximum(r_arr, 1e-300))
    log_c = np.log(np.maximum(c_arr, 1e-300))
    u = np.zeros(m, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)

    iters = 0
    for it in range(max_iter):
        iters = it + 1
        # Row update
        M_r = K_log + v[None, :]
        mr = np.max(M_r, axis=1)
        u_new = log_r - (mr + np.log(np.sum(np.exp(M_r - mr[:, None]), axis=1)))
        # Col update
        M_c = K_log + u_new[:, None]
        mc = np.max(M_c, axis=0)
        v_new = log_c - (mc + np.log(np.sum(np.exp(M_c - mc[None, :]), axis=0)))
        err = float(np.max(np.abs(u_new - u)))
        u, v = u_new, v_new
        if err < tol:
            break

    log_P = K_log + u[:, None] + v[None, :]
    P = np.exp(log_P)
    transport_cost = float(np.sum(P * C))
    l1_row_err = float(np.sum(np.abs(np.sum(P, axis=1) - r_arr)))
    return {
        "transport_cost": transport_cost,
        "l1_row_error": l1_row_err,
        "n_iters": iters,
        "u": u,
        "v": v,
        "cost_scale": scale,
    }


def dual_obdrs_ot_matrix(
    C: np.ndarray,
    r: np.ndarray,
    c: np.ndarray,
    eta: float = 0.05,
    lam: float = 1.5,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> Tuple[float, float, float, int]:
    """Explicit-matrix Dual O-BDRS for unit-testing exact LP duality `L <= p* <= U`."""
    C_arr = np.asarray(C, dtype=np.float64)
    r_arr = np.asarray(r, dtype=np.float64)
    r_arr = r_arr / np.sum(r_arr)
    c_arr = np.asarray(c, dtype=np.float64)
    c_arr = c_arr / np.sum(c_arr)
    log_r = np.log(np.maximum(r_arr, 1e-300))
    log_c = np.log(np.maximum(c_arr, 1e-300))

    scale = max(float(np.max(C_arr)), 1e-12)
    Cs = C_arr / scale
    alpha = log_r.copy()
    beta = log_c.copy()
    gamma = 0.0
    best_L = -np.inf
    best_U = np.inf
    best_rep = np.inf
    done = 0

    for k in range(max_iter):
        done = k + 1
        if k == 0:
            beta_hat = log_c.copy()
        else:
            lg = alpha[:, None] - gamma * Cs
            mg = np.max(lg, axis=0)
            beta_hat = log_c - (mg + np.log(np.sum(np.exp(lg - mg[None, :]), axis=0)))
        beta_tilde = 2.0 * beta_hat - beta
        gamma_row = gamma + 1.0 / eta
        lr = beta_tilde[None, :] - gamma_row * Cs
        mr = np.max(lr, axis=1)
        alpha_hat = log_r - (mr + np.log(np.sum(np.exp(lr - mr[:, None]), axis=1)))
        alpha = (1.0 - lam) * alpha + lam * alpha_hat
        beta = (1.0 - lam) * beta + lam * beta_hat
        gamma = gamma + lam / eta
        sh = float(np.mean(alpha))
        alpha -= sh
        beta += sh

        # Exact primal-dual certificate
        f0 = alpha / gamma
        g_d = np.min(Cs - f0[:, None], axis=0)
        f_d = np.min(Cs - g_d[None, :], axis=1)
        L_k = float(np.dot(f_d, r_arr) + np.dot(g_d, c_arr)) * scale

        lg = alpha[:, None] - gamma * Cs
        mg = np.max(lg, axis=0)
        W = np.exp(lg - mg[None, :])
        D = np.sum(W, axis=0)
        Z = W * (c_arr / D)[None, :]
        s = np.sum(Z, axis=1)
        rho = np.minimum(1.0, r_arr / np.maximum(s, 1e-300))
        Zp = Z * rho[:, None]
        er = np.maximum(r_arr - np.sum(Zp, axis=1), 0.0)
        ec = np.maximum(c_arr - np.sum(Zp, axis=0), 0.0)
        delta = float(np.sum(er))
        Zhat = Zp + (np.outer(er, ec) / delta if delta > 1e-15 else 0.0)
        rep_k = float(np.sum(Zhat * C_arr))
        U_k = float(np.sum(Z * C_arr)) + scale * delta

        best_L = max(best_L, L_k)
        if U_k < best_U:
            best_U = U_k
            best_rep = rep_k
        if best_U - best_L <= tol * scale:
            break
    return best_L, best_rep, best_U, done


# =============================================================================
# PART 3: REPAIRED EDGE-INTEGRATED ZERNIKE & QUATERNION MOMENTS (arXiv:2607.11158)
# =============================================================================


def zernike_radial_sq_part_all(max_order: int, u: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """Evaluate `P_n^p(u)` such that `R_n^p(r) = r^p P_n^p(r^2)` for all `0 <= p <= n <= max_order`.

    Uses the exact overflow-free shifted Jacobi 3-term recurrence with parameter order
    `(p, 0)` (fixing Bug #2: swapped `(0, p)` in `Zernike2D.tex:461`) and is valid
    everywhere on `r in [0, 1]` including `r = 1` (`R_n^p(1) = 1`, fixing Bug #6).
    """
    u_arr = np.asarray(u, dtype=np.float64)
    out: Dict[Tuple[int, int], np.ndarray] = {}
    ones = np.ones_like(u_arr, dtype=np.float64)
    for p in range(max_order + 1):
        out[(p, p)] = ones.copy()
        if p + 2 <= max_order:
            out[(p + 2, p)] = (p + 2) * u_arr - (p + 1)
        k = 1
        while p + 2 * (k + 1) <= max_order:
            n_next = p + 2 * (k + 1)
            j_prev = out[(p + 2 * (k - 1), p)]
            j_curr = out[(p + 2 * k, p)]
            c0 = 2.0 * (k + 1) * (k + p + 1) * (2 * k + p)
            c1 = (2 * k + p + 1) * ((2 * k + p) * (2 * k + p + 2) * (2.0 * u_arr - 1.0) - p * p)
            c2 = 2.0 * k * (k + p) * (2 * k + p + 2)
            out[(n_next, p)] = (c1 * j_curr - c2 * j_prev) / c0
            k += 1
    return out


def zernike_radial_poly(n: int, m: int, r: Union[float, np.ndarray]) -> np.ndarray:
    """Exact Zernike radial polynomial `R_n^{|m|}(r)` (Bug Fixes #2 & #6)."""
    p = abs(m)
    r_arr = np.asarray(r, dtype=np.float64)
    if p > n or ((n - p) & 1) != 0:
        return np.zeros_like(r_arr, dtype=np.float64)
    P_all = zernike_radial_sq_part_all(n, r_arr * r_arr)
    return (r_arr ** p) * P_all[(n, p)]


def zernike_radial_jacobi_buggy(n: int, m: int, r: Union[float, np.ndarray]) -> np.ndarray:
    """Reproducer for Bug #2 (`Zernike2D.tex:461`): swapped Jacobi parameters `(0, |m|)`.

    At `(n, m) = (3, 1)` and `r = 0.5`, returns `-1/8 = -0.125` instead of exact `-5/8 = -0.625`.
    """
    from scipy.special import eval_jacobi

    p = abs(m)
    k = (n - p) // 2
    r_arr = np.asarray(r, dtype=np.float64)
    return ((-1.0) ** k) * (r_arr ** p) * eval_jacobi(k, 0, p, 1.0 - 2.0 * r_arr * r_arr)


_CHEB_V_CACHE: Dict[int, Tuple[List[Tuple[int, int]], np.ndarray]] = {}


def _zernike_primitive_cheb_coeffs(max_order: int) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Cached exact Chebyshev expansion coefficients of `V_n^p(u)` on `u in [0, 1]`."""
    cached = _CHEB_V_CACHE.get(max_order)
    if cached is not None:
        return cached
    K = max_order // 2
    M = K + 1
    j = np.arange(M, dtype=np.float64)
    theta_j = (2.0 * j + 1.0) * math.pi / (2.0 * M)
    u_nodes = 0.5 * (np.cos(theta_j) + 1.0)

    # Exact Gauss-Legendre integration at the M Chebyshev nodes
    q_pts = max(2, (max_order + 3) // 2)
    xi, wi = np.polynomial.legendre.leggauss(q_pts)
    tau = 0.5 * (xi + 1.0)
    w_tau = 0.5 * wi
    grid = u_nodes[:, None] * (tau * tau)[None, :]
    P_all = zernike_radial_sq_part_all(max_order, grid)

    pairs: List[Tuple[int, int]] = []
    cols: List[np.ndarray] = []
    for p in range(max_order + 1):
        w_p = w_tau * (tau ** (p + 1))
        for n in range(p, max_order + 1, 2):
            pairs.append((n, p))
            cols.append(P_all[(n, p)] @ w_p)
    V_mat = np.stack(cols, axis=-1)  # (M, num_pairs)
    T_nodes = np.cos(np.outer(np.arange(M, dtype=np.float64), theta_j))
    C_cheb = (2.0 / M) * (T_nodes @ V_mat)
    C_cheb[0, :] *= 0.5
    _CHEB_V_CACHE[max_order] = (pairs, C_cheb)
    return pairs, C_cheb


def zernike_radial_primitive_sq_part_all(
    max_order: int,
    u: np.ndarray,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Compute exact `V_n^p(u)` where `Q_n^p(r) = int_0^r t R_n^p(t) dt = r^{p+2} V_n^p(r^2)`.

    Uses exact Gauss-Legendre quadrature on `V_n^p(u) = int_0^1 tau^{p+1} P_n^p(u * tau^2) dtau`
    projected onto the exact finite Chebyshev basis on `[0, 1]` and evaluated in a single
    BLAS GEMM (`T_eval @ C_cheb`), avoiding factorial overflow while achieving 25x+ speedup
    at high orders (`n >= 20`).
    """
    u_arr = np.asarray(u, dtype=np.float64)
    orig_shape = u_arr.shape
    u_flat = u_arr.ravel()
    K = max_order // 2
    M = K + 1

    # For very small arrays or very high orders where direct Gauss-Legendre is cheaper/exact
    if u_flat.size <= 2 * M:
        q_pts = max(2, (max_order + 3) // 2)
        xi, wi = np.polynomial.legendre.leggauss(q_pts)
        tau = 0.5 * (xi + 1.0)
        w_tau = 0.5 * wi
        grid = u_flat[:, None] * (tau * tau)[None, :]
        P_all = zernike_radial_sq_part_all(max_order, grid)
        out: Dict[Tuple[int, int], np.ndarray] = {}
        for p in range(max_order + 1):
            w_p = w_tau * (tau ** (p + 1))
            for n in range(p, max_order + 1, 2):
                out[(n, p)] = (P_all[(n, p)] @ w_p).reshape(orig_shape)
        return out

    pairs, C_cheb = _zernike_primitive_cheb_coeffs(max_order)
    x_eval = 2.0 * u_flat - 1.0
    T_eval = np.empty((u_flat.size, M), dtype=np.float64)
    T_eval[:, 0] = 1.0
    if M > 1:
        T_eval[:, 1] = x_eval
        for r in range(2, M):
            T_eval[:, r] = 2.0 * x_eval * T_eval[:, r - 1] - T_eval[:, r - 2]
    vals = T_eval @ C_cheb
    return {pair: vals[:, idx].reshape(orig_shape) for idx, pair in enumerate(pairs)}


def clenshaw_curtis_rule(num_intervals: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Clenshaw-Curtis quadrature nodes & weights on `[-1, 1]` (`arXiv:2607.11158` §3.1).

    For even `N = num_intervals >= 2`, produces `N + 1` nodes `cos(j*pi/N)` and exact
    weights integrating all polynomials of degree `<= N + 1` to machine precision.
    """
    n = int(num_intervals)
    if n < 2 or (n & 1) != 0:
        raise ValueError("num_intervals must be an even integer >= 2.")
    j = np.arange(n + 1, dtype=np.float64)
    nodes = np.cos(j * math.pi / n)
    c = np.full(n + 1, 2.0, dtype=np.float64)
    c[0] = 1.0
    c[-1] = 1.0
    k = np.arange(1, n // 2 + 1, dtype=np.float64)
    b = np.full_like(k, 2.0)
    b[-1] = 1.0
    # sum_k (b_k / (4k^2 - 1)) cos(2*k*j*pi / n)
    cos_mat = np.cos(np.outer(j, 2.0 * k * math.pi / n))
    s = cos_mat @ (b / (4.0 * k * k - 1.0))
    weights = (c / n) * (1.0 - s)
    return nodes, weights


def _polygon_edges(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 2 or v.shape[0] < 3:
        raise ValueError("Polygon vertices must have shape (M, 2) with M >= 3.")
    # Remove duplicate closing vertex if present
    if np.allclose(v[0], v[-1], atol=1e-14):
        v = v[:-1]
    A = v
    B = np.roll(v, -1, axis=0)
    return A, B


def polygon_zernike_moments_edge(
    vertices: np.ndarray,
    max_order: int = 8,
    holes: Optional[Sequence[np.ndarray]] = None,
    intensity: float = 1.0,
    include_negative_m: bool = False,
    use_buggy_double_sign: bool = False,
    omit_norm_prefactor: bool = False,
    omit_area_factor: bool = False,
) -> Dict[Tuple[int, int], complex]:
    """Exact edge-integrated complex Zernike moments directly from closed vector polygon(s).

    Zero rasterization! Implements repaired Green's-theorem reduction (`arXiv:2607.11158`):
    - Polygon vertices MUST lie inside the closed unit disk `x^2 + y^2 <= 1`
      (counterclockwise outer boundary; clockwise holes if `holes` provided).
    - Uses exact degree-`<= n` polynomial edge integrand `A_n^m(t)` integrated via
      exact Clenshaw-Curtis quadrature (`N_cc` even `>= max(2, max_order)`).
    - Fixes Bug #3 (includes `C_AB`), Bug #4 (no double-counted `sign(C_AB)`),
      and Bug #7 (restores `sqrt((n+1)/pi)` `L^2`-orthonormal prefactor).
    """
    edge_A_list: List[np.ndarray] = []
    edge_B_list: List[np.ndarray] = []
    A0, B0 = _polygon_edges(vertices)
    edge_A_list.append(A0)
    edge_B_list.append(B0)
    if holes is not None:
        for h in holes:
            Ah, Bh = _polygon_edges(h)
            edge_A_list.append(Ah)
            edge_B_list.append(Bh)
    A = np.concatenate(edge_A_list, axis=0)  # (E, 2)
    B = np.concatenate(edge_B_list, axis=0)  # (E, 2)

    # Signed triangle area C_AB = 0.5 * (x_A * y_B - y_A * x_B)
    C_AB = 0.5 * (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0])
    if omit_area_factor:
        C_eff = np.ones_like(C_AB)
    elif use_buggy_double_sign:
        # Reproducer for Bug #4: multiplying again by sign(C_AB) turns negative areas positive!
        C_eff = C_AB * np.sign(C_AB)
    else:
        C_eff = C_AB

    # Dyadic or minimal even Clenshaw-Curtis grid exact for degree <= max_order
    n_cc = max(2, max_order + (max_order & 1))
    t_nodes, w_nodes = clenshaw_curtis_rule(n_cc)  # (Q,)

    # Edge points P(t) = 0.5*(1-t)*A + 0.5*(1+t)*B -> shape (E, Q)
    alpha_t = 0.5 * (1.0 - t_nodes)[None, :]
    beta_t = 0.5 * (1.0 + t_nodes)[None, :]
    x = A[:, 0:1] * alpha_t + B[:, 0:1] * beta_t
    y = A[:, 1:2] * alpha_t + B[:, 1:2] * beta_t
    r2 = x * x + y * y

    # Exact radial primitive polynomial V_n^p(r^2) for all (n, p)
    V_all = zernike_radial_primitive_sq_part_all(max_order, r2)

    # Precompute combined quadrature & signed-area weight matrix (E, Q)
    W_eq = C_eff[:, None] * w_nodes[None, :]
    # Precompute weighted complex powers W_eq * (x - i*y)^p for p = 0..max_order
    z_conj = x - 1j * y
    wz_pows: List[np.ndarray] = [W_eq.astype(np.complex128)]
    for _ in range(max_order):
        wz_pows.append(wz_pows[-1] * z_conj)

    moments: Dict[Tuple[int, int], complex] = {}
    for n in range(max_order + 1):
        pref = 1.0 if omit_norm_prefactor else math.sqrt((n + 1.0) / math.pi)
        for p in range(n & 1, n + 1, 2):
            val = complex(intensity * pref * np.sum(V_all[(n, p)] * wz_pows[p]))
            moments[(n, p)] = val
            if include_negative_m and p > 0:
                moments[(n, -p)] = val.conjugate()
    return moments


def zernike_rotation_invariants(
    moments: Dict[Tuple[int, int], complex],
) -> Tuple[Dict[Tuple[int, int], float], np.ndarray]:
    """Compute exact rotation-invariant descriptors `I_n^m = |M_n^m|` for `0 <= m <= n`."""
    keys = sorted((n, m) for (n, m) in moments.keys() if m >= 0)
    inv_dict = {k: abs(moments[k]) for k in keys}
    vec = np.array([inv_dict[k] for k in keys], dtype=np.float64)
    return inv_dict, vec


def zernike_invariant_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Euclidean distance between Zernike invariant descriptor vectors."""
    return float(np.linalg.norm(np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)))


def reconstruct_zernike_field(
    moments: Dict[Tuple[int, int], complex],
    x: np.ndarray,
    y: np.ndarray,
    duplicate_sqrt_bug: bool = False,
) -> np.ndarray:
    """Reconstruct scalar field on `(x, y)` inside unit disk from `L^2`-orthonormal moments.

    Fixes Bug #1 (`Zernike2D.tex:288`): omits the erroneous duplicate `sqrt((n+1)/pi)`
    prefactor (set `duplicate_sqrt_bug=True` to reproduce the `pi^{-1/2} != 1` bug on `f == 1`).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    r2 = x_arr * x_arr + y_arr * y_arr
    r = np.sqrt(r2)
    z = x_arr + 1j * y_arr
    max_order = max((n for (n, _) in moments.keys()), default=0)
    P_all = zernike_radial_sq_part_all(max_order, r2)
    out = np.zeros(x_arr.shape, dtype=np.complex128)
    has_neg = any(m < 0 for (_, m) in moments.keys())

    # Precompute z^p and z_conj^p
    z_pows = [np.ones_like(z, dtype=np.complex128)]
    for _ in range(max_order):
        z_pows.append(z_pows[-1] * z)

    for (n, m), coeff in moments.items():
        p = abs(m)
        pref = math.sqrt((n + 1.0) / math.pi)
        if duplicate_sqrt_bug:
            pref *= math.sqrt((n + 1.0) / math.pi)
        ang = z_pows[p] if m >= 0 else np.conj(z_pows[p])
        basis = pref * P_all[(n, p)] * ang
        if (not has_neg) and m > 0:
            # Real-valued field: combine +m and -m conjugate pair
            out += 2.0 * np.real(coeff * basis)
        else:
            out += coeff * basis
    out = np.where(r <= 1.0 + 1e-12, out, 0.0)
    return out


# -----------------------------------------------------------------------------
# Quaternion Zernike Moments (QZM) for RGB Vector Regions (arXiv:2607.11158 §3.2)
# -----------------------------------------------------------------------------

_RGB_AXIS_MU = np.array([0.0, 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)], dtype=np.float64)


def quaternion_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions `[w, x, y, z]` (supports broadcasting on leading dims)."""
    a0, a1, a2, a3 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    b0, b1, b2, b3 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        axis=-1,
    )


def quaternion_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate `[w, -x, -y, -z]`."""
    out = np.asarray(q, dtype=np.float64).copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quaternion_norm(q: np.ndarray) -> np.ndarray:
    """Euclidean norm of quaternion(s)."""
    return np.linalg.norm(np.asarray(q, dtype=np.float64), axis=-1)


def polygon_quaternion_zernike_moments_edge(
    regions: Sequence[Tuple[np.ndarray, Sequence[float]]],
    max_order: int = 8,
    use_unnormalized_bug: bool = False,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Exact edge-integrated right-sided Quaternion Zernike Moments (QZM) for RGB vector regions.

    Each item in `regions` is `(vertices, rgb)` (or `(vertices, rgb, holes)`), where
    `rgb = (R, G, B)` is encoded as pure quaternion `0 + R*i + G*j + B*k`.
    Computes ALL `(n, m)` for `0 <= n <= max_order`, `-n <= m <= n` (`n - |m|` even),
    preserving non-conjugacy `QZ_n^{-m} != conj(QZ_n^m)` (`arXiv:2607.11158` §3.2) and
    consistent `sqrt((n+1)/pi)` normalization (Bug Fix #5).
    """
    q_moments: Dict[Tuple[int, int], np.ndarray] = {}
    for n in range(max_order + 1):
        for m in range(-n, n + 1, 2):
            q_moments[(n, m)] = np.zeros(4, dtype=np.float64)

    for reg in regions:
        if len(reg) == 2:
            verts, rgb = reg
            holes = None
        else:
            verts, rgb, holes = reg[0], reg[1], reg[2]
        q_rgb = np.array([0.0, float(rgb[0]), float(rgb[1]), float(rgb[2])], dtype=np.float64)
        scalar_m = polygon_zernike_moments_edge(
            verts,
            max_order=max_order,
            holes=holes,
            intensity=1.0,
            include_negative_m=True,
        )
        for (n, m), val in scalar_m.items():
            # Right-sided multiplication: q_rgb * (Re(M_n^m) + mu * Im(M_n^m))
            # (Note: M_n^m uses e^{-i m theta} = cos(m theta) - i sin(m theta),
            #  so replacing i -> mu gives Re(M_n^m) + mu * Im(M_n^m)!)
            q_basis = np.array(
                [val.real, val.imag * _RGB_AXIS_MU[1], val.imag * _RGB_AXIS_MU[2], val.imag * _RGB_AXIS_MU[3]],
                dtype=np.float64,
            )
            contrib = quaternion_mul(q_rgb, q_basis)
            if use_unnormalized_bug:
                # Reproducer for Bug #5 (`Zernike2D.tex:603`): extra sqrt((n+1)/pi) scaling
                contrib = contrib * math.sqrt((n + 1.0) / math.pi)
            q_moments[(n, m)] += contrib
    return q_moments


def reconstruct_quaternion_zernike_field(
    q_moments: Dict[Tuple[int, int], np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Reconstruct quaternion `[w, R, G, B]` field on `(x, y)` inside unit disk (Bug Fix #5)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    r2 = x_arr * x_arr + y_arr * y_arr
    r = np.sqrt(r2)
    theta = np.arctan2(y_arr, x_arr)
    max_order = max((n for (n, _) in q_moments.keys()), default=0)
    P_all = zernike_radial_sq_part_all(max_order, r2)

    out = np.zeros(x_arr.shape + (4,), dtype=np.float64)
    for (n, m), qm in q_moments.items():
        p = abs(m)
        pref = math.sqrt((n + 1.0) / math.pi)
        rad = pref * (r ** p) * P_all[(n, p)]
        c_ang = np.cos(m * theta)
        s_ang = np.sin(m * theta)
        # Right-multiply by e^{+mu m theta} = cos(m theta) + mu * sin(m theta)
        basis_q = np.stack(
            [
                rad * c_ang,
                rad * s_ang * _RGB_AXIS_MU[1],
                rad * s_ang * _RGB_AXIS_MU[2],
                rad * s_ang * _RGB_AXIS_MU[3],
            ],
            axis=-1,
        )
        out += quaternion_mul(qm, basis_q)
    mask = (r <= 1.0 + 1e-12)[..., None]
    return np.where(mask, out, 0.0)


def raster_zernike_moments(
    image: np.ndarray,
    max_order: int = 8,
    x_range: Tuple[float, float] = (-1.0, 1.0),
    y_range: Tuple[float, float] = (-1.0, 1.0),
) -> Dict[Tuple[int, int], complex]:
    """Reference rasterized Zernike moment integrator with exact cell-area weighting (Bug Fix #5)."""
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    dx = (x_range[1] - x_range[0]) / w
    dy = (y_range[1] - y_range[0]) / h
    xs = x_range[0] + (np.arange(w, dtype=np.float64) + 0.5) * dx
    ys = y_range[0] + (np.arange(h, dtype=np.float64) + 0.5) * dy
    X, Y = np.meshgrid(xs, ys)
    r2 = X * X + Y * Y
    inside = r2 <= 1.0
    cell_area = dx * dy

    r2_in = r2[inside]
    z_conj_in = (X[inside] - 1j * Y[inside])
    f_in = img[inside] * cell_area
    P_all = zernike_radial_sq_part_all(max_order, r2_in)

    z_pows = [np.ones_like(z_conj_in, dtype=np.complex128)]
    for _ in range(max_order):
        z_pows.append(z_pows[-1] * z_conj_in)

    moments: Dict[Tuple[int, int], complex] = {}
    for n in range(max_order + 1):
        pref = math.sqrt((n + 1.0) / math.pi)
        for p in range(n & 1, n + 1, 2):
            val = pref * np.dot(f_in, P_all[(n, p)] * z_pows[p])
            moments[(n, p)] = complex(val)
    return moments


__all__ = [
    # Part 1: Pointerless Left-Balanced k-d Tree
    "kd_parent",
    "kd_lchild",
    "kd_rchild",
    "kd_level",
    "kd_num_levels",
    "kd_full_tree_size",
    "sort_skip_count",
    "subtree_size_left_balanced",
    "subtree_size_left_balanced_vec",
    "segment_begin_left_balanced",
    "segment_begin_left_balanced_vec",
    "LeftBalancedKDTree",
    "is_valid_left_balanced_kdtree",
    "get_c99_lbkd_lib",
    "build_left_balanced_kdtree",
    "knn_query_left_balanced",
    # Part 2: Linear-Memory Dual O-BDRS OT
    "PrimalDualCertificate",
    "DualOBDRSResult",
    "tiled_cost_lse_cols",
    "tiled_cost_lse_rows",
    "compute_primal_dual_certificate_tiled",
    "dual_obdrs_ot",
    "barycentric_projection_tiled",
    "standard_sinkhorn_ot",
    "dual_obdrs_ot_matrix",
    # Part 3: Repaired Edge-Integrated Zernike & Quaternion Moments
    "zernike_radial_sq_part_all",
    "zernike_radial_poly",
    "zernike_radial_jacobi_buggy",
    "zernike_radial_primitive_sq_part_all",
    "clenshaw_curtis_rule",
    "polygon_zernike_moments_edge",
    "zernike_rotation_invariants",
    "zernike_invariant_distance",
    "reconstruct_zernike_field",
    "quaternion_mul",
    "quaternion_conj",
    "quaternion_norm",
    "polygon_quaternion_zernike_moments_edge",
    "reconstruct_quaternion_zernike_field",
    "raster_zernike_moments",
]
