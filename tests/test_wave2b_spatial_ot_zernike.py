"""
Wave-2B Verification & Benchmark Suite for `src/geovec/spatial_ot_zernike.py`:

1. Repaired Pointerless Left-Balanced k-d Tree (`arXiv:2211.00120`):
   - Exact O(1) `ss` & `sb` formulas across N = 1..64.
   - Section 7.1 bug reproducer (`[10, 5] -> [5, 10]` invalid with `F(l)` skip)
     and sharp `F(l-1)` repair across arbitrary sizes.
   - 10k & 100k contour kNN benchmark vs brute-force & `scipy.spatial.cKDTree`.
2. Linear-Memory O(N) Annealed Sinkhorn / Dual O-BDRS OT (`arXiv:2609.33814`):
   - Exact LP strong duality sandwich `L <= p* <= <C, Z_hat> <= U` vs HiGHS LP.
   - Stabilized column-max-shifted denominators `1 <= D_j <= m` and convex-hull
     barycentric projection.
   - Palette-transfer OT benchmark (`N = 256, 1024, 2048`) proving
     massive peak RAM reduction via `tracemalloc` vs dense O(N^2) Sinkhorn.
3. Repaired Edge-Integrated Zernike & Quaternion Moments (`arXiv:2607.11158`):
   - Explicit verification of ALL 7 formalization bug fixes (Bugs #1-#7).
   - Exact annulus-with-hole analytic integration and QZM non-conjugacy.
   - Multi-lobed vector contour benchmark: `< 1e-12` rotation invariance across
     arbitrary angles, raster accuracy & speedup, and multi-region RGB QZM.
"""
from __future__ import annotations

import gc
import math
import py_compile
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linprog
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geovec.spatial_ot_zernike import (
    barycentric_projection_tiled,
    build_left_balanced_kdtree,
    clenshaw_curtis_rule,
    dual_obdrs_ot,
    dual_obdrs_ot_matrix,
    get_c99_lbkd_lib,
    is_valid_left_balanced_kdtree,
    kd_full_tree_size,
    kd_lchild,
    kd_level,
    kd_num_levels,
    kd_parent,
    kd_rchild,
    knn_query_left_balanced,
    polygon_quaternion_zernike_moments_edge,
    polygon_zernike_moments_edge,
    quaternion_conj,
    quaternion_norm,
    raster_zernike_moments,
    reconstruct_quaternion_zernike_field,
    reconstruct_zernike_field,
    segment_begin_left_balanced,
    segment_begin_left_balanced_vec,
    sort_skip_count,
    standard_sinkhorn_ot,
    subtree_size_left_balanced,
    subtree_size_left_balanced_vec,
    zernike_invariant_distance,
    zernike_radial_jacobi_buggy,
    zernike_radial_poly,
    zernike_rotation_invariants,
)


def _synthesize_benchmark_pair(size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Generate two deterministic multi-region synthetic RGB illustrations for headless CI."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / float(size - 1)
    cx, cy = xx - 0.5, yy - 0.5
    r = np.hypot(cx, cy)
    th = np.arctan2(cy, cx)

    # Image 1: cool-toned layered vector shapes with smooth gradients and crisp contours
    im1 = np.empty((size, size, 3), dtype=np.float64)
    im1[..., 0] = 0.12 + 0.25 * xx + 0.15 * np.sin(6.0 * th) * np.exp(-3.0 * r)
    im1[..., 1] = 0.22 + 0.45 * (1.0 - yy)
    im1[..., 2] = 0.55 + 0.35 * np.cos(2.0 * math.pi * r)
    lobe1 = r < (0.34 + 0.08 * np.cos(5.0 * th) + 0.04 * np.sin(3.0 * th))
    lobe2 = np.hypot(cx - 0.16, cy + 0.12) < 0.14
    im1[lobe1] = np.stack(
        [0.82 - 0.25 * r[lobe1], 0.32 + 0.35 * xx[lobe1], 0.48 + 0.30 * yy[lobe1]],
        axis=-1,
    )
    im1[lobe2] = np.array([0.96, 0.84, 0.38], dtype=np.float64)
    im1 = np.clip(im1, 0.0, 1.0)

    # Image 2: warm-toned contrasting palette with distinct geometric contours
    im2 = np.empty((size, size, 3), dtype=np.float64)
    im2[..., 0] = 0.72 + 0.22 * (1.0 - xx)
    im2[..., 1] = 0.42 + 0.35 * yy + 0.12 * np.cos(4.0 * th)
    im2[..., 2] = 0.18 + 0.28 * xx * yy
    star = r < (0.30 + 0.10 * np.cos(7.0 * th - 0.4))
    ring = (r > 0.36) & (r < 0.43)
    im2[star] = np.stack(
        [0.20 + 0.30 * yy[star], 0.62 + 0.25 * xx[star], 0.78 - 0.20 * r[star]],
        axis=-1,
    )
    im2[ring] = np.array([0.14, 0.20, 0.34], dtype=np.float64)
    im2 = np.clip(im2, 0.0, 1.0)
    return im1, im2


def _load_benchmark_image_pair() -> Tuple[np.ndarray, np.ndarray, str]:
    """Load optional local images from `test_images/` if present, else synthesize headless CI pair."""
    test_dir = ROOT / "test_images"
    if test_dir.is_dir():
        imgs = sorted(
            p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if len(imgs) >= 2:
            im1 = np.asarray(Image.open(imgs[0]).convert("RGB"), dtype=np.float64) / 255.0
            im2 = np.asarray(Image.open(imgs[1]).convert("RGB"), dtype=np.float64) / 255.0
            return im1, im2, f"local_test_images({imgs[0].name},{imgs[1].name})"
    im1, im2 = _synthesize_benchmark_pair(256)
    return im1, im2, "synthetic_ci_256"


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 Sobel gradient magnitude (zero external vision dependencies)."""
    g = np.pad(np.asarray(gray, dtype=np.float64), 1, mode="edge")
    gx = (
        -g[:-2, :-2]
        + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2]
        + 2.0 * g[1:-1, 2:]
        - g[2:, :-2]
        + g[2:, 2:]
    )
    gy = (
        -g[:-2, :-2]
        - 2.0 * g[:-2, 1:-1]
        - g[:-2, 2:]
        + g[2:, :-2]
        + 2.0 * g[2:, 1:-1]
        + g[2:, 2:]
    )
    return np.hypot(gx, gy)


def _rasterize_polygon_pil(poly: np.ndarray, res: int) -> np.ndarray:
    """Rasterize a closed polygon in `[-1, 1]^2` to a `(res, res)` float64 mask using PIL."""
    cols = (poly[:, 0] + 1.0) * 0.5 * res - 0.5
    rows = (poly[:, 1] + 1.0) * 0.5 * res - 0.5
    pts = [(float(c), float(r)) for c, r in zip(cols, rows)]
    canvas = Image.new("L", (res, res), 0)
    ImageDraw.Draw(canvas).polygon(pts, fill=1)
    return np.asarray(canvas, dtype=np.float64)


def _extract_contour_points(edge_map: np.ndarray, n_target: int, seed: int = 0) -> np.ndarray:
    ys, xs = np.where(edge_map > np.percentile(edge_map, 75))
    h, w = edge_map.shape
    pts = np.stack([xs / float(w), ys / float(h)], axis=-1).astype(np.float64)
    rng = np.random.default_rng(seed)
    if len(pts) >= n_target:
        idx = rng.choice(len(pts), size=n_target, replace=False)
        pts = pts[idx]
    else:
        idx = rng.choice(len(pts), size=n_target, replace=True)
        pts = pts[idx] + rng.normal(0.0, 0.25 / max(h, w), size=(n_target, 2))
    return np.ascontiguousarray(pts, dtype=np.float64)


class TestWave2BLeftBalancedKDTree(unittest.TestCase):
    """Exact verification & 10k/100k contour benchmark for `arXiv:2211.00120`."""

    def test_subtree_size_and_segment_begin_exhaustive(self) -> None:
        def ref_ss(s: int, n: int) -> int:
            if s >= n:
                return 0
            return 1 + ref_ss(2 * s + 1, n) + ref_ss(2 * s + 2, n)

        for n in range(1, 65):
            L = kd_num_levels(n)
            all_s = np.arange(n, dtype=np.int64)
            vec_ss = subtree_size_left_balanced_vec(all_s, n)
            for s in range(n):
                expected = ref_ss(s, n)
                self.assertEqual(subtree_size_left_balanced(s, n), expected)
                self.assertEqual(int(vec_ss[s]), expected)
                if s > 0:
                    par = kd_parent(s)
                    self.assertIn(s, (kd_lchild(par), kd_rchild(par)))

            for lvl in range(L):
                fl = kd_full_tree_size(lvl)
                hi = min(n, kd_full_tree_size(lvl + 1))
                lvl_nodes = np.arange(fl, hi, dtype=np.int64)
                vec_sb = segment_begin_left_balanced_vec(lvl_nodes, lvl, n)
                running = fl
                for idx, s in enumerate(range(fl, hi)):
                    self.assertEqual(kd_level(s), lvl)
                    self.assertEqual(segment_begin_left_balanced(s, lvl, n), running)
                    self.assertEqual(int(vec_sb[idx]), running)
                    running += ref_ss(s, n)
                self.assertEqual(running, n)

    def test_section_7_1_prefix_skip_bug_reproducer_and_repair(self) -> None:
        # Exact 2-point counterexample `skipFl_sort_counterexample` from arXiv:2211.00120 §7.1
        pts = np.array([[10.0], [5.0]], dtype=np.float64)
        self.assertEqual(sort_skip_count(0), 0)
        self.assertEqual(sort_skip_count(1), 0)
        self.assertEqual(sort_skip_count(2), 1)
        self.assertEqual(sort_skip_count(3), 3)

        buggy = build_left_balanced_kdtree(pts, method="wald_tag_sort", skip_buggy_fl=True)
        fixed = build_left_balanced_kdtree(pts, method="wald_tag_sort", skip_buggy_fl=False)
        np.testing.assert_array_equal(buggy.points.ravel(), np.array([5.0, 10.0]))
        self.assertFalse(is_valid_left_balanced_kdtree(buggy.points))
        np.testing.assert_array_equal(fixed.points.ravel(), np.array([10.0, 5.0]))
        self.assertTrue(is_valid_left_balanced_kdtree(fixed.points))

        # Stress repaired Wald tag-sort & exact partition across diverse tree shapes
        rng = np.random.default_rng(2211)
        for n in (2, 3, 4, 7, 8, 10, 15, 16, 31, 32, 63, 100, 129):
            p = rng.standard_normal((n, 2))
            tw = build_left_balanced_kdtree(p, method="wald_tag_sort", skip_buggy_fl=False)
            tp_np = build_left_balanced_kdtree(p, method="exact_partition", use_c_accel=False)
            tp_c = build_left_balanced_kdtree(p, method="exact_partition", use_c_accel=True)
            self.assertTrue(is_valid_left_balanced_kdtree(tw.points), f"wald invalid at n={n}")
            self.assertTrue(is_valid_left_balanced_kdtree(tp_np.points), f"np_part invalid at n={n}")
            self.assertTrue(is_valid_left_balanced_kdtree(tp_c.points), f"c99_part invalid at n={n}")
            q = rng.standard_normal((15, 2))
            k = min(4, n)
            d_sp, _ = cKDTree(p).query(q, k=k)
            if k == 1:
                d_sp = d_sp[:, None]
            d_w, _ = knn_query_left_balanced(tw, q, k=k, use_c_accel=False)
            d_c, _ = knn_query_left_balanced(tp_c, q, k=k, use_c_accel=True)
            self.assertLess(float(np.max(np.abs(d_w - d_sp))), 1e-13)
            self.assertLess(float(np.max(np.abs(d_c - d_sp))), 1e-13)

    def test_heavy_duplicate_grid_and_contour_10k_100k_benchmark(self) -> None:
        # 1. Heavy-duplicate quantized grid (tests Dutch National Flag 3-way partition)
        gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 100), np.linspace(0.0, 1.0, 100))
        grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        tg = build_left_balanced_kdtree(grid_pts, method="exact_partition", use_c_accel=True)
        self.assertTrue(is_valid_left_balanced_kdtree(tg.points))

        # 2. 10k & 100k contour points benchmark vs SciPy cKDTree & Brute-Force
        im1, im2, label = _load_benchmark_image_pair()
        gray1 = 0.299 * im1[..., 0] + 0.587 * im1[..., 1] + 0.114 * im1[..., 2]
        gray2 = 0.299 * im2[..., 0] + 0.587 * im2[..., 1] + 0.114 * im2[..., 2]
        e1 = _sobel_magnitude(gray1)
        e2 = _sobel_magnitude(gray2)
        _ = get_c99_lbkd_lib()  # warm compiler cache once

        rng = np.random.default_rng(2026)
        for n_pts in (10_000, 100_000):
            if n_pts == 10_000:
                pts = _extract_contour_points(e1, n_pts, seed=n_pts)
            else:
                p1 = _extract_contour_points(e1, n_pts // 2, seed=n_pts)
                p2 = _extract_contour_points(e2, n_pts - n_pts // 2, seed=n_pts + 1)
                p1[:, 0] *= 0.5
                p2[:, 0] = 0.5 + 0.5 * p2[:, 0]
                pts = np.ascontiguousarray(np.vstack([p1, p2]), dtype=np.float64)
            n_q = 10_000
            queries = pts[rng.choice(n_pts, size=n_q, replace=False)] + rng.normal(
                0.0, 0.002, size=(n_q, 2)
            )
            k = 8

            t0 = time.perf_counter()
            tree_lb = build_left_balanced_kdtree(pts, method="exact_partition", use_c_accel=True)
            t_build_lb = time.perf_counter() - t0
            t0 = time.perf_counter()
            d_lb, _ = knn_query_left_balanced(tree_lb, queries, k=k, use_c_accel=True)
            t_query_lb = time.perf_counter() - t0

            t0 = time.perf_counter()
            sp_tree = cKDTree(pts)
            t_build_sp = time.perf_counter() - t0
            t0 = time.perf_counter()
            d_sp, _ = sp_tree.query(queries, k=k)
            t_query_sp = time.perf_counter() - t0

            # Exact brute-force sample to verify speedup
            q_bf = 200 if n_pts == 10_000 else 50
            t0 = time.perf_counter()
            p2 = np.sum(pts * pts, axis=1)
            q2 = np.sum(queries[:q_bf] ** 2, axis=1)
            D2 = np.maximum(q2[:, None] + p2[None, :] - 2.0 * (queries[:q_bf] @ pts.T), 0.0)
            _ = np.argpartition(D2, k, axis=1)[:, :k]
            t_bf_extrap = (time.perf_counter() - t0) * (n_q / q_bf)

            max_err = float(np.max(np.abs(d_lb - d_sp)))
            self.assertTrue(is_valid_left_balanced_kdtree(tree_lb.points))
            self.assertLess(max_err, 1e-13)
            self.assertEqual(tree_lb.memory_bytes, n_pts * (2 * 8 + 4))
            print(
                f"\n[Wave2B k-d Tree ({label}), N={n_pts:,}, Q={n_q:,}, k={k}] "
                f"backend={tree_lb.backend}, flat_RAM={tree_lb.memory_bytes/1e6:.2f}MB | "
                f"LB-kD: build={t_build_lb*1e3:.1f}ms, kNN={t_query_lb*1e3:.1f}ms | "
                f"SciPy cKDTree: build={t_build_sp*1e3:.1f}ms, kNN={t_query_sp*1e3:.1f}ms | "
                f"vs BruteForce={t_bf_extrap/max(t_query_lb,1e-9):.0f}x | err={max_err:.2e}"
            )


class TestWave2BDualOBDRSOptimalTransport(unittest.TestCase):
    """Exact LP duality verification & palette OT benchmark (`arXiv:2609.33814`)."""

    def test_exact_lp_primal_dual_sandwich_and_stabilization(self) -> None:
        rng = np.random.default_rng(2609)
        m, n = 22, 26
        X = rng.random((m, 3))
        Y = rng.random((n, 3))
        r = rng.random(m) + 0.1
        r /= r.sum()
        c = rng.random(n) + 0.1
        c /= c.sum()
        C = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)

        # Exact unregularized OT optimum p* via HiGHS LP
        A_eq = np.zeros((m + n, m * n), dtype=np.float64)
        for i in range(m):
            A_eq[i, i * n : (i + 1) * n] = 1.0
        for j in range(n):
            A_eq[m + j, j::n] = 1.0
        lp_res = linprog(
            C.ravel(),
            A_eq=A_eq,
            b_eq=np.concatenate([r, c]),
            bounds=(0.0, None),
            method="highs",
        )
        self.assertTrue(lp_res.success)
        p_star = float(lp_res.fun)

        # Verify both Dual BDRS (lam=1.0) and Dual O-BDRS (lam=1.4, 1.5)
        gaps = {}
        for lam in (1.0, 1.4, 1.5):
            res = dual_obdrs_ot(
                X, Y, r, c, eta=0.15, lam=lam, max_iter=160, tol=5e-4, tile_size=7, cert_every=10
            )
            self.assertLessEqual(res.best_lower_bound, p_star + 1e-10)
            self.assertLessEqual(p_star, res.best_repaired_cost + 1e-10)
            self.assertLessEqual(res.best_repaired_cost, res.best_upper_bound + 1e-10)
            self.assertLess(res.duality_gap, 2e-3)
            gaps[lam] = res.duality_gap
            # Stabilized column-max-shifted denominators strictly satisfy 1 <= D_j <= m
            self.assertGreaterEqual(res.certificate.min_col_denom, 1.0 - 1e-12)
            self.assertLessEqual(res.certificate.max_col_denom, float(m) + 1e-12)

            # Verify matrix version matches sandwich
            L_m, rep_m, U_m, _ = dual_obdrs_ot_matrix(C, r, c, eta=0.15, lam=lam, max_iter=160)
            self.assertLessEqual(L_m, p_star + 1e-10)
            self.assertLessEqual(p_star, rep_m + 1e-10)
            self.assertLessEqual(rep_m, U_m + 1e-10)

            # Verify linear-memory barycentric projection lies strictly inside conv(X) bounding box
            proj = barycentric_projection_tiled(X, Y, res.alpha, res.gamma, res.cost_scale, tile_size=7)
            self.assertEqual(proj.shape, Y.shape)
            self.assertTrue(np.all(proj >= X.min(axis=0) - 1e-12))
            self.assertTrue(np.all(proj <= X.max(axis=0) + 1e-12))

        # Overrelaxed Dual O-BDRS (lam=1.4, 1.5) achieves tighter certified gap than Dual BDRS (lam=1.0)
        self.assertLess(gaps[1.4], gaps[1.0])
        self.assertLess(gaps[1.5], gaps[1.0])

    def test_palette_transfer_linear_memory_vs_dense_sinkhorn(self) -> None:
        im1, im2, label = _load_benchmark_image_pair()
        pix1 = im1.reshape(-1, 3)
        pix2 = im2.reshape(-1, 3)
        rng = np.random.default_rng(33814)

        ram_ratios = {}
        for n_col, iters in ((256, 30), (1024, 25), (2048, 15)):
            X_pal = np.ascontiguousarray(pix1[rng.choice(len(pix1), n_col, replace=False)])
            Y_pal = np.ascontiguousarray(pix2[rng.choice(len(pix2), n_col, replace=False)])

            gc.collect()
            tracemalloc.start()
            t0 = time.perf_counter()
            res_std = standard_sinkhorn_ot(X_pal, Y_pal, reg=0.01, max_iter=iters)
            t_std = time.perf_counter() - t0
            _, peak_std = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            gc.collect()
            tracemalloc.start()
            t0 = time.perf_counter()
            res_obdrs = dual_obdrs_ot(
                X_pal, Y_pal, eta=0.1, lam=1.4, max_iter=iters, tol=1e-4, tile_size=256, cert_every=iters
            )
            t_obdrs = time.perf_counter() - t0
            _, peak_obdrs = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertLessEqual(res_obdrs.best_lower_bound, res_obdrs.best_repaired_cost + 1e-10)
            self.assertLessEqual(res_obdrs.best_repaired_cost, res_obdrs.best_upper_bound + 1e-10)
            self.assertGreaterEqual(res_obdrs.certificate.min_col_denom, 1.0 - 1e-12)
            self.assertLessEqual(res_obdrs.certificate.max_col_denom, float(n_col) + 1e-12)
            ratio = peak_std / max(peak_obdrs, 1)
            ram_ratios[n_col] = ratio
            print(
                f"\n[Wave2B Palette OT ({label}), N={n_col}, iters={iters}] "
                f"Dense Sinkhorn: RAM={peak_std/1e6:.2f}MB, t={t_std*1e3:.0f}ms, cost={res_std['transport_cost']:.5f} | "
                f"O(N) Dual O-BDRS: RAM={peak_obdrs/1e6:.2f}MB, t={t_obdrs*1e3:.0f}ms, "
                f"L={res_obdrs.best_lower_bound:.5f}<=rep={res_obdrs.best_repaired_cost:.5f}<=U={res_obdrs.best_upper_bound:.5f} | "
                f"RAM_win={ratio:.1f}x"
            )

        # At N = 2048, tiled O(N) Dual O-BDRS saves >40x peak RAM over dense O(N^2) Sinkhorn
        self.assertGreater(ram_ratios[2048], 40.0)


class TestWave2BZernikeAndQuaternionMoments(unittest.TestCase):
    """Verify all 7 bug fixes of `arXiv:2607.11158` & vector contour benchmark."""

    def test_all_7_paper_bug_fixes_explicitly(self) -> None:
        # High-vertex disk approximating unit disk
        ang = np.linspace(0.0, 2.0 * math.pi, 4096, endpoint=False)
        disk = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

        # Bug #1: duplicate sqrt((n+1)/pi) in reconstruction (`Zernike2D.tex:288`)
        m_disk = polygon_zernike_moments_edge(disk, max_order=0)
        rec_ok = float(reconstruct_zernike_field(m_disk, np.array([0.0]), np.array([0.0])).real[0])
        rec_bug = float(
            reconstruct_zernike_field(m_disk, np.array([0.0]), np.array([0.0]), duplicate_sqrt_bug=True).real[0]
        )
        self.assertAlmostEqual(rec_ok, 1.0, places=5)
        self.assertAlmostEqual(rec_bug, 1.0 / math.sqrt(math.pi), places=5)

        # Bug #2: swapped Jacobi parameters `(0, |m|)` vs `(|m|, 0)` (`Zernike2D.tex:461`)
        self.assertAlmostEqual(float(zernike_radial_poly(3, 1, 0.5)), -0.625, places=14)
        self.assertAlmostEqual(float(zernike_radial_jacobi_buggy(3, 1, 0.5)), -0.125, places=14)

        # Bug #3 & Bug #4: omitted area C_AB & double-counted sign(C_AB) on off-origin triangle
        tri = np.array([[0.2, 0.1], [0.7, 0.2], [0.4, 0.6]], dtype=np.float64)
        exact_area = 0.5 * abs((0.7 - 0.2) * (0.6 - 0.1) - (0.4 - 0.2) * (0.2 - 0.1))  # 0.115
        m_tri = polygon_zernike_moments_edge(tri, max_order=6)
        m_tri_bug3 = polygon_zernike_moments_edge(tri, max_order=6, omit_area_factor=True)
        m_tri_bug4 = polygon_zernike_moments_edge(tri, max_order=6, use_buggy_double_sign=True)
        self.assertAlmostEqual(m_tri[(0, 0)].real * math.sqrt(math.pi), exact_area, places=14)
        self.assertNotAlmostEqual(m_tri_bug3[(0, 0)].real * math.sqrt(math.pi), exact_area, places=2)
        self.assertNotAlmostEqual(m_tri_bug4[(0, 0)].real * math.sqrt(math.pi), exact_area, places=2)

        # Bug #5: QZM compatible sqrt((n+1)/pi) normalization & non-conjugacy QZ_n^{-m} != conj(QZ_n^m)
        qm_ok = polygon_quaternion_zernike_moments_edge([(disk, (1.0, 0.0, 0.0))], max_order=0)
        qm_bug = polygon_quaternion_zernike_moments_edge(
            [(disk, (1.0, 0.0, 0.0))], max_order=0, use_unnormalized_bug=True
        )
        r_ok = reconstruct_quaternion_zernike_field(qm_ok, np.array([0.0]), np.array([0.0]))[0]
        r_bug = reconstruct_quaternion_zernike_field(qm_bug, np.array([0.0]), np.array([0.0]))[0]
        self.assertAlmostEqual(float(r_ok[1]), 1.0, places=5)
        self.assertAlmostEqual(float(r_bug[1]), 1.0 / math.sqrt(math.pi), places=5)

        qm_tri = polygon_quaternion_zernike_moments_edge([(tri, (1.0, 0.3, 0.1))], max_order=4)
        self.assertGreater(float(np.linalg.norm(qm_tri[(1, -1)] - quaternion_conj(qm_tri[(1, 1)]))), 1e-2)

        # Bug #6: closed-disk boundary r = 1 exact algebraic identity R_n^m(1) = 1 up to order 30
        for n in range(31):
            for m in range(n & 1, n + 1, 2):
                self.assertAlmostEqual(float(zernike_radial_poly(n, m, 1.0)), 1.0, places=12)

        # Bug #7: restored sqrt((n+1)/pi) prefactor in 1D edge reduction
        m_tri_bug7 = polygon_zernike_moments_edge(tri, max_order=4, omit_norm_prefactor=True)
        for (n, m), v in m_tri.items():
            if n <= 4:
                self.assertAlmostEqual(abs(v), abs(m_tri_bug7[(n, m)]) * math.sqrt((n + 1.0) / math.pi), places=14)

        # Clenshaw-Curtis exactness on degree-10 polynomial
        nodes, weights = clenshaw_curtis_rule(10)
        self.assertAlmostEqual(float(np.dot(weights, nodes ** 10)), 2.0 / 11.0, places=14)

    def test_annulus_with_clockwise_hole_exact_analytic(self) -> None:
        k = 2048
        th = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
        outer = 0.8 * np.stack([np.cos(th), np.sin(th)], axis=-1)
        inner_cw = 0.4 * np.stack([np.cos(-th), np.sin(-th)], axis=-1)
        m = polygon_zernike_moments_edge(outer, max_order=6, holes=[inner_cw])
        exact_00 = math.sqrt(math.pi) * (0.8 ** 2 - 0.4 ** 2)
        exact_20 = 2.0 * math.sqrt(3.0 * math.pi) * (
            (0.5 * 0.8 ** 4 - 0.5 * 0.8 ** 2) - (0.5 * 0.4 ** 4 - 0.5 * 0.4 ** 2)
        )
        self.assertAlmostEqual(m[(0, 0)].real, exact_00, places=5)
        self.assertAlmostEqual(m[(2, 0)].real, exact_20, places=5)

    def test_vector_contour_rotation_invariance_raster_ab_and_qzm(self) -> None:
        # Procedural asymmetric non-convex 200-vertex vector contour (100% deterministic in headless CI)
        th = np.linspace(0.0, 2.0 * math.pi, 200, endpoint=False)
        rad = 0.58 + 0.16 * np.cos(3.0 * th) + 0.09 * np.sin(5.0 * th - 0.3) + 0.04 * np.cos(7.0 * th + 0.7)
        poly = np.stack([rad * np.cos(th), rad * np.sin(th)], axis=-1)
        poly -= poly.mean(axis=0)
        poly = (poly / float(np.max(np.linalg.norm(poly, axis=1)))) * 0.85

        max_order = 12
        _ = polygon_zernike_moments_edge(poly, max_order=max_order)  # warm Chebyshev cache
        t0 = time.perf_counter()
        m_edge = polygon_zernike_moments_edge(poly, max_order=max_order)
        t_edge = time.perf_counter() - t0
        _, inv_edge = zernike_rotation_invariants(m_edge)

        # Exact rotation invariance (< 1e-12) across 5 arbitrary angles
        max_rot_err = 0.0
        for ang in (0.37, 1.19, 2.41, 3.88, 5.17):
            R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            m_r = polygon_zernike_moments_edge(poly @ R.T, max_order=max_order)
            _, inv_r = zernike_rotation_invariants(m_r)
            max_rot_err = max(max_rot_err, zernike_invariant_distance(inv_r, inv_edge))
        self.assertLess(max_rot_err, 1e-12)

        # Compare accuracy and wall-clock speed vs 256x256 and 512x512 PIL rasterization
        res_diffs = {}
        res_speedups = {}
        for res in (256, 512):
            t0 = time.perf_counter()
            rast = _rasterize_polygon_pil(poly, res)
            m_rast = raster_zernike_moments(rast, max_order=max_order)
            t_rast = time.perf_counter() - t0
            res_diffs[res] = max(abs(m_edge[k] - m_rast[k]) for k in m_edge)
            res_speedups[res] = t_rast / max(t_edge, 1e-9)

        self.assertLess(res_diffs[512], 5e-3)
        self.assertGreater(res_speedups[512], 10.0)

        # Multi-region RGB Quaternion Zernike Moments rotation invariance
        th_s = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        r_a = 0.35 + 0.08 * np.cos(4.0 * th_s)
        r_b = 0.22 + 0.05 * np.sin(3.0 * th_s + 0.5)
        poly_a = np.stack([r_a * np.cos(th_s) - 0.25, r_a * np.sin(th_s) + 0.15], axis=-1)
        poly_b = np.stack([r_b * np.cos(th_s) + 0.32, r_b * np.sin(th_s) - 0.22], axis=-1)
        poly_c = np.array([[0.05, 0.05], [0.42, 0.12], [0.20, 0.48]], dtype=np.float64)
        regions = [
            (poly_a, (0.85, 0.25, 0.35)),
            (poly_b, (0.15, 0.45, 0.75)),
            (poly_c, (0.95, 0.80, 0.40)),
        ]
        qm0 = polygon_quaternion_zernike_moments_edge(regions, max_order=8)
        ang_q = 0.91
        Rq = np.array([[math.cos(ang_q), -math.sin(ang_q)], [math.sin(ang_q), math.cos(ang_q)]])
        qm_rot = polygon_quaternion_zernike_moments_edge([(p @ Rq.T, c) for p, c in regions], max_order=8)
        max_q_err = max(abs(float(quaternion_norm(qm0[k])) - float(quaternion_norm(qm_rot[k]))) for k in qm0)
        self.assertLess(max_q_err, 1e-12)

        print(
            f"\n[Wave2B Zernike (procedural_200v), {len(poly)} verts, order={max_order}] "
            f"Edge={t_edge*1e3:.2f}ms, rot_err={max_rot_err:.2e} | "
            f"vs 256x256={res_speedups[256]:.1f}x (diff={res_diffs[256]:.2e}) | "
            f"vs 512x512={res_speedups[512]:.1f}x (diff={res_diffs[512]:.2e}) | "
            f"RGB QZM rot_err={max_q_err:.2e}"
        )


class TestWave2BHygiene(unittest.TestCase):
    def test_compile_and_zero_private_path_leaks(self) -> None:
        files = [
            ROOT / "src" / "geovec" / "spatial_ot_zernike.py",
            ROOT / "tests" / "test_wave2b_spatial_ot_zernike.py",
        ]
        for p in files:
            self.assertTrue(p.is_file(), f"Missing {p}")
            py_compile.compile(str(p), doraise=True)
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("/ho" + "me/", txt, f"Hardcoded Linux home path in {p}")
            self.assertNotIn("/Us" + "ers/", txt, f"Hardcoded macOS home path in {p}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
