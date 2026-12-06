# GeoVec-Math-Flow: Cauchy–Poisson Varifold Flow (CPVF)

[![Lean 4.34.1 & PyTorch Invariants CI](https://github.com/h1neolzr7f/geovec-math-flow/actions/workflows/ci.yml/badge.svg)](https://github.com/h1neolzr7f/geovec-math-flow/actions/workflows/ci.yml)
[![Live WebGL2 Playground](https://img.shields.io/badge/Live%20Demo-60fps%20WebGL2%201000x%20Zoom-38bdf8.svg)](https://h1neolzr7f.github.io/geovec-math-flow/)
[![Lean 4.34.1 + Mathlib](https://img.shields.io/badge/Lean%204.34.1-16%20Verified%20Theorems-blue.svg)](lean/GeoVecTheorems.lean)
[![PyTorch + WebGL2](https://img.shields.io/badge/Runtime-PyTorch%20%2B%20WebGL2-orange.svg)](src/geovec/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **🚀 Try it live in your browser (zero install · 中文 / EN / 日本語)**: **[CPVF-v6 Production Anime & Analytic Vector Studio →](https://h1neolzr7f.github.io/geovec-math-flow/)** — 4 real CPU-vectorized **AI-Gijinka** anime standees (**Gemini-chan**, **DeepSeek-chan 26.51 dB**, **Claude-chan**, **ChatGPT-chan**, CC BY-NC-SA 4.0 via GenderSwapAI) with synced **24× split-screen Raster vs. CPVF-v6 SVG loupe**, **1-click Codim-1 Lineart Extraction**, **Click-to-Recolor Chroma Skin variants** & editable SVG/4K PNG export, **Zero-Server Drag-and-Drop Browser Vectorizer**, plus our **WebGL2 Analytic Cauchy–Poisson PDE Math Kernel**.

First-principles mathematical foundation, **16 Lean 4.34.1 + Mathlib formal proofs**, and PyTorch/WebGL2 implementation for **native vector-space modeling, harmonic shading, and topology-preserving generative flow** — eliminating raster pixel grids, triangle meshing, and Monte Carlo variance.

![Intrinsic Curve-Shortening Flow vs. Gaussian Vertex Diffusion](gallery/fig4_generative_evolution.png)

## Core Mathematical Pillars

1. **Exact $\sigma$-Regularized & Screened Cauchy–Poisson Potentials** ([`cauchy_potential.py`](src/geovec/cauchy_potential.py), [`varpro_spline.py`](src/geovec/varpro_spline.py)):
   Closed-form, cancellation-free (`atan2` + `atanh`) Double-Layer (DLP) + zero-net-charge Single-Layer (SLP) segment potentials unifying crisp flat SVG polygons (exact winding-number limit $\sigma \to 0^+$) and smooth harmonic gradients without meshing or Monte Carlo noise.
2. **Endpoint-Vortex Cancellation & 3-Strata Geometric Measure Decomposition** ([`unified_strata.py`](src/geovec/unified_strata.py), [`fredholm_bie.py`](src/geovec/fredholm_bie.py)):
   Enforcing $g \in H_0^1(\Gamma)$ ($g(v_0)=g(v_m)=0$) cancels complex Cauchy endpoint branch-cut vortices identically, decomposing vector fields into Closed $H_1$ Cycles + Vortex-Free $H_0^1$ Shading Currents + $\mathcal{H}^1$ Tapered Ink Capsules, paired with exact two-sided Fredholm BIE and Variable-Projection (VarPro) global color optimality.
3. **Oriented Varifold RKHS & SRVF Elastic Quotient** ([`varifold_srvf.py`](src/geovec/varifold_srvf.py)):
   Strictly reparameterization-, subdivision-, and permutation-invariant Hilbertian curve metric + exact $L^2$ Square-Root Velocity Function (SRVF) isometry.
4. **Conformalized Semi-Implicit Curve-Shortening Flow** ([`curvature_flow.py`](src/geovec/curvature_flow.py)):
   Strictly monotone arclength dissipation maintaining **zero self-intersections** across the entire generative trajectory $t \in [0, 1]$ (optionally accelerated via our formally verified C99 sweep-line kernel in [`verified-c99-kernels`](https://github.com/h1neolzr7f/verified-c99-kernels)).
5. **Visual Pullback Metric Preconditioning & Discrete Helmholtz–Hodge Layering** ([`pullback_optim.py`](src/geovec/pullback_optim.py), [`hodge_layering.py`](src/geovec/hodge_layering.py), [`ms_smooth_cell_v6.py`](src/geovec/ms_smooth_cell_v6.py)):
   Decomposes pairwise occlusion graphs into global $L^2$-optimal acyclic depths + exact cyclic braiding certificates (`W_curl = 0 ↔ acyclic`), alongside Anisotropic Smooth-Cell Vector Compression (`CPVF-v6`) achieving empirical rate-distortion decay $\alpha \approx 1.27$ (surpassing 2D DCT $\alpha = 0.52$ and 2D Haar Wavelets $\alpha = 0.68$).

![CPVF-v6 Rate-Distortion Frontier](gallery/fig10_v6_rate_distortion_limits.png)

## 16 Machine-Verified Lean 4.34.1 + Mathlib Theorems ([`lean/GeoVecTheorems.lean`](lean/GeoVecTheorems.lean))

Independently built and audited on every commit by [GitHub Actions CI](https://github.com/h1neolzr7f/geovec-math-flow/actions/workflows/ci.yml) against pinned [`lean/lake-manifest.json`](lean/lake-manifest.json) (zero `sorry`, zero `native_decide`, standard axioms `{propext, Classical.choice, Quot.sound}` only):

| Mathematical Pillar | Formally Verified Lean 4.34.1 Theorems |
| :--- | :--- |
| **Cauchy–Poisson & Screened Potentials** | `dlp_subdivision_invariance`, `dlp_const_kernel_deriv`, `dlp_const_closed_form`, `screened_cauchy_tail_cancellation`, `screened_dlp_subdivision_invariance` |
| **Endpoint Vortex Cancellation** | `closed_cycle_vortex_cancellation`, `open_h01_chain_vortex_cancellation` |
| **SRVF Elastic Geometry** | `srvf_reparam_l2_isometry` |
| **Discrete Helmholtz–Hodge Layering** | `hodge_optimality_pythagoras`, `hodge_global_min`, `hodge_curl_zero_iff_acyclic` |
| **VarPro & Fredholm BIE / Smooth-Cell** | `varpro_global_color_optimality`, `varpro_global_color_min`, `fredholm_bie_exact_two_sided_dirichlet`, `p2_sse_sufficient_statistics_identity`, `anisotropic_apollonius_coercive` |

## v11.0–v11.2 Verified Mathematical Upgrades & Production Hardening

Built atop Lean 4 formalizations and errata repairs informed by original mathematical literature and Google DeepMind's [`formal-papers`](https://github.com/google-deepmind/formal-papers) corpus, accompanied by standalone Lean 4 proofs in [`lean/PadeMorozovGeoVec.lean`](lean/PadeMorozovGeoVec.lean) and full headless CPU verification suites in [`tests/test_deepmind_geovec_upgrades.py`](tests/test_deepmind_geovec_upgrades.py) and [`tests/test_wave2b_spatial_ot_zernike.py`](tests/test_wave2b_spatial_ot_zernike.py):

1. **2D Single-Layer Potential Capacity-Degeneracy Fix & Equilibrated BIE** ([`fredholm_bie.py`](src/geovec/fredholm_bie.py)):
   Normalizes collocation domains to $\operatorname{diam}(\Omega) < 1$ (`[-0.35, 0.35]^2`) so the 2D logarithmic SLP operator stays strictly positive-definite (eliminating the unit-circle capacity $V(1) = -R\ln R = 0$ singularity and indefinite $R > 1$ spectrum). **v11.1** adds symmetric length-charge diagonal equilibration (`equilibrate=True`, 5×–11× tighter saddle-point conditioning on uneven contours), gates $O(M^3)$ spectral diagnostics behind `compute_diagnostics=False` (~8× faster `M=1500` solve), and provides a chunked vectorized pure-NumPy `render_image()` fallback.
2. **Smooth Noise-Adaptive Morozov-IBP Regularization & Fast Separable CPU Path** ([`consistency_ibp.py`](src/geovec/consistency_ibp.py), [`lean/PadeMorozovGeoVec.lean`](lean/PadeMorozovGeoVec.lean)):
   Implements **v11.1** smooth-patch-filtered MAD/Laplacian noise estimation (`smooth_patch_quantile=0.20`, rejecting dense lineart/hair false positives while preserving Gaussian & JPEG detection), fast separable float32 bilinear upsampling (>5× faster 2K CPU IBP), and the Lean-4-proved optimal noise-adaptive Landweber/IBP step size $\omega^*(\|r\|, \delta) = \max(0, 1 - \delta / \|r\|)$ (`PadeMorozovGeoVec.optimal_adaptive_morozov_step`), doubling the guaranteed contraction basin from $\|r\| > 2\delta$ to $\|r\| > \delta$ with zero overshoot.
3. **Gage–Hamilton Adaptive CSF Guard & Hardened Catmull–Rom $\leftrightarrow$ Bézier Conversion** ([`curvature_flow.py`](src/geovec/curvature_flow.py), [`varpro_spline.py`](src/geovec/varpro_spline.py)):
   Adds per-loop Gage–Hamilton extinction-time step-size guards ($\Delta t < A_0 / (2\pi)$) to prevent small-detail collapse, plus exact tension-parameterized Catmull–Rom $\leftrightarrow$ Cubic Bézier conversion (repairing all 5 published errata from arXiv:2011.08232) and lossless native SVG `<path C ...>` export. **v11.1** adds centripetal parameterization (`alpha=0.5`), automatic $C^0$ corner-angle breaking (`corner_angle_deg=80.0`), and handle-to-chord clamping (`max_handle_ratio=0.5`) to eliminate sharp hair-tip overshoot while keeping exact uniform mode (`alpha=0.0, corner_angle_deg=None, max_handle_ratio=None`) backward-compatible.
4. **SE(2) Reeds–Shepp Untangling, TTV 2D-FFT ADMM, Condition-Hardened Polar-SVD & Exact-Unimodular `[2/2]` Padé Rotator** ([`se2_untangle_ttv.py`](src/geovec/se2_untangle_ttv.py), [`lean/PadeMorozovGeoVec.lean`](lean/PadeMorozovGeoVec.lean)):
   - Repaired SE(2) Reeds–Shepp Riemannian metric ($G(\theta) = R_\theta \operatorname{diag}(1, \varepsilon^{-2}, \xi^2) R_\theta^\top$, fixing the missing-transpose bug in arXiv:2507.10359) and orientation-lifted X-junction curve untangling with **v11.1** automatic median-chord angular scaling (`xi="auto"`).
   - Transformed Total Variation (TTV) multi-phase segmentation via closed-form Zhang–Xin Cardano TL1 proximal, Chen–Ye simplex projection, and exact 2D-FFT Helmholtz inversion (arXiv:2406.00571), with **v11.1** gated energy logging (`track_energy=False`) and precomputed FFT/BLAS acceleration (~2×–2.8× faster CPU ADMM).
   - Repaired differentiable Polar-SVD forward & reverse-mode VJP (fixing the rectangular $m > n$ Corollary G.2 sign flip in arXiv:2609.32505, verified against finite-difference `gradcheck`), plus **v11.2** condition-aware SVD fallback (PROD-GUARD-09) preventing Gram-matrix $M^\top M$ condition-number squaring for $\kappa(M) \ge 10^3$, non-PD/overflow/underflow inputs, or residual orthogonality drift ($\|U^\top U - I\|_F > 10^{-11}$), and Sterbenz-factored $(s_j - s_i)(s_j + s_i)$ gap evaluation in `polar_svd_backward`.
   - Branchless exact-unimodular `[2/2]` Padé rotator (`pade22_sincos`, `pade22_sincos_full`; `PadeMorozovGeoVec.pade22_unit_circle_and_isometry`) as a verified `libm`-free C99/CUDA kernel reference with zero poles ($D(\phi) \ge 144$) and $\sin^2 + \cos^2 = 1$ to $< 10^{-15}$ across all angles.
5. **v11.2 Pointerless Left-Balanced k-d Tree, $O(N)$-Memory Dual O-BDRS Optimal Transport & Edge-Integrated Quaternion Zernike Moments** ([`spatial_ot_zernike.py`](src/geovec/spatial_ot_zernike.py)):
   - **Pointerless Left-Balanced k-d Tree (`arXiv:2211.00120`)**: Exact $O(1)$ `subtree_size_left_balanced` / `segment_begin_left_balanced` formulas, repaired §7.1 prefix-skipping tag-sort builder (`sort_skip_count(l) = F(l-1)`), and an optional self-contained C99/ctypes accelerator (`gcc -O3`) for $O(N \log N)$ flat-array construction and zero-pointer stackless k-NN traversal.
   - **Linear-Memory $O(N)$ Dual O-BDRS Optimal Transport (`arXiv:2609.33814`)**: Tiled matrix-free log-domain Dual O-BDRS / Annealed Sinkhorn with $>40\times$ lower peak RAM than dense $O(N^2)$ Sinkhorn at $N = 2048$, exact column-max-shifted anytime primal-dual certificates ($L \le p^* \le \langle C, \hat{Z} \rangle \le U$), and convex-hull-preserving tiled barycentric projection.
   - **Edge-Integrated High-Order Zernike & RGB Quaternion Zernike Moments (`arXiv:2607.11158`)**: Repairs all 7 published errata (normalization, Jacobi parameter order, signed edge area, orientation sign, closed-disk boundary $R_n^{|m|}(1) = 1$, 1D edge prefactor, and QZM non-conjugacy), achieving $< 10^{-12}$ rotation invariance on closed vector polygons with zero rasterization.

## Quick Start

```bash
# Run synthetic mathematical invariants verification (zero external datasets required)
pip install -e .
python3 benchmarks/bench_math_invariants.py

# Run v11.0-v11.2 verified mathematical upgrades & Wave-2B test suites (pure CPU/NumPy/SciPy/PIL)
PYTHONPATH=src python3 -m unittest tests/test_deepmind_geovec_upgrades.py tests/test_wave2b_spatial_ot_zernike.py -v

# Independently verify all 16 Lean 4.34.1 theorems
cd lean && lake exe cache get && lake build GeoVecTheorems
```

For full mathematical derivations, see [`docs/MATH_FOUNDATIONS.md`](docs/MATH_FOUNDATIONS.md). All figures committed in [`gallery/`](gallery/) are 100% synthetic mathematical plots and procedural curves (no third-party artwork is distributed in this repository).
