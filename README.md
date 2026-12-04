# GeoVec-Math-Flow: Cauchy–Poisson Varifold Flow (CPVF)

[![Lean 4.34.1 & PyTorch Invariants CI](https://github.com/h1neolzr7f/geovec-math-flow/actions/workflows/ci.yml/badge.svg)](https://github.com/h1neolzr7f/geovec-math-flow/actions/workflows/ci.yml)
[![Live WebGL2 Playground](https://img.shields.io/badge/Live%20Demo-60fps%20WebGL2%201000x%20Zoom-38bdf8.svg)](https://h1neolzr7f.github.io/geovec-math-flow/)
[![Lean 4.34.1 + Mathlib](https://img.shields.io/badge/Lean%204.34.1-16%20Verified%20Theorems-blue.svg)](lean/GeoVecTheorems.lean)
[![PyTorch + WebGL2](https://img.shields.io/badge/Runtime-PyTorch%20%2B%20WebGL2-orange.svg)](src/geovec/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **🚀 Try it live in your browser (zero install · 中文 / EN / 日本語)**: **[60fps Infinite-Zoom WebGL2 CPVF Studio →](https://h1neolzr7f.github.io/geovec-math-flow/)** — 6 interactive analytic PDE scenes (**Cyber Torii & Moon**, **Starlight Celestial Cat**, **Live PDE Sketchpad** where you draw closed $H_1$ regions / $H_0^1$ rim-light / dipole vortices live, **Curve-Shortening Flow vs. Gaussian Noise Cinema**, **Endpoint-Vortex Cancellation Lab**, and **Luminous Sakura**), live **256px Raster vs. Analytic CPVF split-screen curtain**, **1,000× automated fly-in tour**, **Equipotential Neon Contours & `|∇u|` Laser Field** modes, and instant PNG export.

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

## Quick Start

```bash
# Run synthetic mathematical invariants verification (zero external datasets required)
pip install -e .
python3 benchmarks/bench_math_invariants.py

# Independently verify all 16 Lean 4.34.1 theorems
cd lean && lake exe cache get && lake build GeoVecTheorems
```

For full mathematical derivations, see [`docs/MATH_FOUNDATIONS.md`](docs/MATH_FOUNDATIONS.md). All figures committed in [`gallery/`](gallery/) are 100% synthetic mathematical plots and procedural curves (no third-party artwork is distributed in this repository).
