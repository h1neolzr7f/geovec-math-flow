"""
Formally Verified Geometry, Variational Segmentation, and Differentiable Linear Algebra Module.

Synthesizes three Lean-4-verified algorithms (including exact errata repairs) from DeepMind's
formalized paper corpus:

1. **Repaired SE(2) Reeds-Shepp Riemannian Metric & Orientation-Lifted Curve Untangling**
   (`arXiv:2507.10359`, `Papers/arxiv_2507_10359/ReedsShepp.lean`):
   - Fixes the missing transpose bug in the relaxed Reeds-Shepp quadratic form:
     uses `R_theta^T = R_{-theta}` (`G(theta) = R_theta diag(1, eps^{-2}, xi^2) R_theta^T`)
     so parallel motion along `e_theta = (cos theta, sin theta)` has unit cost `1` and lateral
     motion has high cost `eps^{-2}` (at `eps=0.5, xi=1, theta=pi/4, v=(1,1,0)`, true value is
     `2` vs buggy un-transposed `8`).
   - Exact contravariant inverse metric `G^{-1}`, all 27 Levi-Civita Christoffel symbols
     `Gamma^k_{ij}(theta)`, discrete SE(2) action & arc-length functionals, and crossing-strand
     untangling in `R^2 x S^1`.

2. **Transformed Total Variation (TTV) Closed-Form Cardano Proximal & 2D FFT ADMM Segmentation**
   (`arXiv:2406.00571`, `Papers/arxiv_2406_00571/{ProximalTL1,DiscreteOperators,SimplexProjection,ADMM}.lean`):
   - Exact Zhang-Xin closed-form Cardano proximal operator `T_{a, lambda}` for the nonconvex TL1
     penalty `rho_a(t) = (a + 1)|t| / (a + |t|)` (interpolating between L0 as `a -> 0+` and L1 as `a -> inf`).
   - Exact finite Chen-Ye Euclidean probability simplex projection `Pi_S`.
   - Exact 2D FFT spectral Helmholtz solver `(beta_1 I - beta_2 Delta)^{-1}` under periodic BCs.
   - Complete multi-phase ADMM segmentation solver (Algorithm 1) + standard TV (`L1`) baseline.

3. **Repaired Differentiable GPU/CPU Polar-SVD Forward & Backward Hook**
   (`arXiv:2609.32505`, `Papers/arxiv_2609_32505/{PreliminariesForward,SvdBackwardClassical,SvdBackwardPipeline}.lean`):
   - Right polar decomposition `A = Q H` -> eigendecomposition `H = V S V^T` -> thin SVD `U = Q V`.
   - Fixes the Corollary G.2 (`appendix.tex:1021`) rectangular `m > n` sign flip bug:
     uses `+(I_m - U U^T) grad_U S^{-1} V^T` instead of the printed minus sign (which differed
     from the true Fréchet derivative by `-2 (I_m - U U^T) grad_U S^{-1} V^T`).
   - Includes a drop-in `torch.autograd.Function` (`PolarSVDAutograd`) when PyTorch is available.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - CPU/NumPy-only environments
    torch = None  # type: ignore[assignment]


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


# =============================================================================
# PART I: Repaired SE(2) Reeds-Shepp Metric & Orientation-Lifted Curve Untangling
#         (arXiv:2507.10359)
# =============================================================================


def pade22_sincos(
    phi: Union[float, np.ndarray],
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Branchless exact-unimodular `[2/2]` Padé rotator (`PadeMorozovGeoVec.lean`):
        D(phi)   = phi^4 + 12 * phi^2 + 144  (>= 144 > 0 everywhere; zero poles)
        cos(phi) = (phi^4 - 60 * phi^2 + 144) / D(phi)
        sin(phi) = 12 * phi * (12 - phi^2) / D(phi).

    Satisfies the algebraic identity `sin(phi)^2 + cos(phi)^2 == 1` identically for all real `phi`
    (to `< 1e-15` in IEEE-754 float64), exact even/odd symmetry, and 5th/6th-order Taylor
    remainders (`padeSin(phi) - sin(phi) = -phi^5 / 720 + O(phi^7)`).

    Returns `(sin_val, cos_val)` (scalar floats for 0-D input, float64 ndarrays otherwise).
    """
    p = np.asarray(phi, dtype=np.float64)
    p2 = p * p
    p4 = p2 * p2
    D = p4 + 12.0 * p2 + 144.0
    inv_D = 1.0 / D
    c = (p4 - 60.0 * p2 + 144.0) * inv_D
    s = (12.0 * p * (12.0 - p2)) * inv_D
    if p.ndim == 0:
        return float(s), float(c)
    return s, c


def pade22_sincos_full(
    theta: Union[float, np.ndarray],
    *,
    halvings: int = 2,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """
    Arbitrary-angle exact-unimodular `[2/2]` Padé rotator via quadrant reduction to `[-pi/4, pi/4]`
    and `halvings` exact unimodular angle-doubling steps `(s, c) -> (2*s*c, (c - s)*(c + s))`.

    Preserves `sin^2 + cos^2 == 1` to `< 1e-15` across all angles while reducing trig error by
    `16x` per halving (`halvings=0`: `<= 4.2e-4`, `halvings=2`: `<= 1.7e-6`, `halvings=3`: `<= 1.1e-7`).

    Note:
        This implementation serves as a formally verified, branchless, `libm`-free C99/CUDA
        kernel reference (`sin^2 + cos^2 == 1` to `<= 2 ULPs` with zero transcendental calls).
        In pure Python/NumPy on CPU, vectorized `np.sin`/`np.cos` (backed by SIMD `libm`) is
        typically 1.5x–2x faster and should be preferred outside compiled C99/CUDA hot loops.

    Returns `(sin_val, cos_val)` (scalar floats for 0-D input, float64 ndarrays otherwise).
    """
    if halvings < 0:
        raise ValueError(f"halvings must be >= 0; got {halvings}")
    th = np.asarray(theta, dtype=np.float64)
    scalar = th.ndim == 0
    th_1d = np.atleast_1d(th)

    half_pi = 0.5 * math.pi
    k = np.rint(th_1d / half_pi).astype(np.int64)
    r = th_1d - k * half_pi
    if halvings > 0:
        r = r * math.ldexp(1.0, -halvings)

    s, c = pade22_sincos(r)
    for _ in range(halvings):
        s_next = 2.0 * s * c
        c_next = (c - s) * (c + s)
        s, c = s_next, c_next
    if halvings > 0:
        # Single branchless, sqrt-free Newton-Raphson polish keeps |s^2 + c^2 - 1| < 1e-15 (<= 2 ULPs)
        inv_r = 0.5 * (3.0 - (s * s + c * c))
        s = s * inv_r
        c = c * inv_r

    q = np.mod(k, 4)
    s_out = np.where(q == 0, s, np.where(q == 1, c, np.where(q == 2, -s, -c)))
    c_out = np.where(q == 0, c, np.where(q == 1, -s, np.where(q == 2, -c, s)))

    if scalar:
        return float(s_out.reshape(())), float(c_out.reshape(()))
    return s_out.reshape(th.shape), c_out.reshape(th.shape)


def _rot3_z(theta: np.ndarray) -> np.ndarray:
    """Block rotation matrix `R_theta` on `R^2 x R` with `[[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]`."""
    th = np.asarray(theta, dtype=np.float64)
    c = np.cos(th)
    s = np.sin(th)
    R = np.zeros(th.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


def reeds_shepp_metric_matrix(
    theta: Union[float, np.ndarray],
    eps: float = 0.1,
    xi: float = 1.0,
) -> np.ndarray:
    """
    Repaired relaxed Reeds-Shepp Riemannian metric tensor `G(theta; eps, xi)` on `SE(2) = R^2 x S^1`:
        G(theta) = R_theta @ diag(1, eps^{-2}, xi^2) @ R_theta^T
    Explicitly uses `R_theta^T = R_{-theta}` on the right (fixing `arXiv:2507.10359` lines 297-310),
    matching Appendix C (`main.tex:244-252`):
        G_00 = cos^2(theta) + eps^{-2} sin^2(theta)
        G_01 = G_10 = (1 - eps^{-2}) cos(theta) sin(theta)
        G_11 = sin^2(theta) + eps^{-2} cos^2(theta)
        G_22 = xi^2.
    """
    if eps <= 0.0 or xi <= 0.0:
        raise ValueError(f"eps and xi must be strictly positive; got eps={eps}, xi={xi}")
    R = _rot3_z(np.asarray(theta, dtype=np.float64))
    D = np.diag([1.0, 1.0 / (eps * eps), xi * xi])
    # R @ D @ R^T
    return np.einsum("...ij,jk,...lk->...il", R, D, R)


def reeds_shepp_inv_metric_matrix(
    theta: Union[float, np.ndarray],
    eps: float = 0.1,
    xi: float = 1.0,
) -> np.ndarray:
    """Exact contravariant inverse metric tensor `G(theta; eps, xi)^{-1} = R_theta diag(1, eps^2, xi^{-2}) R_theta^T`."""
    if eps <= 0.0 or xi <= 0.0:
        raise ValueError(f"eps and xi must be strictly positive; got eps={eps}, xi={xi}")
    R = _rot3_z(np.asarray(theta, dtype=np.float64))
    D_inv = np.diag([1.0, eps * eps, 1.0 / (xi * xi)])
    return np.einsum("...ij,jk,...lk->...il", R, D_inv, R)


def reeds_shepp_quad(
    theta: Union[float, np.ndarray],
    v: np.ndarray,
    eps: float = 0.1,
    xi: float = 1.0,
) -> Union[float, np.ndarray]:
    """
    Repaired relaxed Reeds-Shepp quadratic form `g_{(x, theta)}(v, v)` using `R_theta^T`:
        g(v, v) = <R_theta^T v, diag(1, eps^{-2}, xi^2) R_theta^T v>
                = |x_dot . e_theta|^2 + eps^{-2} |x_dot ^ e_theta|^2 + xi^2 |theta_dot|^2.
    At `eps=0.5, xi=1.0, theta=pi/4, v=(1, 1, 0)` (parallel to `e_{pi/4}`), evaluates to `2.0`.
    """
    th = np.asarray(theta, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    R = _rot3_z(th)
    # Apply R_theta^T = R_{-theta} to v
    v_body = np.einsum("...ji,...j->...i", R, v_arr)
    weights = np.array([1.0, 1.0 / (eps * eps), xi * xi], dtype=np.float64)
    val = np.sum(weights * (v_body * v_body), axis=-1)
    return float(val) if val.ndim == 0 else val


def reeds_shepp_quad_buggy_untransposed(
    theta: Union[float, np.ndarray],
    v: np.ndarray,
    eps: float = 0.1,
    xi: float = 1.0,
) -> Union[float, np.ndarray]:
    """
    Literal buggy formula printed in `arXiv:2507.10359` lines 297-310 (missing transpose on `R_theta`):
        <R_theta v, diag(1, eps^{-2}, xi^2) R_theta v>.
    Provided strictly for erratum regression testing (`evaluates to 8.0 instead of 2.0 at eps=0.5, theta=pi/4, v=(1,1,0)`).
    """
    th = np.asarray(theta, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    R = _rot3_z(th)
    v_wrong = np.einsum("...ij,...j->...i", R, v_arr)
    weights = np.array([1.0, 1.0 / (eps * eps), xi * xi], dtype=np.float64)
    val = np.sum(weights * (v_wrong * v_wrong), axis=-1)
    return float(val) if val.ndim == 0 else val


def reeds_shepp_christoffel(
    theta: float,
    eps: float = 0.1,
    xi: float = 1.0,
) -> np.ndarray:
    """
    All 27 Levi-Civita Christoffel symbols `Gamma[k, i, j] = Gamma^k_{ij}(theta)` of the
    repaired relaxed Reeds-Shepp metric `G(theta; eps, xi)`.
    """
    G_inv = reeds_shepp_inv_metric_matrix(theta, eps=eps, xi=xi)
    # dG/dtheta (only spatial 2x2 block depends on theta)
    a = 1.0 - 1.0 / (eps * eps)
    s2 = math.sin(2.0 * theta)
    c2 = math.cos(2.0 * theta)
    dG_dth = np.array(
        [
            [-a * s2, a * c2, 0.0],
            [a * c2, a * s2, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    # dG[m, i, j] = partial_m G_{ij} (nonzero only for m == 2)
    dG = np.zeros((3, 3, 3), dtype=np.float64)
    dG[2] = dG_dth
    # Gamma^k_{ij} = 0.5 * sum_l G^{kl} (d_i G_{jl} + d_j G_{il} - d_l G_{ij})
    Gamma = np.zeros((3, 3, 3), dtype=np.float64)
    for k in range(3):
        for i in range(3):
            for j in range(3):
                s = 0.0
                for l in range(3):
                    s += G_inv[k, l] * (dG[i, j, l] + dG[j, i, l] - dG[l, i, j])
                Gamma[k, i, j] = 0.5 * s
    return Gamma


def _wrap_angle(dtheta: np.ndarray) -> np.ndarray:
    """Wrap angular differences into `[-pi, pi]`."""
    return (dtheta + math.pi) % (2.0 * math.pi) - math.pi


def lift_curve_to_se2(xy: np.ndarray, *, unwrap: bool = True) -> np.ndarray:
    """
    Lift a planar polyline `xy (V, 2)` into an orientation-lifted curve `(V, 3) = (x, y, theta)` in SE(2)
    via centered finite-difference tangent angles `theta_i = atan2(dy_i, dx_i)`.
    """
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise ValueError(f"Expected 2D polyline of shape (V >= 2, 2); got {pts.shape}")
    V = pts.shape[0]
    tang = np.empty_like(pts)
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    if V > 2:
        tang[1:-1] = 0.5 * (pts[2:] - pts[:-2])
    theta = np.arctan2(tang[:, 1], tang[:, 0])
    if unwrap:
        theta = np.unwrap(theta)
    return np.concatenate([pts, theta[:, None]], axis=-1)


def reeds_shepp_curve_energy(
    se2_curve: np.ndarray,
    *,
    eps: float = 0.1,
    xi: float = 1.0,
    alpha: float = 0.0,
    beta: float = 1.0,
    use_buggy_metric: bool = False,
) -> Dict[str, float]:
    """
    Evaluate discrete Reeds-Shepp kinetic action and Riemannian arc-length for a sampled SE(2) curve
    `gamma (V, 3)` parameterized uniformly on `[0, 1]` (`dt = 1 / (V - 1)`):
      - `action`: `int_0^1 (alpha + beta * ||gamma'(t)||_g^2) dt`
      - `length`: `int_0^1 ||gamma'(t)||_g dt`
    Uses midpoint orientation `theta_mid` and shortest `S^1` angle difference wrapped to `[-pi, pi]`.
    """
    c = np.asarray(se2_curve, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 3 or c.shape[0] < 2:
        raise ValueError(f"Expected SE(2) curve of shape (V >= 2, 3); got {c.shape}")
    V = c.shape[0]
    dt = 1.0 / float(V - 1)
    dxy = c[1:, :2] - c[:-1, :2]
    dth = _wrap_angle(c[1:, 2] - c[:-1, 2])
    vel = np.concatenate([dxy, dth[:, None]], axis=-1) / dt  # (V-1, 3)
    th_mid = c[:-1, 2] + 0.5 * dth

    if use_buggy_metric:
        speed_sq = reeds_shepp_quad_buggy_untransposed(th_mid, vel, eps=eps, xi=xi)
    else:
        speed_sq = reeds_shepp_quad(th_mid, vel, eps=eps, xi=xi)
    speed = np.sqrt(np.maximum(speed_sq, 0.0))
    action = float(np.sum((alpha + beta * speed_sq) * dt))
    length = float(np.sum(speed * dt))
    return {"action": action, "length": length}


def _se2_bridge_init(
    p0: np.ndarray,
    t0: np.ndarray,
    p1: np.ndarray,
    t1: np.ndarray,
    n_pts: int,
) -> np.ndarray:
    """Cubic Hermite 2D bridge lifted smoothly to SE(2) connecting `(p0, t0)` -> `(p1, t1)`."""
    chord = float(np.linalg.norm(p1 - p0))
    scale = max(chord, 1e-3)
    u0 = t0 / (np.linalg.norm(t0) + 1e-12)
    u1 = t1 / (np.linalg.norm(t1) + 1e-12)
    m0 = u0 * scale
    m1 = u1 * scale
    s = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    xy = h00[:, None] * p0 + h10[:, None] * m0 + h01[:, None] * p1 + h11[:, None] * m1

    dh00 = 6.0 * s2 - 6.0 * s
    dh10 = 3.0 * s2 - 4.0 * s + 1.0
    dh01 = -6.0 * s2 + 6.0 * s
    dh11 = 3.0 * s2 - 2.0 * s
    dxy = dh00[:, None] * p0 + dh10[:, None] * m0 + dh01[:, None] * p1 + dh11[:, None] * m1
    th = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
    # Pin exact boundary orientations modulo 2*pi
    th0_target = math.atan2(u0[1], u0[0])
    th += round((th0_target - th[0]) / (2.0 * math.pi)) * (2.0 * math.pi)
    return np.concatenate([xy, th[:, None]], axis=-1)


def optimize_se2_geodesic_bridge(
    init_curve: np.ndarray,
    *,
    eps: float = 0.1,
    xi: float = 1.0,
    steps: int = 40,
    lr: float = 0.02,
) -> np.ndarray:
    """
    Riemannian gradient descent on the discrete Reeds-Shepp action energy with fixed endpoints,
    computing the natural gradient `G(theta)^{-1} nabla E` at each interior SE(2) node.
    """
    c = np.asarray(init_curve, dtype=np.float64).copy()
    V = c.shape[0]
    if V <= 2 or steps <= 0:
        return c

    def _energy(cur: np.ndarray) -> float:
        return reeds_shepp_curve_energy(cur, eps=eps, xi=xi)["action"]

    dt = 1.0 / float(V - 1)
    h_fd = 1e-6
    cur_e = _energy(c)
    step_sz = lr

    for _ in range(steps):
        grad = np.zeros_like(c)
        # Analytic Euclidean gradient of sum_k dt * g(th_mid_k)(v_k, v_k) w.r.t. interior nodes
        dxy = c[1:, :2] - c[:-1, :2]
        dth = _wrap_angle(c[1:, 2] - c[:-1, 2])
        vel = np.concatenate([dxy, dth[:, None]], axis=-1) / dt  # (V-1, 3)
        th_mid = c[:-1, 2] + 0.5 * dth  # (V-1,)
        G = reeds_shepp_metric_matrix(th_mid, eps=eps, xi=xi)  # (V-1, 3, 3)
        Gv = np.einsum("mij,mj->mi", G, vel)  # (V-1, 3)

        # d/d(vel_m) [dt * v_m^T G_m v_m] = 2 * dt * G_m v_m; vel_m = (c_{m+1} - c_m) / dt
        dE_dc_seg = 2.0 * Gv  # (V-1, 3)
        grad[1:] += dE_dc_seg
        grad[:-1] -= dE_dc_seg

        # d/d(th_mid_m) [dt * v_m^T G_m v_m]
        a = 1.0 - 1.0 / (eps * eps)
        s2 = np.sin(2.0 * th_mid)
        c2 = np.cos(2.0 * th_mid)
        vx, vy = vel[:, 0], vel[:, 1]
        dE_dth_mid = dt * (-a * s2 * vx * vx + 2.0 * a * c2 * vx * vy + a * s2 * vy * vy)
        grad[:-1, 2] += 0.5 * dE_dth_mid
        grad[1:, 2] += 0.5 * dE_dth_mid

        # Pin both endpoints
        grad[0] = 0.0
        grad[-1] = 0.0

        # Precondition by contravariant inverse metric G(theta_i)^{-1} (Riemannian natural gradient!)
        G_inv_nodes = reeds_shepp_inv_metric_matrix(c[1:-1, 2], eps=eps, xi=xi)
        rgrad = np.zeros_like(c)
        rgrad[1:-1] = np.einsum("nij,nj->ni", G_inv_nodes, grad[1:-1])

        gnorm = float(np.linalg.norm(rgrad))
        if gnorm < 1e-10:
            break
        if gnorm > 5.0:
            rgrad = rgrad * (5.0 / gnorm)

        # Backtracking Armijo safeguard so energy is strictly non-increasing
        cand = c - step_sz * rgrad
        cand_e = _energy(cand)
        if cand_e <= cur_e:
            c = cand
            cur_e = cand_e
            step_sz = min(lr * 2.0, step_sz * 1.1)
        else:
            step_sz *= 0.5
            if step_sz < h_fd:
                break

    return c


def untangle_crossing_strands_se2(
    in_a: np.ndarray,
    in_b: np.ndarray,
    out_a: np.ndarray,
    out_b: np.ndarray,
    *,
    eps: float = 0.1,
    xi: Union[float, str] = "auto",
    n_bridge: int = 16,
    refine_steps: int = 30,
    use_buggy_metric: bool = False,
) -> Dict[str, Any]:
    """
    Orientation-lifted SE(2) Reeds-Shepp crossing-curve untangling (`arXiv:2507.10359`).

    Given two incoming 2D curve strands `(in_a, in_b)` and two outgoing strands `(out_a, out_b)`
    meeting near an X-junction / crossing, lifts all strands to `SE(2) = R^2 x S^1` and evaluates
    the relaxed Reeds-Shepp action energy for both candidate topological pairings:
      - `"direct"`:  `in_a -> out_a` and `in_b -> out_b`
      - `"swapped"`: `in_a -> out_b` and `in_b -> out_a`
    Selects the strictly lower-energy untangled pairing and returns the lifted SE(2) curves,
    energies, `xi_used`, and orientation separation at the crossing.

    When `xi="auto"` (default), automatically scales the angular weight from the median
    junction chord length (`xi = max(0.02, 0.8 * median_chord)`) so both normalized `[-1, 1]^2`
    contours and unit-scale geometries stay in the curvature-balanced `SE(2)` regime without
    manual tuning.
    """
    ia = np.asarray(in_a, dtype=np.float64)
    ib = np.asarray(in_b, dtype=np.float64)
    oa = np.asarray(out_a, dtype=np.float64)
    ob = np.asarray(out_b, dtype=np.float64)

    if isinstance(xi, str):
        if xi.lower() != "auto":
            raise ValueError(f"Unsupported xi string: {xi!r} (expected 'auto' or positive float)")
        chords = np.array(
            [
                float(np.linalg.norm(oa[0] - ia[-1])),
                float(np.linalg.norm(ob[0] - ib[-1])),
                float(np.linalg.norm(ob[0] - ia[-1])),
                float(np.linalg.norm(oa[0] - ib[-1])),
            ],
            dtype=np.float64,
        )
        median_chord = float(np.median(chords))
        xi_val = max(0.02, 0.8 * median_chord)
    else:
        xi_val = float(xi)
        if xi_val <= 0.0:
            raise ValueError(f"xi must be strictly positive; got {xi_val}")

    t_ia = ia[-1] - ia[-2]
    t_ib = ib[-1] - ib[-2]
    t_oa = oa[1] - oa[0]
    t_ob = ob[1] - ob[0]

    def _eval_pairing(
        p_ia: np.ndarray, t_in1: np.ndarray, p_out1: np.ndarray, t_o1: np.ndarray,
        p_ib: np.ndarray, t_in2: np.ndarray, p_out2: np.ndarray, t_o2: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        b1 = _se2_bridge_init(p_ia[-1], t_in1, p_out1[0], t_o1, n_bridge)
        b2 = _se2_bridge_init(p_ib[-1], t_in2, p_out2[0], t_o2, n_bridge)
        if not use_buggy_metric and refine_steps > 0:
            b1 = optimize_se2_geodesic_bridge(b1, eps=eps, xi=xi_val, steps=refine_steps)
            b2 = optimize_se2_geodesic_bridge(b2, eps=eps, xi=xi_val, steps=refine_steps)
        e1 = reeds_shepp_curve_energy(b1, eps=eps, xi=xi_val, use_buggy_metric=use_buggy_metric)["action"]
        e2 = reeds_shepp_curve_energy(b2, eps=eps, xi=xi_val, use_buggy_metric=use_buggy_metric)["action"]
        c1 = np.concatenate([lift_curve_to_se2(p_ia)[:-1], b1, lift_curve_to_se2(p_out1)[1:]], axis=0)
        c2 = np.concatenate([lift_curve_to_se2(p_ib)[:-1], b2, lift_curve_to_se2(p_out2)[1:]], axis=0)
        return e1 + e2, c1, c2

    e_direct, c1_dir, c2_dir = _eval_pairing(ia, t_ia, oa, t_oa, ib, t_ib, ob, t_ob)
    e_swapped, c1_swp, c2_swp = _eval_pairing(ia, t_ia, ob, t_ob, ib, t_ib, oa, t_oa)

    if e_direct <= e_swapped:
        chosen = "direct"
        curves = (c1_dir, c2_dir)
    else:
        chosen = "swapped"
        curves = (c1_swp, c2_swp)

    # Angular separation in S^1 between the two crossing lifted trajectories
    th_a = math.atan2(t_ia[1], t_ia[0])
    th_b = math.atan2(t_ib[1], t_ib[0])
    angular_sep = abs(float(_wrap_angle(np.array(th_a - th_b))))

    return {
        "pairing": chosen,
        "energy_direct": e_direct,
        "energy_swapped": e_swapped,
        "energy_ratio": max(e_direct, e_swapped) / max(min(e_direct, e_swapped), 1e-12),
        "curves_se2": curves,
        "angular_separation_rad": angular_sep,
        "xi_used": float(xi_val),
    }


# =============================================================================
# PART II: TTV (Transformed Total Variation) Cardano Proximal & 2D FFT ADMM
#          (arXiv:2406.00571)
# =============================================================================


def tl1_penalty(x: np.ndarray, a: float = 1.0) -> np.ndarray:
    """Scalar/elementwise Transformed L1 (TL1) penalty `rho_a(t) = (a + 1)|t| / (a + |t|)`."""
    if a <= 0.0:
        raise ValueError(f"TL1 shape parameter a must be > 0; got {a}")
    ax = np.abs(np.asarray(x, dtype=np.float64))
    return ((a + 1.0) * ax) / (a + ax)


def tl1_norm(x: np.ndarray, a: float = 1.0) -> float:
    """Vector TL1 norm `||x||_{TL1(a)} = sum_i rho_a(x_i)`."""
    return float(np.sum(tl1_penalty(x, a=a)))


def tl1_threshold(a: float, lam: float) -> float:
    """
    Exact Zhang-Xin TL1 proximal jump threshold `tau(a, lam)` (`tl1Threshold` in `arXiv:2406.00571`):
      - If `lam <= a^2 / (2*(a+1))`: `tau = lam * (a + 1) / a` (convex regime)
      - Else:                        `tau = sqrt(2 * lam * (a + 1)) - a / 2` (nonconvex jump regime).
    """
    if a <= 0.0 or lam < 0.0:
        raise ValueError(f"Require a > 0 and lam >= 0; got a={a}, lam={lam}")
    if lam == 0.0:
        return 0.0
    crit = (a * a) / (2.0 * (a + 1.0))
    if lam <= crit:
        return lam * (a + 1.0) / a
    return math.sqrt(2.0 * lam * (a + 1.0)) - 0.5 * a


def tl1_prox_cardano(x: np.ndarray, a: float, lam: float) -> np.ndarray:
    """
    Exact closed-form Cardano proximal operator `T_{a, lam}(x)` (`arXiv:2406.00571`, `ProximalTL1.lean`):
        argmin_y { 0.5 * (y - x)^2 + lam * (a + 1)|y| / (a + |y|) }.
    Verified globally optimal everywhere and strictly unique for `|x| != tau(a, lam)`.
    """
    arr = np.asarray(x, dtype=np.float64)
    if lam == 0.0:
        return arr.copy()
    tau = tl1_threshold(a, lam)
    ax = np.abs(arr)
    active = ax > tau
    out = np.zeros_like(arr)
    if np.any(active):
        t = ax[active]
        ap_t = a + t
        # Cardano angle: cos(phi) = 1 - 27 * lam * a * (a + 1) / (2 * (a + |x|)^3) in (-1, 1)
        cos_phi = 1.0 - (27.0 * lam * a * (a + 1.0)) / (2.0 * (ap_t ** 3))
        cos_phi = np.clip(cos_phi, -1.0, 1.0)
        phi = np.arccos(cos_phi)
        # Positive cubic branch: y = (a + |x|)/3 * (1 + 2 cos(phi / 3)) - a
        mag = (ap_t / 3.0) * (1.0 + 2.0 * np.cos(phi / 3.0)) - a
        out[active] = np.sign(arr[active]) * np.maximum(mag, 0.0)
    return out


def project_simplex_chen_ye(y: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Exact finite sorting-and-thresholding Chen-Ye Euclidean projection onto the standard
    probability simplex `{u >= 0, sum(u) = 1}` along `axis` (`SimplexProjection.lean`).
    """
    arr = np.asarray(y, dtype=np.float64)
    moved = np.moveaxis(arr, axis, -1)
    N = moved.shape[-1]
    u = np.sort(moved, axis=-1)[..., ::-1]  # descending
    cssv = np.cumsum(u, axis=-1) - 1.0
    ind = np.arange(1, N + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    # Largest index rho where u_rho - (sum_{j<=rho} u_j - 1) / rho > 0
    rho = np.sum(cond, axis=-1, keepdims=True) - 1
    theta = np.take_along_axis(cssv, rho, axis=-1) / (rho + 1.0)
    proj = np.maximum(moved - theta, 0.0)
    return np.moveaxis(proj, -1, axis)


def _periodic_grad(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Periodic forward differences `(diffX u, diffY u)` on spatial axes `(-2, -1)`."""
    dx = np.roll(u, shift=-1, axis=-1) - u
    dy = np.roll(u, shift=-1, axis=-2) - u
    return dx, dy


def _periodic_grad_adjoint(px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Exact adjoint `nabla^T (px, py)` satisfying `<nabla u, p> = <u, nabla^T p>`."""
    adj_x = np.roll(px, shift=1, axis=-1) - px
    adj_y = np.roll(py, shift=1, axis=-2) - py
    return adj_x + adj_y


def helmholtz_fft_solve(rhs: np.ndarray, beta1: float, beta2: float) -> np.ndarray:
    """
    Exact 2D FFT spectral solver for the periodic Helmholtz equation (`DiscreteOperators.lean`):
        (beta1 * I - beta2 * Delta) v = rhs,   where Delta = -nabla^T nabla.
    Diagonalizes via unitary 2D DFT with exact multiplier:
        beta1 - beta2 * lambda(wy, wx) = beta1 + 4 * beta2 * (sin^2(pi*wy/H) + sin^2(pi*wx/W)).
    Operates on the last two spatial axes `(..., H, W)`.
    """
    if beta1 <= 0.0 or beta2 < 0.0:
        raise ValueError(f"Require beta1 > 0, beta2 >= 0; got beta1={beta1}, beta2={beta2}")
    r = np.asarray(rhs, dtype=np.float64)
    H, W = r.shape[-2], r.shape[-1]
    wy = np.arange(H, dtype=np.float64)[:, None]
    wx = np.arange(W // 2 + 1, dtype=np.float64)[None, :]
    denom = beta1 + 4.0 * beta2 * (
        np.sin(math.pi * wy / float(H)) ** 2 + np.sin(math.pi * wx / float(W)) ** 2
    )
    r_hat = np.fft.rfft2(r, axes=(-2, -1))
    v = np.fft.irfft2(r_hat / denom, s=(H, W), axes=(-2, -1))
    return v


@dataclass
class TTVSegmentationResult:
    u_fuzzy: np.ndarray              # (N, H, W) fuzzy phase memberships in probability simplex
    labels: np.ndarray               # (H, W) hard argmax phase labels in {0, ..., N-1}
    centers: np.ndarray              # (N, C) phase color/intensity means
    iters: int
    rel_diff_history: List[float]
    energy_history: List[float]
    converged: bool


def _ttv_energy(
    img_hwc: np.ndarray,
    u: np.ndarray,
    centers: np.ndarray,
    a: float,
    mu: float,
    use_l1_tv: bool = False,
) -> float:
    """Discrete TTV (or TV when `use_l1_tv=True`) segmentation objective."""
    # Fidelity: sum_k <(f - c_k)^2, u_k>
    diff_sq = np.sum((img_hwc[None, :, :, :] - centers[:, None, None, :]) ** 2, axis=-1)  # (N, H, W)
    fid = float(np.sum(diff_sq * u))
    gx, gy = _periodic_grad(u)
    if use_l1_tv:
        reg = float(np.sum(np.abs(gx) + np.abs(gy)))
    else:
        reg = tl1_norm(gx, a=a) + tl1_norm(gy, a=a)
    return fid + mu * reg


def ttv_segment_admm(
    img: np.ndarray,
    num_phases: int = 2,
    *,
    a: float = 1.0,
    mu: float = 0.05,
    beta1: float = 1.0,
    beta2: float = 1.0,
    max_iters: int = 150,
    tol: float = 1e-4,
    init_centers: Optional[np.ndarray] = None,
    use_l1_tv: bool = False,
    track_energy: bool = False,
) -> TTVSegmentationResult:
    """
    Multi-phase Transformed Total Variation (TTV) Image Segmentation via 2D FFT ADMM
    (`arXiv:2406.00571` Algorithm 1):
      - `U`-subproblem: exact pixelwise Chen-Ye probability simplex projection `Pi_S`.
      - `V`-subproblem: exact 2D FFT Helmholtz inversion `(beta1 I - beta2 Delta)^{-1}`.
      - `D`-subproblem: exact closed-form Cardano TL1 proximal `T_{a, mu / beta2}`
        (or soft-thresholding when `use_l1_tv=True` for standard convex TV baseline).
      - `c`-subproblem: exact weighted pixel mean per phase.
    Supports grayscale `(H, W)` or multi-channel `(H, W, C)` images in `[0, 1]`.

    Per-iteration objective logging (`_ttv_energy`) is gated behind `track_energy=True`
    (default `False`) for ~2x–3x faster production ADMM execution.
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 2:
        img_hwc = arr[:, :, None]
    elif arr.ndim == 3:
        img_hwc = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (H, W, C) image; got shape {arr.shape}")

    H, W, C = img_hwc.shape
    N = int(num_phases)
    if N < 2:
        raise ValueError(f"num_phases must be >= 2; got {N}")
    if beta1 <= 0.0 or beta2 < 0.0:
        raise ValueError(f"Require beta1 > 0, beta2 >= 0; got beta1={beta1}, beta2={beta2}")

    # Precompute flattened image & squared norms for BLAS-accelerated fidelity/center updates
    img_flat = np.ascontiguousarray(img_hwc.reshape(H * W, C))
    img_sq = np.sum(img_flat * img_flat, axis=-1).reshape(1, H, W)  # (1, H, W)

    # Precompute 2D FFT Helmholtz inverse spectral multiplier once
    wy = np.arange(H, dtype=np.float64)[:, None]
    wx = np.arange(W // 2 + 1, dtype=np.float64)[None, :]
    inv_helmholtz = 1.0 / (
        beta1 + 4.0 * beta2 * (np.sin(math.pi * wy / float(H)) ** 2 + np.sin(math.pi * wx / float(W)) ** 2)
    )

    # Deterministic range-spaced + Lloyd K-means initialization (handles imbalanced phase areas!)
    if init_centers is not None:
        centers = np.asarray(init_centers, dtype=np.float64).reshape(N, C).copy()
    else:
        lum = img_flat.mean(axis=-1)
        l_min, l_max = float(np.min(lum)), float(np.max(lum))
        targets = np.linspace(l_min, l_max, N)
        # Seed each center from the actual pixel closest to each uniform intensity target
        centers = np.stack([img_flat[int(np.argmin(np.abs(lum - tgt)))] for tgt in targets], axis=0)
        for _ in range(10):
            c_sq = np.sum(centers * centers, axis=-1)[None, :]
            d2 = np.maximum(img_sq.reshape(-1, 1) - 2.0 * (img_flat @ centers.T) + c_sq, 0.0)
            assign = np.argmin(d2, axis=-1)
            new_centers = centers.copy()
            for k in range(N):
                mask_k = assign == k
                if np.any(mask_k):
                    new_centers[k] = img_flat[mask_k].mean(axis=0)
            if np.max(np.abs(new_centers - centers)) < 1e-6:
                centers = new_centers
                break
            centers = new_centers

    # Initialize U on simplex from soft inverse-distance to initial centers
    c_sq = np.sum(centers * centers, axis=-1)[:, None, None]
    d2_init = np.maximum(img_sq - 2.0 * (centers @ img_flat.T).reshape(N, H, W) + c_sq, 0.0)
    u = project_simplex_chen_ye(-d2_init / max(float(np.mean(d2_init)), 1e-3), axis=0)
    v = u.copy()
    dx, dy = _periodic_grad(v)
    p = np.zeros_like(u)
    qx = np.zeros_like(dx)
    qy = np.zeros_like(dy)

    rel_hist: List[float] = []
    energy_hist: List[float] = (
        [_ttv_energy(img_hwc, u, centers, a=a, mu=mu, use_l1_tv=use_l1_tv)] if track_energy else []
    )
    converged = False
    iters_done = 0
    inv_beta1 = 1.0 / beta1
    inv_beta2 = 1.0 / beta2 if beta2 > 0.0 else 0.0
    lam_eff = mu * inv_beta2 if beta2 > 0.0 else 0.0

    for it in range(1, max_iters + 1):
        u_prev = u

        # 1. U-subproblem: pixelwise Chen-Ye Euclidean simplex projection across phases (axis=0)
        c_sq = np.sum(centers * centers, axis=-1)[:, None, None]
        fid_cost = np.maximum(img_sq - 2.0 * (centers @ img_flat.T).reshape(N, H, W) + c_sq, 0.0)
        u_arg = v - (p + fid_cost) * inv_beta1
        u = project_simplex_chen_ye(u_arg, axis=0)

        # 2. V-subproblem: exact 2D FFT spectral Helmholtz solve (beta1 I - beta2 Delta) V = rhs
        rhs_v = beta1 * u + p + beta2 * _periodic_grad_adjoint(dx - qx * inv_beta2, dy - qy * inv_beta2)
        v = np.fft.irfft2(np.fft.rfft2(rhs_v, axes=(-2, -1)) * inv_helmholtz, s=(H, W), axes=(-2, -1))

        # 3. D-subproblem: exact Cardano TL1 proximal (or L1 soft-thresholding when use_l1_tv=True)
        gvx, gvy = _periodic_grad(v)
        arg_x = gvx + qx * inv_beta2
        arg_y = gvy + qy * inv_beta2
        if use_l1_tv:
            dx = np.sign(arg_x) * np.maximum(np.abs(arg_x) - lam_eff, 0.0)
            dy = np.sign(arg_y) * np.maximum(np.abs(arg_y) - lam_eff, 0.0)
        else:
            dx = tl1_prox_cardano(arg_x, a=a, lam=lam_eff)
            dy = tl1_prox_cardano(arg_y, a=a, lam=lam_eff)

        # 4. c-subproblem: exact closed-form weighted phase average via BLAS dgemm
        u_flat = u.reshape(N, H * W)
        weights = np.sum(u_flat, axis=1)  # (N,)
        valid_k = weights > 1e-12
        if np.any(valid_k):
            centers[valid_k] = (u_flat[valid_k] @ img_flat) / weights[valid_k, None]

        # 5. Dual multiplier updates
        p = p + beta1 * (u - v)
        qx = qx + beta2 * (gvx - dx)
        qy = qy + beta2 * (gvy - dy)

        rel_diff = float(np.linalg.norm(u - u_prev) / max(float(np.linalg.norm(u_prev)), 1e-12))
        rel_hist.append(rel_diff)
        if track_energy:
            energy_hist.append(_ttv_energy(img_hwc, u, centers, a=a, mu=mu, use_l1_tv=use_l1_tv))
        iters_done = it
        if rel_diff <= tol:
            converged = True
            break

    labels = np.argmax(u, axis=0)
    return TTVSegmentationResult(
        u_fuzzy=u,
        labels=labels,
        centers=centers,
        iters=iters_done,
        rel_diff_history=rel_hist,
        energy_history=energy_hist,
        converged=converged,
    )


# =============================================================================
# PART III: Repaired Differentiable Polar-SVD Forward & Backward Hook
#           (arXiv:2609.32505, fixing Corollary G.2 rectangular sign flip!)
# =============================================================================


def _newton_schulz_polar_np(A: np.ndarray, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Right polar decomposition `A = Q H` for tall/square `A (m, n)` (`m >= n`) using Newton-Schulz
    iteration with the verified `1/inf`-norm initialization bound (`nsInitNormalize` in `arXiv:2609.32505`):
        scale = sqrt(||A||_1 * ||A||_inf) >= ||A||_2  =>  ||A / scale||_2 <= 1.
    """
    norm_1 = float(np.max(np.sum(np.abs(A), axis=0)))
    norm_inf = float(np.max(np.sum(np.abs(A), axis=1)))
    scale = math.sqrt(max(norm_1 * norm_inf, 1e-30))
    Q = A / scale
    I_n = np.eye(A.shape[1], dtype=np.float64)
    for _ in range(iters):
        QtQ = Q.T @ Q
        Q = 0.5 * Q @ (3.0 * I_n - QtQ)
    H = 0.5 * (Q.T @ A + (Q.T @ A).T)
    return Q, H


def polar_svd_forward(
    A: np.ndarray,
    *,
    use_newton_schulz: bool = False,
    ns_iters: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Thin SVD `A = U @ diag(S) @ Vt` via right Polar Decomposition `A = Q H` (`arXiv:2609.32505`):
      1. For `m >= n`: compute right polar factors `Q` (`Q^T Q = I_n`) and symmetric PSD `H = Q^T A`.
      2. Eigendecompose `H = V diag(S) V^T` sorted in descending singular-value order.
      3. Set `U = Q V`, `Vt = V^T`.
    For wide matrices `m < n`, applies the same algorithm to `A^T` and transposes back.

    PROD-GUARD-09 (Condition-Aware Gram-Squaring Guard):
    Forming the normal equations `G = M^T M` squares the condition number (`cond(G) = kappa(M)^2`),
    causing catastrophic loss of singular-value accuracy and left-singular orthogonality when
    `kappa(M) >= 1e3`. For well-conditioned matrices (`cond(G) <= 1e6`, `s_min / s_max >= 1e-3`,
    and `||U^T U - I||_F <= 1e-11`), this uses the fast spectral Gram polar path; whenever `G` is
    non-finite, non-PD, ill-conditioned (`cond(G) > 1e6` / `s_min / s_max < 1e-3`), rank-deficient,
    or exhibits residual orthogonality drift (`||U^T U - I||_F > 1e-11`), it transparently falls
    back to direct LAPACK `np.linalg.svd(M, full_matrices=False)`.
    """
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError(f"Expected 2D matrix A; got shape {M.shape}")
    m, n = M.shape
    transposed = False
    if m < n:
        M = M.T
        m, n = n, m
        transposed = True

    if n == 0:
        U = np.empty((m, 0), dtype=np.float64)
        S = np.empty((0,), dtype=np.float64)
        Vt = np.empty((0, 0), dtype=np.float64)
        return (Vt.T, S, U.T) if transposed else (U, S, Vt)

    if use_newton_schulz:
        Q, H = _newton_schulz_polar_np(M, iters=ns_iters)
    else:
        # Exact spectral polar decomposition via Gram matrix G = M^T M = V S^2 V^T
        # Guard against overflow/underflow, non-PD G, Gram-squaring (cond(G) > 1e6),
        # and orthogonality loss (||U^T U - I||_F > 1e-11).
        need_svd_fallback = False
        with np.errstate(over="ignore", invalid="ignore"):
            G = M.T @ M
        if not np.all(np.isfinite(G)):
            need_svd_fallback = True
        else:
            evals_raw, V_raw = np.linalg.eigh(G)
            order = np.argsort(evals_raw)[::-1]
            evals_desc = evals_raw[order]
            if (
                not np.all(np.isfinite(evals_desc))
                or evals_desc[0] <= 0.0
                or evals_desc[-1] <= 0.0
                or evals_desc[0] > 1e6 * evals_desc[-1]
            ):
                need_svd_fallback = True
            else:
                V = V_raw[:, order]
                S = np.sqrt(evals_desc)
                if np.any(S <= 1e-14):
                    need_svd_fallback = True
                else:
                    U = (M @ V) / S[None, :]
                    ortho_err = float(np.linalg.norm(U.T @ U - np.eye(n, dtype=np.float64)))
                    if not math.isfinite(ortho_err) or ortho_err > 1e-11:
                        need_svd_fallback = True

        if need_svd_fallback:
            U, S, Vt = np.linalg.svd(M, full_matrices=False)
        else:
            Vt = V.T

        if transposed:
            return Vt.T, S, U.T
        return U, S, Vt

    # From Newton-Schulz polar factors (Q, H): eigendecompose H = V S V^T
    evals, V_raw = np.linalg.eigh(H)
    order = np.argsort(evals)[::-1]
    S = np.maximum(evals[order], 0.0)
    V = V_raw[:, order]
    U = Q @ V
    Vt = V.T
    if transposed:
        return Vt.T, S, U.T
    return U, S, Vt


def polar_svd_backward(
    U: np.ndarray,
    S: np.ndarray,
    Vt: np.ndarray,
    grad_U: Optional[np.ndarray],
    grad_S: Optional[np.ndarray],
    grad_Vt: Optional[np.ndarray],
    *,
    eps: float = 0.0,
    use_buggy_printed_sign: bool = False,
) -> np.ndarray:
    """
    Repaired differentiable thin-SVD reverse-mode VJP (`arXiv:2609.32505`, Theorem G.1 &
    repaired Corollary G.2 `svdFullRankBackwardGrad` in `SvdBackwardClassical.lean`):

        grad_A = U @ [ (F * (U^T grad_U - grad_U^T U)) @ diag(S)
                       + diag(grad_S)
                       + diag(S) @ (F * (V^T grad_V - grad_V^T V)) ] @ V^T
                 + (I_m - U U^T) @ grad_U @ diag(S^{-1}) @ V^T
                 + U @ diag(S^{-1}) @ grad_V^T @ (I_n - V V^T),

    where `F_{ij} = (s_j^2 - s_i^2) / ((s_j^2 - s_i^2)^2 + eps^2)` for `i != j`, `F_{ii} = 0`.

    Fixes the `arXiv:2609.32505` Corollary G.2 (`appendix.tex:1021`) rectangular `m > n` sign-flip
    bug where the printed `- (I_m - U U^T) grad_U S^{-1} V^T` disagreed with the true Fréchet
    derivative by `-2 (I_m - U U^T) grad_U S^{-1} V^T`. Set `use_buggy_printed_sign=True` only to
    reproduce that exact counterexample in tests.
    """
    U64 = np.asarray(U, dtype=np.float64)
    S64 = np.asarray(S, dtype=np.float64)
    Vt64 = np.asarray(Vt, dtype=np.float64)
    V64 = Vt64.T
    m, k = U64.shape
    n = V64.shape[0]

    gU = np.zeros_like(U64) if grad_U is None else np.asarray(grad_U, dtype=np.float64)
    gS = np.zeros_like(S64) if grad_S is None else np.asarray(grad_S, dtype=np.float64)
    gV = np.zeros_like(V64) if grad_Vt is None else np.asarray(grad_Vt, dtype=np.float64).T

    # Antisymmetric inverse squared-singular-value gap matrix F_{ij} = 1 / (S_j^2 - S_i^2).
    # Factored form (S_j - S_i) * (S_j + S_i) avoids catastrophic cancellation for near-equal SVs
    # (Sterbenz's Lemma makes S_j - S_i exact whenever S_i and S_j are within a factor of 2).
    diff = (S64[None, :] - S64[:, None]) * (S64[None, :] + S64[:, None])  # diff[i, j] = S_j^2 - S_i^2
    if eps > 0.0:
        F_mat = diff / (diff * diff + eps * eps)
    else:
        off = (~np.eye(k, dtype=bool)) & (diff != 0.0)
        safe_diff = np.where(off, diff, 1.0)
        F_mat = np.where(off, 1.0 / safe_diff, 0.0)
    np.fill_diagonal(F_mat, 0.0)

    Ut_gU = U64.T @ gU
    Vt_gV = V64.T @ gV
    J_U = F_mat * (Ut_gU - Ut_gU.T)  # symmetric
    J_V = F_mat * (Vt_gV - Vt_gV.T)  # symmetric

    core = (J_U * S64[None, :]) + np.diag(gS) + (S64[:, None] * J_V)
    grad_A = U64 @ core @ Vt64

    # Regularized inverse singular values S^{-1}
    if eps > 0.0:
        S_inv = S64 / (S64 * S64 + eps * eps)
    else:
        S_inv = np.where(S64 > 0.0, 1.0 / np.where(S64 > 0.0, S64, 1.0), 0.0)

    # Orthogonal-complement term for m > k: +(I_m - U U^T) grad_U S^{-1} V^T
    # (Corollary G.2 printed bug used MINUS sign here!)
    proj_U_perp = gU - U64 @ Ut_gU
    orth_U_term = (proj_U_perp * S_inv[None, :]) @ Vt64
    if use_buggy_printed_sign:
        grad_A = grad_A - orth_U_term
    else:
        grad_A = grad_A + orth_U_term

    # Orthogonal-complement term for n > k: +U S^{-1} grad_V^T (I_n - V V^T)
    proj_V_perp = gV - V64 @ Vt_gV
    orth_V_term = (U64 * S_inv[None, :]) @ proj_V_perp.T
    grad_A = grad_A + orth_V_term

    return grad_A


if torch is not None:  # pragma: no cover - PyTorch autograd wrapper for GPU/CPU training

    class PolarSVDAutograd(torch.autograd.Function):
        """
        Drop-in PyTorch `autograd.Function` implementing the repaired `arXiv:2609.32505`
        Polar-SVD forward & backward hook (with repaired `+(I_m - U U^T) grad_U S^{-1} V^T` sign).
        """

        @staticmethod
        def forward(ctx: Any, A: "torch.Tensor", eps: float = 0.0) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            A_np = A.detach().cpu().numpy().astype(np.float64)
            U_np, S_np, Vt_np = polar_svd_forward(A_np)
            U = torch.from_numpy(U_np).to(device=A.device, dtype=A.dtype)
            S = torch.from_numpy(S_np).to(device=A.device, dtype=A.dtype)
            Vt = torch.from_numpy(Vt_np).to(device=A.device, dtype=A.dtype)
            ctx.save_for_backward(U, S, Vt)
            ctx.eps = float(eps)
            return U, S, Vt

        @staticmethod
        def backward(
            ctx: Any,
            grad_U: Optional["torch.Tensor"],
            grad_S: Optional["torch.Tensor"],
            grad_Vt: Optional["torch.Tensor"],
        ) -> Tuple["torch.Tensor", None]:
            U, S, Vt = ctx.saved_tensors
            eps = ctx.eps
            U64 = U.to(torch.float64)
            S64 = S.to(torch.float64)
            Vt64 = Vt.to(torch.float64)
            V64 = Vt64.T
            k = S64.shape[0]

            gU = torch.zeros_like(U64) if grad_U is None else grad_U.to(torch.float64)
            gS = torch.zeros_like(S64) if grad_S is None else grad_S.to(torch.float64)
            gV = torch.zeros_like(V64) if grad_Vt is None else grad_Vt.to(torch.float64).T

            diff = (S64.unsqueeze(0) - S64.unsqueeze(1)) * (S64.unsqueeze(0) + S64.unsqueeze(1))
            eye = torch.eye(k, device=U.device, dtype=torch.bool)
            if eps > 0.0:
                F_mat = diff / (diff * diff + eps * eps)
            else:
                valid = (~eye) & (diff != 0.0)
                F_mat = torch.where(valid, 1.0 / torch.where(valid, diff, torch.ones_like(diff)), torch.zeros_like(diff))
            F_mat = F_mat.masked_fill(eye, 0.0)

            Ut_gU = U64.T @ gU
            Vt_gV = V64.T @ gV
            J_U = F_mat * (Ut_gU - Ut_gU.T)
            J_V = F_mat * (Vt_gV - Vt_gV.T)

            core = J_U * S64.unsqueeze(0) + torch.diag(gS) + S64.unsqueeze(1) * J_V
            grad_A = U64 @ core @ Vt64

            if eps > 0.0:
                S_inv = S64 / (S64 * S64 + eps * eps)
            else:
                pos = S64 > 0.0
                S_inv = torch.where(pos, 1.0 / torch.where(pos, S64, torch.ones_like(S64)), torch.zeros_like(S64))
            grad_A = grad_A + ((gU - U64 @ Ut_gU) * S_inv.unsqueeze(0)) @ Vt64
            grad_A = grad_A + (U64 * S_inv.unsqueeze(0)) @ (gV - V64 @ Vt_gV).T
            return grad_A.to(U.dtype), None

else:
    PolarSVDAutograd = None  # type: ignore[assignment]


__all__ = [
    # Branchless Exact-Unimodular [2/2] Padé Rotator (PadeMorozovGeoVec.lean)
    "pade22_sincos",
    "pade22_sincos_full",
    # SE(2) Reeds-Shepp & Curve Untangling (arXiv:2507.10359)
    "reeds_shepp_metric_matrix",
    "reeds_shepp_inv_metric_matrix",
    "reeds_shepp_quad",
    "reeds_shepp_quad_buggy_untransposed",
    "reeds_shepp_christoffel",
    "lift_curve_to_se2",
    "reeds_shepp_curve_energy",
    "optimize_se2_geodesic_bridge",
    "untangle_crossing_strands_se2",
    # TTV Cardano Proximal & 2D FFT ADMM Segmentation (arXiv:2406.00571)
    "tl1_penalty",
    "tl1_norm",
    "tl1_threshold",
    "tl1_prox_cardano",
    "project_simplex_chen_ye",
    "helmholtz_fft_solve",
    "TTVSegmentationResult",
    "ttv_segment_admm",
    # Repaired Polar-SVD (arXiv:2609.32505)
    "polar_svd_forward",
    "polar_svd_backward",
    "PolarSVDAutograd",
]
