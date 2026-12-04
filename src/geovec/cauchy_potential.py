"""
Exact Closed-Form σ-Regularized Cauchy–Poisson Segment Potential Renderer (CP-Primitives).

Implements Theorem 1 from docs/MATH_FOUNDATIONS.md:
- Exact closed-form Double-Layer Potential (DLP) with linear jump g(s) = g_a + (g_b - g_a)(s/L)
  via single-atan2 + atanh cancellation-free formulas.
- Exact closed-form zero-net-charge Single-Layer Potential (SLP) for soft shading/glow.
- Exact subdivision invariance for all σ > 0, exact winding-number & Sokhotski–Plemelj jump
  as σ → 0+, C^∞ smoothness and global O(1/r) gradients everywhere.
- Supports chunked GPU rendering on arbitrarily high resolutions (infinite zoom, zero meshing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

INV_TWO_PI = 1.0 / (2.0 * math.pi)
INV_FOUR_PI = 1.0 / (4.0 * math.pi)


def eval_dlp_segments(
    query: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    sigma: torch.Tensor | float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Evaluate exact σ-regularized Double-Layer Potential of M oriented segments at P query points.

    Args:
        query: (P, 2) query coordinates in R^2
        a:     (M, 2) segment start points
        b:     (M, 2) segment end points
        g_a:   (M, C) jump c^+ - c^- at start point a
        g_b:   (M, C) jump c^+ - c^- at end point b
        sigma: scalar float or (M,) positive regularization altitude σ > 0

    Returns:
        u_dlp: (P, C) exact double-layer potential summed over all M segments
    """
    # Segment geometry: (M, 2)
    v = b - a
    L_sq = (v * v).sum(dim=-1)  # (M,)
    tiny = 1e-24 if a.dtype == torch.float64 else 1e-14
    L = torch.sqrt(L_sq + tiny)  # (M,)
    # Mask truly degenerate segments smoothly without perturbing finite-length subdivision additivity
    valid = (L_sq > tiny).to(a.dtype).unsqueeze(0)  # (1, M)

    tau = v / L.unsqueeze(-1)  # (M, 2)
    normal = torch.stack([-tau[:, 1], tau[:, 0]], dim=-1)  # (M, 2) left normal

    # Local coordinates of query points relative to each segment: (P, M)
    dx = query[:, 0:1] - a[:, 0].unsqueeze(0)  # (P, M)
    dy = query[:, 1:2] - a[:, 1].unsqueeze(0)  # (P, M)

    x_par = dx * tau[:, 0].unsqueeze(0) + dy * tau[:, 1].unsqueeze(0)
    y_perp = dx * normal[:, 0].unsqueeze(0) + dy * normal[:, 1].unsqueeze(0)

    if isinstance(sigma, (int, float)):
        sig_sq = float(sigma) ** 2
    else:
        sig_sq = (sigma * sigma).unsqueeze(0)  # (1, M)

    h_sq = y_perp * y_perp + sig_sq
    h = torch.sqrt(h_sq)  # strictly >= sigma > 0

    L_row = L.unsqueeze(0)  # (1, M)
    half_L = 0.5 * L_row
    u_m = half_L - x_par  # midpoint coordinate (L/2 - x_par)
    u_m_sq = u_m * u_m
    quarter_L_sq = 0.25 * L_sq.unsqueeze(0)

    # Single-atan2 exact subtended angle A ∈ (0, π), cancellation-free as L → 0
    A = torch.atan2(L_row * h, u_m_sq - quarter_L_sq + h_sq)

    # Exact symmetric log-ratio B = atanh(L * u_m / (u_m^2 + L^2/4 + h^2))
    D = u_m_sq + quarter_L_sq + h_sq
    ratio = torch.clamp((L_row * u_m) / D, min=-1.0 + 1e-7, max=1.0 - 1e-7)
    B = torch.atanh(ratio)

    # Constant (midpoint) kernel weight: (P, M)
    w_mid = (y_perp / h) * A * INV_TWO_PI * valid

    # Linear (antisymmetric) kernel weight: (y_perp / L) * (B - (u_m / h) * A) / (2π)
    # Note: for L << sqrt(D), Taylor expand B - (u_m/h)*A = -L^3 * u_m / (12 * D^2) + ...
    # Using exact formula with safe L division (float64 exact, float32 accurate for L >= 1e-4)
    w_lin = (y_perp / L_row) * (B - (u_m / h) * A) * INV_TWO_PI * valid

    g_mid = 0.5 * (g_a + g_b)  # (M, C)
    g_diff = g_b - g_a         # (M, C)

    # Matrix multiply sums over M segments in one GEMM!
    return w_mid @ g_mid + w_lin @ g_diff


def eval_slp_segments(
    query: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    m: torch.Tensor,
    sigma: torch.Tensor | float,
    zero_net_charge: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Evaluate exact σ-regularized Single-Layer Potential (soft shading/glow/volume light).

    Enforces zero net monopole charge ∑ m_k L_k = 0 by default so the far-field decays as O(1/|x|)
    and the potential is strictly independent of spatial scale units.

    Args:
        query: (P, 2)
        a, b:  (M, 2)
        m:     (M, C) monopole shading densities
        sigma: scalar or (M,) positive altitude σ > 0
    Returns:
        u_slp: (P, C)
    """
    v = b - a
    L_sq = (v * v).sum(dim=-1)
    tiny = 1e-24 if a.dtype == torch.float64 else 1e-14
    L = torch.sqrt(L_sq + tiny)
    valid = (L_sq > tiny).to(a.dtype).unsqueeze(0)

    if zero_net_charge:
        total_L = L.sum() + eps
        mean_m = (m * L.unsqueeze(-1)).sum(dim=0, keepdim=True) / total_L
        m_eff = m - mean_m
    else:
        m_eff = m

    tau = v / L.unsqueeze(-1)
    normal = torch.stack([-tau[:, 1], tau[:, 0]], dim=-1)

    dx = query[:, 0:1] - a[:, 0].unsqueeze(0)
    dy = query[:, 1:2] - a[:, 1].unsqueeze(0)
    x_par = dx * tau[:, 0].unsqueeze(0) + dy * tau[:, 1].unsqueeze(0)
    y_perp = dx * normal[:, 0].unsqueeze(0) + dy * normal[:, 1].unsqueeze(0)

    if isinstance(sigma, (int, float)):
        sig_sq = float(sigma) ** 2
    else:
        sig_sq = (sigma * sigma).unsqueeze(0)

    h_sq = y_perp * y_perp + sig_sq
    h = torch.sqrt(h_sq)

    L_row = L.unsqueeze(0)
    u0 = -x_par
    u1 = L_row - x_par
    u_m = 0.5 * L_row - x_par
    A = torch.atan2(L_row * h, u_m * u_m - 0.25 * L_sq.unsqueeze(0) + h_sq)

    r1_sq = u1 * u1 + h_sq
    r0_sq = u0 * u0 + h_sq

    # Exact integral: ∫_0^L ln((s - x_par)^2 + h^2) ds
    # = u1*ln(r1^2) - u0*ln(r0^2) - 2L + 2*h*A
    integral = u1 * torch.log(r1_sq) - u0 * torch.log(r0_sq) - 2.0 * L_row + 2.0 * h * A
    w_slp = (-INV_FOUR_PI) * integral * valid
    return w_slp @ m_eff


def eval_stroke_capsules(
    query: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    stroke_color: torch.Tensor,
    stroke_alpha: torch.Tensor,
    stroke_width: torch.Tensor,
    sigma: float,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Optional analytic anti-aliased stroke layer for crisp anime lineart on top of PDE shading.
    Returns (accumulated_color, total_alpha) for smooth alpha-over compositing.
    """
    v = b - a  # (M, 2)
    L_sq = (v * v).sum(dim=-1) + eps  # (M,)
    dx = query[:, 0:1] - a[:, 0].unsqueeze(0)
    dy = query[:, 1:2] - a[:, 1].unsqueeze(0)
    t = torch.clamp((dx * v[:, 0].unsqueeze(0) + dy * v[:, 1].unsqueeze(0)) / L_sq.unsqueeze(0), 0.0, 1.0)
    px = dx - t * v[:, 0].unsqueeze(0)
    py = dy - t * v[:, 1].unsqueeze(0)
    dist = torch.sqrt(px * px + py * py + 1e-10)

    w_eff = stroke_width.unsqueeze(0)
    sharp = max(sigma, 1e-3)
    cov = torch.sigmoid((w_eff - dist) / sharp) * torch.sigmoid(stroke_alpha).unsqueeze(0)  # (P, M)
    # Soft union alpha: 1 - prod(1 - cov)
    log_one_minus = torch.log(torch.clamp(1.0 - cov, min=1e-6))
    total_alpha = 1.0 - torch.exp(log_one_minus.sum(dim=-1, keepdim=True))  # (P, 1)
    weights = cov / (cov.sum(dim=-1, keepdim=True) + 1e-6)
    color = weights @ torch.sigmoid(stroke_color)
    return color, total_alpha


class CauchyPoissonRenderer(nn.Module):
    """
    Chunked GPU differentiable renderer for Cauchy–Poisson 1-Current fields.

    Supports:
      - Open or closed polylines of arbitrary vertex count (variable topology via masks/splitting)
      - Linear dipole jumps (DLP) + zero-net-charge monopole shading (SLP)
      - Per-curve learnable intrinsic sharpness σ_k coupled with global scale homotopy σ_global
      - Optional linear background gradient field u_bg(x) = c0 + c_x * x + c_y * y
      - Infinite-resolution evaluation at any (H, W) or arbitrary query point set.
    """

    def __init__(
        self,
        num_curves: int,
        pts_per_curve: int = 8,
        channels: int = 3,
        closed: bool = False,
        use_slp: bool = True,
        learn_per_curve_sigma: bool = True,
        init_sigma: float = 0.008,
        use_linear_bg: bool = True,
    ) -> None:
        super().__init__()
        self.num_curves = num_curves
        self.pts_per_curve = pts_per_curve
        self.channels = channels
        self.closed = closed
        self.use_slp = use_slp
        self.learn_per_curve_sigma = learn_per_curve_sigma
        self.use_linear_bg = use_linear_bg

        # Curve vertices in [-1, 1]^2: (K, V, 2)
        self.vertices = nn.Parameter(torch.zeros(num_curves, pts_per_curve, 2))
        # Per-vertex dipole jump density g ∈ R^C: (K, V, C)
        self.jumps = nn.Parameter(torch.zeros(num_curves, pts_per_curve, channels))

        n_seg = pts_per_curve if closed else (pts_per_curve - 1)
        self.segs_per_curve = n_seg
        if use_slp:
            # Per-segment monopole shading density: (K, S, C)
            self.monopoles = nn.Parameter(torch.zeros(num_curves, n_seg, channels))
        else:
            self.register_parameter("monopoles", None)

        if learn_per_curve_sigma:
            init_raw = math.log(math.expm1(max(init_sigma, 1e-4)))
            self.raw_sigma = nn.Parameter(torch.full((num_curves,), init_raw))
        else:
            self.register_parameter("raw_sigma", None)

        self.bg_const = nn.Parameter(torch.full((channels,), 0.5))
        if use_linear_bg:
            self.bg_grad = nn.Parameter(torch.zeros(2, channels))
        else:
            self.register_parameter("bg_grad", None)

    def get_segments(
        self,
        global_sigma: float = 0.005,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Flatten (K, V, ...) polylines into (M, ...) segment tensors."""
        verts = self.vertices
        jumps = self.jumps
        if self.closed:
            a = verts
            b = torch.roll(verts, shifts=-1, dims=1)
            g_a = jumps
            g_b = torch.roll(jumps, shifts=-1, dims=1)
        else:
            a = verts[:, :-1, :]
            b = verts[:, 1:, :]
            g_a = jumps[:, :-1, :]
            g_b = jumps[:, 1:, :]

        K, S = a.shape[0], a.shape[1]
        if self.raw_sigma is not None:
            per_curve_sig = F.softplus(self.raw_sigma) + 1e-4  # (K,)
            sig_eff = torch.sqrt(per_curve_sig * per_curve_sig + global_sigma * global_sigma)
            sig_seg = sig_eff.unsqueeze(1).expand(K, S).reshape(-1)
        else:
            sig_seg = torch.full((K * S,), max(global_sigma, 1e-5), device=verts.device, dtype=verts.dtype)

        m_seg = self.monopoles.reshape(K * S, self.channels) if self.monopoles is not None else None

        a_flat = a.reshape(K * S, 2)
        b_flat = b.reshape(K * S, 2)
        ga_flat = g_a.reshape(K * S, self.channels)
        gb_flat = g_b.reshape(K * S, self.channels)

        if active_mask is not None:
            seg_mask = active_mask.unsqueeze(1).expand(K, S).reshape(-1)
            a_flat = a_flat[seg_mask]
            b_flat = b_flat[seg_mask]
            ga_flat = ga_flat[seg_mask]
            gb_flat = gb_flat[seg_mask]
            sig_seg = sig_seg[seg_mask]
            if m_seg is not None:
                m_seg = m_seg[seg_mask]

        return a_flat, b_flat, ga_flat, gb_flat, m_seg, sig_seg

    def eval_points(
        self,
        query: torch.Tensor,
        global_sigma: float = 0.005,
        chunk_size: int = 4096,
        active_mask: Optional[torch.Tensor] = None,
        clamp_output: bool = False,
    ) -> torch.Tensor:
        """Evaluate the full Cauchy–Poisson potential field at arbitrary 2D query points (P, 2)."""
        a, b, g_a, g_b, m, sig = self.get_segments(global_sigma=global_sigma, active_mask=active_mask)
        P = query.shape[0]
        outs = []
        for start in range(0, P, chunk_size):
            q = query[start : start + chunk_size]
            u = self.bg_const.unsqueeze(0).expand(q.shape[0], -1)
            if self.bg_grad is not None:
                u = u + q @ self.bg_grad
            if a.shape[0] > 0:
                u = u + eval_dlp_segments(q, a, b, g_a, g_b, sig)
                if m is not None:
                    u = u + eval_slp_segments(q, a, b, m, sig, zero_net_charge=True)
            outs.append(u)
        res = torch.cat(outs, dim=0)
        if clamp_output:
            res = torch.clamp(res, 0.0, 1.0)
        return res

    def render_image(
        self,
        height: int,
        width: int,
        global_sigma: float = 0.005,
        chunk_size: int = 8192,
        active_mask: Optional[torch.Tensor] = None,
        clamp_output: bool = False,
        x_range: Tuple[float, float] = (-1.0, 1.0),
        y_range: Tuple[float, float] = (-1.0, 1.0),
    ) -> torch.Tensor:
        """Render the vector field at arbitrary resolution (H, W, C) — supports infinite zoom via x_range/y_range!"""
        device = self.vertices.device
        dtype = self.vertices.dtype
        ys = torch.linspace(y_range[0], y_range[1], height, device=device, dtype=dtype)
        xs = torch.linspace(x_range[0], x_range[1], width, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        query = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        img = self.eval_points(
            query,
            global_sigma=global_sigma,
            chunk_size=chunk_size,
            active_mask=active_mask,
            clamp_output=clamp_output,
        )
        return img.reshape(height, width, self.channels)

    def parameter_count_summary(self) -> dict:
        """Report compact vector payload size (for fair compression comparison vs SVG tokens/bytes)."""
        n_verts = self.vertices.numel()
        n_jumps = self.jumps.numel()
        n_mono = self.monopoles.numel() if self.monopoles is not None else 0
        n_sig = self.raw_sigma.numel() if self.raw_sigma is not None else 0
        n_bg = self.bg_const.numel() + (self.bg_grad.numel() if self.bg_grad is not None else 0)
        total_floats = n_verts + n_jumps + n_mono + n_sig + n_bg
        return {
            "num_curves": self.num_curves,
            "pts_per_curve": self.pts_per_curve,
            "total_segments": self.num_curves * self.segs_per_curve,
            "total_floats": total_floats,
            "fp16_bytes": total_floats * 2,
        }


@dataclass
class PolylineField:
    """Lightweight immutable container for exporting / serializing CP-Vector scenes."""
    vertices: torch.Tensor   # (K, V, 2)
    jumps: torch.Tensor      # (K, V, C)
    monopoles: Optional[torch.Tensor]  # (K, S, C)
    sigmas: torch.Tensor     # (K,)
    bg_const: torch.Tensor   # (C,)
    bg_grad: Optional[torch.Tensor]    # (2, C)
    closed: bool = False
