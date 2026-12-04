"""
CPVF-v2: Unified 3-Strata Vortex-Free Cauchy–Poisson–Ink Vector Field.

Built directly from our first-principles integration-by-parts theorem:
  ∫_Γ (g(ζ)/(ζ - z)) dζ = [g(ζ) ln(ζ - z)]_{∂Γ} - ∫_Γ g'(ζ) ln(ζ - z) dζ.

Enforcing g ∈ H_0^1(Γ) (g(v_0) = g(v_{V-1}) = 0) on open curves makes the endpoint
branch-cut/vortex boundary term VANISH IDENTICALLY, eliminating all triangular pinwheel
artifacts! Combining the three exact geometric measure strata of human illustration:

  - Stratum 0 (Closed 1-Cycles, ∂Γ = ∅):
      Closed Jordan loops with exact σ-winding DLP (enclosed regions: eyes, face, hair blocks).
  - Stratum 1 (Open H_0^1 Harmonic Shading Currents, g|_{∂Γ} = 0):
      Vortex-free open dipole + zero-net-charge monopole curves (smooth anime shading, rim light).
  - Stratum 2 (1D H^1 Ink-Stroke Capsules):
      Analytic anti-aliased variable-width ink strokes (razor-sharp eyelashes, pupils, lineart)
      composited smoothly over the continuous PDE shading canvas.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cauchy_potential import eval_dlp_segments, eval_slp_segments
from .curvature_flow import discrete_csf_step, spawn_curve_from_residual_image
from .pullback_optim import compute_psnr, compute_ssim, image_grad_loss


def eval_ink_strokes_batched(
    query: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    color_a: torch.Tensor,
    color_b: torch.Tensor,
    width_a: torch.Tensor,
    width_b: torch.Tensor,
    alpha: torch.Tensor,
    sigma: float,
    segs_per_curve: int = 1,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact analytic anti-aliased variable-width ink stroke capsules (Stratum 2).
    When `segs_per_curve > 1`, computes exact curve-level coverage via max over segments
    of each curve (= exact min Euclidean distance d(x, Γ) = min_s d(x, e_s)!),
    COMPLETELY ELIMINATING overlapping-joint circular bead artifacts!
    """
    v = b - a  # (M, 2)
    L_sq = (v * v).sum(dim=-1) + eps  # (M,)
    dx = query[:, 0:1] - a[:, 0].unsqueeze(0)
    dy = query[:, 1:2] - a[:, 1].unsqueeze(0)
    t = torch.clamp((dx * v[:, 0].unsqueeze(0) + dy * v[:, 1].unsqueeze(0)) / L_sq.unsqueeze(0), 0.0, 1.0)
    px = dx - t * v[:, 0].unsqueeze(0)
    py = dy - t * v[:, 1].unsqueeze(0)
    dist = torch.sqrt(px * px + py * py + 1e-10)  # (P, M)

    w_t = (1.0 - t) * width_a.unsqueeze(0) + t * width_b.unsqueeze(0)
    sharp = max(sigma, 0.0012)
    cov_seg = torch.sigmoid((w_t - dist) / sharp) * alpha.unsqueeze(0)  # (P, M)

    P, M = cov_seg.shape
    c_mid = 0.5 * (color_a + color_b)  # (M, C)

    if segs_per_curve > 1 and (M % segs_per_curve == 0):
        K = M // segs_per_curve
        # Exact curve-level max coverage = exact min distance to curve -> ZERO joint beading!
        cov_k, best_s = cov_seg.view(P, K, segs_per_curve).max(dim=-1)  # (P, K), (P, K)
        total_alpha = 1.0 - torch.exp(torch.log(torch.clamp(1.0 - cov_k, min=1e-6)).sum(dim=-1, keepdim=True))
        # Gather color of closest segment per curve cleanly via softmax weights within curve
        seg_w = cov_seg.view(P, K, segs_per_curve)
        # Weight each segment proportionally to cov_seg^2 inside curve so closest segment dominates smoothly
        sw = seg_w * seg_w
        c_k = (sw.unsqueeze(-1) * c_mid.view(1, K, segs_per_curve, -1)).sum(dim=2) / (sw.sum(dim=2, keepdim=True) + 1e-8)
        w_k = cov_k / (cov_k.sum(dim=-1, keepdim=True) + 1e-6)
        color = (w_k.unsqueeze(-1) * c_k).sum(dim=1)
        return color, total_alpha

    total_alpha = 1.0 - torch.exp(torch.log(torch.clamp(1.0 - cov_seg, min=1e-6)).sum(dim=-1, keepdim=True))
    w_norm = cov_seg / (cov_seg.sum(dim=-1, keepdim=True) + 1e-6)
    color = w_norm @ c_mid
    return color, total_alpha


class UnifiedStrataRenderer(nn.Module):
    """
    3-Strata Vortex-Free Cauchy–Poisson–Ink Vector Field Renderer:
      - `n_closed`: Stratum 0 closed Jordan loops (exact winding regions, zero endpoints)
      - `n_open`:   Stratum 1 open H_0^1 harmonic curves (strictly g(0)=g(L)=0, zero vortices!)
      - `n_ink`:    Stratum 2 variable-width tapered ink strokes (anime lineart & eye detail)
    """

    def __init__(
        self,
        n_closed: int = 40,
        n_open: int = 60,
        n_ink: int = 50,
        pts_per_curve: int = 8,
        channels: int = 3,
    ) -> None:
        super().__init__()
        self.n_closed = n_closed
        self.n_open = n_open
        self.n_ink = n_ink
        self.pts_per_curve = pts_per_curve
        self.channels = channels

        # Background linear field
        self.bg_const = nn.Parameter(torch.full((channels,), 0.5))
        self.bg_grad = nn.Parameter(torch.zeros(2, channels))

        # Stratum 0: Closed Jordan loops (constant + smooth cyclic jump, zero open endpoints)
        self.closed_verts = nn.Parameter(torch.zeros(n_closed, pts_per_curve, 2))
        self.closed_jumps = nn.Parameter(torch.zeros(n_closed, pts_per_curve, channels))
        self.closed_raw_sig = nn.Parameter(torch.full((n_closed,), math.log(math.expm1(0.008))))

        # Stratum 1: Open H_0^1 harmonic curves (interior vertices carry jump; endpoints strictly 0!)
        self.open_verts = nn.Parameter(torch.zeros(n_open, pts_per_curve, 2))
        self.open_interior_jumps = nn.Parameter(torch.zeros(n_open, pts_per_curve - 2, channels))
        self.open_monopoles = nn.Parameter(torch.zeros(n_open, pts_per_curve - 1, channels))
        self.open_raw_sig = nn.Parameter(torch.full((n_open,), math.log(math.expm1(0.020))))

        # Stratum 2: Variable-width tapered ink strokes (for eyes, eyelashes, fine lineart)
        self.ink_verts = nn.Parameter(torch.zeros(n_ink, pts_per_curve, 2))
        self.ink_raw_colors = nn.Parameter(torch.zeros(n_ink, pts_per_curve, channels))
        self.ink_raw_widths = nn.Parameter(torch.full((n_ink, pts_per_curve), -4.2))  # ~0.008 width
        self.ink_raw_alpha = nn.Parameter(torch.full((n_ink,), -1.2))

    def _get_open_h01_jumps(self) -> torch.Tensor:
        """Structurally enforce exact Dirichlet BC g(v_0) = g(v_{V-1}) = 0 (zero endpoint vortices!)."""
        zeros = torch.zeros(self.n_open, 1, self.channels, device=self.open_verts.device, dtype=self.open_verts.dtype)
        return torch.cat([zeros, self.open_interior_jumps, zeros], dim=1)

    def render_image(
        self,
        height: int,
        width: int,
        global_sigma: float = 0.004,
        chunk_size: int = 8192,
        active_closed: Optional[torch.Tensor] = None,
        active_open: Optional[torch.Tensor] = None,
        active_ink: Optional[torch.Tensor] = None,
        x_range: Tuple[float, float] = (-1.0, 1.0),
        y_range: Tuple[float, float] = (-1.0, 1.0),
    ) -> torch.Tensor:
        device = self.bg_const.device
        dtype = self.bg_const.dtype
        ys = torch.linspace(y_range[0], y_range[1], height, device=device, dtype=dtype)
        xs = torch.linspace(x_range[0], x_range[1], width, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        query = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

        # Prepare Stratum 0 segments (closed loops)
        ca = self.closed_verts
        cb = torch.roll(self.closed_verts, shifts=-1, dims=1)
        cga = self.closed_jumps
        cgb = torch.roll(self.closed_jumps, shifts=-1, dims=1)
        csig = torch.sqrt((F.softplus(self.closed_raw_sig) + 1e-4) ** 2 + global_sigma ** 2)
        csig = csig.unsqueeze(1).expand(self.n_closed, self.pts_per_curve)
        if active_closed is not None:
            ca, cb, cga, cgb, csig = ca[active_closed], cb[active_closed], cga[active_closed], cgb[active_closed], csig[active_closed]
        ca, cb = ca.reshape(-1, 2), cb.reshape(-1, 2)
        cga, cgb = cga.reshape(-1, self.channels), cgb.reshape(-1, self.channels)
        csig = csig.reshape(-1)

        # Prepare Stratum 1 segments (vortex-free H_0^1 open curves)
        ojumps = self._get_open_h01_jumps()
        oa, ob = self.open_verts[:, :-1, :], self.open_verts[:, 1:, :]
        oga, ogb = ojumps[:, :-1, :], ojumps[:, 1:, :]
        om = self.open_monopoles
        osig = torch.sqrt((F.softplus(self.open_raw_sig) + 1e-4) ** 2 + global_sigma ** 2)
        osig = osig.unsqueeze(1).expand(self.n_open, self.pts_per_curve - 1)
        if active_open is not None:
            oa, ob, oga, ogb, om, osig = oa[active_open], ob[active_open], oga[active_open], ogb[active_open], om[active_open], osig[active_open]
        oa, ob = oa.reshape(-1, 2), ob.reshape(-1, 2)
        oga, ogb = oga.reshape(-1, self.channels), ogb.reshape(-1, self.channels)
        om = om.reshape(-1, self.channels)
        osig = osig.reshape(-1)

        # Combine DLP segments for single-pass evaluation
        all_a = torch.cat([ca, oa], dim=0)
        all_b = torch.cat([cb, ob], dim=0)
        all_ga = torch.cat([cga, oga], dim=0)
        all_gb = torch.cat([cgb, ogb], dim=0)
        all_sig = torch.cat([csig, osig], dim=0)

        # Prepare Stratum 2 segments (ink strokes)
        ia, ib = self.ink_verts[:, :-1, :], self.ink_verts[:, 1:, :]
        icol = torch.sigmoid(self.ink_raw_colors)
        ica, icb = icol[:, :-1, :], icol[:, 1:, :]
        iw = F.softplus(self.ink_raw_widths) * 0.03 + 0.0015
        iwa, iwb = iw[:, :-1], iw[:, 1:]
        ialpha = torch.sigmoid(self.ink_raw_alpha).unsqueeze(1).expand(self.n_ink, self.pts_per_curve - 1)
        if active_ink is not None:
            ia, ib, ica, icb, iwa, iwb, ialpha = (
                ia[active_ink], ib[active_ink], ica[active_ink], icb[active_ink],
                iwa[active_ink], iwb[active_ink], ialpha[active_ink]
            )
        ia, ib = ia.reshape(-1, 2), ib.reshape(-1, 2)
        ica, icb = ica.reshape(-1, self.channels), icb.reshape(-1, self.channels)
        iwa, iwb, ialpha = iwa.reshape(-1), iwb.reshape(-1), ialpha.reshape(-1)

        outs = []
        P = query.shape[0]
        for start in range(0, P, chunk_size):
            q = query[start : start + chunk_size]
            u = self.bg_const.unsqueeze(0) + q @ self.bg_grad
            if all_a.shape[0] > 0:
                u = u + eval_dlp_segments(q, all_a, all_b, all_ga, all_gb, all_sig)
            if oa.shape[0] > 0:
                u = u + eval_slp_segments(q, oa, ob, om, osig, zero_net_charge=True)
            if ia.shape[0] > 0:
                ink_c, ink_a = eval_ink_strokes_batched(q, ia, ib, ica, icb, iwa, iwb, ialpha, sigma=global_sigma)
                u = (1.0 - ink_a) * u + ink_a * ink_c
            outs.append(u)

        return torch.cat(outs, dim=0).reshape(height, width, self.channels)

    def parameter_count_summary(self) -> dict:
        total_floats = sum(p.numel() for p in self.parameters())
        return {
            "n_closed": self.n_closed,
            "n_open_h01": self.n_open,
            "n_ink": self.n_ink,
            "total_curves": self.n_closed + self.n_open + self.n_ink,
            "total_floats": total_floats,
            "fp16_kb": round(total_floats * 2 / 1024.0, 2),
        }


def fit_unified_strata_image(
    target_img: torch.Tensor,
    n_closed: int = 45,
    n_open: int = 55,
    n_ink: int = 50,
    pts_per_curve: int = 8,
    total_steps: int = 1000,
    sigma_start: float = 0.055,
    sigma_end: float = 0.0028,
) -> Tuple[UnifiedStrataRenderer, List[Dict]]:
    """
    Staged 3-Strata Fitting Schedule matching human drawing order:
      - Stage 1 (0%–35%): Spawn Stratum 0 (Closed Regions) + Stratum 1 (Open H_0^1 Shading)
      - Stage 2 (35%–70%): Spawn Stratum 2 (Crisp Ink Lineart & Eye Detail) on high-frequency residuals
      - Stage 3 (70%–100%): Joint polishing with cosine LR decay down to razor-sharp σ_end.
    """
    H, W, C = target_img.shape
    device = target_img.device
    model = UnifiedStrataRenderer(n_closed=n_closed, n_open=n_open, n_ink=n_ink, pts_per_curve=pts_per_curve, channels=C).to(device)

    act_c = torch.zeros(n_closed, dtype=torch.bool, device=device)
    act_o = torch.zeros(n_open, dtype=torch.bool, device=device)
    act_i = torch.zeros(n_ink, dtype=torch.bool, device=device)
    cnt_c = cnt_o = cnt_i = 0

    with torch.no_grad():
        model.bg_const.copy_(target_img.mean(dim=(0, 1)))
        # Seed 10 closed + 10 open curves immediately
        for _ in range(min(10, n_closed)):
            cur = model.render_image(H, W, global_sigma=sigma_start, active_closed=act_c, active_open=act_o, active_ink=act_i)
            v, g = spawn_curve_from_residual_image(target_img - cur, target_img, pts_per_curve=pts_per_curve, radius=0.22, closed=True)
            model.closed_verts.data[cnt_c].copy_(v)
            model.closed_jumps.data[cnt_c].copy_(g)
            act_c[cnt_c] = True
            cnt_c += 1
        for _ in range(min(10, n_open)):
            cur = model.render_image(H, W, global_sigma=sigma_start, active_closed=act_c, active_open=act_o, active_ink=act_i)
            v, g = spawn_curve_from_residual_image(target_img - cur, target_img, pts_per_curve=pts_per_curve, radius=0.24, closed=False)
            model.open_verts.data[cnt_o].copy_(v)
            model.open_interior_jumps.data[cnt_o].copy_(g[1:-1])
            act_o[cnt_o] = True
            cnt_o += 1

    geom_params = [model.closed_verts, model.open_verts, model.ink_verts]
    attr_params = [
        model.bg_const, model.bg_grad,
        model.closed_jumps, model.closed_raw_sig,
        model.open_interior_jumps, model.open_monopoles, model.open_raw_sig,
        model.ink_raw_colors, model.ink_raw_widths, model.ink_raw_alpha,
    ]
    opt = torch.optim.Adam([
        {"params": geom_params, "lr": 0.016},
        {"params": attr_params, "lr": 0.035},
    ])

    # Precompute birth schedule
    c_steps = set(int(round(s)) for s in torch.linspace(20, int(0.45 * total_steps), max(1, n_closed - cnt_c)).tolist()) if n_closed > cnt_c else set()
    o_steps = set(int(round(s)) for s in torch.linspace(25, int(0.55 * total_steps), max(1, n_open - cnt_o)).tolist()) if n_open > cnt_o else set()
    i_steps = set(int(round(s)) for s in torch.linspace(int(0.28 * total_steps), int(0.75 * total_steps), max(1, n_ink - cnt_i)).tolist()) if n_ink > cnt_i else set()

    history = []
    for step in range(1, total_steps + 1):
        frac = (step - 1) / max(total_steps - 1, 1)
        sigma_t = sigma_start * ((sigma_end / sigma_start) ** frac)
        if frac > 0.70:
            decay = 0.5 * (1.0 + math.cos(math.pi * (frac - 0.70) / 0.30))
            opt.param_groups[0]["lr"] = 0.016 * (0.12 + 0.88 * decay)
            opt.param_groups[1]["lr"] = 0.035 * (0.15 + 0.85 * decay)

        # Trans-dimensional births across the 3 strata
        with torch.no_grad():
            if step in c_steps and cnt_c < n_closed:
                cur = model.render_image(H, W, global_sigma=sigma_t, active_closed=act_c, active_open=act_o, active_ink=act_i)
                v, g = spawn_curve_from_residual_image(target_img - cur, target_img, pts_per_curve=pts_per_curve, radius=0.16 * (1.0 - 0.5 * frac), closed=True)
                model.closed_verts.data[cnt_c].copy_(v)
                model.closed_jumps.data[cnt_c].copy_(g)
                act_c[cnt_c] = True
                cnt_c += 1
            if step in o_steps and cnt_o < n_open:
                cur = model.render_image(H, W, global_sigma=sigma_t, active_closed=act_c, active_open=act_o, active_ink=act_i)
                v, g = spawn_curve_from_residual_image(target_img - cur, target_img, pts_per_curve=pts_per_curve, radius=0.20 * (1.0 - 0.5 * frac), closed=False)
                model.open_verts.data[cnt_o].copy_(v)
                model.open_interior_jumps.data[cnt_o].copy_(g[1:-1])
                act_o[cnt_o] = True
                cnt_o += 1
            if step in i_steps and cnt_i < n_ink:
                cur = model.render_image(H, W, global_sigma=sigma_t, active_closed=act_c, active_open=act_o, active_ink=act_i)
                res = target_img - cur
                # Spawn ink stroke at sharpest high-frequency residual peak!
                v, _ = spawn_curve_from_residual_image(res, target_img, pts_per_curve=pts_per_curve, radius=0.11 * (1.0 - 0.45 * frac), closed=False)
                # Sample actual target color along the spawned ink stroke
                grid = v.view(1, 1, pts_per_curve, 2)
                samp = F.grid_sample(target_img.permute(2, 0, 1).unsqueeze(0), grid, align_corners=True)[0, :, 0, :].T.clamp(0.02, 0.98)
                model.ink_verts.data[cnt_i].copy_(v)
                model.ink_raw_colors.data[cnt_i].copy_(torch.logit(samp))
                model.ink_raw_alpha.data[cnt_i] = 0.6
                act_i[cnt_i] = True
                cnt_i += 1

        opt.zero_grad(set_to_none=True)
        pred = model.render_image(H, W, global_sigma=sigma_t, active_closed=act_c, active_open=act_o, active_ink=act_i)
        loss_pix = F.mse_loss(pred, target_img) + 0.15 * F.l1_loss(pred, target_img)
        loss_edge = 0.22 * image_grad_loss(pred, target_img)

        # Elastic curvature smoothness across all 3 strata
        def _curve_reg(verts: torch.Tensor, mask: torch.Tensor, closed: bool) -> torch.Tensor:
            if not mask.any():
                return torch.tensor(0.0, device=device)
            v = verts[mask]
            if closed:
                d2 = torch.roll(v, -1, dims=1) - 2.0 * v + torch.roll(v, 1, dims=1)
                d1 = torch.roll(v, -1, dims=1) - v
            else:
                d2 = v[:, 2:, :] - 2.0 * v[:, 1:-1, :] + v[:, :-2, :]
                d1 = v[:, 1:, :] - v[:, :-1, :]
            seg_l = torch.sqrt((d1 * d1).sum(dim=-1) + 1e-8)
            return (d2 * d2).mean() + 0.5 * ((seg_l - seg_l.mean(dim=-1, keepdim=True)) ** 2).mean()

        loss_geom = 5e-4 * (_curve_reg(model.closed_verts, act_c, True) + _curve_reg(model.open_verts, act_o, False) + _curve_reg(model.ink_verts, act_i, False))
        loss_amp = 1e-4 * (model.closed_jumps[act_c].pow(2).mean() + model.open_interior_jumps[act_o].pow(2).mean())
        loss = loss_pix + loss_edge + loss_geom + loss_amp
        loss.backward()

        for g_p, m_p in [(model.closed_verts, act_c), (model.open_verts, act_o), (model.ink_verts, act_i)]:
            if g_p.grad is not None:
                g_p.grad[~m_p] = 0.0
        torch.nn.utils.clip_grad_norm_(geom_params, 1.0)
        opt.step()

        with torch.no_grad():
            model.closed_verts.clamp_(-1.15, 1.15)
            model.open_verts.clamp_(-1.15, 1.15)
            model.ink_verts.clamp_(-1.15, 1.15)

        if step == 1 or step % 200 == 0 or step == total_steps:
            with torch.no_grad():
                history.append({
                    "step": step,
                    "active": (cnt_c, cnt_o, cnt_i),
                    "psnr": round(compute_psnr(pred, target_img), 3),
                    "ssim": round(compute_ssim(pred, target_img), 4),
                })

    return model, history
