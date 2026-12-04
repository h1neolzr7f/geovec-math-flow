"""
Pillar IV: Visual Pullback Metric Preconditioning & Coarse-to-Fine Trans-Dimensional CP-Vector Solver.

Combines all five pillars into a unified, mesh-free inverse vectorization & optimization engine:
  1. Exact closed-form σ-regularized Cauchy–Poisson Potential Renderer (DLP + zero-mean SLP)
  2. Multi-scale Homotopy σ(t): coarse global attraction -> razor-sharp edges
  3. Trans-Dimensional Birth/Split (PDMP jumps): dynamically spawns curves on maximum residual peaks
  4. Curvature-flow / SRVF elastic regularization: prevents cusps & self-intersections
  5. Visual Pullback Metric (Hutchinson Fisher / JVP diagonal) preconditioning: stabilizes ill-conditioned
     rendering Jacobians so sharp handles never explode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .cauchy_potential import CauchyPoissonRenderer
from .curvature_flow import discrete_csf_step, spawn_curve_from_residual_image


def compute_hutchinson_pullback_diag(
    model: CauchyPoissonRenderer,
    query: torch.Tensor,
    global_sigma: float,
    active_mask: Optional[torch.Tensor] = None,
    num_probes: int = 2,
) -> torch.Tensor:
    """
    Estimate diagonal of the Visual Pullback Riemannian Metric G_ii = E[ (∂ <R(γ), v> / ∂ γ_i)^2 ]
    for vertex parameters using Rademacher Hutchinson probes.
    """
    diag_acc = torch.zeros_like(model.vertices)
    for _ in range(num_probes):
        pred = model.eval_points(query, global_sigma=global_sigma, chunk_size=4096, active_mask=active_mask)
        probe = torch.randint(0, 2, pred.shape, device=pred.device, dtype=pred.dtype) * 2.0 - 1.0
        scalar = (pred * probe).sum() / math.sqrt(float(pred.numel()))
        grad_v = torch.autograd.grad(scalar, model.vertices, retain_graph=False, create_graph=False)[0]
        diag_acc = diag_acc + grad_v * grad_v
    return diag_acc / float(num_probes)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.clamp(0.0, 1.0), target.clamp(0.0, 1.0)).item()
    if mse <= 1e-12:
        return 100.0
    return -10.0 * math.log10(mse)


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    """Fast GPU SSIM on (H, W, C) images in [0, 1]."""
    x = pred.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
    y = target.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)
    C = x.shape[1]
    pad = window_size // 2
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_x * mu_y
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-12
    )
    return float(ssim_map.mean().item())


def image_grad_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sobel/finite-difference edge-preserving gradient loss for crisp anime lineart."""
    dx_p = pred[:, 1:, :] - pred[:, :-1, :]
    dx_t = target[:, 1:, :] - target[:, :-1, :]
    dy_p = pred[1:, :, :] - pred[:-1, :, :]
    dy_t = target[1:, :, :] - target[:-1, :, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)


def fit_cp_vector_image(
    target_img: torch.Tensor,
    max_curves: int = 80,
    init_curves: int = 16,
    pts_per_curve: int = 8,
    total_steps: int = 900,
    sigma_start: float = 0.06,
    sigma_end: float = 0.004,
    use_slp: bool = True,
    use_pullback_precond: bool = True,
    closed: bool = False,
    lr_verts: float = 0.018,
    lr_colors: float = 0.035,
    birth_interval: int = 45,
    csf_reg_weight: float = 5e-4,
    grad_loss_weight: float = 0.15,
    log_every: int = 150,
) -> Tuple[CauchyPoissonRenderer, List[Dict]]:
    """
    Fit a Cauchy–Poisson 1-Current field to a target (H, W, 3) image in [0, 1] using:
      - Progressive Trans-Dimensional Birth (PDMP jumps from `init_curves` up to `max_curves`)
      - Exponential Scale Homotopy σ(t) from `sigma_start` down to `sigma_end`
      - Curvature-flow smoothness regularization + Visual Pullback Metric preconditioning.
    """
    H, W, C = target_img.shape
    device = target_img.device
    dtype = target_img.dtype

    model = CauchyPoissonRenderer(
        num_curves=max_curves,
        pts_per_curve=pts_per_curve,
        channels=C,
        closed=closed,
        use_slp=use_slp,
        learn_per_curve_sigma=True,
        init_sigma=0.012,
        use_linear_bg=True,
    ).to(device=device, dtype=dtype)

    # Initialize background to image mean
    with torch.no_grad():
        model.bg_const.copy_(target_img.mean(dim=(0, 1)))
        # Spawn initial `init_curves` progressively on residual peaks
        active_count = 0
        active_mask = torch.zeros(max_curves, dtype=torch.bool, device=device)
        for k in range(min(init_curves, max_curves)):
            cur_img = model.render_image(H, W, global_sigma=sigma_start, active_mask=active_mask)
            res = target_img - cur_img
            v_new, g_new = spawn_curve_from_residual_image(
                res, target_img, pts_per_curve=pts_per_curve, radius=0.22, closed=closed
            )
            model.vertices.data[k].copy_(v_new)
            model.jumps.data[k].copy_(g_new)
            active_mask[k] = True
            active_count += 1

    # Parameter groups
    color_params = [model.jumps, model.bg_const]
    if model.bg_grad is not None:
        color_params.append(model.bg_grad)
    if model.monopoles is not None:
        color_params.append(model.monopoles)
    if model.raw_sigma is not None:
        color_params.append(model.raw_sigma)

    opt = torch.optim.Adam(
        [
            {"params": [model.vertices], "lr": lr_verts},
            {"params": color_params, "lr": lr_colors},
        ]
    )

    # Precompute full image grid
    ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    full_query = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

    history: List[Dict] = []
    pullback_ema = torch.ones_like(model.vertices)
    # Schedule births so we reach max_curves by 65% of total_steps, leaving 35% for fine polishing
    birth_end_step = int(0.65 * total_steps)
    curves_to_birth = max(0, max_curves - active_count)
    if curves_to_birth > 0:
        birth_steps = set(
            int(round(s))
            for s in torch.linspace(birth_interval, max(birth_interval, birth_end_step), steps=curves_to_birth).tolist()
        )
    else:
        birth_steps = set()

    for step in range(1, total_steps + 1):
        frac = (step - 1) / max(total_steps - 1, 1)
        # Exponential homotopy σ(t)
        sigma_t = sigma_start * ((sigma_end / sigma_start) ** frac)

        # Cosine LR decay in last 35%
        if frac > 0.65:
            decay = 0.5 * (1.0 + math.cos(math.pi * (frac - 0.65) / 0.35))
            opt.param_groups[0]["lr"] = lr_verts * (0.12 + 0.88 * decay)
            opt.param_groups[1]["lr"] = lr_colors * (0.15 + 0.85 * decay)

        # Trans-Dimensional Birth jump on residual peak
        if step in birth_steps and active_count < max_curves:
            with torch.no_grad():
                pred_now = model.render_image(H, W, global_sigma=sigma_t, active_mask=active_mask)
                res = target_img - pred_now
                # Shrink newly born curve radius progressively as scale sharpens
                rad = 0.20 * (1.0 - 0.65 * frac)
                v_new, g_new = spawn_curve_from_residual_image(
                    res, target_img, pts_per_curve=pts_per_curve, radius=rad, closed=closed
                )
                model.vertices.data[active_count].copy_(v_new)
                model.jumps.data[active_count].copy_(g_new)
                if model.monopoles is not None:
                    model.monopoles.data[active_count].zero_()
                active_mask[active_count] = True
                active_count += 1

        # Refresh visual pullback diagonal metric periodically
        if use_pullback_precond and (step == 1 or step % 40 == 0):
            # Subsample query points for fast Hutchinson probe
            sub_idx = torch.randperm(full_query.shape[0], device=device)[:2048]
            g_diag = compute_hutchinson_pullback_diag(
                model, full_query[sub_idx], global_sigma=sigma_t, active_mask=active_mask, num_probes=2
            )
            pullback_ema = 0.7 * pullback_ema + 0.3 * (g_diag + 1e-2)

        opt.zero_grad(set_to_none=True)
        pred_img = model.render_image(H, W, global_sigma=sigma_t, active_mask=active_mask)

        loss_pix = F.mse_loss(pred_img, target_img) + 0.15 * F.l1_loss(pred_img, target_img)
        loss_edge = image_grad_loss(pred_img, target_img)

        # Smooth elastic / CSF curvature regularizer on active curves (prevents kinks & loops)
        active_verts = model.vertices[active_mask]
        d2 = active_verts[:, 2:, :] - 2.0 * active_verts[:, 1:-1, :] + active_verts[:, :-2, :]
        # Also discourage ultra-tiny degenerate or wildly stretched segments
        d1 = active_verts[:, 1:, :] - active_verts[:, :-1, :]
        seg_l = torch.sqrt((d1 * d1).sum(dim=-1) + 1e-8)
        len_var = ((seg_l - seg_l.mean(dim=-1, keepdim=True)) ** 2).mean()
        loss_geom = (d2 * d2).mean() + 0.5 * len_var

        # Mild jump/monopole L2 regularizer to prevent opposite-curve blowup
        loss_amp = 1e-4 * (model.jumps[active_mask] ** 2).mean()
        if model.monopoles is not None:
            loss_amp = loss_amp + 2e-4 * (model.monopoles[active_mask] ** 2).mean()

        loss = loss_pix + grad_loss_weight * loss_edge + csf_reg_weight * loss_geom + loss_amp
        loss.backward()

        # Zero inactive gradients & apply Visual Pullback Metric preconditioning G^{-1/2}
        if model.vertices.grad is not None:
            model.vertices.grad[~active_mask] = 0.0
            if use_pullback_precond:
                scale = (pullback_ema[active_mask].mean().sqrt() + 1e-4) / (pullback_ema.sqrt() + 1e-3)
                model.vertices.grad.mul_(scale.clamp(0.2, 4.0))
            torch.nn.utils.clip_grad_norm_([model.vertices], max_norm=1.0)

        opt.step()

        # Keep vertices softly inside extended canvas [-1.15, 1.15]^2
        with torch.no_grad():
            model.vertices.data.clamp_(-1.15, 1.15)
            # Every 120 steps apply a tiny stabilizing CSF smoothing micro-step (only early/mid)
            if step % 120 == 0 and frac < 0.7:
                model.vertices.data[active_mask] = discrete_csf_step(
                    model.vertices.data[active_mask], dt=0.0005, closed=closed, pin_endpoints=True
                )

        if step == 1 or step % log_every == 0 or step == total_steps:
            with torch.no_grad():
                psnr = compute_psnr(pred_img, target_img)
                ssim = compute_ssim(pred_img, target_img)
                history.append(
                    {
                        "step": step,
                        "active_curves": active_count,
                        "sigma": round(sigma_t, 5),
                        "loss": round(float(loss.item()), 6),
                        "psnr": round(psnr, 3),
                        "ssim": round(ssim, 4),
                    }
                )

    return model, history
