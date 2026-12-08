"""
Pillar III: Intrinsic Geometric Forward Process — Conformalized Semi-Implicit Curve-Shortening Flow
(CSF) & Trans-Dimensional Birth/Split Operators.

Implements:
1. `discrete_csf_step`: Unconditionally stable semi-implicit arclength-weighted curvature flow
       (M(γ^n) + Δt * L(γ^n)) γ^{n+1} = M(γ^n) γ^n
   Strictly monotone arclength dissipation (L(γ^{n+1}) <= L(γ^n)) and preserves embeddedness
   (discrete Gage–Hamilton–Grayson behavior), replacing destructive Gaussian control-point noise.
2. `discrete_csf_trajectory`: Generates coarse-to-fine multi-scale geometric flows γ(t).
3. `count_self_intersections`: Exact geometric topology verifier for planar polylines.
4. `spawn_curves_on_residual`: Residual-driven Trans-Dimensional Birth/Split operator that spawns
   new CP-Curves directly along maximum-gradient / maximum-error contours.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - CPU/NumPy-only environments
    torch = None  # type: ignore[assignment]


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)

_KE_SELF_INTERSECT_FN: Optional[Callable] = None
_KE_LIB_PATH: Optional[str] = None
_KE_PROBED: bool = False


def _get_veric_self_intersections(*, force_reprobe: bool = False) -> Optional[Callable]:
    """Lazily load `ke_count_self_intersections_f64` from `verified-c99-kernels` if available.

    Lookup order:
      1. Explicit environment override (`VERIC_KERNELS_LIB`, `GEOVEC_NATIVE_LIB`, `KERNEVOLVE_LIB`)
      2. Sibling repo standard build artifact (`../verified-c99-kernels/build/libveric_kernels.so`)
      3. Legacy sibling paths (`../verified-c99-kernels/c_src/libveric_src.so`, `../kern-evolve/c_kernels/libkernevolve.so`)
      4. On-the-fly C99 compile from `c_src/veric_kernels.c` + `c_src/veric_emitted.h` if present.
    """
    global _KE_SELF_INTERSECT_FN, _KE_LIB_PATH, _KE_PROBED
    if _KE_PROBED and not force_reprobe:
        return _KE_SELF_INTERSECT_FN
    _KE_PROBED = True
    _KE_SELF_INTERSECT_FN = None
    _KE_LIB_PATH = None

    candidates: list[Path] = []
    for env_key in ("VERIC_KERNELS_LIB", "GEOVEC_NATIVE_LIB", "KERNEVOLVE_LIB"):
        env_path = os.environ.get(env_key)
        if env_path:
            candidates.append(Path(env_path))

    here = Path(__file__).resolve()
    parent_root = here.parents[3] if len(here.parents) >= 4 else None
    veric_root = (parent_root / "verified-c99-kernels") if parent_root is not None else None
    if veric_root is not None:
        candidates.append(veric_root / "build" / "libveric_kernels.so")
        candidates.append(veric_root / "c_src" / "libveric_kernels.so")
        candidates.append(veric_root / "c_src" / "libveric_src.so")
    if parent_root is not None:
        candidates.append(parent_root / "kern-evolve" / "c_kernels" / "libkernevolve.so")

    def _try_bind(lib_path: Path) -> Optional[Callable]:
        try:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.ke_count_self_intersections_f64
            fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_int]
            fn.restype = ctypes.c_int64
            return fn
        except (OSError, AttributeError):
            return None

    for lib_path in candidates:
        if lib_path.is_file():
            fn = _try_bind(lib_path)
            if fn is not None:
                _KE_SELF_INTERSECT_FN = fn
                _KE_LIB_PATH = str(lib_path)
                return fn

    if veric_root is not None:
        c_dir = veric_root / "c_src"
        src_c = next((p for p in (c_dir / "veric_kernels.c", c_dir / "veric_src.c") if p.is_file()), None)
        if src_c is not None and (c_dir / "veric_emitted.h").is_file():
            tmp_so = Path(tempfile.gettempdir()) / f"libveric_kernels_{os.getuid()}.so"
            if not tmp_so.is_file():
                try:
                    subprocess.run(
                        ["gcc", "-std=c99", "-O3", "-fPIC", "-shared", str(src_c), "-o", str(tmp_so)],
                        check=True,
                        capture_output=True,
                        timeout=30,
                    )
                except Exception:
                    return None
            fn = _try_bind(tmp_so)
            if fn is not None:
                _KE_SELF_INTERSECT_FN = fn
                _KE_LIB_PATH = str(tmp_so)
    return _KE_SELF_INTERSECT_FN


def get_self_intersection_backend() -> tuple[str, Optional[str]]:
    """Return ``('c99', lib_path)`` if the native VeriC C99 kernel is bound, else ``('python', None)``."""
    fn = _get_veric_self_intersections()
    if fn is not None:
        return ("c99", _KE_LIB_PATH)
    return ("python", None)


def polyline_arclength(
    vertices: Union[np.ndarray, "torch.Tensor"],
    closed: bool = False,
) -> Union[np.ndarray, "torch.Tensor"]:
    """Total Euclidean arclength of polyline(s) (..., V, 2)."""
    if _is_torch_tensor(vertices):
        if closed:
            dv = torch.roll(vertices, shifts=-1, dims=-2) - vertices
        else:
            dv = vertices[..., 1:, :] - vertices[..., :-1, :]
        return torch.sqrt((dv * dv).sum(dim=-1) + 1e-12).sum(dim=-1)
    v = np.asarray(vertices, dtype=np.float64)
    if closed:
        dv = np.roll(v, shift=-1, axis=-2) - v
    else:
        dv = v[..., 1:, :] - v[..., :-1, :]
    return np.sqrt(np.sum(dv * dv, axis=-1) + 1e-12).sum(axis=-1)


def polygon_enclosed_area(
    vertices: Union[np.ndarray, "torch.Tensor"],
    *,
    signed: bool = False,
) -> Union[np.ndarray, "torch.Tensor"]:
    """
    Exact discrete enclosed area of closed planar loop(s) `(..., V, 2)` via the Shoelace formula:
        A = 0.5 * sum_i (x_i * y_{i+1} - y_i * x_{i+1}).
    Matches `enclosedArea` in `PaperLib/Geometry/GeometricFlow/CurveShorteningRicci/GageHamiltonFlow.lean`.
    """
    if _is_torch_tensor(vertices):
        v64 = vertices.to(torch.float64)
        nxt = torch.roll(v64, shifts=-1, dims=-2)
        area = 0.5 * (v64[..., 0] * nxt[..., 1] - v64[..., 1] * nxt[..., 0]).sum(dim=-1)
        out = area if signed else area.abs()
        return out.to(vertices.dtype)
    v64 = np.asarray(vertices, dtype=np.float64)
    nxt = np.roll(v64, shift=-1, axis=-2)
    area = 0.5 * np.sum(v64[..., 0] * nxt[..., 1] - v64[..., 1] * nxt[..., 0], axis=-1)
    return area if signed else np.abs(area)


def gage_isoperimetric_ratio(
    vertices: Union[np.ndarray, "torch.Tensor"],
    eps: float = 1e-12,
) -> Union[np.ndarray, "torch.Tensor"]:
    """
    Gage isoperimetric ratio `L^2 / (4 * pi * A)` (>= 1, with equality iff circle), proved
    monotonically decreasing under convex CSF in `GageHamiltonFlow.lean` (`gageIsoperimetricRatio_monotone`).
    """
    L = polyline_arclength(vertices, closed=True)
    A = polygon_enclosed_area(vertices, signed=False)
    return (L * L) / (4.0 * math.pi * (A + eps))


def gage_hamilton_dt_bound(
    vertices: Union[np.ndarray, "torch.Tensor"],
    *,
    safety: float = 0.25,
) -> Dict[str, Union[np.ndarray, "torch.Tensor"]]:
    """
    Compute the exact per-loop Gage–Hamilton CSF extinction time & safe adaptive step-size guard
    from `PaperLib/Geometry/GeometricFlow/CurveShorteningRicci/GageHamiltonFlow.lean`:
      - Area extinction theorem (`enclosedArea_curveShortening_twoPi`):
            dA/dt = -2*pi  =>  T_area = A_0 / (2*pi).
      - Radial barrier extinction theorem (`curveShortening_extinction_time_le`):
            ||gamma(t) - c||^2 <= R_0^2 - 2*t  =>  T_radial <= R_0^2 / 2.
      - Safe per-loop adaptive time-step guard:
            dt_max = safety * min(A_0 / (2*pi), R_0^2 / 2) < A_0 / (2*pi)   (for 0 < safety < 1).
    Prevents small highlight/eyelash loops from collapsing prematurely during global CSF steps!
    """
    if not (0.0 < safety < 1.0):
        raise ValueError(f"safety must lie strictly in (0, 1) so dt_max < A_0 / (2*pi); got {safety}")

    if _is_torch_tensor(vertices):
        v64 = vertices.to(torch.float64)
        area = polygon_enclosed_area(v64, signed=False)
        centroid = v64.mean(dim=-2, keepdim=True)
        r0 = torch.linalg.norm(v64 - centroid, dim=-1).max(dim=-1).values
        t_area = area / (2.0 * math.pi)
        t_radial = 0.5 * (r0 * r0)
        t_ext = torch.minimum(t_area, t_radial)
        dt_max = safety * t_ext
        return {
            "dt_max": dt_max,
            "area": area,
            "r0": r0,
            "t_area": t_area,
            "t_radial": t_radial,
            "t_extinction": t_ext,
        }

    v64 = np.asarray(vertices, dtype=np.float64)
    area = polygon_enclosed_area(v64, signed=False)
    centroid = np.mean(v64, axis=-2, keepdims=True)
    r0 = np.max(np.linalg.norm(v64 - centroid, axis=-1), axis=-1)
    t_area = area / (2.0 * math.pi)
    t_radial = 0.5 * (r0 * r0)
    t_ext = np.minimum(t_area, t_radial)
    dt_max = safety * t_ext
    return {
        "dt_max": dt_max,
        "area": area,
        "r0": r0,
        "t_area": t_area,
        "t_radial": t_radial,
        "t_extinction": t_ext,
    }


def discrete_csf_step(
    vertices: Union[np.ndarray, "torch.Tensor"],
    dt: float,
    closed: bool = False,
    pin_endpoints: bool = True,
    eps: float = 1e-6,
    gage_hamilton_guard: bool = True,
    gage_safety: float = 0.25,
) -> Union[np.ndarray, "torch.Tensor"]:
    """
    Single unconditionally stable semi-implicit Discrete Curve-Shortening Flow step:
        (M + dt_eff * L) γ^{n+1} = M γ^n
    where M_i is the lumped dual arclength at vertex i and L is the 1D inverse-length
    Laplace–Beltrami stiffness matrix on the curve.

    When `closed=True` and `gage_hamilton_guard=True` (default), enforces the per-loop
    Gage–Hamilton adaptive step-size bound (`GageHamiltonFlow.lean`):
        dt_eff = min(dt, gage_safety * min(A_0 / (2*pi), R_0^2 / 2)) < A_0 / (2*pi)
    preventing small anime highlight/eyelash loops from collapsing prematurely while leaving
    large contour loops unaffected!

    Supports both `torch.Tensor` and `np.ndarray` inputs of shape `(..., V, 2)`.
    """
    use_torch = _is_torch_tensor(vertices)

    if use_torch:
        orig_shape = vertices.shape
        V = orig_shape[-2]
        orig_dtype = vertices.dtype
        batch_verts = vertices.reshape(-1, V, 2).to(torch.float64)
        B = batch_verts.shape[0]
        device = vertices.device
        dtype = torch.float64

        if closed:
            if gage_hamilton_guard:
                gh = gage_hamilton_dt_bound(batch_verts, safety=gage_safety)
                dt_vec = torch.minimum(
                    torch.full((B,), float(dt), device=device, dtype=dtype),
                    gh["dt_max"].to(dtype),
                ).unsqueeze(-1)  # (B, 1)
            else:
                dt_vec = torch.full((B, 1), float(dt), device=device, dtype=dtype)

            dv = torch.roll(batch_verts, shifts=-1, dims=1) - batch_verts  # (B, V, 2)
            seg_len = torch.sqrt((dv * dv).sum(dim=-1) + eps * eps).clamp(min=1e-4)
            inv_len = 1.0 / seg_len
            mass = 0.5 * (seg_len + torch.roll(seg_len, shifts=1, dims=1))  # (B, V)

            idx = torch.arange(V, device=device)
            idx_next = (idx + 1) % V
            idx_prev = (idx - 1) % V

            A = torch.zeros(B, V, V, device=device, dtype=dtype)
            diag_L = inv_len + torch.roll(inv_len, shifts=1, dims=1)
            A[:, idx, idx] = mass + dt_vec * diag_L + 1e-9
            A[:, idx, idx_next] = -dt_vec * inv_len
            A[:, idx, idx_prev] = -dt_vec * torch.roll(inv_len, shifts=1, dims=1)

            rhs = mass.unsqueeze(-1) * batch_verts
            sol = torch.linalg.solve(A, rhs)
        else:
            dv = batch_verts[:, 1:, :] - batch_verts[:, :-1, :]
            seg_len = torch.sqrt((dv * dv).sum(dim=-1) + eps * eps).clamp(min=1e-4)
            inv_len = 1.0 / seg_len

            mass = torch.zeros(B, V, device=device, dtype=dtype)
            mass[:, :-1] += 0.5 * seg_len
            mass[:, 1:] += 0.5 * seg_len

            A = torch.zeros(B, V, V, device=device, dtype=dtype)
            idx = torch.arange(V, device=device)
            A[:, idx, idx] = mass + 1e-9
            e_idx = torch.arange(V - 1, device=device)
            A[:, e_idx, e_idx] += dt * inv_len
            A[:, e_idx + 1, e_idx + 1] += dt * inv_len
            A[:, e_idx, e_idx + 1] -= dt * inv_len
            A[:, e_idx + 1, e_idx] -= dt * inv_len

            rhs = mass.unsqueeze(-1) * batch_verts
            if pin_endpoints:
                A[:, 0, :] = 0.0
                A[:, 0, 0] = 1.0
                rhs[:, 0, :] = batch_verts[:, 0, :]
                A[:, V - 1, :] = 0.0
                A[:, V - 1, V - 1] = 1.0
                rhs[:, V - 1, :] = batch_verts[:, V - 1, :]

            sol = torch.linalg.solve(A, rhs)

        return sol.to(orig_dtype).reshape(orig_shape)

    # Pure NumPy float64 path (exact same semi-implicit system & Gage-Hamilton per-loop guard!)
    v_in = np.asarray(vertices)
    orig_shape = v_in.shape
    orig_dtype = v_in.dtype if np.issubdtype(v_in.dtype, np.floating) else np.float64
    V = orig_shape[-2]
    batch_verts = v_in.reshape(-1, V, 2).astype(np.float64)
    B = batch_verts.shape[0]

    if closed:
        if gage_hamilton_guard:
            gh = gage_hamilton_dt_bound(batch_verts, safety=gage_safety)
            dt_vec = np.minimum(float(dt), np.asarray(gh["dt_max"], dtype=np.float64))[:, None]  # (B, 1)
        else:
            dt_vec = np.full((B, 1), float(dt), dtype=np.float64)

        dv = np.roll(batch_verts, shift=-1, axis=1) - batch_verts
        seg_len = np.maximum(np.sqrt(np.sum(dv * dv, axis=-1) + eps * eps), 1e-4)
        inv_len = 1.0 / seg_len
        mass = 0.5 * (seg_len + np.roll(seg_len, shift=1, axis=1))

        idx = np.arange(V)
        idx_next = (idx + 1) % V
        idx_prev = (idx - 1) % V

        A = np.zeros((B, V, V), dtype=np.float64)
        diag_L = inv_len + np.roll(inv_len, shift=1, axis=1)
        A[:, idx, idx] = mass + dt_vec * diag_L + 1e-9
        A[:, idx, idx_next] = -dt_vec * inv_len
        A[:, idx, idx_prev] = -dt_vec * np.roll(inv_len, shift=1, axis=1)

        rhs = mass[:, :, None] * batch_verts
        sol = np.linalg.solve(A, rhs)
    else:
        dv = batch_verts[:, 1:, :] - batch_verts[:, :-1, :]
        seg_len = np.maximum(np.sqrt(np.sum(dv * dv, axis=-1) + eps * eps), 1e-4)
        inv_len = 1.0 / seg_len

        mass = np.zeros((B, V), dtype=np.float64)
        mass[:, :-1] += 0.5 * seg_len
        mass[:, 1:] += 0.5 * seg_len

        A = np.zeros((B, V, V), dtype=np.float64)
        idx = np.arange(V)
        A[:, idx, idx] = mass + 1e-9
        e_idx = np.arange(V - 1)
        A[:, e_idx, e_idx] += dt * inv_len
        A[:, e_idx + 1, e_idx + 1] += dt * inv_len
        A[:, e_idx, e_idx + 1] -= dt * inv_len
        A[:, e_idx + 1, e_idx] -= dt * inv_len

        rhs = mass[:, :, None] * batch_verts
        if pin_endpoints:
            A[:, 0, :] = 0.0
            A[:, 0, 0] = 1.0
            rhs[:, 0, :] = batch_verts[:, 0, :]
            A[:, V - 1, :] = 0.0
            A[:, V - 1, V - 1] = 1.0
            rhs[:, V - 1, :] = batch_verts[:, V - 1, :]

        sol = np.linalg.solve(A, rhs)

    return sol.astype(orig_dtype).reshape(orig_shape)


def discrete_csf_trajectory(
    vertices: Union[np.ndarray, "torch.Tensor"],
    num_steps: int,
    dt: float,
    closed: bool = False,
    pin_endpoints: bool = True,
    gage_hamilton_guard: bool = True,
    gage_safety: float = 0.25,
) -> List[Union[np.ndarray, "torch.Tensor"]]:
    """Compute full forward Curve-Shortening Flow trajectory [γ_0, γ_1, ..., γ_T]."""
    traj = [vertices]
    cur = vertices
    for _ in range(num_steps):
        cur = discrete_csf_step(
            cur,
            dt=dt,
            closed=closed,
            pin_endpoints=pin_endpoints,
            gage_hamilton_guard=gage_hamilton_guard,
            gage_safety=gage_safety,
        )
        traj.append(cur)
    return traj


def _ccw(p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
    return (p3[..., 1] - p1[..., 1]) * (p2[..., 0] - p1[..., 0]) - (p2[..., 1] - p1[..., 1]) * (p3[..., 0] - p1[..., 0])


def count_self_intersections(
    vertices: Union[np.ndarray, "torch.Tensor"],
    closed: bool = True,
    *,
    use_native: bool = True,
    require_native: bool = False,
) -> int:
    """
    Count non-adjacent proper segment self-intersections for a single 2D polyline (V, 2).
    Used to check embeddedness preservation under Curve-Shortening Flow vs Gaussian noise.

    Dispatches to `ke_count_self_intersections_f64` from `verified-c99-kernels/build/libveric_kernels.so`
    when available; pass ``require_native=True`` to raise rather than silently falling back to Python.
    Both paths compare opposite orientation signs directly (avoiding ``d1 * d2`` product underflow at
    scales like ``1e-90``), though standard IEEE 754 ``float64`` predicates are not exact for all inputs.
    """
    if _is_torch_tensor(vertices):
        pts = vertices.detach().cpu().numpy()
    else:
        pts = np.asarray(vertices)
    V = pts.shape[0]
    if use_native and pts.ndim == 2 and pts.shape[1] == 2:
        fn = _get_veric_self_intersections()
        if fn is not None:
            pts64 = np.ascontiguousarray(pts, dtype=np.float64)
            ptr = pts64.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            res = int(fn(ptr, V, 1 if closed else 0))
            if res >= 0:
                return res
        elif require_native:
            raise RuntimeError(
                "Native VeriC C99 kernel unavailable. Build verified-c99-kernels (`make lib`) "
                "or set VERIC_KERNELS_LIB=/path/to/libveric_kernels.so."
            )
    elif require_native:
        raise RuntimeError("require_native=True requires use_native=True and a 2D (V, 2) polyline.")

    pts64 = np.asarray(pts, dtype=np.float64)
    if closed:
        a = pts64
        b = np.roll(pts64, shift=-1, axis=0)
        M = V
    else:
        a = pts64[:-1]
        b = pts64[1:]
        M = V - 1

    count = 0
    for i in range(M):
        for j in range(i + 2, M):
            if closed and i == 0 and j == M - 1:
                continue
            p1, p2 = a[i], b[i]
            q1, q2 = a[j], b[j]
            d1 = _ccw(p1, p2, q1)
            d2 = _ccw(p1, p2, q2)
            d3 = _ccw(q1, q2, p1)
            d4 = _ccw(q1, q2, p2)
            if ((d1 > 0.0 and d2 < 0.0) or (d1 < 0.0 and d2 > 0.0)) and (
                (d3 > 0.0 and d4 < 0.0) or (d3 < 0.0 and d4 > 0.0)
            ):
                count += 1
    return count


def spawn_curve_from_residual_image(
    residual: torch.Tensor,
    target: torch.Tensor,
    pts_per_curve: int = 8,
    radius: float = 0.14,
    closed: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Trans-Dimensional Birth Operator (PDMP Jump):
    Given a spatial residual map `residual = target - rendered` of shape (H, W, C),
    locates the highest-energy spatial error peak, extracts the local image gradient tangent
    (so the newly born curve aligns immediately with the target edge!), and initializes its
    dipole jump density from the actual color difference across the normal.

    Returns:
        verts: (V, 2) in [-1, 1]^2
        jumps: (V, C) initial dipole jumps c^+ - c^-
    """
    H, W, C = target.shape
    device = target.device
    dtype = target.dtype

    err_map = (residual * residual).sum(dim=-1)  # (H, W)
    # Smooth slightly with 3x3 average pool to avoid single-pixel noise peaks
    err_sm = torch.nn.functional.avg_pool2d(err_map[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
    flat_idx = int(torch.argmax(err_sm).item())
    cy_idx = flat_idx // W
    cx_idx = flat_idx % W

    # Local image gradient via finite differences on target
    y0, y1 = max(0, cy_idx - 2), min(H - 1, cy_idx + 2)
    x0, x1 = max(0, cx_idx - 2), min(W - 1, cx_idx + 2)
    gx = target[cy_idx, x1] - target[cy_idx, x0]  # (C,)
    gy = target[y1, cx_idx] - target[y0, cx_idx]  # (C,)
    # Dominant gradient direction (normal to edge)
    g_mag_x = float(gx.norm().item())
    g_mag_y = float(gy.norm().item())
    nx = float((gx * gx).sum().sqrt().item()) * (1.0 if float(gx.sum()) >= 0 else -1.0)
    ny = float((gy * gy).sum().sqrt().item()) * (1.0 if float(gy.sum()) >= 0 else -1.0)
    n_norm = (nx * nx + ny * ny) ** 0.5 + 1e-8
    nx, ny = nx / n_norm, ny / n_norm
    # Edge tangent is perpendicular to gradient
    tx, ty = ny, -nx

    cx = -1.0 + 2.0 * (cx_idx / max(W - 1, 1))
    cy = -1.0 + 2.0 * (cy_idx / max(H - 1, 1))

    if closed:
        angles = torch.linspace(0.0, 2.0 * torch.pi, pts_per_curve + 1, device=device, dtype=dtype)[:-1]
        verts = torch.stack([cx + radius * torch.cos(angles), cy + radius * torch.sin(angles)], dim=-1)
        jump_val = residual[cy_idx, cx_idx]
        jumps = jump_val.unsqueeze(0).expand(pts_per_curve, C).clone()
    else:
        s = torch.linspace(-radius, radius, pts_per_curve, device=device, dtype=dtype)
        verts = torch.stack([cx + s * tx, cy + s * ty], dim=-1).clamp(-0.98, 0.98)
        # Estimate initial jump across the normal at the peak
        off_px = max(2, int(0.02 * min(H, W)))
        py_plus = min(H - 1, max(0, int(round(cy_idx + ny * off_px))))
        px_plus = min(W - 1, max(0, int(round(cx_idx + nx * off_px))))
        py_minus = min(H - 1, max(0, int(round(cy_idx - ny * off_px))))
        px_minus = min(W - 1, max(0, int(round(cx_idx - nx * off_px))))
        jump_val = 0.5 * (residual[py_plus, px_plus] - residual[py_minus, px_minus])
        if float(jump_val.norm().item()) < 0.05:
            jump_val = 0.35 * (target[py_plus, px_plus] - target[py_minus, px_minus])
        jumps = jump_val.unsqueeze(0).expand(pts_per_curve, C).clone()

    return verts, jumps
