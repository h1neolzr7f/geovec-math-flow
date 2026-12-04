"""
Pillar V: Discrete Helmholtz–Hodge Layering Decomposition & Braiding Cycle Detection.

Implements Theorem 3 (machine-verified in lean/GeoVecTheorems.lean):
Given any skew-symmetric pairwise occlusion preference 1-cochain W on the overlap graph G = (V, E),
decomposes orthogonally:
    W = B z* + W_curl,    <B z*, W_curl> = 0,    L_G z* = B^T W
where:
  - z* is the unique global L²-optimal acyclic layer depth assignment;
  - ||W_curl|| = 0 iff W is globally cycle-free (realizable without splitting any curve);
  - Edges with maximal |W_curl(e)| localize exact cyclic braiding obstructions (e.g. interlaced ribbons)
    where splitting a curve resolves the cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch


@dataclass
class HodgeLayerResult:
    depths: torch.Tensor          # (V,) global L²-optimal acyclic layer depths z*
    grad_component: torch.Tensor  # (E,) exact gradient flow B z*
    curl_component: torch.Tensor  # (E,) divergence-free cyclic braiding residual W_curl
    curl_energy: float            # ||W_curl||^2
    orthogonality_err: float      # |<B z*, W_curl>| (should be ~0 to machine precision)
    braiding_edges: List[Tuple[int, int, float]]  # edges sorted by |W_curl| descending


def hodge_decompose_occlusion(
    num_nodes: int,
    edges: List[Tuple[int, int]],
    weights: torch.Tensor,
    curl_threshold: float = 1e-4,
) -> HodgeLayerResult:
    """
    Compute exact Discrete Helmholtz–Hodge decomposition of pairwise occlusion 1-cochain W.

    Args:
        num_nodes: number of vector curves/groups V
        edges:     list of directed overlap edges (src, dst) of length E;
                   weight W_e > 0 means `dst` prefers to lie ABOVE `src` (z_dst > z_src)
        weights:   (E,) occlusion preference 1-cochain W
    """
    device = weights.device
    dtype = weights.dtype
    E = len(edges)
    if E == 0:
        z = torch.zeros(num_nodes, device=device, dtype=dtype)
        empty = torch.zeros(0, device=device, dtype=dtype)
        return HodgeLayerResult(z, empty, empty, 0.0, 0.0, [])

    # Build coboundary matrix B ∈ R^{E × V}: (B z)_e = z_{dst(e)} - z_{src(e)}
    B = torch.zeros(E, num_nodes, device=device, dtype=dtype)
    for k, (u, v) in enumerate(edges):
        B[k, u] = -1.0
        B[k, v] = 1.0

    # Solve graph Poisson equation L_G z* = B^T W via minimum-norm pseudoinverse
    L_G = B.T @ B  # (V, V) symmetric positive semi-definite graph Laplacian
    rhs = B.T @ weights  # (V,)
    z_star = torch.linalg.pinv(L_G) @ rhs
    z_star = z_star - z_star.mean()

    grad_part = B @ z_star
    curl_part = weights - grad_part

    curl_energy = float((curl_part * curl_part).sum().item())
    ortho_err = float(torch.abs((grad_part * curl_part).sum()).item())

    braiding = []
    for k, (u, v) in enumerate(edges):
        val = float(curl_part[k].item())
        if abs(val) > curl_threshold:
            braiding.append((u, v, val))
    braiding.sort(key=lambda x: abs(x[2]), reverse=True)

    return HodgeLayerResult(
        depths=z_star,
        grad_component=grad_part,
        curl_component=curl_part,
        curl_energy=curl_energy,
        orthogonality_err=ortho_err,
        braiding_edges=braiding,
    )


def detect_braiding_cycles(
    num_nodes: int,
    edges: List[Tuple[int, int]],
    weights: torch.Tensor,
    curl_threshold: float = 1e-4,
) -> Tuple[bool, HodgeLayerResult]:
    """Return (is_acyclic, hodge_result)."""
    res = hodge_decompose_occlusion(num_nodes, edges, weights, curl_threshold=curl_threshold)
    return (len(res.braiding_edges) == 0), res
