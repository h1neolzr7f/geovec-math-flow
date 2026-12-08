"""Regression tests for GeoVec <-> VeriC C99 self-intersection backend binding & numeric stability."""
from __future__ import annotations

import numpy as np

from geovec.curvature_flow import (
    count_self_intersections,
    discrete_csf_trajectory,
    get_self_intersection_backend,
)


def _skip_or_return(msg: str) -> None:
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        return


def test_bowtie_normal_and_tiny_scale_parity():
    """Both C99 and Python paths must report 1 intersection for normal and 1e-90 scaled bowties."""
    bowtie = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    tiny_bowtie = bowtie * 1e-90

    for pts in (bowtie, tiny_bowtie):
        for closed in (True, False):
            py_res = count_self_intersections(pts, closed=closed, use_native=False)
            assert py_res == 1
            backend, _ = get_self_intersection_backend()
            if backend == "c99":
                c_res = count_self_intersections(pts, closed=closed, use_native=True, require_native=True)
                assert c_res == 1


def test_native_c99_and_python_random_parity():
    """When libveric_kernels.so is available, C99 and Python paths must match on random polylines."""
    backend, lib_path = get_self_intersection_backend()
    if backend != "c99":
        _skip_or_return("verified-c99-kernels/build/libveric_kernels.so not present alongside repo")
        return
    assert lib_path is not None

    rng = np.random.default_rng(20261208)
    for n in (8, 25, 64):
        for closed in (True, False):
            pts = rng.uniform(-10.0, 10.0, size=(n, 2))
            c_res = count_self_intersections(pts, closed=closed, use_native=True, require_native=True)
            py_res = count_self_intersections(pts, closed=closed, use_native=False)
            assert c_res == py_res


def test_end_to_end_csf_trajectory_with_native_check():
    """Verify full discrete CSF trajectory runs cleanly and preserves zero self-intersections on an embedded curve."""
    t = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    r = 1.0 + 0.25 * np.cos(3.0 * t)
    poly = np.stack([r * np.cos(t), r * np.sin(t)], axis=-1).astype(np.float64)

    traj = discrete_csf_trajectory(poly, num_steps=20, dt=0.05, closed=True)
    assert len(traj) == 21
    for frame in (traj[0], traj[-1]):
        assert count_self_intersections(frame, closed=True, use_native=False) == 0
        backend, _ = get_self_intersection_backend()
        if backend == "c99":
            assert count_self_intersections(frame, closed=True, use_native=True, require_native=True) == 0
