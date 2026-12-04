"""Cauchy–Poisson Varifold Flow (CPVF) — First-Principles Native Vector-Space Mathematics."""
from .cauchy_potential import (
    CauchyPoissonRenderer,
    PolylineField,
    eval_dlp_segments,
    eval_slp_segments,
)
from .varifold_srvf import (
    oriented_varifold_distance,
    curve_to_srvf,
    srvf_to_curve,
    srvf_geodesic,
)
from .curvature_flow import (
    discrete_csf_step,
    discrete_csf_trajectory,
    polyline_arclength,
    count_self_intersections,
)
from .hodge_layering import (
    hodge_decompose_occlusion,
    detect_braiding_cycles,
)
