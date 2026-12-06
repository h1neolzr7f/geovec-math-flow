"""Cauchy–Poisson Varifold Flow (CPVF) — First-Principles Native Vector-Space Mathematics."""
try:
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
        gage_hamilton_dt_bound,
        gage_isoperimetric_ratio,
        polygon_enclosed_area,
        polyline_arclength,
        count_self_intersections,
    )
    from .hodge_layering import (
        hodge_decompose_occlusion,
        detect_braiding_cycles,
    )
except ImportError:
    # Allow lightweight CPU/NumPy submodule imports (e.g. fredholm_bie, consistency_ibp,
    # curvature_flow, varpro_spline, se2_untangle_ttv) when PyTorch is not installed.
    pass

# v11.0 Formally Verified CPU/NumPy & Differentiable Mathematical Modules
try:
    from .fredholm_bie import (
        FredholmBIEField,
        assemble_bie_collocation_matrices,
        normalize_bie_domain,
    )
except ImportError:
    pass

try:
    from .consistency_ibp import (
        estimate_noise_sigma_mad,
        morozov_optimal_step_scale,
        pythagorean_ibp_refine,
    )
except ImportError:
    pass

try:
    from .varpro_spline import (
        bezier_chain_to_svg_path,
        bezier_to_catmull_rom_matrix,
        bezier_to_catmull_rom_points,
        catmull_rom_chain_to_bezier,
        catmull_rom_chain_to_svg_path,
        catmull_rom_characteristic_matrix,
        catmull_rom_to_bezier_matrix,
        catmull_rom_to_bezier_points,
        cubic_bezier_inv_matrix,
        cubic_bezier_matrix,
    )
except ImportError:
    pass

try:
    from .se2_untangle_ttv import (
        helmholtz_fft_solve,
        lift_curve_to_se2,
        optimize_se2_geodesic_bridge,
        pade22_sincos,
        pade22_sincos_full,
        polar_svd_backward,
        polar_svd_forward,
        project_simplex_chen_ye,
        reeds_shepp_christoffel,
        reeds_shepp_curve_energy,
        reeds_shepp_inv_metric_matrix,
        reeds_shepp_metric_matrix,
        reeds_shepp_quad,
        tl1_prox_cardano,
        ttv_segment_admm,
        untangle_crossing_strands_se2,
    )
except ImportError:
    pass

# v11.2 Verified Pointerless Left-Balanced k-d Tree, O(N) Dual O-BDRS OT, & Edge-Integrated Zernike/QZM
try:
    from .spatial_ot_zernike import (
        DualOBDRSResult,
        LeftBalancedKDTree,
        PrimalDualCertificate,
        barycentric_projection_tiled,
        build_left_balanced_kdtree,
        clenshaw_curtis_rule,
        dual_obdrs_ot,
        dual_obdrs_ot_matrix,
        is_valid_left_balanced_kdtree,
        knn_query_left_balanced,
        polygon_quaternion_zernike_moments_edge,
        polygon_zernike_moments_edge,
        raster_zernike_moments,
        reconstruct_quaternion_zernike_field,
        reconstruct_zernike_field,
        segment_begin_left_balanced,
        sort_skip_count,
        subtree_size_left_balanced,
        zernike_invariant_distance,
        zernike_radial_poly,
        zernike_rotation_invariants,
    )
except ImportError:
    pass
