"""Realistic synthetic mineral deposits, real-world slope benchmarks, and MineLib loaders.

Every synthetic generator in this module is deterministic for a given ``seed``, runs
offline with NumPy as its only dependency, and builds 3D geologically structured models
with spatially correlated rock and grade fields, non-flat topography, weathering zones,
and industry-scale engineering parameters. All block models and meshes follow the
``__minetypes__`` interchange protocol.

Functions
---------
porphyry_cu_au
    Andean-style Cu-Au porphyry open-pit deposit with 3D terrain, supergene blanket,
    post-mineral dike, four geotechnical sectors, groundwater table, and optional
    spatially correlated grade realisations.
orogenic_au_vein
    Archean shear-hosted steeply dipping gold vein for underground sublevel open
    stoping, with plunging ore shoots, pinch-and-swell thickness, Dubins decline rules,
    deep shaft scenario, and optional spatially correlated realisations.
acads_slope_benchmark
    Canonical ACADS 1(a) slope stability referee benchmark (Donald and Giam, 1989).
load_minelib
    Parser for local MineLib open-pit benchmark files (``.blocks``, ``.prec``, ``.upit``;
    Espinoza et al., 2013).
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np

from mineplanning._mineplanning import (
    Destination,
    DevelopmentRules,
    DomainStrength,
    EconomicModel,
    PillarRules,
    PrecedenceGraph,
    RampRule,
    SlopeAcceptance,
    SlopeSectorRow,
    SlopeSectorTable,
    StopeFramework,
    StopeRules,
    StrengthUncertainty,
)
from mineplanning.errors import InvalidInput

__all__ = [
    "acads_slope_benchmark",
    "load_minelib",
    "orogenic_au_vein",
    "porphyry_cu_au",
]


def _gaussian_field_3d(
    shape: tuple[int, int, int],
    voxel_size: tuple[float, float, float],
    ranges: tuple[float, float, float],
    *,
    seed: int,
    azimuth_deg: float = 0.0,
) -> np.ndarray:
    """Zero-mean, unit-variance 3D anisotropic Gaussian random field via padded FFT.

    Parameters
    ----------
    shape
        Grid shape ``(nz, ny, nx)``.
    voxel_size
        Cell dimensions ``(dx, dy, dz)`` in metres.
    ranges
        Correlation lengths ``(rx, ry, rz)`` in metres along the rotated horizontal
        major/minor axes and the vertical axis.
    seed
        Random seed.
    azimuth_deg
        Clockwise azimuth from north (+y) for the major horizontal correlation axis.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``(nz, ny, nx)`` with mean 0 and standard deviation 1.
    """
    nz, ny, nx = shape
    dx, dy, dz = voxel_size
    rx, ry, rz = ranges
    # Pad by at least 50% (rounded to efficient FFT lengths) to suppress periodic wrap.
    pz = max(nz + 16, int(2 ** np.ceil(np.log2(max(16, int(nz * 1.6))))))
    py = max(ny + 16, int(2 ** np.ceil(np.log2(max(16, int(ny * 1.6))))))
    px = max(nx + 16, int(2 ** np.ceil(np.log2(max(16, int(nx * 1.6))))))

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((pz, py, px))
    spec = np.fft.rfftn(white)

    kz = 2.0 * np.pi * np.fft.fftfreq(pz, d=dz)
    ky = 2.0 * np.pi * np.fft.fftfreq(py, d=dy)
    kx = 2.0 * np.pi * np.fft.rfftfreq(px, d=dx)
    KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing="ij")

    # Rotate horizontal wavevector so major axis follows azimuth_deg clockwise from north (+y).
    theta = np.radians(azimuth_deg)
    k_maj = KX * np.sin(theta) + KY * np.cos(theta)
    k_min = KX * np.cos(theta) - KY * np.sin(theta)

    # Matern-like smooth exponential spectrum: S(k) ~ (1 + (rx*k_maj)^2 + (ry*k_min)^2 + (rz*kz)^2)^(-2.5)
    q2 = (0.5 * rx * k_maj) ** 2 + (0.5 * ry * k_min) ** 2 + (0.5 * rz * KZ) ** 2
    filt = (1.0 + q2) ** (-1.25)
    filt[0, 0, 0] = 0.0

    field = np.fft.irfftn(spec * filt, s=(pz, py, px), axes=(0, 1, 2))[:nz, :ny, :nx]
    std = float(field.std())
    if std > 0.0:
        field = (field - float(field.mean())) / std
    return np.ascontiguousarray(field, dtype=np.float64)


def _surface_mesh(x_1d: np.ndarray, y_1d: np.ndarray, z_2d: np.ndarray) -> dict[str, Any]:
    """Triangulate a regular (ny, nx) height grid into a ``__minetypes__`` mesh dict."""
    ny, nx = z_2d.shape
    xx, yy = np.meshgrid(x_1d, y_1d, indexing="xy")
    coords = np.column_stack([xx.ravel(), yy.ravel(), z_2d.ravel()]).astype(np.float64)
    iy, ix = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    i00 = (iy * nx + ix).ravel()
    i10 = i00 + 1
    i01 = i00 + nx
    i11 = i01 + 1
    t1 = np.column_stack([i00, i10, i11])
    t2 = np.column_stack([i00, i11, i01])
    triangles = np.vstack([t1, t2]).astype(np.int32)
    return {"protocol": 1, "kind": "mesh", "coords": coords, "triangles": triangles}


def _porphyry_topo_z(x: np.ndarray, y: np.ndarray, x0: float, y0: float, z_top: float) -> np.ndarray:
    """Andean valley-and-ridge surface staying safely below z_top so pit walls daylight inside the grid."""
    dx = (x - x0) / 450.0
    dy = (y - y0) / 450.0
    ridge = 16.0 * dx + 12.0 * dy
    valley = -10.0 * np.exp(-(((dx + 0.35) / 0.65) ** 2 + ((dy + 0.30) / 0.70) ** 2))
    undul = 3.5 * np.sin(1.7 * dx + 0.6) * np.cos(1.5 * dy - 0.4)
    return np.minimum(z_top - 18.0, z_top - 42.0 + ridge + valley + undul)


def porphyry_cu_au(
    seed: int = 2026,
    *,
    scale: str = "standard",
    n_realisations: int = 0,
) -> dict[str, Any]:
    """Build a realistic 3D Andean-style Cu-Au porphyry open-pit deposit bundle.

    The deposit sits beneath valley-and-ridge topography (2,370 to 2,470 m RL) with a
    NW-trending potassic intrusive core, phyllic shell, late post-mineral barren dike,
    draped leached cap (barren overburden), supergene chalcocite enrichment blanket,
    hypogene chalcopyrite-bornite-gold zone, and an upper-east enargite arsenic corridor.
    Grades come from 3D anisotropic spectral Gaussian random fields rather than
    uncorrelated block noise.

    Parameters
    ----------
    seed
        Deterministic seed controlling the 3D spatial fields and realisations.
    scale
        Grid resolution preset:
        - ``"standard"``: 52 x 52 x 16 blocks of 15 m (43,264 blocks, 780 x 780 x 240 m).
        - ``"compact"``: 38 x 38 x 14 blocks of 15 m (20,216 blocks, 570 x 570 x 210 m).
        - ``"reblocked"``: 26 x 26 x 14 blocks of 30 x 30 x 15 m (9,464 blocks),
          matching strategic LOM scheduling resolution.
    n_realisations
        Number of spatially correlated 3D conditional-style grade realisations to
        generate (0 skips realisation generation).

    Returns
    -------
    dict
        Bundle containing ``model`` (``__minetypes__`` regular block model dict),
        ``slopes`` (``SlopeSectorTable``), ``design_slopes`` (``SlopeSectorTable`` for
        single-domain design benchmarks), ``econ`` (``EconomicModel``), ``topography``
        (triangulated terrain mesh), ``phreatic_surface`` (groundwater mesh), ``ramp``
        (28 m two-lane ``RampRule``), ``dump_toe`` (waste dump toe polygon),
        ``strengths`` (list of ``DomainStrength``), ``uncertainty`` (list of
        ``StrengthUncertainty``), ``acceptance`` (list of ``SlopeAcceptance``), and,
        when ``n_realisations > 0``, ``realisations`` (dict with ``"cu"`` and ``"au"``
        arrays of shape ``(N, n_realisations)``).
    """
    presets: dict[str, tuple[tuple[int, int, int], tuple[float, float, float]]] = {
        "standard": ((56, 56, 18), (15.0, 15.0, 15.0)),
        "compact": ((42, 42, 15), (15.0, 15.0, 15.0)),
        "reblocked": ((28, 28, 15), (30.0, 30.0, 15.0)),
    }
    if scale not in presets:
        raise InvalidInput(f"scale must be one of {sorted(presets)}; got {scale!r}")
    if n_realisations < 0:
        raise InvalidInput(f"n_realisations must be >= 0; got {n_realisations}")

    (nx, ny, nz), (dx, dy, dz) = presets[scale]
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    x_origin, y_origin = 512000.0, 7418000.0
    z_top = 2490.0
    z_origin = z_top - lz
    xc_mid = x_origin + 0.5 * lx
    yc_mid = y_origin + 0.5 * ly

    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx = x_origin + (ix + 0.5) * dx
    cy = y_origin + (iy + 0.5) * dy
    cz = z_origin + (iz + 0.5) * dz

    z_surf = _porphyry_topo_z(cx, cy, xc_mid, yc_mid, z_top)
    depth = z_surf - cz  # positive below ground surface
    is_air = depth < 0.0

    # Rotated porphyry coordinates: NW-SE major axis (azimuth 315 deg), plunging 82 deg NE
    ang = np.radians(315.0)
    z_ref = z_origin + 0.50 * lz
    x_shift = (cx - xc_mid) - 0.14 * (cz - z_ref)
    y_shift = (cy - yc_mid) - 0.08 * (cz - z_ref)
    u_maj = x_shift * np.sin(ang) + y_shift * np.cos(ang)
    v_min = x_shift * np.cos(ang) - y_shift * np.sin(ang)

    # Multi-lobe porphyry stock: high-grade NW starter core (~1.05% Cu),
    # distinct SE pushback lobe (~0.52% Cu under thicker overburden), and deeper hypogene root
    r_core2 = ((u_maj + 110.0) / 72.0) ** 2 + ((v_min - 25.0) / 60.0) ** 2
    r_lobe2 = ((u_maj - 105.0) / 98.0) ** 2 + ((v_min + 35.0) / 78.0) ** 2
    r_halo2 = (u_maj / 215.0) ** 2 + (v_min / 155.0) ** 2
    core_env = np.exp(-0.5 * r_core2)
    lobe_env = np.exp(-0.5 * r_lobe2) * np.clip((depth - 50.0) / 55.0, 0.10, 1.0)
    halo_env = np.exp(-0.5 * r_halo2)

    # Late post-mineral barren dacite dike cutting ENE across southern flank (28 m wide)
    dike_dist = np.abs((cy - (yc_mid - 115.0)) - 0.28 * (cx - xc_mid))
    in_dike = dike_dist < 14.0

    # Spatially correlated 3D anisotropic Gaussian random fields
    gf_cu = _gaussian_field_3d((nz, ny, nx), (dx, dy, dz), (95.0, 65.0, 50.0), seed=seed, azimuth_deg=315.0)
    gf_au = _gaussian_field_3d(
        (nz, ny, nx), (dx, dy, dz), (85.0, 60.0, 45.0), seed=seed + 17, azimuth_deg=315.0
    )
    gf_as = _gaussian_field_3d(
        (nz, ny, nx), (dx, dy, dz), (110.0, 55.0, 40.0), seed=seed + 31, azimuth_deg=25.0
    )

    # Weathering zones draped below topography:
    # 0 = air, 1 = leached overburden cap (0-45 m), 2 = supergene blanket (45-88 m), 3 = hypogene (>88 m)
    weathering = np.where(
        is_air,
        0,
        np.where(depth < 45.0, 1, np.where(depth < 88.0, 2, 3)),
    ).astype(np.int32)

    # Copper grade (% Cu): strongly leached cap, enriched supergene blanket, primary hypogene core + SE lobe
    depth_factor = np.where(
        weathering == 1,
        0.08,
        np.where(weathering == 2, 1.32, 0.88 + 0.24 * np.clip((depth - 88.0) / 130.0, 0.0, 1.0)),
    )
    cu_trend = (0.02 + 0.14 * halo_env + 0.92 * core_env + 0.56 * lobe_env) * depth_factor
    cu = cu_trend * np.exp(0.30 * gf_cu - 0.5 * 0.30**2)
    cu = np.where(in_dike, cu * 0.08, cu)
    cu = np.where(is_air, 0.0, np.clip(cu, 0.0, 3.8))

    # Gold grade (g/t Au): correlated with hypogene potassic core, weak in supergene/leached
    au_corr = 0.65 * gf_cu + np.sqrt(1.0 - 0.65**2) * gf_au
    au_trend = (0.02 + 0.48 * core_env) * np.where(
        weathering == 1, 0.35, np.where(weathering == 2, 0.70, 1.15)
    )
    au = au_trend * np.exp(0.36 * au_corr - 0.5 * 0.36**2)
    au = np.where(in_dike, au * 0.10, au)
    au = np.where(is_air, 0.0, np.clip(au, 0.0, 2.5))

    # Arsenic penalty (ppm): enargite-rich structural corridor in upper-east phyllic zone
    as_corr = np.exp(-0.5 * (((cx - (xc_mid + 90.0)) / 120.0) ** 2 + ((depth - 55.0) / 55.0) ** 2))
    as_ppm = (35.0 + 340.0 * as_corr) * np.exp(0.35 * gf_as - 0.5 * 0.35**2)
    as_ppm = np.where(is_air, 0.0, np.clip(as_ppm, 5.0, 1200.0))

    # Bulk density (t/m3): varies by weathering and lithology, 0.0 in air blocks
    density = np.where(
        is_air,
        0.0,
        np.where(
            weathering == 1,
            2.35,
            np.where(
                weathering == 2,
                2.56,
                np.where(core_env > 0.45, 2.72, 2.78),
            ),
        ),
    ).astype(np.float64)

    # Geotechnical domains:
    # 1 = weathered cap (<42 m depth), 2 = west competent volcanics,
    # 3 = east fractured shear zone (x > xc_mid + 45 m), 4 = deep potassic intrusive
    geotech = np.where(
        depth < 42.0,
        1,
        np.where(
            cx > xc_mid + 45.0,
            3,
            np.where(core_env > 0.38, 4, 2),
        ),
    ).astype(np.int32)

    # Slope domains used for precedence: 1 = weathered/shallow, 2 = west wall, 3 = east shear
    slope_domain = np.where(depth < 42.0, 1, np.where(cx > xc_mid + 45.0, 3, 2)).astype(np.int32)

    n = nx * ny * nz
    model: dict[str, Any] = {
        "protocol": 1,
        "kind": "block_model",
        "layout": "regular",
        "origin": (x_origin, y_origin, z_origin),
        "size": (dx, dy, dz),
        "count": (nx, ny, nz),
        "rotation": (0.0, 0.0, 0.0),
        "columns": {
            "density": density.ravel(),
            "cu": cu.ravel(),
            "au": au.ravel(),
            "as_ppm": as_ppm.ravel(),
            "weathering": weathering.ravel(),
            "domain": slope_domain.ravel(),
            "geotech": geotech.ravel(),
        },
        "units": {"density": "t/m3", "cu": "%", "au": "g/t", "as_ppm": "ppm"},
        "categories": {
            "weathering": {0: "air", 1: "leached", 2: "supergene", 3: "hypogene"},
            "geotech": {
                1: "weathered_cap",
                2: "west_volcanics",
                3: "east_shear",
                4: "potassic_core",
            },
        },
        "crs": None,
        "length_unit": "m",
    }

    # Realistic 15 m bench slope sectors (IRA ~39 deg weathered, ~48 deg west, ~41-44 deg east shear)
    slopes = SlopeSectorTable(
        [
            SlopeSectorRow(
                1, 0.0, face_angle_deg=58.0, bench_height_m=15.0, berm_width_m=9.5, min_berm_width_m=6.5
            ),
            SlopeSectorRow(
                2, 0.0, face_angle_deg=70.0, bench_height_m=15.0, berm_width_m=8.0, min_berm_width_m=5.5
            ),
            SlopeSectorRow(
                3, 0.0, face_angle_deg=62.0, bench_height_m=15.0, berm_width_m=9.5, min_berm_width_m=6.5
            ),
            SlopeSectorRow(
                3, 180.0, face_angle_deg=66.0, bench_height_m=15.0, berm_width_m=8.5, min_berm_width_m=6.0
            ),
        ],
        interp="cosine",
    )

    # Azimuthal 4-sector table for parametric pit design and wall checks (single design domain = 1)
    design_slopes = SlopeSectorTable(
        [
            SlopeSectorRow(
                1, 45.0, face_angle_deg=64.0, bench_height_m=15.0, berm_width_m=9.0, min_berm_width_m=6.0
            ),
            SlopeSectorRow(
                1, 135.0, face_angle_deg=62.0, bench_height_m=15.0, berm_width_m=9.5, min_berm_width_m=6.5
            ),
            SlopeSectorRow(
                1, 225.0, face_angle_deg=68.0, bench_height_m=15.0, berm_width_m=8.0, min_berm_width_m=5.5
            ),
            SlopeSectorRow(
                1, 315.0, face_angle_deg=70.0, bench_height_m=15.0, berm_width_m=8.0, min_berm_width_m=5.5
            ),
        ],
        interp="cosine",
    )

    # 2026 porphyry Cu economics: $9,200/t Cu, $650/t TC/RC+freight, $2.85/t mining
    econ = EconomicModel(
        [
            Destination("waste", kind="waste", mining_cost_per_t=2.85),
            Destination(
                "leach",
                grade_attr="cu",
                price=9200.0,
                selling_cost=650.0,
                recovery=0.58,
                grade_scale=0.01,
                mining_cost_per_t=2.85,
                processing_cost_per_t=5.40,
            ),
            Destination(
                "mill",
                grade_attr="cu",
                price=9200.0,
                selling_cost=650.0,
                recovery=0.89,
                grade_scale=0.01,
                mining_cost_per_t=2.85,
                processing_cost_per_t=15.50,
            ),
        ]
    )

    # Topography mesh covering the pit and surrounding dump area
    tx = np.linspace(x_origin - 350.0, x_origin + lx + 450.0, 25)
    ty = np.linspace(y_origin - 350.0, y_origin + ly + 350.0, 25)
    txx, tyy = np.meshgrid(tx, ty, indexing="xy")
    tz = _porphyry_topo_z(txx, tyy, xc_mid, yc_mid, z_top)
    topography = _surface_mesh(tx, ty, tz)

    # Undepressurized phreatic surface: ~155 m below terrain (~70 m above pit floor), sloping SW
    wz = tz - 155.0 + 0.02 * (txx - xc_mid)
    phreatic_surface = _surface_mesh(tx, ty, wz)

    # 28 m two-lane spiral ramp for 150-220 t haul trucks exiting SW outside the pit crest
    z_exit = float(
        _porphyry_topo_z(np.array(xc_mid - 360.0), np.array(yc_mid - 330.0), xc_mid, yc_mid, z_top)
    )
    ramp = RampRule(
        exit_point=(xc_mid - 360.0, yc_mid - 330.0, z_exit),
        exit_azimuth_deg=225.0,
        width_m=28.0,
        max_gradient=0.10,
        min_turn_radius_m=18.0,
    )

    # Waste dump footprint on the flat western valley apron (550 x 380 m)
    z_dump = float(
        np.floor(_porphyry_topo_z(np.array(x_origin - 180.0), np.array(yc_mid), xc_mid, yc_mid, z_top))
    )
    dump_toe = np.array(
        [
            [x_origin - 620.0, yc_mid - 210.0, z_dump],
            [x_origin - 70.0, yc_mid - 210.0, z_dump],
            [x_origin - 70.0, yc_mid + 170.0, z_dump],
            [x_origin - 620.0, yc_mid + 170.0, z_dump],
        ],
        dtype=np.float64,
    )

    # Hoek-Brown equivalent Mohr-Coulomb strengths for 200-240 m porphyry rock slopes
    strengths = [
        DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=23.5, cohesion_kpa=115.0, friction_deg=33.0),
        DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=27.0, cohesion_kpa=285.0, friction_deg=40.0),
        DomainStrength.mohr_coulomb(3, unit_weight_kn_m3=26.2, cohesion_kpa=195.0, friction_deg=36.0),
        DomainStrength.mohr_coulomb(4, unit_weight_kn_m3=27.5, cohesion_kpa=340.0, friction_deg=42.5),
    ]
    uncertainty = [
        StrengthUncertainty(
            1,
            cohesion_mean=115.0,
            cohesion_sd=22.0,
            friction_mean_deg=33.0,
            friction_sd_deg=2.4,
            rho_c_phi=-0.3,
        ),
        StrengthUncertainty(
            2,
            cohesion_mean=285.0,
            cohesion_sd=45.0,
            friction_mean_deg=40.0,
            friction_sd_deg=2.2,
            rho_c_phi=-0.3,
        ),
        StrengthUncertainty(
            3,
            cohesion_mean=195.0,
            cohesion_sd=36.0,
            friction_mean_deg=36.0,
            friction_sd_deg=2.5,
            rho_c_phi=-0.3,
        ),
        StrengthUncertainty(
            4,
            cohesion_mean=340.0,
            cohesion_sd=48.0,
            friction_mean_deg=42.5,
            friction_sd_deg=2.0,
            rho_c_phi=-0.3,
        ),
    ]
    acceptance = [SlopeAcceptance(scale="overall", fos_min=1.30, pof_max=0.05, source="Read & Stacey (2009)")]

    bundle: dict[str, Any] = {
        "model": model,
        "slopes": slopes,
        "design_slopes": design_slopes,
        "econ": econ,
        "topography": topography,
        "phreatic_surface": phreatic_surface,
        "ramp": ramp,
        "dump_toe": dump_toe,
        "strengths": strengths,
        "uncertainty": uncertainty,
        "acceptance": acceptance,
        "meta": {
            "name": "Cordillera Porphyry Cu-Au",
            "scale": scale,
            "seed": seed,
            "n_blocks": n,
            "n_rock_blocks": int((~is_air).sum()),
            "x_center": xc_mid,
            "y_center": yc_mid,
            "z_top": z_top,
        },
    }

    if n_realisations > 0:
        cu_sims = np.empty((n, n_realisations), dtype=np.float64)
        au_sims = np.empty((n, n_realisations), dtype=np.float64)
        base_cu = cu.ravel()
        base_au = au.ravel()
        air_flat = is_air.ravel()
        sigma_cu = 0.34
        sigma_au = 0.38
        # Spatially correlated conditional-style SGS perturbations: each realisation combines
        # a deposit-scale geological trend swing with a 3D anisotropic spectral field.
        meta_rng = np.random.default_rng(seed + 9001)
        for s in range(n_realisations):
            f_cu = _gaussian_field_3d(
                (nz, ny, nx), (dx, dy, dz), (140.0, 95.0, 70.0), seed=seed + 1000 + 2 * s, azimuth_deg=315.0
            ).ravel()
            f_au = _gaussian_field_3d(
                (nz, ny, nx), (dx, dy, dz), (120.0, 80.0, 60.0), seed=seed + 1001 + 2 * s, azimuth_deg=315.0
            ).ravel()
            global_swing = float(meta_rng.normal(0.0, 0.14))
            mult_cu = np.exp(sigma_cu * (0.78 * f_cu + 0.62 * global_swing) - 0.5 * (sigma_cu * 0.80) ** 2)
            mult_au = np.exp(
                sigma_au * (0.55 * f_cu + 0.55 * f_au + 0.62 * global_swing) - 0.5 * (sigma_au * 0.80) ** 2
            )
            cu_sims[:, s] = np.where(air_flat, 0.0, np.clip(base_cu * mult_cu, 0.0, 4.5))
            au_sims[:, s] = np.where(air_flat, 0.0, np.clip(base_au * mult_au, 0.0, 3.5))
        # Rescale mildly so ensemble mean matches base_cu/base_au in rock blocks
        mean_cu = cu_sims.mean(axis=1)
        ratio_cu = np.where(mean_cu > 1e-12, base_cu / np.maximum(mean_cu, 1e-12), 1.0)
        cu_sims *= ratio_cu[:, None]
        mean_au = au_sims.mean(axis=1)
        ratio_au = np.where(mean_au > 1e-12, base_au / np.maximum(mean_au, 1e-12), 1.0)
        au_sims *= ratio_au[:, None]
        bundle["realisations"] = {"cu": cu_sims, "au": au_sims}

    return bundle


def orogenic_au_vein(
    seed: int = 2026,
    *,
    n_levels: int = 6,
    n_realisations: int = 0,
) -> dict[str, Any]:
    """Build a realistic Archean steeply dipping shear-hosted gold vein underground deposit.

    A 74-degree dipping quartz-sulphide shear runs 180 m along strike across ``n_levels``
    20 m sublevels (default 6 levels = 120 m vertical, from -320 m RL to -200 m RL).
    Three steeply plunging high-grade ore shoots create pinch-and-swell true widths
    (2.0 to 7.8 m) and spatially correlated gold grades (0.15 g/t barren metabasalt
    wallrock, 1.5 g/t selvage halo, 5.0 to 12.0 g/t in high-grade shoots).

    Parameters
    ----------
    seed
        Deterministic seed controlling the 3D anisotropic grade field and realisations.
    n_levels
        Number of 20 m sublevels (between 3 and 8; default 6).
    n_realisations
        Number of spatially correlated grade realisations along the plunging shoots.

    Returns
    -------
    dict
        Bundle containing ``model``, ``framework`` (``StopeFramework``), ``rules``
        (``StopeRules``), ``pillars`` (``PillarRules`` in ``"pillar"`` mode),
        ``fill_pillars`` (``PillarRules`` in ``"fill"`` mode), ``econ`` (``EconomicModel``),
        ``dev_rules`` (``DevelopmentRules``), ``level_opening_costs`` (dict),
        ``shaft_scenario`` (mine-scale shaft/orepass inputs), and optionally
        ``realisations`` (dict with ``"au"`` and ``"density"`` arrays of shape
        ``(N, n_realisations)``).
    """
    if not (3 <= n_levels <= 8):
        raise InvalidInput(f"n_levels must be between 3 and 8; got {n_levels}")
    if n_realisations < 0:
        raise InvalidInput(f"n_realisations must be >= 0; got {n_realisations}")

    dip_deg = 74.0
    cot_dip = 1.0 / np.tan(np.radians(dip_deg))
    level_interval = 20.0
    strike_len = 180.0
    section_spacing = 5.0
    u_count = int(strike_len / section_spacing)  # 36 sections of 5 m
    z_base = -200.0 - n_levels * level_interval

    # Block model spans the full leaning vein corridor with generous footwall/hangingwall buffer
    dx, dy, dz = 2.0, 5.0, 5.0
    z_min = z_base - 10.0
    z_max = -200.0 + 10.0
    nz = round((z_max - z_min) / dz)
    ny = u_count + 4
    # Lattice w=0..40 m leans along x = w - (z - z_base) * cot_dip
    x_lean = (z_max - z_base) * cot_dip
    x_min = -x_lean - 14.0
    x_max = 56.0
    nx = int(np.ceil((x_max - x_min) / dx))
    origin = np.array([x_min, -10.0, z_min], dtype=np.float64)
    size = np.array([dx, dy, dz], dtype=np.float64)
    count = np.array([nx, ny, nz], dtype=np.int64)

    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx = origin[0] + (ix + 0.5) * dx
    cy = origin[1] + (iy + 0.5) * dy
    cz = origin[2] + (iz + 0.5) * dz

    # Vein-plane coordinates: w across vein (0 at fw side), u along strike, v up-dip
    dz_rel = cz - z_base
    w = cx + dz_rel * cot_dip
    # Subtle structural undulation of the shear plane (+/- 2.2 m)
    w_center = 18.0 + 1.8 * np.sin(cy / 34.0 + 0.4) + 1.1 * np.cos(dz_rel / 42.0)

    # Three steeply plunging ore shoots (plunge ~60 deg north along strike)
    plunge = cy - 0.55 * dz_rel
    shoot_1 = np.exp(-0.5 * ((plunge - 22.0) / 22.0) ** 2)
    shoot_2 = np.exp(-0.5 * ((plunge - 88.0) / 26.0) ** 2)
    shoot_3 = np.exp(-0.5 * ((plunge - 148.0) / 20.0) ** 2)
    shoot_env = np.clip(0.95 * shoot_1 + 1.10 * shoot_2 + 0.85 * shoot_3, 0.0, 1.25)

    # Pinch-and-swell half-width (m): 1.1 m in pinch zones up to 3.9 m inside shoots
    half_width = 1.1 + 2.5 * shoot_env
    dist_vein = np.abs(w - w_center)
    in_vein = dist_vein <= half_width
    in_halo = (~in_vein) & (dist_vein <= half_width + 2.5)

    gf_au = _gaussian_field_3d((nz, ny, nx), (dx, dy, dz), (8.0, 40.0, 35.0), seed=seed, azimuth_deg=0.0)
    vein_grade = (2.8 + 6.4 * shoot_env) * np.exp(0.32 * gf_au - 0.5 * 0.32**2)
    halo_grade = (0.7 + 1.1 * shoot_env) * np.exp(0.30 * gf_au - 0.5 * 0.30**2)
    host_grade = 0.14 * np.exp(0.25 * gf_au - 0.5 * 0.25**2)

    au = np.where(in_vein, vein_grade, np.where(in_halo, halo_grade, host_grade))
    au = np.clip(au, 0.02, 24.0)
    density = np.where(in_vein, 2.92, np.where(in_halo, 2.86, 2.80)).astype(np.float64)
    # Two structural domains: upper oxidised/transitional shear (above -260 m RL) vs fresh deep shear
    domain = np.where(cz >= -260.0, 1, 2).astype(np.int32)

    model: dict[str, Any] = {
        "protocol": 1,
        "kind": "block_model",
        "layout": "regular",
        "origin": origin,
        "size": size,
        "count": count,
        "rotation": np.zeros(3, dtype=np.float64),
        "columns": {
            "density": density.ravel(),
            "au": au.ravel(),
            "domain": domain.ravel(),
        },
        "units": {"density": "t/m3", "au": "g/t"},
        "categories": {"domain": {1: "upper_shear", 2: "deep_fresh_shear"}},
        "crs": None,
        "length_unit": "m",
    }

    framework = StopeFramework.planar(
        model,
        origin=(0.0, 0.0, z_base),
        strike_deg=0.0,
        dip_deg=dip_deg,
        section_spacing_m=section_spacing,
        level_interval_m=level_interval,
        cell_m=2.0,
        u_count=u_count,
        v_count=n_levels,
        w_count=20,
    )

    rules = StopeRules(
        length_m=(15.0, 25.0),
        true_width_m=(3.0, 12.0),
        skins_m=(0.5, 0.5, 0.3, 0.3),
        cutoff_grade=2.8,
        grade_attr="au",
        wall_step_cells=1,
    )
    pillars = PillarRules(mode="pillar", rib_pillar_m=5.0, sill_pillar_m=5.0, substope_pillar_m=2.5)
    fill_pillars = PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=5.0, substope_pillar_m=2.5)

    # 2026 underground gold economics: $90/g (~$2,800/oz), 93% mill rec, $65/t stoping, $32/t proc+G&A
    econ = EconomicModel(
        [
            Destination("waste", kind="waste", mining_cost_per_t=0.0),
            Destination(
                "mill",
                grade_attr="au",
                price=90.0,
                recovery=0.93,
                mining_cost_per_t=65.0,
                processing_cost_per_t=32.0,
            ),
        ]
    )

    # Portal breakout from existing upper mine decline at z = -180 m RL on footwall side
    dev_rules = DevelopmentRules(
        portal_pose=(-185.0, 90.0, -180.0, 90.0),
        stope_standoff_m=25.0,
        footwall_drive_offset_m=15.0,
        min_radius_m=25.0,
        max_gradient=1.0 / 7.0,
    )
    level_opening_costs = {lv: 3.8e5 for lv in range(n_levels)}

    # Mine-scale deeper hoisting shaft & orepass scenario (two declines, -300 to -900 m RL)
    d0_levels = np.arange(-300.0, -901.0, -100.0)
    d1_levels = np.arange(-300.0, -701.0, -100.0)
    access_xy = np.vstack(
        [
            np.column_stack([0.85 * (-300.0 - d0_levels), np.zeros(len(d0_levels))]),
            np.column_stack([0.60 * (-300.0 - d1_levels), 180.0 + 0.25 * (-300.0 - d1_levels)]),
        ]
    )
    access_rl = np.concatenate([d0_levels, d1_levels])
    ore_tonnes = np.array([1.2, 2.1, 3.4, 4.2, 3.8, 2.6, 1.5, 0.9, 1.6, 2.1, 1.7, 1.1]) * 1e6
    shaft_scenario = {
        "access_xy": access_xy,
        "access_rl": access_rl,
        "ore_tonnes": ore_tonnes,
        "decline": [0] * len(d0_levels) + [1] * len(d1_levels),
        "decline_gradient": [1.0 / 7.0, 1.0 / 6.5],
        "standoff_line": ((820.0, -250.0), (880.0, 620.0)),
        "surface_rl": 0.0,
        "shaft_sump_m": 120.0,
        "shaft_cost_per_m": 32000.0,
        "orepass_cost_per_m": 1650.0,
        "orepass_fixed_cost": 1.4e6,
        "drive_cost_per_m": 4200.0,
        "drive_haul_cost_per_tkm": 0.85,
        "decline_up_cost_per_tkm": 0.90,
        "decline_down_cost_per_tkm": 1.05,
    }

    bundle: dict[str, Any] = {
        "model": model,
        "framework": framework,
        "rules": rules,
        "pillars": pillars,
        "fill_pillars": fill_pillars,
        "econ": econ,
        "dev_rules": dev_rules,
        "level_opening_costs": level_opening_costs,
        "shaft_scenario": shaft_scenario,
        "meta": {
            "name": "Archean Orogenic Au Vein",
            "dip_deg": dip_deg,
            "z_base": z_base,
            "level_interval_m": level_interval,
            "n_levels": n_levels,
            "strike_length_m": strike_len,
            "seed": seed,
        },
    }

    if n_realisations > 0:
        n = int(np.prod(count))
        au_sims = np.empty((n, n_realisations), dtype=np.float64)
        rho_sims = np.empty((n, n_realisations), dtype=np.float64)
        base_au = au.ravel()
        base_rho = density.ravel()
        meta_rng = np.random.default_rng(seed + 7001)
        sigma = 0.38
        for s in range(n_realisations):
            f = _gaussian_field_3d(
                (nz, ny, nx), (dx, dy, dz), (10.0, 48.0, 40.0), seed=seed + 2000 + s, azimuth_deg=0.0
            ).ravel()
            swing = float(meta_rng.normal(0.0, 0.16))
            mult = np.exp(sigma * (0.78 * f + 0.62 * swing) - 0.5 * (sigma * 0.82) ** 2)
            au_sims[:, s] = np.clip(base_au * mult, 0.01, 30.0)
            rho_sims[:, s] = base_rho * (1.0 + 0.018 * np.tanh(mult - 1.0))
        mean_au = au_sims.mean(axis=1)
        au_sims *= (base_au / np.maximum(mean_au, 1e-12))[:, None]
        bundle["realisations"] = {"au": au_sims, "density": rho_sims}

    return bundle


def acads_slope_benchmark() -> dict[str, Any]:
    """Return the canonical ACADS 1(a) slope stability referee benchmark.

    Source: Donald and Giam (1989), *Soil Slope Stability Programs Review*, ACADS
    Publication No. U255. A homogeneous 2H:1V dry slope 10 m high with
    ``c' = 3 kPa``, ``phi' = 19.6 deg``, and ``gamma = 20 kN/m3``.
    The referee factor of safety is 1.00 and the published GLE oracle band is
    0.984 to 0.986.

    Returns
    -------
    dict
        Keys: ``profile_xy``, ``strengths``, ``bottom_y``, ``referee_fos``,
        ``oracle_band``, and ``citation``.
    """
    return {
        "profile_xy": np.array([[0.0, 25.0], [20.0, 25.0], [40.0, 35.0], [70.0, 35.0]], dtype=np.float64),
        "strengths": [
            DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=3.0, friction_deg=19.6)
        ],
        "bottom_y": 20.0,
        "referee_fos": 1.00,
        "oracle_band": (0.984, 0.986),
        "citation": "Donald & Giam (1989), ACADS Soil Slope Stability Programs Review, Problem 1(a)",
    }


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_minelib(
    blocks_path: str | Path,
    prec_path: str | Path | None = None,
    *,
    upit_path: str | Path | None = None,
    block_size: tuple[float, float, float] = (10.0, 10.0, 10.0),
) -> dict[str, Any]:
    """Load a local MineLib open-pit benchmark instance (Espinoza et al., 2013).

    MineLib instances (such as ``newman1``, ``zuck_small``, ``kd``, ``marvin``, and
    ``mclaughlin_limit``) are published for open research at
    ``https://mansci-web.uai.cl/minelib/``. Because MineLib carries research-only terms
    without an explicit MIT/CC0 redistribution license, this loader reads user-supplied
    local ``.blocks``, ``.prec``, and optional ``.upit`` files (plain or ``.gz``) and
    converts them into ``mineplanning`` structures.

    Parameters
    ----------
    blocks_path
        Path to a MineLib ``.blocks`` (or ``.blocks.gz``) file. Each row starts with
        ``id x y z [extra columns...]``.
    prec_path
        Optional path to the matching ``.prec`` (or ``.prec.gz``) precedence file, where
        each line holds ``block_id num_preds pred_1 ... pred_k``.
    upit_path
        Optional path to the matching ``.upit`` (or ``.upit.gz``) metadata file providing
        ``NAME``, ``NBLOCKS``, and ``OBJECTIVE_FUNCTION`` block values.
    block_size
        Assumed block dimensions ``(dx, dy, dz)`` in metres for the regular grid wrapper.

    Returns
    -------
    dict
        Keys: ``block_ids``, ``ijk`` (int64 ``(N, 3)``), ``extra_columns`` (list of
        float64 arrays parsed from trailing columns), ``values`` (float64 array of
        length ``N`` if ``upit_path`` is given, else ``None``), ``graph``
        (``PrecedenceGraph`` if ``prec_path`` is given, else ``None``), ``arcs``
        (int64 ``(E, 2)`` array if ``prec_path`` is given, else ``None``), and ``meta``.
    """
    bpath = Path(blocks_path)
    if not bpath.is_file():
        raise InvalidInput(f"MineLib blocks file not found: {bpath}")

    ids: list[int] = []
    ijk_rows: list[tuple[int, int, int]] = []
    extras: list[list[float]] = []
    with _open_text(bpath) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith(("%", "#")):
                continue
            parts = s.split()
            if len(parts) < 4:
                continue
            ids.append(int(parts[0]))
            ijk_rows.append((int(parts[1]), int(parts[2]), int(parts[3])))
            extras.append([float(tok) for tok in parts[4:]])

    if not ids:
        raise InvalidInput(f"No block rows found in {bpath}")

    n_blocks = len(ids)
    id_to_idx = {bid: i for i, bid in enumerate(ids)}
    ijk = np.asarray(ijk_rows, dtype=np.int64)
    n_extra = min(len(row) for row in extras)
    extra_cols = [np.array([row[c] for row in extras], dtype=np.float64) for c in range(n_extra)]

    arcs = None
    graph = None
    if prec_path is not None:
        ppath = Path(prec_path)
        if not ppath.is_file():
            raise InvalidInput(f"MineLib prec file not found: {ppath}")
        arc_list: list[tuple[int, int]] = []
        with _open_text(ppath) as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith(("%", "#")):
                    continue
                parts = s.split()
                if len(parts) < 2:
                    continue
                b_idx = id_to_idx[int(parts[0])]
                k = int(parts[1])
                for tok in parts[2 : 2 + k]:
                    arc_list.append((b_idx, id_to_idx[int(tok)]))
        arcs = np.asarray(arc_list, dtype=np.int64).reshape(-1, 2)
        graph = PrecedenceGraph(n_blocks, arcs)

    values = None
    meta: dict[str, Any] = {
        "n_blocks": n_blocks,
        "block_size": tuple(float(v) for v in block_size),
        "citation": "Espinoza, Goycoolea, Moreno & Newman (2013), MineLib, Annals of Operations Research 206(1), 93-114",
    }
    if upit_path is not None:
        upath = Path(upit_path)
        if not upath.is_file():
            raise InvalidInput(f"MineLib upit file not found: {upath}")
        values = np.zeros(n_blocks, dtype=np.float64)
        in_obj = False
        with _open_text(upath) as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith(("%", "#")):
                    continue
                if s.startswith("NAME:"):
                    meta["name"] = s.split(":", 1)[1].strip()
                elif s.startswith("OBJECTIVE_FUNCTION:"):
                    in_obj = True
                elif s.startswith("EOF"):
                    break
                elif in_obj:
                    parts = s.split()
                    if len(parts) >= 2:
                        values[id_to_idx[int(parts[0])]] = float(parts[1])

    return {
        "block_ids": np.asarray(ids, dtype=np.int64),
        "ijk": ijk,
        "extra_columns": extra_cols,
        "values": values,
        "arcs": arcs,
        "graph": graph,
        "meta": meta,
    }
