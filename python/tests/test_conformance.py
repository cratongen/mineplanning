"""Additional invariant and conformance checks across pit, stope, design, and slope APIs.

Every check compares library outputs against independent closed forms, brute-force
oracles, or numerical quadrature written directly in NumPy and stdlib math.
"""

from __future__ import annotations

import math

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row


def _ring_area(r: np.ndarray) -> float:
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _perimeter(r: np.ndarray) -> float:
    d = np.roll(r, -1, axis=0) - r
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def _turning_angles(r: np.ndarray) -> np.ndarray:
    e = np.roll(r, -1, axis=0) - r
    a = np.arctan2(e[:, 1], e[:, 0])
    return np.mod(a - np.roll(a, 1) + np.pi, 2.0 * np.pi) - np.pi


def _ring_crossings(ring: np.ndarray, axis: int, value: float) -> np.ndarray:
    a, b = ring[:, :2], np.roll(ring[:, :2], -1, axis=0)
    hit = (a[:, axis] - value) * (b[:, axis] - value) <= 0
    hit &= a[:, axis] != b[:, axis]
    t = (value - a[hit, axis]) / (b[hit, axis] - a[hit, axis])
    return a[hit, 1 - axis] + t * (b[hit, 1 - axis] - a[hit, 1 - axis])


# ---------------------------------------------------------------------------
# Pit optimization and warm-started nested shells
# ---------------------------------------------------------------------------


def test_warm_start_mergers_and_three_destination_nesting():
    """Three-destination nested shells nest across 30 sections and warm-start cuts mergers."""
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    common = {"mining_cost_per_t": 2.5}
    metal = {"grade_attr": "cu", "price": 8500.0, "selling_cost": 500.0, "grade_scale": 0.01}
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", **common),
            mp.Destination("leach", recovery=0.55, processing_cost_per_t=4.0, **metal, **common),
            mp.Destination("mill", recovery=0.88, processing_cost_per_t=14.0, **metal, **common),
        ]
    )
    rfs = np.array([0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    nx, ny, nz = 12, 1, 5
    n = nx * ny * nz
    base = Blocks((nx, ny, nz), columns={"domain": np.ones(n, np.int32), "density": np.full(n, 2.7)})
    graph = mp.build_slope_precedence(base, slopes, max_bench_span=3)
    rng = np.random.default_rng(20261213)
    warm_mergers = 0
    cold_mergers = 0
    for sec in range(30):
        cu = rng.lognormal(mean=-1.1, sigma=0.85, size=n)
        model = Blocks(
            (nx, ny, nz),
            columns={"domain": np.ones(n, np.int32), "density": np.full(n, 2.7), "cu": cu},
        )
        warm = mp.solve_nested_shells(
            model, graph, econ, revenue_factors=rfs, warm_start=True, rule="lowest_label"
        )
        cold = mp.solve_nested_shells(
            model, graph, econ, revenue_factors=rfs, warm_start=False, rule="lowest_label"
        )
        warm_mergers += sum(s.record.mergers for s in warm.shells)
        cold_mergers += sum(s.record.mergers for s in cold.shells)
        for k in range(len(rfs)):
            assert np.array_equal(warm.shells[k].mask, cold.shells[k].mask), (sec, k)
            if k + 1 < len(rfs):
                assert np.all(warm.shells[k].mask <= warm.shells[k + 1].mask), (sec, k)
    assert warm_mergers < cold_mergers

    # Default revenue factor sequence spans 0.30 to 1.50 in steps of 0.025 (49 shells).
    default_shells = mp.solve_nested_shells(model, graph, econ)
    assert len(default_shells.revenue_factors) == 49
    assert default_shells.revenue_factors[0] == pytest.approx(0.30, abs=1e-12)
    assert default_shells.revenue_factors[-1] == pytest.approx(1.50, abs=1e-12)
    np.testing.assert_allclose(np.diff(default_shells.revenue_factors), 0.025, atol=1e-12)


# ---------------------------------------------------------------------------
# 2D offset kernel, slope-sector table, bench geometry, Dubins, and cleanup
# ---------------------------------------------------------------------------


def test_convex_mitre_and_round_offset_areas():
    """Mitre and round offsets of a square and an equilateral triangle match closed forms.

    Design note (docs/design/M7-parametric-pit-and-dump-design.md): round joins use
    circumscribed arc chords so the offset never falls inside the Minkowski sum. With a
    fine arc step (0.5 deg) the round area matches A + P d + pi d^2 within 1e-5 relative;
    at the default 5 deg step it matches the exact circumscribed formula to 1e-8.
    """
    square = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]])
    eq_tri = np.array([[0.0, 0.0], [30.0, 0.0], [15.0, 15.0 * math.sqrt(3.0)]])
    d = 2.5
    for poly in (square, eq_tri):
        a0 = _ring_area(poly)
        perim = _perimeter(poly)
        phi = _turning_angles(poly)
        # All turning angles are <= 120 deg, so mitre length d / cos(phi / 2) <= 2 d (no bevel).
        (mitre,) = mp.offset_polygon(poly, d, join="mitre")
        expected_mitre = a0 + perim * d + d * d * float(np.sum(np.tan(phi / 2.0)))
        assert _ring_area(mitre) == pytest.approx(expected_mitre, rel=1e-6)

        (rnd_fine,) = mp.offset_polygon(poly, d, join="round", arc_step_deg=0.5)
        expected_round = a0 + perim * d + math.pi * d * d
        assert _ring_area(rnd_fine) == pytest.approx(expected_round, rel=1e-5)
        assert _ring_area(rnd_fine) >= expected_round


def test_variable_distance_offset_edges_and_inward_vanish():
    """Variable per-segment offsets place each edge on its own moved line; deep inward offsets vanish.

    Design note (docs/design/M7-parametric-pit-and-dump-design.md): outward offsets with
    unequal per-segment distances also union each segment's swept strip and round end disk
    so corners never sit closer than the steeper neighbour's offset distance. On the straight
    span away from the corner disks, each edge lies on its exact moved line.
    """
    rect = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]])
    d_in = np.array([-1.0, -2.0, -3.0, -4.0])
    (inner,) = mp.offset_polygon(rect, d_in, join="mitre")
    assert inner[:, 0].min() == pytest.approx(4.0, abs=1e-9)
    assert inner[:, 0].max() == pytest.approx(38.0, abs=1e-9)
    assert inner[:, 1].min() == pytest.approx(1.0, abs=1e-9)
    assert inner[:, 1].max() == pytest.approx(17.0, abs=1e-9)
    assert _ring_area(inner) == pytest.approx(34.0 * 16.0, abs=1e-9)

    # Inward offset strictly beyond half-width vanishes.
    assert mp.offset_polygon(rect, -12.0, join="mitre") == ()

    d_out = np.array([1.0, 2.0, 3.0, 4.0])
    (outer,) = mp.offset_polygon(rect, d_out, join="mitre")
    # Intersecting the outer ring along the midlines x = 20 and y = 10 checks each moved edge.
    ys = _ring_crossings(outer, 0, 20.0)
    xs = _ring_crossings(outer, 1, 10.0)
    assert ys.min() == pytest.approx(-1.0, abs=1e-9)
    assert xs.max() == pytest.approx(42.0, abs=1e-9)
    assert ys.max() == pytest.approx(23.0, abs=1e-9)
    assert xs.min() == pytest.approx(-4.0, abs=1e-9)


def test_slope_sector_berm_roundtrip_and_min_berm_clamp():
    """Slope sector table interpolates azimuths, round-trips berm widths, and clamps to min_berm."""
    # Two sectors: at 0 deg, alpha=60, H=15, B=10 -> beta=38.79 deg, advance=18.66 m.
    # At 180 deg, alpha=70, H=15, B=4 -> steeper beta; near 170 deg solved B falls below B_min.
    r0 = mp.SlopeSectorRow(1, 0.0, 60.0, 15.0, 10.0, 6.0)
    r1 = mp.SlopeSectorRow(1, 180.0, 70.0, 15.0, 4.0, 4.0)
    advance = 15.0 / math.tan(math.radians(60.0)) + 10.0
    assert advance == pytest.approx(18.660254, abs=1e-5)
    assert r0.inter_ramp_deg == pytest.approx(38.79, abs=0.005)

    table = mp.SlopeSectorTable([r0, r1], interp="cosine")
    # At knots, face_parameters round-trips the row's berm with no clamp.
    alpha, h, berm, clamped = table.face_parameters(1, 0.0)
    assert (alpha, h, clamped) == (60.0, 15.0, False)
    assert berm == pytest.approx(10.0, abs=1e-12)
    beta_back = math.degrees(math.atan2(h, h / math.tan(math.radians(alpha)) + berm))
    assert beta_back == pytest.approx(table.inter_ramp_angle(1, 0.0), abs=1e-12)

    # Just before 180 deg, sector 0 still sets alpha=60 and B_min=6 while interpolated beta is steep.
    alpha_c, h_c, berm_c, clamped_c = table.face_parameters(1, 175.0)
    assert clamped_c is True
    assert alpha_c == 60.0 and berm_c == 6.0
    achieved = math.degrees(math.atan2(h_c, h_c / math.tan(math.radians(alpha_c)) + berm_c))
    assert achieved < table.inter_ramp_angle(1, 175.0)

    # Negative and >= 360 azimuths wrap cleanly for both cosine and stepped sector lookup.
    for az in (0.0, 45.0, 135.0, 225.0, 315.0):
        assert table.inter_ramp_angle(1, az - 360.0) == pytest.approx(
            table.inter_ramp_angle(1, az), abs=1e-12
        )
        assert table.inter_ramp_angle(1, az + 720.0) == pytest.approx(
            table.inter_ramp_angle(1, az), abs=1e-12
        )
    stepped = mp.SlopeSectorTable([r0, r1], interp="none")
    for az, expected_alpha in (
        (0.0, 60.0),
        (179.9, 60.0),
        (180.0, 70.0),
        (359.9, 70.0),
        (-10.0, 70.0),
        (-190.0, 60.0),
        (370.0, 60.0),
    ):
        assert stepped.face_parameters(1, az)[0] == expected_alpha


def test_bench_geometry_advance_and_ramp_flattens_osa():
    """Designed pit OSA matches bench-and-berm geometry and flattens when a ramp crosses a wall."""
    dx = 10.0
    nx, ny, nz = 40, 40, 6
    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (ix + 0.5) * dx, (iy + 0.5) * dx
    n = nx * ny * nz
    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (dx, dx, dx),
        "count": (nx, ny, nz),
        "columns": {
            "domain": np.ones(n, np.int32),
            "density": np.full(n, 2.7),
            "au": np.full(n, 1.0),
        },
    }
    shell = (np.hypot(cx - 200.0, cy - 200.0) < 50.0 + 8.0 * iz).reshape(-1)
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, dx, 6.0, 4.0)])
    no_ramp = mp.design_pit(model, shell, slopes, min_floor_width_m=30.0, smoothing_radius_m=20.0)
    ramp = mp.RampRule(
        exit_point=(200.0, 360.0, 60.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
    )
    with_ramp = mp.design_pit(
        model, shell, slopes, ramps=[ramp], min_floor_width_m=30.0, smoothing_radius_m=20.0
    )
    assert no_ramp.is_valid and with_ramp.is_valid
    osa_plain = np.asarray(no_ramp.sector_osa()["osa_deg"])
    osa_ramp = np.asarray(with_ramp.sector_osa()["osa_deg"])
    # At least one cardinal sector is crossed by the spiral ramp and becomes flatter.
    assert np.any(osa_ramp < osa_plain - 1.0)
    assert float(osa_ramp.mean()) < float(osa_plain.mean())


def test_designed_crest_matches_precedence_cone_on_four_azimuths():
    """Shared SlopeSectorTable aligns pit-design crest advance with slope-precedence cones."""
    dx = 10.0
    nx, ny, nz = 40, 40, 6
    _iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (ix + 0.5) * dx, (iy + 0.5) * dx
    n = nx * ny * nz
    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (dx, dx, dx),
        "count": (nx, ny, nz),
        "columns": {"domain": np.ones(n, np.int32), "density": np.full(n, 2.7)},
    }
    rows = [(315.0, 75.0, 8.0), (45.0, 65.0, 6.0), (135.0, 70.0, 7.0), (225.0, 60.0, 9.0)]
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, az, face, dx, berm, 4.0) for az, face, berm in rows])
    shell = ((cx > 160.0) & (cx < 240.0) & (cy > 160.0) & (cy < 240.0)).reshape(-1)
    pit = mp.design_pit(model, shell, slopes, min_floor_width_m=30.0)
    assert pit.is_valid
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=nz - 1)

    # From one floor cell at the centre of the grid, compare the precedence cone's reach
    # at elevation dz = (nz - 1) * dx along each cardinal azimuth against the table's inter-ramp
    # angle and the designed pit's inter-ramp wall run over (nz - 1) benches.
    mid_ix, mid_iy = nx // 2, ny // 2
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[mid_ix + nx * mid_iy] = True
    closed = graph.closure_of(seed_mask).reshape(nz, ny, nx)
    top_slice = closed[nz - 1]
    top_toe = pit.string(nz - 1, "toe").coords
    bot_toe = pit.string(0, "toe").coords
    dz = (nz - 1) * dx

    for az, (axis, sign) in ((0.0, (1, 1)), (90.0, (0, 1)), (180.0, (1, -1)), (270.0, (0, -1))):
        beta = slopes.inter_ramp_angle(1, az)
        expected_run = dz / math.tan(math.radians(beta))
        # Designed toe-to-toe advance on the straight middle of each wall equals dz cot(beta).
        top_hits = _ring_crossings(top_toe, 1 - axis, 200.0)
        bot_hits = _ring_crossings(bot_toe, 1 - axis, 200.0)
        if sign > 0:
            got_run = float(top_hits.max() - bot_hits.max())
        else:
            got_run = float(bot_hits.min() - top_hits.min())
        assert got_run == pytest.approx(expected_run, abs=1e-5)

        # Precedence cone on the block grid reaches floor(expected_run / dx) blocks along the axis.
        expected_cells = math.floor(expected_run / dx + 1e-9)
        if axis == 1:
            line = top_slice[:, mid_ix]
            reach = (
                (int(np.flatnonzero(line).max()) - mid_iy)
                if sign > 0
                else (mid_iy - int(np.flatnonzero(line).min()))
            )
        else:
            line = top_slice[mid_iy, :]
            reach = (
                (int(np.flatnonzero(line).max()) - mid_ix)
                if sign > 0
                else (mid_ix - int(np.flatnonzero(line).min()))
            )
        assert reach == expected_cells, (az, reach, expected_cells)


def test_graded_dubins_inside_edge_gradient_and_loop_bounds():
    """Curved Dubins segments enforce g_c = g R_i / R_c, high loops sit in [r, 2r), never longer than whole-loop."""
    r, g = 25.0, 1.0 / 7.0
    # Inside-edge gradient formula on a curved high-altitude path with width = 6 m.
    width = 6.0
    p = mp.dubins_path_3d(
        (0.0, 0.0, 0.0, 0.0), (40.0, 0.0, -50.0, 90.0), min_radius_m=r, max_gradient=g, tunnel_width_m=width
    )
    assert p.altitude_case == "high"
    for turn, seg_len, radius, grad in p.segments:
        if turn != "S" and seg_len > 0.0:
            expected_gc = g * (radius - 0.5 * width) / radius
            assert abs(grad) == pytest.approx(expected_gc, abs=1e-12)

    # Zero-width graded Dubins across 200 poses: loop radius in [r, 2r) and plan length <= whole-loop.
    rng = np.random.default_rng(20261214)
    high_seen = 0
    for _ in range(200):
        start = (rng.uniform(-40, 40), rng.uniform(-40, 40), rng.uniform(-20, 20), rng.uniform(0, 360))
        end = (rng.uniform(-120, 120), rng.uniform(-120, 120), rng.uniform(-60, 60), rng.uniform(0, 360))
        path = mp.dubins_path_3d(start, end, min_radius_m=r, max_gradient=g, tunnel_width_m=0.0)
        l_short = path.shortest_planar_length_m
        l_star = abs(end[2] - start[2]) / g
        if l_star > l_short:
            whole_loops = math.ceil((l_star - l_short) / (2.0 * math.pi * r))
            whole_loop_len = l_short + whole_loops * 2.0 * math.pi * r
            assert path.planar_length_m <= whole_loop_len + 1e-6
        if path.altitude_case == "high":
            high_seen += 1
            assert path.loop_radius_m is not None
            assert r - 1e-9 <= path.loop_radius_m < 2.0 * r + 1e-9
    assert high_seen > 50


def test_string_cleanup_drops_cusp_loop_merges_short_and_drops_spike():
    """Cleanup drops inverted closed cusp loops, merges short segments, drops <15 deg spikes, and snaps benches."""
    # Closed CCW ring with an inverted (clockwise) cusp loop along its top edge.
    cusp = np.array(
        [
            [0.0, 0.0],
            [20.0, 0.0],
            [20.0, 20.0],
            [9.0, 20.0],
            [9.0, 22.0],
            [11.0, 22.0],
            [11.0, 20.0],
            [0.0, 20.0],
        ]
    )
    cleaned = mp.clean_string(cusp, closed=True)
    assert _ring_area(cleaned) == pytest.approx(400.0, abs=1e-3)
    assert cleaned[:, 1].max() == pytest.approx(20.0, abs=1e-3)

    # Short segment (0.4 m < 1.0 m) merged to midpoint.
    short_seg = np.array([[0.0, 0.0], [10.0, 0.0], [10.4, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])
    merged = mp.clean_string(short_seg, closed=True, min_segment_m=1.0, tolerance_m=0.0)
    diffs = np.roll(merged, -1, axis=0) - merged
    assert np.min(np.hypot(diffs[:, 0], diffs[:, 1])) >= 1.0 - 1e-9

    # Acute spike (< 15 deg interior angle) removed on an open string.
    spiky = np.array([[0.0, 0.0], [10.0, 0.0], [15.0, 0.2], [10.0, 0.4], [20.0, 0.4]])
    de_spiked = mp.clean_string(spiky, closed=False, min_segment_m=0.0, min_angle_deg=15.0, tolerance_m=0.0)
    assert len(de_spiked) < len(spiky)
    assert de_spiked[:, 0].max() == pytest.approx(20.0)

    # Segment-metric DP keeps a 5 m end spike past the chord end that infinite-line DP would drop.
    end_fold = np.array([[0.0, 0.0], [15.0, 0.0], [10.0, 0.0]])
    np.testing.assert_array_equal(mp.simplify_polyline(end_fold, 0.1), end_fold)

    # Bench snapping inclusive at 10, 1000, 654320, and 6543210.
    for z0 in (10.0, 1000.0, 654_320.0, 6_543_210.0):
        assert mp.snap_bench(z0 + 40.0, z0, 10.0) == 4
        assert mp.snap_bench(z0 + 40.0 - 1e-5, z0, 10.0) == 3


# ---------------------------------------------------------------------------
# Slope stability limit equilibrium and Monte Carlo checks
# ---------------------------------------------------------------------------


def _slab(beta_deg: float, z: float, n_long: float) -> tuple[np.ndarray, np.ndarray]:
    tb = math.tan(math.radians(beta_deg))
    length = n_long * z
    h = length * tb
    prof = np.array([[0.0, h], [10.0 * z, h], [10.0 * z + length, 0.0], [20.0 * z + length, 0.0]])

    def ground(x: float) -> float:
        return float(np.interp(x, prof[:, 0], prof[:, 1]))

    xa, xb = 10.0 * z + 2.0 * z, 10.0 * z + length - 2.0 * z
    entry, exit_ = xa - z / tb, xb + z / tb
    slip = np.array(
        [
            [entry, ground(entry)],
            [xa, ground(xa) - z],
            [xb, ground(xb) - z],
            [exit_, ground(exit_)],
        ]
    )
    return prof, slip


def test_infinite_slope_limit_and_end_wedge_decay():
    """Long planar slab with pore pressure converges to the infinite-slope closed form as ~1/L."""
    beta_deg, z, gamma, c, phi_deg, ru = 25.0, 2.0, 20.0, 5.0, 30.0, 0.2
    b = math.radians(beta_deg)
    u = ru * gamma * z
    closed = (c + (gamma * z * math.cos(b) ** 2 - u) * math.tan(math.radians(phi_deg))) / (
        gamma * z * math.sin(b) * math.cos(b)
    )
    soil = mp.DomainStrength.mohr_coulomb(
        1, unit_weight_kn_m3=gamma, cohesion_kpa=c, friction_deg=phi_deg, ru=ru
    )
    errors = {}
    for ratio in (200.0, 800.0):
        prof, slip = _slab(beta_deg, z, ratio)
        res = mp.solve_gle_surface(prof, [soil], slip_xy=slip, params=mp.SlopeCheckParams(n_slices=200))
        errors[ratio] = abs(res.fos_morgenstern_price - closed) / closed
    assert errors[800.0] < 0.01
    assert errors[200.0] / errors[800.0] >= 3.0


def test_lambda_zero_identities_with_pore_pressure_and_janbu_f0():
    """With pore pressure, lambda=0 matches Bishop and Janbu, Ordinary < Bishop, and 1 < f0 < 1.13."""
    facing = np.array([[0.0, 35.0], [30.0, 35.0], [50.0, 25.0], [70.0, 25.0]])
    c, phi_deg, ru = 3.0, 19.6, 0.2
    tp = math.tan(math.radians(phi_deg))
    soil = mp.DomainStrength.mohr_coulomb(
        1, unit_weight_kn_m3=20.0, cohesion_kpa=c, friction_deg=phi_deg, ru=ru
    )
    circle = (38.0, 52.0, 26.0)
    res = mp.solve_gle_surface(facing, [soil], circle=circle, params=mp.SlopeCheckParams(n_slices=40))
    t = res.slice_table
    w = np.asarray(t["weight_kn"])
    xbar = np.asarray(t["x_weight"])
    dx = np.asarray(t["x_right"]) - np.asarray(t["x_left"])
    dy = np.asarray(t["y_base_left"]) - np.asarray(t["y_base_right"])
    alpha = np.arctan(dy / dx)
    length = np.hypot(dx, dy)
    u = np.asarray(t["pore_pressure_kpa"])
    xm = 0.5 * (np.asarray(t["x_left"]) + np.asarray(t["x_right"]))
    ym = 0.5 * (np.asarray(t["y_base_left"]) + np.asarray(t["y_base_right"]))
    arm = np.abs(-np.sin(alpha) * (xm - circle[0]) - np.cos(alpha) * (ym - circle[1]))

    # Exact Bishop with chord lever arms d_i.
    drive = float(np.sum(w * (circle[0] - xbar)))
    f_b = 1.0
    for _ in range(500):
        ma = np.cos(alpha) + np.sin(alpha) * tp / f_b
        n_eff = (w - (c * length - u * length * tp) * np.sin(alpha) / f_b) / ma - u * length
        f_new = float(np.sum((c * length + n_eff * tp) * arm)) / drive
        if abs(f_new - f_b) < 1e-14:
            break
        f_b = f_new
    assert abs(res.fos_bishop - f_b) <= 1e-7

    # Textbook Bishop with constant radius R agrees within 0.5%.
    f_tb = 1.0
    for _ in range(500):
        ma = np.cos(alpha) + np.sin(alpha) * tp / f_tb
        f_new = float(np.sum((c * dx + (w - u * dx) * tp) / ma)) / float(np.sum(w * np.sin(alpha)))
        if abs(f_new - f_tb) < 1e-14:
            break
        f_tb = f_new
    assert abs(res.fos_bishop - f_tb) / f_tb < 0.005

    # Ordinary (Fellenius) understates FoS under pore pressure.
    f_ord = float(np.sum(c * length + (w * np.cos(alpha) - u * length) * tp)) / float(
        np.sum(w * np.sin(alpha))
    )
    assert f_ord < res.fos_bishop

    # Exact Janbu simplified force ratio and f0 bounds.
    f_j = 1.0
    for _ in range(500):
        ma = np.cos(alpha) + np.sin(alpha) * tp / f_j
        n_tot = (w - (c * length - u * length * tp) * np.sin(alpha) / f_j) / ma
        f_new = float(np.sum((c * length + (n_tot - u * length) * tp) * np.cos(alpha))) / float(
            np.sum(n_tot * np.sin(alpha))
        )
        if abs(f_new - f_j) < 1e-14:
            break
        f_j = f_new
    assert abs(res.fos_janbu_uncorrected - f_j) <= 1e-7
    assert 1.0 < res.janbu_f0 < 1.13
    assert res.fos_janbu_corrected == pytest.approx(res.fos_janbu_uncorrected * res.janbu_f0, rel=1e-12)


def test_acceptance_is_advisory_and_unresolved_pof_bound_warns():
    """Acceptance misses emit warnings (never errors), and a zero-failure PoF bound above the limit warns.

    With no observed failure the PoF is only bounded by 3 / n. While that bound is above
    pof_max the sample cannot show the limit is met, so the library warns, names the trial
    count that resolves it, and does not pass the sector.

    Design note: individual DomainStrength / StrengthUncertainty constructors validate
    eagerly at creation time and raise InvalidInput; validate_slope_inputs and
    check_pit_slopes accumulate every input error in one pass (see
    test_input_errors_accumulate_in_one_pass).
    """
    # 1. Acceptance miss on FoS produces a warning and never an error.
    facing = np.array([[0.0, 35.0], [30.0, 35.0], [50.0, 25.0], [70.0, 25.0]])
    strong = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=60.0, friction_deg=40.0)
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=60.0, cohesion_sd=2.0, friction_mean_deg=40.0, friction_sd_deg=0.5
    )
    params = mp.SlopeCheckParams(search_counts=(5, 5, 4), non_circular=False, mc_n0=200, mc_n_max=200, seed=7)
    miss_fos = mp.check_section_2d(
        facing,
        [strong],
        params=params,
        acceptance=[mp.SlopeAcceptance(scale="overall", fos_min=50.0, pof_max=0.05, source="basis")],
    )
    assert any(sev == "warning" for sev, _ in miss_fos.validation)
    assert not any(sev == "error" for sev, _ in miss_fos.validation)

    # 2. Zero-failure rule-of-three bound (3 / 200 = 0.015 > pof_max = 0.001) is unresolved: one PoF warning.
    bound_res = mp.check_section_2d(
        facing,
        [strong],
        params=params,
        uncertainty=[unc],
        acceptance=[mp.SlopeAcceptance(scale="overall", fos_min=1.0, pof_max=0.001, source="basis")],
    )
    assert bound_res.pof_is_upper_bound and bound_res.pof == pytest.approx(3.0 / 200.0)
    pof_warnings = [msg for sev, msg in bound_res.validation if sev == "warning" and "PoF" in msg]
    assert len(pof_warnings) == 1, bound_res.validation
    assert "no failure in 200 trials" in pof_warnings[0] and "at least 3000 trials" in pof_warnings[0]
    assert not any(sev == "error" for sev, _ in bound_res.validation)

    # 3. Same on check_pit_slopes: a zero-failure upper bound above pof_max does not pass by_sector.
    dx = 10.0
    nx, ny, nz = 20, 20, 4
    _iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (ix + 0.5) * dx, (iy + 0.5) * dx
    n = nx * ny * nz
    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (dx, dx, dx),
        "count": (nx, ny, nz),
        "columns": {"domain": np.ones(n, np.int32), "density": np.full(n, 2.7)},
    }
    shell = ((cx > 70.0) & (cx < 130.0) & (cy > 70.0) & (cy < 130.0)).reshape(-1)
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, dx, 6.0, 4.0)])
    pit = mp.design_pit(model, shell, slopes, min_floor_width_m=20.0)
    rock = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=26.0, cohesion_kpa=200.0, friction_deg=42.0)
    rock_unc = mp.StrengthUncertainty(
        1, cohesion_mean=200.0, cohesion_sd=5.0, friction_mean_deg=42.0, friction_sd_deg=0.5
    )
    pit_res = mp.check_pit_slopes(
        pit,
        model,
        slopes,
        [rock],
        params=mp.SlopeCheckParams(
            search_counts=(4, 4, 3), non_circular=False, mc_n0=200, mc_n_max=200, seed=7
        ),
        uncertainty=[rock_unc],
        acceptance=[mp.SlopeAcceptance(scale="overall", fos_min=1.0, pof_max=0.001, source="basis")],
    )
    assert all(pit_res.by_sector["pof_is_upper_bound"])
    assert not any(pit_res.by_sector["passes"])
    assert any(sev == "warning" and "PoF" in msg for sev, msg in pit_res.validation)


def test_input_errors_accumulate_in_one_pass():
    """Five bad inputs give five errors in one pass (blueprint 05 check 6).

    The oracle is the blueprint's own case: domains fresh, oxide and transition have slope
    sectors; oxide has four out-of-range values and transition has no strength row.
    """
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(d, 0.0, 70.0, 10.0, 6.0, 4.0) for d in (1, 2, 3)])
    fresh = {"domain": 1, "unit_weight_kn_m3": 26.0, "cohesion_kpa": 150.0, "friction_deg": 38.0}
    oxide = {"domain": 2, "unit_weight_kn_m3": 0.0, "cohesion_kpa": -1.0, "friction_deg": 95.0, "ru": 1.2}
    errs = mp.validate_slope_inputs([fresh, oxide], slopes=slopes)
    assert len(errs) == 5 and all(sev == "error" for sev, _ in errs), errs
    assert sum("domain 2" in m for _, m in errs) == 4
    assert any("no strength declared for domain 3" in m for _, m in errs)
    only_fresh = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0)])
    assert mp.validate_slope_inputs([fresh], slopes=only_fresh) == []
    # built objects and dict rows mix; uncertainty and acceptance rows accumulate too
    built = mp.DomainStrength.mohr_coulomb(1, **{k: v for k, v in fresh.items() if k != "domain"})
    hb = {
        "model": "hoek_brown",
        "domain": 4,
        "unit_weight_kn_m3": 26.0,
        "sigma_ci_kpa": 5e4,
        "gsi": 50.0,
        "mi": 10.0,
    }
    errs = mp.validate_slope_inputs(
        [built, hb],
        uncertainty=[
            {
                "domain": 1,
                "cohesion_mean": 150.0,
                "cohesion_sd": -1.0,
                "friction_mean_deg": 38.0,
                "friction_sd_deg": 2.0,
                "rho_c_phi": 1.0,
            },
            {
                "domain": 4,
                "cohesion_mean": 1.0,
                "cohesion_sd": 0.1,
                "friction_mean_deg": 30.0,
                "friction_sd_deg": 1.0,
            },
        ],
        acceptance=[{"scale": "overall", "fos_min": 0.0, "pof_max": 2.0, "source": " "}],
    )
    assert len(errs) == 6 and all(sev == "error" for sev, _ in errs), errs
    assert any("Mohr-Coulomb domains only" in m for _, m in errs)
    # a malformed row is one error, not an exception
    errs = mp.validate_slope_inputs([{"domain": 1, "unit_weight_kn_m3": 20.0, "cohesion": 1.0}, 5])
    assert len(errs) == 2 and "missing" in errs[0][1] and "expected" in errs[1][1], errs


def test_mc_adaptive_loop_stops_at_cov_target():
    """Adaptive doubling stops once CoV(p_hat) reaches mc_cov_target before mc_n_max."""
    beta, z = 30.0, 2.0
    prof, slip = _slab(beta, z, 200.0)
    # True PoF ~ Phi((30 - 36) / 3) = Phi(-2) ~ 0.02275 -> needs ~4300 samples for CoV <= 0.10.
    mean, sd = 36.0, 3.0
    soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=0.0, friction_deg=mean)
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=0.0, cohesion_sd=0.0, friction_mean_deg=mean, friction_sd_deg=sd
    )
    params = mp.SlopeCheckParams(n_slices=40, mc_n0=500, mc_n_max=32000, mc_cov_target=0.10, seed=19)
    r = mp.solve_gle_surface(prof, [soil], slip_xy=slip, params=params, uncertainty=[unc])
    assert not r.pof_is_upper_bound
    assert 500 < r.mc_samples < 32000
    cov = math.sqrt((1.0 - r.pof) / (r.mc_samples * r.pof))
    assert cov <= 0.10 + 1e-12


def test_mc_correlated_c_phi_matches_1d_integral():
    """Correlated bivariate normal (c', phi') PoF matches 1D conditional-normal quadrature."""
    beta_deg, z, gamma = 30.0, 2.0, 20.0
    b = math.radians(beta_deg)
    sn = gamma * z * math.cos(b) ** 2
    tau = gamma * z * math.sin(b) * math.cos(b)
    prof, slip = _slab(beta_deg, z, 800.0)
    mu_c, sd_c = 8.0, 3.0
    mu_phi, sd_phi = 25.0, 4.0

    def phi_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def analytical_pof(rho: float) -> float:
        # Integrate P(c' < tau - sn * tan(phi') | phi') * p(phi') dphi' over (0, 90)
        # normalized by P(c' >= 0, 0 < phi' < 90) for rejection truncation.
        phis = np.linspace(1.0, 89.0, 4001)
        pdf_phi = np.exp(-0.5 * ((phis - mu_phi) / sd_phi) ** 2) / (sd_phi * math.sqrt(2.0 * math.pi))
        cond_mu = mu_c + rho * (sd_c / sd_phi) * (phis - mu_phi)
        cond_sd = sd_c * math.sqrt(1.0 - rho * rho)
        c_crit = tau - sn * np.tan(np.radians(phis))
        p_valid = np.array([1.0 - phi_cdf((0.0 - m) / cond_sd) for m in cond_mu])
        p_fail_and_valid = np.array(
            [
                max(0.0, phi_cdf((cc - m) / cond_sd) - phi_cdf((0.0 - m) / cond_sd))
                for cc, m in zip(c_crit, cond_mu, strict=True)
            ]
        )
        return float(np.trapezoid(p_fail_and_valid * pdf_phi, phis) / np.trapezoid(p_valid * pdf_phi, phis))

    soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=gamma, cohesion_kpa=mu_c, friction_deg=mu_phi)
    results = {}
    for rho in (0.0, -0.5):
        unc = mp.StrengthUncertainty(
            1,
            cohesion_mean=mu_c,
            cohesion_sd=sd_c,
            friction_mean_deg=mu_phi,
            friction_sd_deg=sd_phi,
            rho_c_phi=rho,
        )
        params = mp.SlopeCheckParams(n_slices=50, mc_n0=4000, mc_n_max=4000, seed=29)
        r = mp.solve_gle_surface(prof, [soil], slip_xy=slip, params=params, uncertainty=[unc])
        exact = analytical_pof(rho)
        se = math.sqrt(exact * (1.0 - exact) / r.mc_samples)
        assert abs(r.pof - exact) <= 4.0 * se + 1e-3, (rho, r.pof, exact, se)
        results[rho] = r.pof
    assert results[-0.5] < results[0.0]


def test_hoek_brown_slope_and_equivalent_constant_pair():
    """Hoek-Brown tan(phi_i) matches envelope derivative to 1e-5 and GLE matches constant pair within 1%."""
    s = mp.DomainStrength.hoek_brown(1, unit_weight_kn_m3=26.0, sigma_ci_kpa=40000.0, gsi=35.0, mi=10.0)
    for sn in (50.0, 300.0, 1000.0):
        _c, phi = s.tangent(sn)
        h = 1e-3 * sn
        c_hi, phi_hi = s.tangent(sn + h)
        c_lo, phi_lo = s.tangent(sn - h)
        tau_hi = c_hi + (sn + h) * math.tan(math.radians(phi_hi))
        tau_lo = c_lo + (sn - h) * math.tan(math.radians(phi_lo))
        slope = (tau_hi - tau_lo) / (2.0 * h)
        assert math.tan(math.radians(phi)) == pytest.approx(slope, rel=1e-5)

    # Compare iterated Hoek-Brown Spencer against constant equivalent (c, phi) on a long slab.
    beta, z, gamma = 30.0, 2.0, 26.0
    prof, slip = _slab(beta, z, 800.0)
    hb = mp.DomainStrength.hoek_brown(1, unit_weight_kn_m3=gamma, sigma_ci_kpa=20000.0, gsi=35.0, mi=10.0)
    r_hb = mp.solve_gle_surface(prof, [hb], slip_xy=slip, params=mp.SlopeCheckParams(n_slices=200))
    sn = gamma * z * math.cos(math.radians(beta)) ** 2
    c_eq, phi_eq = hb.tangent(sn)
    mc_eq = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=gamma, cohesion_kpa=c_eq, friction_deg=phi_eq)
    r_mc = mp.solve_gle_surface(prof, [mc_eq], slip_xy=slip, params=mp.SlopeCheckParams(n_slices=200))
    assert abs(r_hb.fos_spencer - r_mc.fos_spencer) / r_mc.fos_spencer < 0.01


def test_bedding_anisotropy_knots_and_apparent_dip_200_planes():
    """Bedding knot lookup is exact to 1e-9 and apparent dip matches plane-section trace on 200 planes."""
    knots = [(0.0, 5.0, 18.0), (20.0, 15.0, 25.0), (50.0, 40.0, 36.0), (90.0, 60.0, 42.0)]
    bed = mp.DomainStrength.bedding_anisotropic(
        1, unit_weight_kn_m3=24.0, dip_deg=35.0, dip_dir_deg=110.0, knots_delta_c_phi=knots
    )
    for dlt, c_k, phi_k in knots:
        c, phi = bed.tangent(0.0, delta_deg=dlt)
        assert c == pytest.approx(c_k, abs=1e-9)
        assert phi == pytest.approx(phi_k, abs=1e-9)
    # Between knots: exact linear interpolation.
    c_mid, phi_mid = bed.tangent(0.0, delta_deg=35.0)
    assert c_mid == pytest.approx(27.5, abs=1e-9)
    assert phi_mid == pytest.approx(30.5, abs=1e-9)

    # Verify apparent dip formula against 3D plane-section intersection for 200 random planes,
    # and check the solver reads the matching strength on a horizontal slab (alpha = 0).
    rng = np.random.default_rng(20261215)
    # A shallow slab where all base angles equal beta_slab = 15 deg so delta = |15 - apparent_dip|.
    beta_slab, z, gamma = 15.0, 2.0, 22.0
    prof, slip = _slab(beta_slab, z, 200.0)
    params = mp.SlopeCheckParams(n_slices=20)
    for idx in range(200):
        dip = float(rng.uniform(5.0, 80.0))
        dip_dir = float(rng.uniform(0.0, 360.0))
        sec_az = float(rng.uniform(0.0, 360.0))
        # Plane normal n = (sin(dip)*sin(dd), sin(dip)*cos(dd), cos(dip));
        # section horizontal unit vector s = (sin(sec_az), cos(sec_az), 0).
        # Tangent vector t = (s_x, s_y, dz) lies in the plane iff n . t = 0 -> dz = -(n_x s_x + n_y s_y) / n_z.
        # Positive apparent dip descends in +s, so tan(delta) = -dz = (n_x s_x + n_y s_y) / n_z.
        dr, ddr, sr = map(math.radians, (dip, dip_dir, sec_az))
        n_vec = np.array([math.sin(dr) * math.sin(ddr), math.sin(dr) * math.cos(ddr), math.cos(dr)])
        s_vec = np.array([math.sin(sr), math.cos(sr), 0.0])
        app_trace = math.degrees(math.atan2(float(np.dot(n_vec[:2], s_vec[:2])), float(n_vec[2])))
        app_formula = math.degrees(math.atan(math.tan(dr) * math.cos(ddr - sr)))
        assert app_trace == pytest.approx(app_formula, abs=1e-9)
        if idx < 15:
            b_dom = mp.DomainStrength.bedding_anisotropic(
                1, unit_weight_kn_m3=gamma, dip_deg=dip, dip_dir_deg=dip_dir, knots_delta_c_phi=knots
            )
            r = mp.solve_gle_surface(prof, [b_dom], slip_xy=slip, section_azimuth_deg=sec_az, params=params)
            # Check slice strength on middle slice matches tangent at |alpha - app_trace|.
            t = r.slice_table
            mid = len(t) // 2
            alpha_mid = float(t["alpha_deg"][mid])
            dlt = min(abs(alpha_mid - app_trace), 90.0)
            c_exp, phi_exp = b_dom.tangent(0.0, delta_deg=dlt)
            n_mid = float(t["normal_kn"][mid])
            len_mid = math.hypot(
                float(t["x_right"][mid] - t["x_left"][mid]),
                float(t["y_base_left"][mid] - t["y_base_right"][mid]),
            )
            s_exp = (c_exp * len_mid + n_mid * math.tan(math.radians(phi_exp))) / r.fos_morgenstern_price
            assert float(t["shear_kn"][mid]) == pytest.approx(s_exp, rel=1e-9)


def test_tension_crack_fos_decreases_as_water_fills():
    """Water in a tension crack lowers Morgenstern-Price FoS monotonically (dry > half > full)."""
    facing = np.array([[0.0, 35.0], [30.0, 35.0], [50.0, 25.0], [70.0, 25.0]])
    soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=3.0, friction_deg=19.6)
    circle = (38.0, 52.0, 26.0)
    fos = []
    for zw in (0.0, 1.0, 2.0):
        params = mp.SlopeCheckParams(tension_crack_depth_m=2.0, tension_crack_water_m=zw)
        r = mp.solve_gle_surface(facing, [soil], circle=circle, params=params)
        r2 = mp.solve_gle_surface(
            facing,
            [soil],
            circle=circle,
            moment_point=(r.moment_point[0] + 15.0, r.moment_point[1] + 20.0),
            params=params,
        )
        assert abs(r.fos_morgenstern_price - r2.fos_morgenstern_price) <= 1e-6
        assert abs(r.lambda_morgenstern_price - r2.lambda_morgenstern_price) <= 1e-6
        fos.append(r.fos_morgenstern_price)
    assert fos[0] > fos[1] > fos[2]


# ---------------------------------------------------------------------------
# Underground stope conflict cliques and per-realisation probability target
# ---------------------------------------------------------------------------


def test_conflict_clique_cover_validity():
    """Every conflict edge lies in at least one clique and every clique is a true complete subgraph."""
    rng = np.random.default_rng(20261216)
    nu, nv, nw = 20, 3, 12
    n = nw * nu * (nv * 4)
    model = Blocks(
        (nw, nu, nv * 4),
        size=(1.0, 2.0, 5.0),
        columns={"density": np.full(n, 2.7), "au": rng.uniform(2.0, 5.0, n)},
    )
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=2.0,
        level_interval_m=20.0,
        cell_m=1.0,
        u_count=nu,
        v_count=nv,
        w_count=nw,
    )
    rules = mp.StopeRules(
        length_m=(4.0, 8.0),
        true_width_m=(2.0, 4.0),
        skins_m=(0.5, 0.5, 0.0, 0.0),
        cutoff_grade=1.0,
        grade_attr="au",
    )
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill", grade_attr="au", price=60.0, mining_cost_per_t=30.0, processing_cost_per_t=30.0
            ),
        ]
    )
    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    for mode in ("pillar", "fill"):
        graph = mp.build_pillar_conflicts(
            fw, rules, pool, mp.PillarRules(mode=mode, rib_pillar_m=4.0, sill_pillar_m=3.0)
        )
        edge_set = {(int(min(a, b)), int(max(a, b))) for a, b in graph.edges.tolist()}
        covered = set()
        for clique in graph.cliques:
            members = [int(x) for x in clique.tolist()]
            assert len(members) == len(set(members))
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pair = (min(members[i], members[j]), max(members[i], members[j]))
                    assert pair in edge_set, (mode, pair)
                    covered.add(pair)
        assert covered == edge_set


def test_stope_probability_target_enforces_cutoff_and_waste_fraction():
    """Probability target tests per-realisation cut-off grade and max waste fraction, not value sign alone."""
    # Single stope covering x in [1, 3), y in [0, 4), z in [0, 10) -> 2 x 2 x 1 = 4 blocks.
    nx, ny, nz = 4, 2, 1
    n = nx * ny * nz
    density = np.full(n, 2.5)
    # Base grades pass cutoff 3.0 and waste fraction 0.25 so candidate generation keeps the stope.
    au_base = np.full(n, 4.0)
    model = Blocks((nx, ny, nz), size=(1.0, 2.0, 10.0), columns={"density": density, "au": au_base})
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=2.0,
        level_interval_m=10.0,
        cell_m=1.0,
        u_count=2,
        v_count=1,
        w_count=4,
    )
    # p_net = 50, c_stope = 100 -> breakeven grade = 2.0; cutoff_grade = 3.0 > breakeven.
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill", grade_attr="au", price=50.0, mining_cost_per_t=50.0, processing_cost_per_t=50.0
            ),
        ]
    )
    rules = mp.StopeRules(
        length_m=(4.0, 4.0),
        true_width_m=(2.0, 2.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=3.0,
        grade_attr="au",
        max_waste_fraction=0.25,
    )
    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    assert len(pool.viable_candidates) == 1
    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=2.0, sill_pillar_m=2.0)
    )

    # Case 1: 10 realisations all with grade 2.5 (positive value > 0, but below cutoff 3.0).
    # Pass fraction is 0.0 < 0.5, so the stope must fail probability_target.
    g_below_cutoff = np.full((n, 10), 2.5)
    res_co = mp.select_stopes_cvar(
        fw, rules, pool, graph, econ, model, {"au": g_below_cutoff}, lambda_ev=1.0, probability_target=0.5
    )
    assert len(res_co.selected_ids) == 0
    assert res_co.rejections["probability_target_failed"].sum() == 1

    # Case 2: 10 realisations where half the blocks are barren (0.0) and half are rich (10.0).
    # Diluted grade = 5.0 >= 3.0 and value > 0, but waste fraction = 0.50 > max_waste_fraction = 0.25.
    # Pass fraction is 0.0 < 0.5, so the stope must fail probability_target.
    g_high_waste = np.tile(np.where((np.arange(n) % 2) == 0, 0.0, 10.0)[:, None], (1, 10))
    res_wf = mp.select_stopes_cvar(
        fw, rules, pool, graph, econ, model, {"au": g_high_waste}, lambda_ev=1.0, probability_target=0.5
    )
    assert len(res_wf.selected_ids) == 0
    assert res_wf.rejections["probability_target_failed"].sum() == 1

    # Case 3: 7 of 10 realisations pass all checks, 3 fail cutoff -> passes at 0.7, fails at 0.8.
    g_mixed = np.full((n, 10), 4.0)
    g_mixed[:, :3] = 2.5
    res_ok = mp.select_stopes_cvar(
        fw, rules, pool, graph, econ, model, {"au": g_mixed}, lambda_ev=1.0, probability_target=0.7
    )
    assert len(res_ok.selected_ids) == 1
    res_fail = mp.select_stopes_cvar(
        fw, rules, pool, graph, econ, model, {"au": g_mixed}, lambda_ev=1.0, probability_target=0.8
    )
    assert len(res_fail.selected_ids) == 0
    assert res_fail.rejections["probability_target_failed"].sum() == 1
