"""M8 acceptance: 2D limit-equilibrium slope checks on designed pits.

Every check compares against an independent oracle:

* the published ACADS 1(a) referee benchmark (Donald and Giam, 1989), with the
  geometry, strengths, referee value 1.00, and the 0.984 to 0.986 oracle band taken
  from docs/design/M8-limit-equilibrium-slope-checks.md (sections 5 and 6);
* Bishop simplified and Janbu simplified written here in their classical lever-arm and
  force-ratio forms, solved by fixed-point iteration on slice weights integrated here
  from the ground and base polygons;
* exact polygon areas of the sliding mass split by a straight layer boundary
  (Sutherland-Hodgman clipping written here);
* force and moment equilibrium of every slice and of the whole mass recomputed from the
  slice table;
* the Hoek-Brown (2002) Mohr envelope sampled here from its principal-stress form, and
  the infinite-slope closed form `F = tau_f(sigma_n) / tau` on a long slab;
* the cohesionless infinite slope, whose probability of failure is
  `Phi((beta - mu_phi) / sigma_phi)` exactly;
* bench geometry of a box pit (face run `H cot(face)`, berm width) against the cut
  section profiles.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import warnings

import mineplanning as mp
import numpy as np
import pytest

GAMMA_W = 9.81

# ACADS 1(a), as stated in the M8 design document: 2H:1V, height 10 m, toe at
# (20, 25), crest at (40, 35), base at y = 20, gamma 20 kN/m3, c' 3 kPa, phi' 19.6 deg,
# dry. The flat ground runs 20 m in front of the toe and 30 m behind the crest.
ACADS = np.array([[0.0, 25.0], [20.0, 25.0], [40.0, 35.0], [70.0, 35.0]])
ACADS_SOIL = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=3.0, friction_deg=19.6)
# The same slope with the face descending toward +x (the solve frame, no mirroring).
FACING = np.array([[0.0, 35.0], [30.0, 35.0], [50.0, 25.0], [70.0, 25.0]])


@pytest.mark.parametrize("mode", ["entry_exit", "grid_radius"])
def test_acads_1a_homogeneous_benchmark(mode):
    params = mp.SlopeCheckParams(search_mode=mode, non_circular=False)
    r = mp.check_section_2d(ACADS, [ACADS_SOIL], bottom_y=20.0, params=params)
    assert r.mirrored and r.scale == "overall"
    for fos in (r.fos_bishop, r.fos_spencer, r.fos_morgenstern_price):
        assert 0.98 <= fos <= 1.02  # referee 1.00 within +-0.02
        assert abs(fos - 0.985) <= 0.001 + 0.002  # oracle band 0.984 to 0.986, within 0.002
    # the critical circle exits near the toe and runs above the base
    _, yc, rad = r.circle
    assert yc - rad >= 20.0 - 1e-9
    slip = r.critical_slip_xy
    assert slip[0, 0] < 25.0 and slip[-1, 0] > 40.0
    fine = mp.solve_gle_surface(
        ACADS, [ACADS_SOIL], circle=r.circle, bottom_y=20.0, params=mp.SlopeCheckParams(n_slices=400)
    )
    for a, b in (
        (r.fos_bishop_surface, fine.fos_bishop),
        (r.fos_spencer, fine.fos_spencer),
        (r.fos_morgenstern_price, fine.fos_morgenstern_price),
    ):
        assert abs(a - b) <= 0.005 * b


def column_weights(profile, xl, xr, yl, yr, gamma):
    """Weight and weight centroid x of the column between a base chord and the ground."""
    xs = np.unique(np.concatenate([[xl, xr], profile[(profile[:, 0] > xl) & (profile[:, 0] < xr), 0]]))
    top = np.interp(xs, profile[:, 0], profile[:, 1])
    base = yl + (xs - xl) / (xr - xl) * (yr - yl)
    poly = np.vstack([np.column_stack([xs, base]), np.column_stack([xs[::-1], top[::-1]])])
    x, y = poly[:, 0], poly[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * cr.sum()
    cx = ((x + np.roll(x, -1)) * cr).sum() / (6.0 * a)
    return gamma * a, cx


def oracle_slices(profile, t, gamma):
    w, xbar = np.transpose(
        [
            column_weights(profile, *row, gamma)
            for row in zip(t["x_left"], t["x_right"], t["y_base_left"], t["y_base_right"], strict=True)
        ]
    )
    dx = t["x_right"] - t["x_left"]
    alpha = np.arctan((t["y_base_left"] - t["y_base_right"]) / dx)
    length = np.hypot(dx, t["y_base_left"] - t["y_base_right"])
    return w, xbar, alpha, length


def bishop_lever_arm(w, xbar, alpha, length, xm, ym, c, phi, centre, pw=0.0, yw=0.0):
    """Bishop simplified: F = sum S r / (sum W (xc - xbar) + Pw (yc - yw)), N from vertical balance."""
    tp = math.tan(math.radians(phi))
    # perpendicular distance from the centre to each base chord
    r = np.abs(-np.sin(alpha) * (xm - centre[0]) - np.cos(alpha) * (ym - centre[1]))
    drive = np.sum(w * (centre[0] - xbar)) + pw * (centre[1] - yw)
    f = 1.0
    for _ in range(500):
        m_alpha = np.cos(alpha) + np.sin(alpha) * tp / f
        n = (w - c * length * np.sin(alpha) / f) / m_alpha
        f_new = np.sum((c * length + n * tp) * r) / drive
        if abs(f_new - f) < 1e-14:
            break
        f = f_new
    return f_new


def janbu_force_ratio(w, alpha, length, c, phi, pw=0.0):
    """Janbu simplified: F = sum (c l + N tan phi) cos(alpha) / (sum N sin(alpha) + Pw)."""
    tp = math.tan(math.radians(phi))
    f = 1.0
    for _ in range(500):
        m_alpha = np.cos(alpha) + np.sin(alpha) * tp / f
        n = (w - c * length * np.sin(alpha) / f) / m_alpha
        f_new = np.sum((c * length + n * tp) * np.cos(alpha)) / (np.sum(n * np.sin(alpha)) + pw)
        if abs(f_new - f) < 1e-14:
            break
        f = f_new
    return f_new


def twelve_vertex_slip(profile):
    """A concave-up 12-vertex slip polyline from behind the crest to beyond the toe."""
    x = np.linspace(22.0, 56.0, 12)
    g = np.interp(x, profile[:, 0], profile[:, 1])
    t = (x - x[0]) / (x[-1] - x[0])
    y = g[0] + (g[-1] - g[0]) * t - 24.0 * t * (1.0 - t)
    y[0], y[-1] = g[0], g[-1]
    return np.column_stack([x, y])


@pytest.mark.parametrize("crack", [None, 2.0])
def test_gle_moment_point_invariance_and_lambda_zero_identities(crack):
    params = mp.SlopeCheckParams(
        tension_crack_depth_m=crack, tension_crack_water_m=0.0 if crack is None else crack
    )
    slip = twelve_vertex_slip(FACING)
    d = np.diff(slip[:, 1], 2)
    assert np.all(d >= 0.0)  # concave up
    a = mp.solve_gle_surface(FACING, [ACADS_SOIL], slip_xy=slip, params=params)
    o = np.array(a.moment_point)
    b = mp.solve_gle_surface(
        FACING, [ACADS_SOIL], slip_xy=slip, moment_point=tuple(o + [25.0, 40.0]), params=params
    )
    assert abs(a.fos_morgenstern_price - b.fos_morgenstern_price) <= 1e-6
    assert abs(a.lambda_morgenstern_price - b.lambda_morgenstern_price) <= 1e-6
    assert abs(a.fos_spencer - b.fos_spencer) <= 1e-6
    assert abs(a.lambda_spencer - b.lambda_spencer) <= 1e-6
    assert a.fos_bishop is None
    if crack is not None:
        assert a.water_thrust_kn == pytest.approx(0.5 * GAMMA_W * crack**2, rel=1e-12)
        assert a.slice_table["e_left_kn"][0] == pytest.approx(a.water_thrust_kn, rel=1e-12)
    pw = a.water_thrust_kn
    t = a.slice_table
    w, xbar, alpha, length = oracle_slices(FACING, t, 20.0)
    np.testing.assert_allclose(t["weight_kn"], w, rtol=1e-12)
    np.testing.assert_allclose(t["x_weight"], xbar, rtol=1e-12)
    janbu = janbu_force_ratio(w, alpha, length, 3.0, 19.6, pw)
    assert abs(a.fos_janbu_uncorrected - janbu) <= 1e-7
    # Bishop on a circle through the same section, about its centre.
    circle = (38.0, 52.0, 26.0)
    c = mp.solve_gle_surface(FACING, [ACADS_SOIL], circle=circle, params=params)
    t = c.slice_table
    xs = np.concatenate([t["x_left"], t["x_right"][-1:]])
    ys = np.concatenate([t["y_base_left"], t["y_base_right"][-1:]])
    np.testing.assert_allclose(np.hypot(xs - circle[0], ys - circle[1]), circle[2], rtol=1e-12)
    w, xbar, alpha, length = oracle_slices(FACING, t, 20.0)
    xm = 0.5 * (t["x_left"] + t["x_right"])
    ym = 0.5 * (t["y_base_left"] + t["y_base_right"])
    yw = t["y_base_left"][0] + (0.0 if crack is None else crack / 3.0)
    bishop = bishop_lever_arm(w, xbar, alpha, length, xm, ym, 3.0, 19.6, circle[:2], c.water_thrust_kn, yw)
    assert abs(c.fos_bishop - bishop) <= 1e-7
    assert (
        abs(c.fos_janbu_uncorrected - janbu_force_ratio(w, alpha, length, 3.0, 19.6, c.water_thrust_kn))
        <= 1e-7
    )
    # Bishop and Morgenstern-Price agree closely on circles (Fredlund and Krahn, 1977)
    assert abs(c.fos_bishop - c.fos_morgenstern_price) < 0.02


def check_equilibrium(r, height):
    t = r.slice_table
    w = t["weight_kn"]
    a = np.radians(t["alpha_deg"])
    n, s = t["normal_kn"], t["shear_kn"]
    fx = n * np.sin(a) - s * np.cos(a)
    fy = n * np.cos(a) + s * np.sin(a)
    assert np.all(np.abs(t["e_left_kn"] - t["e_right_kn"] + fx) <= 1e-11 * w)
    assert np.all(np.abs(t["x_left_kn"] - t["x_right_kn"] + fy - w) <= 1e-11 * w)
    total = w.sum()
    assert abs(t["e_left_kn"][0] - t["e_right_kn"][-1] + fx.sum()) <= 1e-7 * total
    assert abs((fy - w).sum()) <= 1e-7 * total
    xo, yo = r.moment_point
    xm = 0.5 * (t["x_left"] + t["x_right"])
    ym = 0.5 * (t["y_base_left"] + t["y_base_right"])
    moment = np.sum(-w * (t["x_weight"] - xo) + (xm - xo) * fy - (ym - yo) * fx)
    assert abs(moment) <= 1e-7 * total * height


def clip_below(poly, p, q):
    """Part of the polygon below the line through p and q (Sutherland-Hodgman, one edge)."""

    def side(v):
        return (q[0] - p[0]) * (v[1] - p[1]) - (q[1] - p[1]) * (v[0] - p[0])

    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        sa, sb = side(a), side(b)
        if sa <= 0:
            out.append(a)
        if sa * sb < 0:
            out.append(a + sa / (sa - sb) * (b - a))
    return np.array(out)


def area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


DX = 10.0


def box_model(nx=40, ny=40, nz=6):
    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (ix + 0.5) * DX, (iy + 0.5) * DX
    n = nx * ny * nz
    # "geotech" puts a stronger domain 2 under z = 30 m; the design uses "domain"
    cols = {
        "domain": np.ones(n, np.int32),
        "geotech": np.where(iz.reshape(-1) < 3, 2, 1).astype(np.int32),
        "density": np.full(n, 2.7),
        "au": np.full(n, 0.5),
    }
    model = {"origin": (0.0, 0.0, 0.0), "size": (DX, DX, DX), "count": (nx, ny, nz), "columns": cols}
    shell = ((cx > 150.0) & (cx < 250.0) & (cy > 150.0) & (cy < 230.0)).reshape(-1)
    return model, shell


@pytest.fixture(scope="module")
def box_model_fixture():
    return box_model()[0]


# one sector per wall: knots at 45, 135, 225, and 315 degrees, equal parameters
BOX_SLOPES = mp.SlopeSectorTable(
    [mp.SlopeSectorRow(1, az, 70.0, 10.0, 6.0, 4.0) for az in (45.0, 135.0, 225.0, 315.0)]
)


@pytest.fixture(scope="module")
def box_pit():
    model, shell = box_model()
    pit = mp.design_pit(model, shell, BOX_SLOPES, min_floor_width_m=30.0)
    assert pit.is_valid, pit.validation
    return pit


def test_box_sections_follow_the_bench_geometry(box_pit):
    cuts = mp.cut_slope_sections(box_pit, BOX_SLOPES, section_spacing_m=70.0)
    assert {c.sector for c in cuts} == {0, 1, 2, 3}
    assert all(c.wall_height_m == pytest.approx(60.0) for c in cuts)
    run = 10.0 / math.tan(math.radians(70.0))
    checked = 0
    for c in cuts:
        # the middle section of each wall runs on its straight part, normal to the wall
        if max(abs(v) for v in c.direction_xy) < 1.0 - 1e-9:
            continue
        assert c.wall_azimuth_deg == pytest.approx(90.0 * c.sector + 90.0 if c.sector < 3 else 0.0, abs=1e-6)
        checked += 1
        p = c.profile_xy
        assert np.all(np.diff(p[:, 0]) > 0.0)
        z = p[:, 1]
        faces = np.flatnonzero(np.diff(z) < 0)
        berms = np.flatnonzero(np.diff(z) == 0)
        assert len(faces) == 6
        np.testing.assert_allclose(p[faces + 1, 0] - p[faces, 0], run, atol=1e-5)
        inner = [k for k in berms if 0 < k < len(p) - 2]
        np.testing.assert_allclose(p[np.array(inner) + 1, 0] - p[inner, 0], 6.0, atol=1e-5)
        assert [w[0] for w in c.windows] == ["overall"]
        # the section runs along the outward wall normal
        d = np.array(c.direction_xy)
        assert np.hypot(*d) == pytest.approx(1.0)
        q = c.plan_xy([c.back_offset_m])[0]
        np.testing.assert_allclose(q, c.origin_xy, atol=1e-9)
    assert checked == 4
    assert pickle.loads(pickle.dumps(cuts[0])) == cuts[0]


def test_slice_mass_and_force_equilibrium_balance(box_pit):
    cut = mp.cut_slope_sections(box_pit, BOX_SLOPES, section_spacing_m=100.0)[0]
    prof = cut.profile_xy
    height = cut.wall_height_m
    # an inclined contact: weaker rock above, stronger below
    p0, p1 = np.array([prof[0, 0], 40.0]), np.array([prof[-1, 0], 20.0])
    upper = mp.DomainStrength.mohr_coulomb(
        1, unit_weight_kn_m3=24.0, cohesion_kpa=60.0, friction_deg=32.0, ru=0.1
    )
    lower = mp.DomainStrength.mohr_coulomb(
        2, unit_weight_kn_m3=27.0, cohesion_kpa=150.0, friction_deg=38.0, ru=0.1
    )
    params = mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=True)
    r = mp.check_section_2d(prof, [upper, lower], layer_boundaries_xy=[np.array([p0, p1])], params=params)
    assert not r.mirrored
    slip = r.critical_slip_xy
    x0, x1 = slip[0, 0], slip[-1, 0]
    inner = prof[(prof[:, 0] > x0) & (prof[:, 0] < x1)]
    ground = np.vstack(
        [[x0, np.interp(x0, prof[:, 0], prof[:, 1])], inner, [x1, np.interp(x1, prof[:, 0], prof[:, 1])]]
    )
    mass = np.vstack([ground, slip[::-1][1:-1]])
    a_total = area(mass)
    a_lower = area(clip_below(mass, p0, p1))
    expected = 24.0 * (a_total - a_lower) + 27.0 * a_lower
    t = r.slice_table
    assert t["weight_kn"].sum() == pytest.approx(expected, rel=1e-12)
    assert set(np.unique(t["domain"])) <= {1, 2}
    np.testing.assert_allclose(
        t["pore_pressure_kpa"], 0.1 * t["weight_kn"] / (t["x_right"] - t["x_left"]), rtol=1e-12
    )
    check_equilibrium(r, height)
    spencer = mp.solve_gle_surface(
        prof,
        [upper, lower],
        slip_xy=slip,
        layer_boundaries_xy=[np.array([p0, p1])],
        params=params,
    )
    assert spencer.fos_morgenstern_price == pytest.approx(r.fos_morgenstern_price, abs=1e-9)


def plane_topography(z0, sx, lo=-100.0, hi=500.0):
    v = np.array([[x, y, z0 + sx * (x - 200.0)] for y in (lo, hi) for x in (lo, hi)])
    return {"kind": "mesh", "coords": v, "triangles": np.array([[0, 1, 3], [0, 3, 2]])}


@pytest.fixture(scope="module")
def topo_pit():
    model, shell = box_model()
    topo = plane_topography(35.0, 0.05)
    pit = mp.design_pit(model, shell, BOX_SLOPES, min_floor_width_m=30.0, topography=topo)
    assert pit.is_valid, pit.validation
    return pit


def topo_ground(xy):
    return 35.0 + 0.05 * (np.asarray(xy)[..., 0] - 200.0)


def test_sections_follow_the_design_topography(topo_pit, recwarn):
    cuts = mp.cut_slope_sections(topo_pit, BOX_SLOPES, section_spacing_m=8.0)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    assert {c.sector for c in cuts} == {0, 1, 2, 3}
    top = topo_pit.string(topo_pit.n_benches - 1, "crest").elevation_m
    for c in cuts:
        p = c.profile_xy
        floor = p[-1, 1]
        overall = c.windows[0]
        assert overall[0] == "overall"
        x_day = overall[3]
        # behind the daylight point the profile is the topography, and the wall
        # height runs from the ground there down to the floor toe
        behind = p[p[:, 0] <= x_day + 1e-9]
        assert len(behind) >= 2
        np.testing.assert_allclose(behind[:, 1], topo_ground(c.plan_xy(behind[:, 0])), atol=1e-9)
        z_day = float(topo_ground(c.plan_xy([x_day])[0]))
        assert c.wall_height_m == pytest.approx(z_day - floor, abs=1e-9)
        assert c.wall_height_m < top - floor
        # the surface never stands above the ground
        assert np.all(p[:, 1] <= topo_ground(c.plan_xy(p[:, 0])) + 1e-9)
        # the ground runs at least 1.5 wall heights behind the daylight point
        assert p[0, 0] == 0.0 and x_day >= 1.5 * c.wall_height_m - 1e-9
    # one section per sector with a huge spacing: the sample with the largest wall height
    best = mp.cut_slope_sections(topo_pit, BOX_SLOPES, section_spacing_m=1e6)
    assert sorted(c.sector for c in best) == [0, 1, 2, 3]
    heights = [c.wall_height_m for c in cuts]
    assert max(heights) - min(heights) > 5.0
    for b in best:
        sector = [c.wall_height_m for c in cuts if c.sector == b.sector]
        assert b.wall_height_m == pytest.approx(max(sector), abs=1e-9)
        assert b.wall_height_m >= max(sector) - 1e-9


def test_topography_section_slice_weights_match_the_polygon_oracle(topo_pit):
    best = mp.cut_slope_sections(topo_pit, BOX_SLOPES, section_spacing_m=1e6)
    cut = max(best, key=lambda c: c.wall_height_m)
    prof = cut.profile_xy
    p0, p1 = np.array([prof[0, 0], 30.0]), np.array([prof[-1, 0], 15.0])
    upper = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=24.0, cohesion_kpa=60.0, friction_deg=32.0)
    lower = mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=27.0, cohesion_kpa=150.0, friction_deg=38.0)
    # circular: a polyline slip may graze above the floor near its exit, where the
    # slices (rightly) hold no soil but a polygon oracle would count negative area
    params = mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=False)
    r = mp.check_section_2d(prof, [upper, lower], layer_boundaries_xy=[np.array([p0, p1])], params=params)
    slip = r.critical_slip_xy
    x0, x1 = slip[0, 0], slip[-1, 0]
    inner = prof[(prof[:, 0] > x0) & (prof[:, 0] < x1)]
    ground = np.vstack(
        [[x0, np.interp(x0, prof[:, 0], prof[:, 1])], inner, [x1, np.interp(x1, prof[:, 0], prof[:, 1])]]
    )
    mass = np.vstack([ground, slip[::-1][1:-1]])
    a_total = area(mass)
    a_lower = area(clip_below(mass, p0, p1))
    expected = 24.0 * (a_total - a_lower) + 27.0 * a_lower
    assert r.slice_table["weight_kn"].sum() == pytest.approx(expected, rel=1e-12)
    check_equilibrium(r, cut.wall_height_m)


def test_block_model_domains_split_the_sliding_mass(box_pit, box_model_fixture):
    upper = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=24.0, cohesion_kpa=60.0, friction_deg=32.0)
    lower = mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=27.0, cohesion_kpa=150.0, friction_deg=38.0)
    params = mp.SlopeCheckParams(search_counts=(6, 6, 5), non_circular=True)
    res = mp.check_pit_slopes(
        box_pit, box_model_fixture, BOX_SLOPES, [upper, lower], domain="geotech", params=params
    )
    assert res.sections
    for r in res.sections:
        prof, t = r.profile_xy, r.slice_table
        # the ground mass, closed far below, clipped to each slice column above its base chord
        rock = np.vstack([prof, [prof[-1, 0], -1e3], [prof[0, 0], -1e3]])[::-1]
        expected = []
        for xl, xr, yl, yr in zip(
            t["x_left"], t["x_right"], t["y_base_left"], t["y_base_right"], strict=True
        ):
            col = clip_below(rock, np.array([xl, 0.0]), np.array([xl, 1.0]))
            col = clip_below(col, np.array([xr, 1.0]), np.array([xr, 0.0]))
            col = clip_below(col, np.array([xr, yr]), np.array([xl, yl]))
            a_lower = area(clip_below(col, np.array([0.0, 30.0]), np.array([1.0, 30.0])))
            expected.append(24.0 * (area(col) - a_lower) + 27.0 * a_lower)
        np.testing.assert_allclose(t["weight_kn"], expected, rtol=1e-9)
        assert 2 in t["domain"]
        check_equilibrium(r, 60.0)
    # the stronger floor domain raises the factor of safety of every section
    one = mp.check_pit_slopes(box_pit, box_model_fixture, BOX_SLOPES, [upper], params=params)
    for a, b in zip(res.sections, one.sections, strict=True):
        assert a.fos_morgenstern_price > b.fos_morgenstern_price
    with pytest.raises(mp.InvalidInput):
        mp.check_pit_slopes(box_pit, box_model_fixture, BOX_SLOPES, [upper], domain="geotech", params=params)


def slab(beta_deg, z, n_long=800.0):
    """A long planar slope, and a slip running parallel to it at vertical depth z."""
    tb = math.tan(math.radians(beta_deg))
    length = n_long * z
    h = length * tb
    prof = np.array([[0.0, h], [10.0 * z, h], [10.0 * z + length, 0.0], [20.0 * z + length, 0.0]])

    def ground(x):
        return np.interp(x, prof[:, 0], prof[:, 1])

    xa, xb = 10.0 * z + 2.0 * z, 10.0 * z + length - 2.0 * z
    entry, exit_ = xa - z / tb, xb + z / tb
    # steep ends meet the parallel run z below the face
    slip = np.array(
        [
            [entry, ground(entry)],
            [xa, ground(xa) - z],
            [xb, ground(xb) - z],
            [exit_, ground(exit_)],
        ]
    )
    return prof, slip


def test_hoek_brown_tangent_touches_the_envelope():
    s = mp.DomainStrength.hoek_brown(1, unit_weight_kn_m3=26.0, sigma_ci_kpa=40000.0, gsi=35.0, mi=10.0)
    gsi, mi, sci = 35.0, 10.0, 40000.0
    mb = mi * math.exp((gsi - 100) / 28)
    sv = math.exp((gsi - 100) / 9)
    a = 0.5 + (math.exp(-gsi / 15) - math.exp(-20 / 3)) / 6
    s3 = np.linspace(-sv * sci / mb * 0.999999, 5000.0, 400001)
    s1 = s3 + sci * (mb * s3 / sci + sv) ** a
    centre, radius = 0.5 * (s1 + s3), 0.5 * (s1 - s3)
    for sn in (5.0, 50.0, 300.0, 1000.0, 2500.0):
        c, phi = s.tangent(sn)
        tp = math.tan(math.radians(phi))
        # distance from each Mohr circle centre to the line tau = c + sigma tan(phi)
        gap = (c + centre * tp) * math.cos(math.radians(phi)) - radius
        assert gap.min() >= -1e-5 * (c + sn * tp)
        k = int(np.argmin(gap))
        touch = centre[k] - radius[k] * math.sin(math.radians(phi))
        assert touch == pytest.approx(sn, rel=1e-3, abs=1e-2)
    mc = mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=20.0, cohesion_kpa=5.0, friction_deg=30.0)
    assert mc.tangent(123.0) == (5.0, pytest.approx(30.0))


def test_hoek_brown_slab_matches_the_infinite_slope_closed_form():
    beta, z, gamma = 30.0, 2.0, 26.0
    prof, slip = slab(beta, z)
    s = mp.DomainStrength.hoek_brown(1, unit_weight_kn_m3=gamma, sigma_ci_kpa=20000.0, gsi=35.0, mi=10.0)
    r = mp.solve_gle_surface(prof, [s], slip_xy=slip, params=mp.SlopeCheckParams(n_slices=400))
    b = math.radians(beta)
    sn = gamma * z * math.cos(b) ** 2
    tau = gamma * z * math.sin(b) * math.cos(b)
    c, phi = s.tangent(sn)
    closed = (c + sn * math.tan(math.radians(phi))) / tau
    assert r.fos_morgenstern_price == pytest.approx(closed, rel=0.015)
    assert r.fos_spencer == pytest.approx(closed, rel=0.015)


def test_bedding_strength_follows_the_apparent_dip():
    beta, z, gamma = 30.0, 2.0, 22.0
    prof, slip = slab(beta, z)
    knots = [(0.0, 5.0, 20.0), (90.0, 50.0, 40.0)]
    b = math.radians(beta)
    sn = gamma * z * math.cos(b) ** 2
    tau = gamma * z * math.sin(b) * math.cos(b)
    params = mp.SlopeCheckParams(n_slices=400)
    # beds dip with the slope toward the sliding direction (the profile +x, azimuth 90)
    along = mp.DomainStrength.bedding_anisotropic(
        1, unit_weight_kn_m3=gamma, dip_deg=beta, dip_dir_deg=90.0, knots_delta_c_phi=knots
    )
    r = mp.solve_gle_surface(prof, [along], slip_xy=slip, section_azimuth_deg=90.0, params=params)
    assert r.fos_morgenstern_price == pytest.approx(
        (5.0 + sn * math.tan(math.radians(20.0))) / tau, rel=0.015
    )
    # beds striking down the section: apparent dip 0, so delta = beta on the slab
    across = mp.DomainStrength.bedding_anisotropic(
        1, unit_weight_kn_m3=gamma, dip_deg=beta, dip_dir_deg=0.0, knots_delta_c_phi=knots
    )
    r = mp.solve_gle_surface(prof, [across], slip_xy=slip, section_azimuth_deg=90.0, params=params)
    c, phi = 5.0 + 45.0 * beta / 90.0, 20.0 + 20.0 * beta / 90.0
    assert r.fos_morgenstern_price == pytest.approx((c + sn * math.tan(math.radians(phi))) / tau, rel=0.015)


def phi_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_monte_carlo_pof_matches_the_cohesionless_closed_form():
    beta, z = 30.0, 2.0
    prof, slip = slab(beta, z)
    mean, sd = 33.0, 4.0
    soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=0.0, friction_deg=mean)
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=0.0, cohesion_sd=0.0, friction_mean_deg=mean, friction_sd_deg=sd
    )
    params = mp.SlopeCheckParams(n_slices=100, mc_n0=2000, mc_n_max=4000, seed=7)
    r = mp.solve_gle_surface(prof, [soil], slip_xy=slip, params=params, uncertainty=[unc])
    p = phi_cdf((beta - mean) / sd)
    n = r.mc_samples
    assert n >= 2000 and not r.pof_is_upper_bound
    assert abs(r.pof - p) <= 4.0 * math.sqrt(p * (1 - p) / n)


def c_phi_slab_pof(rho, seed=11):
    prof, slip = slab(30.0, 2.0)
    soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=8.0, friction_deg=30.0)
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=8.0, cohesion_sd=3.0, friction_mean_deg=30.0, friction_sd_deg=3.0, rho_c_phi=rho
    )
    params = mp.SlopeCheckParams(n_slices=60, mc_n0=2000, mc_n_max=2000, seed=seed)
    return mp.solve_gle_surface(prof, [soil], slip_xy=slip, params=params, uncertainty=[unc])


def test_negative_correlation_lowers_pof_and_zero_failures_give_the_bound():
    a, b = c_phi_slab_pof(0.0), c_phi_slab_pof(-0.5)
    assert a.fos_morgenstern_price > 1.0
    assert 0.0 < b.pof < a.pof
    assert a.reliability_index > 0.0 and b.reliability_index > a.reliability_index
    prof, slip = slab(30.0, 2.0)
    soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=60.0, friction_deg=40.0)
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=60.0, cohesion_sd=5.0, friction_mean_deg=40.0, friction_sd_deg=1.0
    )
    params = mp.SlopeCheckParams(n_slices=40, mc_n0=500, mc_n_max=1000)
    r = mp.solve_gle_surface(prof, [soil], slip_xy=slip, params=params, uncertainty=[unc])
    assert r.pof_is_upper_bound and r.mc_samples == 1000
    assert r.pof == 3.0 / r.mc_samples


def test_monte_carlo_is_bit_identical_across_thread_counts():
    code = (
        f"import json, sys; sys.path.insert(0, {os.path.dirname(__file__)!r}); "
        "import test_m8_slope_stability as t; r = t.c_phi_slab_pof(-0.3, seed=5); "
        "print(json.dumps([r.pof, r.reliability_index, r.mc_samples, r.fos_morgenstern_price]))"
    )
    outs = set()
    for threads in ("1", "2", "8"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        outs.add(out.stdout.strip())
    assert len(outs) == 1, outs
    assert json.loads(outs.pop())[2] == 2000


def test_check_pit_slopes_reports_every_sector(box_pit, box_model_fixture):
    rock = mp.DomainStrength.mohr_coulomb(
        1, unit_weight_kn_m3=26.0, cohesion_kpa=80.0, friction_deg=33.0, ru=0.1
    )
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=80.0, cohesion_sd=15.0, friction_mean_deg=33.0, friction_sd_deg=2.0
    )
    acc = [mp.SlopeAcceptance(scale="overall", fos_min=50.0, pof_max=0.0, source="test limits")]
    params = mp.SlopeCheckParams(search_counts=(6, 6, 5), non_circular=False, mc_n0=200, mc_n_max=200)
    res = mp.check_pit_slopes(
        box_pit, box_model_fixture, BOX_SLOPES, [rock], params=params, uncertainty=[unc], acceptance=acc
    )
    assert len(res.sections) >= 4
    assert {s.sector for s in res.sections} == {0, 1, 2, 3}
    table = res.by_sector
    assert list(table["sector"]) == [0, 1, 2, 3]
    for k, sector in enumerate(table["sector"]):
        rows = [s for s in res.sections if s.sector == sector]
        assert table["fos_morgenstern_price"][k] == min(s.fos_morgenstern_price for s in rows)
        assert table["n_sections"][k] == len(rows)
        assert not table["passes"][k]
    warnings = [m for sev, m in res.validation if sev == "warning"]
    assert len(warnings) >= len(res.sections)
    # each section reproduces the 2D check of its own profile
    cut = mp.cut_slope_sections(box_pit, BOX_SLOPES)[0]
    s0 = res.sections[0]
    two_d = mp.check_section_2d(cut.profile_xy, [rock], params=params, uncertainty=[unc])
    assert two_d.fos_morgenstern_price == pytest.approx(s0.fos_morgenstern_price, rel=1e-9)
    assert s0.pof is not None and s0.mc_samples == 200
    back = mp.SlopeCheckResult.from_json(res.to_json())
    assert back == res
    assert pickle.loads(pickle.dumps(s0)) == s0


def test_ramp_crossings_add_inter_ramp_windows():
    nx = ny = 40
    iz, iy, ix = np.meshgrid(np.arange(6), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (ix + 0.5) * DX, (iy + 0.5) * DX
    model, _ = box_model()
    shell = (np.hypot(cx - 200.0, cy - 200.0) < 50.0 + 18.0 * iz).reshape(-1)
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0)])
    ramp = mp.RampRule(
        exit_point=(200.0, 380.0, 60.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
    )
    pit = mp.design_pit(model, shell, slopes, ramps=[ramp], min_floor_width_m=30.0, smoothing_radius_m=20.0)
    # the crest beside the ramp exit gives lines that leave the pit; they are passed
    # over, so no sector run and no section is skipped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cuts = mp.cut_slope_sections(pit, slopes, section_spacing_m=40.0)
    total = sum(
        np.hypot(*np.diff(np.vstack([s.coords[:, :2], s.coords[:1, :2]]), axis=0).T).sum()
        for s in pit.strings
        if s.bench == pit.n_benches - 1 and s.kind == "crest"
    )
    assert len(cuts) >= math.floor(total / 40.0)
    split = [c for c in cuts if len(c.windows) > 1]
    assert split, "no section crosses the ramp"
    for c in split:
        p = c.profile_xy
        berm = np.diff(p[:, 0])[np.diff(p[:, 1]) == 0][1:-1]
        assert berm.max() > 2 * 6.0 + 1.0
        for scale, lo, hi, crest, toe in c.windows[1:]:
            assert scale == "inter_ramp" and lo <= crest < toe <= hi
    rock = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=26.0, cohesion_kpa=80.0, friction_deg=33.0)
    params = mp.SlopeCheckParams(section_spacing_m=40.0, search_counts=(5, 5, 4), non_circular=False)
    res = mp.check_pit_slopes(pit, model, slopes, [rock], params=params)
    assert not [m for sev, m in res.validation if "floor toe" in m]
    assert any(s.scale == "inter_ramp" for s in res.sections)
    for s in res.sections:
        assert s.fos_morgenstern_price > 1.0


def test_invalid_inputs_raise():
    with pytest.raises(mp.InvalidInput):
        mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=-1.0, friction_deg=30.0)
    with pytest.raises(mp.InvalidInput):
        mp.DomainStrength.mohr_coulomb(
            1, unit_weight_kn_m3=20.0, cohesion_kpa=1.0, friction_deg=30.0, ru=0.2, piezometric_xy=ACADS
        )
    with pytest.raises(mp.InvalidInput):
        mp.DomainStrength.bedding_anisotropic(
            1,
            unit_weight_kn_m3=20.0,
            dip_deg=30.0,
            dip_dir_deg=0.0,
            knots_delta_c_phi=[(10.0, 1.0, 30.0), (90.0, 2.0, 35.0)],
        )
    with pytest.raises(mp.InvalidInput):
        mp.check_section_2d(ACADS, [ACADS_SOIL, ACADS_SOIL])
    with pytest.raises(mp.InvalidInput):
        mp.check_section_2d(ACADS, [ACADS_SOIL], bottom_y=30.0)
    with pytest.raises(mp.InvalidInput):
        mp.SlopeCheckParams(tension_crack_water_m=1.0)
    with pytest.raises(mp.InvalidInput):
        mp.SlopeAcceptance(scale="overall", fos_min=1.3, pof_max=0.05, source=" ")
    with pytest.raises(mp.InvalidInput):
        mp.solve_gle_surface(ACADS, [ACADS_SOIL], slip_xy=np.array([[25.0, 20.0], [45.0, 35.0]]))
    hb = mp.DomainStrength.hoek_brown(1, unit_weight_kn_m3=26.0, sigma_ci_kpa=1e4, gsi=50.0, mi=10.0)
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=1.0, cohesion_sd=0.1, friction_mean_deg=30.0, friction_sd_deg=1.0
    )
    with pytest.raises(mp.InvalidInput):
        mp.check_section_2d(
            ACADS, [hb], uncertainty=[unc], params=mp.SlopeCheckParams(search_counts=(3, 3, 3))
        )
    p = mp.SlopeCheckParams(seed=3)
    assert mp.SlopeCheckParams.from_json(p.to_json()) == p
    assert pickle.loads(pickle.dumps(ACADS_SOIL)) == ACADS_SOIL


def tension_ranges(t):
    """Slice rows with E < 0 on an inner boundary or N - u l < 0, as "a to b" runs."""
    e = np.r_[t["e_left_kn"], t["e_right_kn"][-1]]
    n = len(t["weight_kn"])
    inner = np.zeros(n + 1, bool)
    inner[1:n] = e[1:n] < 0.0
    hit = np.flatnonzero(
        inner[:-1] | inner[1:] | (t["normal_kn"] - t["pore_pressure_kpa"] * t["base_length_m"] < 0.0)
    )
    runs = []
    for i in hit:
        if runs and runs[-1][1] + 1 == i:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in runs)


@pytest.mark.parametrize(
    ("c", "phi", "gamma"), [(20.0, 10.0, 20.0), (40.0, 5.0, 18.0), (3.0, 19.6, 20.0), (0.0, 30.0, 20.0)]
)
def test_tension_warns_with_the_rankine_depth_and_leaves_the_surface(c, phi, gamma):
    soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=gamma, cohesion_kpa=c, friction_deg=phi)
    slip = np.array([[22.0, 35.0], [30.0, 29.0], [40.0, 25.5], [48.0, 24.0], [56.0, 25.0]])
    r = mp.solve_gle_surface(FACING, [soil], slip_xy=slip)
    t = r.slice_table
    ranges = tension_ranges(t)
    found = [m for sev, m in r.validation if sev == "warning" and "tension" in m]
    if not ranges:
        assert not found, found
        return
    assert len(found) == 1, r.validation
    # Rankine depth of the entry slice, written here from the formula
    zc = 2.0 * c / gamma * math.tan(math.radians(45.0 + phi / 2.0))
    assert f"in slices {ranges} of {len(t['weight_kn'])}" in found[0]
    assert f"is {zc:.3f} m" in found[0]
    # advisory only: the surface, its entry, and the slices are the ones given
    cs = r.critical_slip_xy
    np.testing.assert_allclose(cs[:, 1], np.interp(cs[:, 0], slip[:, 0], slip[:, 1]), rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(cs[[0, -1]], slip[[0, -1]])
    assert r.tension_crack_x is None and r.water_thrust_kn == 0.0
    assert t["x_left"][0] == slip[0, 0] and t["x_right"][-1] == slip[-1, 0]
    assert all(sev != "error" for sev, _ in r.validation)


def test_check_pit_slopes_labels_tension_and_lists_every_missing_domain(box_pit, box_model_fixture):
    weak = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=26.0, cohesion_kpa=80.0, friction_deg=33.0)
    params = mp.SlopeCheckParams(search_counts=(6, 6, 5), non_circular=False)
    res = mp.check_pit_slopes(box_pit, box_model_fixture, BOX_SLOPES, [weak], params=params)
    for s in res.sections:
        tension = [m for sev, m in res.validation if f"section {s.section} " in m and "tension" in m]
        assert bool(tension) == bool(tension_ranges(s.slice_table))
    # "geotech" holds domains 1 and 2: both missing strengths are named in one error
    with pytest.raises(mp.InvalidInput) as err:
        mp.check_pit_slopes(box_pit, box_model_fixture, BOX_SLOPES, [], domain="geotech", params=params)
    assert "domain 1" in str(err.value) and "domain 2" in str(err.value)


def layered_mc(research, *, sd=(8.0, 10.0), seed=5, n=100):
    """Upper soil over a lower layer at y = 24 that the critical surface does not reach;
    only the lower layer is uncertain."""
    upper = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=8.0, friction_deg=25.0)
    lower = mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=20.0, cohesion_kpa=10.0, friction_deg=25.0)
    unc = mp.StrengthUncertainty(
        2, cohesion_mean=10.0, cohesion_sd=sd[0], friction_mean_deg=25.0, friction_sd_deg=sd[1]
    )
    params = mp.SlopeCheckParams(
        search_counts=(6, 6, 4), non_circular=False, mc_n0=100, mc_n_max=100, research=research, seed=seed
    )
    contact = np.array([[0.0, 24.0], [70.0, 24.0]])
    return mp.check_section_2d(
        ACADS, [upper, lower], layer_boundaries_xy=[contact], bottom_y=15.0, params=params, uncertainty=[unc]
    )


def test_monte_carlo_research_follows_layers_the_fixed_surface_misses():
    fixed, again = layered_mc(False), layered_mc(True)
    assert fixed.fos_morgenstern_price == again.fos_morgenstern_price
    assert set(fixed.slice_table["domain"]) == {1}
    # the fixed surface never touches domain 2, so every trial has the same F: no spread
    assert fixed.reliability_index is None and fixed.pof_is_upper_bound and fixed.pof == 3.0 / 100
    # re-searching under each trial's strengths finds surfaces through domain 2
    assert again.reliability_index is not None and again.mc_samples == 100
    # with no spread, every re-search repeats the deterministic search: same F in every trial
    a, b = layered_mc(False, sd=(0.0, 0.0)), layered_mc(True, sd=(0.0, 0.0))
    assert (a.pof, a.pof_is_upper_bound, a.reliability_index) == (
        b.pof,
        b.pof_is_upper_bound,
        b.reliability_index,
    )
    assert mp.SlopeCheckParams.from_json(mp.SlopeCheckParams(research=True).to_json()).research
    with pytest.raises(mp.InvalidInput, match="research"):
        mp.solve_gle_surface(
            FACING, [ACADS_SOIL], circle=(38.0, 52.0, 26.0), params=mp.SlopeCheckParams(research=True)
        )


def test_monte_carlo_research_is_bit_identical_across_thread_counts():
    code = (
        f"import json, sys; sys.path.insert(0, {os.path.dirname(__file__)!r}); "
        "import test_m8_slope_stability as t; r = t.layered_mc(True, seed=9, n=32); "
        "print(json.dumps([r.pof, r.reliability_index, r.mc_samples, r.rejected_counts]))"
    )
    outs = set()
    for threads in ("1", "2", "8"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        outs.add(out.stdout.strip())
    assert len(outs) == 1, outs
    assert json.loads(outs.pop())[1] is not None


def test_phreatic_surface_sets_pore_pressure_on_every_section(box_pit, box_model_fixture):
    rock = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=26.0, cohesion_kpa=80.0, friction_deg=33.0)
    params = mp.SlopeCheckParams(search_counts=(6, 6, 5), non_circular=False)

    def plane(x, y):
        return 10.0 + 0.02 * (x - 200.0) + 0.01 * (y - 200.0)

    corners = np.array([[x, y, plane(x, y)] for y in (-500.0, 900.0) for x in (-500.0, 900.0)])
    water = {"kind": "mesh", "coords": corners, "triangles": np.array([[0, 1, 3], [0, 3, 2]])}
    dry = mp.check_pit_slopes(box_pit, box_model_fixture, BOX_SLOPES, [rock], params=params)
    wet = mp.check_pit_slopes(
        box_pit, box_model_fixture, BOX_SLOPES, [rock], params=params, phreatic_surface=water
    )
    cuts = mp.cut_slope_sections(box_pit, BOX_SLOPES, section_spacing_m=params.section_spacing_m)
    assert len(wet.sections) == len(dry.sections) == len(cuts)
    for s, d in zip(wet.sections, dry.sections, strict=True):
        t = s.slice_table
        xm = 0.5 * (t["x_left"] + t["x_right"])
        ym = 0.5 * (t["y_base_left"] + t["y_base_right"])
        # oracle: the plane evaluated at the plan position of each slice base
        q = cuts[s.section].plan_xy(list(xm))
        u = GAMMA_W * np.maximum(0.0, plane(q[:, 0], q[:, 1]) - ym)
        np.testing.assert_allclose(t["pore_pressure_kpa"], u, rtol=0.0, atol=1e-9)
        assert (u > 0.0).any()
        assert s.fos_morgenstern_price < d.fos_morgenstern_price
        check_equilibrium(s, cuts[s.section].wall_height_m)
    wet_ru = mp.DomainStrength.mohr_coulomb(
        1, unit_weight_kn_m3=26.0, cohesion_kpa=80.0, friction_deg=33.0, ru=0.1
    )
    small = dict(water, coords=corners * np.array([0.05, 0.05, 1.0]) + np.array([200.0, 200.0, 0.0]))
    with pytest.raises(mp.InvalidInput) as err:
        mp.check_pit_slopes(
            box_pit, box_model_fixture, BOX_SLOPES, [wet_ru], params=params, phreatic_surface=small
        )
    text = str(err.value)
    assert "either ru or a phreatic surface" in text and text.count("does not cover section") == len(cuts)
