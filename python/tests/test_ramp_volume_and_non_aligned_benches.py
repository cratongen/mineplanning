"""Ramp-volume screening estimates and reconciliation on blocks not aligned with benches.

Every check compares against an independent oracle:

* the straight-wall closed form `W_eff D^2 / (2 g)` against a numerical integration of
  the cross-sections between the walls with and without the ramp (conformance check 12);
* the Pappus integral against a seeded Monte Carlo volume of the added rock behind a
  spiral ramp in a cylindrical and a conical pit, and the constant-radius closed form
  `W_eff D^2 / (2 g) (1 + W_eff / (2 rho))` (conformance check 18);
* switchback and overlapping intervals against a trapezoid sum written here plus the
  bench-slice volumes of the benches they cross;
* bench-slice volumes against the block volumes weighted by the design and no-ramp
  fractions, and against the ramp tonnes of the reconciliation;
* designs on 5 m and 4 m blocks with 10 m benches against the same design on 10 m
  blocks (bit-identical strings, equal bench tonnes), block pieces against a
  Sutherland-Hodgman clip of each cell by the bench sections and the closed-form height
  overlap, and design fractions against a 4 x 4 x 4 point sub-grid of every block;
* mass and metal balance per bench and in total.
"""

from __future__ import annotations

import math

import mineplanning as mp
import numpy as np
import pytest

NX = NY = 40
DX = 10.0
H = 10.0
TAU = 2.0 * math.pi
SLOPES = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, H, 6.0, 4.0)])
ECON = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.0),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=50.0,
            recovery=0.9,
            processing_cost_per_t=10.0,
            mining_cost_per_t=2.0,
        ),
    ]
)
QUANTITIES = ("tonnes", "ore_tonnes", "waste_tonnes", "contained_metal", "value")


# ---------------------------------------------------------------------------
# Screening estimators
# ---------------------------------------------------------------------------


def test_straight_wall_formula_matches_cross_section_integration():
    depth, g, w, b = 300.0, 0.10, 30.0, 10.0
    w_eff = w - b
    cot = 1.0 / math.tan(math.radians(40.0))
    ds = 0.5
    z = np.linspace(0.0, depth, 4001)
    total = 0.0
    for s in np.arange(ds / 2, depth / g, ds):
        road = depth - g * s
        base = z * cot
        total += float(np.sum(base + w_eff * (z > road) - base) * (z[1] - z[0])) * ds
    want = mp.ramp_volume_straight(w_eff, depth, g)
    assert want == 9.0e6
    assert total == pytest.approx(want, rel=2e-3)
    # The Pappus integral on a straight wall (zero curvature) is the same closed form.
    s = np.linspace(0.0, depth / g, 3001)
    flat = mp.ramp_volume_pappus(s, g * s, np.zeros_like(s), w_eff_m=w_eff, wall_angle_deg=40.0)
    assert flat.volume_m3 == pytest.approx(want, rel=1e-6) and flat.slice_m3 == 0.0


@pytest.mark.parametrize(("beta_deg", "rho_floor"), [(45.0, 150.0), (90.0, 220.0)])
def test_pappus_matches_monte_carlo_on_conical_and_cylindrical_pits(beta_deg, rho_floor):
    depth, g, w = 100.0, 0.10, 20.0
    cb = 1.0 / math.tan(math.radians(beta_deg)) if beta_deg < 90.0 else 0.0

    def r0(z):
        return rho_floor + z * cb  # wall radius at elevation z, floor at z = 0

    # The inside edge descends from the crest at gradient g: dz / dtheta = -g r0(z).
    if cb > 0:
        theta_end = math.log(r0(depth) / r0(0.0)) / (g * cb)

        def z_of(th):
            return (r0(depth) * np.exp(-g * cb * th) - rho_floor) / cb
    else:
        theta_end = depth / (g * rho_floor)

        def z_of(th):
            return depth - g * rho_floor * th

    assert theta_end < TAU  # under one turn: no section meets another
    th = np.linspace(0.0, theta_end, 200001)
    zr = z_of(th)
    rr = r0(zr)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (rr[1:] + rr[:-1]) * np.diff(th))])
    v = mp.ramp_volume_pappus(s, depth - zr, 1.0 / rr, w_eff_m=w, wall_angle_deg=beta_deg)
    assert not v.overlap.any() and v.slice_m3 == 0.0

    rng = np.random.default_rng(10562)
    r_out = r0(depth) + w
    n, hits = 4_000_000, 0
    for _ in range(4):
        m = n // 4
        x, y, z = rng.uniform(-r_out, r_out, m), rng.uniform(-r_out, r_out, m), rng.uniform(0.0, depth, m)
        rad, ang = np.hypot(x, y), np.mod(np.arctan2(y, x), TAU)
        inside = (ang <= theta_end) & (z >= z_of(np.minimum(ang, theta_end)))
        hits += int(np.count_nonzero(inside & (rad >= r0(z)) & (rad <= r0(z) + w)))
    p = hits / n
    box = (2.0 * r_out) ** 2 * depth
    mc, se = p * box, math.sqrt(p * (1.0 - p) / n) * box
    assert abs(v.volume_m3 - mc) < 4.0 * se, (v.volume_m3, mc, se)
    straight = mp.ramp_volume_straight(w, depth, g)
    assert v.volume_m3 > straight  # a convex wall sweeps the section centroid farther
    if cb == 0.0:
        closed = mp.ramp_volume_constant_radius(w, depth, g, rho_floor)
        assert v.volume_m3 == pytest.approx(closed, rel=1e-6)
        assert closed == pytest.approx(straight * (1.0 + w / (2.0 * rho_floor)), rel=1e-15)


def test_overlapping_and_switchback_intervals_fall_back_to_bench_slices():
    s = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    h = 0.1 * s
    # Station 2 turns concave tighter than W_eff + h cot(beta) = 20 m; station 5 is a switchback.
    kappa = np.array([0.01, 0.01, -0.06, 0.0, 0.0, 0.0])
    sw = np.array([False, False, False, False, False, True])
    bench = np.array([0, 0, 1, 1, 2, 2])
    slices = np.array([100.0, 200.0, 400.0])
    v = mp.ramp_volume_pappus(s, h, kappa, w_eff_m=20.0, switchback=sw, bench=bench, bench_slice_m3=slices)
    np.testing.assert_array_equal(v.overlap, [False, False, True, False, False, False])
    f = 20.0 * h * (1.0 + kappa * 10.0)
    free = [0, 3]  # intervals 0-1 and 3-4; 1-2, 2-3 overlap and 4-5 ends on the switchback
    assert v.pappus_m3 == pytest.approx(sum(0.5 * (f[i] + f[i + 1]) * 10.0 for i in free), rel=1e-12)
    np.testing.assert_array_equal(v.slice_benches, [0, 1, 2])
    assert v.slice_m3 == 700.0 and v.volume_m3 == v.pappus_m3 + v.slice_m3
    with pytest.raises(mp.InvalidInput, match="bench_slice_m3"):
        mp.ramp_volume_pappus(s, h, kappa, w_eff_m=20.0)
    with pytest.raises(mp.InvalidInput, match="slice volume"):
        mp.ramp_volume_pappus(
            s, h, kappa, w_eff_m=20.0, switchback=sw, bench=bench, bench_slice_m3=slices[:2]
        )
    for bad in (
        lambda: mp.ramp_volume_straight(0.0, 100.0, 0.1),
        lambda: mp.ramp_volume_straight(20.0, -1.0, 0.1),
        lambda: mp.ramp_volume_constant_radius(20.0, 100.0, 0.1, 0.0),
        lambda: mp.ramp_volume_pappus(s[::-1], h, kappa, w_eff_m=20.0),
        lambda: mp.ramp_volume_pappus(s, h, kappa, w_eff_m=20.0, wall_angle_deg=0.0),
        lambda: mp.ramp_volume_pappus(s, h[:3], kappa, w_eff_m=20.0),
    ):
        with pytest.raises(mp.InvalidInput):
            bad()


# ---------------------------------------------------------------------------
# Designs on block heights that differ from the bench height
# ---------------------------------------------------------------------------


def model(dz, nz, shell_fn, seed=202607):
    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(NY), np.arange(NX), indexing="ij")
    cx, cy, cz = (ix + 0.5) * DX, (iy + 0.5) * DX, (iz + 0.5) * dz
    n = NX * NY * nz
    rng = np.random.default_rng(seed)
    cols = {
        "domain": np.ones(n, np.int32),
        "density": rng.uniform(2.5, 2.9, n),
        "au": (
            np.where(np.hypot(cx - 200, cy - 200) < 60, 2.0, 0.2) * rng.uniform(0.5, 1.5, cx.shape)
        ).reshape(-1),
    }
    m = {"origin": (0.0, 0.0, 0.0), "size": (DX, DX, dz), "count": (NX, NY, nz), "columns": cols}
    return m, shell_fn(cx, cy, cz).reshape(-1)


def box_shell(cx, cy, cz):
    return (cx > 150) & (cx < 250) & (cy > 150) & (cy < 230)


def cone_shell(cx, cy, cz):
    return np.hypot(cx - 200.0, cy - 200.0) < 50.0 + 18.0 * np.floor(cz / H)


RAMP = mp.RampRule(
    exit_point=(200.0, 380.0, 60.0),
    exit_azimuth_deg=0.0,
    width_m=20.0,
    max_gradient=0.10,
    min_turn_radius_m=15.0,
)


def sh_clip_area(ring, x0, y0, x1, y1):
    poly = [np.asarray(p, dtype=float) for p in ring]
    for axis, val, keep_hi in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        out = []
        for i, p in enumerate(poly):
            q = poly[(i + 1) % len(poly)]
            pin = p[axis] >= val if keep_hi else p[axis] <= val
            qin = q[axis] >= val if keep_hi else q[axis] <= val
            if pin:
                out.append(p)
            if pin != qin:
                out.append(p + (val - p[axis]) / (q[axis] - p[axis]) * (q - p))
        poly = out
        if len(poly) < 3:
            return 0.0
    x, y = np.asarray(poly)[:, 0], np.asarray(poly)[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def inside_even_odd(rings, pts):
    inside = np.zeros(len(pts), bool)
    for r in rings:
        for (ax, ay), (bx, by) in zip(r, np.roll(r, -1, axis=0), strict=True):
            cond = (ay > pts[:, 1]) != (by > pts[:, 1])
            xc = ax + (pts[:, 1] - ay) * (bx - ax) / np.where(by == ay, 1.0, by - ay)
            inside ^= cond & (pts[:, 0] < xc)
    return inside


def oracle_fractions(pit, dz, nz):
    """Exact design fraction of every block: closed-form height overlap with each bench slab
    times the clipped plan share of the cell inside that bench's section."""
    n = NX * NY * nz
    node = np.arange(n)
    ix, iy, iz = node % NX, (node // NX) % NY, node // (NX * NY)
    z0 = iz * dz
    f = np.zeros(n)
    for k, rings in enumerate(pit.sections):
        lo, hi = pit.floor_elevation_m + k * H, pit.floor_elevation_m + (k + 1) * H
        w = np.clip(np.minimum(z0 + dz, hi) - np.maximum(z0, lo), 0.0, None) / dz
        on = np.flatnonzero(w > 0)
        centres = np.column_stack([(ix[on] + 0.5) * DX, (iy[on] + 0.5) * DX])
        share = inside_even_odd(rings, centres).astype(float)
        # A cell whose centre lies farther than half its diagonal from every section edge is
        # wholly inside or outside; clip the others.
        near = np.zeros(len(on), bool)
        for r in rings:
            for p, q in zip(r, np.roll(r, -1, axis=0), strict=True):
                d = q - p
                t = np.clip(((centres - p) @ d) / max(float(d @ d), 1e-300), 0.0, 1.0)
                near |= np.hypot(*(centres - p - t[:, None] * d).T) < DX / math.sqrt(2.0) + 1e-6
        for j in np.flatnonzero(near):
            x0, y0 = ix[on[j]] * DX, iy[on[j]] * DX
            share[j] = sum(sh_clip_area(r, x0, y0, x0 + DX, y0 + DX) for r in rings) / DX**2
        f[on] += w[on] * share
    return f


def subgrid_fractions(pit, dz, nz, m=4):
    """Fraction of an m x m x m point sub-grid of each block inside the bench prisms."""
    n = NX * NY * nz
    node = np.arange(n)
    ix, iy, iz = node % NX, (node // NX) % NY, node // (NX * NY)
    t = (np.arange(m) + 0.5) / m
    count = np.zeros(n)
    for tz in t:
        z = (iz + tz) * dz
        k = np.floor((z - pit.floor_elevation_m) / H).astype(int)
        for tx in t:
            for ty in t:
                pts = np.column_stack([(ix + tx) * DX, (iy + ty) * DX])
                for b, rings in enumerate(pit.sections):
                    sel = np.flatnonzero(k == b)
                    count[sel] += inside_even_odd(rings, pts[sel])
    return count / m**3


def check_balance(pit, m, shell):
    rec = pit.reconcile(m, ECON)
    by_bench, summary = rec.by_bench, rec.summary
    bv = mp.evaluate_economics(m, ECON)
    t, metal = np.asarray(bv.tonnes), np.asarray(bv.contained_metal)
    f, g = np.asarray(pit.block_fractions), np.asarray(pit.block_fractions_no_ramp)
    for q in QUANTITIES:
        lhs = by_bench[f"{q}_shell"] + by_bench[f"{q}_delta_discretization"] + by_bench[f"{q}_delta_ramp"]
        np.testing.assert_allclose(lhs, by_bench[f"{q}_design"], rtol=1e-12, atol=1e-6)
        for name in ("shell", "no_ramp", "design"):
            # The bench rows split each block by height, so they add up to the totals.
            total = summary[name][list(summary["quantity"]).index(q)]
            assert np.sum(by_bench[f"{q}_{name}"]) == pytest.approx(total, rel=1e-10)
    i = {q: j for j, q in enumerate(summary["quantity"])}
    assert summary["shell"][i["tonnes"]] == pytest.approx(np.sum(shell * t), rel=1e-12)
    assert summary["design"][i["tonnes"]] == pytest.approx(np.sum(f * t), rel=1e-12)
    assert summary["no_ramp"][i["tonnes"]] == pytest.approx(np.sum(g * t), rel=1e-12)
    assert summary["design"][i["contained_metal"]] == pytest.approx(np.sum(f * metal), rel=1e-12)
    np.testing.assert_array_equal(by_bench["elevation"], pit.floor_elevation_m + by_bench["bench"] * H)
    return rec


@pytest.fixture(scope="module")
def aligned_box():
    m, shell = model(10.0, 6, box_shell)
    return m, shell, mp.design_pit(m, shell, SLOPES, min_floor_width_m=30.0)


@pytest.mark.parametrize(("dz", "nz"), [(5.0, 12), (4.0, 15)])
def test_box_on_shorter_blocks_reproduces_the_aligned_design(aligned_box, dz, nz):
    m10, _, p10 = aligned_box
    m, shell = model(dz, nz, box_shell)
    pit = mp.design_pit(m, shell, SLOPES, min_floor_width_m=30.0)
    assert pit.is_valid, pit.validation
    assert pit.bench_height_m == H and pit.n_benches == 6 and pit.floor_elevation_m == 0.0
    for a, b in zip(p10.strings, pit.strings, strict=True):
        assert a.elevation_m == b.elevation_m
        np.testing.assert_array_equal(a.coords, b.coords)
    check_balance(pit, m, shell)

    # Same columns of rock on both grids and the same bench sections: at unit density the
    # shell and design volumes of every bench match the aligned design's.
    def volumes(p, mm):
        unit = {**mm, "columns": {**mm["columns"], "density": np.ones(len(mm["columns"]["domain"]))}}
        return p.reconcile(unit, ECON).by_bench

    v10, vz = volumes(p10, m10), volumes(pit, m)
    np.testing.assert_array_equal(vz["bench"], v10["bench"])
    for name in ("shell", "no_ramp", "design"):
        np.testing.assert_allclose(vz[f"tonnes_{name}"], v10[f"tonnes_{name}"], rtol=1e-12)


@pytest.fixture(scope="module")
def unaligned_cone():
    m, shell = model(4.0, 15, cone_shell)
    pit = mp.design_pit(m, shell, SLOPES, ramps=[RAMP], min_floor_width_m=30.0, smoothing_radius_m=20.0)
    return m, shell, pit


def test_unaligned_blocks_reconcile_with_mass_and_metal_balance(unaligned_cone):
    m, shell, pit = unaligned_cone
    assert pit.is_valid, pit.validation
    assert pit.bench_height_m == H and pit.n_benches == 6
    z = np.asarray(pit.ramp["z"])
    assert z[0] == 0.0 and z[-1] == pit.n_benches * H
    # Exact fractions: closed-form height overlap times clipped plan share, per bench slab.
    f = np.asarray(pit.block_fractions)
    np.testing.assert_allclose(f, oracle_fractions(pit, 4.0, 15), rtol=0, atol=1e-9)
    # The 4 x 4 x 4 point sub-grid agrees with the exact fractions to its sampling error.
    sub = subgrid_fractions(pit, 4.0, 15)
    # Its error is at most 1/8 of a block (the conformance spec's bound), and only on blocks
    # a section boundary cuts: whole blocks agree exactly.
    err = np.abs(sub - f)
    partial = (f > 0) & (f < 1)
    assert err.max() <= 1 / 8 and np.all(err[~partial] == 0)
    assert abs(np.sum(sub) - np.sum(f)) <= np.count_nonzero(partial) / 8
    rec = check_balance(pit, m, shell)
    assert rec.summary["delta_ramp"][0] > 0


def test_ramp_slice_volumes_match_the_block_fractions_and_the_ramp_tonnes(unaligned_cone):
    m, shell, pit = unaligned_cone
    slices = pit.ramp_slice_volumes()
    assert slices.shape == (pit.n_benches,) and np.sum(slices) > 0
    cell = DX * DX * 4.0
    f, g = np.asarray(pit.block_fractions), np.asarray(pit.block_fractions_no_ramp)
    # The 15 layers of 4 m cover the six 10 m benches exactly, so the blocks hold every slice.
    assert np.sum((f - g) * cell) == pytest.approx(np.sum(slices), rel=1e-9)
    unit = {**m, "columns": {**m["columns"], "density": np.ones(len(shell))}}
    by_bench = pit.reconcile(unit, ECON).by_bench
    on = (by_bench["bench"] >= 0) & (by_bench["bench"] < pit.n_benches)
    np.testing.assert_allclose(
        by_bench["tonnes_delta_ramp"][on], slices[by_bench["bench"][on]], rtol=1e-9, atol=1e-6
    )
    # A spiral without switchbacks or concave runs sweeps freely: no bench slice stands in.
    r = pit.ramp
    inpit = ~np.asarray(r["exit"])
    s = np.asarray(r["chainage_m"])[inpit]
    v = mp.ramp_volume_pappus(
        s,
        pit.n_benches * H - np.asarray(r["z"])[inpit],
        np.zeros(len(s)),
        w_eff_m=20.0 - 6.0,
        switchback=np.asarray(r["switchback"])[inpit],
        bench=np.asarray(r["bench"])[inpit],
        bench_slice_m3=slices,
    )
    assert v.slice_m3 == 0.0 and v.volume_m3 > 0


def test_switchback_ramp_takes_its_benches_from_the_slices():
    m, shell = model(5.0, 12, cone_shell)
    rule = mp.RampRule(
        exit_point=(200.0, 380.0, 60.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
        switchback_azimuths_deg=[90.0],
    )
    pit = mp.design_pit(m, shell, SLOPES, ramps=[rule], min_floor_width_m=30.0, smoothing_radius_m=20.0)
    check_balance(pit, m, shell)
    r = pit.ramp
    inpit = ~np.asarray(r["exit"])
    sw = np.asarray(r["switchback"])[inpit]
    assert sw.any()
    bench = np.asarray(r["bench"])[inpit]
    s = np.asarray(r["chainage_m"])[inpit]
    h = pit.n_benches * H - np.asarray(r["z"])[inpit]
    slices = pit.ramp_slice_volumes()
    v = mp.ramp_volume_pappus(s, h, 0.0, w_eff_m=14.0, switchback=sw, bench=bench, bench_slice_m3=slices)
    excluded = sw[:-1] | sw[1:]
    want_benches = np.unique(np.concatenate([bench[:-1][excluded], bench[1:][excluded]]))
    np.testing.assert_array_equal(v.slice_benches, want_benches)
    assert v.slice_m3 == pytest.approx(float(np.sum(slices[want_benches])), rel=1e-12)
    f = 14.0 * h
    free = np.flatnonzero(~excluded)
    assert v.pappus_m3 == pytest.approx(
        float(np.sum(0.5 * (f[free] + f[free + 1]) * np.diff(s)[free])), rel=1e-12
    )


def test_unaligned_sub_blocks_reconcile_to_their_parents(unaligned_cone):
    m, _, pit = unaligned_cone
    base = pit.reconcile(m, ECON)
    n = NX * NY * 15
    # Each cell cut at 30 % of its height: the pieces straddle bench boundaries differently.
    parent = np.repeat(np.arange(n, dtype=np.uint64), 2)
    offset = np.tile(np.float32([[0.5, 0.5, 0.15], [0.5, 0.5, 0.65]]), (n, 1))
    scale = np.tile(np.float32([[1.0, 1.0, 0.3], [1.0, 1.0, 0.7]]), (n, 1))
    cols = {k: np.asarray(v)[parent.astype(np.int64)] for k, v in m["columns"].items()}
    fine = {**m, "layout": "subblocked", "parent": parent, "offset": offset, "scale": scale, "columns": cols}
    rec = pit.reconcile(fine, ECON)
    np.testing.assert_array_equal(rec.by_bench["bench"], base.by_bench["bench"])
    for name in ("shell", "no_ramp", "design"):
        np.testing.assert_allclose(rec.summary[name], base.summary[name], rtol=1e-6)
        np.testing.assert_allclose(rec.by_bench[f"tonnes_{name}"], base.by_bench[f"tonnes_{name}"], rtol=1e-6)
