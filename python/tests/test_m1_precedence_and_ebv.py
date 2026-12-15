"""M1 acceptance checks from docs/design/M1-workspace-ebv-and-precedence.md section 5."""

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row


def two_domain_model():
    nx, ny, nz = 16, 16, 8
    ix = np.tile(np.arange(nx), ny * nz)
    domain = np.where(ix < nx // 2, 1, 2).astype(np.int32)
    density = np.full(nx * ny * nz, 2.7)
    slopes = mp.SlopeSectorTable(
        [row(1, 0.0, 45.0), row(2, 0.0, 38.0), row(2, 180.0, 50.0)],
        interp="cosine",
    )
    return Blocks((nx, ny, nz), columns={"domain": domain, "density": density}), slopes


def test_transitive_reduction_preserves_exact_closure():
    model, slopes = two_domain_model()
    dense = mp.build_slope_precedence(model, slopes, max_bench_span=6, reduce=False)
    red = mp.build_slope_precedence(model, slopes, max_bench_span=6)
    assert red.n_arcs < 0.35 * dense.n_arcs, (red.n_arcs, dense.n_arcs)
    n = dense.n_nodes
    assert n == 2048
    for i in range(n):
        mask = np.zeros(n, dtype=bool)
        mask[i] = True
        assert np.array_equal(red.closure_of(mask), dense.closure_of(mask)), i
    rng = np.random.default_rng(20261119)
    for _ in range(50):
        mask = rng.random(n) < rng.uniform(0.001, 0.05)
        closed = red.closure_of(mask)
        assert np.array_equal(closed, dense.closure_of(mask))
        assert red.is_closed(closed) and dense.is_closed(closed)


@pytest.mark.parametrize("beta", [35.0, 45.0, 57.0, 65.0, 75.0])
def test_composed_cone_follows_the_table_angle_on_cubic_blocks(beta):
    half, nz = 25, 17
    nx = 2 * half + 1
    model = Blocks((nx, nx, nz), columns={"domain": np.ones(nx * nx * nz, dtype=np.int32)})
    slopes = mp.SlopeSectorTable([row(1, 0.0, beta, face=85.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=8, density=None)
    mask = np.zeros(nx * nx * nz, dtype=bool)
    mask[half * nx + half] = True
    cone = graph.closure_of(mask).reshape(nz, nx, nx)
    iz, iy, ix = np.nonzero(cone)
    run = np.hypot(ix - half, iy - half)
    angle = np.degrees(np.arctan2(iz[run > 0], run[run > 0]))
    assert angle.min() >= beta - 1e-6
    top = cone[-1]
    axis = np.degrees(np.arctan2(nz - 1, np.flatnonzero(top[half]).max() - half))
    diagonal = np.degrees(np.arctan2(nz - 1, (np.flatnonzero(np.diag(top)).max() - half) * 2**0.5))
    if beta == 57.0:
        assert axis <= 58.1 and diagonal <= 59.6, (axis, diagonal)


def test_span_too_short_to_reach_the_next_block_is_rejected():
    model = Blocks((5, 5, 4), columns={"domain": np.ones(100, dtype=np.int32)})
    slopes = mp.SlopeSectorTable([row(1, 0.0, 57.0)])
    with pytest.raises(mp.InvalidInput, match="max_bench_span >= 2"):
        mp.build_slope_precedence(model, slopes, max_bench_span=1, density=None)
    mp.build_slope_precedence(model, slopes, max_bench_span=2, density=None)


def test_azimuth_interpolation_wrap_and_zero_knot_derivative():
    knots = {0.0: 40.0, 90.0: 45.0, 180.0: 50.0, 270.0: 55.0}
    table = mp.SlopeSectorTable([row(1, az, beta) for az, beta in knots.items()], interp="cosine")
    for az, beta in knots.items():
        assert table.inter_ramp_angle(1, az) == pytest.approx(beta, abs=1e-12)
    assert abs(table.inter_ramp_angle(1, 359.999) - table.inter_ramp_angle(1, 0.001)) < 1e-5
    assert table.inter_ramp_angle(1, 45.0) == pytest.approx(42.5, abs=1e-12)
    assert table.inter_ramp_angle(1, 315.0) == pytest.approx(47.5, abs=1e-12)
    assert table.inter_ramp_angle(1, -45.0) == pytest.approx(47.5, abs=1e-12)
    # The two sides of a knot curve differently, so a central difference carries an
    # O(h) error even though the derivative is exactly zero.
    h = 1e-5
    for az in knots:
        slope = (table.inter_ramp_angle(1, az + h) - table.inter_ramp_angle(1, az - h)) / (2 * h)
        assert abs(slope) < 1e-7, (az, slope)
    linear = mp.SlopeSectorTable(table.rows, interp="linear")
    assert linear.inter_ramp_angle(1, 22.5) == pytest.approx(41.25, abs=1e-12)
    stepped = mp.SlopeSectorTable(table.rows, interp="none")
    assert stepped.inter_ramp_angle(1, 89.0) == pytest.approx(40.0, abs=1e-12)


def test_tarjan_scc_rejects_cycles_and_passes_dag():
    model, slopes = two_domain_model()
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
    rebuilt = mp.PrecedenceGraph(graph.n_nodes, graph.arcs)
    assert rebuilt == graph
    arcs = np.array([[10, 25], [25, 40], [40, 10], [1, 2]], dtype=np.uint32)
    with pytest.raises(mp.InvalidInput, match=r"10, 25, 40") as err:
        mp.PrecedenceGraph(100, arcs)
    assert isinstance(err.value, mp.PrecedenceCycle)
    with pytest.raises(mp.PrecedenceCycle):
        mp.PrecedenceGraph(5, [[3, 3]])


def economics(depth_cost=0.0):
    common = {"mining_cost_per_t": 2.5, "depth_cost_per_t_m": depth_cost}
    metal = {"grade_attr": "cu", "price": 8500.0, "selling_cost": 500.0, "grade_scale": 0.01}
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", **common),
            mp.Destination("leach", recovery=0.55, processing_cost_per_t=4.0, **metal, **common),
            mp.Destination("mill", recovery=0.88, processing_cost_per_t=14.0, **metal, **common),
        ]
    )


def test_ebv_multi_destination_and_mass_metal_balance():
    nx, ny, nz = 20, 20, 10
    n = nx * ny * nz
    rng = np.random.default_rng(101)
    density = rng.uniform(2.4, 3.0, n)
    density[(nz - 1) * nx * ny :] = 0.0
    cu = rng.lognormal(mean=-1.2, sigma=0.9, size=n)
    model = Blocks((nx, ny, nz), columns={"density": density, "cu": cu})
    econ = economics()
    val = mp.evaluate_economics(model, econ)
    volume = 1000.0

    names = val.destination_names
    routed = {names[i] for i in np.unique(val.destination_idx) if i >= 0}
    assert routed == {"waste", "leach", "mill"}
    air = density == 0.0
    assert np.all(val.destination_idx[air] == -1) and np.all(val.value[air] == 0.0)

    # Mass and metal balance against the input model.
    rel = abs(val.tonnes.sum() - (density * volume).sum()) / (density * volume).sum()
    assert rel < 1e-12
    ore = np.isin(val.destination_idx, [names.index("leach"), names.index("mill")])
    assert val.ore_tonnes.sum() == (density[ore] * volume).sum()
    assert np.all(val.ore_tonnes[~ore] == 0.0)
    expected_metal = density * volume * cu * 0.01
    np.testing.assert_allclose(val.contained_metal[ore], expected_metal[ore], rtol=1e-12)
    assert np.all(val.contained_metal[~ore] == 0.0)
    recovery = np.array([d.recovery if d.kind == "process" else 0.0 for d in econ.destinations])
    np.testing.assert_allclose(
        val.recovered_metal,
        recovery[np.maximum(val.destination_idx, 0)] * val.contained_metal,
        rtol=1e-12,
        atol=0,
    )

    # Each block takes the best destination.
    t = density * volume
    f = np.stack(
        [
            -t * 2.5,
            t * cu * 0.01 * 0.55 * 8000.0 - t * 6.5,
            t * cu * 0.01 * 0.88 * 8000.0 - t * 16.5,
        ]
    )
    np.testing.assert_allclose(val.value[~air], f.max(axis=0)[~air], rtol=1e-12)


def test_cutoff_grades_tie_waste_and_zero_value():
    waste = mp.Destination("waste", kind="waste", mining_cost_per_t=2.0)
    mill = mp.Destination(
        "mill",
        grade_attr="cu",
        price=8500.0,
        selling_cost=500.0,
        recovery=0.88,
        grade_scale=0.01,
        mining_cost_per_t=2.5,
        processing_cost_per_t=14.0,
    )
    econ = mp.EconomicModel([waste, mill])
    g_marginal = econ.marginal_cutoff("mill")
    g_breakeven = econ.breakeven_cutoff("mill")
    assert g_marginal == pytest.approx(14.5 / (0.01 * 0.88 * 8000.0), rel=1e-15)
    assert g_breakeven == pytest.approx(16.5 / (0.01 * 0.88 * 8000.0), rel=1e-15)
    assert mill.breakeven_cutoff == pytest.approx(g_breakeven, rel=1e-15)
    assert mill.marginal_cutoff == pytest.approx(14.0 / (0.01 * 0.88 * 8000.0), rel=1e-15)
    assert econ.breakeven_cutoff("mill", revenue_factor=0.5) == pytest.approx(2 * g_breakeven, rel=1e-15)

    density = np.full(2, 2.7)
    val = econ.evaluate(Blocks((1, 1, 2)), density, {"cu": np.array([g_marginal, g_breakeven])})
    tonnes = 2.7 * 1000.0
    assert abs(val.value[0] - (-tonnes * 2.0)) < 1e-11
    assert abs(val.value[1]) < 1e-11
    assert val.destination_idx[1] == 1


def test_revenue_and_cost_per_tonne_from_block_attributes():
    """Grade-dependent recovery and by-rock mining costs, as caller-supplied arrays."""
    rng = np.random.default_rng(11)
    n = 8 * 7 * 6
    density = rng.uniform(2.4, 3.0, n)
    density[:5] = 0.0
    grade = rng.lognormal(0.0, 0.8, n)
    recovery = np.minimum(0.95, 0.6 + 0.1 * grade)
    columns = {
        "density": density,
        "ni": grade,
        "revenue": grade * 0.01 * recovery * 5000.0,
        "cost": 8.0 - 2.0 * (grade > 2.0) * grade,  # a credit can turn a cost negative
        "mining": np.where(rng.random(n) < 0.5, 2.0, 3.5),
    }
    waste = mp.Destination("waste", kind="waste", mining_cost_per_t=0.5, cost_per_t_attr="mining")
    plant = mp.Destination(
        "plant",
        grade_attr="ni",
        grade_scale=0.01,
        price=100.0,
        recovery=0.5,
        processing_cost_per_t=3.0,
        revenue_per_t_attr="revenue",
        cost_per_t_attr="cost",
    )
    econ = mp.EconomicModel([waste, plant])
    model = Blocks((8, 7, 6), columns=columns)
    tonnes = density * 1000.0
    metal = tonnes * grade * 0.01
    before = None
    for factor in (0.4, 0.7, 1.0):
        val = mp.evaluate_economics(model, econ, revenue_factor=factor)
        as_waste = -tonnes * (0.5 + columns["mining"])
        as_ore = factor * (metal * 0.5 * 100.0 + tonnes * columns["revenue"]) - tonnes * (
            3.0 + columns["cost"]
        )
        np.testing.assert_allclose(val.value, np.maximum(as_waste, as_ore), rtol=1e-12)
        ore = val.ore_tonnes > 0
        assert 0 < ore.sum() < n
        np.testing.assert_allclose(val.recovered_metal.sum(), 0.5 * metal[ore].sum(), rtol=1e-12)
        assert before is None or np.all(val.value >= before)
        before = val.value

    # The expectation over identical realisations is the plain value.
    sims = {"revenue": np.repeat(columns["revenue"][:, None], 3, axis=1)}
    np.testing.assert_allclose(mp.evaluate_economics(model, econ, grades=sims).value, before, rtol=1e-12)

    # No single cut-off grade exists, and the reserves list grades only.
    assert plant.breakeven_cutoff is None and econ.marginal_cutoff("plant") is None
    by_phase, _, _ = mp.evaluate_pit_reserves(model, econ, np.zeros(n, np.int32))
    assert [c for c in by_phase.column_names if c.startswith("grade_")] == ["grade_ni"]
    assert type(econ).from_json(econ.to_json()) == econ
    assert plant.revenue_per_t_attr == "revenue" and waste.cost_per_t_attr == "mining"

    with pytest.raises(mp.InvalidInput, match="does not take a revenue attribute"):
        mp.Destination("waste", kind="waste", revenue_per_t_attr="revenue")
    with pytest.raises(mp.InvalidInput, match="revenue.*>= 0"):
        mp.evaluate_economics(model, econ, grades={"revenue": columns["revenue"] - 1e6})
    with pytest.raises(mp.InvalidInput, match="cost.*finite"):
        mp.evaluate_economics(model, econ, grades={"cost": np.full(n, np.nan)})
