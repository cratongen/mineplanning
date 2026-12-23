"""M5 acceptance checks from docs/design/M5-pushbacks-min-width-and-pit-reserves.md section 5."""

import itertools
import math
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row


def econ_model() -> mp.EconomicModel:
    metal = {"grade_attr": "cu", "price": 8500.0, "selling_cost": 500.0, "grade_scale": 0.01}
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
            mp.Destination("leach", recovery=0.55, processing_cost_per_t=4.0, mining_cost_per_t=2.5, **metal),
            mp.Destination("mill", recovery=0.88, processing_cost_per_t=14.0, mining_cost_per_t=2.5, **metal),
        ]
    )


def disc_offsets(width: float, dx: float, dy: float) -> list[tuple[int, int]]:
    nx_cells = max(1, round(width / dx))
    ny_cells = max(1, round(width / dy))
    cx = 0.5 if nx_cells % 2 == 0 else 0.0
    cy = 0.5 if ny_cells % 2 == 0 else 0.0
    r = width / 2.0 + 1e-9
    lo_x, hi_x = math.ceil(cx - r / dx), math.floor(cx + r / dx)
    lo_y, hi_y = math.ceil(cy - r / dy), math.floor(cy + r / dy)
    out = [
        (a, b)
        for b in range(lo_y, hi_y + 1)
        for a in range(lo_x, hi_x + 1)
        if math.hypot((a - cx) * dx, (b - cy) * dy) <= r
    ]
    return out or [(0, 0)]


def shifted(mask: np.ndarray, a: int, b: int) -> np.ndarray:
    """out[iy, ix] = mask[iy + b, ix + a], False outside the grid."""
    ny, nx = mask.shape
    out = np.zeros_like(mask)
    ys, yd = (slice(b, ny), slice(0, ny - b)) if b >= 0 else (slice(0, ny + b), slice(-b, ny))
    xs, xd = (slice(a, nx), slice(0, nx - a)) if a >= 0 else (slice(0, nx + a), slice(-a, nx))
    out[yd, xd] = mask[ys, xs]
    return out


def opening(mask: np.ndarray, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Independent NumPy binary opening by a disc given as cell offsets."""
    eroded = mask.copy()
    for a, b in offsets:
        eroded &= shifted(mask, a, b)
    out = np.zeros_like(mask)
    for a, b in offsets:
        out |= shifted(eroded, -a, -b)
    return out


def segment_sse(values: np.ndarray, masses: np.ndarray) -> float:
    m = masses.sum()
    if m <= 0:
        return 0.0
    mu = (masses * values).sum() / m
    return float((masses * (values - mu) ** 2).sum())


def brute_force_partition(values, masses, k, bounds):
    """Exhaustive minimum over all C(n-1, k-1) contiguous cut positions inside the tonnage window."""
    n = len(values)
    total = masses.sum()
    lo, hi = bounds[0] * total / k, bounds[1] * total / k
    tol = 1e-9 * total
    sse = np.full((n + 1, n + 1), np.inf)
    mass = np.zeros((n + 1, n + 1))
    for i in range(n):
        for j in range(i + 1, n + 1):
            mass[i, j] = masses[i:j].sum()
            sse[i, j] = segment_sse(values[i:j], masses[i:j])
    ok = (mass >= lo - tol) & (mass <= hi + tol)
    cost = np.where(ok, sse, np.inf)
    best = np.inf
    for cuts in itertools.combinations(range(1, n), k - 1):
        edges = (0, *cuts, n)
        c = sum(cost[edges[a], edges[a + 1]] for a in range(k))
        best = min(best, c)
    return best


def monotone_times(graph: mp.PrecedenceGraph, delay: np.ndarray, nz: int, per_bench: int) -> np.ndarray:
    """Fractional times where every block comes `delay` after its latest predecessor."""
    t = 1.0 + delay.copy()
    for iz in range(nz - 1, -1, -1):
        for b in range(iz * per_bench, (iz + 1) * per_bench):
            preds = graph.predecessors_of(b)
            if len(preds):
                t[b] = t[preds].max() + delay[b]
    return t


def test_1d_cluster_dp_matches_brute_force():
    rng = np.random.default_rng(202605)
    nx, ny, nz, k = 14, 1, 5, 4
    n = nx * ny * nz
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    econ = econ_model()
    solved = 0
    for _ in range(20):
        density = rng.uniform(2.2, 3.0, n)
        model = Blocks(
            (nx, ny, nz),
            columns={"domain": np.ones(n, np.int32), "density": density, "cu": rng.uniform(0.0, 1.0, n)},
        )
        graph = mp.build_slope_precedence(model, slopes, max_bench_span=2)
        times = np.round(monotone_times(graph, rng.uniform(0.0, 0.6, n), nz, nx * ny), 2)
        assert len(np.unique(times)) > 30
        values, inverse = np.unique(times, return_inverse=True)
        masses = np.bincount(inverse, weights=density * 1000.0)
        bounds = (0.5, 2.0)
        best = brute_force_partition(values, masses, k, bounds)
        rules = mp.PushbackRules(
            num_phases=k, min_mining_width_m=10.0, min_pushback_width_m=10.0, tonnage_bounds_ratio=bounds
        )
        if not np.isfinite(best):
            with pytest.raises(mp.InvalidInput, match="K = 4"):
                mp.select_pushbacks(model, graph, econ, rules, extraction_time=times)
            continue
        res = mp.select_pushbacks(model, graph, econ, rules, extraction_time=times)
        solved += 1
        assert res.clustering == "dp" and res.num_phases == k and res.width_loss_tonnes == 0.0
        got = sum(
            segment_sse(times[res.phase_of_block == p], density[res.phase_of_block == p] * 1000.0)
            for p in range(k)
        )
        assert got == pytest.approx(best, rel=1e-9, abs=1e-9)
        assert res.cluster_objective == pytest.approx(best, rel=1e-9, abs=1e-9)
        for p in range(k):
            assert res.thresholds[p] == pytest.approx(times[res.phase_of_block == p].max())

        tight = mp.PushbackRules(
            num_phases=k, min_mining_width_m=10.0, min_pushback_width_m=10.0, tonnage_bounds_ratio=(1.0, 1.0)
        )
        with pytest.raises(mp.InvalidInput, match=r"K = 4.*\[L, U\]"):
            mp.select_pushbacks(model, graph, econ, tight, extraction_time=times)
    print("SOLVED", solved)
    assert solved >= 15


def deposit(nx, ny, nz, seed):
    """A copper pipe centred on the grid whose grade fades with depth, so the pit stays off the edges."""
    n = nx * ny * nz
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
    dist2 = ((ix - (nx - 1) / 2.0) / (nx / 6.0)) ** 2 + ((iy - (ny - 1) / 2.0) / (ny / 6.0)) ** 2
    core = np.exp(-0.5 * dist2) * np.exp(-0.1 * (nz - 1 - iz))
    columns = {
        "domain": np.ones(n, np.int32),
        "density": rng.uniform(2.5, 2.9, n),
        "cu": rng.lognormal(-1.0, 0.4, n) * core,
    }
    return Blocks((nx, ny, nz), columns=columns)


@pytest.fixture(scope="module")
def pit_3d():
    nx, ny, nz = 30, 30, 12
    model = deposit(nx, ny, nz, 202605)
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
    econ = econ_model()
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.3, 1.0, 15))
    rules = mp.PushbackRules(
        num_phases=4, min_mining_width_m=30.0, min_pushback_width_m=30.0, tonnage_bounds_ratio=(0.5, 2.0)
    )
    res = mp.select_pushbacks(model, graph, econ, rules, shells=shells, revenue_factor=1.0)
    return model, graph, econ, shells, rules, res


def bench_increments(res, k, shape):
    nz, ny, nx = shape
    prev = res.phase_mask(k - 1, cumulative=True) if k > 0 else np.zeros(nx * ny * nz, bool)
    inc = res.phase_mask(k, cumulative=True) & ~prev
    return inc.reshape(nz, ny, nx)


def test_shrinking_deferral_preserves_closure_nesting_and_min_width(pit_3d):
    _, graph, _, shells, rules, res = pit_3d
    upit = shells.shells[-1].mask
    top = upit.reshape(12, 30, 30)[-1]
    assert not (top[0].any() or top[-1].any() or top[:, 0].any() or top[:, -1].any())
    assert res.num_phases == 4 and res.dropped_empty_phases == 0
    prev = np.zeros_like(upit)
    offsets = disc_offsets(rules.min_pushback_width_m, 10.0, 10.0)
    for k in range(res.num_phases):
        cum = res.phase_mask(k, cumulative=True)
        assert graph.is_closed(cum)
        assert np.all(prev <= cum) and cum.sum() > prev.sum()
        assert np.all(cum <= upit)
        inc = bench_increments(res, k, (12, 30, 30))
        for z in range(inc.shape[0]):
            assert np.array_equal(opening(inc[z], offsets), inc[z])
        prev = cum
    # Independent widths (W_m > W_pb) are allowed; non-positive widths are rejected.
    indep = mp.PushbackRules(num_phases=4, min_mining_width_m=40.0, min_pushback_width_m=30.0)
    assert indep.min_mining_width_m == 40.0 and indep.min_pushback_width_m == 30.0
    with pytest.raises(mp.InvalidInput, match="min_mining_width_m"):
        mp.PushbackRules(num_phases=4, min_mining_width_m=0.0, min_pushback_width_m=30.0)
    with pytest.raises(mp.InvalidInput, match="min_pushback_width_m"):
        mp.PushbackRules(num_phases=4, min_mining_width_m=20.0, min_pushback_width_m=0.0)

    again = pickle.loads(pickle.dumps(res))
    assert again == res and mp.PushbackResult.from_json(res.to_json()) == res
    assert mp.PushbackRules.from_json(rules.to_json()) == rules


def test_mip_width_method_matches_morphology():
    nx, ny, nz = 12, 12, 5
    model = deposit(nx, ny, nz, 7)
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=2)
    econ = econ_model()
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.3, 1.2, 10))
    out = {}
    for method in ("morphology", "mip"):
        rules = mp.PushbackRules(
            num_phases=3,
            min_mining_width_m=20.0,
            min_pushback_width_m=30.0,
            width_method=method,
            mip=mp.MipSettings(threads=1, rel_gap=0.0, abs_gap=1e-9),
        )
        out[method] = mp.select_pushbacks(model, graph, econ, rules, shells=shells)
    assert out["mip"].num_phases >= 1
    np.testing.assert_array_equal(out["mip"].phase_of_block, out["morphology"].phase_of_block)


def two_pod_model():
    nx, ny, nz = 30, 10, 5
    n = nx * ny * nz
    idx = np.arange(n)
    ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
    pod = ((ix <= 7) & (ix >= 2) | (ix >= 22) & (ix <= 27)) & (iy >= 2) & (iy <= 7) & (iz <= 2)
    cu = np.where(pod, 1.2 + 0.6 * iz, 0.0)
    columns = {"domain": np.ones(n, np.int32), "density": np.full(n, 2.7), "cu": cu}
    return Blocks((nx, ny, nz), columns=columns), (nz, ny, nx)


def test_increment_components_extend_closed():
    model, shape = two_pod_model()
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=2)
    econ = econ_model()
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.2, 1.0, 9))
    base_rules = {"num_phases": 2, "min_mining_width_m": 20.0, "min_pushback_width_m": 20.0}
    base = mp.select_pushbacks(model, graph, econ, mp.PushbackRules(**base_rules), shells=shells)
    assert base.num_phases >= 1
    nx = shape[2]
    west = (np.arange(model.columns["cu"].size) % nx) < nx // 2
    for k, comps in enumerate(base.component_tonnes_per_phase):
        assert len(comps) == 2
        inc = base.phase_mask(k)
        assert sorted(comps) == pytest.approx(
            sorted([2700.0 * (inc & west).sum(), 2700.0 * (inc & ~west).sum()])
        )

    split = mp.select_pushbacks(
        model, graph, econ, mp.PushbackRules(split_components=True, **base_rules), shells=shells
    )
    assert split.num_phases == 2 * base.num_phases
    np.testing.assert_array_equal(split.phase_parent, np.repeat(np.arange(base.num_phases), 2))
    for p in range(split.num_phases):
        assert graph.is_closed(split.phase_mask(p, cumulative=True))
    for k in range(base.num_phases):
        before = base.phase_mask(k - 1, cumulative=True) if k else np.zeros_like(west)
        first, second = split.phase_mask(2 * k), split.phase_mask(2 * k + 1)
        # Either component alone extends the earlier phases to a closed set.
        assert graph.is_closed(before | first) and graph.is_closed(before | second)
        np.testing.assert_array_equal(first | second, base.phase_mask(k))
        tonnes = sorted([2700.0 * first.sum(), 2700.0 * second.sum()])
        assert tonnes == pytest.approx(sorted(base.component_tonnes_per_phase[k]))


TOTALS = ("rock_tonnes", "ore_tonnes", "waste_tonnes", "contained_metal", "recovered_metal", "value")


def test_pit_reserves_mass_and_metal_balance_across_benches_and_phases(pit_3d):
    model, _, econ, shells, _, res = pit_3d
    val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
    mined = res.phase_of_block >= 0
    ore = val.ore_tonnes
    direct = {
        "rock_tonnes": val.tonnes[mined].sum(),
        "ore_tonnes": ore[mined].sum(),
        "waste_tonnes": (val.tonnes - ore)[mined].sum(),
        "contained_metal": val.contained_metal[mined].sum(),
        "recovered_metal": val.recovered_metal[mined].sum(),
        "value": val.value[mined].sum(),
    }
    assert direct["ore_tonnes"] > 0 and direct["waste_tonnes"] > 0
    for table in (res.by_phase, res.by_bench, res.by_panel):
        for name in TOTALS:
            assert table[name].sum() == pytest.approx(direct[name], rel=1e-9)
        assert int(table["blocks"].sum()) == int(mined.sum())
    for p in range(res.num_phases):
        in_p = res.phase_of_block == p
        assert res.by_phase["rock_tonnes"][p] == pytest.approx(val.tonnes[in_p].sum(), rel=1e-9)
        assert res.by_phase["ore_tonnes"][p] == pytest.approx(ore[in_p].sum(), rel=1e-9)
        assert res.by_phase["contained_metal"][p] == pytest.approx(val.contained_metal[in_p].sum(), rel=1e-9)

    envelope = shells.shell_of_block >= 0
    assert res.by_phase["rock_tonnes"].sum() + res.width_loss_tonnes == pytest.approx(
        val.tonnes[envelope].sum(), rel=1e-9
    )
    assert res.by_phase["value"].sum() + res.width_loss_value == pytest.approx(
        val.value[envelope].sum(), rel=1e-9
    )

    by_phase, by_bench, by_panel = mp.evaluate_pit_reserves(model, econ, res.phase_of_block)
    for mine, theirs in ((by_phase, res.by_phase), (by_bench, res.by_bench), (by_panel, res.by_panel)):
        assert mine.column_names == theirs.column_names
        for name in mine.column_names:
            np.testing.assert_array_equal(mine[name], theirs[name])
