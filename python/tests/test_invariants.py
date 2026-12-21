"""End-to-end mathematical, physical, geometric, optimization, risk, and __minetypes__ invariants.

Every randomized property runs through a deterministic seeded `numpy.random.Generator` runner
with zero external property-testing dependencies. Failures report `(seed, trial)` so any
counterexample can be reproduced immediately.
"""

from __future__ import annotations

import json
import math
import pickle
from collections import deque

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row, split_cells


def run_property(check, *, trials: int = 32, seed: int = 20261231) -> None:
    """Run `check(rng)` across `trials` deterministic seeds and report `(seed, trial)` on failure."""
    for trial in range(trials):
        rng = np.random.default_rng(np.random.SeedSequence([seed, trial]))
        try:
            check(rng)
        except Exception as exc:
            raise AssertionError(f"property failed on seed={seed}, trial={trial}: {exc}") from exc


# ---------------------------------------------------------------------------
# Shared helpers and independent oracles
# ---------------------------------------------------------------------------


def _cu_econ() -> mp.EconomicModel:
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
            mp.Destination(
                "leach",
                kind="process",
                grade_attr="cu",
                price=8500.0,
                selling_cost=500.0,
                recovery=0.55,
                grade_scale=0.01,
                mining_cost_per_t=2.5,
                processing_cost_per_t=4.5,
            ),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="cu",
                price=8500.0,
                selling_cost=500.0,
                recovery=0.88,
                grade_scale=0.01,
                mining_cost_per_t=2.5,
                processing_cost_per_t=14.0,
            ),
        ]
    )


def _au_econ(*, mining: float = 20.0, processing: float = 25.0, price: float = 60.0) -> mp.EconomicModel:
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=mining),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="au",
                price=price,
                recovery=1.0,
                mining_cost_per_t=mining,
                processing_cost_per_t=processing,
            ),
        ]
    )


def _random_dag(rng: np.random.Generator, n: int, edge_prob: float) -> mp.PrecedenceGraph:
    arcs = []
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < edge_prob:
                arcs.append([u, v])
    if not arcs and n >= 2:
        arcs.append([0, 1])
    arr = np.array(arcs, dtype=np.int64) if arcs else np.empty((0, 2), dtype=np.int64)
    return mp.PrecedenceGraph(n, arr)


def _all_closures(graph: mp.PrecedenceGraph) -> np.ndarray:
    """Enumerate every precedence-closed subset of a small DAG as boolean rows."""
    n = graph.n_nodes
    assert n <= 64
    waiting = np.array([len(graph.predecessors_of(u)) for u in range(n)], dtype=np.int32)
    queue = deque(u for u in range(n) if waiting[u] == 0)
    masks = np.array([0], dtype=np.uint64)
    while queue:
        u = queue.popleft()
        need = np.uint64(0)
        for p in graph.predecessors_of(u):
            need |= np.uint64(1) << np.uint64(int(p))
        masks = np.concatenate([masks, masks[(masks & need) == need] | (np.uint64(1) << np.uint64(u))])
        for v in graph.successors_of(u):
            vi = int(v)
            waiting[vi] -= 1
            if waiting[vi] == 0:
                queue.append(vi)
    return ((masks[:, None] >> np.arange(n, dtype=np.uint64)) & np.uint64(1)).astype(bool)


def _semi_deviation(values: np.ndarray, probs: np.ndarray, target: float | None) -> np.ndarray:
    t = (values @ probs)[:, None] if target is None else target
    return np.sqrt((np.clip(t - values, 0.0, None) ** 2) @ probs)


def _stope_candidate_dict(
    cid: int, level: int, u0: int, u1: int, walls: list[tuple[float, float]], value: float
) -> dict:
    wall_list = [[float(f), float(h)] for f, h in walls]
    return {
        "id": cid,
        "level": level,
        "u_start_idx": u0,
        "u_end_idx": u1,
        "walls": wall_list,
        "true_widths": [h - f for f, h in wall_list],
        "designed_tonnes": 1.0,
        "skin_tonnes": 0.0,
        "diluted_tonnes": 1.0,
        "designed_metal": 1.0,
        "skin_metal": 0.0,
        "diluted_metal": 1.0,
        "diluted_grade": 1.0,
        "value": float(value),
        "lattice_bound_loss": 0.0,
        "reject_reasons": [],
    }


def _pool_from_dicts(cands: list[dict]) -> mp.StopeCandidatePool:
    return mp.StopeCandidatePool.from_json(json.dumps({"candidates": cands}))


def _brute_force_mwis(n: int, edges: np.ndarray, values: list[float]) -> float:
    """Exact maximum-weight independent set over a small conflict graph."""
    adj = [0] * n
    for u, v in edges.tolist():
        adj[u] |= 1 << v
        adj[v] |= 1 << u

    best = 0.0
    pos_suffix = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        pos_suffix[i] = pos_suffix[i + 1] + max(0.0, values[i])

    def dfs(idx: int, blocked: int, acc: float) -> None:
        nonlocal best
        if acc + pos_suffix[idx] <= best + 1e-12:
            return
        if idx == n:
            best = max(best, acc)
            return
        if not (blocked & (1 << idx)) and values[idx] > 0.0:
            dfs(idx + 1, blocked | adj[idx], acc + values[idx])
        dfs(idx + 1, blocked, acc)

    dfs(0, 0, 0.0)
    return best


def _ru_cvar(values: np.ndarray, alpha: float) -> float:
    """Rockafellar-Uryasev lower-tail CVaR for equally likely realisations."""
    v = np.asarray(values, dtype=np.float64)
    return float(max(eta - np.maximum(eta - v, 0.0).sum() / (alpha * len(v)) for eta in v))


def _assert_protocol_table(tbl: mp.Table) -> None:
    d = tbl.__minetypes__()
    assert isinstance(d, dict)
    assert d["protocol"] == 1
    assert d["kind"] == "table"
    cols = d["columns"]
    assert isinstance(cols, dict)
    assert set(d["units"]) <= set(cols)
    for key in ("categories", "crs", "length_unit"):
        assert key in d
    n_rows = len(tbl)
    for name, arr in cols.items():
        assert isinstance(arr, np.ndarray), name
        assert arr.ndim == 1 and len(arr) == n_rows, (name, arr.shape, n_rows)
        assert not arr.flags.writeable, f"table column {name!r} must be read-only"


def _assert_protocol_mesh(mesh: mp.Mesh) -> None:
    d = mesh.__minetypes__()
    assert isinstance(d, dict)
    assert d["protocol"] == 1
    assert d["kind"] == "mesh"
    coords, tris = d["coords"], d["triangles"]
    assert isinstance(coords, np.ndarray) and isinstance(tris, np.ndarray)
    assert not coords.flags.writeable and not tris.flags.writeable
    assert coords.ndim == 2 and coords.shape[1] == 3
    assert tris.ndim == 2 and tris.shape[1] == 3
    assert np.all(np.isfinite(coords))
    if tris.size > 0:
        assert int(tris.min()) >= 0 and int(tris.max()) < len(coords)
    assert mesh.volume > 0.0


def _assert_protocol_polylines(lines: mp.Polylines) -> None:
    d = lines.__minetypes__()
    assert isinstance(d, dict)
    assert d["protocol"] == 1
    assert d["kind"] == "polylines"
    coords = d["coords"]
    part_off = d["part_offsets"]
    feat_off = d["feature_offsets"]
    closed = d["closed"]
    for arr in (coords, part_off, feat_off, closed):
        assert isinstance(arr, np.ndarray)
        assert not arr.flags.writeable
    assert coords.ndim == 2 and coords.shape[1] == 3 and np.all(np.isfinite(coords))
    assert part_off.ndim == 1 and len(part_off) >= 1
    assert int(part_off[0]) == 0 and int(part_off[-1]) == len(coords)
    assert np.all(np.diff(part_off.astype(np.int64)) >= 0)
    n_parts = len(part_off) - 1
    assert feat_off.ndim == 1 and len(feat_off) >= 1
    assert int(feat_off[0]) == 0 and int(feat_off[-1]) == n_parts
    assert np.all(np.diff(feat_off.astype(np.int64)) >= 0)
    assert closed.shape == (n_parts,) and closed.dtype == np.bool_
    sizes = np.diff(part_off.astype(np.int64))
    assert np.all(sizes >= np.where(closed, 3, 2))
    n_feats = len(feat_off) - 1
    for name, arr in d["columns"].items():
        assert isinstance(arr, np.ndarray) and arr.shape == (n_feats,)
        assert not arr.flags.writeable, f"polyline feature column {name!r} must be read-only"


def _assert_roundtrip(obj) -> None:
    raw = obj.to_json()
    json.loads(raw)
    from_json = type(obj).from_json(raw)
    assert from_json == obj, f"JSON round-trip mismatch for {type(obj).__name__}"
    from_pickle = pickle.loads(pickle.dumps(obj))
    assert from_pickle == obj, f"pickle round-trip mismatch for {type(obj).__name__}"


# ---------------------------------------------------------------------------
# 1. Economics & Cut-Off Invariants
# ---------------------------------------------------------------------------


def test_economics_monotonicity_and_conservation() -> None:
    """Verify RF monotonicity, mass/metal/air conservation, cut-off order, Jensen's inequality,
    malformed EconomicModel.from_json rejection, and overlapping sub-block rejection.
    """
    strict_jensen_seen = False

    def check(rng: np.random.Generator) -> None:
        nonlocal strict_jensen_seen
        nx = int(rng.integers(3, 6))
        ny = int(rng.integers(3, 6))
        nz = int(rng.integers(2, 5))
        n = nx * ny * nz
        size = tuple(float(x) for x in rng.uniform(5.0, 15.0, size=3))
        origin = tuple(float(x) for x in rng.uniform(-50.0, 50.0, size=3))
        ref_z = origin[2] + nz * size[2]

        c_waste = float(rng.uniform(0.5, 6.0))
        price = float(rng.uniform(5000.0, 12000.0))
        selling = float(rng.uniform(0.0, 800.0))
        rec_leach = float(rng.uniform(0.40, 0.70))
        rec_mill = float(rng.uniform(0.75, 0.98))
        depth_cost = float(rng.uniform(0.0, 0.05))

        econ = mp.EconomicModel(
            [
                mp.Destination(
                    "waste",
                    kind="waste",
                    mining_cost_per_t=c_waste,
                    depth_cost_per_t_m=depth_cost,
                    reference_z=ref_z,
                ),
                mp.Destination(
                    "leach",
                    kind="process",
                    grade_attr="cu",
                    price=price,
                    selling_cost=selling,
                    recovery=rec_leach,
                    grade_scale=0.01,
                    mining_cost_per_t=c_waste + float(rng.uniform(0.0, 1.0)),
                    processing_cost_per_t=float(rng.uniform(3.0, 9.0)),
                    depth_cost_per_t_m=depth_cost,
                    reference_z=ref_z,
                ),
                mp.Destination(
                    "mill",
                    kind="process",
                    grade_attr="cu",
                    price=price,
                    selling_cost=selling,
                    recovery=rec_mill,
                    grade_scale=0.01,
                    mining_cost_per_t=c_waste + float(rng.uniform(0.0, 1.0)),
                    processing_cost_per_t=float(rng.uniform(10.0, 22.0)),
                    depth_cost_per_t_m=depth_cost,
                    reference_z=ref_z,
                ),
            ]
        )

        density = rng.uniform(2.0, 3.4, size=n)
        air_count = max(2, n // 7)
        air_idx = rng.choice(n, size=air_count, replace=False)
        density[air_idx[: air_count // 2]] = 0.0
        density[air_idx[air_count // 2 :]] = np.nan
        air = (density == 0.0) | np.isnan(density)

        cu = np.where(rng.random(n) < 0.2, 0.0, rng.lognormal(-0.9, 0.9, size=n))
        model = Blocks((nx, ny, nz), size=size, origin=origin, columns={"density": density, "cu": cu})

        rf_pair = np.sort(rng.uniform(0.25, 2.25, size=2))
        rf1, rf2 = float(rf_pair[0]), float(rf_pair[1])
        v1 = mp.evaluate_economics(model, econ, revenue_factor=rf1)
        v2 = mp.evaluate_economics(model, econ, revenue_factor=rf2)

        # Revenue-factor monotonicity.
        scale = np.maximum(1.0, np.abs(v2.value))
        assert np.all(v1.value <= v2.value + 1e-9 * scale)

        # Conservation and air-block semantics.
        vol = float(np.prod(size))
        for val in (v1, v2):
            assert np.all(val.destination_idx[air] == -1)
            assert np.all(val.value[air] == 0.0)
            assert np.all(val.tonnes[air] == 0.0)
            assert np.all(val.ore_tonnes[air] == 0.0)
            assert np.all(val.contained_metal[air] == 0.0)
            assert np.all(val.recovered_metal[air] == 0.0)
            assert np.all(val.destination_idx[~air] >= 0)
            assert np.all(val.ore_tonnes <= val.tonnes + 1e-12)
            assert np.all(val.recovered_metal <= val.contained_metal + 1e-12)
            np.testing.assert_allclose(val.tonnes[~air], density[~air] * vol, rtol=1e-12)

        # Cut-off ordering: marginal_cutoff <= breakeven_cutoff whenever waste mining cost >= 0.
        for dest in econ.destinations:
            if dest.kind == "process":
                assert dest.marginal_cutoff is not None and dest.breakeven_cutoff is not None
                assert 0.0 <= dest.marginal_cutoff <= dest.breakeven_cutoff + 1e-12
                for rf in (rf1, rf2):
                    mc = econ.marginal_cutoff(dest.name, revenue_factor=rf)
                    bc = econ.breakeven_cutoff(dest.name, revenue_factor=rf)
                    assert mc is not None and bc is not None
                    assert 0.0 <= mc <= bc + 1e-12

        # Expected-value Jensen inequality: E[max_d f_d] >= max_d E[f_d].
        s = int(rng.integers(3, 7))
        probs = rng.dirichlet(np.ones(s))
        cu_2d = rng.lognormal(-0.8, 1.0, size=(n, s))
        ev_multi = mp.evaluate_economics(
            model, econ, density=density, grades={"cu": cu_2d}, probabilities=probs
        ).value
        ev_per_dest = [
            mp.evaluate_economics(
                model,
                mp.EconomicModel([d]),
                density=density,
                grades={"cu": cu_2d} if d.kind == "process" else None,
                probabilities=probs if d.kind == "process" else None,
            ).value
            for d in econ.destinations
        ]
        ev_max_single = np.maximum.reduce(ev_per_dest)
        assert np.all(ev_multi >= ev_max_single - 1e-9 * np.maximum(1.0, np.abs(ev_multi)))
        if np.any(ev_multi > ev_max_single + 1e-6):
            strict_jensen_seen = True

    run_property(check, trials=32, seed=20261231)
    assert strict_jensen_seen, "expected strict Jensen gap on destination-switching blocks"

    # Malformed EconomicModel.from_json must raise InvalidInput eagerly at deserialization.
    base_data = json.loads(_cu_econ().to_json())

    def _mutate_json(fn) -> str:
        payload = json.loads(json.dumps(base_data))
        fn(payload)
        return json.dumps(payload)

    malformed = [
        _mutate_json(lambda p: p["destinations"][1].__setitem__("grade_attr", None)),
        _mutate_json(lambda p: p["destinations"][1].__setitem__("grade_attr", "")),
        _mutate_json(lambda p: p["destinations"][1].__setitem__("recovery", 0.0)),
        _mutate_json(lambda p: p["destinations"][1].__setitem__("recovery", -0.5)),
        _mutate_json(lambda p: p["destinations"][1].__setitem__("recovery", 1.25)),
        _mutate_json(lambda p: p["destinations"][1].__setitem__("grade_scale", 0.0)),
        _mutate_json(lambda p: p["destinations"][0].__setitem__("grade_attr", "cu")),
        _mutate_json(lambda p: p.__setitem__("revenue_factor", 0.0)),
        _mutate_json(lambda p: p.__setitem__("revenue_factor", -1.0)),
        json.dumps({"destinations": [], "revenue_factor": 1.0}),
    ]
    for bad_json in malformed:
        with pytest.raises(mp.InvalidInput):
            mp.EconomicModel.from_json(bad_json)

    # Overlapping sub-blocks inside the same parent cell must raise InvalidInput even when
    # total sub-block volume <= 1.0 (e.g., two identical [0, 0.5] x [0, 1] x [0, 1] boxes).
    count = (4, 4, 2)
    size = (2.0, 4.0, 5.0)
    n_cells = int(np.prod(count))
    cols = {
        "density": np.full(n_cells, 2.7),
        "au": np.full(n_cells, 4.0),
        "domain": np.ones(n_cells, dtype=np.int32),
    }
    reg = Blocks(count, size=size, columns=cols)
    fw = mp.StopeFramework.planar(
        reg,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=4.0,
        level_interval_m=10.0,
        cell_m=1.0,
        u_count=4,
        v_count=1,
        w_count=8,
    )
    rules = mp.StopeRules(
        length_m=(4.0, 16.0),
        true_width_m=(2.0, 6.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=1.0,
        grade_attr="au",
    )
    econ_au = _au_econ()
    pool = mp.generate_stope_candidates(fw, rules, econ_au, reg)
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=3.0)
    graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
    reg_sel = mp.select_stopes(fw, rules, pool, graph, econ_au, reg)
    assert len(reg_sel.selected_ids) >= 1

    # Control: clean disjoint half-cell partition matches the parent model.
    disjoint = [((0.0, 0.0, 0.0), (0.5, 1.0, 1.0)), ((0.5, 0.0, 0.0), (1.0, 1.0, 1.0))]
    sub_ok = Blocks(count, size=size, **split_cells(count, cols, disjoint))
    ok_sel = mp.select_stopes(fw, rules, pool, graph, econ_au, sub_ok)
    np.testing.assert_allclose(
        ok_sel.by_stope["diluted_tonnes"], reg_sel.by_stope["diluted_tonnes"], rtol=1e-9
    )

    overlapping_cases = [
        # Two identical half-boxes: total volume = 1.0, exact pairwise overlap.
        [((0.0, 0.0, 0.0), (0.5, 1.0, 1.0)), ((0.0, 0.0, 0.0), (0.5, 1.0, 1.0))],
        # Partially overlapping boxes: total volume = 0.6 + 0.4 = 1.0, overlap on [0.4, 0.6].
        [((0.0, 0.0, 0.0), (0.6, 1.0, 1.0)), ((0.4, 0.0, 0.0), (0.8, 1.0, 1.0))],
        # Volume-overflowing overlap: total volume = 1.4.
        [((0.0, 0.0, 0.0), (0.7, 1.0, 1.0)), ((0.3, 0.0, 0.0), (1.0, 1.0, 1.0))],
    ]
    for bad_parts in overlapping_cases:
        sub_bad = Blocks(count, size=size, **split_cells(count, cols, bad_parts))
        with pytest.raises(mp.InvalidInput):
            mp.select_stopes(fw, rules, pool, graph, econ_au, sub_bad)


# ---------------------------------------------------------------------------
# 2. Ultimate Pit, Max-Closure & Nested Shells Monotonicity
# ---------------------------------------------------------------------------


def test_nested_pit_monotonicity_and_strong_duality() -> None:
    """Verify ultimate pit closure/balance, nested pit monotonicity & warm-start parity,
    and exact Max-Flow / Min-Cut / LP strong duality on random DAGs.
    """
    econ = _cu_econ()

    def check_pit_and_shells(rng: np.random.Generator) -> None:
        nx = int(rng.integers(4, 7))
        ny = int(rng.integers(4, 7))
        nz = int(rng.integers(3, 5))
        n = nx * ny * nz
        size = tuple(float(x) for x in rng.uniform(8.0, 14.0, size=3))

        density = rng.uniform(2.4, 3.1, size=n)
        top_start = (nz - 1) * nx * ny
        air_top = rng.choice(np.arange(top_start, n), size=max(1, (nx * ny) // 5), replace=False)
        density[air_top] = 0.0

        cu = rng.lognormal(-1.0, 0.9, size=n)
        domain = np.ones(n, dtype=np.int32)
        model = Blocks((nx, ny, nz), size=size, columns={"density": density, "cu": cu, "domain": domain})

        beta = float(rng.uniform(35.0, 52.0))
        slopes = mp.SlopeSectorTable([row(1, 0.0, beta, face=80.0)])
        need = math.ceil(max(size[0], size[1]) * math.tan(math.radians(beta)) / size[2] - 1e-9)
        graph = mp.build_slope_precedence(model, slopes, max_bench_span=max(3, need))

        # Ultimate pit invariants and exact mass/metal/value balance.
        pit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
        val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
        assert graph.is_closed(pit.mask)
        assert pit.total_value >= -1e-12
        assert pit.total_tonnes == pytest.approx(float(val.tonnes[pit.mask].sum()), rel=1e-12, abs=1e-9)
        assert pit.ore_tonnes == pytest.approx(float(val.ore_tonnes[pit.mask].sum()), rel=1e-12, abs=1e-9)
        assert pit.ore_tonnes + pit.waste_tonnes == pytest.approx(pit.total_tonnes, rel=1e-12, abs=1e-9)
        assert pit.total_value == pytest.approx(float(val.value[pit.mask].sum()), rel=1e-11, abs=1e-8)
        if pit.ore_tonnes > 0.0:
            assert pit.strip_ratio == pytest.approx(pit.waste_tonnes / pit.ore_tonnes, rel=1e-12)
        np.testing.assert_array_equal(pit.destination_idx, val.destination_idx)

        # Nested shells monotonicity, warm-start == cold-start, and shell_of_block partition.
        n_rfs = int(rng.integers(5, 8))
        rfs = np.sort(rng.uniform(0.25, 2.0, size=n_rfs))
        # Ensure strictly ascending factors.
        for k in range(1, n_rfs):
            if rfs[k] <= rfs[k - 1] + 1e-3:
                rfs[k] = rfs[k - 1] + 0.05
        rule = str(rng.choice(["race", "highest_label", "lowest_label"]))

        warm = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True, rule=rule)
        cold = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=False, rule=rule)

        np.testing.assert_array_equal(warm.shell_of_block, cold.shell_of_block)
        prev_mask = np.zeros(n, dtype=bool)
        prev_tonnes = 0.0
        for k, (sw, sc) in enumerate(zip(warm.shells, cold.shells, strict=True)):
            np.testing.assert_array_equal(sw.mask, sc.mask)
            assert sw.total_value == pytest.approx(sc.total_value, rel=1e-12, abs=1e-9)
            assert sw.total_tonnes == pytest.approx(sc.total_tonnes, rel=1e-12, abs=1e-9)
            assert graph.is_closed(sw.mask)
            assert sw.total_value >= -1e-12
            assert not np.any(prev_mask & ~sw.mask), f"shell {k} broke nesting"
            assert sw.total_tonnes >= prev_tonnes - 1e-9
            expected_slice = sw.mask & ~prev_mask
            np.testing.assert_array_equal(warm.shell_of_block == k, expected_slice)
            prev_mask = sw.mask
            prev_tonnes = sw.total_tonnes
        np.testing.assert_array_equal(warm.shell_of_block >= 0, warm.shells[-1].mask)

    run_property(check_pit_and_shells, trials=24, seed=20261232)

    def check_strong_duality(rng: np.random.Generator) -> None:
        n = int(rng.integers(6, 18))
        dag = _random_dag(rng, n, float(rng.uniform(0.12, 0.45)))
        weights = rng.uniform(-5.0, 5.0, size=n)
        # Inject occasional exact zeros and ties to stress degeneracy.
        zero_idx = rng.choice(n, size=max(1, n // 5), replace=False)
        weights[zero_idx] = rng.choice([-1.0, 0.0, 1.0], size=len(zero_idx))

        arcs = dag.arcs
        m = len(arcs)
        a = np.zeros((m, n), dtype=np.float64)
        for row_idx, (u, v) in enumerate(arcs.tolist()):
            a[row_idx, u] = 1.0
            a[row_idx, v] = -1.0
        lp = mp.solve_lp(
            weights,
            a,
            np.full(m, -np.inf),
            np.zeros(m),
            np.zeros(n),
            np.ones(n),
            sense="maximize",
        )
        assert lp.status == "optimal"

        for rule in ("race", "highest_label", "lowest_label"):
            mask, opt_w, _ = mp.pseudoflow_max_closure(dag, weights, rule=rule)
            assert dag.is_closed(mask)
            assert opt_w >= -1e-12
            assert opt_w == pytest.approx(float(weights[mask].sum()), abs=1e-9)
            assert opt_w == pytest.approx(lp.objective, rel=1e-9, abs=1e-8)

    run_property(check_strong_duality, trials=48, seed=20261233)


# ---------------------------------------------------------------------------
# 3. Pushbacks Disjointness, Union & Precedence Feasibility
# ---------------------------------------------------------------------------


def test_pushback_disjointness_union_and_closure() -> None:
    """Verify pushback phase disjointness, ultimate-pit containment, cumulative closure,
    and reserve conservation via `evaluate_pit_reserves`.
    """
    econ = _cu_econ()
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    totals = ("rock_tonnes", "ore_tonnes", "waste_tonnes", "contained_metal", "recovered_metal", "value")
    wide_solved = 0

    def check(rng: np.random.Generator) -> None:
        nonlocal wide_solved
        nx, ny, nz = 14, 14, 5
        n = nx * ny * nz
        idx = np.arange(n)
        ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
        cx = (nx - 1) / 2.0 + float(rng.uniform(-0.8, 0.8))
        cy = (ny - 1) / 2.0 + float(rng.uniform(-0.8, 0.8))
        dist2 = ((ix - cx) / 2.6) ** 2 + ((iy - cy) / 2.6) ** 2
        core = np.exp(-0.5 * dist2) * (1.2 + 0.15 * (nz - 1 - iz))
        density = rng.uniform(2.5, 2.9, size=n)
        cu = rng.lognormal(-0.4, 0.35, size=n) * core
        model = Blocks(
            (nx, ny, nz),
            columns={"domain": np.ones(n, dtype=np.int32), "density": density, "cu": cu},
        )
        graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
        rfs = np.linspace(0.3, 1.0, 10)
        shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs)
        upit = shells.shells[-1]
        assert upit.mask.any()

        val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
        num_phases = int(rng.integers(2, 5))

        # Verify evaluate_pit_reserves directly against the ultimate pit mask.
        upit_phase = np.where(upit.mask, 0, -1).astype(np.int32)
        up_by_phase, up_by_bench, up_by_panel = mp.evaluate_pit_reserves(
            model, econ, upit_phase, revenue_factor=1.0
        )
        for tbl in (up_by_phase, up_by_bench, up_by_panel):
            assert float(tbl["rock_tonnes"].sum()) == pytest.approx(upit.total_tonnes, rel=1e-9)
            assert float(tbl["ore_tonnes"].sum()) == pytest.approx(upit.ore_tonnes, rel=1e-9)
            assert float(tbl["waste_tonnes"].sum()) == pytest.approx(upit.waste_tonnes, rel=1e-9)
            assert float(tbl["value"].sum()) == pytest.approx(upit.total_value, rel=1e-9)
            assert float(tbl["contained_metal"].sum()) == pytest.approx(
                float(val.contained_metal[upit.mask].sum()), rel=1e-9
            )
            assert float(tbl["recovered_metal"].sum()) == pytest.approx(
                float(val.recovered_metal[upit.mask].sum()), rel=1e-9
            )

        # Case A: unit block width (no deferral loss) -> exact union == upit.mask.
        # Case B: multi-block pushback width -> subset of upit.mask with exact width_loss_tonnes.
        configs = [
            (10.0, 10.0, False, True),
            (20.0, 20.0, bool(rng.integers(0, 2)), False),
        ]
        for w_min, w_pb, split_comp, expect_exact_union in configs:
            rules = mp.PushbackRules(
                num_phases=num_phases,
                min_mining_width_m=w_min,
                min_pushback_width_m=w_pb,
                split_components=split_comp,
            )
            res = mp.select_pushbacks(model, graph, econ, rules, shells=shells, revenue_factor=1.0)
            if not expect_exact_union:
                wide_solved += 1
            assert res.num_phases >= 1

            pob = res.phase_of_block
            mined = pob >= 0
            assert np.all(mined <= upit.mask), "pushback block outside ultimate pit"

            # Disjointness, exact union, and cumulative precedence closure.
            union = np.zeros(n, dtype=bool)
            prev_cum = np.zeros(n, dtype=bool)
            for k in range(res.num_phases):
                pm = res.phase_mask(k)
                cum = res.phase_mask(k, cumulative=True)
                np.testing.assert_array_equal(pm, pob == k)
                assert not np.any(union & pm), f"phase {k} overlaps an earlier phase"
                union |= pm
                assert graph.is_closed(cum), f"cumulative phase 0..={k} is not precedence-closed"
                assert np.all(prev_cum <= cum)
                np.testing.assert_array_equal(cum, union)
                prev_cum = cum
            np.testing.assert_array_equal(union, mined)

            if expect_exact_union:
                np.testing.assert_array_equal(union, upit.mask)
                assert res.width_loss_tonnes == pytest.approx(0.0, abs=1e-9)

            assert float(res.by_phase["rock_tonnes"].sum()) + res.width_loss_tonnes == pytest.approx(
                upit.total_tonnes, rel=1e-9
            )

            # evaluate_pit_reserves agrees with PushbackResult tables and block valuation.
            bp, bb, bpan = mp.evaluate_pit_reserves(model, econ, pob, revenue_factor=1.0)
            direct = {
                "rock_tonnes": float(val.tonnes[mined].sum()),
                "ore_tonnes": float(val.ore_tonnes[mined].sum()),
                "waste_tonnes": float((val.tonnes - val.ore_tonnes)[mined].sum()),
                "contained_metal": float(val.contained_metal[mined].sum()),
                "recovered_metal": float(val.recovered_metal[mined].sum()),
                "value": float(val.value[mined].sum()),
            }
            for tbl in (res.by_phase, res.by_bench, res.by_panel, bp, bb, bpan):
                for col in totals:
                    assert float(tbl[col].sum()) == pytest.approx(direct[col], rel=1e-9, abs=1e-6)
                assert int(tbl["blocks"].sum()) == int(mined.sum())

    run_property(check, trials=12, seed=20261234)
    assert wide_solved == 12


# ---------------------------------------------------------------------------
# 4. Pit Risk, Probability Shells & Risk Frontier Coherence
# ---------------------------------------------------------------------------


def test_pit_risk_shells_and_frontier_invariants() -> None:
    """Verify mining-probability arc monotonicity, nested closed probability shells,
    and pit risk frontier monotonicity, Lagrangian gap upper bound, and Pareto optimality
    against exhaustive closure enumeration.
    """
    nx, nz = 8, 3
    n = nx * nz
    base_model = Blocks(
        (nx, 1, nz), columns={"domain": np.ones(n, dtype=np.int32), "density": np.full(n, 2.5)}
    )
    graph = mp.build_slope_precedence(base_model, mp.SlopeSectorTable([row(1, 0.0, 45.0)]), max_bench_span=3)
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.0),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="au",
                price=30.0,
                recovery=0.9,
                mining_cost_per_t=2.0,
                processing_cost_per_t=16.0,
            ),
        ]
    )
    closures = _all_closures(graph)
    ix = np.arange(n) % nx
    iz = np.arange(n) // nx
    shallow = (ix >= 1) & (ix <= 2) & (iz >= nz - 1)
    deep = (ix >= 4) & (ix <= 6) & (iz <= 1)
    arcs_u = graph.arcs[:, 0]
    arcs_v = graph.arcs[:, 1]
    multi_point_frontiers = 0

    def check(rng: np.random.Generator) -> None:
        nonlocal multi_point_frontiers
        s = int(rng.integers(6, 11))
        probs = rng.dirichlet(np.ones(s))

        au = 0.25 * rng.uniform(size=(n, s))
        au[shallow] = float(rng.uniform(1.05, 1.35)) * rng.uniform(0.95, 1.05, size=(int(shallow.sum()), s))
        deep_factor = rng.uniform(0.15, 2.1, size=s)
        au[deep] = (
            float(rng.uniform(2.2, 3.0)) * deep_factor * rng.uniform(0.9, 1.1, size=(int(deep.sum()), s))
        )

        # 1. Realisation pits & mining probability arc monotonicity.
        risk = mp.solve_realisation_pits(base_model, graph, econ, grades={"au": au}, probabilities=probs)
        p_mine = risk.mining_probability
        assert np.all((p_mine >= -1e-12) & (p_mine <= 1.0 + 1e-12))
        masks = np.array([pit.mask for pit in risk.pits], dtype=np.float64)
        np.testing.assert_allclose(p_mine, probs @ masks, rtol=1e-12, atol=1e-12)
        assert np.all(p_mine[arcs_u] <= p_mine[arcs_v] + 1e-12)

        # 2. Probability shells P_q: precedence-closed and nested (q1 <= q2 => P_{q2} subseteq P_{q1}).
        qs = np.unique(np.concatenate([np.sort(rng.uniform(0.05, 0.95, size=4)), [1.0]]))
        pshells = risk.probability_shells(qs)
        for j, sh in enumerate(pshells):
            assert graph.is_closed(sh)
            np.testing.assert_array_equal(sh, p_mine >= qs[j] - 1e-9)
            if j > 0:
                assert not np.any(sh & ~pshells[j - 1])

        # 3. Pit risk frontier verified against brute-force enumeration of all closures.
        block_values = np.column_stack(
            [mp.evaluate_economics(base_model, econ, grades={"au": au[:, k]}).value for k in range(s)]
        )
        per_real = closures.astype(np.float64) @ block_values
        ev_all = per_real @ probs
        ev_pit = mp.solve_ultimate_pit(base_model, graph, econ, grades={"au": au}, probabilities=probs)

        targets: list[float | None] = [None]
        if ev_pit.total_value > 1.0:
            targets.append(float(rng.uniform(0.25, 0.75)) * ev_pit.total_value)

        for target in targets:
            front = mp.pit_risk_frontier(
                base_model, graph, econ, grades={"au": au}, probabilities=probs, target=target
            )
            tbl = front.to_table()
            ev = np.asarray(tbl["expected_value"])
            sd = np.asarray(tbl["semi_deviation"])
            kappa = np.asarray(tbl["risk_aversion"])
            gap = np.asarray(tbl["lagrangian_gap"])
            tol = 1e-7 * max(1.0, float(abs(ev[0])))

            if len(front) >= 2:
                multi_point_frontiers += 1
                assert np.all(np.diff(ev) < 0.0)
                assert np.all(np.diff(sd) < 0.0)
                assert np.all(np.diff(kappa) > 0.0)
            assert kappa[0] == 0.0
            assert gap[0] == pytest.approx(0.0, abs=tol)
            assert np.all(gap >= -tol)

            sd_all = _semi_deviation(per_real, probs, target)
            for k, pit in enumerate(front.pits):
                assert graph.is_closed(pit.mask)
                (at,) = np.flatnonzero((closures == pit.mask).all(axis=1))
                assert ev[k] == pytest.approx(float(ev_all[at]), abs=tol)
                assert sd[k] == pytest.approx(float(sd_all[at]), abs=tol)

                # Exact Lagrangian gap upper bound over all feasible closures with SD <= sd[k].
                feasible_ev = ev_all[sd_all <= sd_all[at] + tol]
                assert float(feasible_ev.max()) <= float(ev_all[at]) + float(gap[k]) + tol

                # Zero-gap points are strictly Pareto-undominated over all closures.
                if gap[k] <= tol:
                    dominated = np.any(
                        (ev_all >= ev_all[at] - tol)
                        & (sd_all <= sd_all[at] + tol)
                        & ((ev_all > ev_all[at] + tol) | (sd_all < sd_all[at] - tol))
                    )
                    assert not dominated, f"zero-gap frontier point {k} is Pareto-dominated"

    run_property(check, trials=16, seed=20261235)
    assert multi_point_frontiers >= 10, "expected multi-point risk frontiers across randomized cases"


# ---------------------------------------------------------------------------
# 5. Stope Optimality, Non-Overlap, Dilution & CVaR Coherence
# ---------------------------------------------------------------------------


def test_stope_optimality_dilution_and_cvar_coherence() -> None:
    """Verify MWIS optimality & conflict non-overlap, dilution conservation, CVaR coherence &
    alpha monotonicity, coupled vs Benders exact parity, and `stope_risk_profile` aggregation.
    """
    exact = mp.MipSettings(rel_gap=0.0, abs_gap=0.0)

    # Part A: Brute-force MWIS optimality and pairwise non-conflict on random pools.
    nu_a, nv_a, nw_a = 10, 2, 6
    n_a = nw_a * nu_a * (nv_a * 4)
    model_a = Blocks(
        (nw_a, nu_a, nv_a * 4),
        size=(1.0, 2.0, 5.0),
        columns={
            "density": np.full(n_a, 2.7),
            "au": np.full(n_a, 2.5),
            "domain": np.ones(n_a, dtype=np.int32),
        },
    )
    fw_a = mp.StopeFramework.planar(
        model_a,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=2.0,
        level_interval_m=20.0,
        cell_m=1.0,
        u_count=nu_a,
        v_count=nv_a,
        w_count=nw_a,
    )
    rules_a = mp.StopeRules(
        length_m=(2.0, 20.0),
        true_width_m=(1.0, 6.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=0.0,
        grade_attr="au",
    )
    econ_a = _au_econ()

    def check_mwis(rng: np.random.Generator) -> None:
        m = int(rng.integers(8, 13))
        cands = []
        values: list[float] = []
        for i in range(m):
            lvl = int(rng.integers(0, nv_a))
            u0 = int(rng.integers(0, nu_a - 2))
            u1 = u0 + int(rng.integers(1, min(4, nu_a - u0) + 1))
            f = float(rng.integers(0, 4))
            val = float(rng.choice([0.0, 1.0, 2.5, 4.0, 7.0]))
            cands.append(_stope_candidate_dict(i, lvl, u0, u1, [(f, f + 2.0)] * (u1 - u0), val))
            values.append(val)

        pool = _pool_from_dicts(cands)
        mode = "pillar" if rng.random() < 0.5 else "fill"
        pillars = mp.PillarRules(mode=mode, rib_pillar_m=3.0, sill_pillar_m=3.0)
        graph = mp.build_pillar_conflicts(fw_a, rules_a, pool, pillars)
        sel = mp.select_stopes(fw_a, rules_a, pool, graph, econ_a, model_a, mip=exact)
        assert sel.report.status == "optimal"

        chosen = set(sel.selected_ids.tolist())
        for u, v in graph.edges.tolist():
            assert not (u in chosen and v in chosen), f"conflicting pair ({u}, {v}) both selected"
        want = _brute_force_mwis(m, graph.edges, values)
        got = sum(values[i] for i in chosen)
        assert got == pytest.approx(want, abs=1e-9)
        assert sel.report.incumbent == pytest.approx(want, abs=1e-9)

    run_property(check_mwis, trials=24, seed=20261236)

    # Part B: Dilution conservation across generated candidates and selected reserve tables.
    econ_b = _au_econ(mining=25.0, processing=25.0, price=60.0)

    def check_dilution(rng: np.random.Generator) -> None:
        count = (10, 8, 12)
        size = (2.0, 4.0, 2.0)
        n = int(np.prod(count))
        b = np.arange(n)
        ix = b % count[0]
        iz = b // (count[0] * count[1])
        x = (ix + 0.5) * size[0]
        z = (iz + 0.5) * size[2]
        dip = float(rng.uniform(70.0, 90.0))
        w_center = 10.0 - z / math.tan(math.radians(dip)) if dip < 90.0 else 10.0
        in_vein = np.abs(x - w_center) <= 2.5
        density = rng.uniform(2.5, 3.0, size=n)
        au = np.where(in_vein, rng.uniform(2.2, 4.5, size=n), rng.uniform(0.05, 0.4, size=n))
        model = Blocks(count, size=size, columns={"density": density, "au": au})

        fw = mp.StopeFramework.planar(
            model,
            origin=(10.0, 0.0, 2.0),
            strike_deg=0.0,
            dip_deg=dip,
            section_spacing_m=4.0,
            level_interval_m=10.0,
            cell_m=1.0,
            u_count=6,
            v_count=2,
            w_count=10,
        )
        skins = tuple(float(x) for x in rng.uniform(0.0, 1.25, size=4))
        rules = mp.StopeRules(
            length_m=(8.0, 16.0),
            true_width_m=(2.0, 6.0),
            skins_m=skins,
            cutoff_grade=1.0,
            grade_attr="au",
        )
        pool = mp.generate_stope_candidates(fw, rules, econ_b, model)
        assert len(pool.viable_candidates) > 0
        for c in pool.candidates:
            assert c.designed_tonnes >= 0.0 and c.skin_tonnes >= 0.0 and c.diluted_tonnes >= 0.0
            assert c.diluted_tonnes == pytest.approx(c.designed_tonnes + c.skin_tonnes, rel=1e-11, abs=1e-9)
            assert c.diluted_metal == pytest.approx(c.designed_metal + c.skin_metal, rel=1e-11, abs=1e-9)
            if c.designed_tonnes > 0.0:
                dilution_pct = 100.0 * c.skin_tonnes / c.designed_tonnes
                assert dilution_pct >= 0.0

        pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=2.0)
        graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
        sel = mp.select_stopes(fw, rules, pool, graph, econ_b, model, mip=exact)
        assert len(sel.selected_ids) > 0
        st = sel.by_stope
        np.testing.assert_allclose(
            st["diluted_tonnes"], st["designed_tonnes"] + st["skin_tonnes"], rtol=1e-10, atol=1e-9
        )
        np.testing.assert_allclose(
            st["diluted_metal"], st["designed_metal"] + st["skin_metal"], rtol=1e-10, atol=1e-9
        )
        assert np.all(st["skin_tonnes"] >= -1e-12)
        pos = st["designed_tonnes"] > 0.0
        assert np.all(100.0 * st["skin_tonnes"][pos] / st["designed_tonnes"][pos] >= -1e-12)

    run_property(check_dilution, trials=10, seed=20261237)

    # Part C: CVaR coherence, alpha monotonicity, coupled vs Benders parity, and stope_risk_profile.
    nu_c, nv_c, nw_c = 6, 2, 4
    count_c = (nw_c, nu_c, nv_c * 2)
    size_c = (1.0, 4.0, 5.0)
    n_c = int(np.prod(count_c))
    econ_c = _au_econ(mining=25.0, processing=25.0, price=60.0)
    pillars_c = mp.PillarRules(mode="pillar", rib_pillar_m=2.0, sill_pillar_m=2.0)
    level_costs = {0: 4_000.0, 1: 4_000.0}
    rules_c = mp.StopeRules(
        length_m=(4.0, 8.0),
        true_width_m=(2.0, 4.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=1.2,
        grade_attr="au",
        stope_development_cost=1_500.0,
    )
    base_c = Blocks(count_c, size=size_c, columns={"density": np.full(n_c, 2.7), "au": np.full(n_c, 2.0)})
    fw_c = mp.StopeFramework.planar(
        base_c,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=4.0,
        level_interval_m=10.0,
        cell_m=1.0,
        u_count=nu_c,
        v_count=nv_c,
        w_count=nw_c,
    )

    def check_cvar_and_profile(rng: np.random.Generator) -> None:
        s = int(rng.integers(6, 10))
        density = rng.uniform(2.5, 2.9, size=n_c)
        # Level 0 is steady moderate ore; level 1 is higher-mean, high-variance ore.
        b = np.arange(n_c)
        iz = b // (nw_c * nu_c)
        is_lvl1 = iz >= 2
        lvl0_fac = rng.uniform(0.8, 1.2, size=s)
        lvl1_fac = rng.uniform(0.15, 2.3, size=s)
        au_sims = np.empty((n_c, s), dtype=np.float64)
        au_sims[~is_lvl1] = rng.uniform(1.6, 2.4, size=(int((~is_lvl1).sum()), 1)) * lvl0_fac
        au_sims[is_lvl1] = rng.uniform(2.0, 3.2, size=(int(is_lvl1.sum()), 1)) * lvl1_fac

        model = Blocks(count_c, size=size_c, columns={"density": density, "au": au_sims.mean(axis=1)})
        pool = mp.generate_stope_candidates(fw_c, rules_c, econ_c, model)
        assert len(pool.viable_candidates) >= 2
        graph = mp.build_pillar_conflicts(fw_c, rules_c, pool, pillars_c)
        real = {"au": au_sims}

        # Pure CVaR optimization across ascending alpha: cvar(alpha) <= ev and non-decreasing in alpha.
        alphas = (0.15, 0.4, 0.75, 1.0)
        cvars = []
        for alpha in alphas:
            res = mp.select_stopes_cvar(
                fw_c,
                rules_c,
                pool,
                graph,
                econ_c,
                model,
                real,
                lambda_ev=0.0,
                alpha=alpha,
                level_opening_costs=level_costs,
                mip=exact,
            )
            assert res.report.status == "optimal"
            assert res.cvar is not None
            tol = 1e-6 * max(1.0, abs(res.expected_value))
            assert res.cvar <= res.expected_value + tol
            assert res.cvar == pytest.approx(_ru_cvar(res.scenario_values, alpha), rel=1e-9, abs=1e-6)
            cvars.append(res.cvar)
            if alpha == 1.0:
                assert res.cvar == pytest.approx(res.expected_value, rel=1e-9, abs=1e-6)
        for j in range(len(cvars) - 1):
            tol = 1e-6 * max(1.0, abs(cvars[j + 1]))
            assert cvars[j] <= cvars[j + 1] + tol

        # Coupled vs Benders exact parity across recourse modes and lambda_ev.
        recourse = str(rng.choice(["always_mill", "cutoff_waste", "best_destination"]))
        lam = float(rng.choice([0.0, 0.35, 0.65]))
        alpha = float(rng.choice([0.2, 0.35]))
        coupled = mp.select_stopes_cvar(
            fw_c,
            rules_c,
            pool,
            graph,
            econ_c,
            model,
            real,
            lambda_ev=lam,
            alpha=alpha,
            level_opening_costs=level_costs,
            mip=exact,
            method="coupled",
            recourse=recourse,
        )
        benders = mp.select_stopes_cvar(
            fw_c,
            rules_c,
            pool,
            graph,
            econ_c,
            model,
            real,
            lambda_ev=lam,
            alpha=alpha,
            level_opening_costs=level_costs,
            mip=exact,
            method="benders",
            recourse=recourse,
        )
        assert coupled.report.status == "optimal" and benders.report.status == "optimal"
        assert coupled.report.incumbent == pytest.approx(benders.report.incumbent, rel=1e-8, abs=1e-5)
        for sol in (coupled, benders):
            assert sol.cvar is not None
            assert sol.cvar <= sol.expected_value + 1e-6 * max(1.0, abs(sol.expected_value))

        # stope_risk_profile: stopes sum to levels and levels sum to layout in every realisation.
        if len(coupled.selected_ids) > 0:
            prof = mp.stope_risk_profile(coupled, econ_c, model, real, recourse=recourse)
            whole = prof.by_realisation
            by_level = prof.level_by_realisation
            by_stope = prof.stope_by_realisation
            lv_ids = prof.level_summary["level"]
            n_levels = len(lv_ids)
            n_stopes = len(coupled.selected_ids)
            stope_levels = prof.stope_summary["level"]
            opening_paid = coupled.by_level["opening_cost"]

            for col in ("diluted_tonnes", "diluted_metal", "milled_tonnes", "milled_metal", "value"):
                lv_mat = by_level[col].reshape(n_levels, s)
                np.testing.assert_allclose(lv_mat.sum(axis=0), whole[col], rtol=1e-9, atol=1e-6)
                st_mat = by_stope[col].reshape(n_stopes, s)
                for row_i, lv_id in enumerate(lv_ids):
                    st_sum = st_mat[stope_levels == lv_id].sum(axis=0)
                    if col == "value":
                        st_sum = st_sum - opening_paid[row_i]
                    np.testing.assert_allclose(st_sum, lv_mat[row_i], rtol=1e-9, atol=1e-6)
            np.testing.assert_allclose(whole["value"], coupled.scenario_values, rtol=1e-9, atol=1e-6)

    run_property(check_cvar_and_profile, trials=10, seed=20261238)


# ---------------------------------------------------------------------------
# 6. Slope Stability Physical Monotonicity & Undrained Clay MC
# ---------------------------------------------------------------------------


def test_slope_monotonicity_and_undrained_clay_mc() -> None:
    """Verify strength monotonicity, pore-pressure monotonicity, and undrained clay
    (phi == 0, phi_sd == 0) Monte Carlo stability with zero unsolved trials.
    """
    facing = np.array([[0.0, 35.0], [30.0, 35.0], [50.0, 25.0], [70.0, 25.0]])
    circle = (38.0, 52.0, 26.0)
    search_checked = 0

    def check_monotonicity(rng: np.random.Generator) -> None:
        nonlocal search_checked
        gamma = float(rng.uniform(18.0, 25.0))
        c1, c2 = sorted(float(x) for x in rng.uniform(2.0, 35.0, size=2))
        phi1, phi2 = sorted(float(x) for x in rng.uniform(14.0, 40.0, size=2))
        ru1, ru2 = sorted(float(x) for x in rng.uniform(0.0, 0.35, size=2))

        weak_dry = mp.DomainStrength.mohr_coulomb(
            1, unit_weight_kn_m3=gamma, cohesion_kpa=c1, friction_deg=phi1, ru=ru1
        )
        strong_dry = mp.DomainStrength.mohr_coulomb(
            1, unit_weight_kn_m3=gamma, cohesion_kpa=c2, friction_deg=phi2, ru=ru1
        )
        strong_wet = mp.DomainStrength.mohr_coulomb(
            1, unit_weight_kn_m3=gamma, cohesion_kpa=c2, friction_deg=phi2, ru=ru2
        )

        # Fixed-circle GLE monotonicity (strength and pore pressure).
        gle_params = mp.SlopeCheckParams(n_slices=30)
        r_wd = mp.solve_gle_surface(facing, [weak_dry], circle=circle, params=gle_params)
        r_sd = mp.solve_gle_surface(facing, [strong_dry], circle=circle, params=gle_params)
        r_sw = mp.solve_gle_surface(facing, [strong_wet], circle=circle, params=gle_params)

        for attr in (
            "fos_morgenstern_price",
            "fos_spencer",
            "fos_bishop",
            "fos_janbu_uncorrected",
            "fos_janbu_corrected",
        ):
            v_wd, v_sd, v_sw = getattr(r_wd, attr), getattr(r_sd, attr), getattr(r_sw, attr)
            assert v_wd is not None and v_sd is not None and v_sw is not None
            assert v_wd <= v_sd + 1e-4, f"{attr} violated strength monotonicity: {v_wd} > {v_sd}"
            assert v_sd >= v_sw - 1e-4, f"{attr} violated ru monotonicity: {v_sd} < {v_sw}"

        # Critical-surface search monotonicity on a subset of trials.
        if search_checked < 6:
            search_checked += 1
            sp = mp.SlopeCheckParams(n_slices=25, search_counts=(6, 6, 4), non_circular=False)
            s_wd = mp.check_section_2d(facing, [weak_dry], bottom_y=20.0, params=sp)
            s_sd = mp.check_section_2d(facing, [strong_dry], bottom_y=20.0, params=sp)
            s_sw = mp.check_section_2d(facing, [strong_wet], bottom_y=20.0, params=sp)
            assert s_wd.fos_morgenstern_price <= s_sd.fos_morgenstern_price + 1e-3
            assert s_sd.fos_morgenstern_price >= s_sw.fos_morgenstern_price - 1e-3

    run_property(check_monotonicity, trials=16, seed=20261239)

    def check_undrained_clay_mc(rng: np.random.Generator) -> None:
        gamma = float(rng.uniform(17.0, 21.0))
        cu_mean = float(rng.uniform(25.0, 55.0))
        cu_sd = float(rng.uniform(3.0, 10.0))
        c_dist = "normal" if rng.random() < 0.5 else "lognormal"

        clay = mp.DomainStrength.mohr_coulomb(
            1, unit_weight_kn_m3=gamma, cohesion_kpa=cu_mean, friction_deg=0.0
        )
        unc = mp.StrengthUncertainty(
            1,
            cohesion_mean=cu_mean,
            cohesion_sd=cu_sd,
            friction_mean_deg=0.0,
            friction_sd_deg=0.0,
            cohesion_dist=c_dist,
        )
        params = mp.SlopeCheckParams(
            n_slices=30,
            search_counts=(6, 6, 4),
            non_circular=False,
            mc_n0=100,
            mc_n_max=100,
            seed=int(rng.integers(1, 10_000)),
        )
        res = mp.check_section_2d(facing, [clay], bottom_y=15.0, params=params, uncertainty=[unc])
        assert math.isfinite(res.fos_morgenstern_price) and res.fos_morgenstern_price > 0.0
        assert res.rejected_counts.get("mc_unsolved", 0) == 0
        assert res.mc_samples == 100
        assert res.pof is not None and math.isfinite(res.pof) and 0.0 <= res.pof <= 1.0

    run_property(check_undrained_clay_mc, trials=8, seed=20261240)


# ---------------------------------------------------------------------------
# 7. __minetypes__ Protocol & Serialization Round-Trip Invariants
# ---------------------------------------------------------------------------


def test_minetypes_protocol_and_roundtrip_invariants() -> None:
    """Verify `__minetypes__()` protocol dicts (read-only arrays, shapes, offsets, kinds)
    and JSON + pickle round-trip equality across core, pit, stope, design, and slope objects.
    """
    rng = np.random.default_rng(20261241)

    # --- Core & Pit ---
    nx, ny, nz = 12, 12, 4
    n = nx * ny * nz
    idx = np.arange(n)
    ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
    dist2 = ((ix - 5.5) / 2.2) ** 2 + ((iy - 5.5) / 2.2) ** 2
    cu = (0.3 + 2.5 * np.exp(-0.5 * dist2)) * (1.0 + 0.1 * (nz - 1 - iz))
    cu_sims = np.column_stack([cu * f for f in (0.6, 0.9, 1.1, 1.4)])
    density = np.full(n, 2.7)
    domain = np.ones(n, dtype=np.int32)
    model = Blocks((nx, ny, nz), columns={"domain": domain, "density": density, "cu": cu})

    econ = _cu_econ()
    slope_row = row(1, 0.0, 45.0, face=70.0, height=10.0)
    slopes = mp.SlopeSectorTable([slope_row])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)

    val = mp.evaluate_economics(model, econ)
    pit = mp.solve_ultimate_pit(model, graph, econ)
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.4, 0.7, 1.0])
    real_pits = mp.solve_realisation_pits(model, graph, econ, grades={"cu": cu_sims})
    frontier = mp.pit_risk_frontier(
        model, graph, econ, grades={"cu": cu_sims}, risk_aversions=[0.1, 0.5, 2.0]
    )
    pb_rules = mp.PushbackRules(num_phases=2, min_mining_width_m=10.0, min_pushback_width_m=10.0)
    pushbacks = mp.select_pushbacks(model, graph, econ, pb_rules, shells=shells)

    mip_settings = mp.MipSettings(rel_gap=0.0, abs_gap=1e-9, threads=1, seed=7)
    lp_res = mp.solve_lp(
        np.array([2.0, 3.0]),
        np.array([[1.0, 1.0], [2.0, 1.0]]),
        np.array([-np.inf, -np.inf]),
        np.array([4.0, 5.0]),
        np.zeros(2),
        np.full(2, 10.0),
        sense="maximize",
    )
    mip_rep, _ = mp.solve_mip(
        np.array([2.0, 3.0]),
        np.array([[1.0, 1.0], [2.0, 1.0]]),
        np.array([-np.inf, -np.inf]),
        np.array([4.0, 5.0]),
        np.zeros(2),
        np.full(2, 10.0),
        np.array([True, True]),
        sense="maximize",
        mip=mip_settings,
    )

    # --- Stope & Underground Development ---
    scount = (6, 6, 4)
    ssize = (2.0, 4.0, 5.0)
    sn = int(np.prod(scount))
    sau = rng.uniform(2.5, 4.0, size=sn)
    sau_sims = np.column_stack([sau * f for f in (0.7, 1.0, 1.3)])
    smodel = Blocks(
        scount,
        size=ssize,
        columns={"density": np.full(sn, 2.7), "au": sau, "domain": np.ones(sn, dtype=np.int32)},
    )
    fw = mp.StopeFramework.planar(
        smodel,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=4.0,
        level_interval_m=10.0,
        cell_m=1.0,
        u_count=6,
        v_count=2,
        w_count=12,
    )
    srules = mp.StopeRules(
        length_m=(4.0, 12.0),
        true_width_m=(2.0, 6.0),
        skins_m=(0.5, 0.5, 0.0, 0.0),
        cutoff_grade=1.0,
        grade_attr="au",
    )
    econ_au = _au_econ()
    pool = mp.generate_stope_candidates(fw, srules, econ_au, smodel)
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=2.0)
    cgraph = mp.build_pillar_conflicts(fw, srules, pool, pillars)
    sel = mp.select_stopes(fw, srules, pool, cgraph, econ_au, smodel, mip=mip_settings)
    real_stopes = mp.solve_realisation_stopes(
        fw, srules, pillars, econ_au, smodel, {"au": sau_sims}, mip=mip_settings
    )
    dubins = mp.dubins_path_3d((0.0, 0.0, 0.0, 0.0), (80.0, 20.0, -15.0, 90.0))
    dev_rules = mp.DevelopmentRules(
        portal_pose=(-60.0, 12.0, 20.0, 90.0),
        stope_standoff_m=10.0,
        footwall_drive_offset_m=8.0,
    )
    dev_layout = mp.design_underground_development(fw, sel, dev_rules)

    # --- Pit & Dump Design ---
    dx = 10.0
    dnx, dny, dnz = 24, 24, 4
    _iz, diy, dix = np.meshgrid(np.arange(dnz), np.arange(dny), np.arange(dnx), indexing="ij")
    dcx, dcy = (dix + 0.5) * dx, (diy + 0.5) * dx
    dn = dnx * dny * dnz
    dmodel = Blocks(
        (dnx, dny, dnz),
        size=(dx, dx, dx),
        columns={"domain": np.ones(dn, dtype=np.int32), "density": np.full(dn, 2.7)},
    )
    dshell = ((dcx > 80.0) & (dcx < 160.0) & (dcy > 80.0) & (dcy < 160.0)).reshape(-1)
    dslopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, dx, 6.0, 4.0)])
    ramp_rule = mp.RampRule(exit_point=(120.0, 220.0, 40.0), exit_azimuth_deg=0.0, width_m=15.0)
    designed_pit = mp.design_pit(dmodel, dshell, dslopes, min_floor_width_m=30.0)
    square_toe = np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 60.0, 0.0], [0.0, 60.0, 0.0]])
    dump = mp.design_dump(square_toe, repose_angle_deg=37.0, lift_height_m=10.0)

    # --- Slope Stability ---
    mc_strength = mp.DomainStrength.mohr_coulomb(
        1, unit_weight_kn_m3=24.0, cohesion_kpa=40.0, friction_deg=32.0, ru=0.1
    )
    hb_strength = mp.DomainStrength.hoek_brown(
        2, unit_weight_kn_m3=26.0, sigma_ci_kpa=30_000.0, gsi=40.0, mi=10.0
    )
    bed_strength = mp.DomainStrength.bedding_anisotropic(
        3,
        unit_weight_kn_m3=23.0,
        dip_deg=30.0,
        dip_dir_deg=90.0,
        knots_delta_c_phi=[(0.0, 10.0, 22.0), (90.0, 50.0, 38.0)],
    )
    unc = mp.StrengthUncertainty(
        1, cohesion_mean=40.0, cohesion_sd=5.0, friction_mean_deg=32.0, friction_sd_deg=2.0, rho_c_phi=-0.2
    )
    acc = mp.SlopeAcceptance(scale="overall", fos_min=1.3, pof_max=0.05, source="design basis")
    sparams = mp.SlopeCheckParams(
        n_slices=25, search_counts=(5, 5, 4), non_circular=False, mc_n0=50, mc_n_max=50, seed=13
    )
    cuts = mp.cut_slope_sections(designed_pit, dslopes, section_spacing_m=100.0)
    sec_res = mp.check_section_2d(
        cuts[0].profile_xy, [mc_strength], params=sparams, uncertainty=[unc], acceptance=[acc]
    )
    pit_slopes = mp.check_pit_slopes(
        designed_pit, dmodel, dslopes, [mc_strength], params=sparams, acceptance=[acc]
    )

    # 1. Verify __minetypes__() protocol invariants on every Table, Mesh, and Polylines output.
    for tbl in (
        val.to_table(),
        pit.to_table(),
        shells.to_table(),
        real_pits.to_table(),
        frontier.to_table(),
        pushbacks.by_phase,
        sel.by_stope,
        dev_layout.segments,
        designed_pit.sector_osa(),
        sec_res.slice_table,
        pit_slopes.by_sector,
    ):
        _assert_protocol_table(tbl)

    for mesh in (
        sel.to_solids(part="diluted")[0],
        sel.to_solids(part="core")[0],
        dev_layout.to_tunnel_mesh(),
        designed_pit.to_surface(),
        dump.to_surface(),
    ):
        _assert_protocol_mesh(mesh)

    for lines in (dev_layout.to_polylines(), designed_pit.to_polylines()):
        _assert_protocol_polylines(lines)

    # 2. Verify JSON + pickle round-trip equality across all five subsystems.
    for obj in (
        # Core
        econ.destinations[0],
        econ.destinations[1],
        econ,
        slope_row,
        slopes,
        graph,
        mip_settings,
        lp_res,
        mip_rep,
        # Pit
        pit.record,
        pit,
        shells,
        real_pits,
        frontier,
        pb_rules,
        pushbacks,
        # Stope & underground
        fw,
        srules,
        pool.viable_candidates[0],
        pool,
        pillars,
        cgraph,
        sel,
        real_stopes,
        dubins,
        dev_rules,
        dev_layout,
        # Design
        ramp_rule,
        designed_pit.recipe,
        dump,
        # Slope
        mc_strength,
        hb_strength,
        bed_strength,
        unc,
        acc,
        sparams,
        cuts[0],
        sec_res,
        pit_slopes,
    ):
        _assert_roundtrip(obj)

    # DesignedPit JSON and pickle round-trip preserve exact JSON payload, recipe, and block fractions.
    dp_json = designed_pit.to_json()
    json.loads(dp_json)
    dp_from_json = mp.DesignedPit.from_json(dp_json)
    dp_from_pickle = pickle.loads(pickle.dumps(designed_pit))
    for back in (dp_from_json, dp_from_pickle):
        assert back.to_json() == dp_json
        assert back.recipe == designed_pit.recipe
        assert back.floor_elevation_m == designed_pit.floor_elevation_m
        assert back.n_benches == designed_pit.n_benches
        np.testing.assert_array_equal(back.block_fractions, designed_pit.block_fractions)
