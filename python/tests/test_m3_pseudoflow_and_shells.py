"""M3 acceptance checks from docs/design/M3-pseudoflow-pit-and-nested-shells.md section 5."""

import pickle
from collections import deque

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row


def brute_force_minimal_closure(graph: mp.PrecedenceGraph, weights: np.ndarray) -> np.ndarray:
    """Exhaustively enumerate all precedence-closed subsets of `graph`."""
    n = graph.n_nodes
    assert n <= 64
    eps = 1e-9 * max(1.0, float(np.max(np.abs(weights))) if n > 0 else 1.0)

    # Topological order where predecessors come before dependents.
    out_deg = np.array([len(graph.predecessors_of(u)) for u in range(n)], dtype=np.int32)
    queue = deque(u for u in range(n) if out_deg[u] == 0)
    topo = []
    while queue:
        u = queue.popleft()
        topo.append(u)
        for dep in graph.successors_of(u):
            d = int(dep)
            out_deg[d] -= 1
            if out_deg[d] == 0:
                queue.append(d)
    assert len(topo) == n

    masks = np.array([0], dtype=np.uint64)
    scores = np.array([0.0], dtype=np.float64)
    cards = np.array([0], dtype=np.int32)

    for u in topo:
        req = np.uint64(0)
        for p in graph.predecessors_of(u):
            req |= np.uint64(1) << np.uint64(p)
        idx = np.flatnonzero((masks & req) == req)
        bit = np.uint64(1) << np.uint64(u)
        masks = np.concatenate([masks, masks[idx] | bit])
        scores = np.concatenate([scores, scores[idx] + float(weights[u])])
        cards = np.concatenate([cards, cards[idx] + 1])

    max_score = float(np.max(scores))
    near_opt = np.flatnonzero(scores >= max_score - eps)
    best_idx = near_opt[int(np.argmin(cards[near_opt]))]
    best_mask = int(masks[best_idx])
    return np.array([(best_mask >> i) & 1 == 1 for i in range(n)], dtype=bool)


def dinic_minimal_closure(graph: mp.PrecedenceGraph, weights: np.ndarray) -> np.ndarray:
    """Independent Dinic max-flow oracle on Picard's s-t network."""
    n = graph.n_nodes
    eps = 1e-9 * max(1.0, float(np.max(np.abs(weights))) if n > 0 else 1.0)
    s, t = n, n + 1
    total_v = n + 2
    adj: list[list[list[float | int]]] = [[] for _ in range(total_v)]

    def add_edge(u: int, v: int, cap: float) -> None:
        adj[u].append([v, len(adj[v]), cap])
        adj[v].append([u, len(adj[u]) - 1, 0.0])

    inf = float(np.sum(np.abs(weights))) + 1.0
    for i, w in enumerate(weights):
        val = float(w)
        if val > eps:
            add_edge(s, i, val)
        elif val < -eps:
            add_edge(i, t, -val)
    for u, v in graph.arcs:
        add_edge(int(u), int(v), inf)

    while True:
        level = [-1] * total_v
        level[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for to, _rev, cap in adj[u]:
                if cap > eps and level[to] < 0:
                    level[to] = level[u] + 1
                    q.append(to)
        if level[t] < 0:
            break
        it = [0] * total_v

        def dfs(u: int, pushed: float, level: list[int] = level, it: list[int] = it) -> float:
            if u == t or pushed <= eps:
                return pushed
            while it[u] < len(adj[u]):
                edge = adj[u][it[u]]
                to, rev, cap = int(edge[0]), int(edge[1]), float(edge[2])
                if cap > eps and level[to] == level[u] + 1:
                    tr = dfs(to, min(pushed, cap))
                    if tr > eps:
                        edge[2] = cap - tr
                        adj[to][rev][2] = float(adj[to][rev][2]) + tr
                        return tr
                it[u] += 1
            return 0.0

        while dfs(s, inf) > eps:
            pass

    vis = [False] * total_v
    vis[s] = True
    stack = [s]
    while stack:
        u = stack.pop()
        for to, _rev, cap in adj[u]:
            if cap > eps and not vis[int(to)]:
                vis[int(to)] = True
                stack.append(int(to))
    return np.array(vis[:n], dtype=bool)


def multi_dest_economics() -> mp.EconomicModel:
    common = {"mining_cost_per_t": 2.5}
    metal = {"grade_attr": "cu", "price": 8500.0, "selling_cost": 500.0, "grade_scale": 0.01}
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", **common),
            mp.Destination("leach", recovery=0.55, processing_cost_per_t=4.0, **metal, **common),
            mp.Destination("mill", recovery=0.88, processing_cost_per_t=14.0, **metal, **common),
        ]
    )


def test_pseudoflow_matches_brute_force_3d_and_60_sections():
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    rng = np.random.default_rng(202603)

    # 4 x 4 x 3 synthetic 3D block model (48 blocks with 45 deg slope precedences).
    nx, ny, nz = 4, 4, 3
    n3 = nx * ny * nz
    model_3d = Blocks((nx, ny, nz), columns={"domain": np.ones(n3, np.int32), "density": np.full(n3, 2.7)})
    graph_3d = mp.build_slope_precedence(model_3d, slopes, max_bench_span=2)
    weights_3d = rng.normal(loc=-15.0, scale=45.0, size=n3)
    iz_3d = np.arange(n3) // (nx * ny)
    weights_3d[iz_3d == 0] += 55.0

    bf_3d = brute_force_minimal_closure(graph_3d, weights_3d)
    dinic_3d = dinic_minimal_closure(graph_3d, weights_3d)
    assert np.array_equal(bf_3d, dinic_3d)

    for rule in ("lowest_label", "highest_label", "race"):
        mask, val, rec = mp.pseudoflow_max_closure(graph_3d, weights_3d, rule=rule)
        assert graph_3d.is_closed(mask)
        assert np.array_equal(mask, bf_3d), rule
        assert np.array_equal(mask, dinic_3d), rule
        assert val == pytest.approx(float(weights_3d[bf_3d].sum()), rel=1e-12, abs=1e-12)
        assert rec.variant_used in ("lowest_label", "highest_label")

    # 60 seeded 2D cross-sections (5 x 1 x 3 = 15 blocks).
    sx, sy, sz = 5, 1, 3
    ns = sx * sy * sz
    sec_model = Blocks((sx, sy, sz), columns={"domain": np.ones(ns, np.int32), "density": np.full(ns, 2.7)})
    sec_graph = mp.build_slope_precedence(sec_model, slopes, max_bench_span=2)
    for section in range(60):
        w = np.round(rng.uniform(-80.0, 120.0, size=ns), 2)
        if section % 5 == 0:
            w[rng.choice(ns, size=3, replace=False)] = 0.0
        bf = brute_force_minimal_closure(sec_graph, w)
        dinic = dinic_minimal_closure(sec_graph, w)
        assert np.array_equal(bf, dinic), section
        for rule in ("lowest_label", "highest_label", "race"):
            mask, total, _ = mp.pseudoflow_max_closure(sec_graph, w, rule=rule)
            assert np.array_equal(mask, bf), (section, rule)
            assert total == pytest.approx(float(w[bf].sum()), rel=1e-12, abs=1e-12)


def test_strict_minimal_closure_and_scaled_threshold():
    # Block 0: high-value ore block (3.0e8), no predecessors.
    # Block 1: zero-value perimeter waste block (0.0), no predecessors.
    # Block 2: float-noise block (3.7e-9), depends on block 0.
    # Blocks 3 and 4: a neutral chain (100 -> -100), net value 0.0.
    graph = mp.PrecedenceGraph(5, [[2, 0], [3, 4]])
    weights = np.array([3.0e8, 0.0, 3.7e-9, 100.0, -100.0], dtype=np.float64)
    # Scaled threshold eps = 1e-9 * 3.0e8 = 0.3 excludes blocks 1, 2, 3, and 4.
    for rule in ("lowest_label", "highest_label", "race"):
        mask, total, _ = mp.pseudoflow_max_closure(graph, weights, rule=rule)
        assert np.array_equal(mask, np.array([True, False, False, False, False])), rule
        assert total == pytest.approx(3.0e8, rel=1e-15)


def test_warm_start_equals_cold_start_and_nests_monotonically():
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    econ = multi_dest_economics()
    rfs = np.linspace(0.3, 1.5, 15)
    rfs_dec = rfs[::-1].copy()
    rng = np.random.default_rng(202603)

    # 25 seeded 2D cross-sections (12 x 1 x 6).
    sx, sy, sz = 12, 1, 6
    ns = sx * sy * sz
    sec_base = Blocks((sx, sy, sz), columns={"domain": np.ones(ns, np.int32), "density": np.full(ns, 2.7)})
    sec_graph = mp.build_slope_precedence(sec_base, slopes, max_bench_span=3)
    for sec in range(25):
        cu = rng.lognormal(mean=-1.1, sigma=0.85, size=ns)
        sec_model = Blocks(
            (sx, sy, sz),
            columns={"domain": np.ones(ns, np.int32), "density": np.full(ns, 2.7), "cu": cu},
        )
        warm_inc = mp.solve_nested_shells(
            sec_model, sec_graph, econ, revenue_factors=rfs, warm_start=True, rule="lowest_label"
        )
        cold_inc = mp.solve_nested_shells(
            sec_model, sec_graph, econ, revenue_factors=rfs, warm_start=False, rule="lowest_label"
        )
        warm_dec = mp.solve_nested_shells(
            sec_model, sec_graph, econ, revenue_factors=rfs_dec, warm_start=True, rule="lowest_label"
        )
        for k in range(len(rfs)):
            assert np.array_equal(warm_inc.shells[k].mask, cold_inc.shells[k].mask), (sec, k)
            assert np.array_equal(warm_dec.shells[len(rfs) - 1 - k].mask, cold_inc.shells[k].mask), (sec, k)
            if k + 1 < len(rfs):
                assert np.all(warm_inc.shells[k].mask <= warm_inc.shells[k + 1].mask), (sec, k)

    # 20 x 20 x 10 3D multi-destination block model (waste, leach, mill).
    nx, ny, nz = 20, 20, 10
    n = nx * ny * nz
    density = rng.uniform(2.5, 2.9, size=n)
    iz = np.arange(n) // (nx * ny)
    cu = rng.lognormal(mean=-1.3, sigma=0.75, size=n) * (1.0 + 0.15 * (nz - 1 - iz))
    model = Blocks(
        (nx, ny, nz),
        columns={"domain": np.ones(n, np.int32), "density": density, "cu": cu},
    )
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)

    warm_3d = mp.solve_nested_shells(
        model, graph, econ, revenue_factors=rfs, warm_start=True, rule="highest_label"
    )
    cold_3d = mp.solve_nested_shells(
        model, graph, econ, revenue_factors=rfs, warm_start=False, rule="highest_label"
    )
    warm_dec_3d = mp.solve_nested_shells(
        model, graph, econ, revenue_factors=rfs_dec, warm_start=True, rule="highest_label"
    )
    cold_dec_3d = mp.solve_nested_shells(
        model, graph, econ, revenue_factors=rfs_dec, warm_start=False, rule="highest_label"
    )

    for k in range(len(rfs)):
        assert np.array_equal(warm_3d.shells[k].mask, cold_3d.shells[k].mask), k
        assert np.array_equal(warm_dec_3d.shells[k].mask, cold_dec_3d.shells[k].mask), k
        assert np.array_equal(warm_dec_3d.shells[len(rfs) - 1 - k].mask, cold_3d.shells[k].mask), k
        if k > 0:
            assert warm_3d.shells[k].record.warm_started
            assert not cold_3d.shells[k].record.warm_started
        if k + 1 < len(rfs):
            assert np.all(warm_3d.shells[k].mask <= warm_3d.shells[k + 1].mask), k

    warm_mergers = sum(s.record.mergers for s in warm_3d.shells)
    cold_mergers = sum(s.record.mergers for s in cold_3d.shells)
    assert warm_mergers < 0.5 * cold_mergers, (warm_mergers, cold_mergers)


def test_pit_and_shells_mass_metal_balance():
    nx, ny, nz = 16, 16, 8
    n = nx * ny * nz
    rng = np.random.default_rng(202603 + 7)
    density = rng.uniform(2.5, 2.9, size=n)
    cu = rng.lognormal(mean=-1.1, sigma=0.8, size=n)
    model = Blocks(
        (nx, ny, nz),
        columns={"domain": np.ones(n, np.int32), "density": density, "cu": cu},
    )
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
    econ = multi_dest_economics()

    rfs = np.linspace(0.4, 1.4, 11)
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True, rule="race")
    upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0, rule="race")

    # Check every shell against direct block evaluation at its revenue factor.
    for k, shell in enumerate(shells.shells):
        val = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[k]))
        assert graph.is_closed(shell.mask)
        assert shell.total_tonnes == pytest.approx(float(np.sum(val.tonnes[shell.mask])), rel=1e-12)
        assert shell.ore_tonnes + shell.waste_tonnes == pytest.approx(shell.total_tonnes, rel=1e-12)
        assert shell.total_value == pytest.approx(float(np.sum(val.value[shell.mask])), rel=1e-11)
        if shell.ore_tonnes > 0:
            assert shell.strip_ratio == pytest.approx(shell.waste_tonnes / shell.ore_tonnes, rel=1e-12)

    # Incremental shell slices (shell_of_block == k for k = 0..m-1) partition the largest shell.
    largest = shells.shells[-1]
    val_max = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[-1]))
    inc_tonnes = sum(float(np.sum(val_max.tonnes[shells.shell_of_block == k])) for k in range(len(rfs)))
    inc_ore = sum(float(np.sum(val_max.ore_tonnes[shells.shell_of_block == k])) for k in range(len(rfs)))
    inc_metal = sum(
        float(np.sum(val_max.contained_metal[shells.shell_of_block == k])) for k in range(len(rfs))
    )

    assert inc_tonnes == pytest.approx(largest.total_tonnes, rel=1e-12)
    assert inc_ore == pytest.approx(largest.ore_tonnes, rel=1e-12)
    assert inc_metal == pytest.approx(float(np.sum(val_max.contained_metal[largest.mask])), rel=1e-12)
    assert np.array_equal(shells.shell_of_block >= 0, largest.mask)

    # Check serialization, pickling, and table export.
    for obj in (upit.record, upit, shells):
        assert type(obj).from_json(obj.to_json()) == obj
        assert pickle.loads(pickle.dumps(obj)) == obj
    tbl = shells.to_table()
    assert len(tbl) == len(rfs)
    assert np.allclose(tbl["total_tonnes"], [s.total_tonnes for s in shells.shells], rtol=1e-12)
    assert len(upit.to_table()) == 1


def test_expected_value_pit_over_realisations():
    nx, ny, nz, s = 8, 8, 5, 6
    n = nx * ny * nz
    rng = np.random.default_rng(202612)
    density = rng.uniform(2.5, 2.9, size=(n, s))
    cu = rng.lognormal(mean=-1.2, sigma=0.9, size=(n, s))
    probs = rng.uniform(0.5, 1.5, s)
    probs /= probs.sum()
    model = Blocks((nx, ny, nz), columns={"domain": np.ones(n, np.int32), "density": np.full(n, 2.7)})
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
    econ = multi_dest_economics()
    rfs = np.linspace(0.6, 1.4, 5)

    # w_i(lambda) = sum_s p_s max_d f_d(a_{i,s}; lambda), one realisation at a time.
    def direct(rf):
        cols = [
            mp.evaluate_economics(model, econ, density[:, k], {"cu": cu[:, k]}, revenue_factor=rf)
            for k in range(s)
        ]
        return {
            f: sum(p * getattr(v, f) for p, v in zip(probs, cols))
            for f in ("value", "tonnes", "ore_tonnes", "contained_metal")
        }

    for rf in rfs:
        ev = mp.evaluate_economics(model, econ, density, {"cu": cu}, revenue_factor=rf, probabilities=probs)
        want = direct(rf)
        for f, w in want.items():
            np.testing.assert_allclose(getattr(ev, f), w, rtol=1e-12, atol=1e-12 * np.abs(w).max())

    # The EV pit is the closure of the EV weights; shells nest and grow with lambda.
    ev1 = mp.evaluate_economics(model, econ, density, {"cu": cu}, revenue_factor=1.0, probabilities=probs)
    pit = mp.solve_ultimate_pit(model, graph, econ, density, {"cu": cu}, probabilities=probs)
    assert np.array_equal(pit.mask, dinic_minimal_closure(graph, ev1.value))
    assert pit.total_value == pytest.approx(float(ev1.value[pit.mask].sum()), rel=1e-12)
    shells = mp.solve_nested_shells(
        model, graph, econ, density, {"cu": cu}, revenue_factors=rfs, probabilities=probs
    )
    for a, b in zip(shells.shells, shells.shells[1:]):
        assert not (a.mask & ~b.mask).any() and b.mask.sum() >= a.mask.sum()
    for k, shell in enumerate(shells.shells):
        val = direct(float(rfs[k]))
        assert graph.is_closed(shell.mask)
        assert shell.total_tonnes == pytest.approx(float(val["tonnes"][shell.mask].sum()), rel=1e-12)
        assert shell.total_value == pytest.approx(float(val["value"][shell.mask].sum()), rel=1e-11)

    # Equal weights by default; (N, S) is required, and probabilities must sum to 1.
    flat = mp.evaluate_economics(model, econ, density, {"cu": cu})
    np.testing.assert_allclose(flat.tonnes, density.mean(axis=1) * 1000.0, rtol=1e-12)
    for bad in (probs[:-1], probs * 2.0, np.r_[probs[:-1] + probs[-1] + 0.1, -0.1]):
        with pytest.raises(mp.InvalidInput):
            mp.evaluate_economics(model, econ, density, {"cu": cu}, probabilities=bad)
    with pytest.raises(mp.InvalidInput):
        mp.evaluate_economics(model, econ, density, {"cu": cu[:, :3]})
    with pytest.raises(mp.InvalidInput):
        mp.evaluate_economics(model, econ, probabilities=[1.0])
