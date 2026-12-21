"""Seeded randomized property tests covering historical bug fixes through the public Python API.

Each test exercises one historical fix across many deterministic trials driven by
`numpy.random.Generator` (zero external property-testing dependencies). Failures report
the exact `(seed, trial)` pair so any counterexample can be reproduced immediately.
"""

from __future__ import annotations

import json
import math
from collections import deque

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row


def run_property(check, *, trials: int = 64, seed: int = 20261221) -> None:
    """Run `check(rng)` across `trials` deterministic seeds and report `(seed, trial)` on failure."""
    for trial in range(trials):
        rng = np.random.default_rng(np.random.SeedSequence([seed, trial]))
        try:
            check(rng)
        except Exception as exc:
            raise AssertionError(f"property failed on seed={seed}, trial={trial}: {exc}") from exc


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_cu_econ() -> mp.EconomicModel:
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
            mp.Destination(
                "leach",
                kind="process",
                grade_attr="cu",
                price=8000.0,
                recovery=0.60,
                grade_scale=0.01,
                mining_cost_per_t=2.5,
                processing_cost_per_t=6.0,
            ),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="cu",
                price=8000.0,
                recovery=0.90,
                grade_scale=0.01,
                mining_cost_per_t=2.5,
                processing_cost_per_t=14.0,
            ),
        ]
    )


def _make_au_econ(
    *, mining: float = 10.0, processing: float = 10.0, price: float = 100.0
) -> mp.EconomicModel:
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
    """Exact maximum-weight independent set by branch-and-bound over small graphs."""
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


def _brute_force_minimal_closure(graph: mp.PrecedenceGraph, weights: np.ndarray) -> np.ndarray:
    """Exhaustively compute the unique minimal maximum closure of a small DAG."""
    n = graph.n_nodes
    assert n <= 20
    eps = 1e-9 * max(1.0, float(np.max(np.abs(weights))) if n > 0 else 1.0)

    out_deg = np.array([len(graph.predecessors_of(u)) for u in range(n)], dtype=np.int32)
    queue = deque(u for u in range(n) if out_deg[u] == 0)
    topo: list[int] = []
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


def _random_dag(rng: np.random.Generator, n: int, edge_prob: float) -> mp.PrecedenceGraph:
    arcs = []
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < edge_prob:
                arcs.append([u, v])
    arr = np.array(arcs, dtype=np.int64) if arcs else np.empty((0, 2), dtype=np.int64)
    return mp.PrecedenceGraph(n, arr)


def _check_strict_closed_2_manifold(mesh: mp.Mesh) -> tuple[int, int]:
    """Verify strict closed oriented 2-manifold topology and return `(n_components, euler)`."""
    coords = np.asarray(mesh.coords, dtype=np.float64)
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    n_verts = len(coords)
    assert n_verts > 0 and len(tri) > 0, "empty mesh"
    assert np.all(np.isfinite(coords)), "non-finite vertex coordinates"

    # Every triangle must have three distinct vertex indices.
    assert np.all((tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])), (
        "degenerate triangle"
    )

    # Directed half-edge uniqueness and opposite pairing.
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0)
    codes = directed[:, 0] * n_verts + directed[:, 1]
    rev = directed[:, 1] * n_verts + directed[:, 0]
    assert len(np.unique(codes)) == len(codes), "duplicate directed half-edge (non-manifold edge)"
    assert np.all(np.isin(rev, codes)), "unmatched boundary or flipped half-edge"

    # Every vertex must be referenced and have exactly one umbrella fan cycle.
    used = np.unique(tri)
    assert len(used) == n_verts, "unreferenced vertices present"
    fan: dict[int, dict[int, int]] = {}
    for a, b, c in tri.tolist():
        fan.setdefault(a, {})[b] = c
        fan.setdefault(b, {})[c] = a
        fan.setdefault(c, {})[a] = b
    for v, nxt in fan.items():
        start = next(iter(nxt))
        cur, steps = nxt[start], 1
        while cur != start and cur in nxt and steps <= len(nxt):
            cur, steps = nxt[cur], steps + 1
        assert cur == start and steps == len(nxt), f"pinched non-manifold vertex {v}"

    # Connected components via vertex adjacency and per-component Euler characteristic.
    seen = [False] * n_verts
    n_comp = 0
    total_euler = 0
    tri_by_v: dict[int, list[int]] = {}
    for ti, (a, b, c) in enumerate(tri.tolist()):
        tri_by_v.setdefault(a, []).append(ti)
        tri_by_v.setdefault(b, []).append(ti)
        tri_by_v.setdefault(c, []).append(ti)
    for v in range(n_verts):
        if seen[v]:
            continue
        n_comp += 1
        comp_verts: list[int] = []
        comp_tris: set[int] = set()
        stack = [v]
        seen[v] = True
        while stack:
            u = stack.pop()
            comp_verts.append(u)
            comp_tris.update(tri_by_v[u])
            for nb in fan[u]:
                if not seen[nb]:
                    seen[nb] = True
                    stack.append(nb)
        vc = len(comp_verts)
        fc = len(comp_tris)
        ec = 3 * fc // 2
        chi = vc - ec + fc
        assert chi <= 2 and (2 - chi) % 2 == 0, f"invalid closed oriented 2-manifold Euler char {chi}"
        total_euler += chi

    assert mesh.volume > 0.0, f"non-positive mesh volume {mesh.volume}"
    return n_comp, total_euler


# ---------------------------------------------------------------------------
# 1. Commit 7aa1fbe - per-block columns in expected values
# ---------------------------------------------------------------------------


def test_expected_value_per_block_columns_7aa1fbe() -> None:
    """Commit 7aa1fbe: fix(core): read per-block columns at their own block in expected values.

    When a 1D per-block density or grade column is passed alongside 2D (N, S) realisations,
    block i must read its own entry rather than block 0. Verifies `evaluate_economics`,
    `solve_ultimate_pit`, and `solve_nested_shells` against exact probability-weighted
    per-realisation expectations for both 1D density + 2D grades and 2D density + 1D grades.
    """
    econ = _make_cu_econ()
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])

    def check(rng: np.random.Generator) -> None:
        nx = int(rng.integers(3, 6))
        ny = int(rng.integers(3, 6))
        nz = int(rng.integers(3, 5))
        n = nx * ny * nz
        s = int(rng.integers(3, 6))

        probs = rng.dirichlet(np.ones(s))
        domain = np.ones(n, dtype=np.int32)
        size = tuple(float(x) for x in rng.uniform(5.0, 15.0, size=3))

        # Case A: 1D varying density (including block 0 set distinctly, often air) + 2D (N, S) grades.
        density_1d = rng.uniform(2.0, 3.4, size=n)
        density_1d[0] = 0.0 if rng.random() < 0.5 else float(rng.uniform(0.5, 1.2))
        if n > 2:
            air_idx = rng.choice(np.arange(1, n), size=int(rng.integers(0, max(1, n // 10))), replace=False)
            density_1d[air_idx] = 0.0
        cu_2d = rng.lognormal(-0.8, 0.9, size=(n, s))
        model_a = Blocks(
            (nx, ny, nz), size=size, columns={"density": density_1d, "cu": cu_2d[:, 0], "domain": domain}
        )

        each_a = [
            mp.evaluate_economics(model_a, econ, density=density_1d, grades={"cu": cu_2d[:, k]})
            for k in range(s)
        ]
        ev_a = mp.evaluate_economics(
            model_a, econ, density=density_1d, grades={"cu": cu_2d}, probabilities=probs
        )
        exp_val_a = sum(float(probs[k]) * each_a[k].value for k in range(s))
        exp_ton_a = sum(float(probs[k]) * each_a[k].tonnes for k in range(s))
        np.testing.assert_allclose(ev_a.value, exp_val_a, rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(ev_a.tonnes, exp_ton_a, rtol=1e-11, atol=1e-10)

        # Case B: 2D (N, S) density + 1D varying grade (block 0 distinctly varied).
        density_2d = rng.uniform(2.0, 3.4, size=(n, s))
        if rng.random() < 0.5:
            density_2d[0, :] = 0.0
        cu_1d = rng.lognormal(-0.8, 0.9, size=n)
        cu_1d[0] = 0.0 if rng.random() < 0.5 else float(rng.uniform(4.0, 6.0))
        model_b = Blocks(
            (nx, ny, nz), size=size, columns={"density": density_2d[:, 0], "cu": cu_1d, "domain": domain}
        )

        each_b = [
            mp.evaluate_economics(model_b, econ, density=density_2d[:, k], grades={"cu": cu_1d})
            for k in range(s)
        ]
        ev_b = mp.evaluate_economics(
            model_b, econ, density=density_2d, grades={"cu": cu_1d}, probabilities=probs
        )
        exp_val_b = sum(float(probs[k]) * each_b[k].value for k in range(s))
        exp_ton_b = sum(float(probs[k]) * each_b[k].tonnes for k in range(s))
        np.testing.assert_allclose(ev_b.value, exp_val_b, rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(ev_b.tonnes, exp_ton_b, rtol=1e-11, atol=1e-10)

        # Ultimate pit and nested shells on both mixed-dimension setups match solving on exact expected values.
        rfs = np.sort(rng.uniform(0.4, 1.6, size=4))
        rf_single = float(rfs[2])
        graph_a = mp.build_slope_precedence(model_a, slopes, max_bench_span=4, density=density_1d)
        pit_a = mp.solve_ultimate_pit(
            model_a,
            graph_a,
            econ,
            density=density_1d,
            grades={"cu": cu_2d},
            revenue_factor=rf_single,
            probabilities=probs,
        )
        exp_rf_a = sum(
            float(probs[k])
            * mp.evaluate_economics(
                model_a, econ, density=density_1d, grades={"cu": cu_2d[:, k]}, revenue_factor=rf_single
            ).value
            for k in range(s)
        )
        ref_mask_a, ref_val_a, _ = mp.pseudoflow_max_closure(graph_a, exp_rf_a)
        np.testing.assert_array_equal(pit_a.mask, ref_mask_a)
        assert pit_a.total_value == pytest.approx(ref_val_a, rel=1e-11, abs=1e-10)

        shells_a = mp.solve_nested_shells(
            model_a,
            graph_a,
            econ,
            density=density_1d,
            grades={"cu": cu_2d},
            revenue_factors=rfs,
            probabilities=probs,
        )
        for rf, sh in zip(rfs, shells_a.shells, strict=True):
            exp_rf = sum(
                float(probs[k])
                * mp.evaluate_economics(
                    model_a, econ, density=density_1d, grades={"cu": cu_2d[:, k]}, revenue_factor=float(rf)
                ).value
                for k in range(s)
            )
            rm, rv, _ = mp.pseudoflow_max_closure(graph_a, exp_rf)
            np.testing.assert_array_equal(sh.mask, rm)
            assert sh.total_value == pytest.approx(rv, rel=1e-11, abs=1e-10)

        graph_b = mp.build_slope_precedence(model_b, slopes, max_bench_span=4, density=None)
        pit_b = mp.solve_ultimate_pit(
            model_b,
            graph_b,
            econ,
            density=density_2d,
            grades={"cu": cu_1d},
            revenue_factor=rf_single,
            probabilities=probs,
        )
        exp_rf_b = sum(
            float(probs[k])
            * mp.evaluate_economics(
                model_b, econ, density=density_2d[:, k], grades={"cu": cu_1d}, revenue_factor=rf_single
            ).value
            for k in range(s)
        )
        ref_mask_b, ref_val_b, _ = mp.pseudoflow_max_closure(graph_b, exp_rf_b)
        np.testing.assert_array_equal(pit_b.mask, ref_mask_b)
        assert pit_b.total_value == pytest.approx(ref_val_b, rel=1e-11, abs=1e-10)

        shells_b = mp.solve_nested_shells(
            model_b,
            graph_b,
            econ,
            density=density_2d,
            grades={"cu": cu_1d},
            revenue_factors=rfs,
            probabilities=probs,
        )
        for rf, sh in zip(rfs, shells_b.shells, strict=True):
            exp_rf = sum(
                float(probs[k])
                * mp.evaluate_economics(
                    model_b, econ, density=density_2d[:, k], grades={"cu": cu_1d}, revenue_factor=float(rf)
                ).value
                for k in range(s)
            )
            rm, rv, _ = mp.pseudoflow_max_closure(graph_b, exp_rf)
            np.testing.assert_array_equal(sh.mask, rm)
            assert sh.total_value == pytest.approx(rv, rel=1e-11, abs=1e-10)

    run_property(check, trials=32, seed=20261221)


# ---------------------------------------------------------------------------
# 2. Commit 48bab6e - steep inter-ramp angles above 45 degrees
# ---------------------------------------------------------------------------


def test_steep_inter_ramp_angles_above_45_deg_48bab6e() -> None:
    """Commit 48bab6e: fix(pit): follow inter-ramp angles above 45 degrees on cubic blocks.

    Verifies across randomized steep angles in (45, 76] degrees on both cubic and rectangular
    blocks that: (a) the composed cone satisfies the exact table angle rather than capping at
    45 degrees, (b) closure volume is monotonically non-increasing in beta, and (c) passing a
    `max_bench_span` below `ceil(max(dx, dy) * tan(beta) / dz)` raises `InvalidInput`.
    """

    def check(rng: np.random.Generator) -> None:
        cubic = bool(rng.integers(0, 2))
        if cubic:
            d = float(rng.uniform(5.0, 20.0))
            dx = dy = dz = d
        else:
            dx = float(rng.uniform(6.0, 18.0))
            dy = float(rng.uniform(6.0, 18.0))
            dz = float(rng.uniform(6.0, 16.0))

        # Draw two distinct steep angles in (45, 76] with a clear gap.
        beta_lo = float(rng.uniform(47.0, 62.0))
        beta_hi = float(rng.uniform(beta_lo + 4.0, 76.0))

        need_lo = math.ceil(max(dx, dy) * math.tan(math.radians(beta_lo)) / dz - 1e-9)
        need_hi = math.ceil(max(dx, dy) * math.tan(math.radians(beta_hi)) / dz - 1e-9)
        span = max(8, need_hi + 2)

        nz = max(14, need_hi + 6)
        half_x = max(4, math.ceil((nz - 1) * dz / (dx * math.tan(math.radians(45.0))) + 1))
        half_y = max(4, math.ceil((nz - 1) * dz / (dy * math.tan(math.radians(45.0))) + 1))
        nx, ny = 2 * half_x + 1, 2 * half_y + 1
        n = nx * ny * nz

        model = Blocks(
            (nx, ny, nz),
            size=(dx, dy, dz),
            columns={"domain": np.ones(n, dtype=np.int32)},
        )
        seed_mask = np.zeros(n, dtype=bool)
        seed_mask[half_y * nx + half_x] = True

        cones = {}
        for beta in (45.0, beta_lo, beta_hi):
            need = math.ceil(max(dx, dy) * math.tan(math.radians(beta)) / dz - 1e-9)
            slopes = mp.SlopeSectorTable([row(1, 0.0, beta, face=85.0)])
            g = mp.build_slope_precedence(
                model, slopes, max_bench_span=max(span, need), density=None, seeds=seed_mask
            )
            cone = g.closure_of(seed_mask).reshape(nz, ny, nx)
            cones[beta] = cone

            iz, iy, ix = np.nonzero(cone)
            run = np.hypot((ix - half_x) * dx, (iy - half_y) * dy)
            nz_run = run > 0.0
            assert nz_run.any(), "composed cone must widen sideways"
            angles = np.degrees(np.arctan2(iz[nz_run] * dz, run[nz_run]))
            assert float(angles.min()) >= beta - 1e-6

            # On cubic blocks, steep angles must strictly exceed the old 45-degree cap.
            if cubic and beta > 45.0:
                assert float(angles.min()) > 45.5

        # Closure volume is monotonically non-increasing in beta and cones nest.
        assert int(cones[beta_hi].sum()) <= int(cones[beta_lo].sum()) <= int(cones[45.0].sum())
        assert not (cones[beta_hi] & ~cones[beta_lo]).any()
        if cubic:
            assert int(cones[beta_lo].sum()) < int(cones[45.0].sum())

        # Any max_bench_span below ceil(max(dx, dy) * tan(beta) / dz) must raise InvalidInput.
        small = Blocks((4, 4, 4), size=(dx, dy, dz), columns={"domain": np.ones(64, dtype=np.int32)})
        for beta, need in ((beta_lo, need_lo), (beta_hi, need_hi)):
            slopes = mp.SlopeSectorTable([row(1, 0.0, beta, face=85.0)])
            if need >= 2:
                too_short = int(rng.integers(1, need))
                with pytest.raises(mp.InvalidInput):
                    mp.build_slope_precedence(small, slopes, max_bench_span=too_short, density=None)
            mp.build_slope_precedence(small, slopes, max_bench_span=need, density=None)

    run_property(check, trials=24, seed=20261222)


# ---------------------------------------------------------------------------
# 3. Commit 536a30d - dual simplex anti-cycling & branch-and-bound robustness
# ---------------------------------------------------------------------------


def test_dual_degenerate_and_zero_objective_lps_536a30d() -> None:
    """Commit 536a30d: fix(solver): shift costs after the Harris test so the dual simplex cannot cycle.

    Tests randomized zero-objective feasibility LPs, KKT-certified dual-degenerate tied-cost LPs,
    and unit-cost fractional packing LPs through `solve_lp`, checking clean termination without
    cycling, primal feasibility, and exact optimal objectives.
    """

    def check(rng: np.random.Generator) -> None:
        kind = int(rng.integers(0, 3))
        if kind == 0:
            # Pure zero-objective LP with mixed equality and inequality rows around a feasible x0.
            n = int(rng.integers(6, 16))
            m_eq = int(rng.integers(1, max(2, n // 3)))
            m_le = int(rng.integers(3, 12))
            m = m_eq + m_le
            x0 = rng.uniform(0.0, 1.0, size=n)
            a = rng.integers(-2, 4, size=(m, n)).astype(np.float64)
            rhs = a @ x0
            row_lo = np.full(m, -np.inf)
            row_hi = rhs.copy()
            row_lo[:m_eq] = rhs[:m_eq]
            row_hi[m_eq:] = rhs[m_eq:] + rng.choice([0.0, 0.0, 0.5, 1.0], size=m_le)
            sense = "minimize" if rng.random() < 0.5 else "maximize"
            lp = mp.solve_lp(np.zeros(n), a, row_lo, row_hi, np.zeros(n), np.ones(n), sense=sense)
            assert lp.status == "optimal"
            assert lp.objective == pytest.approx(0.0, abs=1e-7)
            assert np.all(lp.x >= -1e-7) and np.all(lp.x <= 1.0 + 1e-7)
            act = a @ lp.x
            assert np.all(act >= row_lo - 1e-6) and np.all(act <= row_hi + 1e-6)
        elif kind == 1:
            # KKT-certified dual-degenerate LP: min c^T x s.t. A x <= b, 0 <= x <= 1.
            # Stationarity c = -A^T y + s_lo - s_hi with y >= 0, s_lo >= 0 (x*=0), s_hi >= 0 (x*=1).
            n = int(rng.integers(6, 16))
            m = int(rng.integers(4, 14))
            x_star = rng.choice([0.0, 0.5, 1.0], size=n)
            a = rng.choice([0.0, 0.0, 1.0, 2.0], size=(m, n)).astype(np.float64)
            # Zero and tied duals create heavy dual degeneracy.
            y_star = rng.choice([0.0, 0.0, 1.0, 1.0, 2.0], size=m)
            slack = np.where(y_star > 0.0, 0.0, rng.choice([0.0, 0.0, 1.0], size=m))
            b = a @ x_star + slack
            s_lo = np.where(x_star == 0.0, rng.choice([0.0, 0.0, 1.0], size=n), 0.0)
            s_hi = np.where(x_star == 1.0, rng.choice([0.0, 0.0, 1.0], size=n), 0.0)
            c = -(a.T @ y_star) + s_lo - s_hi
            opt_val = float(c @ x_star)

            lp = mp.solve_lp(c, a, np.full(m, -np.inf), b, np.zeros(n), np.ones(n), sense="minimize")
            assert lp.status == "optimal"
            assert np.all(lp.x >= -1e-7) and np.all(lp.x <= 1.0 + 1e-7)
            assert np.all(a @ lp.x <= b + 1e-6)
            assert float(c @ lp.x) == pytest.approx(lp.objective, abs=1e-6, rel=1e-6)
            assert lp.objective == pytest.approx(opt_val, abs=1e-6, rel=1e-6)
        else:
            # Dual-degenerate fractional packing LP with tied costs from {0, 1}.
            n = int(rng.integers(6, 15))
            m = int(rng.integers(n, 2 * n + 1))
            a = np.zeros((m, n), dtype=np.float64)
            # Include an odd cycle backbone plus random clique/edge rows.
            k_cycle = min(n, 5 if n >= 5 else 3)
            for i in range(k_cycle):
                a[i, [i, (i + 1) % k_cycle]] = 1.0
            for r in range(k_cycle, m):
                cols = rng.choice(n, size=int(rng.integers(2, min(5, n) + 1)), replace=False)
                a[r, cols] = 1.0
            c = rng.choice([0.0, 1.0, 1.0], size=n)
            lp = mp.solve_lp(c, a, np.full(m, -np.inf), np.ones(m), np.zeros(n), np.ones(n), sense="maximize")
            assert lp.status == "optimal"
            assert np.all(lp.x >= -1e-7) and np.all(lp.x <= 1.0 + 1e-7)
            assert np.all(a @ lp.x <= 1.0 + 1e-6)
            assert float(c @ lp.x) == pytest.approx(lp.objective, abs=1e-6, rel=1e-6)
            assert lp.objective >= -1e-7

    run_property(check, trials=64, seed=20261223)


def test_tied_and_zero_value_stope_selection_536a30d() -> None:
    """Commit 536a30d: fix(solver): shift costs after the Harris test and keep searching past failed node LPs.

    Tests randomized multi-level stope selection problems with heavily tied and zero candidate
    values via `select_stopes`, asserting `nodes_failed == 0` and exact optimality against
    brute-force maximum-weight independent sets.
    """
    nu, nv, nw = 12, 2, 8
    nz = nv * 4
    n_blocks = nw * nu * nz
    model = Blocks(
        (nw, nu, nz),
        size=(1.0, 2.0, 5.0),
        columns={
            "density": np.full(n_blocks, 2.7),
            "au": np.full(n_blocks, 2.0),
            "domain": np.ones(n_blocks, dtype=np.int32),
        },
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
        length_m=(2.0, 40.0),
        true_width_m=(1.0, 8.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=0.0,
        grade_attr="au",
    )
    econ = _make_au_econ()
    exact = mp.MipSettings(rel_gap=0.0, abs_gap=0.0)

    def check(rng: np.random.Generator) -> None:
        m = int(rng.integers(10, 15))
        cands = []
        values: list[float] = []
        # Draw tied values with frequent zeros and duplicates to trigger dual degeneracy in B&B.
        val_palette = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 5.0]
        for i in range(m):
            lvl = int(rng.integers(0, nv))
            u0 = int(rng.integers(0, nu - 2))
            u1 = u0 + int(rng.integers(1, min(4, nu - u0) + 1))
            f = float(rng.integers(1, 4))
            val = float(rng.choice(val_palette))
            cands.append(_stope_candidate_dict(i, lvl, u0, u1, [(f, f + 2.0)] * (u1 - u0), val))
            values.append(val)

        pool = _pool_from_dicts(cands)
        mode = "pillar" if rng.random() < 0.6 else "fill"
        pillars = mp.PillarRules(mode=mode, rib_pillar_m=4.0, sill_pillar_m=4.0)
        graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)

        sel = mp.select_stopes(fw, rules, pool, graph, econ, model, mip=exact)
        assert sel.report.status == "optimal"
        assert sel.report.nodes_failed == 0
        assert all(r.nodes_failed == 0 for r in sel.component_reports)

        chosen = set(sel.selected_ids.tolist())
        for u, v in graph.edges.tolist():
            assert not (u in chosen and v in chosen), f"conflict edge ({u}, {v}) both selected"

        want = _brute_force_mwis(m, graph.edges, values)
        got = sum(values[i] for i in chosen)
        assert got == pytest.approx(want, abs=1e-9)
        assert sel.report.incumbent == pytest.approx(want, abs=1e-9)

    run_property(check, trials=40, seed=20261224)


# ---------------------------------------------------------------------------
# 4. Commits 9923761 & 6bbe9ea - pseudoflow warm start & minimal closure
# ---------------------------------------------------------------------------


def test_pseudoflow_warm_start_and_minimal_closure_9923761_6bbe9ea() -> None:
    """Commits 9923761 & 6bbe9ea: pseudoflow warm-start node balance & unique minimal maximum closure.

    Verifies (a) on small randomized DAGs with ties/zeros that `pseudoflow_max_closure` finds the
    unique minimal maximum closure under both `lowest_label` and `highest_label`, and (b) on
    randomized DAGs and block models that `solve_nested_shells(warm_start=True)` matches
    `warm_start=False` identically (masks, values, shell assignments) and every shell is closed.
    """
    econ = _make_cu_econ()

    def check(rng: np.random.Generator) -> None:
        # Part A: unique minimal maximum closure on small random DAGs with exact ties and zeros.
        n_small = int(rng.integers(8, 13))
        dag_small = _random_dag(rng, n_small, float(rng.uniform(0.15, 0.45)))
        weights = rng.choice([-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0], size=n_small)
        ref_mask = _brute_force_minimal_closure(dag_small, weights)
        ref_val = float(weights[ref_mask].sum())

        for rule in ("lowest_label", "highest_label", "race"):
            mask, val, _ = mp.pseudoflow_max_closure(dag_small, weights, rule=rule)
            np.testing.assert_array_equal(mask, ref_mask)
            assert val == pytest.approx(ref_val, abs=1e-10)
            assert dag_small.is_closed(mask)

        # Part B: warm-started nested shells vs cold-started nested shells on random DAGs.
        nx, ny, nz = int(rng.integers(3, 5)), int(rng.integers(3, 5)), int(rng.integers(2, 4))
        n = nx * ny * nz
        dag = _random_dag(rng, n, float(rng.uniform(0.08, 0.25)))
        density = rng.choice([2.5, 2.7, 2.9], size=n)
        cu = rng.choice([0.0, 0.1, 0.25, 0.4, 0.8, 1.5], size=n) + rng.uniform(0.0, 0.05, size=n)
        model = Blocks((nx, ny, nz), columns={"density": density, "cu": cu})
        rfs = np.sort(rng.uniform(0.25, 2.0, size=int(rng.integers(5, 9))))
        rule = str(rng.choice(["lowest_label", "highest_label", "race"]))

        warm = mp.solve_nested_shells(model, dag, econ, revenue_factors=rfs, warm_start=True, rule=rule)
        cold = mp.solve_nested_shells(model, dag, econ, revenue_factors=rfs, warm_start=False, rule=rule)

        np.testing.assert_array_equal(warm.shell_of_block, cold.shell_of_block)
        prev_mask = np.zeros(n, dtype=bool)
        for sw, sc in zip(warm.shells, cold.shells, strict=True):
            np.testing.assert_array_equal(sw.mask, sc.mask)
            assert sw.total_value == pytest.approx(sc.total_value, rel=1e-12, abs=1e-10)
            assert dag.is_closed(sw.mask)
            assert not (prev_mask & ~sw.mask).any(), "nested shells must be monotonic"
            prev_mask = sw.mask

    run_property(check, trials=48, seed=20261225)


# ---------------------------------------------------------------------------
# 5. Commit 277b6dd - per-realisation cutoff and waste rules in probability_target
# ---------------------------------------------------------------------------


def test_probability_target_cutoff_and_waste_per_realisation_277b6dd() -> None:
    """Commit 277b6dd: fix(stope): apply cut-off and waste rules per realisation in probability_target.

    Constructs randomized stope models where stopes have strictly positive economic value across
    all realisations yet fail `cutoff_grade` or `max_waste_fraction` in varying subsets of
    realisations, verifying `select_stopes_cvar` rejects the exact candidates failing the
    per-realisation conjunction (`value > 0`, `grade >= cutoff_grade`, `waste <= max_waste_fraction`).
    """
    nu, nv, nw = 10, 1, 4
    nz = 4
    size = (1.0, 2.0, 5.0)
    cell_vol = float(np.prod(size))
    n = nw * nu * nz
    base_model = Blocks(
        (nw, nu, nz),
        size=size,
        columns={
            "density": np.full(n, 2.7),
            "au": np.full(n, 2.0),
            "domain": np.ones(n, dtype=np.int32),
        },
    )
    fw = mp.StopeFramework.planar(
        base_model,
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
    # Breakeven grade is (10 + 10) / 100 = 0.2 g/t, well below cutoff_grade in [1.0, 2.2].
    econ = _make_au_econ(mining=10.0, processing=10.0, price=100.0)
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=2.0, sill_pillar_m=2.0)

    # 5 non-overlapping 1-section candidates separated by 2 m rib pillars.
    cands = [_stope_candidate_dict(i, 0, 2 * i, 2 * i + 1, [(0.0, 2.0)], 100.0) for i in range(5)]
    pool = _pool_from_dicts(cands)

    def check(rng: np.random.Generator) -> None:
        s = int(rng.integers(5, 10))
        cutoff = float(rng.uniform(1.0, 2.2))
        max_waste = float(rng.uniform(0.2, 0.75))
        rules = mp.StopeRules(
            length_m=(2.0, 20.0),
            true_width_m=(1.0, 4.0),
            skins_m=(0.0, 0.0, 0.0, 0.0),
            cutoff_grade=cutoff,
            grade_attr="au",
            max_waste_fraction=max_waste,
        )
        graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)

        density = rng.uniform(2.4, 3.2, size=n)
        au = np.full((n, s), cutoff + 1.0, dtype=np.float64)
        model = Blocks(
            (nw, nu, nz),
            size=size,
            columns={"density": density, "au": au.mean(axis=1), "domain": np.ones(n, dtype=np.int32)},
        )

        # Populate each candidate's blocks per realisation across distinct pass/fail regimes.
        cand_fracs = [mp.stope_block_fractions(fw, rules, c) for c in pool.candidates]
        for nodes, _, _ in cand_fracs:
            for j in range(s):
                regime = int(rng.integers(0, 4))
                if regime == 0:
                    # Passes value > 0, cutoff, and waste fraction.
                    au[nodes, j] = rng.uniform(cutoff + 0.3, cutoff + 1.5, size=len(nodes))
                elif regime == 1:
                    # Strictly positive value (> 0.2 g/t), but fails cutoff_grade.
                    au[nodes, j] = rng.uniform(0.35, cutoff - 0.15, size=len(nodes))
                elif regime == 2:
                    # Strictly positive value AND diluted grade >= cutoff, varying waste block share.
                    n_waste = int(rng.integers(1, len(nodes)))
                    perm = rng.permutation(len(nodes))
                    w_nodes = nodes[perm[:n_waste]]
                    o_nodes = nodes[perm[n_waste:]]
                    au[w_nodes, j] = rng.uniform(0.35, cutoff - 0.15, size=len(w_nodes))
                    au[o_nodes, j] = rng.uniform(cutoff * 3.0, cutoff * 4.5, size=len(o_nodes))
                else:
                    # Negative value (< 0.2 g/t).
                    au[nodes, j] = rng.uniform(0.01, 0.15, size=len(nodes))

        # Exact per-realisation oracle matching value > 0, diluted grade >= cutoff, waste <= max_waste.
        pass_fracs: dict[int, float] = {}
        mean_vals: dict[int, float] = {}
        for c, (nodes, _, diluted) in zip(pool.candidates, cand_fracs, strict=True):
            t = diluted * cell_vol * density[nodes]
            tot_t = float(t.sum())
            passed = 0
            vals = []
            for j in range(s):
                g = au[nodes, j]
                metal = float((t * g).sum())
                val = 100.0 * metal - 20.0 * tot_t
                vals.append(val)
                waste_t = float(t[g < cutoff].sum())
                value_ok = val > 0.0
                cutoff_ok = tot_t > 0.0 and (metal / tot_t) >= cutoff - 1e-12
                waste_ok = tot_t > 0.0 and (waste_t / tot_t) <= max_waste + 1e-12
                if value_ok and cutoff_ok and waste_ok:
                    passed += 1
            pass_fracs[c.id] = passed / s
            mean_vals[c.id] = float(np.mean(vals))

        # Choose a probability_target away from exact k/s ties.
        k_thresh = int(rng.integers(1, s + 1))
        target = (k_thresh - 0.5) / s

        sel = mp.select_stopes_cvar(
            fw,
            rules,
            pool,
            graph,
            econ,
            model,
            {"au": au},
            lambda_ev=1.0,
            probability_target=target,
            mip=mp.MipSettings(rel_gap=0.0, abs_gap=0.0),
        )

        want_failed = {cid for cid, pf in pass_fracs.items() if pf < target}
        got_failed = {
            int(sid)
            for sid, flag in zip(
                sel.rejections["stope_id"], sel.rejections["probability_target_failed"], strict=True
            )
            if flag
        }
        assert got_failed == want_failed

        # Non-overlapping stopes with positive mean value that pass probability_target are selected.
        want_selected = sorted(cid for cid in pass_fracs if cid not in want_failed and mean_vals[cid] > 1e-6)
        assert sorted(sel.selected_ids.tolist()) == want_selected

    run_property(check, trials=40, seed=20261226)


# ---------------------------------------------------------------------------
# 6. Commit 4a99a26 - per-realisation domains with rules.allowed_domains
# ---------------------------------------------------------------------------


def test_cvar_per_realisation_domains_with_allowed_domains_4a99a26() -> None:
    """Commit 4a99a26: allow per-realisation domains with `rules.allowed_domains` in `select_stopes_cvar`.

    Builds randomized block models WITHOUT any static 1D `"domain"` column and passes 2D `(N, S)`
    per-realisation domain arrays to `select_stopes_cvar` with `rules.allowed_domains` set.
    Verifies it never raises a missing-column error and accurately rejects stopes hitting
    disallowed domains per realisation.
    """
    nu, nv, nw = 10, 1, 4
    nz = 4
    size = (1.0, 2.0, 5.0)
    n = nw * nu * nz
    base_model = Blocks(
        (nw, nu, nz),
        size=size,
        columns={"density": np.full(n, 2.7), "au": np.full(n, 3.0)},
    )
    fw = mp.StopeFramework.planar(
        base_model,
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
    econ = _make_au_econ(mining=10.0, processing=10.0, price=100.0)
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=2.0, sill_pillar_m=2.0)
    cands = [_stope_candidate_dict(i, 0, 2 * i, 2 * i + 1, [(0.0, 2.0)], 100.0) for i in range(5)]
    pool = _pool_from_dicts(cands)

    def check(rng: np.random.Generator) -> None:
        s = int(rng.integers(4, 9))
        all_codes = [0, 1, 2, 3]
        n_allowed = int(rng.integers(1, 3))
        allowed = sorted(int(x) for x in rng.choice(all_codes, size=n_allowed, replace=False))
        disallowed = [c for c in all_codes if c not in allowed] + [-1]

        rules = mp.StopeRules(
            length_m=(2.0, 20.0),
            true_width_m=(1.0, 4.0),
            skins_m=(0.0, 0.0, 0.0, 0.0),
            cutoff_grade=1.0,
            grade_attr="au",
            allowed_domains=allowed,
        )
        graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)

        # Model intentionally omits any static 1D "domain" column.
        density = rng.uniform(2.5, 3.0, size=n)
        au = rng.uniform(2.5, 4.5, size=(n, s))
        model = Blocks((nw, nu, nz), size=size, columns={"density": density, "au": au.mean(axis=1)})
        assert "domain" not in model.columns

        # Build 2D (N, S) domain realisations; assign each candidate clean or contaminated realisations.
        dom_ns = rng.choice(allowed, size=(n, s)).astype(np.int32)
        cand_fracs = [mp.stope_block_fractions(fw, rules, c) for c in pool.candidates]
        for nodes, _, _ in cand_fracs:
            for j in range(s):
                if rng.random() < 0.45:
                    # Contaminate one or more blocks of this stope in realisation j with a disallowed domain.
                    k_bad = int(rng.integers(1, max(2, len(nodes) // 2 + 1)))
                    bad_nodes = rng.choice(nodes, size=k_bad, replace=False)
                    dom_ns[bad_nodes, j] = rng.choice(disallowed, size=k_bad).astype(np.int32)

        allowed_set = set(allowed)
        pass_fracs: dict[int, float] = {}
        for c, (nodes, _, _) in zip(pool.candidates, cand_fracs, strict=True):
            passed = 0
            for j in range(s):
                if all(int(d) in allowed_set for d in dom_ns[nodes, j]):
                    passed += 1
            pass_fracs[c.id] = passed / s

        k_thresh = int(rng.integers(1, s + 1))
        target = (k_thresh - 0.5) / s
        dom_arg = dom_ns.T if (rng.random() < 0.3 and s != n) else dom_ns

        sel = mp.select_stopes_cvar(
            fw,
            rules,
            pool,
            graph,
            econ,
            model,
            {"au": au},
            domain=dom_arg,
            lambda_ev=1.0,
            probability_target=target,
            mip=mp.MipSettings(rel_gap=0.0, abs_gap=0.0),
        )

        want_failed = {cid for cid, pf in pass_fracs.items() if pf < target}
        got_failed = {
            int(sid)
            for sid, flag in zip(
                sel.rejections["stope_id"], sel.rejections["probability_target_failed"], strict=True
            )
            if flag
        }
        assert got_failed == want_failed
        want_selected = sorted(cid for cid in pass_fracs if cid not in want_failed)
        assert sorted(sel.selected_ids.tolist()) == want_selected

    run_property(check, trials=40, seed=20261227)


# ---------------------------------------------------------------------------
# 7. Commit 63a50af - fill odd-cycle findings & union_stope_pools
# ---------------------------------------------------------------------------


def test_fill_odd_cycles_and_union_stope_pools_63a50af() -> None:
    """Commit 63a50af: add fill odd-cycle validation findings and `union_stope_pools` deduplication.

    Verifies (a) randomized fill-mode layouts with touching odd cycles emit an error finding
    mentioning `odd cycle`, while randomized bipartite grid-aligned touching layouts pass with
    no findings and a valid primary/secondary 2-coloring; and (b) `union_stope_pools` produces
    the identical deduplicated pool across randomized shuffles and duplications.
    """
    nu, nv, nw = 12, 3, 6
    nz = nv * 4
    n = nw * nu * nz
    base_cols = {
        "density": np.full(n, 2.7),
        "au": np.full(n, 2.5),
        "domain": np.ones(n, dtype=np.int32),
    }
    model = Blocks((nw, nu, nz), size=(1.0, 2.0, 5.0), columns=base_cols)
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
        length_m=(4.0, 12.0),
        true_width_m=(2.0, 4.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=1.0,
        grade_attr="au",
    )
    econ = _make_au_econ()
    fill = mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=0.0)

    def cand_key(c: mp.StopeCandidate) -> tuple:
        return (c.level, c.u_start_idx, c.u_end_idx, tuple(map(tuple, np.asarray(c.walls).tolist())))

    def check(rng: np.random.Generator) -> None:
        # Part A1: Bipartite touching layout (disjoint horizontal chains on non-adjacent levels,
        # or horizontally separated vertical stacks) -> no findings and valid 2-coloring.
        bip_cands = []
        cid = 0
        if bool(rng.integers(0, 2)):
            # Horizontal touching chains on levels 0 and 2 (never touch vertically).
            for lvl in (0, 2):
                u = int(rng.integers(0, 2))
                while u + 2 <= nu:
                    step = int(rng.integers(2, min(4, nu - u) + 1))
                    bip_cands.append(_stope_candidate_dict(cid, lvl, u, u + step, [(1.0, 4.0)] * step, 10.0))
                    cid += 1
                    u += step
                    # Occasionally insert a 1-section gap between touching runs.
                    if rng.random() < 0.2 and u + 3 <= nu:
                        u += 1
        else:
            # Vertically touching stacks across levels 0..nv-1 separated horizontally by >= 1 section.
            u = 0
            while u + 2 <= nu:
                step = int(rng.integers(2, min(4, nu - u) + 1))
                top_lvl = int(rng.integers(2, nv + 1))
                for lvl in range(top_lvl):
                    bip_cands.append(_stope_candidate_dict(cid, lvl, u, u + step, [(1.0, 4.0)] * step, 10.0))
                    cid += 1
                u += step + 1
        bip_pool = _pool_from_dicts(bip_cands)
        bip_graph = mp.build_pillar_conflicts(fw, rules, bip_pool, fill)
        bip_sel = mp.select_stopes(fw, rules, bip_pool, bip_graph, econ, model)
        assert bip_sel.findings == [], f"bipartite layout emitted findings: {bip_sel.findings}"
        assert len(bip_sel.shared_faces) > 0
        primary_by_id = dict(
            zip(bip_sel.by_stope["stope_id"].tolist(), bip_sel.by_stope["is_primary"].tolist(), strict=True)
        )
        for a, b in bip_sel.shared_faces.tolist():
            assert primary_by_id[int(a)] != primary_by_id[int(b)]

        # Part A2: Odd-cycle layout (3 mutually touching stopes across two adjacent levels) -> error finding.
        base_lvl = int(rng.integers(0, nv - 1))
        u_start = int(rng.integers(0, nu - 6))
        len_left = int(rng.integers(2, 4))
        len_right = int(rng.integers(2, 4))
        mid = u_start + len_left
        u_end = mid + len_right
        # Upper/adjacent-level stope overlaps both left and right stopes across the split at `mid`.
        top_u0 = int(rng.integers(u_start, mid))
        top_u1 = int(rng.integers(mid + 1, u_end + 1))
        odd_cands = [
            _stope_candidate_dict(0, base_lvl, u_start, mid, [(1.0, 4.0)] * len_left, 10.0),
            _stope_candidate_dict(1, base_lvl, mid, u_end, [(1.0, 4.0)] * len_right, 10.0),
            _stope_candidate_dict(2, base_lvl + 1, top_u0, top_u1, [(1.0, 4.0)] * (top_u1 - top_u0), 10.0),
        ]
        # Optionally add another non-overlapping stope on a free level.
        other_lvl = next(lvl for lvl in range(nv) if lvl not in (base_lvl, base_lvl + 1))
        if rng.random() < 0.5:
            odd_cands.append(_stope_candidate_dict(3, other_lvl, 0, 2, [(1.0, 4.0)] * 2, 10.0))
        odd_pool = _pool_from_dicts(odd_cands)
        odd_graph = mp.build_pillar_conflicts(fw, rules, odd_pool, fill)
        odd_sel = mp.select_stopes(fw, rules, odd_pool, odd_graph, econ, model)
        assert any(sev == "error" and "odd cycle" in msg for sev, msg in odd_sel.findings), (
            f"expected odd cycle error finding, got {odd_sel.findings}"
        )

        # Part B: union_stope_pools deduplicates identically across random shuffles and duplications.
        base_grade = rng.uniform(0.2, 3.0, size=n)
        scales = rng.uniform(0.4, 1.6, size=3)
        pools = [
            mp.generate_stope_candidates(fw, rules, econ, model, {"au": float(sc) * base_grade})
            for sc in scales
        ]
        canonical = mp.union_stope_pools(pools)
        canon_keys = [cand_key(c) for c in canonical.candidates]
        assert len(canon_keys) == len(set(canon_keys))
        assert [c.id for c in canonical.candidates] == list(range(len(canon_keys)))
        assert set(canon_keys) == {cand_key(c) for p in pools for c in p.candidates}
        assert {cand_key(c) for c in canonical.viable_candidates} == {
            cand_key(c) for p in pools for c in p.viable_candidates
        }

        # Randomly shuffle and duplicate pools in the input sequence.
        idx = list(rng.permutation(len(pools)))
        dup_idx = idx + [int(rng.integers(0, len(pools))) for _ in range(int(rng.integers(1, 4)))]
        rng.shuffle(dup_idx)
        shuffled_union = mp.union_stope_pools([pools[i] for i in dup_idx])
        shuf_keys = [cand_key(c) for c in shuffled_union.candidates]
        assert len(shuf_keys) == len(set(shuf_keys))
        assert set(shuf_keys) == set(canon_keys)
        assert [c.id for c in shuffled_union.candidates] == list(range(len(shuf_keys)))
        assert {cand_key(c) for c in shuffled_union.viable_candidates} == {
            cand_key(c) for c in canonical.viable_candidates
        }

    run_property(check, trials=24, seed=20261228)


# ---------------------------------------------------------------------------
# 8. Commit 24c6aa3 - rule-of-three zero-failure PoF bound warning
# ---------------------------------------------------------------------------


def test_slope_zero_failure_pof_bound_warning_24c6aa3() -> None:
    """Commit 24c6aa3: fix(slope): name the trial count that resolves a zero-failure PoF bound.

    Runs randomized strong-rock slope checks with zero Monte Carlo failures and varying
    `(mc_samples, pof_max)`. When `3 / n > pof_max`, asserts `passes == False` and a warning
    naming `ceil(3 / pof_max)`; when `3 / n <= pof_max`, asserts `passes == True` and no
    rule-of-three warning.
    """
    nx = ny = 28
    nz = 5
    dx = 10.0
    _iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (ix + 0.5) * dx, (iy + 0.5) * dx
    n = nx * ny * nz
    model = Blocks(
        (nx, ny, nz),
        size=(dx, dx, dx),
        columns={
            "domain": np.ones(n, dtype=np.int32),
            "density": np.full(n, 2.7),
            "au": np.full(n, 0.5),
        },
    )
    shell = ((cx > 90.0) & (cx < 190.0) & (cy > 90.0) & (cy < 190.0)).reshape(-1)
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0)])
    pit = mp.design_pit(model, shell, slopes, min_floor_width_m=30.0)
    assert pit.is_valid, pit.validation
    cut = mp.cut_slope_sections(pit, slopes, section_spacing_m=200.0)[0]

    def check(rng: np.random.Generator) -> None:
        # Very strong rock with modest uncertainty so FoS >> 2 and zero MC failures occur.
        cohesion = float(rng.uniform(400.0, 750.0))
        friction = float(rng.uniform(38.0, 48.0))
        rock = mp.DomainStrength.mohr_coulomb(
            1, unit_weight_kn_m3=26.0, cohesion_kpa=cohesion, friction_deg=friction
        )
        unc = mp.StrengthUncertainty(
            1,
            cohesion_mean=cohesion,
            cohesion_sd=float(rng.uniform(5.0, 20.0)),
            friction_mean_deg=friction,
            friction_sd_deg=float(rng.uniform(0.5, 1.5)),
        )

        # Alternate unresolved (3/n > pof_max) and resolved (3/n <= pof_max) cases.
        pof_max = float(rng.choice([0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]))
        need = math.ceil(3.0 / pof_max)
        unresolved = bool(rng.integers(0, 2))
        if unresolved:
            mc_n = int(rng.integers(max(10, need // 3), need))
            assert 3.0 / mc_n > pof_max
        else:
            mc_n = int(rng.integers(need, need + 40))
            assert 3.0 / mc_n <= pof_max + 1e-12

        acc = mp.SlopeAcceptance(scale="overall", fos_min=1.0, pof_max=pof_max, source="prop test")
        params = mp.SlopeCheckParams(
            n_slices=20,
            section_spacing_m=200.0,
            search_counts=(4, 4, 3),
            non_circular=False,
            mc_n0=mc_n,
            mc_n_max=mc_n,
            seed=int(rng.integers(1, 10_000)),
        )

        # Verify through check_pit_slopes (checks both `by_sector["passes"]` and warnings).
        res = mp.check_pit_slopes(
            pit, model, slopes, [rock], params=params, uncertainty=[unc], acceptance=[acc]
        )
        assert len(res.sections) >= 1
        for sec in res.sections:
            assert sec.mc_samples == mc_n
            assert sec.pof_is_upper_bound
            assert sec.pof == pytest.approx(3.0 / mc_n, rel=1e-12)
            assert sec.fos_morgenstern_price > 1.5

        rule3_warnings = [m for sev, m in res.validation if sev == "warning" and "rule-of-three" in m]
        if unresolved:
            assert all(not bool(p) for p in res.by_sector["passes"])
            assert len(rule3_warnings) == len(res.sections)
            for msg in rule3_warnings:
                assert str(need) in msg
                assert f"at least {need} trials resolve this limit" in msg
        else:
            assert all(bool(p) for p in res.by_sector["passes"])
            assert rule3_warnings == []

        # Also confirm the 2D section entry point emits the identical warning contract.
        sec2d = mp.check_section_2d(
            cut.profile_xy, [rock], params=params, uncertainty=[unc], acceptance=[acc]
        )
        assert sec2d.pof_is_upper_bound and sec2d.mc_samples == mc_n
        w2d = [m for sev, m in sec2d.validation if sev == "warning" and "rule-of-three" in m]
        if unresolved:
            assert len(w2d) == 1 and f"at least {need} trials resolve this limit" in w2d[0]
        else:
            assert w2d == []

    run_property(check, trials=20, seed=20261229)


# ---------------------------------------------------------------------------
# 9. Commit a0caf61 - trimmed folded inner road edges & strict 2-manifold clipped surface
# ---------------------------------------------------------------------------


def test_clipped_tight_turn_pit_surface_is_strict_2_manifold_a0caf61() -> None:
    """Commit a0caf61: fix(design): trim folded inner road edges and keep the clipped pit surface a strict 2-manifold.

    Generates randomized tight-turn spiral and switchback pit designs (where the road width is
    large relative to the turn radius so the inner road edge folds on itself), clipped to flat
    topographies at exact rim/bench/station elevations and sloped topographies. Verifies both
    the unclipped and in-house clipped surfaces are strict closed oriented 2-manifolds with
    positive volume and valid Euler characteristic.
    """
    nx = ny = 40
    nz = 6
    dx = 10.0
    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx, cy = (ix + 0.5) * dx, (iy + 0.5) * dx
    n = nx * ny * nz
    model = Blocks(
        (nx, ny, nz),
        size=(dx, dx, dx),
        columns={
            "domain": np.ones(n, dtype=np.int32),
            "density": np.full(n, 2.7),
            "au": np.full(n, 1.0),
        },
    )
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0)])

    def make_plane(z0: float, sx: float, sy: float) -> dict:
        pts = [(-1000.0, -1000.0), (2000.0, -1000.0), (200.0, 2000.0)]
        v = np.array(
            [[x, y, z0 + sx * (x - 200.0) + sy * (y - 200.0)] for x, y in pts],
            dtype=np.float64,
        )
        return {"kind": "mesh", "coords": v, "triangles": np.array([[0, 1, 2]], dtype=np.int64)}

    def check(rng: np.random.Generator) -> None:
        base_r = float(rng.uniform(46.0, 55.0))
        slope_r = float(rng.uniform(16.5, 19.5))
        shell = (np.hypot(cx - 200.0, cy - 200.0) < base_r + slope_r * iz).reshape(-1)

        clockwise = bool(rng.integers(0, 2))
        use_switchback = bool(rng.integers(0, 2))
        sb_az = [270.0 if clockwise else 90.0] if use_switchback else []

        # Alternate flat topographies (exact bench/rim/station elevations with very tight turns
        # where road width approaches 2 * turn_r) and sloped topographies (respecting inside-edge grade).
        flat_topo = bool(rng.integers(0, 2))
        if flat_topo:
            road_w = float(rng.uniform(22.0, 27.5))
            turn_r = float(rng.uniform(14.5, 16.5))
            # Include exact bench elevations (35, 40, 45, 50) where road meets flat ground.
            z0 = float(rng.choice([35.0, 40.0, 45.0, 50.0]))
            sx, sy = 0.0, 0.0
        else:
            road_w = float(rng.uniform(18.0, 22.0))
            turn_r = float(rng.uniform(15.0, 18.0))
            z0 = float(rng.uniform(35.0, 45.0))
            # Bound ground slope so exit-road inside edge stays within max_gradient=0.10.
            max_slope = 0.05 * (turn_r - 0.5 * road_w) / turn_r
            sx = float(rng.uniform(-max_slope, max_slope))
            sy = float(rng.uniform(-max_slope, max_slope))

        exit_x = float(rng.uniform(185.0, 215.0))
        exit_y = 420.0
        exit_z = z0 + sx * (exit_x - 200.0) + sy * (exit_y - 200.0)
        topo = make_plane(z0, sx, sy)

        rule = mp.RampRule(
            exit_point=(exit_x, exit_y, exit_z),
            exit_azimuth_deg=0.0,
            width_m=road_w,
            max_gradient=0.10,
            clockwise=clockwise,
            min_turn_radius_m=turn_r,
            switchback_radius_m=turn_r,
            switchback_azimuths_deg=sb_az,
        )
        pit = mp.design_pit(
            model,
            shell,
            slopes,
            ramps=[rule],
            min_floor_width_m=30.0,
            smoothing_radius_m=20.0,
            topography=topo,
        )
        assert pit.is_valid, pit.validation

        # Unclipped surface (trimmed inner road edges) must be a strict 2-manifold sphere.
        full = pit.to_surface(clip_to_topography=False)
        n_comp_full, euler_full = _check_strict_closed_2_manifold(full)
        assert n_comp_full == 1 and euler_full == 2

        # Clipped surface at flat/sloped topography (including exact station/bench elevation)
        # must remain a strict closed oriented 2-manifold with positive volume <= full.volume.
        void = pit.to_surface(engine="in-house")
        n_comp_void, euler_void = _check_strict_closed_2_manifold(void)
        if len(pit.daylight) == 1:
            assert n_comp_void == 1 and euler_void == 2
        assert void.volume <= full.volume + 1e-6

    run_property(check, trials=10, seed=20261230)
