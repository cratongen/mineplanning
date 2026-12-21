"""Expected value against downside risk: the pit frontier and the downside columns of the shell profile.

A 10 x 4 section has two ore zones over 20 realisations: a shallow one that hardly changes and a
deep, richer one whose grade moves with one factor per realisation. Every closure of the section is
enumerated, so each pit of the frontier is checked against the exact frontier.
"""

import pickle
from collections import deque

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row

NX, NZ, S = 10, 4, 20
N = NX * NZ


def section():
    model = Blocks((NX, 1, NZ), columns={"domain": np.ones(N, np.int32), "density": np.full(N, 2.5)})
    graph = mp.build_slope_precedence(model, mp.SlopeSectorTable([row(1, 0.0, 45.0)]), max_bench_span=3)
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.0),
            mp.Destination(
                "mill",
                grade_attr="au",
                price=30.0,
                recovery=0.9,
                mining_cost_per_t=2.0,
                processing_cost_per_t=16.0,
            ),
        ]
    )
    return model, graph, econ


def two_zone_grades(rng: np.random.Generator) -> np.ndarray:
    ix, iz = np.arange(N) % NX, np.arange(N) // NX
    shallow = (ix >= 1) & (ix <= 3) & (iz >= NZ - 2)
    deep = (ix >= 6) & (ix <= 8) & (iz <= 1)
    au = 0.3 * rng.uniform(size=(N, S))
    au[shallow] = 1.05 * rng.uniform(0.95, 1.05, size=(int(shallow.sum()), S))
    au[deep] = 2.6 * rng.uniform(0.15, 1.85, size=S) * rng.uniform(0.9, 1.1, size=(int(deep.sum()), S))
    return au


def all_closures(graph: mp.PrecedenceGraph) -> np.ndarray:
    """Every precedence-closed subset of `graph` as a boolean row."""
    n = graph.n_nodes
    assert n <= 64
    waiting = np.array([len(graph.predecessors_of(u)) for u in range(n)])
    queue = deque(u for u in range(n) if waiting[u] == 0)
    masks = np.array([0], dtype=np.uint64)
    while queue:
        u = queue.popleft()
        need = np.uint64(sum(1 << int(q) for q in graph.predecessors_of(u)))
        masks = np.concatenate([masks, masks[(masks & need) == need] | np.uint64(1 << u)])
        for v in graph.successors_of(u):
            waiting[int(v)] -= 1
            if waiting[int(v)] == 0:
                queue.append(int(v))
    return ((masks[:, None] >> np.arange(n, dtype=np.uint64)) & np.uint64(1)).astype(bool)


def semi_deviation(v: np.ndarray, p: np.ndarray, target: float | None) -> np.ndarray:
    """Semi-deviation of each row of `v` below `target`, or below the row's own mean."""
    t = (v @ p)[:, None] if target is None else target
    return np.sqrt((np.clip(t - v, 0.0, None) ** 2) @ p)


def lower_tail_mean(v: np.ndarray, p: np.ndarray, alpha: float) -> float:
    left, total = alpha, 0.0
    for k in np.argsort(v, kind="stable"):
        share = min(p[k], left)
        total += share * v[k]
        left -= share
        if left <= 0.0:
            break
    return total / (alpha - left)


def case():
    model, graph, econ = section()
    rng = np.random.default_rng(2026_12_17)
    au = two_zone_grades(rng)
    p = rng.uniform(0.5, 1.5, S)
    p /= p.sum()
    values = np.column_stack(
        [mp.evaluate_economics(model, econ, grades={"au": au[:, k]}).value for k in range(S)]
    )
    return model, graph, econ, au, p, values


@pytest.mark.parametrize("target", [None, 1.0e5])
def test_frontier_pits_are_closures_on_the_exact_frontier(target):
    model, graph, econ, au, p, values = case()
    kw = {"grades": {"au": au}, "probabilities": p}
    front = mp.pit_risk_frontier(model, graph, econ, target=target, **kw)
    table = front.to_table()
    ev_pit = mp.solve_ultimate_pit(model, graph, econ, **kw)
    tol = 1e-9 * ev_pit.total_value

    closures = all_closures(graph)
    per_real = closures.astype(float) @ values
    ev, sd = per_real @ p, semi_deviation(per_real, p, target)

    def beaten(e: float, s: float) -> bool:
        return bool(np.any((ev >= e - tol) & (sd <= s + tol) & ((ev > e + tol) | (sd < s - tol))))

    exact = sum(not beaten(e, s) for e, s in zip(ev, sd))
    assert len(front) == len(table) == len(front.pits) >= (3 if target is None else 2)
    # The gap problem: the sweep reaches only part of the exact frontier.
    assert exact > len(front)
    assert front.target == target and front.alpha == 0.1 and front.solves >= len(front) - 1
    assert table.column_names == (
        "point",
        "risk_aversion",
        "blocks",
        "total_tonnes",
        "ore_tonnes",
        "waste_tonnes",
        "strip_ratio",
        "expected_value",
        "target",
        "semi_deviation",
        "cvar",
        "cv",
        "lagrangian_gap",
    )
    assert table.units["expected_value"] == table.units["semi_deviation"] == "currency"

    for k, pit in enumerate(front.pits):
        assert graph.is_closed(pit.mask)
        assert np.array_equal(pit.mask, front.masks[k])
        (at,) = np.flatnonzero((closures == pit.mask).all(axis=1))
        assert table["expected_value"][k] == pytest.approx(ev[at], abs=tol)
        assert table["semi_deviation"][k] == pytest.approx(sd[at], abs=tol)
        assert table["target"][k] == (table["expected_value"][k] if target is None else target)
        # A zero Lagrangian gap certifies exact Pareto optimality; a positive gap bounds how much
        # expected value any closure with at most this semi-deviation can add (fixed-target
        # Lagrangian sweeps can surface a non-Pareto corner with lagrangian_gap > 0).
        if table["lagrangian_gap"][k] <= tol:
            assert not beaten(ev[at], sd[at]), f"a closure beats zero-gap pit {k}"
        # No closure with at most the pit's semi-deviation beats its value by more than the gap.
        assert ev[sd <= sd[at] + tol].max() <= ev[at] + table["lagrangian_gap"][k] + tol
        # The pit is the smallest maximum closure of its weighted block values.
        cold, _, _ = mp.pseudoflow_max_closure(graph, values @ front.scenario_weights[k])
        assert np.array_equal(cold, pit.mask)
        np.testing.assert_allclose(front.realisation_values[k], per_real[at], rtol=0, atol=tol)

    # The first pit is the expected-value pit; value and risk fall together, and each
    # break-even risk aversion is the slope to the pit before.
    assert np.array_equal(front.pits[0].mask, ev_pit.mask)
    assert front.pits[0].total_value == ev_pit.total_value
    assert table["risk_aversion"][0] == 0.0 and table["lagrangian_gap"][0] == 0.0
    np.testing.assert_array_equal(front.scenario_weights[0], p)
    e, s, kappa = table["expected_value"], table["semi_deviation"], table["risk_aversion"]
    assert np.all(np.diff(e) < 0) and np.all(np.diff(s) < 0) and np.all(np.diff(kappa) > 0)
    np.testing.assert_allclose(kappa[1:], np.diff(e) / np.diff(s), rtol=1e-12)
    assert np.all(e <= ev_pit.total_value)
    if target is None:
        assert not front.pits[-1].mask.any() and s[-1] == 0.0 and np.isnan(table["cv"][-1])

    # Mass, metal and value balance against the expected block values and the shell profile.
    mean = mp.evaluate_economics(model, econ, **kw)
    summary, per = mp.shell_risk_profile(model, econ, front.masks, target=target, **kw)
    np.testing.assert_array_equal(np.asarray(per["value"]).reshape(len(front), S), front.realisation_values)
    for k, pit in enumerate(front.pits):
        assert pit.total_tonnes == pytest.approx(mean.tonnes[pit.mask].sum(), rel=1e-12)
        assert pit.ore_tonnes == pytest.approx(mean.ore_tonnes[pit.mask].sum(), rel=1e-12)
        assert pit.ore_tonnes + pit.waste_tonnes == pytest.approx(pit.total_tonnes, rel=1e-12)
        assert pit.total_value == pytest.approx(mean.value[pit.mask].sum(), rel=1e-11, abs=1e-6)
        assert e[k] == pytest.approx(pit.total_value, rel=1e-11, abs=1e-6)
        assert table["total_tonnes"][k] == pit.total_tonnes == pytest.approx(summary["total_tonnes_mean"][k])
        assert table["blocks"][k] == pit.mask.sum()
        assert table["cvar"][k] == pytest.approx(
            lower_tail_mean(front.realisation_values[k], p, 0.1), rel=1e-12
        )
    for mine, theirs in [
        ("expected_value", "value_mean"),
        ("target", "value_target"),
        ("semi_deviation", "value_semi_deviation"),
        ("cvar", "value_cvar"),
        ("cv", "value_cv"),
    ]:
        np.testing.assert_array_equal(table[mine], summary[theirs])

    # Determinism: a second run, cold solves and each label rule return the same pits.
    for other in (
        mp.pit_risk_frontier(model, graph, econ, target=target, **kw),
        mp.pit_risk_frontier(model, graph, econ, target=target, warm_start=False, **kw),
        mp.pit_risk_frontier(model, graph, econ, target=target, rule="lowest_label", **kw),
        mp.pit_risk_frontier(model, graph, econ, target=target, rule="highest_label", **kw),
    ):
        np.testing.assert_array_equal(other.masks, front.masks)
        np.testing.assert_array_equal(other.realisation_values, front.realisation_values)
        np.testing.assert_array_equal(other.scenario_weights, front.scenario_weights)
        again = other.to_table()
        for name in table.column_names:
            np.testing.assert_array_equal(again[name], table[name])

    assert type(front).from_json(front.to_json()) == front
    assert pickle.loads(pickle.dumps(front)) == front
    assert not front.masks.flags.writeable and not front.realisation_values.flags.writeable


def test_one_realisation_or_equal_realisations_collapse_to_the_ultimate_pit():
    model, graph, econ, au, _, _ = case()
    pit = mp.solve_ultimate_pit(model, graph, econ, grades={"au": au[:, 0]})
    assert pit.mask.any()
    for grades in (au[:, 0], au[:, :1], np.repeat(au[:, :1], 7, axis=1)):
        front = mp.pit_risk_frontier(model, graph, econ, grades={"au": grades})
        table = front.to_table()
        assert len(front) == 1 and front.solves == 1
        assert np.array_equal(front.pits[0].mask, pit.mask)
        assert table["semi_deviation"][0] == 0.0 and table["cv"][0] == 0.0
        assert table["expected_value"][0] == pytest.approx(pit.total_value, rel=1e-12)
        assert front.pits[0].total_value == pytest.approx(pit.total_value, rel=1e-12)


def test_downside_columns_of_the_shell_profile_match_numpy():
    model, graph, econ, au, p, values = case()
    kw = {"grades": {"au": au}, "probabilities": p}
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.6, 0.8, 1.0], **kw)
    sets = np.array([s.mask for s in shells.shells])
    per_real = sets.astype(float) @ values
    mean = per_real @ p
    for target, alpha in [(None, 0.1), (2.0e5, 0.25), (None, 1.0)]:
        summary, _ = mp.shell_risk_profile(model, econ, shells, target=target, alpha=alpha, **kw)
        np.testing.assert_allclose(summary["value_target"], mean if target is None else target, rtol=1e-12)
        np.testing.assert_allclose(
            summary["value_semi_deviation"], semi_deviation(per_real, p, target), rtol=1e-9, atol=1e-6
        )
        cvar = [lower_tail_mean(row, p, alpha) for row in per_real]
        np.testing.assert_allclose(summary["value_cvar"], cvar, rtol=1e-12)
        std = np.sqrt(((per_real - mean[:, None]) ** 2) @ p)
        np.testing.assert_allclose(summary["value_cv"], std / mean, rtol=1e-9)
        assert np.all(summary["value_cvar"] <= summary["value_mean"] + 1e-9 * np.abs(mean))
    # The tail of everything is the mean, and the default call adds the columns too.
    np.testing.assert_allclose(summary["value_cvar"], summary["value_mean"], rtol=1e-12)
    default, _ = mp.shell_risk_profile(model, econ, shells, **kw)
    assert default.column_names[-4:] == ("value_target", "value_semi_deviation", "value_cvar", "value_cv")
    assert default.units["value_semi_deviation"] == "currency" and "value_cv" not in default.units


def test_bad_frontier_and_downside_settings_are_rejected():
    model, graph, econ, au, p, _ = case()
    kw = {"grades": {"au": au}, "probabilities": p}
    for bad in (
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"target": float("nan")},
        {"max_iterations": 0},
        {"max_iterations": 2.5},
        {"risk_aversions": [1.0, 1.0]},
        {"risk_aversions": [-1.0]},
        {"risk_aversions": [[1.0, 2.0]]},
        {"rule": "fastest"},
        {"probabilities": p[:-1]},
    ):
        with pytest.raises(mp.InvalidInput):
            mp.pit_risk_frontier(model, graph, econ, **{**kw, **bad})
    for bad in ({"alpha": 0.0}, {"target": float("inf")}):
        with pytest.raises(mp.InvalidInput):
            mp.shell_risk_profile(model, econ, np.ones(N, bool), **kw, **bad)
    with pytest.raises(mp.InvalidInput):
        mp.PitRiskFrontier.from_json("{}")
    # With no risk aversion to sweep only the expected-value pit and the empty pit remain.
    ends = mp.pit_risk_frontier(model, graph, econ, risk_aversions=[], **kw)
    assert len(ends) == 2 and ends.solves == 1 and not ends.pits[1].mask.any()
