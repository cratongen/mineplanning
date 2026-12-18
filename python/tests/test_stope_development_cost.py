"""L20: a fixed development cost per stope in stope valuation and selection.

A vertical panel of uniform grade, 30 m along strike, one 20 m level, 10 m wide. Two sections of
15 m give three candidates: the two 15 m stopes (ids 0 and 2) and the 30 m stope (id 1) that
covers the same blocks. In "fill" mode with no pillar the two 15 m stopes are compatible, so
the selection chooses between one stope and two. Every stope spans the whole block model, so
the oracles below are plain NumPy sums over the blocks. The panel follows the single stope
against split stopes comparison of the SMP2026 proceedings, p607 and p611 to p612.
"""

import json
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks

DU, LEVEL, WIDTH = 15.0, 20.0, 10
RHO, AU, PRICE, COST = 2.5, 4.0, 60.0, 60.0
COUNT, SIZE = (WIDTH, 2, 4), (1.0, DU, 5.0)
N = int(np.prod(COUNT))
CELL_T = float(np.prod(SIZE)) * RHO
GROSS = N * CELL_T * (AU * PRICE - COST)  # 2.7e6 for the 30 m stope, half for each 15 m stope
EXACT = mp.MipSettings(rel_gap=0.0, abs_gap=0.0)


def _econ():
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="au",
                price=PRICE,
                mining_cost_per_t=0.5 * COST,
                processing_cost_per_t=0.5 * COST,
            ),
        ]
    )


def _rules(cost=None, **kwargs):
    base = {
        "length_m": (15.0, 30.0),
        "true_width_m": (1.0, float(WIDTH)),
        "skins_m": (0.0, 0.0, 0.0, 0.0),
        "cutoff_grade": 0.0,
        "grade_attr": "au",
    }
    if cost is not None:
        base["stope_development_cost"] = cost
    return mp.StopeRules(**(base | kwargs))


def _panel(rules):
    """(model, framework, pool, graph) of the panel under `rules`."""
    model = Blocks(COUNT, size=SIZE, columns={"density": np.full(N, RHO), "au": np.full(N, AU)})
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=DU,
        level_interval_m=LEVEL,
        cell_m=1.0,
        u_count=2,
        v_count=1,
        w_count=WIDTH,
    )
    pool = mp.generate_stope_candidates(fw, rules, _econ(), model)
    assert [(c.id, c.u_start_idx, c.u_end_idx) for c in pool.candidates] == [(0, 0, 1), (1, 0, 2), (2, 1, 2)]
    pillars = mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=0.0)
    return model, fw, pool, mp.build_pillar_conflicts(fw, rules, pool, pillars)


def _reserves(fw, rules, cands):
    """Diluted tonnes and metal of a layout from its exact block fractions."""
    phi = np.zeros(N)
    for c in cands:
        nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
        phi[nodes] += diluted
    return float((phi * CELL_T).sum()), float((phi * CELL_T * AU).sum())


def test_without_a_development_cost_one_stope_and_two_half_stopes_are_worth_the_same():
    rules = _rules()
    assert rules.stope_development_cost == 0.0
    model, fw, pool, graph = _panel(rules)
    short_a, long, short_b = pool.candidates
    assert all(c.is_viable for c in pool.candidates)
    assert graph.edges.tolist() == [[0, 1], [1, 2]]
    assert long.value == pytest.approx(GROSS, abs=1e-9)
    assert short_a.value + short_b.value == pytest.approx(long.value, abs=1e-9)
    for q in ("diluted_tonnes", "diluted_metal"):
        assert getattr(short_a, q) + getattr(short_b, q) == pytest.approx(getattr(long, q), abs=1e-9)
    # The exact reserves of the two layouts agree as well, and cover every block.
    split, single = _reserves(fw, rules, [short_a, short_b]), _reserves(fw, rules, [long])
    assert split == pytest.approx(single, abs=1e-9)
    assert single == pytest.approx((N * CELL_T, N * CELL_T * AU), abs=1e-9)
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model, mip=EXACT)
    assert sel.by_stope["value"].sum() == pytest.approx(GROSS, abs=1e-9)


@pytest.mark.parametrize("method", ["coupled", "benders"])
def test_a_development_cost_selects_the_single_stope_and_is_paid_in_every_realisation(method):
    cost = 150_000.0
    free, rules = _rules(), _rules(cost)
    assert rules.stope_development_cost == cost
    model, fw, pool, graph = _panel(rules)
    _, _, pool_free, graph_free = _panel(free)
    for c, c_free in zip(pool.candidates, pool_free.candidates, strict=True):
        assert c.is_viable
        assert c.value == pytest.approx(c_free.value - cost, abs=1e-9)
        assert c.walls.tolist() == c_free.walls.tolist()
        for q in ("designed_tonnes", "skin_tonnes", "diluted_tonnes", "diluted_metal"):
            assert getattr(c, q) == getattr(c_free, q)
    short_a, long, short_b = pool.candidates

    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model, mip=EXACT)
    assert sel.selected_ids.tolist() == [1]
    assert sel.report.status == "optimal"
    net = float(sel.by_stope["value"].sum())
    assert net == pytest.approx(GROSS - cost, abs=1e-9)
    # One stope pays the development cost once, two stopes pay it twice.
    assert net - (short_a.value + short_b.value) == pytest.approx(cost, abs=1e-9)
    for got in (sel.report.incumbent, sel.report.bound, sel.expected_value, sel.by_level["value"].sum()):
        assert got == pytest.approx(net, abs=1e-9)
    # Value balance of the stope table: metal and tonnes at the model prices, less the cost.
    tonnes, metal = sel.by_stope["diluted_tonnes"], sel.by_stope["diluted_metal"]
    np.testing.assert_allclose(sel.by_stope["value"], metal * PRICE - tonnes * COST - cost, atol=1e-9)
    assert (float(tonnes.sum()), float(metal.sum())) == pytest.approx(_reserves(fw, rules, [long]), abs=1e-9)

    # Risk-aware selection: the selected stope pays the cost in every realisation.
    sims = AU * np.random.default_rng(20).lognormal(mean=-0.05, sigma=0.5, size=(N, 12))
    gross = CELL_T * (sims * PRICE - COST).sum(axis=0)
    for lam in (1.0, 0.0):
        kwargs = {"lambda_ev": lam, "alpha": 0.25, "mip": EXACT, "method": method}
        risk = mp.select_stopes_cvar(fw, rules, pool, graph, _econ(), model, {"au": sims}, **kwargs)
        assert risk.selected_ids.tolist() == [1]
        np.testing.assert_allclose(risk.scenario_values, gross - cost, rtol=0, atol=1e-6)
        assert risk.expected_value == pytest.approx(gross.mean() - cost, abs=1e-6)
        assert risk.cvar == pytest.approx(np.sort(gross)[:3].mean() - cost, abs=1e-6)
        assert risk.by_stope["value"].sum() == pytest.approx(risk.expected_value, abs=1e-6)
        # Without the cost either layout earns the gross value of the panel.
        base = mp.select_stopes_cvar(fw, free, pool_free, graph_free, _econ(), model, {"au": sims}, **kwargs)
        np.testing.assert_allclose(base.scenario_values, gross, rtol=0, atol=1e-6)
    front = mp.stope_cvar_frontier(
        fw, rules, pool, graph, _econ(), model, {"au": sims}, alpha=0.25, mip=EXACT, method=method
    )
    for point in front:
        paid = cost * len(point.selected_ids)
        np.testing.assert_allclose(point.scenario_values, gross - paid, rtol=0, atol=1e-6)


@pytest.mark.parametrize("objective", ["total_subject_to_cutoff", "net_above_cutoff"])
def test_a_stope_whose_margin_is_below_the_development_cost_is_rejected(objective):
    # Each 15 m stope has a positive gross value below the cost; the 30 m stope is above it.
    cutoff = 1.0
    gross = {
        "total_subject_to_cutoff": GROSS,
        "net_above_cutoff": N * CELL_T * (AU - cutoff) * PRICE,
    }[objective]
    cost = 0.75 * gross
    free = _rules(objective=objective, cutoff_grade=cutoff)
    rules = _rules(cost, objective=objective, cutoff_grade=cutoff)
    model, fw, pool, graph = _panel(rules)
    _, _, pool_free, _ = _panel(free)
    short_a, long, short_b = pool.candidates
    for c, c_free in zip((short_a, short_b), (pool_free.candidates[0], pool_free.candidates[2]), strict=True):
        assert 0.0 < c_free.value < cost
        assert c.reject_reasons == ("non_positive_value",)
        assert c.value == pytest.approx(0.5 * gross - cost, abs=1e-9)
    assert long.is_viable and long.value == pytest.approx(gross - cost, abs=1e-9)
    summary = pool.rejection_summary()
    assert (list(summary["reason"]), list(summary["count"])) == (["non_positive_value"], [2])
    # Mass and metal balance: the cost moves values only.
    for c, c_free in zip(pool.candidates, pool_free.candidates, strict=True):
        assert c.designed_tonnes + c.skin_tonnes == c.diluted_tonnes == c_free.diluted_tonnes
        assert c.designed_metal + c.skin_metal == c.diluted_metal == c_free.diluted_metal
    assert graph.candidate_ids.tolist() == [1]
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model, mip=EXACT)
    assert sel.selected_ids.tolist() == [1]
    for table in (sel.by_stope, sel.by_level, sel.by_domain):
        assert float(table["diluted_tonnes"].sum()) == pytest.approx(N * CELL_T, abs=1e-9)
        assert float(table["diluted_metal"].sum()) == pytest.approx(N * CELL_T * AU, abs=1e-9)
    assert sel.by_stope["value"].sum() == pytest.approx(gross - cost, abs=1e-9)


def test_development_cost_validation_json_and_pickle():
    rules = _rules(150_000.0)
    for copy in (mp.StopeRules.from_json(rules.to_json()), pickle.loads(pickle.dumps(rules))):
        assert copy == rules and copy.stope_development_cost == 150_000.0
    assert rules != _rules()
    # JSON written before the field existed loads with no development cost.
    old = json.loads(rules.to_json())
    del old["stope_development_cost"]
    assert mp.StopeRules.from_json(json.dumps(old)) == _rules()
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(mp.InvalidInput, match="stope_development_cost"):
            _rules(bad)
