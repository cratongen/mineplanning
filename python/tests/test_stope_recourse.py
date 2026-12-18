"""L19: mill-or-waste recourse per realisation in the CVaR stope selection.

A blasted stope is milled in every realisation ("always_mill", the default), milled only when its
realised diluted grade meets the cut-off ("cutoff_waste"), or sent wherever it is worth more
("best_destination"). A stope sent to waste pays its mining cost and its development cost, and no
processing cost. The rule and the hand-calculated prices follow the SMP2026 proceedings, p606 to
p607: net price 36.6 per g/t, mining 34.27 and processing 25.82 per tonne, so the break-even
grade is 1.64 and the marginal grade 0.705.
"""

import itertools
import json
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks

P_NET, C_MINE, C_PROC = 36.6, 34.27, 25.82
RHO = 2.5
EXACT = mp.MipSettings(rel_gap=0.0, abs_gap=0.0)
WASTE_ROUTES = ("cutoff_waste", "best_destination")


def _econ(waste=C_MINE, **waste_kwargs):
    """The mill, with a waste destination of mining cost `waste` (None: no waste destination)."""
    dests = [
        mp.Destination(
            "mill",
            kind="process",
            grade_attr="pge",
            price=P_NET,
            mining_cost_per_t=C_MINE,
            processing_cost_per_t=C_PROC,
        )
    ]
    if waste is not None:
        dests.insert(0, mp.Destination("waste", kind="waste", mining_cost_per_t=waste, **waste_kwargs))
    return mp.EconomicModel(dests)


def _panel(sections, grade, econ, *, cutoff, width=4, du=10.0, length_m=None, cost=0.0, rib=1.0, **rules_kw):
    """(model, framework, rules, pool, graph) of a vertical panel, one level of two 5 m benches.

    `grade` is the grade of each section, the field the pool is generated on.
    """
    count, size = (width, sections, 2), (1.0, du, 5.0)
    n = int(np.prod(count))
    section = np.tile(np.repeat(np.arange(sections), width), 2)
    columns = {"density": np.full(n, RHO), "pge": np.asarray(grade, dtype=float)[section]}
    model = Blocks(count, size=size, columns=columns)
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=du,
        level_interval_m=10.0,
        cell_m=1.0,
        u_count=sections,
        v_count=1,
        w_count=width,
    )
    rules = mp.StopeRules(
        length_m=length_m or (du, du),
        true_width_m=(float(width), float(width)),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=cutoff,
        grade_attr="pge",
        stope_development_cost=cost,
        **rules_kw,
    )
    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=rib, sill_pillar_m=1.0)
    return model, fw, rules, pool, mp.build_pillar_conflicts(fw, rules, pool, pillars), section


def _one_stope(realised, econ, **kw):
    """A single stope of 1000 diluted tonnes and its (N, S) realisations of uniform grade."""
    model, fw, rules, pool, graph, _ = _panel(1, [5.0], econ, cutoff=4.0, **kw)
    (stope,) = pool.candidates
    assert stope.is_viable and stope.diluted_tonnes == 1000.0
    sims = np.tile(np.asarray(realised, dtype=float), (8, 1))
    return (fw, rules, pool, graph, econ, model, {"pge": sims})


def _ru_cvar(v, alpha):
    """Rockafellar-Uryasev lower-tail CVaR, maximizing over eta at every scenario value."""
    v = np.asarray(v, dtype=float)
    return max(eta - np.maximum(eta - v, 0.0).sum() / (alpha * len(v)) for eta in v)


def _route(recourse, tonnes, metal, cutoff, c_waste):
    """NumPy oracle: (milled mask, value before the development cost) of each stope and realisation."""
    mill = metal * P_NET - tonnes * (C_MINE + C_PROC)
    waste = -tonnes * c_waste
    milled = {
        "always_mill": np.ones(mill.shape, dtype=bool),
        "cutoff_waste": metal >= (cutoff - 1e-12) * tonnes,
        "best_destination": mill >= waste,
    }[recourse]
    return milled, np.where(milled, mill, waste)


@pytest.mark.parametrize("waste", [C_MINE, None], ids=["waste destination", "no waste destination"])
def test_two_realisations_by_hand(waste):
    # Grade 5.0 is milled: 1000 * (5.0 * 36.6 - 60.09) = 122,910. Grade 0.2 is below the cut-off
    # of 4.0: milled it loses 1000 * (0.2 * 36.6 - 60.09) = -52,770, as waste -1000 * 34.27.
    args = _one_stope([5.0, 0.2], _econ(waste))
    linear = mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT)
    assert linear.recourse == "always_mill"
    np.testing.assert_allclose(linear.scenario_values, [122_910.0, -52_770.0], rtol=0, atol=1e-9)
    assert linear.expected_value == pytest.approx(35_070.0, abs=1e-9)
    np.testing.assert_array_equal(linear.scenario_milled_tonnes, [1000.0, 1000.0])
    np.testing.assert_array_equal(linear.scenario_waste_tonnes, [0.0, 0.0])
    # The default is the linear rule, bit for bit.
    named = mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT, recourse="always_mill")
    assert named.scenario_values.tobytes() == linear.scenario_values.tobytes()
    assert named.by_stope["value"].tobytes() == linear.by_stope["value"].tobytes()

    for recourse in WASTE_ROUTES:
        sel = mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT, recourse=recourse)
        assert sel.recourse == recourse and sel.selected_ids.tolist() == [0]
        np.testing.assert_allclose(sel.scenario_values, [122_910.0, -34_270.0], rtol=0, atol=1e-9)
        assert sel.expected_value == pytest.approx(44_320.0, abs=1e-9)
        assert sel.cvar == pytest.approx(-34_270.0, abs=1e-9)
        np.testing.assert_array_equal(sel.scenario_milled_tonnes, [1000.0, 0.0])
        np.testing.assert_array_equal(sel.scenario_waste_tonnes, [0.0, 1000.0])
        np.testing.assert_allclose(sel.scenario_milled_metal, [5000.0, 0.0], rtol=0, atol=1e-9)
        # Reserves count the blasted rock; the value is the mean over the realisations.
        row = sel.by_stope
        assert row["diluted_tonnes"][0] == pytest.approx(1000.0, abs=1e-9)
        assert row["diluted_metal"][0] == pytest.approx(2600.0, abs=1e-9)
        assert row["value"][0] == pytest.approx(44_320.0, abs=1e-9)
        assert sel.by_level["value"].sum() == pytest.approx(44_320.0, abs=1e-9)


def test_three_realisations_separate_the_rules_and_the_stope_pays_its_development_either_way():
    # Grade 1.0 sits between the marginal grade 0.705 and the cut-off 4.0: the cut-off rule
    # wastes it, the best destination mills it at a loss smaller than the mining cost.
    dev, opening, c_waste = 7_000.0, 3_000.0, 30.0
    args = _one_stope([5.0, 1.0, 0.2], _econ(c_waste), cost=dev)
    want = {
        "always_mill": ([122_910.0, -23_490.0, -52_770.0], [1000.0, 1000.0, 1000.0]),
        "cutoff_waste": ([122_910.0, -30_000.0, -30_000.0], [1000.0, 0.0, 0.0]),
        "best_destination": ([122_910.0, -23_490.0, -30_000.0], [1000.0, 1000.0, 0.0]),
    }
    got = {}
    for recourse, (gross, milled) in want.items():
        sel = mp.select_stopes_cvar(
            *args, lambda_ev=1.0, mip=EXACT, recourse=recourse, level_opening_costs={0: opening}
        )
        assert sel.selected_ids.tolist() == [0]
        np.testing.assert_allclose(sel.scenario_values, np.array(gross) - dev - opening, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(sel.scenario_milled_tonnes, milled)
        np.testing.assert_array_equal(sel.scenario_waste_tonnes, 1000.0 - np.array(milled))
        # Value balance: mill feed at the mill's prices, waste at its mining cost, one development.
        balance = (
            sel.scenario_milled_metal * P_NET
            - sel.scenario_milled_tonnes * (C_MINE + C_PROC)
            - sel.scenario_waste_tonnes * c_waste
            - dev
            - opening
        )
        np.testing.assert_allclose(sel.scenario_values, balance, rtol=0, atol=1e-9)
        assert sel.by_stope["value"].sum() - opening == pytest.approx(sel.expected_value, abs=1e-9)
        got[recourse] = sel.scenario_values
    assert (got["best_destination"] >= np.maximum(got["always_mill"], got["cutoff_waste"])).all()


def test_a_stope_below_the_cut_off_on_the_mean_is_selected_for_its_upside():
    # One realisation in four is rich. Milled every time the stope loses on the mean:
    # 1000 * (1.4 * 36.6 - 60.09) = -8,850. Wasted when poor it earns (122,910 - 3 * 34,270) / 4.
    args = _one_stope([5.0, 0.2, 0.2, 0.2], _econ())
    linear = mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT)
    assert linear.selected_ids.tolist() == [] and linear.expected_value == 0.0
    assert linear.scenario_milled_tonnes.tolist() == linear.scenario_waste_tonnes.tolist() == [0.0] * 4
    for recourse in WASTE_ROUTES:
        sel = mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT, recourse=recourse)
        assert sel.selected_ids.tolist() == [0]
        assert sel.expected_value == pytest.approx(5_025.0, abs=1e-9)
        # The stope's mean grade is below the cut-off that its rich realisation clears.
        assert sel.by_stope["diluted_grade"][0] == pytest.approx(1.4, abs=1e-12)
        assert args[1].cutoff_grade == 4.0
        # A selection on the tail alone leaves it: its worst realisation loses the mining cost.
        assert (
            mp.select_stopes_cvar(*args, lambda_ev=0.0, mip=EXACT, recourse=recourse).selected_ids.size == 0
        )


def _strike_panel():
    """Six sections along strike with windows of one to three sections, and seeded realisations."""
    c_waste, cutoff, dev, opening, s = 30.0, 2.0, 20_000.0, 50_000.0, 12
    econ = _econ(c_waste)
    # The pool comes from an optimistic field, so shapes that are marginal on the mean stay in.
    model, fw, rules, pool, graph, section = _panel(
        6,
        [3.6, 2.9, 2.5, 3.2, 2.7, 4.0],
        econ,
        cutoff=cutoff,
        width=6,
        du=15.0,
        length_m=(15.0, 45.0),
        cost=dev,
        rib=10.0,
    )
    assert len(pool.candidates) == 15 and all(c.is_viable for c in pool.candidates)
    rng = np.random.default_rng(20261217)
    base = np.array([3.0, 2.2, 1.9, 2.6, 2.1, 3.4])
    sims = (base[:, None] * rng.lognormal(mean=-0.5, sigma=1.0, size=(6, s)))[section]
    # Oracle: tonnes and metal of every candidate in every realisation from its exact fractions.
    cell_t = 1.0 * 15.0 * 5.0 * RHO
    phi = np.zeros((15, section.size))
    for m, c in enumerate(pool.candidates):
        nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
        phi[m, nodes] = diluted
    tonnes = np.repeat((phi * cell_t).sum(axis=1)[:, None], s, axis=1)
    metal = (phi * cell_t) @ sims
    masks = ((np.arange(1 << 15)[:, None] >> np.arange(15)) & 1).astype(bool)
    ok = np.ones(len(masks), dtype=bool)
    for i, j in graph.edges:
        ok &= ~(masks[:, i] & masks[:, j])
    feasible = masks[ok]
    args = (fw, rules, pool, graph, econ, model, {"pge": sims})
    return args, (tonnes, metal, feasible), (c_waste, cutoff, dev, opening)


@pytest.mark.parametrize("recourse", ["always_mill", *WASTE_ROUTES])
def test_coupled_and_benders_reach_the_brute_force_optimum_and_the_tonnes_balance(recourse):
    args, (tonnes, metal, feasible), (c_waste, cutoff, dev, opening) = _strike_panel()
    alpha = 0.25
    milled, gross = _route(recourse, tonnes, metal, cutoff, c_waste)
    # Every conflict-free subset by brute force; a non-empty one opens the level.
    totals = feasible.astype(float) @ (gross - dev) - opening * feasible.any(axis=1)[:, None]
    ev = totals.mean(axis=1)
    cv = np.array([_ru_cvar(t, alpha) for t in totals])
    for lam in (1.0, 0.5, 0.0):
        best = (lam * ev + (1.0 - lam) * cv).max()
        runs = {}
        for method in ("coupled", "benders"):
            sel = mp.select_stopes_cvar(
                *args,
                lambda_ev=lam,
                alpha=alpha,
                mip=EXACT,
                method=method,
                recourse=recourse,
                level_opening_costs={0: opening},
            )
            runs[method] = sel
            assert sel.report.status == "optimal" and sel.recourse == recourse
            assert lam * sel.expected_value + (1.0 - lam) * sel.cvar == pytest.approx(best, abs=1e-6)
            assert sel.report.incumbent == pytest.approx(best, abs=1e-6)
            ids = sel.selected_ids.tolist()
            paid = dev * len(ids) + opening * bool(ids)
            np.testing.assert_allclose(sel.scenario_values, gross[ids].sum(axis=0) - paid, rtol=0, atol=1e-6)
            assert sel.cvar == pytest.approx(_ru_cvar(sel.scenario_values, alpha), abs=1e-6)
            # Mass balance: in every realisation the mill feed and the waste are the blasted tonnes.
            blasted = tonnes[ids].sum(axis=0)
            np.testing.assert_allclose(
                sel.scenario_milled_tonnes, (tonnes[ids] * milled[ids]).sum(axis=0), atol=1e-6
            )
            np.testing.assert_allclose(
                sel.scenario_milled_metal, (metal[ids] * milled[ids]).sum(axis=0), atol=1e-6
            )
            np.testing.assert_allclose(
                sel.scenario_milled_tonnes + sel.scenario_waste_tonnes, blasted, rtol=1e-12, atol=0
            )
            for table in (sel.by_stope, sel.by_level, sel.by_domain):
                assert sel.scenario_milled_tonnes.mean() + sel.scenario_waste_tonnes.mean() == pytest.approx(
                    table["diluted_tonnes"].sum(), rel=1e-12
                )
                assert table["diluted_metal"].sum() == pytest.approx(metal[ids].mean(axis=1).sum(), rel=1e-12)
            # Value balance, per realisation and on the stope table.
            balance = (
                sel.scenario_milled_metal * P_NET
                - sel.scenario_milled_tonnes * (C_MINE + C_PROC)
                - sel.scenario_waste_tonnes * c_waste
                - paid
            )
            np.testing.assert_allclose(sel.scenario_values, balance, rtol=0, atol=1e-6)
            np.testing.assert_allclose(
                sel.by_stope["value"], (gross[ids] - dev).mean(axis=1), rtol=0, atol=1e-6
            )
            assert sel.by_level["value"].sum() - opening * bool(ids) == pytest.approx(
                sel.expected_value, abs=1e-6
            )
        a, b = runs["coupled"], runs["benders"]
        assert b.selected_ids.tolist() == a.selected_ids.tolist()
        assert b.report.bound == pytest.approx(a.report.bound, abs=1e-6)
        assert (b.expected_value, b.cvar) == pytest.approx((a.expected_value, a.cvar), abs=1e-6)
        if lam == 1.0 and recourse != "always_mill":
            # The instance routes both ways, and the two waste rules differ on it.
            other = _route(WASTE_ROUTES[recourse == "cutoff_waste"], tonnes, metal, cutoff, c_waste)[0]
            assert 0.0 < a.scenario_waste_tonnes.sum() and 0.0 < a.scenario_milled_tonnes.sum()
            assert (milled != other).any()


def test_the_best_destination_is_worth_at_least_the_other_two_rules():
    args, (tonnes, metal, _), (c_waste, cutoff, _, _) = _strike_panel()
    gross = {r: _route(r, tonnes, metal, cutoff, c_waste)[1] for r in ("always_mill", *WASTE_ROUTES)}
    assert (gross["best_destination"] >= np.maximum(gross["always_mill"], gross["cutoff_waste"])).all()
    # The cut-off 2.0 is above the marginal grade, so the cut-off rule wastes stopes worth milling.
    assert (gross["cutoff_waste"] < gross["always_mill"]).any() and (
        gross["cutoff_waste"] > gross["always_mill"]
    ).any()
    value = {
        r: mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT, recourse=r).expected_value for r in gross
    }
    assert value["best_destination"] >= max(value["always_mill"], value["cutoff_waste"]) - 1e-6
    assert value["best_destination"] > value["always_mill"]


@pytest.mark.parametrize("recourse", WASTE_ROUTES)
def test_the_frontier_trades_the_routed_values(recourse):
    args, _, _ = _strike_panel()
    kwargs = {"alpha": 0.25, "mip": EXACT, "recourse": recourse}
    front = mp.stope_cvar_frontier(*args, **kwargs)
    assert len(front) >= 2
    for p in front:
        assert p.recourse == recourse
        assert p.cvar == pytest.approx(_ru_cvar(p.scenario_values, 0.25), abs=1e-6)
        assert p.scenario_values.mean() == pytest.approx(p.expected_value, abs=1e-6)
        assert p.by_stope["value"].sum() == pytest.approx(p.expected_value, abs=1e-6)
        np.testing.assert_allclose(
            p.scenario_milled_tonnes + p.scenario_waste_tonnes, p.by_stope["diluted_tonnes"].sum(), rtol=1e-12
        )
    assert all(a.cvar < b.cvar and a.expected_value > b.expected_value for a, b in itertools.pairwise(front))
    top = mp.select_stopes_cvar(*args, lambda_ev=1.0, **kwargs)
    assert front[0].expected_value == pytest.approx(top.expected_value, abs=1e-6)
    cuts = mp.stope_cvar_frontier(*args, method="benders", **kwargs)
    assert [p.selected_ids.tolist() for p in cuts] == [p.selected_ids.tolist() for p in front]
    # A linear frontier is another one.
    linear = mp.stope_cvar_frontier(*args, alpha=0.25, mip=EXACT)
    assert all(p.recourse == "always_mill" for p in linear)
    assert linear[0].expected_value != pytest.approx(front[0].expected_value, abs=1e-6)


def test_recourse_validation_json_and_pickle():
    args = _one_stope([5.0, 0.2], _econ())
    for call in (mp.select_stopes_cvar, mp.stope_cvar_frontier):
        with pytest.raises(mp.InvalidInput, match="recourse"):
            call(*args, recourse="waste")
    # The excess-metal objective holds no cost, so it cannot price a waste route.
    excess = _one_stope([5.0, 0.2], _econ(), objective="net_above_cutoff")
    assert mp.select_stopes_cvar(*excess, mip=EXACT).recourse == "always_mill"
    # A waste cost read from a block attribute has no single value per stope.
    by_block = _one_stope([5.0, 0.2], _econ(cost_per_t_attr="haul"))
    assert mp.select_stopes_cvar(*by_block, lambda_ev=1.0, mip=EXACT).selected_ids.tolist() == [0]
    for recourse in WASTE_ROUTES:
        with pytest.raises(mp.InvalidInput, match="total_subject_to_cutoff"):
            mp.select_stopes_cvar(*excess, recourse=recourse)
        with pytest.raises(mp.InvalidInput, match="block attribute"):
            mp.select_stopes_cvar(*by_block, recourse=recourse)
        # A waste destination left at its default cost of 0 would blast the stope for free.
        with pytest.raises(mp.InvalidInput, match="mining_cost_per_t"):
            mp.select_stopes_cvar(*_one_stope([5.0, 0.2], _econ(0.0)), recourse=recourse)

    sel = mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT, recourse="cutoff_waste")
    for copy in (mp.StopeSelectionResult.from_json(sel.to_json()), pickle.loads(pickle.dumps(sel))):
        assert copy == sel and copy.recourse == "cutoff_waste"
        np.testing.assert_array_equal(copy.scenario_waste_tonnes, sel.scenario_waste_tonnes)
    assert sel != mp.select_stopes_cvar(*args, lambda_ev=1.0, mip=EXACT)
    # JSON written before the fields existed loads as a selection that mills every stope.
    old = json.loads(sel.to_json())
    for key in ("recourse", "scenario_milled_tonnes", "scenario_waste_tonnes", "scenario_milled_metal"):
        del old[key]
    loaded = mp.StopeSelectionResult.from_json(json.dumps(old))
    assert loaded.recourse == "always_mill" and loaded.scenario_milled_tonnes.size == 0
    # A deterministic selection has no realisations to route, and its JSON keeps its keys.
    fw, rules, pool, graph, econ, model, _ = args
    det = mp.select_stopes(fw, rules, pool, graph, econ, model, mip=EXACT)
    assert det.recourse == "always_mill" and det.scenario_milled_tonnes.size == 0
    assert "recourse" not in json.loads(det.to_json())
