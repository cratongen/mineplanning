"""L22: one stope layout per grade realisation, and fixed layouts totalled in every realisation.

`solve_realisation_stopes` runs candidate generation, pillar conflicts and the exact selection on
each realisation; `stope_risk_profile` cuts a fixed layout out of each realisation. The model is a
seeded synthetic vein of three levels with ten realisations of grade and density. The use follows
Elkington and Santos, SMP2026 proceedings, p254 to p256: inventory by level over the ensemble.
"""

import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks

S = 10
COUNT, SIZE, ORIGIN = (22, 20, 32), (2.0, 2.0, 2.0), (0.0, 0.0, -2.0)
N = int(np.prod(COUNT))
CELL = float(np.prod(SIZE))
DIP = 70.0
COSTS = {0: 20_000.0, 1: 20_000.0, 2: 20_000.0}
EXACT = mp.MipSettings(rel_gap=0.0, abs_gap=0.0)
QS = (0.1, 0.5, 0.9)
LAYOUT_TOTALS = ("diluted_tonnes", "diluted_metal", "diluted_grade", "value")
PROFILE_TOTALS = (*LAYOUT_TOTALS, "milled_tonnes", "milled_metal")
PILLARS = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=3.0)


def _econ(processing=30.0):
    """The mill breaks even at (30 + processing) / 60 g/t and beats waste above processing / 60."""
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=30.0),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="au",
                price=60.0,
                mining_cost_per_t=30.0,
                processing_cost_per_t=processing,
            ),
        ]
    )


def _rules(cutoff=1.0):
    return mp.StopeRules(
        length_m=(8.0, 16.0),
        true_width_m=(2.0, 8.0),
        skins_m=(0.5, 0.5, 0.25, 0.25),
        cutoff_grade=cutoff,
        grade_attr="au",
        stope_development_cost=5_000.0,
    )


def _model(density, au):
    return Blocks(COUNT, size=SIZE, origin=ORIGIN, columns={"density": density, "au": au})


def _vein():
    """(N, S) density and gold grade: a 4 m vein dipping 70 degrees whose position across the
    framework changes by level and realisation, and whose grade by level, section and realisation."""
    rng = np.random.default_rng(20261217)
    shift = rng.uniform(-2.0, 2.0, size=(3, S))
    factor = rng.uniform(0.2, 1.8, size=(3, 10, S))
    b = np.arange(N)
    ix, iy, iz = b % COUNT[0], (b // COUNT[0]) % COUNT[1], b // (COUNT[0] * COUNT[1])
    u, v = 2.0 * iy + 1.0, 2.0 * iz - 1.0
    w = 2.0 * ix + 1.0 - 24.0 + v / np.tan(np.radians(DIP))
    inside = (v >= 0.0) & (v < 60.0)
    level = np.clip((v // 20.0).astype(int), 0, 2)
    section = (u // 4.0).astype(int)
    in_vein = inside[:, None] & (np.abs(w[:, None] - 8.0 - shift[level]) <= 2.0)
    base = np.array([3.0, 2.5, 3.5])[level]
    au = np.where(in_vein, base[:, None] * factor[level, section], 0.1)
    return rng.uniform(2.6, 3.0, size=(N, S)), au


@pytest.fixture(scope="module")
def case():
    density, au = _vein()
    fw = mp.StopeFramework.planar(
        _model(density[:, 0], au[:, 0]),
        origin=(24.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=DIP,
        section_spacing_m=4.0,
        level_interval_m=20.0,
        cell_m=1.0,
        u_count=10,
        v_count=3,
        w_count=16,
    )
    model = _model(density.mean(axis=1), au.mean(axis=1))
    real = {"au": au, "density": density}
    risk = mp.solve_realisation_stopes(
        fw, _rules(), PILLARS, _econ(), model, real, level_opening_costs=COSTS, mip=EXACT, quantiles=QS
    )
    return fw, model, real, risk


def _diluted_fractions(fw, rules, stopes):
    """Dense diluted fraction of every block inside the given stopes."""
    phi = np.zeros(N)
    for c in stopes:
        nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
        phi[nodes] += diluted
    return phi


def _cvar_layout(fw, model, real, *, cutoff, processing, recourse):
    """A CVaR layout on the candidates of the mean model, with the rules and economics it used."""
    rules, econ = _rules(cutoff), _econ(processing)
    rho, au = real["density"], real["au"]
    mean_rho = rho.mean(axis=1)
    etype = _model(mean_rho, (rho * au).sum(axis=1) / rho.sum(axis=1))
    pool = mp.generate_stope_candidates(fw, rules, econ, etype)
    graph = mp.build_pillar_conflicts(fw, rules, pool, PILLARS)
    sel = mp.select_stopes_cvar(
        fw,
        rules,
        pool,
        graph,
        econ,
        model,
        real,
        alpha=0.2,
        level_opening_costs=COSTS,
        mip=EXACT,
        recourse=recourse,
    )
    return sel, rules, econ


def test_each_realisation_matches_its_own_candidates_conflicts_and_selection(case):
    fw, _, real, risk = case
    rules, econ = _rules(), _econ()
    assert len(risk.results) == S
    layouts = set()
    for k, res in enumerate(risk.results):
        model_k = _model(real["density"][:, k], real["au"][:, k])
        pool = mp.generate_stope_candidates(fw, rules, econ, model_k)
        graph = mp.build_pillar_conflicts(fw, rules, pool, PILLARS)
        alone = mp.select_stopes(fw, rules, pool, graph, econ, model_k, level_opening_costs=COSTS, mip=EXACT)
        assert len(alone.selected_ids) > 0
        np.testing.assert_array_equal(res.selected_ids, alone.selected_ids)
        assert res.selected == alone.selected
        assert res.report.incumbent == alone.report.incumbent and res.report.bound == alone.report.bound
        assert res.report.gap_abs == 0.0 and res.report.status == "optimal"
        for table in ("by_stope", "by_level", "by_domain"):
            ours, theirs = getattr(res, table), getattr(alone, table)
            assert ours.column_names == theirs.column_names
            for name in ours.column_names:
                assert ours[name].tobytes() == theirs[name].tobytes(), (k, table, name)
        # Mass and metal balance of the layout against the blocks of its realisation.
        phi = _diluted_fractions(fw, rules, res.selected)
        tonnes = phi * CELL * real["density"][:, k]
        assert risk.by_realisation["diluted_tonnes"][k] == pytest.approx(tonnes.sum(), rel=1e-9)
        assert risk.by_realisation["diluted_metal"][k] == pytest.approx(
            (tonnes * real["au"][:, k]).sum(), rel=1e-9
        )
        layouts.add(tuple((c.level, c.u_start_idx, c.u_end_idx) for c in res.selected))
    assert len(layouts) > 1, "every realisation gave the same layout"


def test_inclusion_probability_is_the_frequency_over_the_realisations(case):
    fw, _, _, risk = case
    hits = np.zeros(N)
    for res in risk.results:
        hits += _diluted_fractions(fw, _rules(), res.selected) > 1e-9
    p = risk.inclusion_probability
    assert p.shape == (N,) and not p.flags.writeable
    assert ((p >= 0.0) & (p <= 1.0)).all()
    np.testing.assert_array_equal(p, hits / S)
    assert ((p > 0.0) & (p < 1.0)).any() and (p == 0.0).any()


def test_layout_tables_add_up_by_level_and_summarise_the_realisations(case):
    _, _, _, risk = case
    per, levels = risk.by_realisation, risk.level_by_realisation
    assert per.__minetypes__()["kind"] == "table" and len(per) == S and len(levels) == 3 * S
    np.testing.assert_array_equal(per["realisation"], np.arange(S))
    np.testing.assert_array_equal(levels["level"], np.repeat(np.arange(3), S))
    np.testing.assert_array_equal(levels["realisation"], np.tile(np.arange(S), 3))
    np.testing.assert_array_equal(risk.level_summary["level"], [0, 1, 2])
    np.testing.assert_array_equal(risk.quantiles, QS)
    for k, res in enumerate(risk.results):
        assert per["n_stopes"][k] == len(res.selected_ids)
        net = res.by_level["value"].sum() - res.by_level["opening_cost"].sum()
        assert per["value"][k] == pytest.approx(net, rel=1e-12)
    for name in ("n_stopes", "diluted_tonnes", "diluted_metal", "value"):
        np.testing.assert_allclose(levels[name].reshape(3, S).sum(axis=0), per[name], rtol=1e-12)
    np.testing.assert_allclose(per["diluted_grade"], per["diluted_metal"] / per["diluted_tonnes"], rtol=1e-12)
    for summary, by, rows in ((risk.summary, per, 1), (risk.level_summary, levels, 3)):
        for name in LAYOUT_TOTALS:
            x = by[name].reshape(rows, S)
            np.testing.assert_allclose(summary[f"{name}_mean"], x.mean(axis=1), rtol=1e-12)
            np.testing.assert_array_equal(summary[f"{name}_min"], x.min(axis=1))
            np.testing.assert_array_equal(summary[f"{name}_max"], x.max(axis=1))
            for q in QS:
                want = np.quantile(x, q, axis=1, method="inverted_cdf")
                np.testing.assert_array_equal(summary[f"{name}_p{round(100 * q)}"], want)
    assert risk.summary.units["diluted_tonnes_p50"] == "t" and risk.summary.units["value_mean"] == "currency"


@pytest.mark.parametrize(
    ("recourse", "cutoff", "processing"),
    [("always_mill", 1.0, 30.0), ("cutoff_waste", 1.8, 30.0), ("best_destination", 1.9, 80.0)],
)
def test_fixed_layout_balances_against_the_mean_model_and_follows_the_recourse(
    case, recourse, cutoff, processing
):
    fw, model, real, _ = case
    sel, rules, econ = _cvar_layout(fw, model, real, cutoff=cutoff, processing=processing, recourse=recourse)
    assert len(sel.selected_ids) >= 2
    prof = mp.stope_risk_profile(sel, econ, model, real, recourse=recourse, quantiles=QS)
    assert isinstance(prof, mp.StopeRiskProfile) and prof.summary is prof[0]

    # Level means against the exact diluted fractions on the mean density and the
    # tonnage-weighted mean grade.
    rho, au = real["density"], real["au"]
    mean_rho = rho.mean(axis=1)
    mean_au = (rho * au).sum(axis=1) / rho.sum(axis=1)
    lv = prof.level_summary
    np.testing.assert_array_equal(lv["level"], sel.by_level["level"])
    np.testing.assert_array_equal(lv["n_stopes"], sel.by_level["n_stopes"])
    for row, level in enumerate(lv["level"]):
        phi = _diluted_fractions(fw, rules, [c for c in sel.selected if c.level == level])
        tonnes = phi * CELL * mean_rho
        assert lv["diluted_tonnes_mean"][row] == pytest.approx(tonnes.sum(), rel=1e-9)
        assert lv["diluted_metal_mean"][row] == pytest.approx((tonnes * mean_au).sum(), rel=1e-9)
    np.testing.assert_allclose(lv["diluted_tonnes_mean"], sel.by_level["diluted_tonnes"], rtol=1e-9)
    np.testing.assert_allclose(lv["diluted_metal_mean"], sel.by_level["diluted_metal"], rtol=1e-9)

    # Stopes add up to levels and levels to the layout in every realisation.
    whole, by_level, by_stope = prof.by_realisation, prof.level_by_realisation, prof.stope_by_realisation
    n_levels, n_stopes = len(lv), len(sel.selected_ids)
    np.testing.assert_array_equal(prof.stope_summary["stope_id"], sel.selected_ids)
    stope_level = prof.stope_summary["level"]
    paid = sel.by_level["opening_cost"]
    for name in PROFILE_TOTALS:
        if name == "diluted_grade":
            continue
        levels = by_level[name].reshape(n_levels, S)
        np.testing.assert_allclose(levels.sum(axis=0), whole[name], rtol=1e-9, atol=1e-6)
        stopes = by_stope[name].reshape(n_stopes, S)
        for row, level in enumerate(lv["level"]):
            total = stopes[stope_level == level].sum(axis=0) - (paid[row] if name == "value" else 0.0)
            np.testing.assert_allclose(total, levels[row], rtol=1e-9, atol=1e-6)
    grade = by_stope["diluted_metal"] / by_stope["diluted_tonnes"]
    np.testing.assert_allclose(by_stope["diluted_grade"], grade, rtol=1e-12)

    # The realisations route each stope as the selection that chose the layout did.
    np.testing.assert_allclose(whole["value"], sel.scenario_values, rtol=1e-9)
    np.testing.assert_allclose(whole["milled_tonnes"], sel.scenario_milled_tonnes, rtol=1e-9)
    np.testing.assert_allclose(whole["milled_metal"], sel.scenario_milled_metal, rtol=1e-9)
    waste = whole["diluted_tonnes"] - whole["milled_tonnes"]
    np.testing.assert_allclose(waste, sel.scenario_waste_tonnes, rtol=1e-9, atol=1e-6)
    assert (waste > 0.0).any() == (recourse != "always_mill")
    assert prof.summary["value_mean"][0] == pytest.approx(sel.expected_value, rel=1e-9)
    for q in QS:
        want = np.quantile(whole["value"], q, method="inverted_cdf")
        assert prof.summary[f"value_p{round(100 * q)}"][0] == want


def test_cross_evaluation_of_the_per_realisation_layouts(case):
    _, model, real, risk = case
    econ = _econ()
    prof = mp.stope_risk_profile(risk, econ, model, real, quantiles=[0.5])
    assert len(prof.summary) == S and len(prof.by_realisation) == S * S
    np.testing.assert_array_equal(prof.by_realisation["layout"], np.repeat(np.arange(S), S))
    # Layout k on realisation k is the layout solve_realisation_stopes evaluated there.
    for name in LAYOUT_TOTALS:
        own = prof.by_realisation[name].reshape(S, S).diagonal()
        np.testing.assert_allclose(own, risk.by_realisation[name], rtol=1e-9)
    value = prof.by_realisation["value"].reshape(S, S)
    # One layout alone, and a sequence, give the rows they have among the ten.
    one = mp.stope_risk_profile(risk.results[3], econ, model, real, quantiles=[0.5])
    np.testing.assert_array_equal(one.by_realisation["value"], value[3])
    two = mp.stope_risk_profile(list(risk.results[2:4]), econ, model, real, quantiles=[0.5])
    np.testing.assert_array_equal(two.by_realisation["value"].reshape(2, S), value[2:4])
    # Realisations as (S, N), and density as a constant column.
    flat = {"au": real["au"].T}
    a = mp.stope_risk_profile(risk.results[3], econ, model, flat)
    b = mp.stope_risk_profile(risk.results[3], econ, model.columns["density"], {"au": real["au"]})
    np.testing.assert_array_equal(a.by_realisation["diluted_metal"], b.by_realisation["diluted_metal"])


def test_value_types_round_trip(case):
    _, _, _, risk = case
    back = mp.RealisationStopes.from_json(risk.to_json())
    assert back == risk and pickle.loads(pickle.dumps(risk)) == risk
    assert "10 realisations" in repr(risk)
    assert risk.results[0].rules == _rules()
    for table in (risk.summary, risk.level_summary):
        assert table.to_pyarrow().num_rows == len(table) if _has("pyarrow") else True


def _has(module):
    try:
        __import__(module)
    except ImportError:
        return False
    return True


def test_input_errors(case):
    fw, model, real, risk = case
    rules, econ = _rules(), _econ()
    solve = lambda *a, **kw: mp.solve_realisation_stopes(fw, rules, PILLARS, econ, *a, **kw)
    for qs in ([0.5, 0.5], [0.9, 0.1], [1.2], [[0.1, 0.5]]):
        with pytest.raises(mp.InvalidInput, match="quantiles"):
            solve(model, real, quantiles=qs)
        with pytest.raises(mp.InvalidInput, match="quantiles"):
            mp.stope_risk_profile(risk.results[0], econ, model, real, quantiles=qs)
    with pytest.raises(mp.InvalidInput, match="grade_realisations"):
        solve(model, {"cu": real["au"]})
    with pytest.raises(mp.InvalidInput, match="shape"):
        solve(model, {"au": real["au"][:-1]})
    with pytest.raises(mp.InvalidInput, match="PillarRules"):
        mp.solve_realisation_stopes(fw, rules, "pillar", econ, model, real)
    with pytest.raises(mp.InvalidInput, match="max_exclusion_fraction"):
        solve(model, real, exclusion=np.zeros(N))
    bad = real["au"].copy()
    bad[np.argmax(bad[:, 3] > 0.1), 3] = -1.0
    with pytest.raises(mp.InvalidInput, match="realisation 3"):
        solve(model, {**real, "au": bad})
    with pytest.raises(mp.InvalidInput, match="layout 0"):
        mp.stope_risk_profile(risk.results[0], econ, model, {**real, "au": bad})

    with pytest.raises(mp.InvalidInput, match="layouts"):
        mp.stope_risk_profile([], econ, model, real)
    with pytest.raises(mp.InvalidInput, match="layouts"):
        mp.stope_risk_profile([risk.results[0], "x"], econ, model, real)
    with pytest.raises(mp.InvalidInput, match="recourse"):
        mp.stope_risk_profile(risk.results[0], econ, model, real, recourse="stockpile")
    # A layout selected with caller-supplied fractions does not keep them.
    res = risk.results[0]
    model_0 = _model(real["density"][:, 0], real["au"][:, 0])
    pool = mp.generate_stope_candidates(fw, rules, econ, model_0)
    graph = mp.build_pillar_conflicts(fw, rules, pool, PILLARS)
    fractions = {}
    for c in pool.candidates:
        nodes, core, diluted = mp.stope_block_fractions(fw, rules, c)
        dense = np.zeros((2, N))
        dense[0, nodes], dense[1, nodes] = core, diluted
        fractions[c.id] = (dense[0], dense[1])
    supplied = mp.select_stopes(fw, rules, pool, graph, econ, model_0, fractions=fractions, mip=EXACT)
    with pytest.raises(mp.InvalidInput, match="layout 1.*fractions"):
        mp.stope_risk_profile([res, supplied], econ, model, real)


def test_exclusion_and_domains_reach_the_candidates_of_every_realisation(case):
    fw, model, real, risk = case
    econ = _econ()
    # Excluding the first two sections removes every stope that starts there.
    b = np.arange(N)
    excluded = ((b // COUNT[0]) % COUNT[1]) < 4
    rules = mp.StopeRules(
        length_m=(8.0, 16.0),
        true_width_m=(2.0, 8.0),
        skins_m=(0.5, 0.5, 0.25, 0.25),
        cutoff_grade=1.0,
        grade_attr="au",
        stope_development_cost=5_000.0,
        max_exclusion_fraction=0.0,
    )
    kept = mp.solve_realisation_stopes(fw, rules, PILLARS, econ, model, real, exclusion=excluded, mip=EXACT)
    assert all(c.u_start_idx >= 2 for res in kept.results for c in res.selected)
    assert kept.inclusion_probability[excluded].max() == 0.0
    assert risk.inclusion_probability[excluded].max() > 0.0
    # Domain codes per realisation reach the candidates and split the reserves of each layout.
    # A stope of vein and wall rock holds two codes: rejected unless the rules allow both.
    domain = (real["au"] > 0.1).astype(np.int32)
    args = (PILLARS, econ, model, real)
    none = mp.solve_realisation_stopes(fw, _rules(), *args, domain=domain, mip=EXACT)
    assert all(len(res.selected_ids) == 0 for res in none.results)
    assert none.inclusion_probability.max() == 0.0 and none.summary["diluted_tonnes_max"][0] == 0.0
    both = mp.StopeRules(
        length_m=(8.0, 16.0),
        true_width_m=(2.0, 8.0),
        skins_m=(0.5, 0.5, 0.25, 0.25),
        cutoff_grade=1.0,
        grade_attr="au",
        stope_development_cost=5_000.0,
        allowed_domains=[0, 1],
    )
    split = mp.solve_realisation_stopes(fw, both, *args, domain=domain, level_opening_costs=COSTS, mip=EXACT)
    for k, (res, own) in enumerate(zip(split.results, risk.results, strict=True)):
        np.testing.assert_array_equal(res.selected_ids, own.selected_ids)
        assert res.by_domain["domain"].tolist() == [0, 1]
        phi = _diluted_fractions(fw, both, res.selected) * CELL * real["density"][:, k]
        want = [phi[domain[:, k] == code].sum() for code in (0, 1)]
        np.testing.assert_allclose(res.by_domain["diluted_tonnes"], want, rtol=1e-9)
