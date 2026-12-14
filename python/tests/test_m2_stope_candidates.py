"""M2 acceptance checks from docs/design/M2-underground-frameworks-and-section-dp.md section 5.

Strike 0 puts the framework's u axis along grid +y and w (footwall to hangingwall, the dip
direction) along grid +x, so vertical frameworks line up with the blocks.
"""

import itertools
import math
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks


def _make_econ(price=60.0, mining=30.0, processing=30.0, recovery=1.0, scale=1.0):
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="au",
                price=price,
                recovery=recovery,
                grade_scale=scale,
                mining_cost_per_t=mining,
                processing_cost_per_t=processing,
            ),
        ]
    )


def _centres(origin, size, count):
    """Block centre coordinates (x, y, z), each a flat array in x-fastest order."""
    nx, ny, nz = count
    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    return [origin[k] + (idx.ravel() + 0.5) * size[k] for k, idx in enumerate((ix, iy, iz))]


def _planar(model, *, dip_deg=90.0, origin=(0.0, 0.0, 0.0), strike_deg=0.0, **lattice):
    return mp.StopeFramework.planar(model, origin=origin, strike_deg=strike_deg, dip_deg=dip_deg, **lattice)


def _brute_force(cell_t, cell_m, valid_pairs, u_0, n_u, weight):
    best_seq, best_val = None, -math.inf
    for seq in itertools.product(valid_pairs, repeat=n_u):
        if any(
            abs(seq[s][0] - seq[s - 1][0]) > 1 or abs(seq[s][1] - seq[s - 1][1]) > 1 for s in range(1, n_u)
        ):
            continue
        tot_t = sum(float(cell_t[f:h, u_0 + s].sum()) for s, (f, h) in enumerate(seq))
        tot_m = sum(float(cell_m[f:h, u_0 + s].sum()) for s, (f, h) in enumerate(seq))
        val = weight(tot_m, tot_t)
        if best_seq is None or val > best_val + 1e-13 * max(1.0, abs(best_val)):
            best_val, best_seq = val, seq
    return best_seq, best_val


def test_section_dp_matches_exhaustive_brute_force():
    nu, nw = 5, 6
    du, dw, h = 2.0, 1.0, 10.0
    rng = np.random.default_rng(202602)
    density = rng.uniform(2.6, 3.0, size=(1, nu, nw))
    au = rng.uniform(0.5, 4.5, size=(1, nu, nw))
    model = Blocks((nw, nu, 1), size=(dw, du, h), columns={"density": density.ravel(), "au": au.ravel()})
    fw = _planar(
        model, section_spacing_m=du, level_interval_m=h, cell_m=dw, u_count=nu, v_count=1, w_count=nw
    )
    econ = _make_econ(price=50.0, mining=50.0, processing=50.0)
    p_net, c_stope = 50.0, 100.0
    g_breakeven = econ.breakeven_cutoff("mill")
    assert g_breakeven == pytest.approx(2.0, rel=1e-15)

    w_min, w_max = 2.0, 4.0
    valid_pairs = [
        (i_f, i_h)
        for i_f in range(nw)
        for i_h in range(i_f + 1, nw + 1)
        if w_min - 1e-9 <= (i_h - i_f) * dw <= w_max + 1e-9
    ]
    cell_t = (density[0] * du * dw * h).T  # (nw, nu)
    cell_m = cell_t * au[0].T

    weights = {
        "net_above_cutoff": lambda m, t: (m - g_breakeven * t) * p_net,
        # At the break-even cut-off the dollar optimum always meets the cut-off.
        "total_subject_to_cutoff": lambda m, t: m * p_net - t * c_stope,
    }
    for obj_mode, weight in weights.items():
        rules = mp.StopeRules(
            length_m=(2 * du, 5 * du),
            true_width_m=(w_min, w_max),
            skins_m=(0.0, 0.0, 0.0, 0.0),
            cutoff_grade=g_breakeven,
            grade_attr="au",
            wall_step_cells=1,
            objective=obj_mode,
        )
        pool = mp.generate_stope_candidates(fw, rules, econ, model)
        by_window = {(c.u_start_idx, c.u_end_idx - c.u_start_idx): c for c in pool.candidates}
        checked = 0
        for u_0 in range(nu):
            for n_u in (2, 3, 4, 5):
                if u_0 + n_u > nu:
                    continue
                cand = by_window[(u_0, n_u)]
                best_seq, best_val = _brute_force(cell_t, cell_m, valid_pairs, u_0, n_u, weight)
                expected_walls = np.array([[f * dw, h_ * dw] for (f, h_) in best_seq])
                np.testing.assert_allclose(cand.walls, expected_walls, atol=1e-12)
                assert cand.value == pytest.approx(best_val, abs=1e-12 * max(1.0, abs(best_val)))
                checked += 1
        assert checked == 10

    # A cut-off above break-even where the dollar optimum (mu = 0) misses g_c but a
    # cut-off-feasible path exists: the multiplier search returns a feasible stope worth at
    # least the excess-metal surrogate's path (mu -> infinity).
    nu_l, nw_l = 3, 4
    rho_l = np.full((1, nu_l, nw_l), 2.5)
    # Rows are w cells, columns are sections. At break-even the wide pair (0, 4) wins every section
    # (diluted grade 2.65); the narrow pair (1, 3) carries 2.85 to 3.1.
    au_l = np.array(
        [
            [2.2, 2.25, 2.55],
            [3.1, 2.85, 2.95],
            [3.1, 2.85, 2.95],
            [2.2, 2.25, 2.55],
        ]
    ).T[None]
    model_l = Blocks(
        (nw_l, nu_l, 1), size=(dw, du, h), columns={"density": rho_l.ravel(), "au": au_l.ravel()}
    )
    fw_l = _planar(
        model_l, section_spacing_m=du, level_interval_m=h, cell_m=dw, u_count=nu_l, v_count=1, w_count=nw_l
    )
    g_c_high = 2.70

    def candidate(cutoff, objective):
        rules = mp.StopeRules(
            length_m=(3 * du, 3 * du),
            true_width_m=(2.0, 4.0),
            skins_m=(0.0, 0.0, 0.0, 0.0),
            cutoff_grade=cutoff,
            grade_attr="au",
            wall_step_cells=1,
            objective=objective,
        )
        return mp.generate_stope_candidates(fw_l, rules, econ, model_l).candidates[0]

    assert candidate(g_breakeven, "total_subject_to_cutoff").diluted_grade < g_c_high
    cand_inf = candidate(g_c_high, "net_above_cutoff")
    val_inf_dollars = cand_inf.diluted_metal * p_net - cand_inf.diluted_tonnes * c_stope
    cand_lag = candidate(g_c_high, "total_subject_to_cutoff")
    assert cand_lag.is_viable
    assert cand_lag.diluted_grade >= g_c_high - 1e-12
    assert cand_lag.value > val_inf_dollars + 1.0


def _dipping_slab(dip_deg, ore_w, *, nu=2, du=2.0, h=10.0, x_range=(-20.0, 12.0), step=0.5):
    """Blocks of `step` metres holding grade 5 where the planar lattice coordinate w of the
    block centre (strike 0, origin at 0) lies in `ore_w`, and 0 elsewhere."""
    origin = (x_range[0], 0.0, 0.0)
    size = (step, du, step)
    count = (round((x_range[1] - x_range[0]) / step), nu, round(h / step))
    x, _, z = _centres(origin, size, count)
    w = x + z / math.tan(math.radians(dip_deg))
    au = np.where((w >= ore_w[0]) & (w < ore_w[1]), 5.0, 0.0)
    columns = {"density": np.full(au.size, 2.8), "au": au}
    return Blocks(count, size=size, origin=origin, columns=columns)


def test_true_thickness_planar_vs_model_derived():
    nu, nw = 2, 10
    du, dw, h = 2.0, 1.0, 10.0
    econ = _make_econ(price=60.0, mining=20.0, processing=20.0)
    lattice = {"section_spacing_m": du, "level_interval_m": h, "cell_m": dw, "u_count": nu, "v_count": 1}

    # 1. Planar framework dipping 30 degrees (sin 30 = 0.5): a 6 m horizontal span is 3 m true.
    model_6m = _dipping_slab(30.0, (2.0, 8.0))
    fw_30 = _planar(model_6m, dip_deg=30.0, w_count=nw, **lattice)
    rules_3m = mp.StopeRules(
        length_m=(4.0, 4.0),
        true_width_m=(3.0, 3.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=2.0,
        grade_attr="au",
    )
    cand_3m = mp.generate_stope_candidates(fw_30, rules_3m, econ, model_6m).candidates[0]
    np.testing.assert_allclose(cand_3m.walls[:, 1] - cand_3m.walls[:, 0], 6.0, atol=1e-12)
    np.testing.assert_allclose(cand_3m.true_widths, 3.0, atol=1e-12)

    # With W_min = 4 m only 8 m horizontal spans qualify: the 6 m slab is diluted below
    # cut-off, and an 8 m slab passes with true width 4 m.
    rules_4m = mp.StopeRules(
        length_m=(4.0, 4.0),
        true_width_m=(4.0, 4.5),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=4.5,
        grade_attr="au",
    )
    cand_6m = mp.generate_stope_candidates(fw_30, rules_4m, econ, model_6m).candidates[0]
    assert not cand_6m.is_viable
    assert "below_cutoff" in cand_6m.reject_reasons
    model_8m = _dipping_slab(30.0, (1.0, 9.0))
    cand_8m = mp.generate_stope_candidates(fw_30, rules_4m, econ, model_8m).candidates[0]
    assert cand_8m.is_viable
    np.testing.assert_allclose(cand_8m.walls[:, 1] - cand_8m.walls[:, 0], 8.0, atol=1e-12)
    np.testing.assert_allclose(cand_8m.true_widths, 4.0, atol=1e-12)

    # 2. Model-derived framework: a normal span of 4 m is 4 m true at any dip.
    origin, size, count = (0.0, -20.0, -20.0), (du, 0.5, 0.5), (nu, 90, 90)
    _, y, z = _centres(origin, size, count)
    rules_md = mp.StopeRules(
        length_m=(4.0, 4.0),
        true_width_m=(4.0, 4.5),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=2.0,
        grade_attr="au",
    )
    centre = np.array([0.0, 5.0, 5.0])
    for dip_deg in (25.0, 45.0, 70.0, 90.0):
        rad = math.radians(dip_deg)
        normal = np.array([0.0, math.sin(rad), math.cos(rad)])
        distance = (y - centre[1]) * normal[1] + (z - centre[2]) * normal[2]
        au = np.where(np.abs(distance) <= 2.0, 5.0, 0.0)
        model_md = Blocks(
            count, size=size, origin=origin, columns={"density": np.full(au.size, 2.8), "au": au}
        )
        coords = np.array([[1.0, 5.0, 5.0], [3.0, 5.0, 5.0]])
        fw_md = mp.StopeFramework.model_derived(
            model_md,
            mid_surface_coords=coords,
            mid_surface_normals=np.tile(normal, (nu, 1)),
            w_count=nw,
            **lattice,
        )
        cand_md = mp.generate_stope_candidates(fw_md, rules_md, econ, model_md).candidates[0]
        assert cand_md.is_viable, (dip_deg, cand_md.reject_reasons)
        np.testing.assert_allclose(cand_md.walls, [[3.0, 7.0]] * nu, atol=1e-12)
        np.testing.assert_allclose(cand_md.true_widths, 4.0, atol=1e-12)

    # 3. Dips at or outside 0 and 180 degrees raise InvalidInput.
    for bad_dip in (0.0, 180.0, -10.0, 195.0):
        with pytest.raises(mp.InvalidInput, match="dip_deg"):
            _planar(model_6m, dip_deg=bad_dip, w_count=nw, **lattice)


def test_dilution_skin_mass_and_metal_balance():
    du, step, dz = 2.0, 1.0, 5.0
    nu, nw, level_h, v_count = 10, 16, 10.0, 3
    dip = 75.0
    rng = np.random.default_rng(404)
    # Margins hold the skins: 0.4 m of roof and floor and 0.5 / sin(75) m on the walls, plus the
    # 30 * cot(75) = 8.04 m the lattice leans toward the footwall at the top level.
    origin, size, count = (-12.0, 0.0, -5.0), (step, du, dz), (32, nu, 8)
    x, _, z = _centres(origin, size, count)
    w = x + z / math.tan(math.radians(dip))
    density = rng.uniform(2.65, 2.95, size=x.size)
    au = rng.uniform(0.3, 0.8, size=x.size)  # low-grade halo
    vein = (w >= 6.0) & (w < 10.0)
    au[vein] = rng.uniform(5.0, 8.0, size=int(vein.sum()))
    model = Blocks(count, size=size, origin=origin, columns={"density": density, "au": au})
    fw = _planar(
        model,
        dip_deg=dip,
        section_spacing_m=du,
        level_interval_m=level_h,
        cell_m=1.0,
        u_count=nu,
        v_count=v_count,
        w_count=nw,
    )
    rules = mp.StopeRules(
        length_m=(4.0, 8.0),
        true_width_m=(2.5, 4.0),
        skins_m=(0.5, 0.5, 0.4, 0.4),
        cutoff_grade=2.0,
        grade_attr="au",
        wall_step_cells=1,
    )
    econ = _make_econ(price=65.0, mining=35.0, processing=25.0, recovery=0.92)
    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    assert len(pool.viable_candidates) > 0
    for c in pool.candidates:
        assert c.walls.shape == (c.u_end_idx - c.u_start_idx, 2), c.reject_reasons
        assert abs(c.designed_tonnes + c.skin_tonnes - c.diluted_tonnes) <= 1e-12 * c.diluted_tonnes
        assert abs(c.designed_metal + c.skin_metal - c.diluted_metal) <= 1e-12 * max(1.0, c.diluted_metal)
        assert c.diluted_grade == pytest.approx(c.diluted_metal / c.diluted_tonnes, rel=1e-12)
        assert c.skin_metal > 0.0
        assert np.all((c.true_widths >= 2.5 - 1e-9) & (c.true_widths <= 4.0 + 1e-9))

    # Tonnes against the block model: a vertical framework on whole blocks reads each block
    # once, so designed plus skin tonnes equal the density times the volume it covers.
    origin_v, size_v, count_v = (-1.0, 0.0, -5.0), (1.0, du, 5.0), (12, nu, 4)
    x_v, _, _ = _centres(origin_v, size_v, count_v)
    z_v = _centres(origin_v, size_v, count_v)[2]
    in_level = (z_v > 0.0) & (z_v < 10.0)
    au_v = np.where((x_v >= 3.0) & (x_v < 7.0) & in_level, 6.0, 0.0)
    rho_v = rng.uniform(2.65, 2.95, size=x_v.size)
    model_v = Blocks(count_v, size=size_v, origin=origin_v, columns={"density": rho_v, "au": au_v})
    fw_v = _planar(
        model_v, section_spacing_m=du, level_interval_m=level_h, cell_m=1.0, u_count=nu, v_count=1, w_count=10
    )
    rules_v = mp.StopeRules(
        length_m=(du * nu, du * nu),
        true_width_m=(4.0, 4.0),
        skins_m=(0.5, 0.5, 5.0, 5.0),
        cutoff_grade=2.0,
        grade_attr="au",
        wall_step_cells=1,
    )
    (c,) = mp.generate_stope_candidates(fw_v, rules_v, econ, model_v).candidates
    np.testing.assert_allclose(c.walls, [[3.0, 7.0]] * nu, atol=1e-12)
    rock = rho_v * 1.0 * du * 5.0
    shell = (x_v >= 2.0) & (x_v < 8.0)
    span = (x_v >= 3.0) & (x_v < 7.0)
    core = span & in_level
    assert c.designed_tonnes == pytest.approx(rock[core].sum(), rel=1e-12)
    # Wall skins cover half of the blocks at x 2-3 and 7-8 over the level; roof and floor skins cover
    # the core span one block above and below.
    walls = shell & ~span & in_level
    assert c.skin_tonnes == pytest.approx(0.5 * rock[walls].sum() + rock[span & ~in_level].sum(), rel=1e-12)
    assert c.skin_metal == pytest.approx(0.0, abs=1e-9)
    # With a barren halo the diluted grade is the designed grade scaled by the tonnage ratio.
    g_designed = c.designed_metal / c.designed_tonnes
    assert c.diluted_grade == pytest.approx(g_designed * c.designed_tonnes / c.diluted_tonnes, rel=1e-12)
    assert c.designed_metal == pytest.approx((rock * au_v)[core].sum(), rel=1e-12)


def test_skins_outside_the_model_reject_the_shape():
    # The lattice fills the model exactly, so any footwall or hangingwall skin leaves it.
    model = Blocks(
        (4, 3, 1), size=(1.0, 2.0, 10.0), columns={"density": np.full(12, 2.8), "au": np.full(12, 5.0)}
    )
    fw = _planar(
        model, section_spacing_m=2.0, level_interval_m=10.0, cell_m=1.0, u_count=3, v_count=1, w_count=4
    )
    rules = mp.StopeRules(
        length_m=(6.0, 6.0),
        true_width_m=(1.0, 4.0),
        skins_m=(0.5, 0.0, 0.0, 0.0),
        cutoff_grade=2.0,
        grade_attr="au",
    )
    (c,) = mp.generate_stope_candidates(fw, rules, _make_econ(), model).candidates
    # Pairs starting at the footwall edge are dropped; the others still yield a stope.
    assert c.is_viable and np.all(c.walls[:, 0] >= 1.0)
    rules_all_out = mp.StopeRules(
        length_m=(6.0, 6.0),
        true_width_m=(1.0, 4.0),
        skins_m=(0.0, 0.0, 1.0, 0.0),
        cutoff_grade=2.0,
        grade_attr="au",
    )
    (c,) = mp.generate_stope_candidates(fw, rules_all_out, _make_econ(), model).candidates
    assert c.reject_reasons == ("evaluation_failed",)


def test_multi_reason_rejection_accumulation_and_lattice_bound():
    # 1. One candidate fails below_cutoff, non_positive_value, and waste_fraction_exceeded together.
    nu, nw = 3, 4
    du, dw, h = 2.0, 1.0, 10.0
    count = (nw + 2, nu, 1)
    n = count[0] * nu
    model_low = Blocks(
        count,
        size=(dw, du, h),
        origin=(-1.0, 0.0, 0.0),
        columns={"density": np.full(n, 2.7), "au": np.full(n, 0.5)},
    )
    fw_low = _planar(
        model_low, section_spacing_m=du, level_interval_m=h, cell_m=dw, u_count=nu, v_count=1, w_count=nw
    )
    rules_low = mp.StopeRules(
        length_m=(6.0, 6.0),
        true_width_m=(2.0, 3.0),
        skins_m=(0.2, 0.2, 0.0, 0.0),
        cutoff_grade=2.5,
        grade_attr="au",
        max_waste_fraction=0.25,
    )
    econ = _make_econ(price=50.0, mining=50.0, processing=50.0)
    pool_low = mp.generate_stope_candidates(fw_low, rules_low, econ, model_low)
    (cand,) = pool_low.candidates
    assert not cand.is_viable
    for code in ("below_cutoff", "non_positive_value", "waste_fraction_exceeded"):
        assert code in cand.reject_reasons
    summary = pool_low.rejection_summary()
    summary_reasons = set(summary["reason"].tolist())
    for code in ("below_cutoff", "non_positive_value", "waste_fraction_exceeded"):
        assert code in summary_reasons
    assert np.all(summary["count"] == 1)

    # 2. Lattice resolution bound on a Gaussian grade profile across w,
    # g(w) = 5 exp(-((w - 10) / 2.5)^2 / 2) over 20 m. Under net_above_cutoff with g_c = 1.5 the
    # continuous optimum mines where g(w) > g_c: [10 - a, 10 + a], a = 2.5 sqrt(2 ln(5 / 1.5)).
    total_w, du_g, h_g, rho_g, g_c_g, p_net_g = 20.0, 2.0, 10.0, 2.8, 1.5, 50.0
    econ_g = _make_econ(price=p_net_g, mining=37.5, processing=37.5)
    half_star = 2.5 * math.sqrt(2.0 * math.log(5.0 / g_c_g))
    w_fine = np.linspace(10.0 - half_star, 10.0 + half_star, 200001)
    g_fine = 5.0 * np.exp(-0.5 * ((w_fine - 10.0) / 2.5) ** 2)
    v_continuous_star = rho_g * du_g * h_g * float(np.trapezoid(g_fine - g_c_g, w_fine)) * p_net_g

    gaps, bounds = [], []
    for dw_step in (2.0, 1.0, 0.5):
        nw_step = round(total_w / dw_step)
        au_cells = np.zeros(nw_step)
        for c in range(nw_step):
            ws = np.linspace(c * dw_step, (c + 1) * dw_step, 1001)
            au_cells[c] = float(np.trapezoid(5.0 * np.exp(-0.5 * ((ws - 10.0) / 2.5) ** 2), ws) / dw_step)
        model_g = Blocks(
            (nw_step, 1, 1),
            size=(dw_step, du_g, h_g),
            columns={"density": np.full(nw_step, rho_g), "au": au_cells},
        )
        fw_g = _planar(
            model_g,
            section_spacing_m=du_g,
            level_interval_m=h_g,
            cell_m=dw_step,
            u_count=1,
            v_count=1,
            w_count=nw_step,
        )
        rules_g = mp.StopeRules(
            length_m=(du_g, du_g),
            true_width_m=(4.0, 10.0),
            skins_m=(0.0, 0.0, 0.0, 0.0),
            cutoff_grade=g_c_g,
            grade_attr="au",
            objective="net_above_cutoff",
        )
        cand_g = mp.generate_stope_candidates(fw_g, rules_g, econ_g, model_g).candidates[0]
        gap = abs(v_continuous_star - cand_g.value)
        assert gap < cand_g.lattice_bound_loss
        gaps.append(gap)
        bounds.append(cand_g.lattice_bound_loss)
    assert gaps[0] > gaps[1] > gaps[2]
    assert bounds[0] > bounds[1] > bounds[2]


def test_serialization_pickling_tables_and_domains():
    nu, nw = 4, 6
    count = (nw + 6, nu, 3)
    origin, size = (-4.0, 0.0, -10.0), (1.0, 2.0, 10.0)
    n = int(np.prod(count))
    _, y, _ = _centres(origin, size, count)
    density = np.full(n, 2.8)
    au = np.full(n, 4.0)
    domain = np.where(y < 4.0, 1, 2).astype(np.int32)
    model = Blocks(count, size=size, origin=origin, columns={"density": density, "au": au, "domain": domain})
    fw = _planar(
        model,
        dip_deg=80.0,
        section_spacing_m=2.0,
        level_interval_m=10.0,
        cell_m=1.0,
        u_count=nu,
        v_count=1,
        w_count=nw,
    )
    rules = mp.StopeRules(
        length_m=(4.0, 8.0),
        true_width_m=(2.0, 4.0),
        skins_m=(0.3, 0.3, 0.2, 0.2),
        cutoff_grade=2.0,
        grade_attr="au",
        allowed_domains=[1],
    )
    econ = _make_econ()
    pool = mp.generate_stope_candidates(fw, rules, econ, model)
    incompatible = {
        (c.u_start_idx, c.u_end_idx): "incompatible_domains" in c.reject_reasons for c in pool.candidates
    }
    # Sections 0 and 1 lie in domain 1; a window reaching section 2 enters domain 2.
    assert incompatible[(0, 2)] is False and incompatible[(0, 3)] is True and incompatible[(2, 4)] is True
    assert all(c.walls.shape[0] > 0 for c in pool.candidates)

    for obj in (fw, rules, pool, pool.candidates[0]):
        assert type(obj).from_json(obj.to_json()) == obj
        assert pickle.loads(pickle.dumps(obj)) == obj

    tbl_viable = pool.to_table(include_rejected=False)
    tbl_all = pool.to_table(include_rejected=True)
    assert len(tbl_viable) == len(pool.viable_candidates)
    assert len(tbl_all) == len(pool.candidates)
    assert tbl_all.__minetypes__()["kind"] == "table"

    # Raw arrays work the same as the protocol object.
    pool_raw = mp.generate_stope_candidates(fw, rules, econ, density, {"au": au}, domain=domain)
    assert pool_raw == pool


def test_exclusion_dip_and_strike_change_rejections():
    nu, nw = 4, 6
    count = (nw, nu, 1)
    n = nw * nu
    _, y, _ = _centres((0.0, 0.0, 0.0), (1.0, 2.0, 10.0), count)
    old = y < 2.0  # section 0 holds old workings
    model = Blocks(
        count,
        size=(1.0, 2.0, 10.0),
        columns={"density": np.full(n, 2.8), "au": np.full(n, 4.0), "old": old},
    )
    fw = _planar(
        model, section_spacing_m=2.0, level_interval_m=10.0, cell_m=1.0, u_count=nu, v_count=1, w_count=nw
    )
    base = {
        "length_m": (4.0, 8.0),
        "true_width_m": (2.0, 4.0),
        "skins_m": (0.0,) * 4,
        "cutoff_grade": 2.0,
        "grade_attr": "au",
    }
    rules = mp.StopeRules(**base, max_exclusion_fraction=0.2)
    assert mp.StopeRules.from_json(rules.to_json()).max_exclusion_fraction == 0.2
    pool = mp.generate_stope_candidates(fw, rules, _make_econ(), model, exclusion="old")
    # Section 0 is a third of a 3-section window and half of a 2-section one.
    for c in pool.candidates:
        assert ("exclusion_fraction_exceeded" in c.reject_reasons) == (c.u_start_idx == 0), c
    assert pool == mp.generate_stope_candidates(fw, rules, _make_econ(), model, exclusion=old.astype(float))
    loose = mp.StopeRules(**base, max_exclusion_fraction=0.5)
    flagged = {
        (c.u_start_idx, c.u_end_idx)
        for c in mp.generate_stope_candidates(fw, loose, _make_econ(), model, exclusion=old).candidates
        if "exclusion_fraction_exceeded" in c.reject_reasons
    }
    assert flagged == set()
    with pytest.raises(mp.InvalidInput):
        mp.generate_stope_candidates(fw, rules, _make_econ(), model)
    with pytest.raises(mp.InvalidInput):
        mp.generate_stope_candidates(fw, mp.StopeRules(**base), _make_econ(), model, exclusion="old")
    with pytest.raises(mp.InvalidInput):
        mp.generate_stope_candidates(fw, rules, _make_econ(), model, exclusion=np.full(n, 1.5))

    # A vertical mid-surface whose strike turns 30 degrees after section 1.
    turn = np.radians([0.0, 0.0, 30.0, 30.0])
    normals = np.column_stack([np.cos(turn), -np.sin(turn), np.zeros(nu)])
    coords = np.column_stack([np.full(nu, 3.0), 1.0 + 2.0 * np.arange(nu), np.full(nu, 5.0)])
    curved = mp.StopeFramework.model_derived(
        model,
        mid_surface_coords=coords,
        mid_surface_normals=normals,
        section_spacing_m=2.0,
        level_interval_m=10.0,
        cell_m=1.0,
        u_count=nu,
        v_count=1,
        w_count=nw,
    )
    for limit, hits in ((29.0, True), (30.0, False)):
        r = mp.StopeRules(**base, max_strike_change_deg=limit, max_dip_change_deg=0.0)
        for c in mp.generate_stope_candidates(fw, r, _make_econ(), model).candidates:
            assert "strike_change_exceeded" not in c.reject_reasons
        for c in mp.generate_stope_candidates(curved, r, _make_econ(), model).candidates:
            crosses = c.u_start_idx <= 1 < c.u_end_idx - 1
            assert ("strike_change_exceeded" in c.reject_reasons) == (hits and crosses), c
            assert "dip_change_exceeded" not in c.reject_reasons
    with pytest.raises(mp.InvalidInput):
        mp.StopeRules(**base, max_dip_change_deg=-1.0)


def test_model_derived_needs_one_point_per_section():
    model = Blocks((4, 4, 4), size=(1.0, 1.0, 1.0), columns={"density": np.full(64, 2.7), "au": np.zeros(64)})
    with pytest.raises(mp.InvalidInput, match="u_count \\* v_count"):
        mp.StopeFramework.model_derived(
            model,
            mid_surface_coords=np.zeros((3, 3)),
            mid_surface_normals=np.tile([1.0, 0.0, 0.0], (3, 1)),
            section_spacing_m=1.0,
            level_interval_m=1.0,
            cell_m=1.0,
            u_count=2,
            v_count=2,
            w_count=2,
        )
