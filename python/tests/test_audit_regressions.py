"""Regression tests for literature-audit P0 and P1 fixes."""

import math

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row


def test_p0_1_bedding_acute_angle_folds_across_90_deg():
    """Steep headscarp (+68.2 deg) intersecting sub-vertical bedding (-85 deg) must fold
    to acute angle delta = 26.8 deg (FoS < 1.0), not clamp to 90 deg intact rock."""
    knots = [(0.0, 5.0, 12.0), (30.0, 15.0, 20.0), (90.0, 60.0, 38.0)]
    bed_into = mp.DomainStrength.bedding_anisotropic(
        1, unit_weight_kn_m3=25.0, dip_deg=85.0, dip_dir_deg=270.0, knots_delta_c_phi=knots
    )
    profile = np.array([[0.0, 30.0], [20.0, 30.0], [35.0, 0.0], [60.0, 0.0]])
    slip = np.array([[12.0, 30.0], [18.0, 15.0], [36.0, 0.0]])
    res = mp.solve_gle_surface(
        profile,
        [bed_into],
        slip_xy=slip,
        params=mp.SlopeCheckParams(n_slices=10),
        section_azimuth_deg=90.0,
    )
    st = res.slice_table
    alpha0 = float(st["alpha_deg"][0])
    delta0 = 180.0 - abs(alpha0 - (-85.0))
    assert delta0 == pytest.approx(26.80, abs=0.05)
    c_exp, phi_exp = bed_into.tangent(100.0, delta_deg=delta0)
    assert float(st["cohesion_kpa"][0]) == pytest.approx(c_exp, rel=1e-3)
    assert float(st["friction_deg"][0]) == pytest.approx(phi_exp, rel=1e-3)
    assert res.fos_morgenstern_price < 1.0


def test_p0_2_stope_metal_uses_grade_scale_and_omits_hardcoded_tonne_unit():
    """Stope metal columns scale by grade_scale (matching BlockValuation) and metal table
    columns do not hardcode unit 't' when price units may be oz, lb, or g."""
    # Copper 2.0% Cu (grade_scale = 0.01) on 10x10x10 blocks of density 2.5 -> 2500 t/block, 50 t Cu/block.
    nx, ny, nz = 6, 4, 2
    n = nx * ny * nz
    model = Blocks(
        (nx, ny, nz),
        size=(5.0, 5.0, 10.0),
        columns={"density": np.full(n, 2.5), "cu": np.full(n, 2.0), "domain": np.ones(n, np.int32)},
    )
    econ_cu = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
            mp.Destination(
                "mill",
                grade_attr="cu",
                price=8500.0,
                selling_cost=500.0,
                recovery=0.88,
                grade_scale=0.01,
                mining_cost_per_t=25.0,
                processing_cost_per_t=15.0,
            ),
        ]
    )
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=5.0,
        level_interval_m=10.0,
        cell_m=5.0,
        u_count=4,
        v_count=1,
        w_count=6,
    )
    rules = mp.StopeRules(
        length_m=(10.0, 10.0),
        true_width_m=(5.0, 10.0),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=0.5,
        grade_attr="cu",
    )
    pool = mp.generate_stope_candidates(fw, rules, econ_cu, model)
    c0 = pool.viable_candidates[0]
    assert c0.diluted_grade == pytest.approx(2.0, rel=1e-12)
    assert c0.diluted_metal == pytest.approx(c0.diluted_tonnes * 2.0 * 0.01, rel=1e-12)
    assert c0.designed_metal == pytest.approx(c0.designed_tonnes * 2.0 * 0.01, rel=1e-12)
    pool_tbl = pool.to_table()
    for col in ("designed_metal", "skin_metal", "diluted_metal"):
        assert col not in pool_tbl.units

    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=5.0, sill_pillar_m=5.0)
    )
    sel = mp.select_stopes(fw, rules, pool, graph, econ_cu, model)
    assert float(sel.by_stope["diluted_grade"][0]) == pytest.approx(2.0, rel=1e-12)
    assert float(sel.by_stope["diluted_metal"][0]) == pytest.approx(
        float(sel.by_stope["diluted_tonnes"][0]) * 2.0 * 0.01, rel=1e-12
    )

    # Gold priced in $/oz (grade_scale = 1/31.1034768): BlockValuation and PitReserves omit 't'.
    au_model = Blocks(
        (2, 2, 2),
        columns={"density": np.full(8, 2.5), "au": np.full(8, 5.0), "domain": np.ones(8, np.int32)},
    )
    econ_au = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
            mp.Destination(
                "mill",
                grade_attr="au",
                price=2000.0,
                recovery=0.90,
                grade_scale=1.0 / 31.1034768,
                mining_cost_per_t=2.5,
                processing_cost_per_t=20.0,
            ),
        ]
    )
    val = mp.evaluate_economics(au_model, econ_au)
    vt = val.to_table()
    assert "contained_metal" not in vt.units and "recovered_metal" not in vt.units
    by_phase, by_bench, by_panel = mp.evaluate_pit_reserves(au_model, econ_au, np.zeros(8, np.int32))
    for tbl in (by_phase, by_bench, by_panel):
        assert "contained_metal" not in tbl.units and "recovered_metal" not in tbl.units


def test_p0_3_and_p0_4_waste_processing_cost_and_cheapest_waste_marginal_cutoff():
    """Waste processing_cost_per_t (e.g. ARD treatment) is charged in valuation and
    marginal_cutoff() uses the cheapest active waste destination regardless of order."""
    model = Blocks((4, 1, 1), columns={"density": np.ones(4), "cu": np.array([0.0, 0.10, 0.1375, 0.50])})
    econ_ard = mp.EconomicModel(
        [mp.Destination("waste_ard", kind="waste", mining_cost_per_t=2.5, processing_cost_per_t=3.0)]
    )
    val_ard = mp.evaluate_economics(model, econ_ard)
    np.testing.assert_allclose(val_ard.value, np.full(4, -5500.0), rtol=1e-12)

    econ = mp.EconomicModel(
        [
            mp.Destination("waste_far", kind="waste", mining_cost_per_t=6.0),
            mp.Destination("waste_near", kind="waste", mining_cost_per_t=2.0),
            mp.Destination(
                "mill",
                grade_attr="cu",
                price=8000.0,
                recovery=1.0,
                grade_scale=0.01,
                mining_cost_per_t=3.0,
                processing_cost_per_t=10.0,
            ),
        ]
    )
    gc = econ.marginal_cutoff("mill")
    assert gc == pytest.approx(0.1375, rel=1e-12)
    val = mp.evaluate_economics(model, econ)
    # 0.0, 0.10, and exact 0.1375 tie go to waste_near (index 1); 0.50 goes to mill (index 2).
    assert val.destination_idx.tolist() == [1, 1, 1, 2]
    assert val.value[1] == pytest.approx(-2000.0, rel=1e-12)


def test_p0_5_zero_berm_width_slope_sector_row_accepted():
    """berm_width_m == 0.0 yields inter-ramp angle equal to face angle without error."""
    table = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 0.0, 0.0)])
    assert table.inter_ramp_angle(1, 0.0) == pytest.approx(65.0, abs=1e-12)


def test_p1_1_horizontal_domain_contact_bends_at_contact():
    """60 deg granite beneath 30 deg weathered overburden must bend at the contact without
    projecting a 40 m horizontal shelf down into the granite."""
    nx, ny, nz = 21, 11, 6
    n = nx * ny * nz
    iz = np.repeat(np.arange(nz), nx * ny)
    domain = np.where(iz < 3, 1, 2).astype(np.int32)
    model = Blocks((nx, ny, nz), columns={"domain": domain, "density": np.full(n, 2.7)})
    slopes = mp.SlopeSectorTable([row(1, 0.0, 60.0, face=75.0), row(2, 0.0, 30.0, face=50.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
    seed = np.zeros(n, dtype=bool)
    seed[5 * nx + 10] = True
    closed = graph.closure_of(seed).reshape(nz, ny, nx)

    def max_dx(k):
        xs = np.nonzero(closed[k])[1]
        return int(np.max(np.abs(xs - 10))) if xs.size else 0

    assert max_dx(2) == 1
    assert max_dx(3) == 2
    assert max_dx(5) <= 6


def test_p1_3_even_width_disc_and_min_mining_width_enforcement():
    """A 20 m x 20 m (2x2) orebody survives 20 m width opening, and min_mining_width_m
    genuinely governs starter phase 0 independently of min_pushback_width_m."""
    nx, ny, nz = 8, 8, 1
    n = nx * ny * nz
    ix = np.tile(np.arange(nx), ny)
    iy = np.repeat(np.arange(ny), nx)
    in_sq = (ix >= 3) & (ix <= 4) & (iy >= 3) & (iy <= 4)
    model = Blocks(
        (nx, ny, nz),
        columns={"domain": np.ones(n, np.int32), "density": np.full(n, 2.5), "cu": np.where(in_sq, 2.0, 0.0)},
    )
    slopes = mp.SlopeSectorTable([row(1, 0.0, 45.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=1)
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
            mp.Destination(
                "mill",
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
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.5, 1.0])
    pb_20 = mp.select_pushbacks(
        model,
        graph,
        econ,
        mp.PushbackRules(num_phases=1, min_mining_width_m=20.0, min_pushback_width_m=20.0),
        shells=shells,
    )
    assert int((pb_20.phase_of_block >= 0).sum()) == 4
    assert pb_20.width_loss_tonnes == pytest.approx(0.0, abs=1e-9)

    # Raising min_mining_width_m to 30 m while keeping min_pushback_width_m = 20 m must now
    # drop the 2x2 starter pit (proving min_mining_width_m is enforced and W_m > W_pb is valid).
    pb_30 = mp.select_pushbacks(
        model,
        graph,
        econ,
        mp.PushbackRules(num_phases=1, min_mining_width_m=30.0, min_pushback_width_m=20.0),
        shells=shells,
    )
    assert int((pb_30.phase_of_block >= 0).sum()) == 0


def test_p1_4_artesian_pore_pressure_non_negative_shear_and_balance():
    """Artesian toe pore pressures must never produce negative mobilized shear, while
    preserving exact slice vertical force equilibrium."""
    piezo = np.array([[0.0, 16.0], [20.0, 16.0], [40.0, 12.0], [60.0, 12.0]])
    mat = mp.DomainStrength.mohr_coulomb(
        1, unit_weight_kn_m3=20.0, cohesion_kpa=5.0, friction_deg=30.0, piezometric_xy=piezo
    )
    prof = np.array([[0.0, 20.0], [20.0, 20.0], [40.0, 10.0], [60.0, 10.0]])
    res = mp.solve_gle_surface(prof, [mat], circle=(36.0, 34.0, 25.0))
    st = res.slice_table
    assert np.all(st["shear_kn"] >= -1e-12)
    a = np.radians(st["alpha_deg"])
    fy = st["normal_kn"] * np.cos(a) + st["shear_kn"] * np.sin(a)
    dx = st["x_left_kn"] - st["x_right_kn"]
    np.testing.assert_allclose(dx + fy, st["weight_kn"], rtol=1e-9, atol=1e-7)
    assert math.isfinite(res.fos_spencer) and math.isfinite(res.fos_morgenstern_price)
