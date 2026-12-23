"""Tests for mineplanning.datasets realistic synthetic deposits, ACADS benchmark, and MineLib loader."""

from __future__ import annotations

import gzip
from pathlib import Path

import mineplanning as mp
import numpy as np
import pytest


def test_porphyry_cu_au_is_deterministic_and_physically_realistic():
    a = mp.datasets.porphyry_cu_au(seed=2026, scale="compact")
    b = mp.datasets.porphyry_cu_au(seed=2026, scale="compact")
    c = mp.datasets.porphyry_cu_au(seed=2027, scale="compact")

    for col in ("density", "cu", "au", "as_ppm", "weathering", "domain", "geotech"):
        np.testing.assert_array_equal(a["model"]["columns"][col], b["model"]["columns"][col])
    assert not np.array_equal(a["model"]["columns"]["cu"], c["model"]["columns"]["cu"])

    cols = a["model"]["columns"]
    air = cols["weathering"] == 0
    rock = ~air
    assert air.any() and rock.any()
    assert np.all(cols["density"][air] == 0.0)
    assert np.all(cols["cu"][air] == 0.0)
    assert np.all((cols["density"][rock] >= 2.2) & (cols["density"][rock] <= 3.0))
    # Supergene blanket has higher mean Cu than leached cap
    assert cols["cu"][cols["weathering"] == 2].mean() > 3.0 * cols["cu"][cols["weathering"] == 1].mean()


def test_porphyry_realisations_match_base_mean():
    p = mp.datasets.porphyry_cu_au(seed=2026, scale="reblocked", n_realisations=8)
    sims = p["realisations"]["cu"]
    base = p["model"]["columns"]["cu"]
    assert sims.shape == (base.size, 8)
    np.testing.assert_allclose(sims.mean(axis=1), base, rtol=1e-10, atol=1e-12)


def test_orogenic_au_vein_is_deterministic_and_solves():
    v1 = mp.datasets.orogenic_au_vein(seed=2026, n_levels=4)
    v2 = mp.datasets.orogenic_au_vein(seed=2026, n_levels=4)
    np.testing.assert_array_equal(v1["model"]["columns"]["au"], v2["model"]["columns"]["au"])

    pool = mp.generate_stope_candidates(v1["framework"], v1["rules"], v1["econ"], v1["model"])
    assert len(pool.viable_candidates) > 50
    cg = mp.build_pillar_conflicts(v1["framework"], v1["rules"], pool, v1["pillars"])
    sel = mp.select_stopes(
        v1["framework"],
        v1["rules"],
        pool,
        cg,
        v1["econ"],
        v1["model"],
        level_opening_costs=v1["level_opening_costs"],
        mip=mp.MipSettings(rel_gap=1e-3, time_limit_s=15.0),
    )
    assert len(sel.selected_ids) >= 8
    assert sel.by_stope["diluted_tonnes"].sum() > 80_000.0


def test_acads_slope_benchmark_hits_published_oracle_band():
    bench = mp.datasets.acads_slope_benchmark()
    res = mp.check_section_2d(
        bench["profile_xy"],
        bench["strengths"],
        bottom_y=bench["bottom_y"],
        params=mp.SlopeCheckParams(non_circular=False),
    )
    lo, hi = bench["oracle_band"]
    assert lo - 0.003 <= res.fos_morgenstern_price <= hi + 0.003


def test_load_minelib_roundtrip_plain_and_gzip(tmp_path: Path):
    blocks = (
        "% tiny MineLib-format pit\n0 0 0 0 2700 0.0\n1 1 0 0 2700 0.0\n2 2 0 0 2700 0.0\n3 1 0 1 2700 1.2\n"
    )
    prec = "0 0\n1 0\n2 0\n3 3 0 1 2\n"
    upit = "NAME: tiny_test\nNBLOCKS: 4\nOBJECTIVE_FUNCTION:\n0 -5.0\n1 -5.0\n2 -5.0\n3 25.0\nEOF\n"

    b_path = tmp_path / "tiny.blocks"
    p_path = tmp_path / "tiny.prec.gz"
    u_path = tmp_path / "tiny.upit"
    b_path.write_text(blocks, encoding="utf-8")
    with gzip.open(p_path, "wt", encoding="utf-8") as fh:
        fh.write(prec)
    u_path.write_text(upit, encoding="utf-8")

    data = mp.datasets.load_minelib(b_path, p_path, upit_path=u_path)
    assert data["meta"]["name"] == "tiny_test"
    assert data["graph"].n_nodes == 4 and data["graph"].n_arcs == 3
    mask, value, _ = mp.pseudoflow_max_closure(data["graph"], data["values"])
    assert mask.tolist() == [True, True, True, True]
    assert value == pytest.approx(10.0)


def test_datasets_reject_invalid_arguments():
    with pytest.raises(mp.InvalidInput):
        mp.datasets.porphyry_cu_au(scale="unknown")
    with pytest.raises(mp.InvalidInput):
        mp.datasets.orogenic_au_vein(n_levels=20)
    with pytest.raises(mp.InvalidInput):
        mp.datasets.load_minelib("does_not_exist.blocks")
