"""M4 acceptance checks from docs/design/M4-solver-conflict-graph-and-stope-selection.md section 5.

Strike 0 and dip 90 put the framework's u axis along grid +y, w along grid +x, and v up, so
every stope part is an axis-aligned box and the oracles below compute distances and block
overlaps in closed form with NumPy, independently of the Rust geometry.
"""

import itertools
import json
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, split_cells, subblock_boxes

DU, LEVEL, CELL = 2.0, 20.0, 1.0


def _econ():
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="au",
                price=60.0,
                mining_cost_per_t=30.0,
                processing_cost_per_t=30.0,
            ),
        ]
    )


def _rules(skins=(0.0, 0.0, 0.0, 0.0), length=(2.0, 400.0)):
    return mp.StopeRules(
        length_m=length, true_width_m=(1.0, 50.0), skins_m=skins, cutoff_grade=0.0, grade_attr="au"
    )


def _model(nu, nv, nw, *, du=DU, level=LEVEL, extra_z=0, seed=0, vein=None):
    """Blocks of du along y (strike), 5 m in z, 1 m in x; optional vein of high grade in x."""
    nz = nv * int(level / 5.0) + extra_z
    count = (nw, nu, nz)
    rng = np.random.default_rng(seed)
    n = nw * nu * nz
    density = rng.uniform(2.6, 2.9, n)
    au = rng.uniform(0.0, 0.5, n)
    domain = (np.arange(n) % 3).astype(np.int32)
    if vein is not None:
        x = (np.arange(n) % nw) + 0.5
        y = (np.arange(n) // nw) % nu
        lo = vein[0] + (y % 3 == 0)
        au = np.where((x > lo) & (x < vein[1] + (y % 4 == 1)), rng.uniform(2.0, 4.0, n), au)
    cols = {"density": density, "au": au, "domain": domain}
    return Blocks(count, size=(CELL, du, 5.0), columns=cols), cols


def _framework(model, nu, nv, nw, *, du=DU, level=LEVEL):
    return mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=du,
        level_interval_m=level,
        cell_m=CELL,
        u_count=nu,
        v_count=nv,
        w_count=nw,
    )


def _candidate(cid, level, u0, u1, walls, value):
    walls = [list(map(float, w)) for w in walls]
    return {
        "id": cid,
        "level": level,
        "u_start_idx": u0,
        "u_end_idx": u1,
        "walls": walls,
        "true_widths": [h - f for f, h in walls],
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


def _pool(cands):
    return mp.StopeCandidatePool.from_json(json.dumps({"candidates": cands}))


def _boxes(c, skins, du=DU, level=LEVEL):
    """Disjoint (part, lo, hi) world boxes of a candidate on the vertical lattice."""
    fw_s, hw_s, roof, floor = skins
    vf, vr = c.level * level, (c.level + 1) * level
    out = []
    for s, (f, h) in enumerate(np.asarray(c.walls)):
        y0, y1 = (c.u_start_idx + s) * du, (c.u_start_idx + s + 1) * du
        out.append(("core", (f, y0, vf), (h, y1, vr)))
        for lo, hi in (
            ((f - fw_s, y0, vf), (f, y1, vr)),
            ((h, y0, vf), (h + hw_s, y1, vr)),
            ((f, y0, vr), (h, y1, vr + roof)),
            ((f, y0, vf - floor), (h, y1, vf)),
        ):
            if all(b > a for a, b in zip(lo, hi)):
                out.append(("skin", lo, hi))
    return out


def _distance(a, b, skins, du=DU):
    """Closed-form distance between two unions of axis-aligned boxes; -1 when interiors overlap."""
    best = np.inf
    for _, lo1, hi1 in _boxes(a, skins, du):
        for _, lo2, hi2 in _boxes(b, skins, du):
            gaps = [max(lo1[k] - hi2[k], lo2[k] - hi1[k]) for k in range(3)]
            if all(g < 0 for g in gaps):
                return -1.0
            best = min(best, float(np.sqrt(sum(max(g, 0.0) ** 2 for g in gaps))))
    return best


def _conflict(d, width, mode):
    return d < 0 or 0 < d < width or (d == 0 and mode == "pillar")


def _overlap_fractions(c, skins, count, size, du):
    """Exact block fractions (core, diluted) of a candidate by box overlap per axis."""
    nx, ny, nz = count
    edges = [np.arange(n + 1) * s for n, s in zip((nx, ny, nz), size)]
    core = np.zeros((nz, ny, nx))
    dil = np.zeros((nz, ny, nx))
    for part, lo, hi in _boxes(c, skins, du):
        ov = [
            np.clip(np.minimum(e[1:], hi[k]) - np.maximum(e[:-1], lo[k]), 0, None)
            for k, e in enumerate(edges)
        ]
        vol = ov[2][:, None, None] * ov[1][None, :, None] * ov[0][None, None, :]
        dil += vol
        if part == "core":
            core += vol
    cell = size[0] * size[1] * size[2]
    return core.ravel() / cell, dil.ravel() / cell


def _independent_sets(n, adj):
    """Every independent set of the graph, by exhaustive extension in index order."""
    out = []

    def grow(chosen, start):
        out.append(tuple(chosen))
        for v in range(start, n):
            if all(not adj[v][u] for u in chosen):
                chosen.append(v)
                grow(chosen, v + 1)
                chosen.pop()

    grow([], 0)
    return out


def _interval_dp(spans, values):
    """Weighted interval scheduling on half-open spans [s, e)."""
    order = sorted(range(len(spans)), key=lambda i: (spans[i][1], spans[i][0]))
    ends = [spans[i][1] for i in order]
    best = [0.0] * (len(order) + 1)
    for k, i in enumerate(order):
        p = int(np.searchsorted(ends, spans[i][0], side="right"))
        best[k + 1] = max(best[k], best[p] + values[i])
    return best[-1]


def test_single_level_pillar_mode_matches_1d_dp_and_brute_force_with_zero_gap():
    rng = np.random.default_rng(202604)
    nu, nw, w_rib = 40, 10, 4.0
    model, _ = _model(nu, 1, nw)
    fw = _framework(model, nu, 1, nw)
    rules = _rules((0.5, 0.5, 0.0, 0.0))
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=w_rib, sill_pillar_m=w_rib)
    strictly_weaker = 0
    for _ in range(20):
        m = int(rng.integers(15, 26))
        cands = []
        for i in range(m):
            u0 = int(rng.integers(0, nu - 6))
            u1 = u0 + int(rng.integers(1, 7))
            f = float(rng.integers(2, 4))
            cands.append(_candidate(i, 0, u0, u1, [(f, f + 3.0)] * (u1 - u0), rng.uniform(1.0, 10.0)))
        pool = _pool(cands)
        graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
        cs = pool.candidates
        values = [c.value for c in cs]
        adj = [
            [_conflict(_distance(a, b, rules.skins_m), w_rib, "pillar") and a.id != b.id for b in cs]
            for a in cs
        ]
        assert {tuple(e) for e in graph.edges.tolist()} == {
            (i, j) for i in range(m) for j in range(i + 1, m) if adj[i][j]
        }

        # Consecutive ones: with cliques ordered along strike, each candidate's cliques are contiguous.
        cliques = sorted(graph.cliques, key=lambda k: max(cs[i].u_start_idx for i in k))
        for i in range(m):
            rows = [r for r, k in enumerate(cliques) if i in k]
            assert rows == list(range(rows[0], rows[-1] + 1)) if rows else True

        sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
        assert all(r.nodes_explored <= 1 for r in sel.component_reports)
        assert sel.report.status == "optimal" and sel.report.gap_abs < 1e-9
        spans = [(DU * c.u_start_idx, DU * c.u_end_idx + w_rib) for c in cs]
        dp = _interval_dp(spans, values)
        brute = max(sum(values[i] for i in s) for s in _independent_sets(m, adj))
        assert sel.report.incumbent == pytest.approx(dp, abs=1e-11, rel=1e-15)
        assert brute == pytest.approx(dp, abs=1e-11, rel=1e-15)
        assert sum(values[i] for i in sel.selected_ids) == pytest.approx(dp, abs=1e-11, rel=1e-15)

        # The edge-only relaxation, one row z_a + z_b <= 1 per conflict, is weaker.
        e = graph.edges
        a = np.zeros((len(e), m))
        a[np.arange(len(e)), e[:, 0]] = 1.0
        a[np.arange(len(e)), e[:, 1]] = 1.0
        lp = mp.solve_lp(
            np.array(values),
            a,
            np.full(len(e), -np.inf),
            np.ones(len(e)),
            np.zeros(m),
            np.ones(m),
            sense="maximize",
        )
        assert lp.status == "optimal" and lp.objective >= dp - 1e-9
        if lp.objective > dp + 1e-9:
            strictly_weaker += 1
            assert np.any(np.abs(lp.x - 0.5) < 1e-9)
    assert strictly_weaker == 20


def test_fill_mode_counterexample_and_multi_level_pillar_compliance():
    # A touches B and B touches C on one level, but A and C leave a 2 m sliver under the
    # 4 m rib pillar. A prefix DP that only checks each pick against its predecessor chains
    # A, B, C; the exact selection may not.
    nu, nw = 20, 10
    model, _ = _model(nu, 1, nw)
    fw = _framework(model, nu, 1, nw)
    rules = _rules()

    def walls(k):
        return [(3.0, 6.0)] * k

    cands = [
        _candidate(0, 0, 0, 2, walls(2), 5.0),
        _candidate(1, 0, 2, 3, walls(1), 1.0),
        _candidate(2, 0, 3, 6, walls(3), 5.0),
    ]
    pool = _pool(cands)
    pillars = mp.PillarRules(mode="fill", rib_pillar_m=4.0, sill_pillar_m=4.0)
    graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
    assert graph.edges.tolist() == [[0, 2]]
    assert graph.touching.tolist() == [[0, 1], [1, 2]]
    cs = pool.candidates
    order = sorted(range(3), key=lambda i: cs[i].u_end_idx)
    best, pick = {}, {}
    for i in order:
        prev = [j for j in best if not _conflict(_distance(cs[j], cs[i], rules.skins_m), 4.0, "fill")]
        j = max(prev, key=lambda j: best[j], default=None)
        best[i] = cs[i].value + (best[j] if j is not None else 0.0)
        pick[i] = (pick[j] if j is not None else ()) + (i,)
    chain = pick[max(best, key=best.get)]
    assert chain == (0, 1, 2) and 0 in chain and 2 in chain  # the DP keeps the conflicting pair
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
    assert sel.report.incumbent == pytest.approx(6.0, abs=1e-12)
    assert sel.selected_ids.tolist() in ([0, 1], [1, 2])
    assert sel.shared_faces.tolist() == [sel.selected_ids.tolist()]
    assert sorted(sel.by_stope["is_primary"].tolist()) == [False, True]

    # 3 levels x 10 sections of a generated pool: every selected pair keeps its pillar.
    nu, nv, nw = 10, 3, 16
    skins = (0.5, 0.75, 1.0, 0.0)
    model, _ = _model(nu, nv, nw, du=4.0, extra_z=1, seed=7, vein=(5.0, 10.0))
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=4.0,
        level_interval_m=LEVEL,
        cell_m=CELL,
        u_count=nu,
        v_count=nv,
        w_count=nw,
    )
    rules = mp.StopeRules(
        length_m=(8.0, 16.0), true_width_m=(2.0, 7.0), skins_m=skins, cutoff_grade=1.0, grade_attr="au"
    )
    pool = mp.generate_stope_candidates(fw, rules, _econ(), model)
    assert len(pool.viable_candidates) > 20
    for mode in ("pillar", "fill"):
        pillars = mp.PillarRules(mode=mode, rib_pillar_m=4.0, sill_pillar_m=3.0)
        graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
        sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
        assert sel.report.status == "optimal"
        chosen = [c for c in pool.candidates if c.id in set(sel.selected_ids.tolist())]
        assert len({c.level for c in chosen}) >= 2
        for a, b in itertools.combinations(chosen, 2):
            d = _distance(a, b, skins, du=4.0)
            same_window = (a.u_start_idx, a.u_end_idx) == (b.u_start_idx, b.u_end_idx)
            width = 4.0 if a.level == b.level else (0.0 if same_window else 3.0)
            assert d >= 0.0, (a.id, b.id)
            assert d >= width - 1e-9 or (mode == "fill" and d == 0.0), (a.id, b.id, d)


def _check_component_decomposition():
    rng = np.random.default_rng(202605)
    nu, nv, nw = 30, 3, 12
    model, _ = _model(nu, nv, nw, extra_z=0)
    fw = _framework(model, nu, nv, nw)
    rules = _rules()
    for trial in range(40):
        m = int(rng.integers(8, 14))
        cands = []
        for i in range(m):
            cluster = int(rng.integers(0, 3))
            u0 = 10 * cluster + int(rng.integers(0, 6))
            u1 = u0 + int(rng.integers(1, 4))
            f = float(rng.integers(1, 7))
            cands.append(
                _candidate(
                    i, int(rng.integers(0, nv)), u0, u1, [(f, f + 3.0)] * (u1 - u0), rng.uniform(-1.0, 9.0)
                )
            )
        pool = _pool(cands)
        mode = "fill" if trial % 3 == 2 else "pillar"
        graph = mp.build_pillar_conflicts(
            fw, rules, pool, mp.PillarRules(mode=mode, rib_pillar_m=4.0, sill_pillar_m=2.0)
        )
        costs = {0: float(rng.uniform(0, 8)), 2: float(rng.uniform(0, 8))} if trial % 2 else {}
        exact = mp.MipSettings(rel_gap=0.0, abs_gap=1e-10)
        sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model, level_opening_costs=costs, mip=exact)
        assert sel.report.status == "optimal"
        cs = pool.candidates
        values = np.array([c.value for c in cs])
        levels = np.array([c.level for c in cs])

        # Whole-graph MIP over every candidate: clique rows, then z_m <= y_level.
        lv = sorted(costs)
        n = m + len(lv)
        rows = [np.isin(np.arange(n), k).astype(float) for k in graph.cliques]
        for i in range(m):
            if levels[i] in costs:
                r = np.zeros(n)
                r[i], r[m + lv.index(levels[i])] = 1.0, -1.0
                rows.append(r)
        a = np.array(rows) if rows else np.zeros((0, n))
        ub = np.array([1.0 if r.min() >= 0 else 0.0 for r in a])
        c = np.concatenate([values, [-costs[l] for l in lv]])
        report, _ = mp.solve_mip(
            c,
            a,
            np.full(len(a), -np.inf),
            ub,
            np.zeros(n),
            np.ones(n),
            np.ones(n, dtype=bool),
            sense="maximize",
            mip=exact,
        )
        assert report.status == "optimal"

        # Brute force over every subset.
        masks = ((np.arange(1 << m)[:, None] >> np.arange(m)) & 1).astype(bool)
        ok = np.ones(len(masks), dtype=bool)
        for i, j in graph.edges:
            ok &= ~(masks[:, i] & masks[:, j])
        total = masks @ values
        for lvl, cost in costs.items():
            total -= cost * masks[:, levels == lvl].any(axis=1)
        brute = float(total[ok].max())
        assert sel.report.incumbent == pytest.approx(brute, abs=1e-11, rel=1e-15)
        assert report.incumbent == pytest.approx(brute, abs=1e-11, rel=1e-15)
        assert sum(r.incumbent for r in sel.component_reports) == pytest.approx(brute, abs=1e-11)
        assert len(sel.components) == len(sel.component_reports)
        lost = sel.rejections
        assert sorted(lost["stope_id"].tolist() + sel.selected_ids.tolist()) == list(range(m))


def _ru_cvar(v, alpha):
    """Rockafellar-Uryasev lower-tail CVaR, maximizing over eta at every scenario value."""
    v = np.asarray(v, dtype=float)
    k = alpha * len(v)
    return max(eta - np.maximum(eta - v, 0.0).sum() / k for eta in v)


def _check_cvar_selection_and_frontier():
    nu, nv, nw, s = 24, 1, 6, 30
    model, cols = _model(nu, nv, nw, seed=7)
    fw = _framework(model, nu, nv, nw)
    rules = _rules()
    econ = _econ()
    # Two groups of three pairwise-conflicting shapes with disjoint blocks, 16 m apart.
    spans = [(0, 3, 0.0), (4, 7, 0.0), (2, 5, 3.0), (15, 18, 0.0), (19, 22, 0.0), (17, 20, 3.0)]

    def pool_with(values):
        return _pool(
            [
                _candidate(i, 0, u0, u1, [(f, f + 2.0)] * (u1 - u0), v)
                for i, ((u0, u1, f), v) in enumerate(zip(spans, values))
            ]
        )

    pool = pool_with(np.ones(6))
    pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)
    graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
    assert sorted(map(tuple, graph.edges.tolist())) == [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]

    # Target scenario values: shape 0 has the best mean and a thin tail, 2 is constant, and 1
    # sits between them below the line joining them; 3 adds 1.0 in every realisation and beats
    # its neighbours 4 and 5 realisation by realisation.
    rng = np.random.default_rng(202606)
    target = np.empty((6, s))
    for m, (worst, rest) in enumerate([(1.0, 11.0), (2.4, 8.0), (5.0, 5.0)]):
        target[m] = rest
        target[m, rng.choice(s, 3, replace=False)] = worst
    target[3], target[5] = 1.0, 0.2
    target[4] = np.where(rng.permutation(s) < 10, -0.5, 0.9)

    # Grades that realise the targets, since value = 60 metal - 60 tonnes on _econ().
    count, size = model.count, model.size
    cell = float(np.prod(size))
    rho = cols["density"]
    g = np.repeat(cols["au"][:, None], s, axis=1)
    phi = np.zeros((6, len(rho)))
    for m, c in enumerate(pool.candidates):
        _, phi[m] = _overlap_fractions(c, (0.0, 0.0, 0.0, 0.0), count, size, DU)
        inside = phi[m] > 0
        g[inside] = 1.0 + target[m][None, :] / (60.0 * float((phi[m] * cell * rho).sum()))
    assert (phi.sum(axis=0) <= 1.0).all()
    # Oracle V = Phi G, then every conflict-free subset by brute force.
    v = (phi * cell * rho) @ (60.0 * g - 60.0)
    np.testing.assert_allclose(v, target, atol=1e-9)
    masks = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(bool)
    ok = np.ones(64, dtype=bool)
    for i, j in graph.edges:
        ok &= ~(masks[:, i] & masks[:, j])
    feas = masks[ok]
    totals = feas.astype(float) @ v
    ev = totals.mean(axis=1)
    cv = np.array([_ru_cvar(t, 0.10) for t in totals])

    def ids(mask):
        return np.flatnonzero(mask).tolist()

    exact = mp.MipSettings(rel_gap=0.0, abs_gap=1e-10)
    real = {"au": g}

    def run(lam, **kw):
        return mp.select_stopes_cvar(
            fw, rules, pool, graph, econ, model, real, lambda_ev=lam, mip=exact, **kw
        )

    # lambda = 1 is expected-value selection: brute force and select_stopes on mean values.
    sel = run(1.0)
    assert sel.selected_ids.tolist() == ids(feas[ev.argmax()]) == [0, 3]
    assert sel.expected_value == pytest.approx(ev.max(), abs=1e-9)
    mean_pool = pool_with(v.mean(axis=1))
    det = mp.select_stopes(
        fw, rules, mean_pool, mp.build_pillar_conflicts(fw, rules, mean_pool, pillars), econ, model, mip=exact
    )
    assert det.selected_ids.tolist() == sel.selected_ids.tolist()
    np.testing.assert_allclose(sel.scenario_values, v[[0, 3]].sum(axis=0), atol=1e-9)
    assert sel.cvar == pytest.approx(_ru_cvar(sel.scenario_values, 0.10), abs=1e-12)
    assert sel.by_stope["value"].sum() == pytest.approx(sel.expected_value, abs=1e-9)
    assert sel.alpha == 0.10 and det.cvar is None

    # lambda = 0 picks the combination with the best mean of the worst 3 of 30 realisations.
    tail = run(0.0)
    assert tail.selected_ids.tolist() == ids(feas[cv.argmax()]) == [2, 3]
    assert tail.cvar == pytest.approx(cv.max(), abs=1e-9)
    assert tail.report.incumbent == pytest.approx(cv.max(), abs=1e-7)

    # A mixed objective with a level opening cost, against brute force.
    mixed = run(0.5, level_opening_costs={0: 0.7})
    obj = 0.5 * (ev - 0.7) + 0.5 * (cv - 0.7)
    assert mixed.selected_ids.tolist() == ids(feas[obj.argmax()])
    assert 0.5 * mixed.expected_value + 0.5 * mixed.cvar == pytest.approx(obj.max(), abs=1e-9)

    # One realisation: CVaR is the value, so every lambda gives the deterministic optimum.
    for k in (0, 11, 29):
        one = {"au": g[:, k : k + 1]}
        k_pool = pool_with(v[:, k])
        k_det = mp.select_stopes(
            fw, rules, k_pool, mp.build_pillar_conflicts(fw, rules, k_pool, pillars), econ, model, mip=exact
        )
        best = ids(feas[totals[:, k].argmax()])
        assert k_det.selected_ids.tolist() == best
        for lam in (0.0, 0.37, 1.0):
            got = mp.select_stopes_cvar(fw, rules, pool, graph, econ, model, one, lambda_ev=lam, mip=exact)
            assert got.selected_ids.tolist() == best
            assert got.cvar == pytest.approx(got.expected_value, abs=1e-12)

    # Probability target: shape 4 is positive in 20 of 30 realisations.
    strict = run(1.0, probability_target=0.8)
    rej = strict.rejections
    flagged = rej["stope_id"][rej["probability_target_failed"]].tolist()
    assert flagged == [4] and strict.selected_ids.tolist() == [0, 3]
    assert run(1.0, probability_target=2 / 3).rejections["probability_target_failed"].sum() == 0

    # The epsilon-constraint frontier finds all 3 non-dominated points.
    dominated = np.array(
        [
            ((ev >= e - 1e-9) & (cv >= c - 1e-9) & ((ev > e + 1e-9) | (cv > c + 1e-9))).any()
            for e, c in zip(ev, cv)
        ]
    )
    pareto = sorted({(round(c, 9), tuple(ids(m))) for m, c in zip(feas[~dominated], cv[~dominated])})
    assert [p[1] for p in pareto] == [(0, 3), (1, 3), (2, 3)]
    front = mp.stope_cvar_frontier(fw, rules, pool, graph, econ, model, real, mip=exact)
    assert [p.selected_ids.tolist() for p in front] == [[0, 3], [1, 3], [2, 3]]
    for p in front:
        row = [ids(m) for m in feas].index(p.selected_ids.tolist())
        assert p.expected_value == pytest.approx(ev[row], abs=1e-9)
        assert p.cvar == pytest.approx(cv[row], abs=1e-9)
    # The middle point lies below the chord of its neighbours, so no weighted sum finds it.
    (c0, e0), (c1, e1), (c2, e2) = ((p.cvar, p.expected_value) for p in front)
    assert c1 < c2 + (c0 - c2) * (e1 - e2) / (e0 - e2) - 0.5
    swept = {tuple(run(lam).selected_ids.tolist()) for lam in np.linspace(0.0, 1.0, 101)}
    assert swept == {(0, 3), (2, 3)}
    assert (
        len(mp.stope_cvar_frontier(fw, rules, pool, graph, econ, model, real, max_points=2, mip=exact)) == 2
    )
    # Benders scenario cuts solve the same problem: the same selections, objectives, bounds,
    # reserves, and frontier as the coupled MIP.
    for lam, kw in ((0.0, {}), (0.5, {"level_opening_costs": {0: 0.7}}), (1.0, {})):
        a, b = run(lam, **kw), run(lam, method="benders", **kw)
        assert b.selected_ids.tolist() == a.selected_ids.tolist()
        assert b.report.status == "optimal"
        assert b.report.incumbent == pytest.approx(a.report.incumbent, abs=1e-7)
        assert b.report.bound == pytest.approx(a.report.bound, abs=1e-7)
        assert b.cvar == pytest.approx(a.cvar, abs=1e-12)
        assert b.expected_value == pytest.approx(a.expected_value, abs=1e-12)
        for col in ("diluted_tonnes", "diluted_metal"):
            assert b.by_stope[col].sum() == pytest.approx(a.by_stope[col].sum(), rel=1e-12)
    bfront = mp.stope_cvar_frontier(fw, rules, pool, graph, econ, model, real, mip=exact, method="benders")
    assert [p.selected_ids.tolist() for p in bfront] == [p.selected_ids.tolist() for p in front]
    with pytest.raises(mp.InvalidInput):
        run(0.5, method="lshaped")
    with pytest.raises(mp.InvalidInput):
        mp.stope_cvar_frontier(fw, rules, pool, graph, econ, model, real, max_points=26)
    with pytest.raises(mp.InvalidInput):
        run(1.5)
    with pytest.raises(mp.InvalidInput):
        mp.select_stopes_cvar(fw, rules, pool, graph, econ, model, {"au": g[:-1]})
    back = pickle.loads(pickle.dumps(tail))
    assert back == tail and back.cvar == tail.cvar


def test_cvar_with_per_realisation_density_and_domain_balances():
    nu, nv, nw, s = 12, 1, 6, 5
    model, cols = _model(nu, nv, nw, seed=19)
    fw = _framework(model, nu, nv, nw)
    rules, econ = _rules(), _econ()
    pool = _pool(
        [_candidate(0, 0, 0, 3, [(0.0, 2.0)] * 3, 1.0), _candidate(1, 0, 6, 9, [(1.0, 3.0)] * 3, 1.0)]
    )
    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=3.0)
    )
    n = len(cols["density"])
    rng = np.random.default_rng(5)
    rho = rng.uniform(2.4, 3.0, (n, s))
    au = rng.uniform(1.5, 3.0, (n, s))
    dom = np.zeros((s, n), np.int32)  # (S, N) is accepted too
    phi = np.array(
        [_overlap_fractions(c, (0.0,) * 4, model.count, model.size, DU)[1] for c in pool.candidates]
    )
    first = int(np.flatnonzero(phi[0])[0])
    dom[:2, first] = 1  # stope 0 crosses two domains in realisations 0 and 1

    def run(target, domain=dom):
        return mp.select_stopes_cvar(
            fw,
            rules,
            pool,
            graph,
            econ,
            model,
            {"au": au, "density": rho},
            domain=domain,
            lambda_ev=1.0,
            probability_target=target,
        )

    strict = run(0.7)
    assert strict.selected_ids.tolist() == [1]
    assert strict.rejections["stope_id"][strict.rejections["probability_target_failed"]].tolist() == [0]
    sel = run(0.6)
    assert sel.selected_ids.tolist() == [0, 1]
    assert run(0.7, domain=None).selected_ids.tolist() == [0, 1]

    # Reserves are the realisation means of tonnes and metal, by stope and by domain.
    cell = float(np.prod(model.size))
    t = (phi.sum(axis=0)[:, None] * cell * rho).mean(axis=1)
    m = (phi.sum(axis=0)[:, None] * cell * rho * au).mean(axis=1)
    for table in (sel.by_stope, sel.by_domain):
        assert table["diluted_tonnes"].sum() == pytest.approx(float(t.sum()), rel=1e-11)
        assert table["diluted_metal"].sum() == pytest.approx(float(m.sum()), rel=1e-11)
    d1 = sel.by_domain["domain"].tolist().index(1)
    assert sel.by_domain["diluted_tonnes"][d1] == pytest.approx(
        float(phi[0, first] * cell * rho[first, :2].sum() / s), rel=1e-11
    )
    assert sel.by_stope["value"].sum() == pytest.approx(sel.expected_value, rel=1e-9)
    with pytest.raises(mp.InvalidInput):
        run(0.5, domain=dom[:, :-1])
    with pytest.raises(mp.InvalidInput):
        mp.select_stopes_cvar(fw, rules, pool, graph, econ, model, {"au": au, "density": rho[:, :2]})


def test_union_of_pools_over_quantile_fields_and_fill_odd_cycles():
    nu, nv, nw = 10, 2, 8
    model, cols = _model(nu, nv, nw, du=4.0, seed=3, vein=(2.0, 6.0))
    fw = _framework(model, nu, nv, nw, du=4.0)
    rules = mp.StopeRules(
        length_m=(8.0, 16.0), true_width_m=(2.0, 6.0), skins_m=(0.0,) * 4, cutoff_grade=1.0, grade_attr="au"
    )
    econ = _econ()
    p10 = mp.generate_stope_candidates(fw, rules, econ, model, {"au": 0.3 * cols["au"]})
    etype = mp.generate_stope_candidates(fw, rules, econ, model)
    p90 = mp.generate_stope_candidates(fw, rules, econ, model, {"au": 1.4 * cols["au"]})
    union = mp.union_stope_pools([etype, p10, p90])

    def key(c):
        return (c.level, c.u_start_idx, c.u_end_idx, tuple(map(tuple, np.asarray(c.walls).tolist())))

    keys = [key(c) for c in union.candidates]
    assert len(set(keys)) == len(keys) and [c.id for c in union.candidates] == list(range(len(keys)))
    assert set(keys) == {key(c) for p in (etype, p10, p90) for c in p.candidates}
    viable = {key(c) for p in (etype, p10, p90) for c in p.viable_candidates}
    assert {key(c) for c in union.viable_candidates} == viable
    assert len(union.viable_candidates) >= len(etype.viable_candidates) > len(p10.viable_candidates)
    with pytest.raises(mp.InvalidInput):
        mp.union_stope_pools([])

    # Three stopes that touch pairwise in "fill" mode cannot alternate primary and secondary.
    tri = _pool(
        [
            _candidate(0, 0, 0, 3, [(4.0, 8.0)] * 3, 5.0),
            _candidate(1, 0, 3, 6, [(4.0, 8.0)] * 3, 5.0),
            _candidate(2, 1, 1, 5, [(4.0, 8.0)] * 4, 5.0),
        ]
    )
    fill = mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=0.0)
    g = mp.build_pillar_conflicts(fw, rules, tri, fill)
    flat = {"au": np.full(len(cols["au"]), 2.0)}
    sel = mp.select_stopes(fw, rules, tri, g, econ, model, flat)
    assert sel.selected_ids.tolist() == [0, 1, 2]
    assert len(sel.findings) == 1 and sel.findings[0][0] == "error" and "odd cycle" in sel.findings[0][1]
    two = _pool(json.loads(tri.to_json())["candidates"][:2])
    ok = mp.select_stopes(fw, rules, two, mp.build_pillar_conflicts(fw, rules, two, fill), econ, model, flat)
    assert ok.findings == [] and ok.by_stope["is_primary"].tolist() in ([True, False], [False, True])


def test_component_decomposition_and_cvar_frontier():
    _check_component_decomposition()
    _check_cvar_selection_and_frontier()


def test_exact_block_fraction_stope_reserves_mass_metal_balance():
    nu, nv, nw = 10, 3, 16
    skins = (0.5, 0.75, 1.0, 0.0)
    du = 4.0
    model, cols = _model(nu, nv, nw, du=du, extra_z=1, seed=11, vein=(5.0, 10.0))
    count, size = model.count, model.size
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=du,
        level_interval_m=LEVEL,
        cell_m=CELL,
        u_count=nu,
        v_count=nv,
        w_count=nw,
    )
    rules = mp.StopeRules(
        length_m=(8.0, 16.0), true_width_m=(2.0, 7.0), skins_m=skins, cutoff_grade=1.0, grade_attr="au"
    )
    pool = mp.generate_stope_candidates(fw, rules, _econ(), model)
    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=3.0)
    )
    sel = mp.select_stopes(
        fw, rules, pool, graph, _econ(), model, level_opening_costs={1: 50.0}, cure_lag_days=14.0
    )
    chosen = sel.selected
    assert len(chosen) >= 3

    cell = size[0] * size[1] * size[2]
    rho, au, dom = cols["density"], cols["au"], cols["domain"]
    phi = np.zeros(len(rho))
    oracle = {}
    for c in chosen:
        core, dil = _overlap_fractions(c, skins, count, size, du)
        oracle[c.id] = (core, dil)
        nodes, f_core, f_dil = mp.stope_block_fractions(fw, rules, c)
        np.testing.assert_allclose(f_dil, dil[nodes], atol=1e-12)
        np.testing.assert_allclose(f_core, core[nodes], atol=1e-12)
        outside = np.ones(len(dil), dtype=bool)
        outside[nodes] = False
        assert not dil[outside].any()
        phi += dil
    assert phi.max() <= 1.0 + 1e-12

    tonnes = float((phi * cell * rho).sum())
    metal = float((phi * cell * rho * au).sum())
    by_stope, by_level, by_domain = sel.by_stope, sel.by_level, sel.by_domain
    np.testing.assert_allclose(
        by_stope["designed_tonnes"] + by_stope["skin_tonnes"], by_stope["diluted_tonnes"], rtol=1e-12
    )
    for table in (by_stope, by_level, by_domain):
        assert table["diluted_tonnes"].sum() == pytest.approx(tonnes, rel=1e-11)
        assert table["diluted_metal"].sum() == pytest.approx(metal, rel=1e-11)
    for d in range(3):
        row = by_domain["domain"].tolist().index(d)
        assert by_domain["diluted_tonnes"][row] == pytest.approx(
            float((phi * cell * rho)[dom == d].sum()), rel=1e-11
        )
    assert set(by_stope["cure_lag_days"].tolist()) == {14.0}
    np.testing.assert_allclose(
        by_stope["backfill_volume_m3"], [oracle[c.id][1].sum() * cell for c in chosen], rtol=1e-12
    )

    # Closed solids enclose the exact volumes; precomputed fractions give the same reserves.
    for mesh, c in zip(sel.to_solids(), chosen):
        assert mesh.__minetypes__()["kind"] == "mesh"
        assert mesh.volume == pytest.approx(oracle[c.id][1].sum() * cell, rel=1e-12)
    for mesh, c in zip(sel.to_solids(part="core"), chosen):
        assert mesh.volume == pytest.approx(oracle[c.id][0].sum() * cell, rel=1e-12)
    again = mp.select_stopes(
        fw, rules, pool, graph, _econ(), model, level_opening_costs={1: 50.0}, fractions=oracle
    )
    assert again.precomputed_fractions
    np.testing.assert_allclose(again.by_stope["diluted_metal"], by_stope["diluted_metal"], rtol=1e-12)

    back = pickle.loads(pickle.dumps(sel))
    assert back == sel and mp.StopeSelectionResult.from_json(sel.to_json()) == sel
    assert pickle.loads(pickle.dumps(graph)) == graph


def test_subblocked_model_reserves_match_the_parents_and_balance_per_sub_block():
    nu, nv, nw = 10, 3, 16
    skins = (0.5, 0.75, 1.0, 0.0)
    du = 4.0
    model, cols = _model(nu, nv, nw, du=du, extra_z=1, seed=11, vein=(5.0, 10.0))
    fw = _framework(model, nu, nv, nw, du=du)
    rules = mp.StopeRules(
        length_m=(8.0, 16.0), true_width_m=(2.0, 7.0), skins_m=skins, cutoff_grade=1.0, grade_attr="au"
    )
    pool = mp.generate_stope_candidates(fw, rules, _econ(), model)
    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=3.0)
    )
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
    assert len(sel.selected) >= 3
    quantities = ("designed_tonnes", "diluted_tonnes", "designed_metal", "diluted_metal", "value")

    # Halves are exact in float32 and agree to 1e-9; thirds carry float32 extents, 1e-6.
    halves = [((0, 0, 0), (0.5, 1, 1)), ((0.5, 0, 0), (1, 1, 0.5)), ((0.5, 0, 0.5), (1, 1, 1))]
    thirds = [((0, 0, 0), (1 / 3, 1, 1)), ((1 / 3, 0, 0), (1, 2 / 3, 1)), ((1 / 3, 2 / 3, 0), (1, 1, 1))]
    for parts, rtol in ((halves, 1e-9), (thirds, 1e-6)):
        sub = Blocks(model.count, size=model.size, **split_cells(model.count, cols, parts))
        assert _framework(sub, nu, nv, nw, du=du) == fw
        got = mp.select_stopes(fw, rules, pool, graph, _econ(), sub)
        np.testing.assert_array_equal(got.selected_ids, sel.selected_ids)
        for table in ("by_stope", "by_level", "by_domain"):
            for q in quantities:
                if q in getattr(sel, table).column_names:
                    np.testing.assert_allclose(getattr(got, table)[q], getattr(sel, table)[q], rtol=rtol)

    # Sub-blocks with their own grades: metal balances against a closed-form box overlap of
    # every stope part with every sub-block.
    keys = split_cells(model.count, cols, thirds)
    rng = np.random.default_rng(5)
    keys["columns"]["au"] = keys["columns"]["au"] * rng.uniform(0.5, 1.5, len(keys["parent"]))
    sub = Blocks(model.count, size=model.size, **keys)
    got = mp.select_stopes(fw, rules, pool, graph, _econ(), sub)
    lo, hi = subblock_boxes((0.0, 0.0, 0.0), model.size, model.count, keys)
    vol = np.prod(hi - lo, axis=1)
    phi = np.zeros(len(vol))
    rho, au = keys["columns"]["density"], keys["columns"]["au"]
    for row, c in enumerate(got.selected):
        dil = np.zeros(len(vol))
        for _, blo, bhi in _boxes(c, skins, du):
            dil += np.prod(np.clip(np.minimum(hi, bhi) - np.maximum(lo, blo), 0, None), axis=1)
        assert got.by_stope["diluted_tonnes"][row] == pytest.approx(float((dil * rho).sum()), rel=1e-6)
        assert got.by_stope["diluted_metal"][row] == pytest.approx(float((dil * rho * au).sum()), rel=1e-6)
        phi += dil / vol
    assert phi.max() <= 1.0 + 1e-6
    assert got.by_level["diluted_metal"].sum() == pytest.approx(float((phi * vol * rho * au).sum()), rel=1e-6)

    with pytest.raises(mp.InvalidInput, match="fractions"):
        mp.select_stopes(fw, rules, pool, graph, _econ(), sub, fractions={})
    moved = Blocks(model.count, size=model.size, origin=(1.0, 0.0, 0.0), **keys)
    with pytest.raises(mp.InvalidInput, match="framework's grid"):
        mp.select_stopes(fw, rules, pool, graph, _econ(), moved)
    for call in (
        lambda: mp.generate_stope_candidates(fw, rules, _econ(), sub),
        lambda: mp.select_stopes_cvar(fw, rules, pool, graph, _econ(), sub, {"au": np.ones((len(vol), 2))}),
    ):
        with pytest.raises(mp.InvalidInput, match="sub-blocked"):
            call()


def test_wireframes_block_fractions_match_the_exact_stope_fractions():
    wf = pytest.importorskip("wireframes")
    nu, nv, nw = 10, 3, 16
    skins = (0.5, 0.75, 1.0, 0.0)
    model, _ = _model(nu, nv, nw, du=4.0, extra_z=1, seed=11, vein=(5.0, 10.0))
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=4.0,
        level_interval_m=LEVEL,
        cell_m=CELL,
        u_count=nu,
        v_count=nv,
        w_count=nw,
    )
    rules = mp.StopeRules(
        length_m=(8.0, 16.0), true_width_m=(2.0, 7.0), skins_m=skins, cutoff_grade=1.0, grade_attr="au"
    )
    pool = mp.generate_stope_candidates(fw, rules, _econ(), model)
    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=3.0)
    )
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
    grid = {
        "protocol": 1,
        "kind": "grid",
        "origin": np.zeros(3),
        "size": np.array(model.size, dtype=np.float64),
        "count": np.array(model.count, dtype=np.int64),
        "rotation": np.zeros(3),
        "columns": {},
        "units": {},
        "categories": {},
        "crs": None,
        "length_unit": "m",
    }
    fractions = {}
    for mesh_core, mesh_dil, c in zip(sel.to_solids(part="core"), sel.to_solids(), sel.selected):
        dil = wf.Mesh.from_minetypes(mesh_dil).block_fraction(grid)
        core = wf.Mesh.from_minetypes(mesh_core).block_fraction(grid)
        nodes, _, f_dil = mp.stope_block_fractions(fw, rules, c)
        np.testing.assert_allclose(dil[nodes], f_dil, atol=1e-9)
        fractions[c.id] = (core, dil)
    again = mp.select_stopes(fw, rules, pool, graph, _econ(), model, fractions=fractions)
    np.testing.assert_allclose(again.by_stope["diluted_tonnes"], sel.by_stope["diluted_tonnes"], rtol=1e-9)


def test_substope_pillars_between_stacked_stopes_of_one_column():
    p = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=3.0)
    assert p.substope_pillar_m == 0.0
    q = mp.PillarRules(mode="fill", rib_pillar_m=4.0, sill_pillar_m=3.0, substope_pillar_m=1.5)
    assert q.substope_pillar_m == 1.5
    assert mp.PillarRules.from_json(q.to_json()) == q and pickle.loads(pickle.dumps(q)) == q
    old = json.dumps({"mode": "fill", "rib_pillar_m": 4.0, "sill_pillar_m": 3.0})
    assert mp.PillarRules.from_json(old).substope_pillar_m == 0.0
    for bad in (-0.5, float("nan"), float("inf")):
        with pytest.raises(mp.InvalidInput):
            mp.PillarRules(mode="fill", rib_pillar_m=4.0, sill_pillar_m=3.0, substope_pillar_m=bad)

    # Brute force: random stacks of candidates sharing strike windows across 3 levels.
    rng = np.random.default_rng(42)
    nu, nv, nw = 12, 3, 20
    model, _ = _model(nu, nv, nw)
    fw = _framework(model, nu, nv, nw)
    skins = (0.5, 1.0, 0.0, 0.0)
    rules = _rules(skins)
    windows = [(0, 3), (3, 6), (2, 5), (7, 10)]
    cands = []
    for i in range(30):
        u0, u1 = windows[int(rng.integers(0, len(windows)))]
        f = float(rng.integers(1, 12))
        cands.append(_candidate(i, int(rng.integers(0, nv)), u0, u1, [(f, f + 3.0)] * (u1 - u0), 1.0))
    pool = _pool(cands)
    cs = pool.candidates
    separated = 0
    for mode, w_sub in (("pillar", 0.0), ("fill", 0.0), ("pillar", 2.5), ("fill", 6.0)):
        pillars = mp.PillarRules(mode=mode, rib_pillar_m=4.0, sill_pillar_m=3.0, substope_pillar_m=w_sub)
        graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
        edges = {tuple(e) for e in graph.edges.tolist()}
        for a, b in itertools.combinations(cs, 2):
            d = _distance(a, b, skins)
            if a.level == b.level:
                width = 4.0
            elif (a.u_start_idx, a.u_end_idx) == (b.u_start_idx, b.u_end_idx):
                width = w_sub
                separated += d > 0.0
            else:
                width = 3.0
            assert ((a.id, b.id) in edges) == _conflict(d, width, mode), (mode, w_sub, a.id, b.id, d)
    assert separated > 20


def _arc_framework(model, nu, nv, nw, radius=40.0, turn=0.1):
    """Model-derived lattice on a vertical arc: every 4 m section turns by `turn` radians."""
    th = turn * (np.repeat(np.arange(nu), nv) + 0.5)
    z = 20.0 * (np.tile(np.arange(nv), nu) + 0.5)
    coords = np.column_stack([radius * np.cos(th), radius * np.sin(th), z])
    normals = np.column_stack([np.cos(th), np.sin(th), np.zeros_like(th)])
    return mp.StopeFramework.model_derived(
        model,
        mid_surface_coords=coords,
        mid_surface_normals=normals,
        section_spacing_m=4.0,
        level_interval_m=20.0,
        cell_m=1.0,
        u_count=nu,
        v_count=nv,
        w_count=nw,
    )


def _closed(coords, triangles):
    half = {}
    for t in triangles.tolist():
        for k in range(3):
            e = (t[k], t[(k + 1) % 3])
            half[e] = half.get(e, 0) + 1
    return all(n == 1 and half.get((b, a)) == 1 for (a, b), n in half.items())


def test_model_derived_frameworks_touch_across_section_frames_and_build_solids():
    nu, nv, nw = 8, 2, 10
    count = (50, 40, 10)
    n = count[0] * count[1] * count[2]
    rng = np.random.default_rng(3)
    cols = {"density": rng.uniform(2.6, 2.9, n), "au": rng.uniform(2.0, 4.0, n)}
    model = Blocks(count, size=(1.0, 1.0, 5.0), origin=(0.0, -5.0, 0.0), columns=cols)
    fw = _arc_framework(model, nu, nv, nw)
    skins = (0.5, 1.0, 2.0, 0.0)
    rules = _rules(skins)
    cands = [
        _candidate(0, 0, 0, 3, [(3.0, 7.0)] * 3, 5.0),
        _candidate(1, 0, 3, 6, [(2.0, 6.0), (3.0, 7.5), (3.5, 6.5)], 4.0),
        _candidate(2, 1, 0, 3, [(3.0, 7.0)] * 3, 3.0),
    ]
    pool = _pool(cands)
    # 0 and 1 share the lattice face u = 12 m where the frame turns; 2 sits above 0 in the
    # same column, and 0's 2 m roof skin reaches into it.
    fill = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="fill", rib_pillar_m=2.0, sill_pillar_m=2.0)
    )
    assert fill.touching.tolist() == [[0, 1], [1, 2]]
    assert fill.edges.tolist() == [[0, 2]]
    pillar = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=2.0, sill_pillar_m=2.0)
    )
    assert pillar.touching.tolist() == [] and pillar.edges.tolist() == [[0, 1], [0, 2], [1, 2]]

    sel = mp.select_stopes(fw, rules, pool, fill, _econ(), model)
    assert sel.report.status == "optimal" and sel.selected_ids.tolist() == [0, 1]
    assert sel.shared_faces.tolist() == [[0, 1]]
    for part in ("core", "diluted"):
        for mesh, c in zip(sel.to_solids(part=part), sel.selected):
            assert mesh.__minetypes__()["kind"] == "mesh"
            assert _closed(mesh.coords, mesh.triangles)
            # One shell per section, each the image of its lattice boxes in that frame.
            nodes, f_core, _ = mp.stope_block_fractions(fw, rules, c)
            assert len(nodes) > 0
            if part == "diluted":
                row = sel.by_stope["stope_id"].tolist().index(c.id)
                assert mesh.volume == pytest.approx(sel.by_stope["backfill_volume_m3"][row], rel=1e-12)
            else:
                assert mesh.volume == pytest.approx(float(np.sum(f_core)) * 5.0, rel=1e-12)


def test_root_odd_cycle_cuts_close_odd_holes_and_keep_enumeration_optima():
    for k in (5, 7, 9):
        ring = np.zeros((k, k))
        for i in range(k):
            ring[i, [i, (i + 1) % k]] = 1.0
        args = (np.ones(k), ring, np.full(k, -np.inf), np.ones(k), np.zeros(k), np.ones(k))
        lp = mp.solve_lp(*args, sense="maximize")
        report, x = mp.solve_mip(
            *args, np.ones(k, dtype=bool), sense="maximize", mip=mp.MipSettings(rel_gap=0.0, node_limit=1)
        )
        assert lp.objective == pytest.approx(k / 2, abs=1e-9)
        assert report.status == "optimal" and report.nodes_explored == 1
        assert report.bound == pytest.approx((k - 1) // 2, abs=1e-9) and report.incumbent == report.bound
        # Brute force over every subset of the ring.
        best = max(
            m.bit_count()
            for m in range(1 << k)
            if all(not (m >> i & 1 and m >> ((i + 1) % k) & 1) for i in range(k))
        )
        assert best == (k - 1) // 2 and float(np.sum(x)) == best


def test_mip_result_does_not_depend_on_thread_count():
    rng = np.random.default_rng(5)
    n = 30
    rows = []
    for _ in range(n):
        idx = np.unique(rng.integers(0, n, size=3))
        if idx.size >= 2:
            r = np.zeros(n)
            r[idx] = 1.0
            rows.append(r)
    weights = rng.uniform(1.0, 5.0, n)
    rows.append(weights)
    a = np.array(rows)
    ub = np.concatenate([np.ones(len(rows) - 1), [0.4 * weights.sum()]])
    c = rng.uniform(1.0, 10.0, n)
    runs = []
    for threads in (1, 2, 4):
        settings = mp.MipSettings(rel_gap=0.0, abs_gap=1e-9, threads=threads, seed=3)
        assert settings.threads == threads and settings.seed == 3
        assert mp.MipSettings.from_json(settings.to_json()) == settings
        report, x = mp.solve_mip(
            c,
            a,
            np.full(len(a), -np.inf),
            ub,
            np.zeros(n),
            np.ones(n),
            np.ones(n, dtype=bool),
            sense="maximize",
            mip=settings,
        )
        assert report.status == "optimal"
        assert np.all(a @ x <= ub + 1e-9)
        runs.append((report.incumbent, report.bound, report.nodes_explored, report.lp_iterations, x.tolist()))
    assert runs[0] == runs[1] == runs[2]
    # Settings saved before threads and seed existed still load, with the defaults.
    legacy = '{"rel_gap":0.0,"abs_gap":1e-9,"time_limit_s":60.0,"node_limit":null,"integrality_tol":1e-6,'
    legacy += '"lp":{"primal_tol":1e-7,"dual_tol":1e-7,"max_iterations":null,"refactor_interval":60}}'
    old = mp.MipSettings.from_json(legacy)
    assert old.threads == 0 and old.seed == 0
    # So do reports saved before failed nodes were counted.
    saved = json.loads(report.to_json())
    assert saved.pop("nodes_failed") == report.nodes_failed == 0
    assert mp.MipReport.from_json(json.dumps(saved)) == report
