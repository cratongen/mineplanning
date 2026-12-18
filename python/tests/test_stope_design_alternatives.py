"""L23: conflicting level-elevation and drift-layout design alternatives in stope selection.

A vertical ore panel, 8 m wide and 45 m along strike, on a block model of 1 x 7.5 x 5 m cells.
Levels are 20 m high and stopes one to three 15 m sections long. A framework is one design
alternative: its levels sit at its own base elevations and its sections at its own strike
offset. With dip 90, strike 0, and no skin, every stope is a stack of axis-aligned boxes on
block faces, so the oracles below are plain NumPy sums and box distances.

The first layout follows the design alternatives of MacRae and Petro (SMP2026 proceedings,
p592 to p596): levels at z = 0 and 20, a level at the overlapping elevation z = 10, and two
drift layouts on that level, 7.5 m apart along strike, of which a design takes one.
"""

import itertools
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks

DU, LEVEL, WIDTH = 15.0, 20.0, 8
SIZE = (1.0, 7.5, 5.0)
RHO, PRICE, COST, DEVELOPMENT = 2.5, 1.0, 3.0, 150.0
CELL_T = float(np.prod(SIZE)) * RHO
EXACT = mp.MipSettings(rel_gap=0.0, abs_gap=0.0)
ALPHA, N_REAL = 0.2, 10


def _econ():
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=1.0),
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


def _rules():
    return mp.StopeRules(
        length_m=(DU, 3 * DU),
        true_width_m=(2.0, float(WIDTH)),
        skins_m=(0.0, 0.0, 0.0, 0.0),
        cutoff_grade=0.0,
        grade_attr="au",
        # One long stope beats the two short ones over the same blocks, so optima are unique.
        stope_development_cost=DEVELOPMENT,
    )


def _model(nz, seed, rich_z=((10.0, 30.0),)):
    """A seeded panel: ore in the core of the width, richer inside the elevation bands
    rich_z and between y = 7.5 and 37.5, and noisy from block to block."""
    count = (WIDTH, 6, nz)
    rng = np.random.default_rng(seed)
    z = (SIZE[2] * (np.arange(nz) + 0.5))[:, None, None]
    y = (SIZE[1] * (np.arange(6) + 0.5))[None, :, None]
    x = (np.arange(WIDTH) + 0.5)[None, None, :]
    core = 1.0 + 5.0 * np.exp(-0.5 * ((x - 4.0) / 1.5) ** 2)
    in_z = np.zeros(z.shape, dtype=bool)
    for lo, hi in rich_z:
        in_z |= (z > lo) & (z < hi)
    factor = np.where(in_z, 1.0, 0.55) * np.where((y > 7.5) & (y < 37.5), 1.0, 0.6)
    au = core * factor * rng.lognormal(0.0, 0.3, size=(nz, 6, WIDTH))
    model = Blocks(count, size=SIZE, columns={"density": np.full(au.size, RHO), "au": au.reshape(-1)})
    return model, au


def _part(model, y0, z0, u_count, v_count):
    """(framework, pool) of the design alternative whose lattice starts at (y0, z0)."""
    fw = mp.StopeFramework.planar(
        model,
        origin=(0.0, y0, z0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=DU,
        level_interval_m=LEVEL,
        cell_m=1.0,
        u_count=u_count,
        v_count=v_count,
        w_count=WIDTH,
    )
    return fw, mp.generate_stope_candidates(fw, _rules(), _econ(), model)


def _boxes(c, y0, z0):
    """World boxes of a candidate, one per section: (k, 3, 2) of [x, y, z] x [lo, hi]."""
    out = []
    for k, (f, h) in enumerate(c.walls):
        y = y0 + (c.u_start_idx + k) * DU
        z = z0 + c.level * LEVEL
        out.append([[f, h], [y, y + DU], [z, z + LEVEL]])
    return np.array(out)


def _fraction(boxes, nz):
    """1 for the blocks inside a stack of boxes; the boxes lie on block faces."""
    centres = [SIZE[a] * (np.arange(n) + 0.5) for a, n in zip((2, 1, 0), (nz, 6, WIDTH))]
    z, y, x = np.meshgrid(*centres, indexing="ij")
    phi = np.zeros(z.shape)
    for (x0, x1), (y0, y1), (z0, z1) in boxes:
        phi[(x > x0) & (x < x1) & (y > y0) & (y < y1) & (z > z0) & (z < z1)] = 1.0
    return phi


def _relation(a, b):
    """(interiors overlap, distance) of two stacks of boxes."""
    overlap, dist = False, np.inf
    for p, q in itertools.product(a, b):
        gap = np.maximum(p[:, 0] - q[:, 1], q[:, 0] - p[:, 1])
        overlap |= bool((gap < 0.0).all())
        dist = min(dist, float(np.hypot.reduce(np.maximum(gap, 0.0))))
    return overlap, dist


class Layout:
    """Merged pool of some design alternatives with NumPy oracles for it."""

    def __init__(self, nz, seed, rich_z, parts, pillars, costs, parents, conflicts):
        self.model, self.au = _model(nz, seed, rich_z)
        self.nz, self.pillars = nz, pillars
        self.costs, self.parents, self.conflicts = costs, parents, conflicts
        built = [_part(self.model, y0, z0, u, v) for y0, z0, u, v, _ in parts]
        self.merged = mp.merge_stope_pools(
            [(fw, _rules(), pool, levels) for (fw, pool), (*_, levels) in zip(built, parts)],
            pillars,
            design_costs=costs,
            design_parents=parents,
            design_conflicts=conflicts,
        )
        # One row per viable candidate, in merged-id order.
        self.ids, self.part, self.cand, self.boxes, self.design = [], [], [], [], []
        for k, (pool, (y0, z0, _, _, levels)) in enumerate(zip(self.merged.pools, parts)):
            for c in pool.candidates:
                if c.is_viable:
                    self.ids.append(c.id)
                    self.part.append(k)
                    self.cand.append(c)
                    self.boxes.append(_boxes(c, y0, z0))
                    self.design.append(levels.get(c.level))
        self.n = len(self.ids)
        self.phi = np.array([_fraction(b, nz).reshape(-1) for b in self.boxes])

    def chain(self, d):
        """A design and its ancestors."""
        out = []
        while d is not None:
            out.append(d)
            d = self.parents.get(d)
        return out

    def excluded(self, a, b):
        """True when the designs of candidates a and b cannot both be selected."""
        if self.design[a] is None or self.design[b] is None:
            return False
        ca, cb = self.chain(self.design[a]), self.chain(self.design[b])
        return any(x != y for k in self.conflicts for x in set(k) & set(ca) for y in set(k) & set(cb))

    def physical_conflict(self, a, b):
        """(conflict, touching): whether the pillar rules forbid mining both stopes, and
        whether the two are compatible and touch ("fill" mode)."""
        ca, cb = self.cand[a], self.cand[b]
        overlap, d = _relation(self.boxes[a], self.boxes[b])
        za, zb = self.boxes[a][0][2], self.boxes[b][0][2]
        if self.part[a] == self.part[b]:
            if ca.level == cb.level:
                width = self.pillars.rib_pillar_m
            elif (ca.u_start_idx, ca.u_end_idx) == (cb.u_start_idx, cb.u_end_idx):
                width = self.pillars.substope_pillar_m
            else:
                width = self.pillars.sill_pillar_m
        elif min(za[1], zb[1]) - max(za[0], zb[0]) > 0.0:
            width = self.pillars.rib_pillar_m
        else:
            width = self.pillars.sill_pillar_m
        fill = self.pillars.mode == "fill"
        conflict = overlap or 0.0 < d < width or (d == 0.0 and not fill)
        return conflict, (not overlap and d == 0.0 and fill)

    def enumerate(self, values):
        """Every feasible selection, by exhaustive search over the viable candidates.

        A selection is feasible when no two of its stopes conflict under the pillar rules and
        the designs they need, ancestors included, hold no two of one conflict set. values
        is (n,) or (n, S). Returns the selections as a boolean (F, n) array, their net value
        (design costs subtracted) with shape (F,) or (F, S), and the designs each one opens
        as a boolean (F, D) array in the order of the sorted design ids.
        """
        n, ids = self.n, sorted(self.costs)
        clash = [[self.physical_conflict(a, b)[0] if a != b else False for b in range(n)] for a in range(n)]
        found = []

        def grow(i, chosen):
            if i == n:
                found.append(chosen)
                return
            grow(i + 1, chosen)
            if not any(clash[i][j] for j in chosen):
                grow(i + 1, [*chosen, i])

        grow(0, [])
        sets = np.zeros((len(found), n), dtype=bool)
        opened = np.zeros((len(found), len(ids)), dtype=bool)
        for row, chosen in enumerate(found):
            sets[row, chosen] = True
            for i in chosen:
                opened[row, [ids.index(d) for d in self.chain(self.design[i])]] = True
        ok = np.ones(len(found), dtype=bool)
        for k in self.conflicts:
            ok &= opened[:, [ids.index(d) for d in k]].sum(axis=1) <= 1
        sets, opened = sets[ok], opened[ok]
        v = np.asarray(values, dtype=np.float64).reshape(n, -1)
        net = sets @ v - (opened @ np.array([self.costs[d] for d in ids]))[:, None]
        return sets, net if np.ndim(values) == 2 else net[:, 0], opened

    def best(self, score):
        """Row of the unique best score."""
        order = np.argsort(score)
        assert score[order[-1]] - score[order[-2]] > 1e-6
        return int(order[-1])

    def stopes(self, row):
        return [self.ids[i] for i in np.flatnonzero(row)]

    def designs(self, row):
        return [sorted(self.costs)[j] for j in np.flatnonzero(row)]

    def scenario_values(self, sims):
        """(n, S) value of each candidate in each realisation, from the block sums."""
        tonnes = self.phi.sum(axis=1) * CELL_T
        metal = self.phi @ sims.reshape(-1, sims.shape[-1]) * CELL_T
        return metal * PRICE - tonnes[:, None] * COST - DEVELOPMENT


def _issue_layout():
    """Levels at z = 0 and 20 (designs 0 and 1), the elevation z = 10 (design 2), and its two
    drift layouts 7.5 m apart along strike (designs 3 and 4)."""
    return Layout(
        nz=8,
        seed=2026,
        rich_z=((10.0, 30.0),),
        parts=[(0.0, 0.0, 3, 2, {0: 0, 1: 1}), (0.0, 10.0, 3, 1, {0: 3}), (7.5, 10.0, 2, 1, {0: 4})],
        pillars=mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=0.0),
        costs={0: 650.0, 1: 480.0, 2: 700.0, 3: 260.0, 4: 90.0},
        parents={3: 2, 4: 2},
        conflicts=[(0, 2), (1, 2), (3, 4)],
    )


def _sims(au, seed=7):
    """Grade realisations, shape (nz, ny, nx, S). The strike ends (y below 7.5 and above
    37.5) move together from one realisation to the next and are richer on average, so a
    drift layout that reaches them earns more and risks more."""
    rng = np.random.default_rng(seed)
    sims = au[..., None] * rng.lognormal(0.0, 0.25, size=(*au.shape, N_REAL))
    ends = rng.lognormal(0.3, 0.7, size=N_REAL)
    sims[:, [0, 5]] *= ends
    return sims


def _check_designs(layout, sel):
    """No two conflicting designs, and every selected stope has its design and its ancestors."""
    designs = set(sel.selected_designs.tolist())
    for k in layout.conflicts:
        assert len(designs & set(k)) <= 1
    needed = set()
    for i in sel.selected_ids.tolist():
        needed |= set(layout.chain(layout.design[layout.ids.index(i)]))
    assert needed <= designs
    # Opening costs are positive, so the optimum opens no design it does not use.
    assert designs == needed
    tags = dict(layout.merged.candidate_designs.tolist())
    assert all(tags.get(i) == layout.design[layout.ids.index(i)] for i in layout.ids)


def test_merged_pool_keeps_part_conflicts_and_skips_pairs_of_excluded_designs():
    lay = _issue_layout()
    m = lay.merged
    assert lay.n == 21 and m.offsets.tolist() == [0, 12, 18]
    assert m.conflicts.candidate_ids.tolist() == lay.ids == list(range(21))
    assert m.design_ids.tolist() == [0, 1, 2, 3, 4]
    assert m.design_costs.tolist() == [650.0, 480.0, 700.0, 260.0, 90.0]
    assert m.design_parents == {3: 2, 4: 2}
    assert [k.tolist() for k in m.design_conflicts] == [[0, 2], [1, 2], [3, 4]]
    assert m.level_designs == [{0: 0, 1: 1}, {0: 3}, {0: 4}]
    edges = {tuple(e) for e in m.conflicts.edges.tolist()}
    crossing = 0
    for a, b in itertools.combinations(range(lay.n), 2):
        conflict, _ = lay.physical_conflict(a, b)
        if lay.part[a] != lay.part[b]:
            # Every pair across these parts lies on designs that exclude each other, so the
            # stopes that would overlap need no edge.
            assert lay.excluded(a, b) and (a, b) not in edges
            crossing += conflict
        else:
            assert ((a, b) in edges) == conflict
    assert crossing > 20
    for rebuilt in (pickle.loads(pickle.dumps(m)), mp.StopeDesignPool.from_json(m.to_json())):
        assert rebuilt == m


def test_selection_matches_brute_force_on_overlapping_levels_and_drift_layouts():
    lay = _issue_layout()
    values = np.array([c.value for c in lay.cand])
    # The pool values are the block sums of the oracle.
    oracle = lay.phi @ (lay.au.reshape(-1) * PRICE - COST) * CELL_T - DEVELOPMENT
    assert values == pytest.approx(oracle, rel=1e-12)
    sets, net, opened = lay.enumerate(values)
    best = lay.best(net)

    sel = mp.select_stope_designs(lay.merged, _econ(), lay.model, mip=EXACT)
    r = sel.report
    assert r.status == "optimal" and r.gap_abs < 1e-9 and r.gap_rel < 1e-12
    assert r.incumbent == pytest.approx(net[best], abs=1e-9)
    assert r.bound == pytest.approx(net[best], abs=1e-9)
    assert sel.expected_value == r.incumbent and sel.cvar is None and sel.alpha is None
    assert sel.selected_ids.tolist() == lay.stopes(sets[best])
    assert sel.selected_designs.tolist() == lay.designs(opened[best])
    _check_designs(lay, sel)
    # The elevation z = 10 wins with one of its drift layouts, so neither level of the
    # other alternative opens: the choice the level formulation cannot make.
    assert 2 in sel.selected_designs and len(set(sel.selected_designs.tolist()) & {3, 4}) == 1
    assert sum(len(c) for c in sel.components) == lay.n
    assert sum(k.incumbent for k in sel.component_reports) == pytest.approx(r.incumbent, abs=1e-9)

    # Mass, metal, and value balance of the parts against the block model.
    picked = [lay.ids.index(i) for i in sel.selected_ids.tolist()]
    phi = lay.phi[picked].sum(axis=0)
    assert phi.max() == 1.0
    tonnes = sum(p.by_stope["diluted_tonnes"].sum() for p in sel.parts)
    metal = sum(p.by_stope["diluted_metal"].sum() for p in sel.parts)
    value = sum(p.by_stope["value"].sum() for p in sel.parts)
    assert tonnes == pytest.approx(phi.sum() * CELL_T, rel=1e-12)
    assert metal == pytest.approx(float(phi @ lay.au.reshape(-1)) * CELL_T, rel=1e-12)
    paid = sum(lay.costs[d] for d in sel.selected_designs.tolist())
    assert value - paid == pytest.approx(r.incumbent, abs=1e-9)
    assert sum(p.expected_value for p in sel.parts) - paid == pytest.approx(r.incumbent, abs=1e-9)
    stope_ids = np.concatenate([p.selected_ids for p in sel.parts])
    assert stope_ids.tolist() == sel.selected_ids.tolist()

    by_design = sel.by_design
    assert by_design["design"].tolist() == [0, 1, 2, 3, 4]
    assert by_design["parent"].tolist() == [-1, -1, -1, 2, 2]
    assert by_design["opening_cost"].tolist() == [lay.costs[d] for d in range(5)]
    assert by_design["design"][by_design["selected"]].tolist() == sel.selected_designs.tolist()
    assert by_design["n_stopes"].sum() == len(picked)
    assert by_design["value"].sum() == pytest.approx(value, rel=1e-12)
    for rebuilt in (pickle.loads(pickle.dumps(sel)), mp.StopeDesignSelection.from_json(sel.to_json())):
        assert rebuilt == sel


@pytest.mark.parametrize("method", ["coupled", "benders"])
@pytest.mark.parametrize("lambda_ev", [0.0, 0.5, 1.0])
def test_cvar_selection_matches_brute_force_over_ten_realisations(method, lambda_ev):
    lay = _issue_layout()
    sims = _sims(lay.au)
    v = lay.scenario_values(sims)
    sets, net, opened = lay.enumerate(v)
    # ALPHA * N_REAL is whole, so the lower-tail CVaR is the mean of the worst realisations.
    cvar = np.sort(net, axis=1)[:, : round(ALPHA * N_REAL)].mean(axis=1)
    score = lambda_ev * net.mean(axis=1) + (1.0 - lambda_ev) * cvar
    best = lay.best(score)

    sel = mp.select_stope_designs_cvar(
        lay.merged,
        _econ(),
        lay.model,
        {"au": sims.reshape(-1, N_REAL)},
        lambda_ev=lambda_ev,
        alpha=ALPHA,
        mip=EXACT,
        method=method,
    )
    r = sel.report
    assert r.status == "optimal" and r.gap_abs < 1e-9
    assert r.incumbent == pytest.approx(score[best], abs=1e-8)
    assert r.bound == pytest.approx(score[best], abs=1e-8)
    assert sel.selected_ids.tolist() == lay.stopes(sets[best])
    assert sel.selected_designs.tolist() == lay.designs(opened[best])
    _check_designs(lay, sel)
    assert sel.scenario_values == pytest.approx(net[best], abs=1e-8)
    assert sel.expected_value == pytest.approx(net[best].mean(), abs=1e-8)
    assert sel.cvar == pytest.approx(cvar[best], abs=1e-8) and sel.alpha == ALPHA
    # The parts hold the stopes alone; the joint values subtract the opening costs once.
    paid = sum(lay.costs[d] for d in sel.selected_designs.tolist())
    parts = sum(p.scenario_values for p in sel.parts)
    assert parts - paid == pytest.approx(sel.scenario_values, abs=1e-8)


def test_risk_aversion_moves_the_selection_to_the_drift_layout_off_the_strike_ends():
    lay = _issue_layout()
    args = (lay.merged, _econ(), lay.model, {"au": _sims(lay.au).reshape(-1, N_REAL)})
    neutral = mp.select_stope_designs_cvar(*args, lambda_ev=1.0, alpha=ALPHA, mip=EXACT)
    averse = mp.select_stope_designs_cvar(*args, lambda_ev=0.0, alpha=ALPHA, mip=EXACT)
    # Layout 3 reaches the strike ends; layout 4 stays between them.
    assert neutral.selected_designs.tolist() == [2, 3] and averse.selected_designs.tolist() == [2, 4]
    assert averse.cvar > neutral.cvar and neutral.expected_value > averse.expected_value


def _sill_layout(mode, sill):
    """Three levels from z = 0 against two from z = 10 that are shifted 7.5 m along strike.
    A level of one alternative excludes the two it overlaps and lies 10 m above or below
    the third: inside a 12 m sill pillar when the two stopes overlap in plan, clear of an
    8 m one."""
    return Layout(
        nz=12,
        seed=11,
        rich_z=((10.0, 30.0), (40.0, 60.0)),
        parts=[(0.0, 0.0, 3, 3, {0: 0, 1: 1, 2: 2}), (7.5, 10.0, 2, 2, {0: 10, 1: 11})],
        pillars=mp.PillarRules(mode=mode, rib_pillar_m=4.0, sill_pillar_m=sill),
        costs={0: 300.0, 1: 340.0, 2: 280.0, 10: 420.0, 11: 390.0},
        parents={},
        conflicts=[(0, 10), (1, 10), (1, 11), (2, 11)],
    )


@pytest.mark.parametrize(("mode", "sill"), [("pillar", 12.0), ("fill", 12.0), ("fill", 8.0)])
def test_sill_pillar_conflicts_across_frameworks_match_box_distances(mode, sill):
    lay = _sill_layout(mode, sill)
    edges = {tuple(e) for e in lay.merged.conflicts.edges.tolist()}
    touching = {tuple(e) for e in lay.merged.conflicts.touching.tolist()}
    near = clear = 0
    for a, b in itertools.combinations(range(lay.n), 2):
        conflict, touch = lay.physical_conflict(a, b)
        if lay.part[a] != lay.part[b] and lay.excluded(a, b):
            assert (a, b) not in edges | touching
            continue
        assert ((a, b) in edges) == conflict, (a, b)
        assert ((a, b) in touching) == touch, (a, b)
        if lay.part[a] != lay.part[b]:
            near += conflict
            clear += not conflict
    # With the 12 m pillar, compatible pairs across the frameworks fall on both sides of it.
    assert (near, clear) == ((32, 4) if sill == 12.0 else (0, 36))

    values = np.array([c.value for c in lay.cand])
    sets, net, opened = lay.enumerate(values)
    best = lay.best(net)
    sel = mp.select_stope_designs(lay.merged, _econ(), lay.model, mip=EXACT)
    assert sel.report.status == "optimal" and sel.report.gap_abs < 1e-9
    assert sel.report.incumbent == pytest.approx(net[best], abs=1e-9)
    assert sel.selected_ids.tolist() == lay.stopes(sets[best])
    assert sel.selected_designs.tolist() == lay.designs(opened[best])
    _check_designs(lay, sel)
    for a, b in itertools.combinations(sel.selected_ids.tolist(), 2):
        assert not lay.physical_conflict(lay.ids.index(a), lay.ids.index(b))[0]
    # The rich bands sit on a level of each alternative. The 8 m pillar lets the selection
    # take both; the 12 m pillar keeps it inside one framework.
    mixed = all(len(p.selected_ids) > 0 for p in sel.parts)
    assert mixed == (sill == 8.0)
    if mode == "fill":
        faces = {tuple(e) for e in sel.shared_faces.tolist()}
        chosen = set(sel.selected_ids.tolist())
        assert faces == {e for e in touching if set(e) <= chosen}


def test_one_design_per_level_repeats_level_opening_costs_bit_for_bit():
    model, au = _model(8, 2026)
    fw, pool = _part(model, 0.0, 0.0, 3, 2)
    rules, econ = _rules(), _econ()
    pillars = mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=0.0)
    graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
    # Level 1 costs more than its stopes earn, so the cost decides what opens.
    costs = {0: 650.0, 1: 2.0e4}
    merged = mp.merge_stope_pools([(fw, rules, pool, {0: 0, 1: 1})], pillars, design_costs=costs)
    assert merged.pools[0] == pool and merged.conflicts == graph

    def same(a, b):
        assert (a.status, a.incumbent, a.bound, a.gap_abs, a.gap_rel) == (
            b.status,
            b.incumbent,
            b.bound,
            b.gap_abs,
            b.gap_rel,
        )
        assert (a.nodes_explored, a.nodes_failed, a.lp_iterations) == (
            b.nodes_explored,
            b.nodes_failed,
            b.lp_iterations,
        )

    def same_tables(a, b):
        for name in ("by_stope", "by_level", "by_domain", "rejections"):
            ta, tb = getattr(a, name), getattr(b, name)
            assert ta.column_names == tb.column_names
            for col in ta.column_names:
                if (name, col) == ("by_level", "opening_cost"):
                    # The design path charges the cost to the design: see by_design.
                    assert tb[col].tolist() == [0.0] * len(tb)
                    continue
                assert np.array_equal(ta[col], tb[col], equal_nan=ta[col].dtype.kind == "f"), (name, col)

    old = mp.select_stopes(fw, rules, pool, graph, econ, model, level_opening_costs=costs, mip=EXACT)
    new = mp.select_stope_designs(merged, econ, model, mip=EXACT)
    assert old.opened_levels.tolist() == new.selected_designs.tolist() == [0]
    assert old.selected_ids.tolist() == new.selected_ids.tolist()
    same(old.report, new.report)
    assert len(old.component_reports) == len(new.component_reports)
    for a, b in zip(old.component_reports, new.component_reports):
        same(a, b)
    assert [c.tolist() for c in old.components] == [c.tolist() for c in new.components]
    assert old.expected_value == new.expected_value
    same_tables(old, new.parts[0])
    assert (
        old.by_level["opening_cost"].tolist()
        == new.by_design["opening_cost"][new.by_design["selected"]].tolist()
    )
    assert old.shared_faces.tolist() == new.shared_faces.tolist()

    real = {"au": _sims(au, seed=3).reshape(-1, N_REAL)}
    for method in ("coupled", "benders"):
        kwargs = {"lambda_ev": 0.3, "alpha": ALPHA, "mip": EXACT, "method": method}
        old = mp.select_stopes_cvar(
            fw, rules, pool, graph, econ, model, real, level_opening_costs=costs, **kwargs
        )
        new = mp.select_stope_designs_cvar(merged, econ, model, real, **kwargs)
        assert old.opened_levels.tolist() == new.selected_designs.tolist()
        assert old.selected_ids.tolist() == new.selected_ids.tolist()
        same(old.report, new.report)
        assert (old.expected_value, old.cvar, old.alpha) == (new.expected_value, new.cvar, new.alpha)
        assert old.scenario_values.tolist() == new.scenario_values.tolist()
        same_tables(old, new.parts[0])


def test_invalid_design_inputs_raise():
    model, _ = _model(8, 2026)
    fw, pool = _part(model, 0.0, 0.0, 3, 2)
    rules = _rules()
    pillars = mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=0.0)
    part = (fw, rules, pool, {0: 0, 1: 1})

    def merge(parts=(part,), costs=None, **kwargs):
        return mp.merge_stope_pools(
            list(parts), pillars, design_costs=costs or {0: 1.0, 1: 2.0, 2: 3.0}, **kwargs
        )

    for call, text in [
        (lambda: merge(parts=()), "at least one part"),
        (lambda: merge(parts=[(fw, rules, pool)]), "level_designs"),
        (lambda: merge(parts=[(fw, rules, pool, {5: 0})]), "no level 5"),
        (lambda: merge(parts=[(fw, rules, pool, {0: 9})]), "not a design id"),
        (lambda: merge(parts=[(fw, rules, pool, {0: -1})]), "integer in"),
        (lambda: merge(costs={0: -1.0, 1: 2.0}), "finite and >= 0"),
        (lambda: merge(costs={0: float("nan"), 1: 2.0}), "finite and >= 0"),
        (lambda: merge(design_parents={0: 7}), "not a design id"),
        (lambda: merge(design_parents={0: 1, 1: 0}), "cycle"),
        (lambda: merge(design_conflicts=[(0, 0)]), "two or more"),
        (lambda: merge(design_conflicts=[(0, 8)]), "not a design id"),
        (lambda: mp.merge_stope_pools([part], "pillar", design_costs={0: 1.0, 1: 1.0}), "PillarRules"),
    ]:
        with pytest.raises(mp.InvalidInput, match=text):
            call()

    other, _ = _model(12, 1)
    fw_other, pool_other = _part(other, 0.0, 0.0, 3, 2)
    with pytest.raises(mp.InvalidInput, match="block grid"):
        merge(parts=[part, (fw_other, rules, pool_other, {})])
    merged = merge()
    with pytest.raises(mp.InvalidInput, match="StopeDesignPool"):
        mp.select_stope_designs(pool, _econ(), model)
    with pytest.raises(mp.InvalidInput):
        mp.select_stope_designs(merged, _econ(), np.ones(7), {"au": np.ones(7)})
    with pytest.raises(mp.InvalidInput, match="cure_lag_days"):
        mp.select_stope_designs(merged, _econ(), model, cure_lag_days=-1.0)
