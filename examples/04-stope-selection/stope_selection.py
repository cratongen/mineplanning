"""Select non-conflicting stopes on a dipping vein and report exact reserves.

The vein and lattice are those of the stope candidate example: strike 0 runs u along grid +y,
and the vein dips 76 degrees. Every viable candidate gets its mined envelope (core plus
dilution skins), pairs closer than the rib or sill pillar conflict, and the in-house
branch-and-bound solver picks the most valuable compatible set, one MIP per connected
component. Reserves come from the exact volume of each stope solid inside each block, or
inside each sub-block of a sub-blocked model.
"""

import itertools

import mineplanning as mp
import numpy as np

dip_deg = 76.0
origin = np.array([-20.0, 0.0, -5.0])
size = np.array([1.0, 2.0, 5.0])
count = np.array([52, 20, 14])
nx, ny, nz = count
iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
cx = origin[0] + (ix.ravel() + 0.5) * size[0]
cy = origin[1] + (iy.ravel() + 0.5) * size[1]
cz = origin[2] + (iz.ravel() + 0.5) * size[2]
w = cx + cz / np.tan(np.radians(dip_deg))  # lattice coordinate across the vein
density = np.full(cx.size, 2.85)


def au_at(x, y, z):
    """Vein grade at a point. The grade varies along strike, so some windows pay and some do not."""
    across = x + z / np.tan(np.radians(dip_deg))
    return np.where(np.abs(across - 12.0) <= 2.5, 4.0 + 3.0 * np.sin(y / 7.0) ** 2, 0.4)


au_gpt = au_at(cx, cy, cz)
domain = np.where(cz < 30.0, 1, 2).astype(np.int32)


class Blocks:
    """Any object whose __minetypes__() has kind "block_model" is a valid input."""

    def __minetypes__(self) -> dict:
        return {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": origin,
            "size": size,
            "count": count,
            "columns": {"density": density, "au": au_gpt, "domain": domain},
            "units": {"density": "t/m3", "au": "g/t"},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }


model = Blocks()
fw = mp.StopeFramework.planar(
    model,
    origin=(0.0, 0.0, 0.0),
    strike_deg=0.0,
    dip_deg=dip_deg,
    section_spacing_m=2.0,
    level_interval_m=15.0,
    cell_m=1.0,
    u_count=20,
    v_count=4,
    w_count=30,
)
rules = mp.StopeRules(
    length_m=(6.0, 12.0),
    true_width_m=(3.0, 10.0),
    skins_m=(0.5, 0.5, 0.3, 0.3),
    cutoff_grade=2.5,
    grade_attr="au",
)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=60.0,
            recovery=0.92,
            mining_cost_per_t=45.0,
            processing_cost_per_t=25.0,
        ),
    ]
)
pool = mp.generate_stope_candidates(fw, rules, econ, model)

# Stacked stopes with the same strike window on adjacent levels are substopes of one
# column; they keep substope_pillar_m (here 2 m) instead of the 5 m sill pillar.
pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0, substope_pillar_m=2.0)
graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
print(graph)

sel = mp.select_stopes(
    fw,
    rules,
    pool,
    graph,
    econ,
    model,
    level_opening_costs={0: 2.0e4, 1: 2.0e4, 2: 2.0e4, 3: 2.0e4},
    mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0),
)
r = sel.report
print(f"{len(sel.selected_ids)} stopes, {r.status}, incumbent {r.incumbent:.1f}, bound {r.bound:.1f}")
print(f"{len(sel.component_reports)} components; levels opened: {sel.opened_levels.tolist()}")
for name in ("level", "diluted_tonnes", "diluted_grade", "value"):
    print(name, np.round(sel.by_level[name], 2).tolist())

# Check 1: no selected pair shares a conflict edge.
edges = {tuple(e) for e in graph.edges.tolist()}
assert not any(pair in edges for pair in itertools.combinations(sel.selected_ids.tolist(), 2))

# Check 2: mass and metal balance. Stope, level, and domain tables all sum to the block
# fraction totals, and the fractions of disjoint stopes never exceed one block.
cell = float(np.prod(size))
phi = np.zeros(cx.size)
for c in sel.selected:
    nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
    phi[nodes] += diluted
assert phi.max() <= 1.0 + 1e-12
tonnes = float((phi * cell * density).sum())
metal = float((phi * cell * density * au_gpt).sum())
for table in (sel.by_stope, sel.by_level, sel.by_domain):
    assert abs(table["diluted_tonnes"].sum() - tonnes) <= 1e-11 * tonnes
    assert abs(table["diluted_metal"].sum() - metal) <= 1e-11 * metal
print(f"balance holds: {tonnes:.1f} t, {metal:.1f} g")

# Closed solids of the selected stopes for a mesh library or a scheduler.
solids = sel.to_solids()
assert all(abs(m.volume - v) <= 1e-9 * v for m, v in zip(solids, sel.by_stope["backfill_volume_m3"]))
print(f"{len(solids)} solids, {sum(len(m.triangles) for m in solids)} triangles")

# Sub-blocked reserves. Cells within 1.2 m of a vein contact split into x halves; the rest
# stay whole. The selection keeps the pool's candidate values, and the reserves read the
# exact volume of each stope solid inside each sub-block.
cut = np.abs(np.abs(w - 12.0) - 2.5) < 1.2
parent = np.repeat(np.arange(cx.size), np.where(cut, 2, 1))
second = np.concatenate([[False], parent[1:] == parent[:-1]])
x_len = np.where(cut[parent], 0.5, 1.0)
x_mid = np.where(second, 0.75, 0.5 * x_len)
offset = np.column_stack([x_mid, np.full(parent.size, 0.5), np.full(parent.size, 0.5)]).astype(np.float32)
scale = np.column_stack([x_len, np.ones(parent.size), np.ones(parent.size)]).astype(np.float32)


def sub_blocked(au):
    return {
        "origin": origin,
        "size": size,
        "count": count,
        "layout": "subblocked",
        "parent": parent.astype(np.uint64),
        "offset": offset,
        "scale": scale,
        "columns": {"density": density[parent], "au": au, "domain": domain[parent]},
        "units": {"density": "t/m3", "au": "g/t"},
    }


costs = {0: 2.0e4, 1: 2.0e4, 2: 2.0e4, 3: 2.0e4}
exact = mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0)
copied = mp.select_stopes(
    fw, rules, pool, graph, econ, sub_blocked(au_gpt[parent]), level_opening_costs=costs, mip=exact
)
sx = cx[parent] + (x_mid - 0.5) * size[0]
resolved = mp.select_stopes(
    fw,
    rules,
    pool,
    graph,
    econ,
    sub_blocked(au_at(sx, cy[parent], cz[parent])),
    level_opening_costs=costs,
    mip=exact,
)

# Check 2b: halves that copy their cell's grade give the block-model tonnes and metal. The
# density is 2.85 everywhere, so halves graded at their own centre keep the tonnes and move
# only the metal.
for q in ("diluted_tonnes", "diluted_metal"):
    assert np.allclose(copied.by_stope[q], sel.by_stope[q], rtol=1e-9)
assert np.allclose(resolved.by_stope["diluted_tonnes"], sel.by_stope["diluted_tonnes"], rtol=1e-9)
print(
    f"sub-blocked: {int(cut.sum())} contact cells halved, diluted metal "
    f"{resolved.by_stope['diluted_metal'].sum():.1f} g against {sel.by_stope['diluted_metal'].sum():.1f} g"
)

# Risk-aware selection over seeded grade realisations: each strike section of the vein gets
# a lognormal grade factor per realisation, so windows differ in risk as well as in mean.
n_real = 20
rng = np.random.default_rng(42)
section = iy.ravel()
factor = rng.lognormal(mean=-0.08, sigma=0.4, size=(ny, n_real))
sims = au_gpt[:, None] * factor[section]  # block-major, shape (N, S)
risk = {}
for lam in (1.0, 0.0):
    risk[lam] = mp.select_stopes_cvar(
        fw,
        rules,
        pool,
        graph,
        econ,
        model,
        {"au": sims},
        lambda_ev=lam,
        alpha=0.10,
        mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0),
    )
    print(
        f"lambda_ev={lam}: {len(risk[lam].selected_ids)} stopes, E={risk[lam].expected_value:.1f}, CVaR={risk[lam].cvar:.1f}"
    )
front = mp.stope_cvar_frontier(
    fw, rules, pool, graph, econ, model, {"au": sims}, mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6)
)
print("frontier (CVaR, E):", [(round(p.cvar, 1), round(p.expected_value, 1)) for p in front])

# Check 3: each CVaR is the mean of the worst 10% (2 of 20) realisations, the mean of the
# realisation values is the expected value, and the frontier trades expected value for CVaR.
for p in (*risk.values(), *front):
    worst = np.sort(p.scenario_values)[:2].mean()
    assert abs(p.cvar - worst) <= 1e-9 * (1.0 + abs(worst))
    assert abs(p.scenario_values.mean() - p.expected_value) <= 1e-9 * (1.0 + abs(p.expected_value))
assert all(a.cvar < b.cvar and a.expected_value > b.expected_value for a, b in itertools.pairwise(front))
assert abs(front[0].expected_value - risk[1.0].expected_value) <= 1e-6 * abs(risk[1.0].expected_value)
assert front[-1].cvar >= risk[0.0].cvar - 1e-6 * abs(risk[0.0].cvar)

# Check 4: Benders scenario cuts keep the 20 dense realisation rows out of the MIP and add one
# cut per round instead. They reach the same selection, objective, and bound.
cuts = mp.select_stopes_cvar(
    fw,
    rules,
    pool,
    graph,
    econ,
    model,
    {"au": sims},
    lambda_ev=0.0,
    alpha=0.10,
    mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0),
    method="benders",
)
assert cuts.report.status == "optimal"
assert cuts.selected_ids.tolist() == risk[0.0].selected_ids.tolist()
for a, b in (
    (cuts.report.incumbent, risk[0.0].report.incumbent),
    (cuts.report.bound, risk[0.0].report.bound),
):
    assert abs(a - b) <= 1e-6 * (1.0 + abs(b))
print(f"benders, lambda_ev=0.0: {len(cuts.selected_ids)} stopes, CVaR={cuts.cvar:.1f}, {cuts.report.status}")

# Per-realisation density and the union of candidate pools. Shapes generated on the P10 and
# P90 grade fields (the 10th and 90th percentiles of the realisations) join the E-type pool;
# density varies by realisation with the grade, by up to 2 percent.
p10, p90 = np.percentile(sims, [10.0, 90.0], axis=1)
pools = [pool] + [mp.generate_stope_candidates(fw, rules, econ, model, {"au": q}) for q in (p10, p90)]
union = mp.union_stope_pools(pools)
print(
    f"union pool: {len(union.viable_candidates)} viable shapes from "
    f"{[len(p.viable_candidates) for p in pools]} (E-type, P10, P90)"
)
rho_real = density[:, None] * (1.0 + 0.02 * np.tanh(factor[section] - 1.0))
union_graph = mp.build_pillar_conflicts(fw, rules, union, pillars)
robust = mp.select_stopes_cvar(
    fw,
    rules,
    union,
    union_graph,
    econ,
    model,
    {"au": sims, "density": rho_real},
    lambda_ev=0.0,
    alpha=0.10,
    mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0),
)
print(
    f"union pool, lambda_ev=0.0: {len(robust.selected_ids)} stopes, "
    f"E={robust.expected_value:.1f}, CVaR={robust.cvar:.1f}"
)

# Check 5: the union holds each shape once, and its reserves are the realisation means of
# the exact tonnes and metal.
keys = [(c.level, c.u_start_idx, c.u_end_idx, c.walls.tobytes()) for c in union.candidates]
assert len(set(keys)) == len(keys)
phi = np.zeros(cx.size)
for c in robust.selected:
    nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
    phi[nodes] += diluted
tonnes = float((phi[:, None] * cell * rho_real).mean(axis=1).sum())
metal = float((phi[:, None] * cell * rho_real * sims).mean(axis=1).sum())
for table in (robust.by_stope, robust.by_level, robust.by_domain):
    assert abs(table["diluted_tonnes"].sum() - tonnes) <= 1e-11 * tonnes
    assert abs(table["diluted_metal"].sum() - metal) <= 1e-11 * metal

# Check 6: root cuts. On the odd hole C7 (seven stopes in a ring, each conflicting with its
# two neighbours) the LP relaxation puts every stope at 0.5 for a bound of 3.5. The root
# odd-cycle cut, a Chvatal-Gomory combination of the seven conflict rows rounded by MIR,
# proves the integer optimum 3 without branching.
k = 7
ring = np.zeros((k, k))
for i in range(k):
    ring[i, [i, (i + 1) % k]] = 1.0
args = (np.ones(k), ring, np.full(k, -np.inf), np.ones(k), np.zeros(k), np.ones(k))
lp = mp.solve_lp(*args, sense="maximize")
report, _ = mp.solve_mip(
    *args, np.ones(k, dtype=bool), sense="maximize", mip=mp.MipSettings(rel_gap=0.0, node_limit=1)
)
print(f"C7: LP bound {lp.objective:.2f}, root bound after cuts {report.bound:.2f}, {report.status}")
assert abs(lp.objective - 3.5) <= 1e-9 and abs(report.bound - 3.0) <= 1e-9
assert report.status == "optimal" and report.nodes_explored == 1

# A fixed development cost per stope (its access and slot raise), paid once by every selected
# stope. In "fill" mode with no rib pillar, touching stopes are compatible, so one stretch of
# vein can go to a few long stopes or to more short ones. A longer stope spreads the cost
# over more tonnes (Nhleko, Mabala and Musingwini, SMP2026 proceedings, p607 and p611 to
# p612), and the selection moves to fewer, longer stopes as the cost grows.
fill = mp.PillarRules(mode="fill", rib_pillar_m=0.0, sill_pillar_m=5.0, substope_pillar_m=2.0)
p_net, c_stope = 60.0 * 0.92, 45.0 + 25.0
layouts = []
for dev_cost in (0.0, 5.0e4, 1.5e5):
    dev_rules = mp.StopeRules(
        length_m=(6.0, 12.0),
        true_width_m=(3.0, 10.0),
        skins_m=(0.5, 0.5, 0.3, 0.3),
        cutoff_grade=2.5,
        grade_attr="au",
        stope_development_cost=dev_cost,
    )
    dev_pool = mp.generate_stope_candidates(fw, dev_rules, econ, model)
    dev_graph = mp.build_pillar_conflicts(fw, dev_rules, dev_pool, fill)
    dev = mp.select_stopes(
        fw, dev_rules, dev_pool, dev_graph, econ, model, level_opening_costs=costs, mip=exact
    )
    t = dev.by_stope
    print(
        f"development cost {dev_cost:,.0f}: {len(dev.selected_ids)} stopes, "
        f"mean length {(t['u_end'] - t['u_start']).mean():.1f} m, "
        f"{t['diluted_tonnes'].sum():.1f} t, net value {dev.report.incumbent:.1f}"
    )
    # Check 7: value balance. Each stope is worth its exact metal and tonnes at the model
    # prices, less the development cost.
    margin = t["diluted_metal"] * p_net - t["diluted_tonnes"] * c_stope
    assert np.allclose(t["value"], margin - dev_cost, rtol=1e-12, atol=1e-6)
    layouts.append((dev_cost, len(dev.selected_ids), dev.report.incumbent))

# A layout chosen under a cost is also feasible without it, so its net value is at most the
# value of the free selection less the cost of each of its stopes, and the count never grows.
free_value = layouts[0][2]
assert all(value <= free_value - d * k + 1e-6 for d, k, value in layouts)
assert all(a[1] >= b[1] for a, b in itertools.pairwise(layouts))

# Destination recourse. The risk-aware selections above mill every blasted stope in every
# realisation. In a lean case, 30 percent of the price with 20 of mining and 50 of processing
# per tonne, the break-even grade is 70 / 16.56 = 4.23 g/t and the marginal grade
# 50 / 16.56 = 3.02 g/t, and some realisations leave a stope below them. "cutoff_waste" sends
# a stope under the 4.2 g/t cut-off to waste, where it pays its mining cost alone (Nhleko,
# Mabala and Musingwini, SMP2026 proceedings, p607). "best_destination" wastes it only under
# the marginal grade. Both rules read the realised grade of the stope at the blast, so their
# values are an upper bound on what grade control can deliver.
c_mine, c_proc = 20.0, 50.0
lean = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=c_mine),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=60.0,
            recovery=0.92,
            mining_cost_per_t=c_mine,
            processing_cost_per_t=c_proc,
        ),
    ]
).with_revenue_factor(0.3)
p_lean = 0.3 * 60.0 * 0.92
lean_rules = mp.StopeRules(
    length_m=(6.0, 12.0),
    true_width_m=(3.0, 10.0),
    skins_m=(0.5, 0.5, 0.3, 0.3),
    cutoff_grade=4.2,
    grade_attr="au",
)
lean_pool = mp.union_stope_pools(
    [mp.generate_stope_candidates(fw, lean_rules, lean, model, {"au": q}) for q in (au_gpt, p90)]
)
lean_graph = mp.build_pillar_conflicts(fw, lean_rules, lean_pool, pillars)
routed = {}
for recourse in ("always_mill", "cutoff_waste", "best_destination"):
    r = routed[recourse] = mp.select_stopes_cvar(
        fw,
        lean_rules,
        lean_pool,
        lean_graph,
        lean,
        model,
        {"au": sims},
        lambda_ev=0.0,
        alpha=0.10,
        recourse=recourse,
        mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6, time_limit_s=60.0),
    )
    milled, waste = r.scenario_milled_tonnes, r.scenario_waste_tonnes
    print(
        f"{recourse}: {len(r.selected_ids)} stopes, E={r.expected_value:.1f}, CVaR={r.cvar:.1f}, "
        f"mean mill feed {milled.mean():.1f} t, mean waste {waste.mean():.1f} t "
        f"in {int((waste > 0).sum())} of {n_real} realisations"
    )
    # Check 8: mass and value balance of the routed stopes. In every realisation the mill
    # feed and the waste add up to the blasted tonnes, and the value is the mill feed at the
    # mill's prices less the mining cost of the waste.
    phi = np.zeros(cx.size)
    for c in r.selected:
        nodes, _, diluted = mp.stope_block_fractions(fw, lean_rules, c)
        phi[nodes] += diluted
    blasted = float((phi * cell * density).sum())
    assert np.allclose(milled + waste, blasted, rtol=1e-11, atol=0.0)
    assert abs(r.by_stope["diluted_tonnes"].sum() - blasted) <= 1e-11 * blasted
    value = r.scenario_milled_metal * p_lean - milled * (c_mine + c_proc) - waste * c_mine
    assert np.allclose(r.scenario_values, value, rtol=1e-9, atol=1e-6)
    assert abs(r.by_stope["value"].sum() - r.expected_value) <= 1e-9 * abs(r.expected_value)

# The 4.2 g/t cut-off sits above the marginal grade, so "cutoff_waste" wastes stopes that
# would lose less in the mill and its CVaR ends below the linear one. The best destination
# is worth at least the other two rules in every realisation of every stope, so its largest
# CVaR is at least theirs.
assert routed["always_mill"].scenario_waste_tonnes.max() == 0.0
assert routed["best_destination"].cvar >= max(routed["always_mill"].cvar, routed["cutoff_waste"].cvar) - 1e-6
