"""Generate stope candidates with dilution skins, select non-conflicting stopes, and check CVaR.

Uses the steeply dipping Archean gold vein from ``mp.datasets.orogenic_au_vein(n_levels=5,
n_realisations=20)`` across five 20 m sublevels (-300 to -200 m RL) and 180 m of strike.
Section dynamic programming generates viable stope shapes with planned dilution skins and
checks mass, metal, and true-width balances. Branch-and-cut MIP selection resolves rib and
sill pillar conflicts, verifies exact block-fraction and sub-blocked reserves, traces CVaR
Pareto frontiers (coupled and Benders), tests paste-fill fixed-cost sizing, evaluates
destination recourse, compares competing level elevations, and measures per-realisation
inventory risk.
"""

import itertools

import mineplanning as mp
import numpy as np

n_real = 20
bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=5, n_realisations=n_real)
model = bundle["model"]
fw = bundle["framework"]
rules = bundle["rules"]
pillars = bundle["pillars"]
fill = bundle["fill_pillars"]
econ = bundle["econ"]
costs = bundle["level_opening_costs"]
sims = bundle["realisations"]["au"]
rho_real = bundle["realisations"]["density"]
meta = bundle["meta"]
dip_deg = meta["dip_deg"]
z_base = meta["z_base"]
lvl_h = meta["level_interval_m"]

origin = model["origin"]
size = model["size"]
nx, ny, nz = model["count"]
density = model["columns"]["density"]
au_gpt = model["columns"]["au"]
domain = model["columns"]["domain"]
cell = float(np.prod(size))

# Generate stope candidates by section dynamic programming and verify skin balances.
pool = mp.generate_stope_candidates(fw, rules, econ, model)
best = max(pool.viable_candidates, key=lambda c: c.value)
print(pool)
print(
    f"best candidate id={best.id} on level {best.level} ({z_base + best.level * lvl_h:.0f} RL): "
    f"diluted_tonnes={best.diluted_tonnes:,.1f} t, diluted_grade={best.diluted_grade:.2f} g/t, "
    f"value=${best.value / 1e6:,.2f}M"
)
for c in pool.candidates:
    assert np.isclose(c.designed_tonnes + c.skin_tonnes, c.diluted_tonnes, rtol=1e-12)
    assert np.isclose(c.designed_metal + c.skin_metal, c.diluted_metal, rtol=1e-12)
    assert np.isclose(c.diluted_grade, c.diluted_metal / c.diluted_tonnes, rtol=1e-12)
    assert np.all((c.true_widths >= 3.0 - 1e-9) & (c.true_widths <= 12.0 + 1e-9))

graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)
print(graph)

exact = mp.MipSettings(rel_gap=1e-4, abs_gap=1e-6, time_limit_s=60.0)
sel = mp.select_stopes(fw, rules, pool, graph, econ, model, level_opening_costs=costs, mip=exact)
r = sel.report
print(
    f"{len(sel.selected_ids)} stopes, {r.status}, incumbent ${r.incumbent / 1e6:.2f}M, bound ${r.bound / 1e6:.2f}M"
)
print(f"{len(sel.component_reports)} components; levels opened: {sel.opened_levels.tolist()}")
for name in ("level", "diluted_tonnes", "diluted_grade", "value"):
    print(name, np.round(sel.by_level[name], 2).tolist())

# Check 1: no selected pair shares a conflict edge.
edges = {tuple(e) for e in graph.edges.tolist()}
assert not any(pair in edges for pair in itertools.combinations(sel.selected_ids.tolist(), 2))

# Check 2: exact block-fraction mass and metal balance.
phi = np.zeros(density.size)
for c in sel.selected:
    nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
    phi[nodes] += diluted
assert phi.max() <= 1.0 + 1e-12
tonnes = float((phi * cell * density).sum())
metal = float((phi * cell * density * au_gpt).sum())
for table in (sel.by_stope, sel.by_level, sel.by_domain):
    assert abs(table["diluted_tonnes"].sum() - tonnes) <= 1e-11 * tonnes
    assert abs(table["diluted_metal"].sum() - metal) <= 1e-11 * metal
print(f"balance holds: {tonnes / 1e3:.1f} kt, {metal / 31.1035 / 1e3:.2f} koz Au")

# Closed solids of the selected stopes for a mesh library or scheduler.
solids = sel.to_solids()
assert all(abs(m.volume - v) <= 1e-9 * v for m, v in zip(solids, sel.by_stope["backfill_volume_m3"]))
print(f"{len(solids)} solids, {sum(len(m.triangles) for m in solids)} triangles")

# Sub-blocked reserves: halve high-grade contact cells along x.
cut = (au_gpt >= 1.5) & (au_gpt <= 4.5)
parent = np.repeat(np.arange(density.size), np.where(cut, 2, 1))
second = np.concatenate([[False], parent[1:] == parent[:-1]])
x_len = np.where(cut[parent], 0.5, 1.0)
x_mid = np.where(second, 0.75, 0.5 * x_len)
offset = np.column_stack([x_mid, np.full(parent.size, 0.5), np.full(parent.size, 0.5)]).astype(np.float32)
scale = np.column_stack([x_len, np.ones(parent.size), np.ones(parent.size)]).astype(np.float32)
sub_model = {
    "origin": origin,
    "size": size,
    "count": model["count"],
    "layout": "subblocked",
    "parent": parent.astype(np.uint64),
    "offset": offset,
    "scale": scale,
    "columns": {"density": density[parent], "au": au_gpt[parent], "domain": domain[parent]},
    "units": {"density": "t/m3", "au": "g/t"},
}
copied = mp.select_stopes(fw, rules, pool, graph, econ, sub_model, level_opening_costs=costs, mip=exact)
for q in ("diluted_tonnes", "diluted_metal"):
    assert np.allclose(copied.by_stope[q], sel.by_stope[q], rtol=1e-9)
print(f"sub-blocked: {int(cut.sum())} contact cells halved, exact reserve agreement verified")

# Risk-aware CVaR selection over 20 spatially correlated 3D grade realisations.
risk = {}
for lam in (1.0, 0.0):
    risk[lam] = mp.select_stopes_cvar(
        fw, rules, pool, graph, econ, model, {"au": sims}, lambda_ev=lam, alpha=0.10, mip=exact
    )
    print(
        f"lambda_ev={lam}: {len(risk[lam].selected_ids)} stopes, "
        f"E=${risk[lam].expected_value / 1e6:.2f}M, CVaR=${risk[lam].cvar / 1e6:.2f}M"
    )
front = mp.stope_cvar_frontier(fw, rules, pool, graph, econ, model, {"au": sims}, mip=exact)
print(
    "frontier (CVaR M$, E M$):", [(round(p.cvar / 1e6, 2), round(p.expected_value / 1e6, 2)) for p in front]
)

for p in (*risk.values(), *front):
    worst = np.sort(p.scenario_values)[:2].mean()
    assert abs(p.cvar - worst) <= 1e-9 * (1.0 + abs(worst))
    assert abs(p.scenario_values.mean() - p.expected_value) <= 1e-9 * (1.0 + abs(p.expected_value))
assert all(a.cvar < b.cvar and a.expected_value > b.expected_value for a, b in itertools.pairwise(front))

# Benders scenario cuts reach the same CVaR optimum.
cuts = mp.select_stopes_cvar(
    fw, rules, pool, graph, econ, model, {"au": sims}, lambda_ev=0.0, alpha=0.10, mip=exact, method="benders"
)
assert cuts.report.status == "optimal"
assert abs(cuts.cvar - risk[0.0].cvar) <= 2e-4 * (1.0 + abs(risk[0.0].cvar))
print(
    f"benders, lambda_ev=0.0: {len(cuts.selected_ids)} stopes, CVaR=${cuts.cvar / 1e6:.2f}M, {cuts.report.status}"
)

# Union candidate pool from E-type, P10, and P90 fields with per-realisation density.
p10, p90 = np.percentile(sims, [10.0, 90.0], axis=1)
pools = [pool] + [mp.generate_stope_candidates(fw, rules, econ, model, {"au": q}) for q in (p10, p90)]
union = mp.union_stope_pools(pools)
print(
    f"union pool: {len(union.viable_candidates)} viable shapes from "
    f"{[len(p.viable_candidates) for p in pools]} (E-type, P10, P90)"
)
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
    mip=exact,
)
print(
    f"union pool, lambda_ev=0.0: {len(robust.selected_ids)} stopes, "
    f"E=${robust.expected_value / 1e6:.2f}M, CVaR=${robust.cvar / 1e6:.2f}M"
)

# Check root odd-hole cut on C7 ring conflict graph.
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

# Paste-fill fixed stope development cost sensitivity.
layouts = []
for dev_cost in (0.0, 2.5e5, 6.0e5):
    dev_rules = mp.StopeRules(
        length_m=rules.length_m,
        true_width_m=rules.true_width_m,
        skins_m=rules.skins_m,
        cutoff_grade=rules.cutoff_grade,
        grade_attr=rules.grade_attr,
        wall_step_cells=rules.wall_step_cells,
        stope_development_cost=dev_cost,
    )
    dev_pool = mp.generate_stope_candidates(fw, dev_rules, econ, model)
    dev_graph = mp.build_pillar_conflicts(fw, dev_rules, dev_pool, fill)
    dev = mp.select_stopes(
        fw, dev_rules, dev_pool, dev_graph, econ, model, level_opening_costs=costs, mip=exact
    )
    t = dev.by_stope
    print(
        f"dev cost ${dev_cost / 1e3:,.0f}k: {len(dev.selected_ids)} stopes, "
        f"mean length {(t['u_end'] - t['u_start']).mean():.1f} m, "
        f"{t['diluted_tonnes'].sum() / 1e3:.1f} kt, net ${dev.report.incumbent / 1e6:.2f}M"
    )
    layouts.append((dev_cost, len(dev.selected_ids), dev.report.incumbent))
assert all(a[1] >= b[1] for a, b in itertools.pairwise(layouts))

# Destination recourse on compressed-price stress test (RF = 0.35).
c_mine, c_proc = 35.0, 62.0
lean = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=c_mine),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=90.0,
            recovery=0.93,
            mining_cost_per_t=c_mine,
            processing_cost_per_t=c_proc,
        ),
    ]
).with_revenue_factor(0.35)
lean_rules = mp.StopeRules(
    length_m=rules.length_m,
    true_width_m=rules.true_width_m,
    skins_m=rules.skins_m,
    cutoff_grade=3.5,
    grade_attr="au",
    wall_step_cells=rules.wall_step_cells,
)
lean_pool = mp.union_stope_pools(
    [mp.generate_stope_candidates(fw, lean_rules, lean, model, {"au": q}) for q in (au_gpt, p90)]
)
lean_graph = mp.build_pillar_conflicts(fw, lean_rules, lean_pool, pillars)
routed = {}
for recourse in ("always_mill", "cutoff_waste", "best_destination"):
    r_rec = routed[recourse] = mp.select_stopes_cvar(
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
        mip=exact,
    )
    print(
        f"{recourse:16s}: {len(r_rec.selected_ids)} stopes, E=${r_rec.expected_value / 1e6:.2f}M, "
        f"CVaR=${r_rec.cvar / 1e6:.2f}M, mean waste={r_rec.scenario_waste_tonnes.mean() / 1e3:.1f} kt"
    )
assert routed["best_destination"].cvar >= max(routed["always_mill"].cvar, routed["cutoff_waste"].cvar) - 1e-4

# Competing level-elevation design alternatives: standard sublevels vs half-shifted elevations.
half = 0.5 * lvl_h
alt_fw = mp.StopeFramework.planar(
    model,
    origin=(-half / np.tan(np.radians(dip_deg)), 0.0, z_base + half),
    strike_deg=0.0,
    dip_deg=dip_deg,
    section_spacing_m=5.0,
    level_interval_m=lvl_h,
    cell_m=2.0,
    u_count=36,
    v_count=meta["n_levels"] - 1,
    w_count=20,
)
alt_pool = mp.generate_stope_candidates(alt_fw, rules, econ, model)
design_costs = dict(costs) | {10 + k: 3.8e5 for k in range(meta["n_levels"] - 1)}
design_conflicts = [(k, 10 + k) for k in range(meta["n_levels"] - 1)] + [
    (k + 1, 10 + k) for k in range(meta["n_levels"] - 1)
]
parts = [
    (fw, rules, pool, {k: k for k in range(meta["n_levels"])}),
    (alt_fw, rules, alt_pool, {k: 10 + k for k in range(meta["n_levels"] - 1)}),
]
merged = mp.merge_stope_pools(parts, pillars, design_costs=design_costs, design_conflicts=design_conflicts)
j = mp.select_stope_designs(merged, econ, model, mip=exact)
print(
    f"joint level-elevation alternatives: designs {j.selected_designs.tolist()}, "
    f"{len(j.selected_ids)} stopes, incumbent ${j.report.incumbent / 1e6:.2f}M (base ${sel.report.incumbent / 1e6:.2f}M)"
)
assert j.report.incumbent >= sel.report.incumbent - 1e-2 * abs(sel.report.incumbent)

# Per-realisation inventory and risk profile.
per_real = mp.solve_realisation_stopes(
    fw, rules, pillars, econ, model, {"au": sims}, level_opening_costs=costs, mip=exact
)
lv = per_real.level_summary
print(f"{per_real}: {int((per_real.inclusion_probability >= 0.9).sum())} blocks in >= 90% of layouts")
cross = mp.stope_risk_profile(per_real, econ, model, {"au": sims})
print(
    f"single-realisation layouts mean value: ${cross.summary['value_mean'].min() / 1e6:.2f}M to "
    f"${cross.summary['value_mean'].max() / 1e6:.2f}M"
)

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, INK, TEAL, save
    from matplotlib import patches

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    st = sel.by_stope
    grades = st["diluted_grade"]
    cmap = plt.get_cmap("cividis")
    norm = plt.Normalize(vmin=2.8, vmax=max(9.0, float(grades.max()) + 0.3))
    for row in range(len(st)):
        u0, u1 = float(st["u_start"][row]), float(st["u_end"][row])
        z_lvl = z_base + float(st["level"][row]) * lvl_h
        rect = patches.Rectangle(
            (u0, z_lvl), u1 - u0, lvl_h, facecolor=cmap(norm(float(grades[row]))), edgecolor=INK, lw=1.2
        )
        ax1.add_patch(rect)
        ax1.text(
            0.5 * (u0 + u1),
            z_lvl + 0.5 * lvl_h,
            f"{grades[row]:.1f}",
            ha="center",
            va="center",
            fontsize=7.0,
            color="white" if grades[row] < 7.2 else INK,
            fontweight="bold",
        )
    for lv_i in range(meta["n_levels"] + 1):
        ax1.axhline(z_base + lv_i * lvl_h, color=GRAY, lw=0.7, ls=":")
    ax1.set_xlim(0.0, meta["strike_length_m"])
    ax1.set_ylim(z_base - 4.0, z_base + meta["n_levels"] * lvl_h + 4.0)
    ax1.set_title("Selected stopes in long-section (u vs RL)")
    ax1.set_xlabel("Strike u (m)")
    ax1.set_ylabel("Elevation (m RL)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax1, label="Diluted Au (g/t)")

    dev_costs = [d / 1e3 for d, _, _ in layouts]
    n_stopes = [cnt for _, cnt, _ in layouts]
    net_vals = [v / 1e6 for _, _, v in layouts]
    ax2.plot(dev_costs, net_vals, color=ACCENT, marker="o", lw=2.0, label="Net value (M$)")
    for x_d, y_v, cnt in zip(dev_costs, net_vals, n_stopes):
        ax2.annotate(f"{cnt} stopes", (x_d, y_v), xytext=(4, 6), textcoords="offset points", fontsize=8)
    ax2.set_title("Paste-fill selection vs fixed stope development cost")
    ax2.set_xlabel("Fixed development cost per stope (k$)")
    ax2.set_ylabel("Optimal net value (M$)")
    fig.tight_layout()
    save(fig, "stope_selection_long_section")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8))
    ax1.plot(
        [p.cvar / 1e6 for p in front],
        [p.expected_value / 1e6 for p in front],
        color=ACCENT,
        marker="o",
        ms=5,
        lw=2.0,
        label="CVaR Pareto frontier",
    )
    ax1.scatter(
        [risk[1.0].cvar / 1e6],
        [risk[1.0].expected_value / 1e6],
        color=HIGHLIGHT,
        s=70,
        zorder=5,
        label="Risk-neutral (lambda=1)",
    )
    ax1.scatter(
        [risk[0.0].cvar / 1e6],
        [risk[0.0].expected_value / 1e6],
        color=TEAL,
        s=70,
        zorder=5,
        label="Max CVaR (lambda=0)",
    )
    ax1.set_title("Stope CVaR vs expected value frontier (alpha = 10%)")
    ax1.set_xlabel("CVaR (M$)")
    ax1.set_ylabel("Expected value (M$)")
    ax1.legend(loc="lower left", fontsize=8)

    lvs = lv["level"]
    ax2.vlines(
        lvs,
        lv["diluted_tonnes_p10"] / 1e3,
        lv["diluted_tonnes_p90"] / 1e3,
        color=ACCENT,
        lw=5,
        alpha=0.4,
        label="P10 to P90",
    )
    ax2.scatter(lvs, lv["diluted_tonnes_p50"] / 1e3, color=INK, s=45, zorder=4, label="P50")
    ax2.scatter(
        lvs, lv["diluted_tonnes_mean"] / 1e3, color=HIGHLIGHT, marker="D", s=45, zorder=5, label="Mean"
    )
    ax2.set_xticks(lvs)
    ax2.set_xticklabels([f"L{int(k)}" for k in lvs])
    ax2.set_title("Per-realisation optimal level tonnage quantiles")
    ax2.set_ylabel("Diluted tonnes (kt)")
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "stope_cvar_and_inventory_risk")
except ImportError:
    pass
