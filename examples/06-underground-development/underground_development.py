"""Lay out a decline, level accesses, and ore drives for selected stopes, then reselect.

The vein and lattice are those of the stope selection example (strike 0 runs u along grid +y,
and the vein dips 76 degrees), with gold at 90 per gram to pay for the development. The decline spirals down beside the orebody in
graded Dubins legs (minimum radius 25 m, gradient 1 in 7). Each opened level gets an access
crosscut to a junction outside the stope standoff and an ore drive along strike on the
footwall side. The cost of the decline and access to each level then feeds back into stope
selection as a level opening cost, until the selection repeats.
"""

import collections
import math

import mineplanning as mp
import numpy as np

# One graded Dubins path: a decline leg from a portal to a level waypoint 60 m lower.
path = mp.dubins_path_3d(
    (0.0, 0.0, 0.0, 90.0), (40.0, 30.0, -60.0, 270.0), min_radius_m=25.0, max_gradient=1 / 7
)
print(
    f"{path.word} {path.altitude_case}: plan {path.planar_length_m:.2f} m, "
    f"{path.loop_count} loops of {path.loop_radius_m:.2f} m, shortest flat path {path.shortest_planar_length_m:.2f} m"
)

# Check 1: integrating the reported arcs and straights lands on the end pose, and no arc is
# tighter than the radius or steeper than the gradient. The plan length equals |dz| / g
# whenever the climb, not the plan geometry, sets the length.
x, y, z = 0.0, 0.0, 0.0
psi = 0.0  # azimuth 90 (east) as a counter-clockwise angle from +x
for turn, s, r, g in path.segments:
    if turn == "S":
        x, y = x + s * math.cos(psi), y + s * math.sin(psi)
    else:
        sign = 1.0 if turn == "L" else -1.0
        cx, cy = x - sign * r * math.sin(psi), y + sign * r * math.cos(psi)
        psi += sign * s / r
        x, y = cx + sign * r * math.sin(psi), cy - sign * r * math.cos(psi)
        assert r >= 25.0 - 1e-9
    assert abs(g) <= 1 / 7 + 1e-12
    z += g * s
assert max(abs(x - 40.0), abs(y - 30.0), abs(z + 60.0)) <= 1e-7
assert abs(path.planar_length_m - max(path.shortest_planar_length_m, 60.0 * 7)) <= 1e-6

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
au_gpt = np.where(np.abs(w - 12.0) <= 2.5, 4.0 + 3.0 * np.sin(cy / 7.0) ** 2, 0.4)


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
            "columns": {"density": density, "au": au_gpt},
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
            price=90.0,
            recovery=0.92,
            mining_cost_per_t=45.0,
            processing_cost_per_t=25.0,
        ),
    ]
)
pool = mp.generate_stope_candidates(fw, rules, econ, model)
graph = mp.build_pillar_conflicts(
    fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)
)
dev = mp.DevelopmentRules(
    portal_pose=(-160.0, 20.0, 80.0, 90.0),
    stope_standoff_m=20.0,
    footwall_drive_offset_m=8.0,
)

sel, layout, passes = mp.optimize_stopes_with_development(
    fw, rules, pool, graph, dev, econ, model, mip=mp.MipSettings(rel_gap=0.0, abs_gap=1e-6)
)
for i, p in enumerate(passes):
    costs = {k: round(v) for k, v in p.level_opening_costs.items()}
    print(f"pass {i}: {len(p.selected_ids)} stopes, net {p.net_value:,.0f}, opening costs {costs}")
print(
    f"decline at {np.round(layout.decline_xy, 1).tolist()}, min stope clearance {layout.min_stope_clearance_m:.2f} m"
)
seg, lv = layout.segments, layout.by_level
for name in ("level", "decline_m", "access_m", "ore_drive_m", "opening_cost"):
    print(name, np.round(lv[name], 1).tolist())

# Check 2: every heading keeps the standoff (ore drives excepted), segment and level tables
# balance, and the reported net values come from the same stope values and opening costs.
assert layout.min_stope_clearance_m >= dev.stope_standoff_m - 1e-9
for k, name in ((0, "decline_m"), (1, "access_m"), (2, "ore_drive_m")):
    assert abs(lv[name].sum() - seg["length_m"][seg["kind"] == k].sum()) <= 1e-9
assert abs(lv["total_cost"].sum() - seg["cost"].sum()) <= 1e-9 * seg["cost"].sum()
best = max(passes, key=lambda p: p.net_value)
assert sorted(sel.selected_ids.tolist()) == list(best.selected_ids)
assert abs(best.net_value - (best.stope_value - best.opening_cost)) <= 1e-6 * abs(best.stope_value)

# Check 3: the combined development and stope precedence is acyclic, and each stope waits
# for the decline to its level, its access, and an ore drive.
n_dev = layout.n_segments
mp.PrecedenceGraph(n_dev + len(sel.selected_ids), layout.precedence_arcs)
preds = collections.defaultdict(set)
for succ, pred in layout.precedence_arcs.tolist():
    preds[succ].add(pred)
for kk, c in enumerate(sel.selected):
    seen, stack = set(), [n_dev + kk]
    while stack:
        for q in preds[stack.pop()] - seen:
            seen.add(q)
            stack.append(q)
    kinds = {(int(seg["kind"][i]), int(seg["level"][i])) for i in seen}
    assert {(0, c.level), (1, c.level), (2, c.level)} <= kinds

# Check 4: the swept tunnel shells are closed and hold sum(length x area) of rock.
mesh = layout.to_tunnel_mesh()
expect = float((seg["length_m"] * seg["area_m2"]).sum())
assert abs(mesh.volume - expect) <= 1e-3 * expect
print(f"{n_dev} headings, {seg['length_m'].sum():.1f} m, tunnel volume {mesh.volume:,.0f} m3")

# Check 5: stope reserves still balance against the block model.
cell = float(np.prod(size))
phi = np.zeros(cx.size)
for c in sel.selected:
    nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
    phi[nodes] += diluted
tonnes = float((phi * cell * density).sum())
assert abs(sel.by_level["diluted_tonnes"].sum() - tonnes) <= 1e-11 * tonnes
print(f"balance holds: {tonnes:.1f} t in {len(sel.selected_ids)} stopes")
