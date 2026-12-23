"""Lay out a decline, level accesses, and ore drives for selected stopes, then reselect.

The vein and lattice are those of the stope selection example (strike 0 runs u along grid +y,
and the vein dips 76 degrees), with gold at 90 per gram to pay for the development. The decline spirals down beside the orebody in
graded Dubins legs (minimum radius 25 m, gradient 1 in 7). Each opened level gets an access
crosscut to a junction outside the stope standoff and an ore drive along strike on the
footwall side. The cost of the decline and access to each level then feeds back into stope
selection as a level opening cost, until the selection repeats.

The last part works at mine scale. It places a hoisting shaft and an orepass for a mine on
two declines by trying every haul and tipping level, and finds the junction of a connector
to two drawpoints that maximises NPV.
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


# Shaft and orepass for a deeper mine on two declines (decline 1 stops at -100 RL). Every
# haul level, top tipping level and intermediate tipping level is tried, with the orepass
# and shaft drives solved as a weighted star on each tuple.
levels = np.arange(300.0, -301.0, -100.0)
upper = levels >= -100.0
access_xy = np.vstack(
    [
        np.column_stack([0.9 * (300.0 - levels), np.zeros(7)]),
        np.column_stack([0.6 * (300.0 - levels[upper]), 120.0 + 0.3 * (300.0 - levels[upper])]),
    ]
)
access_rl = np.concatenate([levels, levels[upper]])
ore_t = np.array([0.4, 0.8, 1.6, 2.2, 2.0, 1.4, 0.6, 0.2, 0.5, 0.9, 0.7, 0.3]) * 3e6
loc = mp.locate_shaft_and_orepass(
    access_xy,
    access_rl,
    ore_t,
    decline=[0] * 7 + [1] * 5,
    decline_gradient=[1 / 7, 1 / 6],
    standoff_line=((900.0, -200.0), (950.0, 600.0)),
    surface_rl=1000.0,
    shaft_sump_m=120.0,
    shaft_cost_per_m=25000.0,
    orepass_cost_per_m=1210.0,
    orepass_fixed_cost=1.0e6,
    drive_cost_per_m=3265.0,
    drive_haul_cost_per_tkm=0.75,
    decline_up_cost_per_tkm=0.75,
    decline_down_cost_per_tkm=0.85,
)
print(
    f"haul level {loc.haul_level_rl:.0f} RL, tipping levels {loc.tipping_levels_rl}, "
    f"orepass {np.round(loc.orepass_xy, 1).tolist()}, shaft {np.round(loc.shaft_xy, 1).tolist()}, "
    f"cost {loc.total_cost:,.0f} over {len(loc.candidates)} level tuples"
)

# Check 6: every tonne reaches the shaft through one drive, the drives sum to the drive
# cost, and no tuple is cheaper than the one returned.
tun = loc.tunnels
to_shaft = tun["access"] == -1
assert abs(tun["tonnes"][~to_shaft].sum() - ore_t.sum()) <= 1e-9 * ore_t.sum()
assert abs(tun["tonnes"][to_shaft][0] - ore_t.sum()) <= 1e-9 * ore_t.sum()
assert abs(tun["cost"].sum() - loc.drive_cost) <= 1e-9 * loc.drive_cost
assert loc.total_cost == loc.candidates["total_cost"].min()

# A connector from a breakout point to two drawpoints worth 60 M and 40 M: the junction
# that maximises NPV at 10% a year, with both branches driven at once from the junction.
breakout, dp1, dp2 = (0.0, 0.0, 0.0), (900.0, 500.0, 0.0), (1000.0, -300.0, 0.0)
j = mp.npv_access_junction(
    breakout,
    dp1,
    dp2,
    value_1=60e6,
    value_2=40e6,
    cost_per_m=6000.0,
    advance_m_per_year=1560.0,
    discount_rate=0.10,
)
print(
    f"junction {j.case} at {np.round(j.junction, 1).tolist()} after {j.iterations} iterations, "
    f"links {np.round(j.link_lengths_m, 1).tolist()} m, NPV {j.npv:,.0f}"
)

# Check 7: no point on a 1 m grid over the triangle's box earns more.
gx, gy = np.meshgrid(np.arange(0.0, 1000.5, 1.0), np.arange(-300.0, 500.5, 1.0))
grid = np.column_stack([gx.ravel(), gy.ravel()])
r, vc = 1.10, 6000.0 * 1560.0 / math.log(1.10)
l0, l1, l2 = (np.linalg.norm(grid - np.array(p[:2]), axis=1) for p in (breakout, dp1, dp2))
npv = (60e6 + vc) * r ** (-(l0 + l1) / 1560.0) + (40e6 + vc) * r ** (-(l0 + l2) / 1560.0)
npv -= vc * (r ** (-l0 / 1560.0) + 1.0)
assert npv.max() <= j.npv

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, AMBER, GRAY, HIGHLIGHT, INK, TEAL, save

    # Figure 1: Plan (X-Y) and elevation (X-Z) views of decline, level accesses, ore drives, and stopes.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))
    kind_style = {
        0: (ACCENT, 2.2, "Decline"),
        1: (HIGHLIGHT, 1.8, "Level access"),
        2: (TEAL, 2.0, "Footwall ore drive"),
    }
    pl = layout.to_polylines().__minetypes__()
    pl_coords, pl_off = pl["coords"], pl["part_offsets"]
    seen_labels: set[int] = set()
    for i in range(layout.n_segments):
        pts = pl_coords[pl_off[i] : pl_off[i + 1]]
        k = int(seg["kind"][i])
        col, lw, lbl = kind_style[k]
        show_lbl = lbl if k not in seen_labels else None
        seen_labels.add(k)
        ax1.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, label=show_lbl)
        ax2.plot(pts[:, 0], pts[:, 2], color=col, lw=lw, label=show_lbl)

    # Mark portal and stope centroids.
    px, py, pz, _ = dev.portal_pose
    ax1.scatter([px], [py], color=INK, marker="^", s=70, zorder=6, label="Portal")
    ax2.scatter([px], [pz], color=INK, marker="^", s=70, zorder=6, label="Portal")
    cot = 1.0 / math.tan(math.radians(dip_deg))
    st_x, st_y, st_z = [], [], []
    for c in sel.selected:
        zc = (c.level + 0.5) * 15.0
        wc = float(c.walls.mean())
        st_x.append(wc - zc * cot)
        st_y.append(0.5 * (c.u_start_idx + c.u_end_idx) * 2.0)
        st_z.append(zc)
    ax1.scatter(st_x, st_y, color=AMBER, edgecolor=INK, s=55, zorder=5, label="Selected stopes")
    ax2.scatter(st_x, st_z, color=AMBER, edgecolor=INK, s=55, zorder=5, label="Selected stopes")

    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Underground development plan view (X-Y)")
    ax1.set_xlabel("X across vein (m)")
    ax1.set_ylabel("Y along strike (m)")
    ax1.legend(loc="lower left", fontsize=7.8)

    ax2.set_title("Development elevation projection (X-Z)")
    ax2.set_xlabel("X across vein (m)")
    ax2.set_ylabel("Elevation Z (m)")
    ax2.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    save(fig, "decline_and_stopes_layout")

    # Figure 2: Mine-scale shaft/orepass placement and NPV access junction contours.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    d0 = np.arange(7)
    d1 = np.arange(7, 12)
    ax1.scatter(
        access_xy[d0, 0],
        access_xy[d0, 1],
        s=ore_t[d0] / 4e4,
        color=ACCENT,
        alpha=0.8,
        label="Decline 0 levels",
    )
    ax1.scatter(
        access_xy[d1, 0], access_xy[d1, 1], s=ore_t[d1] / 4e4, color=TEAL, alpha=0.8, label="Decline 1 levels"
    )
    for k_pt in range(len(access_xy)):
        ax1.plot(
            [access_xy[k_pt, 0], loc.orepass_xy[0]],
            [access_xy[k_pt, 1], loc.orepass_xy[1]],
            color=GRAY,
            lw=0.7,
            alpha=0.5,
        )
    ax1.plot(
        [loc.orepass_xy[0], loc.shaft_xy[0]],
        [loc.orepass_xy[1], loc.shaft_xy[1]],
        color=HIGHLIGHT,
        lw=2.2,
        label="Haulage drive",
    )
    ax1.plot([900.0, 950.0], [-200.0, 600.0], color=INK, lw=1.2, ls="--", label="Shaft standoff")
    ax1.scatter(
        [loc.orepass_xy[0]],
        [loc.orepass_xy[1]],
        color=AMBER,
        edgecolor=INK,
        s=90,
        marker="s",
        zorder=6,
        label="Orepass",
    )
    ax1.scatter(
        [loc.shaft_xy[0]],
        [loc.shaft_xy[1]],
        color=HIGHLIGHT,
        edgecolor=INK,
        s=100,
        marker="D",
        zorder=6,
        label="Shaft",
    )
    ax1.set_title("Mine-scale shaft and orepass plan")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Northing (m)")
    ax1.legend(loc="upper left", fontsize=7.5)

    # Right: NPV contour over breakout -> drawpoints triangle.
    step = 10
    gxs = gx[::step, ::step]
    gys = gy[::step, ::step]
    npv_grid = npv.reshape(gx.shape)[::step, ::step] / 1e6
    cs = ax2.contourf(gxs, gys, npv_grid, levels=16, cmap="cividis")
    ax2.plot([breakout[0], j.junction[0]], [breakout[1], j.junction[1]], color="white", lw=2.2)
    ax2.plot([j.junction[0], dp1[0]], [j.junction[1], dp1[1]], color="white", lw=2.2)
    ax2.plot([j.junction[0], dp2[0]], [j.junction[1], dp2[1]], color="white", lw=2.2)
    ax2.scatter(
        [breakout[0], dp1[0], dp2[0]],
        [breakout[1], dp1[1], dp2[1]],
        color=INK,
        edgecolor="white",
        s=60,
        zorder=6,
    )
    ax2.scatter(
        [j.junction[0]],
        [j.junction[1]],
        color=HIGHLIGHT,
        edgecolor="white",
        s=95,
        marker="*",
        zorder=7,
        label="Optimal junction",
    )
    ax2.set_title("NPV-optimal access junction (M$)")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.legend(
        loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none"
    )
    fig.colorbar(cs, ax=ax2, label="NPV (M$)")
    fig.tight_layout()
    save(fig, "shaft_orepass_and_npv_junction")
except ImportError:
    pass
