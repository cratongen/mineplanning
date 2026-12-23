"""Lay out a graded 3D Dubins decline, level accesses, ore drives, shaft, and NPV junction.

Uses the six-level Archean gold vein from ``mp.datasets.orogenic_au_vein(n_levels=6)``.
A graded Dubins decline (25 m minimum radius, 1 in 7 maximum gradient) spirals down from
the upper-mine breakout at -180 m RL beside the dipping shear. Each opened level receives
an access crosscut outside the 25 m standoff and a footwall ore drive. Development costs
feed back into stope selection until convergence, followed by deep-mine hoisting shaft and
orepass optimization (-300 to -900 m RL, 26.2 Mt) and twin-drawpoint NPV junction siting.
"""

import collections
import math

import mineplanning as mp
import numpy as np

# One graded Dubins leg: 60 m vertical drop at 1 in 7 maximum gradient and 25 m minimum radius.
path = mp.dubins_path_3d(
    (0.0, 0.0, -180.0, 90.0), (40.0, 30.0, -240.0, 270.0), min_radius_m=25.0, max_gradient=1 / 7
)
print(
    f"{path.word} {path.altitude_case}: plan {path.planar_length_m:.2f} m, "
    f"{path.loop_count} loops of {path.loop_radius_m:.2f} m, shortest flat path {path.shortest_planar_length_m:.2f} m"
)
# Verify 3D path integration hits end pose without violating radius or gradient.
x, y, z, psi = 0.0, 0.0, -180.0, 0.0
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
assert max(abs(x - 40.0), abs(y - 30.0), abs(z + 240.0)) <= 1e-7

# Coupled decline layout and stope selection on the six-level Archean gold vein.
bundle = mp.datasets.orogenic_au_vein(seed=2026, n_levels=6)
model = bundle["model"]
fw = bundle["framework"]
rules = bundle["rules"]
econ = bundle["econ"]
dev = bundle["dev_rules"]
meta = bundle["meta"]
dip_deg = meta["dip_deg"]
z_base = meta["z_base"]
lvl_h = meta["level_interval_m"]

pool = mp.generate_stope_candidates(fw, rules, econ, model)
graph = mp.build_pillar_conflicts(fw, rules, pool, bundle["pillars"])

sel, layout, passes = mp.optimize_stopes_with_development(
    fw, rules, pool, graph, dev, econ, model, mip=mp.MipSettings(rel_gap=1e-4, abs_gap=1e-6)
)
for i, p in enumerate(passes):
    print(
        f"pass {i}: {len(p.selected_ids)} stopes, stope=${p.stope_value / 1e6:.2f}M, "
        f"opening=${p.opening_cost / 1e6:.2f}M, net=${p.net_value / 1e6:.2f}M"
    )
print(
    f"decline at {np.round(layout.decline_xy, 1).tolist()}, "
    f"min stope clearance {layout.min_stope_clearance_m:.2f} m"
)
seg, lv = layout.segments, layout.by_level
for name in ("level", "decline_m", "access_m", "ore_drive_m", "opening_cost"):
    print(name, np.round(lv[name], 1).tolist())

assert layout.min_stope_clearance_m >= dev.stope_standoff_m - 1e-9
for k, name in ((0, "decline_m"), (1, "access_m"), (2, "ore_drive_m")):
    assert abs(lv[name].sum() - seg["length_m"][seg["kind"] == k].sum()) <= 1e-9
assert abs(lv["total_cost"].sum() - seg["cost"].sum()) <= 1e-9 * seg["cost"].sum()

# Verify acyclic precedence DAG and exact swept tunnel mesh volume.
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

mesh = layout.to_tunnel_mesh()
expect = float((seg["length_m"] * seg["area_m2"]).sum())
assert abs(mesh.volume - expect) <= 1e-3 * expect
print(f"{n_dev} headings, {seg['length_m'].sum():.1f} m, tunnel volume {mesh.volume:,.0f} m3")

cell = float(np.prod(model["size"]))
density = model["columns"]["density"]
phi = np.zeros(density.size)
for c in sel.selected:
    nodes, _, diluted = mp.stope_block_fractions(fw, rules, c)
    phi[nodes] += diluted
tonnes = float((phi * cell * density).sum())
assert abs(sel.by_level["diluted_tonnes"].sum() - tonnes) <= 1e-11 * tonnes
print(f"balance holds: {tonnes / 1e3:.1f} kt in {len(sel.selected_ids)} stopes")

# Deep-mine hoisting shaft and orepass placement (-300 to -900 m RL, 26.2 Mt reserve).
sh = bundle["shaft_scenario"]
loc = mp.locate_shaft_and_orepass(
    sh["access_xy"],
    sh["access_rl"],
    sh["ore_tonnes"],
    **{k: v for k, v in sh.items() if k not in ("access_xy", "access_rl", "ore_tonnes")},
)
print(
    f"haul level {loc.haul_level_rl:.0f} RL, tipping levels {loc.tipping_levels_rl}, "
    f"orepass {np.round(loc.orepass_xy, 1).tolist()}, shaft {np.round(loc.shaft_xy, 1).tolist()}, "
    f"cost ${loc.total_cost / 1e6:.2f}M over {len(loc.candidates)} tuples"
)
tun = loc.tunnels
to_shaft = tun["access"] == -1
assert abs(tun["tonnes"][~to_shaft].sum() - sh["ore_tonnes"].sum()) <= 1e-9 * sh["ore_tonnes"].sum()
assert abs(tun["cost"].sum() - loc.drive_cost) <= 1e-9 * loc.drive_cost
assert loc.total_cost == loc.candidates["total_cost"].min()

# Twin-drawpoint NPV access junction at -500 m RL.
breakout, dp1, dp2 = (0.0, 0.0, -500.0), (850.0, 460.0, -500.0), (960.0, -280.0, -500.0)
j = mp.npv_access_junction(
    breakout,
    dp1,
    dp2,
    value_1=95e6,
    value_2=65e6,
    cost_per_m=6200.0,
    advance_m_per_year=1650.0,
    discount_rate=0.10,
)
print(
    f"junction {j.case} at {np.round(j.junction, 1).tolist()} after {j.iterations} iterations, "
    f"links {np.round(j.link_lengths_m, 1).tolist()} m, NPV ${j.npv / 1e6:.2f}M"
)

gx, gy = np.meshgrid(np.arange(0.0, 960.5, 2.0), np.arange(-280.0, 460.5, 2.0))
grid = np.column_stack([gx.ravel(), gy.ravel()])
r_d, vc = 1.10, 6200.0 * 1650.0 / math.log(1.10)
l0, l1, l2 = (np.linalg.norm(grid - np.array(p[:2]), axis=1) for p in (breakout, dp1, dp2))
npv = (95e6 + vc) * r_d ** (-(l0 + l1) / 1650.0) + (65e6 + vc) * r_d ** (-(l0 + l2) / 1650.0)
npv -= vc * (r_d ** (-l0 / 1650.0) + 1.0)
assert npv.max() <= j.npv + 1e-3

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, AMBER, GRAY, HIGHLIGHT, INK, TEAL, save

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    kind_style = {
        0: (ACCENT, 2.2, "Decline (1:7)"),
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
        ax1.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, label=lbl if k not in seen_labels else None)
        ax2.plot(pts[:, 0], pts[:, 2], color=col, lw=lw, label=lbl if k not in seen_labels else None)
        seen_labels.add(k)
    px, py, pz, _ = dev.portal_pose
    ax1.scatter([px], [py], color=INK, marker="^", s=70, zorder=6, label="Decline breakout")
    ax2.scatter([px], [pz], color=INK, marker="^", s=70, zorder=6, label="Decline breakout")
    cot = 1.0 / math.tan(math.radians(dip_deg))
    st_x = [float(c.walls.mean()) - (c.level + 0.5) * lvl_h * cot for c in sel.selected]
    st_y = [0.5 * (c.u_start_idx + c.u_end_idx) * 5.0 for c in sel.selected]
    st_z = [z_base + (c.level + 0.5) * lvl_h for c in sel.selected]
    ax1.scatter(st_x, st_y, color=AMBER, edgecolor=INK, s=48, zorder=5, label="Selected stopes")
    ax2.scatter(st_x, st_z, color=AMBER, edgecolor=INK, s=48, zorder=5, label="Selected stopes")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Underground development plan view (X-Y)")
    ax1.set_xlabel("X across shear (m)")
    ax1.set_ylabel("Y along strike (m)")
    ax1.legend(loc="lower left", fontsize=7.6)
    ax2.set_title("Development elevation projection (X vs RL)")
    ax2.set_xlabel("X across shear (m)")
    ax2.set_ylabel("Elevation (m RL)")
    ax2.legend(loc="lower left", fontsize=7.6)
    fig.tight_layout()
    save(fig, "decline_and_stopes_layout")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    access_xy = sh["access_xy"]
    ore_t = sh["ore_tonnes"]
    d0 = np.asarray(sh["decline"]) == 0
    d1 = ~d0
    ax1.scatter(
        access_xy[d0, 0],
        access_xy[d0, 1],
        s=ore_t[d0] / 3.5e4,
        color=ACCENT,
        alpha=0.8,
        label="North decline",
    )
    ax1.scatter(
        access_xy[d1, 0], access_xy[d1, 1], s=ore_t[d1] / 3.5e4, color=TEAL, alpha=0.8, label="South decline"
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
    s0, s1 = sh["standoff_line"]
    ax1.plot([s0[0], s1[0]], [s0[1], s1[1]], color=INK, lw=1.2, ls="--", label="Shaft standoff")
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
    ax1.set_title("Mine-scale hoisting shaft and orepass plan")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Northing (m)")
    ax1.legend(loc="upper left", fontsize=7.5)

    step = 5
    cs = ax2.contourf(
        gx[::step, ::step],
        gy[::step, ::step],
        npv.reshape(gx.shape)[::step, ::step] / 1e6,
        levels=16,
        cmap="cividis",
    )
    ax2.plot(
        [breakout[0], j.junction[0], dp1[0]], [breakout[1], j.junction[1], dp1[1]], color="white", lw=2.0
    )
    ax2.plot([j.junction[0], dp2[0]], [j.junction[1], dp2[1]], color="white", lw=2.0)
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
    ax2.set_title("NPV-optimal access junction at -500 RL (M$)")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.legend(
        loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(cs, ax=ax2, label="NPV (M$)")
    fig.tight_layout()
    save(fig, "shaft_orepass_and_npv_junction")
except ImportError:
    pass
