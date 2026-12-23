"""Value the Cordillera Cu-Au porphyry block model and build anisotropic slope precedence.

The deposit from ``mp.datasets.porphyry_cu_au(scale="compact")`` is a 42 x 42 x 15 grid
of 15 m blocks beneath 3D valley-and-ridge terrain with leached cap, supergene blanket,
and hypogene sulphide zones. Three geotechnical slope domains split the weathered cap,
west volcaniclastics, and east fractured shear zone (whose angle varies with azimuth). The
last part reads grade-dependent smelter return and domain mining cost from block
attributes.
"""

import mineplanning as mp
import numpy as np

bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="compact")
raw = bundle["model"]
nx, ny, nz = raw["count"]
dx, dy, dz = raw["size"]
x0, y0, z0 = raw["origin"]
n = nx * ny * nz
columns = {k: v.copy() for k, v in raw["columns"].items()}


class Blocks:
    """Any object whose __minetypes__() has kind "block_model" is a valid input.

    The protocol hands out the stored arrays, so every call sees the same data.
    """

    def __minetypes__(self):
        return {**raw, "columns": columns}


model = Blocks()
slopes = bundle["slopes"]
for azimuth in (0.0, 90.0, 180.0):
    print(
        f"domain 3 (east shear) inter-ramp angle at {azimuth:5.1f} deg: {slopes.inter_ramp_angle(3, azimuth):.2f}"
    )

graph = mp.build_slope_precedence(model, slopes, max_bench_span=5)
print(graph)

econ = bundle["econ"]
print(f"leach marginal cut-off: {econ.marginal_cutoff('leach'):.3f} % Cu")
print(f"mill  marginal cut-off: {econ.marginal_cutoff('mill'):.3f} % Cu")
print(f"mill  break-even cut-off: {econ.breakeven_cutoff('mill'):.3f} % Cu")

val = mp.evaluate_economics(model, econ)
ore = val.ore_tonnes > 0
print(
    f"ore blocks: {ore.sum()} of {bundle['meta']['n_rock_blocks']} rock blocks, ore value: ${val.value[ore].sum() / 1e6:,.2f}M"
)

# Mining every ore block also mines every block above it in the slope cone.
pit = graph.closure_of(ore)
print(f"blocks in the closure of the ore: {pit.sum()}, value ${val.value[pit].sum() / 1e6:,.2f}M")

cell_vol = dx * dy * dz
rock = columns["density"] * cell_vol
assert np.isclose(val.tonnes.sum(), rock.sum(), rtol=1e-12)
assert np.isclose(val.contained_metal.sum(), (rock * columns["cu"] * 0.01)[ore].sum(), rtol=1e-12)
assert graph.is_closed(pit)

# Multi-element smelter return (Cu + Au credit with grade-dependent recovery) and
# domain-specific mining cost as block attributes.
recovery_cu = np.minimum(0.92, 0.72 + 0.30 * columns["cu"])
columns["smelter_return"] = (
    0.01 * columns["cu"] * recovery_cu * (9200.0 - 650.0) + columns["au"] * 0.78 * 90.0
)
columns["rock_cost"] = np.where(columns["domain"] == 1, 2.40, np.where(columns["domain"] == 3, 3.05, 2.85))
by_block = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", cost_per_t_attr="rock_cost"),
        mp.Destination(
            "mill",
            grade_attr="cu",
            grade_scale=0.01,
            processing_cost_per_t=15.50,
            revenue_per_t_attr="smelter_return",
            cost_per_t_attr="rock_cost",
        ),
    ]
)
val_var = mp.evaluate_economics(model, by_block)
ore_var = val_var.ore_tonnes > 0
print(
    f"ore blocks with Cu+Au smelter return: {ore_var.sum()}, "
    f"value ${val_var.value[ore_var].sum() / 1e6:,.2f}M"
)
margin = columns["smelter_return"] - 15.50
assert np.allclose(val_var.value, rock * (np.maximum(margin, 0.0) - columns["rock_cost"]), rtol=1e-9)

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, INK, TEAL, save

    # Figure 1: Inter-ramp slope azimuth polar diagram and Cu+Au block value vs Cu grade.
    az = np.linspace(0.0, 360.0, 361)
    ira_1 = [slopes.inter_ramp_angle(1, float(a)) for a in az]
    ira_2 = [slopes.inter_ramp_angle(2, float(a)) for a in az]
    ira_3 = [slopes.inter_ramp_angle(3, float(a)) for a in az]

    fig = plt.figure(figsize=(10.6, 3.9))
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    ax1.set_theta_zero_location("N")
    ax1.set_theta_direction(-1)
    ax1.plot(np.radians(az), ira_1, color=GRAY, lw=1.8, ls=":", label="Dom 1: weathered cap")
    ax1.plot(np.radians(az), ira_2, color=ACCENT, lw=2.0, label="Dom 2: west volcanics")
    ax1.plot(np.radians(az), ira_3, color=HIGHLIGHT, lw=2.0, ls="--", label="Dom 3: east shear (anisotropic)")
    ax1.set_rlim(30.0, 56.0)
    ax1.set_title("Inter-ramp slope angle by azimuth (deg)", pad=14)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.6)

    ax2 = fig.add_subplot(1, 2, 2)
    rock_mask = columns["density"] > 0.0
    cu_vals = columns["cu"][rock_mask]
    v_fix = val.value[rock_mask] / rock[rock_mask]
    v_var = val_var.value[rock_mask] / rock[rock_mask]
    order = np.argsort(cu_vals)
    step = max(1, len(order) // 600)
    ax2.scatter(
        cu_vals[order[::step]],
        v_var[order[::step]],
        s=8,
        alpha=0.45,
        color=TEAL,
        label="Cu + Au smelter return",
    )
    ax2.plot(
        cu_vals[order[::step]], v_fix[order[::step]], color=ACCENT, lw=2.0, label="Fixed Cu leach/mill model"
    )
    ax2.axhline(0.0, color=GRAY, lw=0.9, ls=":")
    ax2.axvline(econ.breakeven_cutoff("mill"), color=HIGHLIGHT, lw=1.2, ls="--", label="Mill break-even Cu")
    ax2.set_xlim(0.0, 1.5)
    ax2.set_title("Block net value ($/t) vs Cu grade")
    ax2.set_xlabel("Copper grade (% Cu)")
    ax2.set_ylabel("Net value ($/t rock)")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "slope_sectors_and_valuation")

    # Figure 2: Cross-section of Cu grade and ore-closure boundary beneath 3D terrain.
    iy_mid = ny // 2
    w_3d = columns["weathering"].reshape(nz, ny, nx)
    cu_sec = np.where(w_3d[:, iy_mid, :] == 0, np.nan, columns["cu"].reshape(nz, ny, nx)[:, iy_mid, :])
    val_sec = np.where(
        w_3d[:, iy_mid, :] == 0, np.nan, (val.value / np.maximum(rock, 1.0)).reshape(nz, ny, nx)[:, iy_mid, :]
    )
    clos_sec = pit.reshape(nz, ny, nx)[:, iy_mid, :].astype(float)
    x_edges = np.arange(nx + 1) * dx
    z_edges = z0 + np.arange(nz + 1) * dz
    xc = (np.arange(nx) + 0.5) * dx
    zc = z0 + (np.arange(nz) + 0.5) * dz

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8))
    cmap_cu = plt.get_cmap("cividis").copy()
    cmap_cu.set_bad("#F7F7F7")
    im1 = ax1.pcolormesh(x_edges, z_edges, cu_sec, cmap=cmap_cu, vmin=0.0, vmax=1.2)
    ax1.contour(xc, zc, clos_sec, levels=[0.5], colors=[HIGHLIGHT], linewidths=2.0)
    ax1.plot([], [], color=HIGHLIGHT, lw=2.0, label="Slope closure of all ore")
    ax1.set_title("Cordillera Cu section beneath terrain (local E)")
    ax1.set_xlabel("Local Easting (m)")
    ax1.set_ylabel("Elevation (m RL)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none"
    )
    fig.colorbar(im1, ax=ax1, label="Cu (%)")

    cmap_v = plt.get_cmap("RdBu_r").copy()
    cmap_v.set_bad("#F7F7F7")
    im2 = ax2.pcolormesh(x_edges, z_edges, val_sec, cmap=cmap_v, vmin=-10.0, vmax=50.0)
    ax2.contour(xc, zc, clos_sec, levels=[0.5], colors=[INK], linewidths=1.8)
    ax2.set_title("Net block value ($/t) and closure envelope")
    ax2.set_xlabel("Local Easting (m)")
    ax2.set_ylabel("Elevation (m RL)")
    fig.colorbar(im2, ax=ax2, label="Net value ($/t)")
    fig.tight_layout()
    save(fig, "value_and_closure_section")
except ImportError:
    pass
