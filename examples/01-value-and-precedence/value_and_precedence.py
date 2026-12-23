"""Value a synthetic block model and build its slope precedence.

The model is a 40 x 40 x 15 grid of 10 m blocks with a lognormal copper grade.
Two geotechnical domains split it east and west, and the east domain is flatter
on its north wall. The last part reads revenue and cost per tonne from block attributes.
"""

import mineplanning as mp
import numpy as np

nx, ny, nz = 40, 40, 15
n = nx * ny * nz
rng = np.random.default_rng(42)
ix = np.tile(np.arange(nx), ny * nz)
columns = {
    "density": np.full(n, 2.75),
    "cu": rng.lognormal(mean=-0.8, sigma=0.5, size=n),
    "domain": np.where(ix < nx // 2, 1, 2).astype(np.int32),
}


class Blocks:
    """Any object whose __minetypes__() has kind "block_model" is a valid input.

    The protocol hands out the stored arrays, so every call sees the same data.
    """

    def __minetypes__(self):
        return {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": np.array([1000.0, 2000.0, 100.0]),
            "size": np.array([10.0, 10.0, 10.0]),
            "count": np.array([nx, ny, nz]),
            "rotation": np.zeros(3),
            "columns": columns,
            "units": {"density": "t/m3", "cu": "%"},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }


model = Blocks()

slopes = mp.SlopeSectorTable(
    [
        mp.SlopeSectorRow(
            1, 0.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=6.0, min_berm_width_m=4.0
        ),
        mp.SlopeSectorRow(
            2, 0.0, face_angle_deg=60.0, bench_height_m=10.0, berm_width_m=7.0, min_berm_width_m=4.5
        ),
        mp.SlopeSectorRow(
            2, 180.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=5.0, min_berm_width_m=4.0
        ),
    ],
    interp="cosine",
)
for azimuth in (0.0, 90.0, 180.0):
    print(f"domain 2 inter-ramp angle at {azimuth:5.1f} deg: {slopes.inter_ramp_angle(2, azimuth):.2f}")

graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
print(graph)

econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.50),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.50,
            processing_cost_per_t=14.00,
        ),
    ]
)
print(f"mill marginal cut-off: {econ.marginal_cutoff('mill'):.3f} % Cu")
print(f"mill break-even cut-off: {econ.breakeven_cutoff('mill'):.3f} % Cu")

val = mp.evaluate_economics(model, econ)
ore = val.ore_tonnes > 0
print(f"ore blocks: {ore.sum()} of {n}, value of all ore: {val.value[ore].sum():,.0f}")

# Mining every ore block also mines every block above it in the slope cone.
pit = graph.closure_of(ore)
print(f"blocks in the closure of the ore: {pit.sum()}, value {val.value[pit].sum():,.0f}")

rock = columns["density"] * 1000.0
assert np.isclose(val.tonnes.sum(), rock.sum(), rtol=1e-12)
assert np.isclose(val.contained_metal.sum(), (rock * columns["cu"] * 0.01)[ore].sum(), rtol=1e-12)
assert graph.is_closed(pit)

# Recovery that rises with grade, and a mining cost per domain, as block attributes.
recovery = np.minimum(0.92, 0.70 + 0.4 * columns["cu"])
columns["smelter_return"] = 0.01 * columns["cu"] * recovery * (8500.0 - 500.0)
columns["rock_cost"] = np.where(columns["domain"] == 1, 2.20, 2.90)
by_block = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", cost_per_t_attr="rock_cost"),
        mp.Destination(
            "mill",
            grade_attr="cu",
            grade_scale=0.01,
            processing_cost_per_t=14.00,
            revenue_per_t_attr="smelter_return",
            cost_per_t_attr="rock_cost",
        ),
    ]
)
val_var = mp.evaluate_economics(model, by_block)
ore_var = val_var.ore_tonnes > 0
print(f"ore blocks with grade-dependent recovery: {ore_var.sum()}, value {val_var.value[ore_var].sum():,.0f}")
margin = columns["smelter_return"] - 14.00
assert np.allclose(val_var.value, rock * (np.maximum(margin, 0.0) - columns["rock_cost"]), rtol=1e-9)

try:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import matplotlib.pyplot as plt
    from common import ACCENT, GRAY, HIGHLIGHT, INK, TEAL, save

    # Figure 1: E-W cross-section (iy = 20) of block Cu grade, domain boundary, economic value,
    # and the slope-precedence closure of all ore blocks.
    iy_mid = ny // 2
    cu_sec = columns["cu"].reshape(nz, ny, nx)[:, iy_mid, :]
    val_sec = val.value.reshape(nz, ny, nx)[:, iy_mid, :] / 1e3
    pit_sec = pit.reshape(nz, ny, nx)[:, iy_mid, :]
    x_edges = 1000.0 + np.arange(nx + 1) * 10.0
    z_edges = 100.0 + np.arange(nz + 1) * 10.0
    xc = 1000.0 + (np.arange(nx) + 0.5) * 10.0
    zc = 100.0 + (np.arange(nz) + 0.5) * 10.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    im1 = ax1.pcolormesh(x_edges, z_edges, cu_sec, cmap="cividis", vmin=0.0, vmax=1.6)
    ax1.axvline(1000.0 + (nx // 2) * 10.0, color=HIGHLIGHT, lw=1.6, ls="--", label="Domain 1 | Domain 2")
    ax1.set_title("Block Cu grade and geotechnical domains (section y = 2205 m)")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Elevation (m)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none"
    )
    fig.colorbar(im1, ax=ax1, label="Cu (%)")

    vmax = float(np.percentile(np.abs(val_sec), 98))
    im2 = ax2.pcolormesh(x_edges, z_edges, val_sec, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax2.contour(xc, zc, pit_sec.astype(float), levels=[0.5], colors=[INK], linewidths=1.8)
    ax2.set_title("Block economic value and ore closure envelope")
    ax2.set_xlabel("Easting (m)")
    fig.colorbar(im2, ax=ax2, label="Block value (k$)")
    fig.tight_layout()
    save(fig, "value_and_closure_section")

    # Figure 2: Azimuthal inter-ramp angle profile and fixed vs grade-dependent recovery margin.
    az = np.linspace(0.0, 360.0, 181)
    ira1 = [slopes.inter_ramp_angle(1, float(a)) for a in az]
    ira2 = [slopes.inter_ramp_angle(2, float(a)) for a in az]

    g_grid = np.linspace(0.0, 1.5, 200)
    fixed_net = np.maximum(0.01 * g_grid * 0.88 * 8000.0 - 14.0, 0.0) - 2.50
    var_rec = np.minimum(0.92, 0.70 + 0.4 * g_grid)
    var_net_d1 = np.maximum(0.01 * g_grid * var_rec * 8000.0 - 14.0, 0.0) - 2.20
    var_net_d2 = np.maximum(0.01 * g_grid * var_rec * 8000.0 - 14.0, 0.0) - 2.90

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))
    ax1.plot(az, ira1, color=GRAY, lw=1.8, ls="--", label="Domain 1 (isotropic)")
    ax1.plot(az, ira2, color=ACCENT, lw=2.2, label="Domain 2 (cosine interp.)")
    ax1.set_xlim(0, 360)
    ax1.set_xticks([0, 90, 180, 270, 360])
    ax1.set_title("Inter-ramp angle by wall azimuth")
    ax1.set_xlabel("Wall azimuth (deg)")
    ax1.set_ylabel("Inter-ramp angle (deg)")
    ax1.legend(
        loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none"
    )

    ax2.axhline(0.0, color=GRAY, lw=0.9, ls=":")
    ax2.axvline(econ.marginal_cutoff("mill"), color=GRAY, lw=1.0, ls="--", label="Marginal cut-off")
    ax2.axvline(econ.breakeven_cutoff("mill"), color=INK, lw=1.0, ls="-.", label="Break-even cut-off")
    ax2.plot(g_grid, fixed_net, color=ACCENT, lw=2.0, label="Fixed recovery (88%)")
    ax2.plot(g_grid, var_net_d1, color=TEAL, lw=1.8, label="Grade-dep. recovery (Dom 1)")
    ax2.plot(g_grid, var_net_d2, color=HIGHLIGHT, lw=1.8, label="Grade-dep. recovery (Dom 2)")
    ax2.set_title("Net block value per tonne vs Cu grade")
    ax2.set_xlabel("Copper grade (% Cu)")
    ax2.set_ylabel("Net value ($/t)")
    ax2.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    save(fig, "slope_sectors_and_valuation")
except ImportError:
    pass
