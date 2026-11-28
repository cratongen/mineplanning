"""Cut nested shells into width-enforced pushbacks and tabulate pit reserves.

A 40 x 40 x 12 grid of 10 m blocks holds a copper pipe whose grade fades with
depth. Warm-started nested shells over 15 revenue factors give the ordering
field. Four tonnage-balanced phases are cut from it, every bench increment is
opened by a 30 m disc, and the reserve tables are checked against the block
model.
"""

import mineplanning as mp
import numpy as np

nx, ny, nz = 40, 40, 12
n = nx * ny * nz
rng = np.random.default_rng(202605)
idx = np.arange(n)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
dist2 = ((ix - (nx - 1) / 2.0) / 7.0) ** 2 + ((iy - (ny - 1) / 2.0) / 7.0) ** 2
core = np.exp(-0.5 * dist2) * np.exp(-0.08 * (nz - 1 - iz))
model = {
    "origin": (1000.0, 2000.0, 100.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "density": rng.uniform(2.6, 2.8, n),
        "cu": rng.lognormal(-0.9, 0.35, n) * core,
        "domain": np.ones(n, dtype=np.int32),
    },
    "units": {"density": "t/m3", "cu": "%"},
    "length_unit": "m",
}

slopes = mp.SlopeSectorTable(
    [
        mp.SlopeSectorRow(
            1, 0.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=5.3, min_berm_width_m=4.0
        )
    ]
)
graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
metal = {"grade_attr": "cu", "price": 8500.0, "selling_cost": 500.0, "grade_scale": 0.01}
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination("leach", recovery=0.55, mining_cost_per_t=2.5, processing_cost_per_t=4.0, **metal),
        mp.Destination("mill", recovery=0.88, mining_cost_per_t=2.5, processing_cost_per_t=14.0, **metal),
    ]
)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.3, 1.0, 15))

rules = mp.PushbackRules(
    num_phases=4,
    min_mining_width_m=20.0,
    min_pushback_width_m=30.0,
    tonnage_bounds_ratio=(0.5, 2.0),
)
pushbacks = mp.select_pushbacks(model, graph, econ, rules, shells=shells)
print(pushbacks)
print("raw thresholds (revenue factor):", np.round(pushbacks.thresholds, 3))
by_phase = pushbacks.by_phase
for p in range(pushbacks.num_phases):
    print(
        f"phase {p}: rock={by_phase['rock_tonnes'][p]:12,.0f} t, ore={by_phase['ore_tonnes'][p]:11,.0f} t, "
        f"SR={by_phase['strip_ratio'][p]:5.2f}, cu={by_phase['grade_cu'][p]:.3f} %, "
        f"value=${by_phase['value'][p]:13,.0f}"
    )
print(f"width loss: {pushbacks.width_loss_tonnes:,.0f} t, ${pushbacks.width_loss_value:,.0f}")
print(f"{len(pushbacks.by_panel)} bench-phase-destination panels")

# Closure, nesting, and mass and metal balance against the block model.
val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
mined = pushbacks.phase_of_block >= 0
prev = np.zeros(n, dtype=bool)
for p in range(pushbacks.num_phases):
    cum = pushbacks.phase_mask(p, cumulative=True)
    assert graph.is_closed(cum) and np.all(prev <= cum) and cum.sum() > prev.sum()
    prev = cum
for table in (pushbacks.by_phase, pushbacks.by_bench, pushbacks.by_panel):
    assert np.isclose(table["rock_tonnes"].sum(), val.tonnes[mined].sum(), rtol=1e-9)
    assert np.isclose(table["ore_tonnes"].sum(), val.ore_tonnes[mined].sum(), rtol=1e-9)
    assert np.isclose(table["contained_metal"].sum(), val.contained_metal[mined].sum(), rtol=1e-9)
envelope = val.tonnes[shells.shell_of_block >= 0].sum()
assert np.isclose(pushbacks.by_phase["rock_tonnes"].sum() + pushbacks.width_loss_tonnes, envelope, rtol=1e-9)
