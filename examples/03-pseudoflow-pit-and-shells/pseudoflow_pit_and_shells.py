"""Solve the ultimate pit and warm-started nested shells on a synthetic copper deposit.

The deposit is a 24 x 24 x 10 grid of 10 m blocks routed across waste, leach,
and mill destinations. Warm-started pseudoflow evaluates 13 revenue factors
from 0.40 to 1.30 and checks the mass and metal balance across the shell slices.
The last part values every block over 16 grade realisations, each sent to its best
destination realisation by realisation, and solves the expected-value pit and shells.
"""

import mineplanning as mp
import numpy as np

nx, ny, nz = 24, 24, 10
n = nx * ny * nz
rng = np.random.default_rng(202603)
iz = np.arange(n) // (nx * ny)
ix = np.tile(np.arange(nx), ny * nz)
iy = (np.arange(n) // nx) % ny

dist2 = ((ix - nx / 2.0) / 7.0) ** 2 + ((iy - ny / 2.0) / 7.0) ** 2
core = np.exp(-0.5 * dist2) * (1.0 + 0.12 * (nz - 1 - iz))
columns = {
    "density": np.full(n, 2.75),
    "cu": rng.lognormal(mean=-0.9, sigma=0.45, size=n) * core,
    "domain": np.ones(n, dtype=np.int32),
}
model = {
    "origin": (1000.0, 2000.0, 100.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": columns,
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
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)

econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.50),
        mp.Destination(
            "leach",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.55,
            grade_scale=0.01,
            mining_cost_per_t=2.50,
            processing_cost_per_t=4.00,
        ),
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

upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
print(
    f"ultimate pit (RF=1.00): {upit.mask.sum()} blocks, "
    f"ore={upit.ore_tonnes:,.0f} t, waste={upit.waste_tonnes:,.0f} t, "
    f"SR={upit.strip_ratio:.2f}, value=${upit.total_value:,.0f}"
)

rfs = np.linspace(0.40, 1.30, 13)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
table = shells.to_table()
for k in (0, 6, 12):
    s = shells.shells[k]
    print(
        f"shell {k:2d} (RF={s.revenue_factor:.2f}): {int(table['blocks'][k]):4d} blocks, "
        f"tonnes={s.total_tonnes:10,.0f} t, value=${s.total_value:11,.0f}, "
        f"mergers={s.record.mergers}"
    )

# Mass and metal balance assertions across all shells and incremental shell slices.
assert graph.is_closed(upit.mask)
for k, s in enumerate(shells.shells):
    val = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[k]))
    assert graph.is_closed(s.mask)
    assert np.isclose(s.total_tonnes, val.tonnes[s.mask].sum(), rtol=1e-12)
    assert np.isclose(s.ore_tonnes + s.waste_tonnes, s.total_tonnes, rtol=1e-12)
    assert np.isclose(s.total_value, val.value[s.mask].sum(), rtol=1e-11)
    if k + 1 < len(rfs):
        assert np.all(s.mask <= shells.shells[k + 1].mask)

largest = shells.shells[-1]
val_top = mp.evaluate_economics(model, econ, revenue_factor=float(rfs[-1]))
slice_tonnes = sum(val_top.tonnes[shells.shell_of_block == k].sum() for k in range(len(rfs)))
slice_ore = sum(val_top.ore_tonnes[shells.shell_of_block == k].sum() for k in range(len(rfs)))
slice_metal = sum(val_top.contained_metal[shells.shell_of_block == k].sum() for k in range(len(rfs)))
assert np.isclose(slice_tonnes, largest.total_tonnes, rtol=1e-12)
assert np.isclose(slice_ore, largest.ore_tonnes, rtol=1e-12)
assert np.isclose(slice_metal, val_top.contained_metal[largest.mask].sum(), rtol=1e-12)

# Expected-value pit over 16 seeded realisations, block-major (N, S). Each realisation scales
# the grade by a lognormal factor with mean 1, so the E-type grade stays close to cu.
n_real = 16
sims = columns["cu"][:, None] * rng.lognormal(mean=-0.125, sigma=0.5, size=(n, n_real))
ev = mp.evaluate_economics(model, econ, grades={"cu": sims})
etype = mp.evaluate_economics(model, econ, grades={"cu": sims.mean(axis=1)})
ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
ev_shells = mp.solve_nested_shells(model, graph, econ, grades={"cu": sims}, revenue_factors=rfs)
print(
    f"EV pit over {n_real} realisations: {ev_pit.mask.sum()} blocks, value=${ev_pit.total_value:,.0f}; "
    f"block value sum EV=${ev.value.sum():,.0f} vs E-type=${etype.value.sum():,.0f}"
)

# Each block's EV weight is the mean over realisations of its best-destination value, at
# least the value at the mean grade, and the EV shells nest.
per_real = [mp.evaluate_economics(model, econ, grades={"cu": sims[:, k]}).value for k in range(n_real)]
assert np.allclose(ev.value, np.mean(per_real, axis=0), rtol=1e-12, atol=1e-9)
assert np.all(ev.value >= etype.value - 1e-9)
assert np.isclose(ev_pit.total_value, ev.value[ev_pit.mask].sum(), rtol=1e-12)
for a, b in zip(ev_shells.shells, ev_shells.shells[1:]):
    assert graph.is_closed(a.mask) and np.all(a.mask <= b.mask)
