# Extended workflows and sibling handoffs

Runnable recipes for secondary `mineplanning` workflows and `__minetypes__` v1 handoffs across the cratongen libraries.

## Contents

- [Pit panels, dump design, ramp screening, and pit-wide slope checks](#pit-panels-dump-design-ramp-screening-and-pit-wide-slope-checks)
- [Underground pool union, development feedback, shaft siting, and access junction](#underground-pool-union-development-feedback-shaft-siting-and-access-junction)
- [2D string geometry and shared LP/MIP utilities](#2d-string-geometry-and-shared-lpmip-utilities)
- [Cross-library `__minetypes__` handoffs](#cross-library-__minetypes__-handoffs)

## Pit panels, dump design, ramp screening, and pit-wide slope checks

```python
import mineplanning as mp
import numpy as np

bundle = mp.datasets.porphyry_cu_au(seed=42, scale="reblocked")
model, econ, slopes = bundle["model"], bundle["econ"], bundle["slopes"]
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.7, 1.0])

phase_1 = mp.design_pit(model, shells.shells[0], slopes, min_floor_width_m=30.0)
phase_2 = mp.design_pit(model, shells.shells[1], slopes, min_floor_width_m=30.0)
panels = mp.pit_panels([phase_1, phase_2], model, econ)
assert len(panels) > 0

dump = mp.design_dump(
    bundle["dump_toe"],
    repose_angle_deg=37.0,
    lift_height_m=15.0,
    berm_setback_m=8.0,
    max_lifts=3,
)
assert dump.volume_m3 > 0.0 and dump.lift_count == 3

v_str = mp.ramp_volume_straight(28.0, 150.0, 0.10)
v_rad = mp.ramp_volume_constant_radius(28.0, 150.0, 0.10, 220.0)
assert v_rad > v_str

errs = mp.validate_slope_inputs(bundle["strengths"], slopes=slopes, acceptance=bundle["acceptance"])
assert errs == []
sections = mp.cut_slope_sections(phase_2, slopes, section_spacing_m=200.0)
check = mp.check_pit_slopes(
    phase_2,
    model,
    slopes,
    bundle["strengths"],
    params=mp.SlopeCheckParams(section_spacing_m=300.0, search_counts=(8, 8, 5), non_circular=False, seed=0),
    acceptance=bundle["acceptance"],
)
assert len(sections) > 0 and len(check.sections) > 0
```

## Underground pool union, development feedback, shaft siting, and access junction

```python
import mineplanning as mp
import numpy as np

ug = mp.datasets.orogenic_au_vein(seed=42, n_levels=3, n_realisations=4)
model, fw, rules, pillars, econ = ug["model"], ug["framework"], ug["rules"], ug["pillars"], ug["econ"]
sims = ug["realisations"]["au"]

p_etype = mp.generate_stope_candidates(fw, rules, econ, model)
p_p10 = mp.generate_stope_candidates(fw, rules, econ, model, {"au": np.quantile(sims, 0.1, axis=1)})
pool = mp.union_stope_pools([p_etype, p_p10])
conflicts = mp.build_pillar_conflicts(fw, rules, pool, pillars)

feedback = mp.optimize_stopes_with_development(
    fw,
    rules,
    pool,
    conflicts,
    ug["dev_rules"],
    econ,
    model,
    max_iterations=3,
    mip=mp.MipSettings(rel_gap=0.02, seed=0),
)
assert feedback.selection is not None and len(feedback.passes) >= 1

sh = ug["shaft_scenario"]
loc = mp.locate_shaft_and_orepass(
    sh["access_xy"],
    sh["access_rl"],
    sh["ore_tonnes"],
    standoff_line=sh["standoff_line"],
    surface_rl=sh["surface_rl"],
    shaft_cost_per_m=sh["shaft_cost_per_m"],
    orepass_cost_per_m=sh["orepass_cost_per_m"],
    drive_cost_per_m=sh["drive_cost_per_m"],
    drive_haul_cost_per_tkm=sh["drive_haul_cost_per_tkm"],
    decline_up_cost_per_tkm=sh["decline_up_cost_per_tkm"],
    decline_down_cost_per_tkm=sh["decline_down_cost_per_tkm"],
    decline=sh["decline"],
    decline_gradient=sh["decline_gradient"],
    shaft_sump_m=sh["shaft_sump_m"],
    orepass_fixed_cost=sh["orepass_fixed_cost"],
)
junc = mp.npv_access_junction(
    (0.0, 0.0, 0.0),
    (900.0, 500.0, 0.0),
    (1000.0, -300.0, 0.0),
    value_1=60e6,
    value_2=40e6,
    cost_per_m=6000.0,
    advance_m_per_year=1560.0,
    discount_rate=0.10,
)
assert loc.total_cost > 0.0 and junc.case == "interior"
```

## 2D string geometry and shared LP/MIP utilities

```python
import mineplanning as mp
import numpy as np

square = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
expanded = mp.offset_polygon(square, 10.0, join="round")
clipped = mp.clip_polyline(np.array([[-20.0, 50.0], [120.0, 50.0]]), square, keep_inside=True)
shifted = mp.offset_polyline(np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 50.0]]), 5.0)
simplified = mp.simplify_polyline(np.array([[0.0, 0.0], [25.0, 0.05], [50.0, 0.0]]), tolerance=0.5)
cleaned = mp.clean_string(square, closed=True)
unioned = mp.polygon_boolean([square], [square + 50.0], "union")
bench_idx = mp.snap_bench(125.0, 100.0, 10.0)
assert len(expanded) == 1 and len(clipped) == 1 and len(shifted) >= 2
assert len(simplified) == 2 and len(cleaned) >= 4 and len(unioned) == 1 and bench_idx == 2

lp = mp.solve_lp(
    np.array([3.0, 2.0]),
    np.array([[1.0, 1.0]]),
    np.array([-np.inf]),
    np.array([4.0]),
    np.array([0.0, 0.0]),
    np.array([3.0, 3.0]),
    sense="maximize",
)
rep, x = mp.solve_mip(
    np.array([3.0, 2.0]),
    np.array([[1.0, 1.0]]),
    np.array([-np.inf]),
    np.array([4.0]),
    np.array([0.0, 0.0]),
    np.array([3.0, 3.0]),
    np.array([True, True]),
    sense="maximize",
)
assert lp.status == "optimal" and rep.status == "optimal" and np.isclose(lp.objective, 11.0) and x is not None
```

## Cross-library `__minetypes__` handoffs

### `boitata` block model into slope precedence and valuation

```python
# sibling: boitata
import boitata as bt
import mineplanning as mp
import numpy as np

model = bt.BlockModel(
    (0.0, 0.0, 0.0),
    (10.0, 10.0, 10.0),
    (3, 3, 2),
    attributes={"density": np.full(18, 2.5), "domain": np.ones(18, dtype=np.int32)},
)
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes)
econ = mp.EconomicModel([mp.Destination("w", kind="waste", mining_cost_per_t=1.0)])
val = mp.evaluate_economics(model, econ)
assert graph.n_nodes == 18 and np.isclose(val.tonnes.sum(), 18 * 2500.0)
```

### `orebodies` truth grid into block valuation

```python
# sibling: orebodies
import mineplanning as mp
import orebodies as ob

origin, size, count = (0.0, 0.0, 100.0), (20.0, 20.0, 10.0), (10, 10, 10)
grid = ob.OrogenicGold(20261112).blocks(origin, size, count)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=3.0),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=60.0,
            recovery=0.9,
            mining_cost_per_t=3.0,
            processing_cost_per_t=25.0,
        ),
    ]
)
val = mp.evaluate_economics(grid, econ, density="density")
assert len(val) == 1000
```

### `wireframes` mesh conversion from `mp.Mesh`

```python
# sibling: wireframes
import mineplanning as mp
import numpy as np
import wireframes as wf

coords = np.array(
    [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]],
    dtype=np.float64,
)
tris = np.array(
    [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ],
    dtype=np.uint32,
)
solid = mp.Mesh(coords, tris, length_unit="m")
wmesh = wf.Mesh.from_minetypes(solid)
assert np.isclose(solid.volume, 1000.0) and wmesh is not None
```

### `minescheduling` open-pit schedule from `graph.arcs`

```python
# sibling: minescheduling
import mineplanning as mp
import minescheduling as ms
import numpy as np

nx, ny, nz = 6, 6, 3
idx = np.arange(nx * ny * nz)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
cu = 1.0 * np.exp(-(((ix - 2.5) / 2.0) ** 2 + ((iy - 2.5) / 2.0) ** 2))
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {"density": np.full(idx.size, 2.7), "cu": cu, "domain": np.ones(idx.size, np.int32)},
}
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
dests = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=80.0,
        processing_cost_per_t=14.0,
        mining_cost_per_t=2.5,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.5),
]
caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[5.0e5, 5.0e5])]
sched = ms.schedule_openpit_dbs(graph.arcs, horizon, dests, caps, block_model=model, seed=0)
assert sched.npv <= sched.lp_upper_bound + 1e-6
```

### `transiograms`, `segyrs`, and `geophysics`

Pass categorical domain simulations from `transiograms` as an `int32` `"domain"` column (with `-1` for air or missing) on the same regular grid. `mineplanning` has no direct handoff with `segyrs` or `geophysics`.
