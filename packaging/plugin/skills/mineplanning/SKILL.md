---
name: mineplanning
description: How to write correct code with mineplanning (`import mineplanning as mp`), the Rust-core Python library for open-pit and underground mine planning - block value, slope precedence, ultimate pit, nested shells, pushbacks, stope candidates and selection, graded Dubins development, parametric pit and dump design, and limit-equilibrium slope checks. Use whenever code imports mineplanning, or the user wants open-pit or underground mine planning in Python and mineplanning is installed or wanted.
---

# mineplanning

Import mineplanning as `mp`. It runs on Python 3.11 or newer, and NumPy is its only required runtime
dependency. Install a wheel with `pip install mineplanning` once published, or build from a checkout
with `mise run py:build`.

```python
import mineplanning as mp
```

## Look it up before you write it

Read the installed package before you write a mineplanning call. The package ships its own type stub
and docstrings for the installed version:

```sh
python -c "import mineplanning, pathlib; print(mineplanning.__version__, pathlib.Path(mineplanning.__file__).with_name('_mineplanning.pyi'))"
```

- Search `_mineplanning.pyi` for the class or function to check parameter names, keyword-only arguments,
  and return types.
- Run `python -c "import mineplanning as mp; help(mp.solve_ultimate_pit)"` for the NumPy-style docstring
  of any function or class.
- Inspect `mp.__all__` for the complete list of public names.
- Read the user guides and API reference at https://cratongen.github.io/mineplanning/ (or build them
  locally with `mise run docs`).

If a name is not in `mp.__all__`, it does not exist. Say so and suggest the closest name in `mp.__all__`.

## Kinds of object

Match the task to the object kind and its entry points.

| Kind | Types | Entry points and methods | Saves as |
| --- | --- | --- | --- |
| Economic model | `Destination`, `EconomicModel`, `BlockValuation` | `mp.evaluate_economics`, `with_revenue_factor`, `marginal_cutoff`, `breakeven_cutoff` | `to_json` / `from_json`, pickle (`BlockValuation` has `to_table`) |
| Slope precedence | `SlopeSectorRow`, `SlopeSectorTable`, `PrecedenceGraph` | `mp.build_slope_precedence`, `inter_ramp_angle`, `is_closed`, `closure_of`, `arcs` | `to_json` / `from_json`, pickle |
| Pits and pushbacks | `PitResult`, `NestedShellsResult`, `RealisationPits`, `PushbackRules`, `PushbackResult`, `SolveRecord` | `mp.pseudoflow_max_closure`, `mp.solve_ultimate_pit`, `mp.solve_nested_shells`, `mp.solve_realisation_pits`, `RealisationPits.probability_shells`, `mp.shell_risk_profile`, `mp.select_pushbacks`, `mp.evaluate_pit_reserves` | `to_json` / `from_json`, pickle, `Table` |
| Stope optimization | `StopeFramework`, `StopeRules`, `StopeCandidate`, `StopeCandidatePool`, `PillarRules`, `ConflictGraph`, `StopeSelectionResult`, `StopeDesignPool`, `StopeDesignSelection`, `RealisationStopes`, `StopeRiskProfile` | `mp.generate_stope_candidates`, `mp.build_pillar_conflicts`, `mp.select_stopes`, `mp.select_stopes_cvar`, `mp.stope_cvar_frontier`, `mp.merge_stope_pools`, `mp.select_stope_designs`, `mp.select_stope_designs_cvar`, `mp.solve_realisation_stopes`, `mp.stope_risk_profile`, `mp.stope_block_fractions` | `to_json` / `from_json`, pickle, `Table`, `Mesh` |
| Underground development | `DevelopmentRules`, `DubinsPath3D`, `DevelopmentLayout`, `DevelopmentFeedback`, `FeedbackPass`, `ShaftLocation`, `AccessJunction` | `mp.dubins_path_2d`, `mp.dubins_path_3d`, `mp.design_underground_development`, `mp.optimize_stopes_with_development`, `mp.locate_shaft_and_orepass`, `mp.npv_access_junction` | `to_json` / `from_json`, pickle, `Polylines`, `Mesh`, `Table` |
| Pit and dump design | `RampRule`, `BenchString`, `DesignRecipe`, `DesignedPit`, `PitReconciliation`, `DesignedDump` | `mp.design_pit`, `mp.replay_pit_design`, `mp.pit_panels`, `mp.design_dump`, `mp.offset_polygon`, `mp.polygon_boolean`, `mp.clean_string` | `DesignRecipe.to_json`, `Polylines`, `Mesh`, `Table` |
| Slope stability | `DomainStrength`, `StrengthUncertainty`, `SlopeAcceptance`, `SlopeCheckParams`, `SlopeSection`, `SectionSlopeResult`, `SlopeCheckResult` | `mp.cut_slope_sections`, `mp.check_pit_slopes`, `mp.check_section_2d`, `mp.solve_gle_surface`, `mp.validate_slope_inputs` | `to_json` / `from_json`, pickle, `Table` |
| Shared LP / MIP | `MipSettings`, `LpResult`, `MipReport` | `mp.solve_lp`, `mp.solve_mip` | `to_json` / `from_json`, pickle |
| Protocol outputs | `Table`, `Mesh`, `Polylines` | `__minetypes__`, `Table.to_pandas`, `Table.to_polars`, `Table.to_pyarrow`, `Mesh.volume`, `Polylines.part` | Arrow stream, pandas/polars, NumPy arrays |

One run across open-pit valuation, precedence, ultimate pit, nested shells, and pushbacks:

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 12, 12, 6
idx = np.arange(nx * ny * nz)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
cu = 1.2 * np.exp(-(((ix - 5.5) / 2.8) ** 2 + ((iy - 5.5) / 2.8) ** 2)) * (0.6 + 0.06 * iz)
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "density": np.full(idx.size, 2.7),
        "cu": cu,
        "domain": np.ones(idx.size, np.int32),
    },
}

econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.5,
            processing_cost_per_t=14.0,
        ),
    ]
)
val = mp.evaluate_economics(model, econ)
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
pit = mp.solve_ultimate_pit(model, graph, econ)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.5, 0.8, 1.0])
rules = mp.PushbackRules(num_phases=2, min_mining_width_m=10.0, min_pushback_width_m=10.0)
pb = mp.select_pushbacks(model, graph, econ, rules, shells=shells)
assert graph.is_closed(pit.mask)
assert np.isclose(val.tonnes[pit.mask].sum(), pit.total_tonnes)
assert len(pb.by_phase) >= 1
```

One run across underground stope candidates, conflict graph, selection, and development layout:

```python
import mineplanning as mp
import numpy as np

dip = 76.0
origin, size, count = np.array([-20.0, 0.0, -5.0]), np.array([1.0, 2.0, 5.0]), np.array([52, 10, 8])
iz, iy, ix = np.meshgrid(*(np.arange(c) for c in count[::-1]), indexing="ij")
cx = origin[0] + (ix.ravel() + 0.5) * size[0]
cz = origin[2] + (iz.ravel() + 0.5) * size[2]
w = cx + cz / np.tan(np.radians(dip))
model = {
    "origin": origin,
    "size": size,
    "count": count,
    "columns": {
        "density": np.full(cx.size, 2.85),
        "au": np.where(np.abs(w - 12.0) <= 2.5, 4.0 + 3.0 * np.sin(iy.ravel() / 3.5) ** 2, 0.4),
    },
}
fw = mp.StopeFramework.planar(
    model,
    origin=(0.0, 0.0, 0.0),
    strike_deg=0.0,
    dip_deg=dip,
    section_spacing_m=2.0,
    level_interval_m=15.0,
    cell_m=1.0,
    u_count=10,
    v_count=2,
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
        mp.Destination("waste", kind="waste"),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=65.0,
            recovery=0.92,
            mining_cost_per_t=45.0,
            processing_cost_per_t=25.0,
        ),
    ]
)
pool = mp.generate_stope_candidates(fw, rules, econ, model)
conflicts = mp.build_pillar_conflicts(
    fw, rules, pool, mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)
)
sel = mp.select_stopes(fw, rules, pool, conflicts, econ, model, mip=mp.MipSettings(rel_gap=0.0))
dev = mp.design_underground_development(
    fw,
    sel,
    mp.DevelopmentRules(
        portal_pose=(-40.0, 10.0, 40.0, 0.0),
        max_gradient=1.0 / 7.0,
        min_radius_m=15.0,
        stope_standoff_m=10.0,
        footwall_drive_offset_m=8.0,
    ),
)
assert len(sel.selected_ids) > 0
assert dev.min_stope_clearance_m >= 10.0 - 1e-6
```

## Rules that hold everywhere

- **Grid convention.** `origin` is the minimum corner of cell `(0, 0, 0)`, not its centroid. The first
  centroid is `origin + 0.5 * size`. Linear block index runs x fastest: `p = ix + nx * (iy + ny * iz)`.
  3D arrays on regular models have C-contiguous shape `(nz, ny, nx)`. Passing `(nx, ny, nz)` raises
  `mp.InvalidInput`.
- **Units.** Lengths are metres (`length_unit` is `None` or `"m"`) and densities are `t/m3`. Other
  declared units raise `mp.InvalidInput`. Set `grade_scale` on `mp.Destination` to match your grade
  column (`0.01` for percent, `1e-6` for g/t with a price per tonne of metal, or `1.0` for g/t with a
  price per gram).
- **Sub-blocked models.** `mp.select_stopes` (stope reserves) and `DesignedPit.reconcile` read a
  `"subblocked"` layout (`parent`, `offset`, `scale`) on the parent grid of the framework or
  design, and `mp.StopeFramework.planar` takes the parent grid from one. Every other block-model
  entry point accepts `"regular"` and `"masked"` only and raises `mp.InvalidInput` on
  sub-blocks; regularise first, for example to generate stope candidates.
- **No stored EBV column.** Pass `mp.EconomicModel` with grades and density. `mp.evaluate_economics`,
  `mp.solve_ultimate_pit`, and `mp.solve_nested_shells` compute block values on the fly. Use
  `mp.pseudoflow_max_closure` only when you already hold raw node weights.
- **Revenue or cost that varies by block.** For a grade-dependent recovery, a by-product or a cost by rock
  type, compute currency per tonne of block and name the columns in `mp.Destination` with
  `revenue_per_t_attr` (scaled by the revenue factor, >= 0) and `cost_per_t_attr`. They add to the constant
  terms, and cut-off grades become `None`.
- **Large models.** Pass `seeds=value > 0` to `mp.build_slope_precedence`, valued at the largest revenue
  factor (over realisations, positive in any of them). The pits are the same on a smaller graph.
- **Keyword-only options and immutability.** Pass optional parameters by keyword as `_mineplanning.pyi`
  declares them. Result and rule objects are immutable; use `with_*` methods (such as
  `econ.with_revenue_factor(0.8)` or `pit_design.with_pinned_string(...)`) to create modified copies.
- **Determinism.** Results do not depend on thread count. Set an integer `seed` on stochastic routines
  (`mp.SlopeCheckParams`, `mp.MipSettings`). Only `time_limit_s` in `mp.MipSettings` can change a run.
- **CVaR stope selection.** `mp.select_stopes_cvar` and `mp.stope_cvar_frontier` solve the exact
  portfolio CVaR and honour `mip.time_limit_s`. `method="coupled"` (default) builds one MIP with a dense
  row per realisation; `method="benders"` adds L-shaped scenario cuts to a master MIP instead. On the
  README's seeded vein benchmark Benders was faster from 1,488 candidates x 100 realisations up; other
  models are not measured. `recourse="always_mill"` (default) mills every stope in every realisation;
  `"cutoff_waste"` and `"best_destination"` send a stope to waste per realisation for its mining cost
  (the waste destination's `mining_cost_per_t`). Both read the realised grade at the blast, so their
  values are an upper bound on what grade control can deliver.
- **Design alternatives.** Level elevations that overlap, or drift layouts shifted along strike, are
  alternatives a design cannot combine. Generate one pool per alternative on its own
  `mp.StopeFramework`, join them with `mp.merge_stope_pools(parts, pillars, design_costs=...,
  design_parents=..., design_conflicts=...)`, and solve with `mp.select_stope_designs` or
  `mp.select_stope_designs_cvar`. Read `selected_designs`, `report.bound`, `by_design`, and `parts`
  (one `StopeSelectionResult` per framework, ids offset by `design_pool.offsets`).
- **Stope inventory risk.** `mp.solve_realisation_stopes(fw, rules, pillars, econ, model, {"au": sims})`
  optimises one exact layout per realisation. Read `results`, `inclusion_probability` (per block), and
  the tables `summary`, `by_realisation`, `level_summary`, `level_by_realisation`. Stope ids differ
  between realisations. `mp.stope_risk_profile(layouts, econ, model, {"au": sims}, recourse=...)` totals
  fixed layouts in every realisation by stope, by level and overall; pass a layout's own `recourse` to
  reproduce its `scenario_values`. The realisations are equally likely.

## Missing values

- Air or mined-out blocks have `density == 0` or `NaN`. Air blocks carry zero tonnes, get destination
  index `-1`, and receive no precedence arcs.
- Negative density, `+/- Inf`, or `NaN` / negative grade on a rock block (`density > 0`) raises
  `mp.InvalidInput`.
- Missing geotechnical or structural domain codes use `int32` `-1`. Every rock block (`density > 0`)
  must carry a domain present in `mp.SlopeSectorTable` or `mp.DomainStrength`; `-1` on a rock block
  raises `mp.InvalidInput`.
- Unmined blocks in `NestedShellsResult.shell_of_block` and `PushbackResult.phase_of_block` carry `-1`.

## Errors

All library exceptions inherit from `mp.MineplanningError` and from a matching Python builtin:

- `mp.InvalidInput` (`ValueError`): bad shapes, wrong protocol version or kind, `"subblocked"` layout
  outside stope reserves and pit reconciliation,
  non-metre units, negative densities, invalid slope rows, missing domains, or out-of-range options.
- `mp.PrecedenceCycle` (`mp.InvalidInput`): a cycle in `mp.PrecedenceGraph`; the message lists the
  cycle's node ids.
- `mp.SolverError` (`RuntimeError`): infeasible or unbounded LP/MIP, ramp retracing failure, or failed
  convergence.
- `mp.MemoryLimitExceeded` (`MemoryError`): estimated working memory exceeds the budget before
  allocation.

Read the error message before changing arguments; validation reports name every bad input.

## Saving

- Rust configuration and result objects support `to_json()` / `from_json()` and Python `pickle` via
  `copyreg` (`mp.EconomicModel`, `mp.SlopeSectorTable`, `mp.PrecedenceGraph`, `mp.PitResult`,
  `mp.NestedShellsResult`, `mp.PushbackResult`, `mp.StopeFramework`, `mp.StopeCandidatePool`,
  `mp.ConflictGraph`, `mp.StopeSelectionResult`, `mp.DevelopmentLayout`, `mp.DesignRecipe`,
  `mp.SlopeCheckResult`, and related types).
- Reconstruct a `mp.DesignedPit` from its saved `mp.DesignRecipe` with `mp.replay_pit_design`.
- `mp.Table` exports through `to_pandas()`, `to_polars()`, `to_pyarrow()`, or `__arrow_c_stream__`.
  `mp.Mesh` and `mp.Polylines` expose read-only NumPy arrays and `__minetypes__()`.

## Data

mineplanning ships no bundled deposit files. Build seeded synthetic block models in NumPy (as in the
examples above) or generate deposits with `orebodies` (`import orebodies as ob`). Never invent or
hardcode geotechnical acceptance criteria; pass caller-supplied `mp.SlopeAcceptance` limits with their
source string.

## Write it fast

Correct mineplanning code still runs slower than needed when it skips warm starts, transitive reduction,
or vectorized Rust paths.

### Warm-start nested shells

Call `mp.solve_nested_shells(..., warm_start=True)` once over the full sequence of revenue factors. Do
not loop `mp.solve_ultimate_pit` in Python over each factor, which discards the normalized pseudoflow
forest between solves.

### Keep transitive reduction enabled

Leave `reduce=True` (the default) on `mp.build_slope_precedence`. Transitive reduction drops implied
multi-bench arcs while preserving the exact closure of every subset, keeping the graph smaller for
pseudoflow.

### Use morphology for pushback minimum width on large benches

Leave `width_method="morphology"` (the default) on `mp.PushbackRules`. The `"mip"` option solves a
per-bench binary covering MIP and is intended for small bench increments.

### Pass whole models, not per-block loops

Pass the full protocol object or NumPy arrays once to `mp.evaluate_economics`, `mp.build_slope_precedence`,
and `mp.generate_stope_candidates`. Avoid evaluating blocks or cutoffs one block at a time in Python.

### Bound coupled CVaR solves with `MipSettings`

`mp.select_stopes_cvar` solves one MIP over all candidates and realisations, or a sequence of master MIPs with
`method="benders"`. Pass `mip=mp.MipSettings(time_limit_s=...)` and `rel_gap=...` so large scenario sets stop within your time
budget and inspect `sel.report.status` and `sel.report.gap_rel`.

### Do not promise a speed

Report a runtime only after running and timing the code on the target machine. Otherwise state that
runtime is not measured.

## Hand it to a sibling

mineplanning belongs to the cratongen family at https://github.com/cratongen. No library imports
another. They exchange objects through the `__minetypes__` protocol, tables through Arrow, and arrays
through NumPy.

| Library | Import | What it does |
| --- | --- | --- |
| boitata | `import boitata as bt` | Geostatistics: drill holes, compositing, block models, variograms, kriging, simulation |
| segyrs | `import segyrs` | Read, write and slice SEG-Y files, including files larger than memory |
| transiograms | `import transiograms as tg` | Markov chains, hidden Markov models, transiograms and categorical simulation |
| wireframes | `import wireframes as wf` | Solids, surfaces and strings: read, write, measure and combine |
| geophysics | `import geophysics as gp` | Forward geophysics: gravity, magnetics, seismic, electrical and EM |
| mineplanning | `import mineplanning as mp` | Block value, pits, pushbacks, stopes and pit design |
| minescheduling | `import minescheduling as ms` | Open-pit and underground production scheduling |
| orebodies | `import orebodies as ob` | Seeded synthetic deposits with a known truth, drilling, blastholes and reconciliation |

What mineplanning reads and writes through `__minetypes__`:

| Direction | Kind | mineplanning type or entry point |
| --- | --- | --- |
| Read | `block_model` (`regular` or `masked`), `grid` | `mp.evaluate_economics`, `mp.build_slope_precedence`, `mp.solve_ultimate_pit`, `mp.solve_nested_shells`, `mp.select_pushbacks`, `mp.evaluate_pit_reserves`, `mp.StopeFramework`, `mp.generate_stope_candidates`, `mp.select_stopes`, `mp.design_pit` |
| Read | `mesh` | `topography=` on `mp.design_pit` and `mp.design_dump` |
| Read | `polylines` | toe geometry on `mp.design_dump` |
| Write | `table` | `mp.Table` (all reserve, rejection, panel, and reconciliation tables; also `__arrow_c_stream__`) |
| Write | `mesh` | `mp.Mesh` (`DesignedPit.to_surface`, `DesignedDump.to_surface`, `StopeSelectionResult.to_solids`, `DevelopmentLayout.to_tunnel_mesh`) |
| Write | `polylines` | `mp.Polylines` (`DesignedPit.to_polylines`, `DesignedPit.ramp_centreline`, `DevelopmentLayout.to_polylines`) |

### boitata

Pass a `bt.BlockModel` directly into `mp.build_slope_precedence` and `mp.evaluate_economics`.

```python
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

### orebodies

Pass a truth grid from `orebodies` (protocol kind `grid`) directly to `mp.evaluate_economics`.

```python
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

### wireframes

Convert closed stope or pit solids (`mp.Mesh`) with `wf.Mesh.from_minetypes` for mesh operations or
independent block-fraction checks.

```python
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

### minescheduling

Hand `graph.arcs`, the block model mapping, and pit or pushback masks to `minescheduling`.

```python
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

### segyrs, transiograms, and geophysics

mineplanning has no direct handoff with `segyrs` or `geophysics`. Pass categorical domain codes from
`transiograms` as an `int32` `"domain"` column (with `-1` for missing/air) on the same grid.

## Before you report a result

Run the code and assert the physical and mathematical invariants on the outputs you report:

- **Precedence closure.** Check `graph.is_closed(pit.mask)` on every pit and shell, and verify that
  nested shells over increasing revenue factors satisfy `s_k.mask <= s_{k+1}.mask`.
- **Mass and metal balance.** Check that pit, pushback, and stope reserve tables sum to the same
  rock tonnes, ore tonnes, and contained metal as the underlying block model or exact block fractions.
- **Reconciliation identity.** On a designed pit, check that shell tonnes plus discretization variance
  plus ramp variance equals design tonnes on every bench and in total, and inspect design validation
  findings.
- **Solver status and gap.** Report `report.status` and `report.gap_rel` on any MIP result.

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 10, 10, 5
idx = np.arange(nx * ny * nz)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
cu = 1.1 * np.exp(-(((ix - 4.5) / 2.5) ** 2 + ((iy - 4.5) / 2.5) ** 2))
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {"density": np.full(idx.size, 2.7), "cu": cu, "domain": np.ones(idx.size, np.int32)},
}
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.5,
            processing_cost_per_t=14.0,
        ),
    ]
)
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.5, 0.8, 1.0])
for a, b in zip(shells.shells, shells.shells[1:]):
    assert graph.is_closed(a.mask) and np.all(a.mask <= b.mask)
pit = shells.shells[-1]
val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
assert np.isclose(pit.total_tonnes, val.tonnes[pit.mask].sum(), rtol=1e-9)
assert np.isclose(pit.ore_tonnes, val.ore_tonnes[pit.mask].sum(), rtol=1e-9)
assert np.isclose(pit.total_value, val.value[pit.mask].sum(), rtol=1e-9)
```

Report units, revenue factors, slope parameters, and any non-zero MIP optimality gap beside the numbers.
