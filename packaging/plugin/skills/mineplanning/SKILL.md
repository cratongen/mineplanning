---
name: mineplanning
description: Write Python code with mineplanning (import mineplanning as mp) for open-pit and underground mine planning. Trigger whenever code imports mineplanning or the user asks for block valuation, slope precedence, ultimate pits, nested shells, pit risk frontiers, pushbacks, stope optimization, CVaR stopes, Dubins declines, shaft siting, pit or dump design, ramp volumes, or limit-equilibrium slope checks, even if mineplanning is not named. Use sibling skills for kriging (boitata), scheduling (minescheduling), meshes (wireframes), or synthetic deposits (orebodies).
---

# mineplanning

Import `mineplanning` as `mp`. It requires Python 3.11+ and NumPy. All core routines run in compiled Rust and exchange block models, meshes, polylines, and tables through `__minetypes__` v1 and Arrow.

Read `references/api-catalog.md` when you need the complete 107-symbol catalog, `mp.datasets` loaders, 2D string utilities, serialization rules, or error hierarchy. Read `references/workflows-and-siblings.md` when you need extended recipes for pit design with topography, dump design, pit-wide slope checks, multi-design stope alternatives, shaft and orepass siting, or cross-library `__minetypes__` handoffs.

## Scope and sibling boundaries

`mineplanning` owns mine geometry, block valuation, slope precedence, pit and stope optimization, underground access layout, parametric pit and dump design, and limit-equilibrium slope checks. No cratongen library imports another; they connect through `__minetypes__`, Arrow, and NumPy.

| Library | Import | Domain ownership |
| --- | --- | --- |
| `mineplanning` | `import mineplanning as mp` | Block value, slope precedence, pits, pushbacks, stopes, underground access, pit and dump design, slope stability |
| `boitata` | `import boitata as bt` | Geostatistics: drill holes, compositing, block models, variograms, kriging, simulation |
| `minescheduling` | `import minescheduling as ms` | Open-pit and underground multi-period production scheduling |
| `orebodies` | `import orebodies as ob` | Seeded synthetic deposits with known truth, drilling, blastholes, and reconciliation |
| `wireframes` | `import wireframes as wf` | General 3D solids, surfaces, strings, booleans, and volume queries |
| `transiograms` | `import transiograms as tg` | Markov chains, hidden Markov models, transiograms, and categorical simulation |
| `geophysics` | `import geophysics as gp` | Forward geophysics: gravity, magnetics, seismic, electrical, and EM |
| `segyrs` | `import segyrs` | Read, write, and slice SEG-Y seismic files |

## Task-to-API routing

### Open-pit routing

| Goal | Entry point | Minimal call shape |
| --- | --- | --- |
| Route and value blocks on the fly | `mp.evaluate_economics` | `mp.evaluate_economics(model, econ, revenue_factor=1.0)` |
| Build geotechnical slope precedence | `mp.build_slope_precedence` | `mp.build_slope_precedence(model, slopes, max_bench_span=4, seeds=mask)` |
| Solve single ultimate pit | `mp.solve_ultimate_pit` | `mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)` |
| Solve nested shells across revenue factors | `mp.solve_nested_shells` | `mp.solve_nested_shells(model, graph, econ, revenue_factors=[...], warm_start=True)` |
| Solve one pit per grade realisation | `mp.solve_realisation_pits` | `mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})` |
| Trade expected pit value vs semi-deviation | `mp.pit_risk_frontier` | `mp.pit_risk_frontier(model, graph, econ, grades={"cu": sims})` |
| Profile shell spread and downside risk | `mp.shell_risk_profile` | `mp.shell_risk_profile(model, econ, shells, grades={"cu": sims})` |
| Select min-width pushback phases | `mp.select_pushbacks` | `mp.select_pushbacks(model, graph, econ, rules, shells=shells)` |
| Design benches, berms, and haul ramps | `mp.design_pit` | `mp.design_pit(model, pit, slopes, ramps=[ramp], topography=topo)` |
| Reconcile shell vs designed pit | `DesignedPit.reconcile` | `design.reconcile(model, econ)` |
| Screen ramp rock volume before design | `mp.ramp_volume_pappus` | `mp.ramp_volume_pappus(s, h, kappa, w_eff_m=28.0)` |
| Design a waste dump in lifts | `mp.design_dump` | `mp.design_dump(toe, repose_angle_deg=37.0, lift_height_m=15.0)` |
| Check pit walls or a 2D slope section | `mp.check_pit_slopes`, `mp.check_section_2d` | `mp.check_pit_slopes(design, model, slopes, strengths, acceptance=acc)` |
| Load bundled porphyry or ACADS benchmarks | `mp.datasets` | `mp.datasets.porphyry_cu_au(scale="reblocked")`, `mp.datasets.acads_slope_benchmark()` |

Use `mp.pseudoflow_max_closure(graph, weights)` only when you hold raw node weights directly (such as from `mp.datasets.load_minelib`). For block models, pass `mp.EconomicModel` so valuation runs on the fly.

### Underground routing

| Goal | Entry point | Minimal call shape |
| --- | --- | --- |
| Build a planar or surface stope lattice | `mp.StopeFramework.planar` | `mp.StopeFramework.planar(model, origin=..., strike_deg=..., dip_deg=..., ...)` |
| Generate stope candidates with dilution | `mp.generate_stope_candidates` | `mp.generate_stope_candidates(fw, rules, econ, model)` |
| Union candidate pools from quantile fields | `mp.union_stope_pools` | `mp.union_stope_pools([etype_pool, p10_pool, p90_pool])` |
| Build pillar or fill conflict graph | `mp.build_pillar_conflicts` | `mp.build_pillar_conflicts(fw, rules, pool, pillars)` |
| Select optimal non-overlapping stopes | `mp.select_stopes` | `mp.select_stopes(fw, rules, pool, conflicts, econ, model, mip=mip)` |
| Select risk-aware CVaR stopes | `mp.select_stopes_cvar` | `mp.select_stopes_cvar(fw, rules, pool, conflicts, econ, model, sims, method="benders", recourse="cutoff_waste")` |
| Trace CVaR vs expected-value frontier | `mp.stope_cvar_frontier` | `mp.stope_cvar_frontier(fw, rules, pool, conflicts, econ, model, sims)` |
| Choose between mutually exclusive designs | `mp.merge_stope_pools`, `mp.select_stope_designs` | `mp.select_stope_designs(design_pool, econ, model)` |
| Optimize one layout per realisation | `mp.solve_realisation_stopes` | `mp.solve_realisation_stopes(fw, rules, pillars, econ, model, sims)` |
| Evaluate fixed stope layouts over sims | `mp.stope_risk_profile` | `mp.stope_risk_profile(layouts, econ, model, sims, recourse=...)` |
| Lay out graded Dubins decline and drives | `mp.design_underground_development` | `mp.design_underground_development(fw, sel, dev_rules)` |
| Feed level development costs back into MIP | `mp.optimize_stopes_with_development` | `mp.optimize_stopes_with_development(fw, rules, pool, conflicts, dev_rules, econ, model)` |
| Locate hoisting shaft and orepass levels | `mp.locate_shaft_and_orepass` | `mp.locate_shaft_and_orepass(xy, rl, tonnes, standoff_line=..., ...)` |
| Find NPV-optimal 2-drawpoint junction | `mp.npv_access_junction` | `mp.npv_access_junction(portal, dp1, dp2, value_1=..., value_2=..., ...)` |
| Load bundled underground gold benchmark | `mp.datasets.orogenic_au_vein` | `mp.datasets.orogenic_au_vein(seed=42, n_levels=4, n_realisations=8)` |

For `mp.select_stopes_cvar`, `mp.stope_cvar_frontier`, and `mp.select_stope_designs_cvar`:

- `method="coupled"` (default) builds one MIP with a dense row per realisation. `method="benders"` adds L-shaped scenario cuts to a master MIP; switch to `"benders"` when candidate count times realisations is large.
- `recourse="always_mill"` (default) mills every selected stope in every realisation. `"cutoff_waste"` and `"best_destination"` send a blasted stope to waste per realisation for the waste destination's `mining_cost_per_t` (which must be strictly positive, not `0.0`). Both waste routes read the realised grade at blasting and give an upper bound on grade-control value.

## Conventions and silent-failure traps

- **Grid coordinates and axis order.** `origin` is the minimum corner of cell `(0, 0, 0)`, not its centroid. The first centroid is `origin + 0.5 * size`. Flat 1D block indices run x-fastest: `p = ix + nx * (iy + ny * iz)`. Regular 3D arrays must be C-contiguous with shape `(nz, ny, nx)`. Passing `(nx, ny, nz)` raises `mp.InvalidInput`.
- **Units and grade scale.** Lengths must be metres (`length_unit` is `None` or `"m"`) and densities must be `t/m3`. Set `grade_scale` on `mp.Destination` to convert grades to metal per tonne: `0.01` for `%`, `1e-6` for `g/t` priced per tonne of metal, or `1.0` for `g/t` priced per gram.
- **`SlopeSectorRow` directions and ramp allowance.** `azimuth_deg` is the **outward wall normal** (compass side of the pit: north wall `0`, east wall `90`, south wall `180`, west wall `270`). That is 180 degrees opposite to the wall dip direction (into the pit) used by `mp.DomainStrength.bedding_anisotropic`. `ramp_allowance_deg` is the **resulting overall slope angle** (flatter than `inter_ramp_deg`), not an angular deduction to subtract. `inter_ramp_deg` is derived from face angle, bench height, and berm width; passing an explicit value that differs by more than `0.05` deg raises `mp.InvalidInput`. `SlopeSectorTable` `interp` accepts `"cosine"`, `"linear"`, or `"none"`.
- **`StopeFramework.planar` `(u, v, w)` and `skins_m`.** `origin` is the footwall corner of the bottom level at `u = 0`. `u` runs along `strike_deg` (clockwise from north `+y`) in steps of `section_spacing_m`. `v` indexes levels vertically in steps of `level_interval_m`. `w` runs horizontally along the dip direction (`strike_deg + 90` deg by the right-hand rule) in steps of `cell_m`, with true width `(h - f) * sin(dip_deg)`. `StopeRules.skins_m` is ordered `(footwall, hangingwall, roof, floor)` in metres.
- **Missing values and air blocks.** Air or mined-out blocks have `density == 0` or `NaN`; they get zero tonnes, destination `-1`, and no precedence arcs. Negative density, `+/-Inf`, or `NaN`/negative grade on a rock block (`density > 0`) raises `mp.InvalidInput`. Missing geotechnical domain codes use `int32` `-1`; every rock block must hold a domain present in `SlopeSectorTable` or `DomainStrength`. Unmined blocks in `shell_of_block` and `phase_of_block` carry `-1`.
- **Sub-blocked models.** Only `mp.select_stopes`, `DesignedPit.reconcile`, and `mp.StopeFramework.planar` (reads parent grid) accept `"subblocked"` models (`parent`, `offset`, `scale`). Every other entry point requires `"regular"` or `"masked"` and raises `mp.InvalidInput` on sub-blocks.
- **Bundled datasets and slope acceptance.** Use `mp.datasets` (`porphyry_cu_au`, `orogenic_au_vein`, `acads_slope_benchmark`, `load_minelib`) for offline reproducible benchmarks. Never invent geotechnical acceptance criteria; pass caller-supplied `mp.SlopeAcceptance` limits with their `source` string.
- **Immutability and determinism.** Result and rule objects are immutable; use `with_*` methods (such as `econ.with_revenue_factor(0.8)` or `design.with_pinned_vertices(...)`) for modified copies. Results do not depend on thread count; set integer `seed` on `mp.MipSettings` and `mp.SlopeCheckParams`.

## Verified end-to-end recipes

### 1. Open-pit ultimate pit, nested shells, pushbacks, and risk frontier

```python
import mineplanning as mp
import numpy as np

bundle = mp.datasets.porphyry_cu_au(seed=42, scale="reblocked", n_realisations=4)
model, econ, slopes = bundle["model"], bundle["econ"], bundle["slopes"]

val = mp.evaluate_economics(model, econ)
seeded_graph = mp.build_slope_precedence(model, slopes, max_bench_span=4, seeds=val.value > 0)
pit = mp.solve_ultimate_pit(model, seeded_graph, econ)
shells = mp.solve_nested_shells(model, seeded_graph, econ, revenue_factors=[0.6, 0.8, 1.0])
rules = mp.PushbackRules(num_phases=2, min_mining_width_m=30.0, min_pushback_width_m=30.0)
pushbacks = mp.select_pushbacks(model, seeded_graph, econ, rules, shells=shells)

full_graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
frontier = mp.pit_risk_frontier(
    model, full_graph, econ, grades=bundle["realisations"], risk_aversions=[0.5, 2.0]
)
assert seeded_graph.is_closed(pit.mask)
assert np.isclose(val.tonnes[pit.mask].sum(), pit.total_tonnes, rtol=1e-9)
assert len(pushbacks.by_phase) >= 1 and len(frontier) >= 1
```

### 2. Underground stopes, Benders CVaR with waste recourse, and Dubins development

```python
import mineplanning as mp

ug = mp.datasets.orogenic_au_vein(seed=42, n_levels=3, n_realisations=4)
model, fw, rules, pillars, econ = ug["model"], ug["framework"], ug["rules"], ug["pillars"], ug["econ"]

pool = mp.generate_stope_candidates(fw, rules, econ, model)
conflicts = mp.build_pillar_conflicts(fw, rules, pool, pillars)
sel = mp.select_stopes(fw, rules, pool, conflicts, econ, model, mip=mp.MipSettings(rel_gap=0.01, seed=0))

econ_rec = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=65.0),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=90.0,
            recovery=0.93,
            mining_cost_per_t=65.0,
            processing_cost_per_t=32.0,
        ),
    ]
)
sel_cvar = mp.select_stopes_cvar(
    fw,
    rules,
    pool,
    conflicts,
    econ_rec,
    model,
    {"au": ug["realisations"]["au"]},
    lambda_ev=0.5,
    alpha=0.25,
    method="benders",
    recourse="cutoff_waste",
    mip=mp.MipSettings(rel_gap=0.02, time_limit_s=15.0, seed=0),
)
dev = mp.design_underground_development(fw, sel, ug["dev_rules"])
assert len(sel.selected_ids) > 0 and len(sel_cvar.selected_ids) > 0
assert dev.min_stope_clearance_m >= ug["dev_rules"].stope_standoff_m - 1e-6
```

### 3. Parametric pit design, recipe round-trip, ramp screening, and 2D slope check

```python
import pathlib
import tempfile
import mineplanning as mp
import numpy as np

bundle = mp.datasets.porphyry_cu_au(seed=42, scale="reblocked")
model, econ, slopes = bundle["model"], bundle["econ"], bundle["slopes"]
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
pit = mp.solve_ultimate_pit(model, graph, econ)

design = mp.design_pit(model, pit, slopes, min_floor_width_m=30.0)
rec = design.reconcile(model, econ)
summary = rec.summary
assert design.is_valid
assert np.allclose(summary["shell"] + summary["delta_discretization"] + summary["delta_ramp"], summary["design"])

with tempfile.TemporaryDirectory() as tmp:
    recipe_path = pathlib.Path(tmp) / "pit_recipe.json"
    recipe_path.write_text(design.recipe.to_json(), encoding="utf-8")
    replayed = mp.replay_pit_design(
        mp.DesignRecipe.from_json(recipe_path.read_text(encoding="utf-8")), model, slopes
    )
    assert replayed.n_benches == design.n_benches

s = np.linspace(0.0, 1000.0, 101)
ramp_est = mp.ramp_volume_pappus(s, 0.10 * s, np.zeros_like(s), w_eff_m=28.0)
assert np.isclose(ramp_est.volume_m3, mp.ramp_volume_straight(28.0, 100.0, 0.10), rtol=1e-4)

acads = mp.datasets.acads_slope_benchmark()
slope_res = mp.check_section_2d(acads["profile_xy"], acads["strengths"], bottom_y=acads["bottom_y"])
assert 0.95 <= slope_res.fos_morgenstern_price <= 1.05
```

## Before you report a result

Run quantitative invariants on every output you report, and state units, revenue factors, slope parameters, and any non-zero MIP gap beside the numbers.

```python
import mineplanning as mp
import numpy as np

bundle = mp.datasets.porphyry_cu_au(seed=7, scale="reblocked")
model, econ, slopes = bundle["model"], bundle["econ"], bundle["slopes"]
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=[0.5, 0.8, 1.0])

for inner, outer in zip(shells.shells, shells.shells[1:]):
    assert graph.is_closed(inner.mask) and np.all(inner.mask <= outer.mask)
pit = shells.shells[-1]
assert graph.is_closed(pit.mask)
val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
assert np.isclose(pit.total_tonnes, val.tonnes[pit.mask].sum(), rtol=1e-9)
assert np.isclose(pit.ore_tonnes, val.ore_tonnes[pit.mask].sum(), rtol=1e-9)
assert np.isclose(pit.total_value, val.value[pit.mask].sum(), rtol=1e-9)
```

For MIP results (`select_stopes`, `select_stopes_cvar`, `select_stope_designs`, `solve_mip`), always inspect and report `report.status` and `report.gap_rel`. For designed pits, inspect `design.validation` and `design.is_valid`.

## Performance and memory guardrails

- **Warm-start nested shells.** Call `mp.solve_nested_shells(..., warm_start=True)` once over the full sequence of revenue factors. Do not loop `mp.solve_ultimate_pit` in Python, which discards the normalized pseudoflow forest each step.
- **Seed and reduce large precedence graphs.** Leave `reduce=True` on `mp.build_slope_precedence` and pass `seeds=val.value > 0` valued at the largest revenue factor (or positive in any realisation) to shrink the graph without changing the pit. Exception: pass an unseeded graph (`seeds=None`) to `mp.pit_risk_frontier` because negative scenario weights can make unseeded blocks positive. Use `memory_budget_bytes=` to cap RAM (default is 70% of available RAM).
- **Keep morphology for pushback width.** Leave `width_method="morphology"` on `mp.PushbackRules` for large benches; reserve `"mip"` for small bench increments.
- **Bound CVaR and switch to Benders on large matrices.** Set `mip=mp.MipSettings(time_limit_s=..., rel_gap=...)` on `mp.select_stopes_cvar` and switch to `method="benders"` when candidate count times realisations grows large.
- **Vectorize over full models.** Pass full protocol models or NumPy arrays once into Rust. Never loop over blocks in Python, and report runtimes only after measuring on the target machine.

## Cross-library `__minetypes__` handoffs

Pass `boitata.BlockModel` or `orebodies` truth grids straight into `mp.evaluate_economics` and `mp.build_slope_precedence`. Hand `graph.arcs` and the model mapping to `minescheduling`, and convert `mp.Mesh` solids with `wireframes.Mesh.from_minetypes`.

| Direction | `__minetypes__` kind | Entry points |
| --- | --- | --- |
| Read | `block_model` (`regular`, `masked`), `grid` | `evaluate_economics`, `build_slope_precedence`, `solve_ultimate_pit`, `solve_nested_shells`, `select_pushbacks`, `StopeFramework`, `generate_stope_candidates`, `select_stopes`, `design_pit` |
| Read | `mesh`, `polylines` | `topography=` and `phreatic_surface=` (`mesh`); `toe` on `design_dump` (`polylines`) |
| Write | `table`, `mesh`, `polylines` | `mp.Table` (Arrow C stream, pandas, polars), `mp.Mesh` (`to_surface`, `to_solids`, `to_tunnel_mesh`), `mp.Polylines` (`to_polylines`, `ramp_centreline`) |

See `references/workflows-and-siblings.md` for runnable handoff scripts with `boitata`, `orebodies`, `wireframes`, `minescheduling`, and `transiograms`.

## Anti-patterns and live introspection

| Never do this | Do this instead |
| --- | --- |
| Pass `(nx, ny, nz)` 3D arrays to a block model | Pass C-contiguous `(nz, ny, nx)` or x-fastest 1D `(N,)` arrays |
| Loop `mp.solve_ultimate_pit` over revenue factors | Call `mp.solve_nested_shells(..., warm_start=True)` once |
| Subtract `ramp_allowance_deg` from `inter_ramp_deg` | Pass the resulting flatter overall slope angle as `ramp_allowance_deg` |
| Treat `SlopeSectorRow.azimuth_deg` as wall dip direction | Pass the outward wall normal (north `0`, east `90`, south `180`, west `270`) |
| Leave waste `mining_cost_per_t=0.0` with waste recourse | Set positive `mining_cost_per_t` on the waste `Destination` |
| Pass a `seeds=` graph to `mp.pit_risk_frontier` | Build an unseeded `PrecedenceGraph` for `mp.pit_risk_frontier` |
| Hardcode or invent `SlopeAcceptance` FoS/PoF limits | Pass caller-supplied `mp.SlopeAcceptance` limits with their `source` |
| Guess parameter names or positional vs keyword args | Inspect `_mineplanning.pyi` and `inspect.signature` before calling |

Inspect the installed package before writing an unfamiliar call:

```sh
python -c "import inspect, pathlib, mineplanning; print(mineplanning.__version__, len(mineplanning.__all__), pathlib.Path(mineplanning.__file__).with_name('_mineplanning.pyi')); print(inspect.signature(mineplanning.solve_ultimate_pit))"
```
