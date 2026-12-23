# How mineplanning is organized

mineplanning is built around one principle: every planning step is a pure top-level function that takes a block model (or earlier result) plus immutable engineering rules, runs its numerical work in Rust, and returns structured result objects with exact mass, metal, and value balances.

## The architecture map

<figure class="bt-figure">
--8<-- "svg/g-api-map.svg"
<figcaption><b>Figure 1.</b> Data enters as plain dicts or <code>__minetypes__()</code> objects, pairs with immutable rule objects, flows through the open-pit, underground, or shared solver functions, and leaves as <code>Table</code>, <code>Mesh</code>, and <code>Polylines</code> protocol objects.</figcaption>
</figure>

One short script exercises every layer from input dict to rule objects, precedence graph, pseudoflow solver, and reserve table:

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 12, 12, 6
idx = np.arange(nx * ny * nz)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
cu = 1.4 * np.exp(-(((ix - 5.5) / 3.2) ** 2 + ((iy - 5.5) / 3.2) ** 2)) * (0.7 + 0.05 * iz)
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {"density": np.full(idx.size, 2.7), "cu": cu, "domain": np.ones(idx.size, np.int32)},
}

slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.0, 4.0)])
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
graph = mp.build_slope_precedence(model, slopes, max_bench_span=3)
pit = mp.solve_ultimate_pit(model, graph, econ)
tbl = pit.to_table()
print(graph)
print(f"mined blocks: {int(pit.mask.sum())}, ore tonnes: {pit.ore_tonnes:,.0f} t")
print(f"table columns: {tbl.column_names}")
```

```text
PrecedenceGraph(864 nodes, 10048 arcs)
mined blocks: 464, ore tonnes: 788,400 t
table columns: ('revenue_factor', 'blocks', 'total_tonnes', 'ore_tonnes', 'waste_tonnes', 'strip_ratio', 'total_value')
```

## Four kinds of object

Every symbol in `mineplanning` belongs to one of four kinds. Knowing which kind you hold tells you how it behaves and how to serialize or hand it off.

<div class="bt-compare" markdown>

| Kind | Examples | Holds | Key operations |
| --- | --- | --- | --- |
| Input mapping | `dict`, `BlockModel.__minetypes__()` | Grid geometry and NumPy arrays | Passed straight to functions; no wrapper class needed |
| Rule / specification | `EconomicModel`, `SlopeSectorTable`, `StopeRules`, `PillarRules`, `RampRule`, `DomainStrength`, `MipSettings` | Immutable engineering parameters | `to_json()`, `from_json()`, pickleable |
| Graph / result object | `PrecedenceGraph`, `PitResult`, `NestedShellsResult`, `PushbackResult`, `StopeCandidatePool`, `DesignedPit`, `SlopeCheckResult` | Computed masks, tables, geometry, solver records | `.to_table()`, `.to_surface()`, `.to_polylines()`, `.reconcile()`, `to_json()` |
| Protocol output | `Table`, `Mesh`, `Polylines` | Read-only NumPy arrays with `__minetypes__()` | `table["col"]`, `to_pandas()`, `to_polars()`, `mesh.volume` |

</div>

!!! key "Key idea"
    There is no hidden global state or stateful session. Functions never mutate your block model or rule objects; every call takes explicit inputs and returns a self-contained result.

## Conventions

- **Units**: lengths in metres (`m`), densities in `t/m3`, unit weights in `kN/m3`, cohesion and pore pressure in `kPa`, angles in degrees (`deg`). Azimuth is clockwise from north (`+y`), so east is `90 deg` and south is `180 deg`.
- **Grid order**: `origin` is the minimum corner of block `(0, 0, 0)`, not its centroid. Linear indices run `x` fastest: `p = ix + nx * (iy + ny * iz)`. Reshaping any per-block 1D array to `(nz, ny, nx)` indexes `[iz, iy, ix]`.
- **Air blocks**: a density of `0` or `NaN` marks air. Air blocks contribute zero tonnes and receive no slope precedence arcs.
- **Keyword options**: engineering parameters with defaults are keyword-only so positional mistakes fail fast.
- **Exact reconciliation**: every reserve table (`by_phase`, `by_bench`, `by_panel`, `by_stope`, `by_level`, `by_domain`) reconciles to the underlying block or sub-block model to floating-point precision.

## Errors

Every exception raised by the library subclasses `mp.MineplanningError` as well as a standard Python exception where applicable, so you can catch either the library base class or a narrow error type.

<div class="bt-compare" markdown>

| Error | Raised when |
| --- | --- |
| `InvalidInput` | Bad protocol version, negative block size, missing column, out-of-range angle or strength parameter |
| `PrecedenceCycle` | Supplied `(successor, predecessor)` arcs contain a directed cycle |
| `SolverError` | An LP, MIP, or limit-equilibrium solve fails to converge or hits an infeasible state |
| `MemoryLimitExceeded` | A precedence or conflict graph would exceed the configured safety limit |

</div>

```python
try:
    mp.PrecedenceGraph(2, np.array([[0, 1], [1, 0]], dtype=np.int64))
except mp.MineplanningError as err:
    print(f"{type(err).__name__}: {err}")
```

```text
PrecedenceCycle: precedence cycle detected involving 2 nodes (sample cycle: [0, 1])
```

!!! pitfall "Pitfall"
    Passing centroids as `origin` shifts the entire block model by half a block in `(x, y, z)`, which breaks geometric alignment with topography meshes, stope frameworks, and ramp exit points. Always subtract `0.5 * size` when converting from cell centres to `origin`.

## Rust underneath

All heavy kernels live in the Rust workspace (`mineplanning-core`, `mineplanning-solver`, `mineplanning-pit`, `mineplanning-ug`, `mineplanning-design`, `mineplanning-slope`):

- Double-precision (`f64`) arithmetic throughout, including Hochbaum pseudoflow, dual-simplex LP, branch-and-cut MIP with odd-cycle and Benders cuts, section dynamic programming, graded 3D Dubins paths, and Morgenstern-Price limit equilibrium.
- Deterministic outputs regardless of Rayon thread count.
- Zero runtime dependencies beyond NumPy; `Table.to_pandas()`, `to_polars()`, and `to_pyarrow()` import those packages lazily only when called.

## API map

<div class="grid cards bt-api-map" markdown>

-   **[Value and precedence](../api/value-and-precedence.md)**

    ---

    `Destination`, `EconomicModel`, `evaluate_economics`, `SlopeSectorRow`, `SlopeSectorTable`, `PrecedenceGraph`, `build_slope_precedence`

-   **[Pits, shells and pushbacks](../api/pits.md)**

    ---

    `solve_ultimate_pit`, `solve_nested_shells`, `solve_realisation_pits`, `pit_risk_frontier`, `select_pushbacks`, `evaluate_pit_reserves`

-   **[Stopes](../api/stopes.md)**

    ---

    `StopeFramework`, `StopeRules`, `generate_stope_candidates`, `PillarRules`, `build_pillar_conflicts`, `select_stopes`, `select_stopes_cvar`, `stope_cvar_frontier`

-   **[Underground development](../api/development.md)**

    ---

    `dubins_path_3d`, `DevelopmentRules`, `design_underground_development`, `optimize_stopes_with_development`, `locate_shaft_and_orepass`, `npv_access_junction`

-   **[Pit and dump design](../api/design.md)**

    ---

    `RampRule`, `design_pit`, `DesignedPit`, `replay_pit_design`, `pit_panels`, `design_dump`, `clean_string`, `clip_polyline`

-   **[Slope checks](../api/slope.md)**

    ---

    `DomainStrength`, `StrengthUncertainty`, `SlopeAcceptance`, `SlopeCheckParams`, `check_section_2d`, `check_pit_slopes`, `validate_slope_inputs`

-   **[Solvers](../api/solvers.md)**

    ---

    `solve_lp`, `solve_mip`, `MipSettings`, `MipReport`, `LpResult`, `solve_gle_surface`

-   **[Protocol objects and errors](../api/protocol-and-errors.md)**

    ---

    `Table`, `Mesh`, `Polylines`, `MineplanningError`, `InvalidInput`, `PrecedenceCycle`, `SolverError`, `MemoryLimitExceeded`

</div>
