# 00: Architecture, Crate Graph, Data Model, and Handoff Contract

## 1. Purpose and Scope

`mineplanning` (`import mineplanning as mp`) is a pure-Rust, Python-exposed library for open-pit and underground mine planning. Open-pit and underground workflows are interleaved across the roadmap with equal commitment.

`mineplanning` has zero runtime or build dependency on `boitata`. It accepts block models and geostatistical realisations as contiguous NumPy arrays (compatible out of the box with `boitata` and `orebodies`), exchanges 3D solids, surfaces, and polylines with `wireframes`, and exports spatial extraction geometries, precedence graphs, bench-phase panels, stope solids, development layouts, and reserve tables to `minescheduling`.

Four owner decisions from 2026-11-19 shape this architecture:

1. **In-house pure-Rust LP/MIP solver**: all linear and mixed-integer solvers are implemented in pure Rust inside this workspace. No HiGHS, COIN-OR, GLPK, or other C/C++ solver is linked. Wheel builds require only the Rust toolchain and `maturin`.
2. **Shared solver crates in `mineplanning`**: the shared optimization engines (`PrecedenceGraph`, Hochbaum pseudoflow maximum-closure solver, revised dual simplex LP solver, and branch-and-bound MIP solver) live in `crates/core` (`mineplanning-core`) and `crates/solver` (`mineplanning-solver`). Both crates are published to crates.io and reused by `minescheduling` at the Rust level only. Each Python wheel (`mineplanning` and `minescheduling`) stays standalone.
3. **Stope optimizer formulation**: candidate stope shapes are generated per section by dynamic programming over a 3D stope coordinate framework, and a non-overlapping, pillar-respecting set is selected over the clique-strengthened conflict graph by the in-house branch-and-bound solver with a proven dual bound and reported optimality gap.
4. **Full parametric pit and ramp design**: pit design expands a shell or phase bench by bench into toes, crests, berms, and a spiral or switchback haul ramp of given width and inside-edge gradient, builds a closed triangulated pit surface through `wireframes`, and records pinned strings and replayable design recipes for editing, regeneration, and shell-versus-design reconciliation. Road engineering details (super-elevation, drainage ditches, safety bunds, curve widening) are excluded.

## 2. Workspace and Crate Layout

The repository is a single Cargo workspace (`resolver = "3"`, `edition = "2024"`) with seven crates under `crates/` and the Python package under `python/mineplanning/`.

```text
mineplanning/
├── Cargo.toml
├── rust-toolchain.toml
├── mise.toml
├── pyproject.toml
├── crates/
│   ├── core/       # package: mineplanning-core (published, shared with minescheduling)
│   ├── solver/     # package: mineplanning-solver (published, shared with minescheduling)
│   ├── pit/        # package: mineplanning-pit
│   ├── stope/      # package: mineplanning-stope
│   ├── design/     # package: mineplanning-design
│   ├── slope/      # package: mineplanning-slope
│   └── py/         # package: mineplanning-py (cdylib _mineplanning, publish = false)
├── python/
│   ├── mineplanning/
│   │   ├── __init__.py
│   │   ├── _mineplanning.pyi
│   │   ├── plot.py
│   │   ├── datasets.py
│   │   ├── checks.py
│   │   └── errors.py
│   └── tests/
├── examples/
└── docs/
    └── design/
```

### 2.1 Crate Responsibilities and Dependency DAG

| Crate | Package Name | Published | Dependencies (workspace) | Responsibility |
| --- | --- | --- | --- | --- |
| `crates/core` | `mineplanning-core` | yes | none | `BlockGrid`, `EconomicModel`, `Destination`, `CutoffPolicy`, `SlopeSectorTable`, `ReserveTable`, `ValidationReport`, `MemoryBudget`, `SplitMix64` / `Xoshiro256PlusPlus` RNG, and `MineplanningError`. |
| `crates/solver` | `mineplanning-solver` | yes | `core` | `PrecedenceGraph` (CSR adjacency + Tarjan SCC cycle check), Hochbaum pseudoflow maximum-closure solver (highest-label, lowest-label, dual-thread race, warm-start forest transfer), pure-Rust revised dual simplex LP solver (`SimplexSolver`), and pure-Rust branch-and-bound MIP solver (`BranchAndBoundSolver`). |
| `crates/pit` | `mineplanning-pit` | yes | `core`, `solver` | Bench-by-bench transitively reduced slope-cone precedence builder, ultimate pit wrapper, warm-started nested shells over revenue factors, pushback/phase partitioning with morphological opening, shrinking deferral, optional per-bench minimum-width MIP, and pit reserve tables. |
| `crates/stope` | `mineplanning-stope` | yes | `core`, `solver` | Model-derived and planar coordinate frameworks, true thickness and dilution skin evaluation, section dynamic programming candidate generator, multi-reason rejection taxonomy, rib/sill/crown pillar conflict graph, greedy maximal-clique cover, connected-component decomposition, exact and CVaR stope selection via `mineplanning-solver`, and stope/level reserve tables. |
| `crates/design` | `mineplanning-design` | yes | `core`, `solver`, `pit`, `stope` | 2D wavefront offset and Clipper-style integer plan boolean kernel, 2D and 3D graded Dubins path solver, underground declines/crosscuts/ore drives with stope standoff, parametric pit bench/berm/ramp projection, pinned strings and replayable `DesignRecipe`, dump repose-cone projection, `wireframes` closed surface construction, and shell-versus-design reconciliation. |
| `crates/slope` | `mineplanning-slope` | yes | `core`, `design` | Vertical section cutting normal to designed wall sectors, method-of-slices general limit equilibrium (Morgenstern-Price, Spencer, Bishop simplified, Janbu simplified), circular and non-circular slip search, Mohr-Coulomb, generalized Hoek-Brown, and bedding-anisotropic strength models, tension cracks, and Gaussian-copula Monte Carlo probability of failure. |
| `crates/py` | `mineplanning-py` | no | all above | `pyo3` (`abi3-py311`) bindings, NumPy array conversion, JSON and pickle serialization glue, and exception mapping. |

External Rust dependencies are restricted to:
- `rayon` for data-parallel loops with thread-count-independent reductions.
- `thiserror` for error traits in `mineplanning-core`.
- `serde` and `serde_json` (with `float_roundtrip`) for deterministic JSON serialization of configs, recipes, and results.
- `wireframes-core`, `wireframes-ops`, `wireframes-boolean`, `wireframes-query`, `wireframes-build` for 3D triangulated surface and solid operations in `stope`, `design`, and `slope`.
- `pyo3` (`abi3-py311`) and `numpy` in `crates/py` only.
- `proptest` and `criterion` as `dev-dependencies`.

No C or C++ build dependencies (`cc`, `cmake`, `highs-sys`, `lapack-src`) are permitted anywhere in the dependency tree.

## 3. Data Model and Array Conventions

### 3.1 Regular Block Grid (`BlockGrid`)

A 3D regular block model is defined by its origin, block dimensions, and counts along the three axes:
- `origin: [f64; 3]` $= (x_0, y_0, z_0)$, the **centroid of block $(0, 0, 0)$** in metres.
- `block_size: [f64; 3]` $= (\Delta x, \Delta y, \Delta z) > 0$ in metres.
- `dims: [usize; 3]` $= (n_x, n_y, n_z)$ with total blocks $N = n_x n_y n_z$.

The centroid of block $(i_x, i_y, i_z)$ for $0 \le i_x < n_x$, $0 \le i_y < n_y$, $0 \le i_z < n_z$ is:
$$\mathbf{c}(i_x, i_y, i_z) = (x_0 + i_x \Delta x,\; y_0 + i_y \Delta y,\; z_0 + i_z \Delta z)$$

**Linear indexing (C-contiguous, $z$-slowest or $x$-fastest option explicit)**:
To match standard 3D NumPy array flattening `(nz, ny, nx)` or `(nx, ny, nz)` without silent transpositions, `BlockGrid` accepts either a 1D array of length $N = n_x n_y n_z$ in canonical `(ix, iy, iz)` C-order where:
$$\text{idx}(i_x, i_y, i_z) = (i_z \cdot n_y + i_y) \cdot n_x + i_x$$
or a 3D NumPy array of shape `(nz, ny, nx)` (where `arr[iz, iy, ix]` sits at memory offset `(iz * ny + iy) * nx + ix`). Here $i_z = 0$ is the lowest elevation bench and $i_z = n_z - 1$ is the highest elevation bench. Bench elevation is $z(i_z) = z_0 + i_z \Delta z$.

### 3.2 Array Types and Null/Air Masking

| Quantity | NumPy dtype | Rust type | Shape | Rules |
| --- | --- | --- | --- | --- |
| Coordinates / vertices | `float64` | `f64` | `(n, 3)` | Finite; `NaN` or `±Inf` rejected at boundary. |
| Density ($\rho_i$) | `float64` | `f64` | `(N,)` or `(nz, ny, nx)` | Tonnes per cubic metre ($\text{t/m}^3$); $\rho_i = 0$ denotes air/mined-out above topography; $\rho_i < 0$ is an `InvalidInput` error. |
| Grades ($g_{i,a}$) | `float64` | `f64` | `(N,)` or `(S, N)` | Finite and $\ge 0$ for every block with $\rho_i > 0$. |
| Geotechnical / structural domain ($\delta_i$) | `uint32` | `u32` | `(N,)` | Every domain present on a mined block must exist in `SlopeSectorTable` / `DomainStrength`. |
| Precedence arcs | `uint32` | `u32` | `(E, 2)` | Each row `[from_block, to_predecessor]` means block `from_block` cannot be mined before `to_predecessor` above it. |
| Boolean pit/shell mask | `bool_` | `bool` / `u8` | `(N,)` | `True` if block $i$ is inside the pit or shell. |
| Phase / pushback index | `int32` | `i32` | `(N,)` | `0..K-1` for assigned phase; `-1` for blocks outside all phases. |
| Block inclusion fraction ($f_i$) | `float64` | `f64` | `(N,)` | $f_i \in [0, 1]$, fraction of block $i$ inside a designed pit or stope solid. |

### 3.3 Angular and Coordinate Conventions

1. **Grid coordinates**: right-handed Cartesian $(x = \text{East}, y = \text{North}, z = \text{Elevation})$ in metres.
2. **Wall azimuth ($\theta$)**: direction of the **horizontal outward wall normal** (pointing away from the pit excavation into the wall rock), measured in degrees clockwise from grid north ($+y$): $0^\circ = +y$, $90^\circ = +x$, $180^\circ = -y$, $270^\circ = -x$, normalized to $[0^\circ, 360^\circ)$ via `(theta.rem_euclid(360.0))`. A precedence offset vector $(\Delta x, \Delta y, \Delta z)$ from block $i$ to predecessor $j$ above it points into the wall at azimuth $\theta = \operatorname{atan2}(\Delta x, \Delta y) \bmod 360^\circ$, which equals the outward normal azimuth of the wall face that block $i$ and predecessor $j$ define.
3. **Internal planar headings ($\psi$)**: Dubins path algebra uses standard counter-clockwise radians from $+x$, converted at the boundary via $\psi = (90^\circ - \theta) \cdot \pi / 180^\circ$.
4. **Polygon orientation**: closed plan rings (`BenchString`) wind counter-clockwise (positive signed area by the shoelace formula with the closing edge always included). Left of a directed edge is the interior of a pit ring; right is the outward wall direction.
5. **3D solid meshes (`wireframes.Mesh`)**: triangle vertices wind counter-clockwise seen from outside; signed volume is positive.

### 3.4 On-the-Fly Economic Block Value (No Stored EBV Columns)

Following the blueprint contract, `mineplanning` never takes or persists a static economic block value (EBV) column as the primary input to pit or stope solvers. Instead, `EconomicModel` computes net undiscounted block value per destination $d \in \mathcal{D}$ on the fly from block volume $V_i = \Delta x \Delta y \Delta z$, density $\rho_i$, rock mass $m_i = \rho_i V_i$, grade attributes $a_{i,s}$, and revenue factor $\lambda > 0$:
$$f_d(a_{i,s}; \lambda) = \lambda R_d(a_{i,s}) - C_d(a_{i,s}), \qquad w_{i,s}(\lambda) = \max_{d \in \mathcal{D}} f_d(a_{i,s}; \lambda)$$
Ties between destinations break deterministically toward the lowest-cost destination (`waste` before `leach`, `leach` before `mill`). Users may call `economic_model.evaluate(grid, ...)` to inspect or export a `BlockValuation` view, and a raw `pseudoflow_max_closure(graph, weights)` function is exposed in `mineplanning` for low-level testing and benchmark comparison (such as MineLib pre-valued `.upit` instances).

### 3.5 Tabular Outputs (`ReserveTable`)

All reserve, rejection, and reconciliation tables share a Rust `Table` representation (typed column vectors of `i64`, `f64`, `bool`, or `String`) exposed to Python with:
- `.column_names -> tuple[str, ...]`
- `.to_dict() -> dict[str, np.ndarray]`
- `.to_polars() -> polars.DataFrame` (lazy import)
- `.to_pandas() -> pandas.DataFrame` (lazy import)
- `.to_pyarrow() -> pyarrow.Table` (lazy import)
- `.to_json() -> str` and `from_json(s: str)`

## 4. Handoff to `minescheduling`

`mineplanning` and `minescheduling` interact at two levels:

### 4.1 Rust-Level Crate Sharing (`mineplanning-core` and `mineplanning-solver`)

`minescheduling` depends directly on `mineplanning-core` and `mineplanning-solver` in its `Cargo.toml`:

1. **`mineplanning_solver::PrecedenceGraph`**: compressed sparse row (CSR) forward and backward adjacency lists over `u32` node IDs, validated acyclic by Tarjan's strongly connected components algorithm in $O(V + E)$ time. `minescheduling` uses `PrecedenceGraph` for open-pit block precedence, bench-phase panel precedence, and time-expanded Bienstock-Zuckerberg closure graphs.
2. **`mineplanning_solver::pseudoflow`**: Hochbaum's pseudoflow maximum-closure solver (`solve_max_closure`, `PseudoflowWorkspace`, warm-start forest state). `minescheduling` calls this directly as the pricing subproblem oracle inside Bienstock-Zuckerberg (BZ) LP decomposition for strategic open-pit, underground, and two-stage stochastic scheduling.
3. **`mineplanning_solver::simplex`**: pure-Rust revised dual simplex solver (`SimplexSolver`, `LpModel`, `LpSolution`, warm-started basis factors). `minescheduling` uses `SimplexSolver` for the BZ master problem, for the optional successive-LP stockpile mixing pass, and for LP relaxations inside window repair.
4. **`mineplanning_solver::bnb`**: pure-Rust branch-and-bound MIP solver (`BranchAndBoundSolver`, `MipModel`, `MipSolution`, `MipSettings`, `MipReport`). `minescheduling` uses `BranchAndBoundSolver` for 2-period local-search window MIP subproblems, underground completion-binary repair, and small exact-threshold schedule solves.
5. **`mineplanning_core::economics`**: `EconomicModel` and `Destination` definitions so per-scenario recourse valuation in stochastic scheduling matches pit and stope evaluation identically.

### 4.2 Python-Level Data Handoff

In Python, `mineplanning` and `minescheduling` have no import dependency on each other; they exchange plain NumPy arrays and JSON-serializable tables:

| Planning Output (`mineplanning`) | Array / Object Form | Consumed by (`minescheduling`) |
| --- | --- | --- |
| Precedence arcs | `PrecedenceGraph.arcs` as `(E, 2)` `uint32` NumPy array | Open-pit DBS and stochastic scheduler |
| Ultimate pit & nested shells | `PitResult.mask` `(N,)` `bool_`, `NestedShellsResult.shell_of_block` `(N,)` `int32` | Target block filtering and benchmark shell schedules |
| Pushback phases & bench-phase panels | `PushbackResult.phase_of_block` `(N,)` `int32`, `DesignedPit.panels` table (`phase`, `bench`, `tonnes`, `ore_tonnes`, `grades`, `value`) | Phase-bench panel strategic scheduling |
| Designed block fractions | `DesignedPit.block_fractions` `(N,)` `float64` ($f_b \in [0, 1]$) | Schedule-driven phase re-scheduling on the designed set $B_D$ |
| Selected underground stopes | `StopeSelectResult.selected_shapes` table (`stope_id`, `level`, `u_start`, `u_end`, `tonnes`, `metal`, `value`, `primary`, `cure_lag_days`) and `inclusion_matrix` CSR arrays | Underground activity and strategic period scheduling |
| Development layout segments | `DevelopmentLayout.segments` table (`segment_id`, `kind`, `level`, `from_node`, `to_node`, `length_m`, `target_stope_id`) and `precedence_arcs` `(E_ug, 2)` `uint32` | Underground decline-to-access-to-drive-to-stope precedence network |

## 5. Error Types and Validation Status

### 5.1 Rust Error Hierarchy (`mineplanning_core::MineplanningError`)

Every fallible Rust function returns `Result<T, MineplanningError>`:

```rust
#[derive(Debug, thiserror::Error)]
pub enum MineplanningError {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("precedence cycle detected involving {count} nodes (sample cycle: {cycle:?})")]
    PrecedenceCycle { count: usize, cycle: Vec<u32> },

    #[error("solver error ({solver}): {message}")]
    SolverError { solver: &'static str, message: String },

    #[error("memory budget exceeded: required {required_bytes} bytes, budget is {budget_bytes} bytes ({hint})")]
    MemoryLimitExceeded {
        required_bytes: u64,
        budget_bytes: u64,
        hint: String,
    },
}
```

### 5.2 Python Exception Hierarchy (`mineplanning.errors`)

Mapped in `crates/py` and exported at the top level of `mineplanning`:
- `mp.MineplanningError(Exception)`: base exception for all library errors.
- `mp.InvalidInput(mp.MineplanningError)`: raised on non-finite floats, mismatched array shapes, negative densities, invalid slope-sector tables (for example $\beta$ mismatch $> 0.05^\circ$ or varying bench height $H$ inside one domain), missing pillar widths, missing dilution skins, or precedence cycles (`PrecedenceCycle` maps to `InvalidInput` with the cycle trace in the message).
- `mp.SolverError(mp.MineplanningError)`: raised on LP/MIP infeasibility, unboundedness, non-convergence of ramp retracing after 5 passes, or exceeded memory budget.

### 5.3 Advisory Validation Accumulator (`ValidationReport`)

Geometric and geotechnical design checks (M7 pit design validator, M8 slope stability check, and realisation reproduction warnings) accumulate all findings into an immutable `ValidationReport` with three severities (`"error"`, `"warning"`, `"info"`). Input validation never stops at the first bad row: a slope table with five invalid parameters returns all five error findings in a single call.

## 6. Determinism and Thread-Count Independence

Results must be bit-identical across Rayon thread counts (`RAYON_NUM_THREADS=1, 2, 4, 8, ...`) and across runs on the same platform:

1. **Parallel maps**: indexed parallel iterators collect into pre-allocated vectors in input index order (`par_iter().enumerate()` or `collect::<Vec<_>>()`).
2. **Parallel floating-point reductions**: never use non-associative parallel `sum()` across dynamic work-stealing splits. All parallel reductions partition the domain into fixed-size chunks of $4096$ elements (independent of thread count), accumulate each chunk using Neumaier compensated summation:
   ```rust
   pub struct NeumaierSum { sum: f64, c: f64 }
   impl NeumaierSum {
       pub fn add(&mut self, x: f64) {
           let t = self.sum + x;
           if self.sum.abs() >= x.abs() {
               self.c += (self.sum - t) + x;
           } else {
               self.c += (x - t) + self.sum;
           }
           self.sum = t;
       }
       pub fn total(self) -> f64 { self.sum + self.c }
   }
   ```
   and reduce the chunk totals sequentially in ascending chunk index order.
3. **Dual-racing pseudoflow**: Thread 1 (highest-label FIFO) and Thread 2 (lowest-label FIFO) both compute the exact minimal maximum closure ($x_i^* = 1 \iff e(\text{root}(i)) > \varepsilon$). Because the minimal maximum closure is mathematically unique, both threads produce the exact same `Vec<bool>` pit mask; only `SolveRecord.variant_used` and `solve_time_s` reflect the race winner, and a simultaneous finish breaks ties in favor of `LowestLabel`.
4. **Branch-and-bound and clique cover**: candidate ordering, clique construction, variable branching ties, and node queue ties break deterministically by lowest index (`u32`). Parallel component solves in M4 sort component results by component ID before merging.
5. **Seeded RNG streams**: Monte Carlo slope checks (M8) and synthetic dataset generators use an in-house `SplitMix64` key expander feeding `Xoshiro256PlusPlus` (`crates/core/src/rng.rs`), deriving an independent deterministic stream per index `(seed, section_id, trial_id)` without shared mutable RNG state.

## 7. Memory Sizing

`mineplanning` imposes no hardcoded RAM caps on precedence graphs, pseudoflow forests, stope candidate pools, or LP matrices:

1. **System RAM discovery**: `MemoryBudget::available_bytes()` reads `MemAvailable` from `/proc/meminfo` on Linux (falling back to total physical memory or unlimited if unavailable on non-Linux hosts) and sets the default working budget to $70\%$ of available RAM. Every high-memory entry point accepts an optional `memory_budget_bytes: Option<u64>` keyword argument to override the automatic budget.
2. **Pre-allocation checks**: before allocating large structures (such as the CSR precedence graph of estimated size $8 N + 4 E$ bytes, or the stope conflict graph, or the $M \times S$ stochastic evaluation buffer), the builder estimates the byte footprint and compares it against the active budget. If the estimate exceeds the budget, it returns `MineplanningError::MemoryLimitExceeded` with a clear message and sizing hint instead of triggering an OS out-of-memory abort.
3. **Block-major streaming for realisations**: stochastic stope evaluation (M4) and risk-aware pit evaluation stream realisations in block-major chunks of size $n_{\text{chunk}}$ blocks (sized to fit inside L3 cache, default $4096$ blocks $\times S$ scenarios), accumulating per-shape or per-partition values in one pass without holding an $N \times S \times n_{\text{attr}}$ array in RAM.
