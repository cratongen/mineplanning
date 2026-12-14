# 00: Architecture, Crate Graph, Data Model, and Handoff Contract

## 1. Purpose and Scope

`mineplanning` (`import mineplanning as mp`) is a pure-Rust, Python-exposed library for open-pit and underground mine planning. Open-pit and underground workflows are interleaved across the roadmap with equal commitment.

`mineplanning` has zero runtime or build dependency on `boitata`. `numpy` is the only required Python dependency.

Callers pass any `block_model` protocol object (an object whose `__minetypes__()` dict has `"kind": "block_model"`) or NumPy arrays. A `"kind": "grid"` object plus column arrays is the same input. Objects from `boitata` and `orebodies` qualify when they implement the protocol. Results are objects this library produces, with protocol kinds `table`, `mesh`, and `polylines`.

Mesh booleans, clipping, and block fractions are top-level functions (`wireframes` or `mineplanning`). The library exports spatial extraction geometries, precedence graphs, bench-phase panels, stope solids, development layouts, and `table` reserve reports to `minescheduling`.

Five owner decisions from 2026-11-19 shape this architecture. Decision 3 was replaced on 2026-11-22:

1. **In-house pure-Rust LP/MIP solver**: all linear and mixed-integer solvers are implemented in pure Rust inside this workspace. No HiGHS, COIN-OR, GLPK, or other C/C++ solver is linked. Wheel builds require only the Rust toolchain and `maturin`.
2. **Shared solver crates in `mineplanning`**: the shared optimization engines (`PrecedenceGraph`, Hochbaum pseudoflow maximum-closure solver, revised dual simplex LP solver, and branch-and-bound MIP solver) live in `crates/core` (`mineplanning-core`) and `crates/solver` (`mineplanning-solver`). Both crates are published to crates.io and reused by `minescheduling` at the Rust level only. Neither Python wheel (`mineplanning` or `minescheduling`) imports the other.
3. **Protocol handoff (2026-11-22)**: functions accept any `block_model` protocol object (`__minetypes__` protocol version 1) or NumPy arrays and return protocol kinds `table`, `mesh`, and `polylines`. The grid rule fixed in `REVIEW.md` C1 is a protocol rule: `origin` is the minimum corner of cell `(0, 0, 0)`, 1D linear indexing runs $x$ fastest, and 3D array views have shape `(nz, ny, nx)`. The `pyo3` layer reads the arrays with `PyReadonlyArray`. Operations are top-level functions in `mineplanning`.
4. **Stope optimizer formulation**: candidate stope shapes are generated per section by dynamic programming over a 3D stope coordinate framework, and a non-overlapping, pillar-respecting set is selected over the clique-strengthened conflict graph by the in-house branch-and-bound solver with a proven dual bound and reported optimality gap.
5. **Full parametric pit and ramp design**: pit design expands a shell or phase bench by bench into toes, crests, berms, and a spiral or switchback haul ramp of given width and inside-edge gradient, builds a closed triangulated pit surface (protocol kind `mesh`) through `wireframes`, and records pinned strings and replayable design recipes for editing, regeneration, and shell-versus-design reconciliation. Road engineering details (super-elevation, drainage ditches, safety bunds, curve widening) are excluded.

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

| Crate | Package Name | Published | Dependencies (workspace + family) | Responsibility |
| --- | --- | --- | --- | --- |
| `crates/core` | `mineplanning-core` | yes | none in the family | Protocol readers for `grid` and `block_model` (own views over the caller's arrays), `EconomicModel`, `Destination`, `CutoffPolicy`, `SlopeSectorTable`, owned `table` reserve builders, `ValidationReport`, `MemoryBudget`, `SplitMix64` / `Xoshiro256PlusPlus` RNG, and `MineplanningError`. |
| `crates/solver` | `mineplanning-solver` | yes | `core` | `PrecedenceGraph` (CSR adjacency + Tarjan SCC cycle check), Hochbaum pseudoflow maximum-closure solver (highest-label, lowest-label, dual-thread race, warm-start forest transfer), pure-Rust revised dual simplex LP solver (`SimplexSolver`), and pure-Rust branch-and-bound MIP solver (`BranchAndBoundSolver`). |
| `crates/pit` | `mineplanning-pit` | yes | `core`, `solver` | Bench-by-bench transitively reduced slope-cone precedence builder, ultimate pit wrapper, warm-started nested shells over revenue factors, pushback/phase partitioning with morphological opening, shrinking deferral, optional per-bench minimum-width MIP, and pit reserve tables (protocol kind `table`). |
| `crates/stope` | `mineplanning-stope` | yes | `core`, `solver` | Model-derived and planar coordinate frameworks, true thickness and dilution skin evaluation, section dynamic programming candidate generator, multi-reason rejection taxonomy, rib/sill/crown pillar conflict graph, greedy maximal-clique cover, connected-component decomposition, exact and CVaR stope selection via `mineplanning-solver`, and stope/level reserve tables (protocol kind `table`). |
| `crates/design` | `mineplanning-design` | yes | `core`, `solver`, `pit`, `stope` | 2D wavefront offset and Clipper-style integer plan boolean kernel, 2D and 3D graded Dubins path solver, underground declines/crosscuts/ore drives with stope standoff, parametric pit bench/berm/ramp projection, pinned strings and replayable `DesignRecipe`, dump repose-cone projection, `wireframes` closed `mesh` surface construction, and shell-versus-design reconciliation. |
| `crates/slope` | `mineplanning-slope` | yes | `core`, `design` | Vertical section cutting normal to designed wall sectors, method-of-slices general limit equilibrium (Morgenstern-Price, Spencer, Bishop simplified, Janbu simplified), circular and non-circular slip search, Mohr-Coulomb, generalized Hoek-Brown, and bedding-anisotropic strength models, tension cracks, and Gaussian-copula Monte Carlo probability of failure. |
| `crates/bench` | `mineplanning-bench` | no | `core`, `solver`, `pit`, `stope`, `design`, `slope` | Seeded synthetic workloads, each checked once, and the `criterion` scale benches behind `mise run bench`. |
| `crates/py` | `mineplanning-py` | no | all above | `pyo3` (`abi3-py311`) bindings, `PyReadonlyArray` extraction of protocol objects and NumPy arrays, construction of `table` / `mesh` / `polylines` results, JSON and pickle serialization glue, and exception mapping. |

External Rust dependencies are restricted to:
- `rayon` for data-parallel loops with thread-count-independent reductions.
- `thiserror` for error traits in `mineplanning-core`.
- `serde` and `serde_json` (with `float_roundtrip`) for deterministic JSON serialization of configs, recipes, and results.
- `wireframes-core`, `wireframes-ops`, `wireframes-boolean`, `wireframes-query`, `wireframes-build` for 3D triangulated surface and solid operations in `stope`, `design`, and `slope`.
- `pyo3` (`abi3-py311`) and `numpy` in `crates/py` only.
- `proptest` and `criterion` as `dev-dependencies`.

No C or C++ build dependencies (`cc`, `cmake`, `highs-sys`, `lapack-src`) are permitted anywhere in the dependency tree.

### 2.2 Design Targets and Scope of the In-House Solver Stack

Per the owner's 2026-11-19 decision, all optimization solvers in `mineplanning-solver` are pure Rust with no C or C++ dependencies. Every size figure below is a design target. `mise run bench` (`crates/bench`) measured one instance inside the pseudoflow target and one stope selection instance on 2026-12-14; the `README.md` performance table gives the machine, the load, and the round ranges. The other figures are not measured:

1. **Hochbaum pseudoflow maximum closure (`pseudoflow.rs`)**:
   - **Full-scale design target (not measured)**: maximum closure is a specialized network flow problem on the precedence DAG. With dual CSR adjacency and intrusive doubly-linked tree lists ($O(1)$ tree cut and path reversal), the design targets $10^5$ to $5 \times 10^6$ blocks and $10^6$ to $8 \times 10^7$ arcs (not measured) for ultimate pit (M3), warm-started nested shells (M3), and time-expanded Bienstock-Zuckerberg pricing subproblems in `minescheduling`.
   - **Measured (2026-12-14)**: on a seeded $200 \times 200 \times 25$ model ($10^6$ blocks, $8.58 \times 10^6$ arcs), the ultimate pit solve took a median of 0.76 s and 48 warm-started nested shells 16.0 s. The upper end of the target ($5 \times 10^6$ blocks, $8 \times 10^7$ arcs) is not measured.
2. **Revised dual simplex (`simplex.rs`) and branch-and-bound (`bnb.rs`) on stope conflict graphs (M4) and per-bench minimum-width MIPs (M5)**:
   - **Small-to-medium MIP design target ($M \le 5\,000$ binaries per connected component, not measured)**: in M4, exact 1D interval maximal cliques turn single-level `"pillar"` conflicts into a totally unimodular consecutive-ones matrix (solving at the root LP with zero branching), and connected-component decomposition splits multi-level orebodies into independent subproblems (target size: a few hundred to a few thousand candidates per component, not measured). Measured (2026-12-14): section-DP generation, the pillar conflict graph, and the exact selection MIP on 20 levels by 50 sections (3,720 candidates, 263,624 conflicts) took a median of 9.9 s together; the MIP time alone is not measured. M5's optional per-bench minimum-width MIP operates on one bench increment $I_z$ at a time (design target $200$ to $3\,000$ blocks per bench, not measured), and `minescheduling`'s exact-threshold and 2-period window repair MIPs are capped at $2\,000$ block-periods.
   - **Problem classes outside the in-house MIP design target (thresholds not measured)**:
     - **Monolithic 3D multi-period block-level MIPs** (design threshold $N \cdot T > 10^4$ binaries, not measured) without Bienstock-Zuckerberg decomposition: an in-house simplex and branch-and-bound solver lacks the presolve, parallel cut generators, symmetry breaking, and RINS/diving heuristics of commercial solvers (Gurobi, CPLEX) or HiGHS. `minescheduling` uses Bienstock-Zuckerberg decomposition (pseudoflow pricing plus compact master LP of $m \ll N \cdot T$ cells) with TopoSort rounding and small 2-period window MIPs.
     - **Large coupled CVaR stope selection instances** (`select_stopes_cvar` in M4; design threshold $M > 5\,000$ candidates, $S \ge 100$ realisations, or $M \cdot S > 2 \times 10^5$, not measured): the $S$ global scenario shortfall rows $u_s + \sum_{m=1}^M v_{m,s} z_m - \eta \ge 0$ couple all connected components into a single dense LP basis of $K + S$ rows where every binary $z_m$ has $S$ non-zeros. In 0.1.0, `select_stopes_cvar` solves this single coupled MIP (exact portfolio CVaR) and honours `mip.time_limit_s`; Benders or L-shaped scenario cuts for large instances are deferred past 0.1.0.
     - **Full-pit 3D minimum-width MIP**: `width_method="mip"` in M5 is solved bench by bench ($2\text{D}$ slice $I_z$) inside the shrinking deferral loop, never as a coupled 3D MIP across all $N$ blocks simultaneously. For large benches (design threshold $|I_z| > 5\,000$ blocks, not measured), `width_method="morphology"` (exact $O(|I_z| \cdot |\mathcal{D}|)$ binary erosion and dilation) is the default.

## 3. Data Model and Array Conventions (protocol)

Every accepted object implements `__minetypes__(self) -> dict`. The dict carries `"protocol": 1` and `"kind"`. `mineplanning` accepts kind `block_model`, then kind `grid` paired with NumPy columns, then raw arrays. It returns kinds `table`, `mesh`, and `polylines`. A higher protocol number raises `InvalidInput`. Producers return stored C-contiguous NumPy arrays as read-only views (`float64`/`float32` with `NaN` for missing values, `int32`/`int64` with `-1` for missing or air category codes, `uint32`/`uint64` for indices and offsets, and `bool_` for masks).

Kind-specific keys used here:

| Kind | Keys |
| --- | --- |
| `grid` | `origin`, `size`, `count`, `rotation` |
| `block_model` | the `grid` keys, plus `layout` of `regular`, `masked` (`index`), or `subblocked` (`parent`, `offset`, `scale`), and `columns` |
| `mesh` | `coords` `(V, 3)` `float64`, `triangles` `(F, 3)` `uint32` |
| `polylines` | `coords`, `part_offsets`, `feature_offsets`, `closed` |
| `table` | `columns` (1D arrays), `units`, `categories` |

Shared keys on every dict: `columns`, `units`, `categories`, `crs`, `length_unit`. Tables also implement `__arrow_c_stream__`. Open-pit precedence, ultimate pit, nested shells, and pushbacks (M1, M3, M5) accept `layout` of `regular` or `masked`. A `subblocked` model raises `InvalidInput` there; the caller regularizes to SMU support first. The design planned for stope reserves (M4) and pit-design reconciliation (M7) to accept `subblocked` models directly; in 0.1.0, `read_model` rejects `subblocked` across all entry points, so callers regularize sub-blocked models first.

### 3.1 Canonical Block Grid (protocol rule)

The grid rule below is the C1 fix, now a protocol rule:
- **`origin: (x0, y0, z0)` is the minimum corner of cell `(0, 0, 0)`** in world coordinates (the pivot point about which `rotation = (azimuth, dip, rake)` is applied).
- **`size: (dx, dy, dz)`** $= (\Delta x, \Delta y, \Delta z) > 0$ in metres (or declared `length_unit`).
- **`count: (nx, ny, nz)`** $= (n_x, n_y, n_z)$ with total parent cells $N = n_x n_y n_z$.
- **Centroid of cell `(ix, iy, iz)`** for $0 \le i_x < n_x$, $0 \le i_y < n_y$, $0 \le i_z < n_z$:
  $$\mathbf{c}(i_x, i_y, i_z) = \mathbf{o} + \mathbf{F}^{\mathsf{T}} \begin{bmatrix} (i_x + 0.5)\Delta x \\ (i_y + 0.5)\Delta y \\ (i_z + 0.5)\Delta z \end{bmatrix}$$
  For unrotated grids ($\mathbf{F} = \mathbf{I}_3$), $\mathbf{c}(i_x, i_y, i_z) = (x_0 + (i_x + 0.5)\Delta x,\; y_0 + (i_y + 0.5)\Delta y,\; z_0 + (i_z + 0.5)\Delta z)$, and the first centroid is `first_centroid = (x0 + 0.5 * dx, y0 + 0.5 * dy, z0 + 0.5 * dz)`. A caller who stored the first centroid sets `origin = first_centroid - F^T (0.5 * size)`.
- **1D linear cell index runs $x$ fastest, then $y$, then $z$ slowest**:
  $$p(i_x, i_y, i_z) = i_x + n_x (i_y + n_y i_z) = (i_z \cdot n_y + i_y) \cdot n_x + i_x, \qquad 0 \le p < N = n_x n_y n_z$$
  Inverting $p$:
  $$i_x = p \bmod n_x, \qquad i_y = (p \div n_x) \bmod n_y, \qquad i_z = p \div (n_x n_y)$$
- **3D C-contiguous NumPy view shape is `(nz, ny, nx)`**:
  Because a C-contiguous 3D NumPy array of shape `(nz, ny, nx)` places element `arr[iz, iy, ix]` at linear offset `(iz * ny + iy) * nx + ix`, a 1D attribute column of length $N = n_x n_y n_z$ in $x$-fastest order reshapes to `(nz, ny, nx)` and back to `(N,)` in $O(1)$ time at zero copy. Any 3D array passed with shape other than `(nz, ny, nx)` is rejected with `InvalidInput`.
  Here $i_z = 0$ is the lowest elevation bench (spanning $[z_0, z_0 + \Delta z]$ with mid-bench centroid elevation $z_c(0) = z_0 + 0.5\Delta z$) and $i_z = n_z - 1$ is the highest elevation bench.

### 3.2 Protocol Inputs, Array Inputs, and Missing-Value Rules

Every entry point reads `density`, grade columns, and `domain` from the protocol `columns` dict and checks `crs` and `length_unit`. The same entry point accepts a `grid` protocol object (`origin`, `size`, `count`, `rotation`) paired with raw 1D `(N,)` or 3D `(nz, ny, nx)` NumPy columns. The `pyo3` layer builds its own views with `PyReadonlyArray`. It does not mutate the caller's arrays.

| Quantity | Protocol kind / NumPy dtype | Rust view | Shape | Rules |
| --- | --- | --- | --- | --- |
| Block model / grid | kind `block_model` or `grid`, or NumPy arrays | owned view over the protocol arrays | $N$ rows; 3D view `(nz, ny, nx)` | `origin` at minimum corner of cell `(0, 0, 0)`, $x$ fastest. Checks `crs` and `length_unit` compatibility across inputs. |
| Triangle meshes | kind `mesh` | owned `coords` / `triangles` view | `coords: (V, 3) float64`, `triangles: (F, 3) uint32` | Closed pit shells, designed pit surfaces, stope solids, and extruded tunnels are returned and accepted as kind `mesh`. |
| 3D strings / rings | kind `polylines` | owned `coords` / offset view | `coords: (V, 3) float64`, `part_offsets: (P+1,) uint32` | Bench toes, crests, ramp edges, and decline/drive centrelines are returned and accepted as kind `polylines`. |
| Reserve & report tables | kind `table` | owned column views | $R$ rows | All reserve, rejection, panel, and reconciliation tables are returned as kind `table` (`.to_polars()`, `.to_pandas()`, `.to_pyarrow()`, `__arrow_c_stream__`). |
| Density ($\rho_i$) | `float64` column or `NDArray[np.float64]` | `f64` | `(N,)` or `(nz, ny, nx)` | Tonnes per cubic metre ($\text{t/m}^3$); $\rho_i = 0$ or `NaN` denotes air/mined-out above topography; $\rho_i < 0$ or `±Inf` is an `InvalidInput` error. |
| Grades ($g_{i,a}$) | `float64` column or `NDArray[np.float64]` | `f64` | `(N,)`, `(nz, ny, nx)`, or `(N, S)` | Finite and $\ge 0$ for every rock block with $\rho_i > 0$. `NaN` on an air block ($\rho_i = 0$ or `NaN`) is ignored; `NaN` or $< 0$ on a rock block with $\rho_i > 0$ raises `InvalidInput`. |
| Geotechnical / structural domain ($\delta_i$) | `int32` column (`-1` = missing/air) or `uint32` array | `i32` / `u32` | `(N,)` or `(nz, ny, nx)` | The protocol missing-value rule stores continuous missing values as `NaN` and category codes as `int32` with `-1` for missing or air, with no separate mask array. Raw `uint32` arrays are also accepted. Every domain present on a rock block ($\rho_i > 0$) must exist in `SlopeSectorTable` / `DomainStrength`; `-1` on a rock block raises `InvalidInput`. |
| Precedence arcs | `NDArray[np.uint32]` | `u32` | `(E, 2)` | Each row `[from_block, to_predecessor]` means block `from_block` cannot be mined before `to_predecessor` above it. |
| Boolean pit/shell mask | `NDArray[np.bool_]` | `bool` / `u8` | `(N,)` | `True` if block $i$ is inside the pit or shell. |
| Phase / pushback index | `NDArray[np.int32]` | `i32` | `(N,)` | `0..K-1` for assigned phase; `-1` for blocks outside all phases. |
| Block inclusion fraction ($f_i$) | `NDArray[np.float64]` | `f64` | `(N,)` | $f_i \in [0, 1]$, fraction of block $i$ inside a designed pit or stope solid. |

### 3.3 Angular and Coordinate Conventions

1. **Grid coordinates**: right-handed Cartesian $(x = \text{East}, y = \text{North}, z = \text{Elevation})$ in metres.
2. **Wall azimuth ($\theta$)**: direction of the **horizontal outward wall normal** (pointing away from the pit excavation into the wall rock), measured in degrees clockwise from grid north ($+y$): $0^\circ = +y$, $90^\circ = +x$, $180^\circ = -y$, $270^\circ = -x$, normalized to $[0^\circ, 360^\circ)$ via `(theta.rem_euclid(360.0))`. A precedence offset vector $(\Delta x, \Delta y, \Delta z)$ from block $i$ to predecessor $j$ above it points into the wall at azimuth $\theta = \operatorname{atan2}(\Delta x, \Delta y) \bmod 360^\circ$, which equals the outward normal azimuth of the wall face that block $i$ and predecessor $j$ define.
3. **Internal planar headings ($\psi$)**: Dubins path algebra uses standard counter-clockwise radians from $+x$, converted at the boundary via $\psi = (90^\circ - \theta) \cdot \pi / 180^\circ$.
4. **Polygon orientation**: closed plan rings (`BenchString`) wind counter-clockwise (positive signed area by the shoelace formula with the closing edge always included). Left of a directed edge is the interior of a pit ring; right is the outward wall direction.
5. **3D solid meshes (kind `mesh`)**: triangle vertices wind counter-clockwise seen from outside; signed volume is positive. Operations on `mesh` and `polylines` objects are functions in `wireframes` or `mineplanning`.

### 3.4 On-the-Fly Economic Block Value (No Stored EBV Columns)

Following the blueprint contract, `mineplanning` never takes or persists a static economic block value (EBV) column as the primary input to pit or stope solvers. Instead, `evaluate_economics(model, econ, ...)` computes net undiscounted block value per destination $d \in \mathcal{D}$ on the fly from block volume $V_i = \Delta x \Delta y \Delta z$, density $\rho_i$, rock mass $m_i = \rho_i V_i$, grade attributes $a_{i,s}$, and revenue factor $\lambda > 0$:
$$f_d(a_{i,s}; \lambda) = \lambda R_d(a_{i,s}) - C_d(a_{i,s}), \qquad w_{i,s}(\lambda) = \max_{d \in \mathcal{D}} f_d(a_{i,s}; \lambda)$$
Ties between destinations break deterministically toward the lowest-cost destination (`waste` before `leach`, `leach` before `mill`). Users may call `mp.evaluate_economics(model, econ, ...)` (or `econ.evaluate(model, ...)`) to inspect or export a `BlockValuation` view, and a raw `pseudoflow_max_closure(graph, weights)` function is exposed in `mineplanning` for low-level testing and benchmark comparison (such as MineLib pre-valued `.upit` instances).

### 3.5 Tabular Outputs (kind `table`)

All reserve, rejection, panel, and reconciliation tables are returned as objects with `__minetypes__()["kind"] == "table"`. Each one holds 1D C-contiguous read-only NumPy columns (`float64`, `int64`, `int32`, `bool_`, or category `int32` with `-1` for missing and `NaN` for float missing) plus per-column `units: Mapping[str, str]` and exposes:
- `__minetypes__() -> dict` with `"protocol": 1` and `"kind": "table"`
- `.column_names -> tuple[str, ...]`
- `table[name] -> np.ndarray` (1D read-only view of the stored column)
- `.to_dict() -> dict[str, np.ndarray]`
- `.to_polars() -> polars.DataFrame` (lazy import)
- `.to_pandas() -> pandas.DataFrame` (lazy import)
- `.to_pyarrow() -> pyarrow.Table` (lazy import, plus `__arrow_c_stream__` and `__dataframe__`)

## 4. Handoff to `minescheduling`

`mineplanning` and `minescheduling` interact at two levels:

### 4.1 Rust-Level Crate Sharing (`mineplanning-core` and `mineplanning-solver`)

`minescheduling` depends on the Rust crates `mineplanning-core` and `mineplanning-solver`. That dependency is a Rust crate dependency. The two Python packages do not import each other.

1. **`mineplanning_solver::PrecedenceGraph`**: compressed sparse row (CSR) forward and backward adjacency lists over `u32` node IDs, validated acyclic by Tarjan's strongly connected components algorithm in $O(V + E)$ time. `minescheduling` uses `PrecedenceGraph` for open-pit block precedence, bench-phase panel precedence, and time-expanded Bienstock-Zuckerberg closure graphs.
2. **`mineplanning_solver::pseudoflow`**: Hochbaum's pseudoflow maximum-closure solver (`solve_max_closure`, `PseudoflowWorkspace`, warm-start forest state). `minescheduling` calls this directly as the pricing subproblem oracle inside Bienstock-Zuckerberg (BZ) LP decomposition for strategic open-pit, underground, and two-stage stochastic scheduling.
3. **`mineplanning_solver::simplex`**: pure-Rust revised dual simplex solver (`SimplexSolver`, `LpModel`, `LpSolution`, warm-started basis factors). `minescheduling` uses `SimplexSolver` for the BZ master problem, for the optional successive-LP stockpile mixing pass, and for LP relaxations inside window repair.
4. **`mineplanning_solver::bnb`**: pure-Rust branch-and-bound MIP solver (`BranchAndBoundSolver`, `MipModel`, `MipSolution`, `MipSettings`, `MipReport`). `minescheduling` uses `BranchAndBoundSolver` for 2-period local-search window MIP subproblems, underground completion-binary repair, and small exact-threshold schedule solves.
5. **`mineplanning_core::economics`**: `EconomicModel` and `Destination` definitions so per-scenario recourse valuation in stochastic scheduling matches pit and stope evaluation identically.

### 4.2 Python-Level Data Handoff (protocol and NumPy arrays)

In Python, `mineplanning` and `minescheduling` do not import each other. They exchange `__minetypes__` protocol objects and contiguous NumPy arrays.

| Planning Output (`mineplanning`) | Protocol kind / array form | Consumed by (`minescheduling`) |
| --- | --- | --- |
| Block model with pit/phase columns | kind `block_model` or `grid`, with columns `"in_pit"`, `"shell"`, `"phase"`, `"design_fraction"`, or raw `coords`, `tonnes`, and column arrays | `schedule_openpit_dbs`, `schedule_phase_benches`, and stochastic scheduler |
| Precedence arcs | `PrecedenceGraph.arcs` as `(E, 2)` `uint32` NumPy array (`[i, j]` means unit `i` depends on predecessor `j`) | `schedule_openpit_dbs(precedence_arcs=...)` and stochastic scheduler |
| Ultimate pit & nested shells | `PitResult.mask` `(N,)` `bool_`, `NestedShellsResult.shell_of_block` `(N,)` `int32` (`-1` outside all shells) | Target block filtering and benchmark shell schedules |
| Pushback phases & bench-phase panels | `PushbackResult.phase_of_block` `(N,)` `int32` (`-1` outside phases, `0..K-1` inside), `DesignedPit.panels` (kind `table` with `phase`, `bench`, `tonnes`, `ore_tonnes`, grades, `value`) | `schedule_phase_benches(phase_id=...)` and panel strategic scheduling (`generate_schedule_phases` in `minescheduling` also feeds `extraction_time` back into `select_pushbacks`) |
| Designed block fractions | `DesignedPit.block_fractions` `(N,)` `float64` ($f_b \in [0, 1]$) | Schedule-driven phase re-scheduling on the designed set $B_D$ (`design_fraction`) |
| Selected underground stopes & shared faces | `StopeSelectionResult.by_stope` (kind `table` with `stope_id: int32`, `level: int32`, `coords_x/y/z: float64`, `tonnes: float64`, grades, `value: float64`, `backfill_m3: float64`, `cure_lag_days: float64`, `is_primary: bool_`), `StopeSelectionResult.shared_faces` `(F, 2)` `uint32` (touching stope pairs with $d_{mn} = 0$ in `"fill"` mode), `StopeSelectionResult.vertical_arcs` `(E_vert, 2)` `uint32` (adjacent-level stope pairs), and `inclusion_matrix` CSR arrays | `schedule_underground_activities` (`M2`) and `schedule_underground_strategic` (`M4`) |
| Development layout segments & access arcs | `DevelopmentLayout.segments` (kind `table` with `segment_id: int32`, `kind: uint8` (`0=Decline, 1=LevelAccess, 2=OreDrive`), `level: int32`, `length_m: float64`, `cost_per_m: float64`), `DevelopmentLayout.dev_precedence_arcs` `(E_dev, 2)` `uint32` (`[succ_dev, pred_dev]`), `DevelopmentLayout.dev_to_stope_arcs` `(E_acc, 2)` `uint32` (`[stope_idx, dev_idx]`), and `DevelopmentLayout.level_opening_costs` | `schedule_underground_activities` (`dev_precedence_arcs`, `dev_to_stope_arcs`) and `schedule_underground_strategic` (`LevelOpeningSpec`) |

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
