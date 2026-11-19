# `<name>` (working name: `mine-planning`)

> **Working name notice**: `mine-planning` is a temporary repository name. The
> final package name, Rust crate prefix, and Python import alias are not fixed
> yet and appear as `<name>` and `<alias>` throughout this charter. They will be
> chosen in a single naming pass together with the sibling libraries.

`<name>` is a Rust-core, Python-exposed library for open-pit and underground
mine planning. Both mining methods are committed equally from the start and
interleaved across the roadmap.

## Standalone design and sibling interoperability

`<name>` is standalone and has zero dependency on `boitata`:

- **Block models and realisations**: passed in as NumPy arrays (compatible out
  of the box with `boitata` block models and `curupira` simulated realisations).
- **Solids, surfaces, and strings**: read, constructed, sliced, and booleaned
  through the sibling geometry library `drusa` (`Mesh`, `Polylines`,
  `PointSet`).
- **Scheduling handoff**: `<name>` computes spatial extraction geometries,
  precedence graphs, bench-phase panels, designed pit shells, underground stope
  shapes, development centrelines, and reserve tables, and hands them to the
  sibling scheduling library (`mine-scheduling`) for time-phased production
  scheduling.

## Python API style

Published as `<name>` and imported as `import <name> as <alias>`, the Python
API follows `boitata`'s conventions:

- Flat top-level namespace backed by the compiled `<name>._<name>` extension
  and typed with a complete `_<name>.pyi` stub.
- Immutable configuration, geometry, and result containers with `.with_*`
  methods, `to_json` / `from_json` serialization, and `copyreg` pickle support.
- Tabular reserve and reconciliation reports exposing `.column_names` and
  conversions via `.to_polars()`, `.to_pandas()`, and `.to_pyarrow()`.
- Plotting functions in `<alias>.plot` accepting `ax=None` and returning
  `(fig, ax)`, datasets in `<alias>.datasets`, invariant helpers in
  `<alias>.checks`, and typed exceptions rooted at `<Name>Error`
  (`InvalidInput`, `SolverError`).

## Stack

- **Core**: Rust workspace (`crates/core`, `crates/pit`, `crates/stope`,
  `crates/design`, `crates/slope`, `crates/py`), parallelized on CPU with
  `rayon` using deterministic reductions so results never depend on thread
  count.
- **Bindings**: `pyo3` (`abi3-py311`) built with `maturin`.
- **Runtime dependencies**: `numpy` is the sole required Python dependency;
  `matplotlib` is an optional extra (`pip install "<name>[plot]"`).
- **Tooling and testing**: `mise` for task execution and toolchain pinning,
  `uv` for Python environments, `mkdocs` for documentation, `criterion` for
  benchmarks, and `proptest` for property tests.
- **Memory**: no fixed RAM caps; algorithms size working buffers from available
  system RAM.

## Committed scope

### Open pit

1. **Block economic value and cut-off**: on-the-fly multi-destination economic
   block value (mill, leach, dump, waste) from grade, density, recovery, price,
   mining cost, and processing cost functions at any revenue factor, plus
   break-even and marginal cut-off evaluation without persisting static EBV
   columns.
2. **Slope precedence from variable slope angles by sector**: shared
   slope-sector table keyed by geotechnical domain and wall azimuth (outward
   normal, clockwise from grid north) with cosine, linear, or stepped azimuth
   interpolation, conservative domain-contact splitting, and bench-by-bench
   transitive reduction of the precedence cone.
3. **Ultimate pit by maximum closure**: Hochbaum's pseudoflow solver with
   highest-label and lowest-label FIFO buckets, strict minimal-closure
   tie-breaking at a scaled threshold $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$
   to exclude zero-value boundary waste, and DAG cycle validation.
4. **Nested shells by revenue factor**: warm-started pseudoflow tree reuse
   across revenue factors $\lambda$, cutting modified nodes to roots and
   retaining normalized forest flows to produce monotonically nested shells.
5. **Pushback and phase selection with minimum mining width**: phase generation
   from nested shells using spatial clustering and precedence-closed cone
   filling, combined with minimum mining width and minimum pushback floor width
   enforcement.
6. **Parametric pit design**: bottom-up and top-down bench, face, and berm
   projection from an optimized shell or phase using a time-parametrized 2D
   wavefront offset kernel, inside-edge gradient-controlled haul ramps with
   single-lane bottom tapers and flat or graded Dubins switchbacks, string
   cleanup, topography daylight clipping via `drusa`, and dump/stockpile repose
   projection.
7. **Reserves and shell-versus-design reconciliation**: reserve tables by bench,
   phase, and destination (tonnes, ore tonnes, grade, contained metal, net
   value, stripping ratio), plus shell-versus-design variance split into ramp
   tonnage and bench/berm discretization tonnage.
8. **Slope checks**: 2D limit-equilibrium factor of safety on vertical sections
   cut normal to each designed wall sector (Morgenstern-Price half-sine and
   Spencer constant interslice functions, with Bishop simplified and Janbu
   simplified as $\lambda = 0$ by-products), circular and non-circular slip
   search, Mohr-Coulomb, generalized Hoek-Brown, and bedding-anisotropic
   strength models, optional declared tension cracks, and Monte Carlo
   probability of failure.

### Underground

1. **Stope shape optimization**: coordinate frameworks (model-derived vein
   unfolding or declared strike/dip plane), candidate generation via section
   dynamic programming enforcing minimum and maximum true mining thickness and
   wall continuity, footwall/hangingwall/roof/floor dilution skins evaluated at
   block-model grades, full rejection taxonomy, and non-overlapping stope
   selection across rib, sill, and crown pillar conflict graphs.
2. **Development layout**: 3D gradient-constrained Dubins path planning for
   main declines, level accesses (crosscuts), and footwall ore drives from
   portal to stope horizons, enforcing minimum curvature radius, maximum inside
   gradient, and geotechnical standoff from selected stopes, outputting
   `drusa.Polylines` centrelines and extruded tunnel `drusa.Mesh` solids.
3. **Reserves by stope and level**: exact solid-against-block-model fraction
   evaluation (via `drusa`) for selected stopes, separating designed core
   tonnes and metal from dilution skin tonnes and metal, aggregated by stope,
   level, and structural domain, plus development advance metres by heading
   type and level.

## Non-goals

- **Scheduling over time**: multi-period extraction sequencing, discount rates,
  resource levelling, stockpiles, and blending live in the sibling library
  `mine-scheduling`.
- **Geotechnical numerical modelling**: finite-element, finite-difference, or
  distinct-element stress, deformation, and groundwater seepage solvers.
- **Equipment and haulage simulation**: discrete-event truck/shovel dispatch,
  fleet cycle simulation, and shift rosters.
- **3D interactive viewers**: `<name>` renders static plan, section, and 3D
  check plots through `matplotlib` (`<name>[plot]`).

## Roadmap

Open-pit and underground milestones are interleaved. Every milestone ships with
its Rust implementation, `pyo3` binding, `.pyi` stub, NumPy-style docstring,
runnable example, and the acceptance check below.

### M1: Workspace skeleton, economic block value, slope-sector table, and precedence cones (Open pit)

- **Scope**: initialize the Rust workspace (`crates/core`, `crates/pit`,
  `crates/py`), `mise.toml`, `pyproject.toml`, and `python/<name>/`. Implement
  block grid indexing, multi-destination economic block value and cut-off
  functions, the shared `SlopeSectorTable` with cosine/linear/stepped azimuth
  interpolation, and the bench-by-bench transitively reduced slope-cone
  precedence builder.
- **Acceptance check**: on a synthetic multi-domain block model, transitive
  reduction produces the exact same reachability closure as the unreduced dense
  cone while dropping redundant multi-bench arcs, azimuth interpolation wraps
  smoothly across $0^\circ / 360^\circ$ with zero derivative at sector knots under
  cosine mode, and Tarjan's SCC check confirms zero cycles in the precedence
  DAG.

### M2: Underground frameworks, dilution skins, and section-DP stope candidates (Underground)

- **Scope**: implement `crates/stope` coordinate frameworks (model-derived
  normal unfolding and declared planar strike/dip), true-thickness measurement,
  footwall/hangingwall/roof/floor dilution skin offsets, section dynamic
  programming for candidate stope wall pairs under minimum/maximum true width
  and wall-step limits, and the multi-reason rejection table.
- **Acceptance check**: on a $5 \times 6$ synthetic level cross-section grid,
  the section dynamic programme returns the exact same maximum-value stope
  wall sequence as an exhaustive brute-force enumeration of all valid wall
  pairs, every surviving candidate satisfies $W_{\min} \le t_k \le W_{\max}$ in
  true thickness, and $M(\text{designed}) + M(\text{skins}) = M(\text{diluted})$
  holds to floating-point precision.

### M3: Hochbaum pseudoflow ultimate pit and warm-started nested shells (Open pit)

- **Scope**: implement Hochbaum's pseudoflow maximum-closure solver (highest-
  and lowest-label FIFO buckets and dual-thread race) with strict
  minimal-closure tie-breaking at $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$,
  and warm-started nested shell generation across increasing or decreasing
  revenue factor sequences.
- **Acceptance check**: on 60 seeded 2D sections and a $4 \times 4 \times 3$ 3D
  block model, both pseudoflow label rules match the brute-force minimal
  maximum closure and an independent max-flow solution identically, zero-value
  perimeter waste blocks are excluded, no block in any pit violates slope
  precedence, and warm-started shells over $\lambda_1 < \lambda_2 < \dots < \lambda_m$
  satisfy $\text{Pit}(\lambda_k) \subseteq \text{Pit}(\lambda_{k+1})$ and equal
  cold-start solves at every factor.

### M4: Pillar conflict graph, stope selection, and stope/level reserves (Underground)

- **Scope**: implement pairwise overlap and rib/sill/crown pillar distance
  checks (`pillar` and `fill` modes), deterministic greedy maximal-clique
  covering, connected-component decomposition, non-overlapping stope selection,
  optional CVaR risk-aware selection over realisations, and exact
  stope-and-level reserve tables using `drusa` block fractions.
- **Acceptance check**: every selected stope pair respects minimum rib, sill,
  and crown pillar distances with zero forbidden overlaps; in single-level
  pillar mode the clique selection matches both the 1D interval dynamic
  programme and brute-force independent-set enumeration; and total selected
  stope tonnes and contained metal equal the sum of exact block-fraction tonnes
  and metal extracted from the input block model.

### M5: Pushback selection with minimum mining width and pit reserves (Open pit)

- **Scope**: implement pushback/phase partitioning from nested shells with
  precedence-closed cone filling, minimum mining floor width and minimum
  pushback width enforcement, and reserve tables aggregated by bench, phase,
  and destination.
- **Acceptance check**: every phase is closed under all slope precedence arcs
  from earlier phases, every phase floor satisfies the declared minimum width
  opening check, and total ultimate-pit rock tonnes, ore tonnes, and contained
  metal equal the sum over all benches and the sum over all phases within
  `1e-9` relative tolerance.

### M6: Underground development layout and level access reserves (Underground)

- **Scope**: implement the 2D and 3D graded Dubins path solver in
  `crates/design` (all six LSL/LSR/RSL/RSR/RLR/LRL words plus Chitsaz-LaValle
  low, medium, and high altitude gradient loops), decline chains through level
  access waypoints avoiding stope keep-out solids, level crosscuts, footwall
  ore drives, `drusa` string and tunnel-solid generation, and iterative
  level-cost feedback into stope selection.
- **Acceptance check**: across 400 seeded 3D start/end pose pairs, every generated
  decline and access centreline lands on the exact target pose and elevation,
  never exceeds curvature $1/R_{\min}$ or inside-edge gradient $g_{\max}$,
  maintains at least the declared standoff distance from all selected stope
  solids, and has plan length equal to $\max(L_{\text{planar}}, |\Delta z|/g_{\max})$.

### M7: Parametric pit and dump design and shell-versus-design reconciliation (Open pit)

- **Scope**: implement the 2D time-parametrized wavefront offset and Clipper-style
  plan boolean kernel, bottom-up and top-down bench face and berm projection
  from a shell or phase, haul ramp insertion with inside-edge gradient control,
  single-lane bottom taper, and flat or graded switchbacks, string cleanup,
  topography daylight clipping and constrained Delaunay triangulation via
  `drusa`, dump repose-cone projection, replayable design recipes, and
  shell-versus-design reconciliation tables.
- **Acceptance check**: on a synthetic pit shell with a spiral haul ramp, the
  design validator reports zero face-angle, berm-width, ramp-width,
  turn-radius, or inside-gradient violations; replaying the recorded recipe
  reproduces the bench strings bit-for-bit; and in the reconciliation table,
  $\text{tonnes}(\text{shell}) + \Delta\text{discretization} + \Delta\text{ramp} = \text{tonnes}(\text{design})$
  holds both per bench and for the total pit.

### M8: 2D limit-equilibrium slope checks on designed pits (Open pit)

- **Scope**: implement `crates/slope` automatic vertical section cutting normal
  to designed wall sectors, method-of-slices general limit equilibrium
  (Morgenstern-Price half-sine, Spencer constant, Bishop simplified, Janbu
  simplified) with bracketed bisection on $F$ and $\lambda$, circular and
  non-circular slip search, Mohr-Coulomb, generalized Hoek-Brown, and
  bedding-anisotropic strength models, optional tension cracks with water
  thrust, and Gaussian-copula Monte Carlo probability of failure.
- **Acceptance check**: on the published ACADS 1(a) homogeneous benchmark slope,
  Bishop, Spencer, and Morgenstern-Price factors of safety match the referee
  solution ($1.00$, oracle $0.984\text{--}0.986$) within $\pm 0.02$; Spencer and
  Morgenstern-Price $F^*$ and $\lambda^*$ are invariant to the choice of moment
  point within `1e-6` on non-circular surfaces; and at $\lambda = 0$ the solver
  reproduces exact Bishop moment and Janbu force identities within `1e-7`.

## Open decisions

Each decision below remains open and will be settled by a user interview (one
question at a time, recommended answer first) before its milestone starts:

1. **Final library name** (settle before M1 packaging or publication): replace
   the working name `mine-planning` (`<name>`, `<alias>`) across the repository
   in a single naming pass alongside `mine-scheduling`, `drusa`, `varvite`, and
   `seismite`.
2. **Stope optimizer formulation** (settle before M2/M4): choose the candidate
   generation and selection combination (section dynamic programming plus
   clique-cover integer programming, 1D/2D dynamic programming approximations,
   or heuristic local search) and the required exactness guarantees.
3. **Whether an LP/MIP solver (`HiGHS`) may be a dependency** (settle before
   M4/M5): decide whether `highs` may be linked for the stope conflict-clique
   selection problem and the minimum-mining-width pushback assignment MIP, or
   whether `<name>` must stay free of external C/C++ solver dependencies and
   use an in-house branch-and-bound / Lagrangian solver.
4. **Level of detail of ramp design** (settle before M6/M7): decide how far
   automatic ramp and switchback layout goes (screening centreline and bench
   footprint step-out versus full 3D roadbed triangulation, super-elevation,
   drainage/bund offsets, and interactive pinned-vertex editing recipes).

## Performance

No performance numbers are reported before code and benchmarks exist. Every
number in this table will come from a reproducible benchmark we run on the same
machine and in the same session using `criterion` (Rust) and interleaved
multi-round timings reporting medians with system load noted, comparing
`<name>` against reference datasets (such as MineLib) and external baselines.

| Workload | Dataset | `<name>` | External baseline |
| --- | --- | --- | --- |
| Slope-cone transitive reduction (M1) | $400 \times 400 \times 60$ block model, 8 sectors | not measured | not measured |
| Ultimate pit pseudoflow solve (M3) | MineLib `zuck_small` / `marvin` / $10^6$-block synthetic | not measured | not measured |
| Warm-started nested shells, 48 factors (M3) | $10^6$-block synthetic model | not measured | not measured |
| Section-DP stope generation + clique selection (M2/M4) | 20 levels $\times$ 50 sections | not measured | not measured |
| 3D graded Dubins decline layout (M6) | 15 levels with stope keep-out solids | not measured | not measured |
| Parametric pit design with spiral ramp (M7) | 30-bench shell, 2 switchbacks | not measured | not measured |
| 2D limit-equilibrium search + Monte Carlo PoF (M8) | 8 wall sectors, 4,000 trial surfaces/sector | not measured | not measured |

## License

MIT
