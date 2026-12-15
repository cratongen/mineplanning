# mineplanning

`mineplanning` is a Rust-core, Python-exposed library for open-pit and underground
mine planning. Both mining methods are committed equally from the start and
interleaved across the roadmap.

## Protocol handoff

`mineplanning` has zero dependency on `boitata`. It exchanges block models,
meshes, strings, and tables with the rest of the `cratongen` family through the
`__minetypes__` protocol and through NumPy arrays.

`numpy` is the only required Python dependency.

- **Block models and grids**: any object whose `__minetypes__()` dict has
  `"kind": "block_model"`, or NumPy arrays (`origin`, `size`, `count`, and the
  column arrays). The same call accepts a `"kind": "grid"` object plus those
  columns. Objects from `boitata` and `orebodies` qualify when they implement
  the protocol. In the grid rule, `origin` is the **minimum corner** of cell
  `(0, 0, 0)`, `first_centroid = origin + 0.5 * size`, the linear index runs
  $x$ fastest (`p = ix + nx * (iy + ny * iz)`), and 3D C-contiguous views have
  shape `(nz, ny, nx)`. A caller who stored the first centroid subtracts half
  a cell from `origin`.
- **Solids, surfaces, strings, and tables**: this library returns objects whose
  protocol kinds are `mesh`, `polylines`, and `table`. Mesh booleans, clipping,
  and block fractions are top-level functions (`wireframes` or `mineplanning`).
  Tables also expose `__arrow_c_stream__`.
- **Scheduling handoff**: `mineplanning` computes spatial extraction geometries,
  precedence graphs, bench-phase panels, designed pit shells, underground stope
  shapes, development centrelines, and `table` reserve reports, and hands them
  to `minescheduling`. The two Python packages do not import each other.
  `minescheduling` depends on the Rust crates `mineplanning-core` and
  `mineplanning-solver`. That sharing is a Rust crate dependency.

## Python API style

Published as `mineplanning` and imported as `import mineplanning as mp`, the Python
API follows the `cratongen` family conventions:

- Flat top-level namespace backed by the compiled `mineplanning._mineplanning` extension
  and typed with a complete `_mineplanning.pyi` stub. `mp.evaluate_economics`,
  `mp.build_slope_precedence`, `mp.solve_ultimate_pit`, `mp.design_pit`, and the
  other entry points are functions. Each one accepts a `block_model` protocol
  object or NumPy arrays.
- Immutable configuration, geometry, and result containers with `.with_*`
  methods, `to_json` / `from_json` serialization, and `copyreg` pickle support.
- Tabular reserve, rejection, and reconciliation reports are protocol `table`
  objects (`.column_names`, 1D NumPy columns, `__arrow_c_stream__`, and
  `.to_polars()`, `.to_pandas()`, `.to_pyarrow()`).
- Typed exceptions rooted at `MineplanningError` (`InvalidInput`,
  `PrecedenceCycle`, `SolverError`, `MemoryLimitExceeded`).

## Stack

- **Core**: Rust workspace (`crates/core`, `crates/solver`, `crates/pit`,
  `crates/stope`, `crates/design`, `crates/slope`, `crates/py`), parallelized
  on CPU with `rayon` using deterministic reductions so results do not depend
  on thread count. `mineplanning-core` and `mineplanning-solver` are published
  as Rust crates. `minescheduling` depends on those two crates. That dependency
  is Rust only. The `pyo3` layer reads protocol arrays with `PyReadonlyArray`.
- **Bindings**: `pyo3` (`abi3-py311`) built with `maturin`.
- **Runtime dependencies**: `numpy` is the only required Python dependency.
  `matplotlib` is an optional extra (`pip install "mineplanning[plot]"`).
- **Tooling and testing**: `mise` for task execution and toolchain pinning,
  `uv` for Python environments, `mkdocs` for documentation, `criterion` for
  benchmarks, and `proptest` for property tests.
- **Memory**: no fixed RAM caps; algorithms size working buffers from available
  system RAM.

## Committed scope

### Open pit

1. **Block economic value and cut-off**: on-the-fly multi-destination economic
   block value (mill, leach, dump, waste) from grade, density, recovery, price,
   mining cost, and processing cost functions, or from revenue and cost per
   tonne given block by block, at any revenue factor, plus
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
   cleanup, topography daylight clipping via `wireframes`, and dump/stockpile repose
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
   protocol `polylines` centrelines and extruded tunnel `mesh` solids.
3. **Reserves by stope and level**: exact solid-against-block-model fraction
   evaluation (via `wireframes`) for selected stopes, separating designed core
   tonnes and metal from dilution skin tonnes and metal, aggregated as protocol
   `table` reports by stope, level, and structural domain, plus development advance
   metres by heading type and level.

## Non-goals

- **Scheduling over time**: multi-period extraction sequencing, discount rates,
  resource levelling, stockpiles, and blending live in the sibling library
  `minescheduling`.
- **Geotechnical numerical modelling**: finite-element, finite-difference, or
  distinct-element stress, deformation, and groundwater seepage solvers.
- **Equipment and haulage simulation**: discrete-event truck/shovel dispatch,
  fleet cycle simulation, and shift rosters.
- **3D interactive viewers**: `mineplanning` renders static plan, section, and 3D
  check plots through `matplotlib` (`mineplanning[plot]`).

## Roadmap

Open-pit and underground milestones are interleaved. Every milestone ships with
its Rust implementation, `pyo3` binding, `.pyi` stub, NumPy-style docstring,
runnable example, and the acceptance check below.

### M1: Workspace skeleton, precedence graph, economic block value, and slope-cone builder (Open pit)

- **Scope**: initialize the Rust workspace (`crates/core`, `crates/solver`,
  `crates/pit`, `crates/py`), `mise.toml`, `pyproject.toml`, and
  `python/mineplanning/` wired to the protocol readers. Implement the shared
  `PrecedenceGraph` with Tarjan's strongly connected components cycle validator
  in `crates/solver`, `block_model` and `grid` indexing (origin at the minimum
  corner of cell `(0, 0, 0)`, $x$ fastest, 3D arrays shaped `(nz, ny, nx)`),
  multi-destination economic block value and cut-off functions, the shared
  `SlopeSectorTable` with cosine/linear/stepped azimuth interpolation, and the
  bench-by-bench transitively reduced slope-cone precedence builder.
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

- **Scope**: implement Hochbaum's pseudoflow maximum-closure solver in
  `crates/solver` (highest- and lowest-label FIFO buckets and dual-thread race)
  with strict minimal-closure tie-breaking at
  $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$, and warm-started nested shell
  generation in `crates/pit` across increasing or decreasing revenue factor
  sequences.
- **Acceptance check**: on 60 seeded 2D sections and a $4 \times 4 \times 3$ 3D
  block model, both pseudoflow label rules match the brute-force minimal
  maximum closure and an independent max-flow solution identically, zero-value
  perimeter waste blocks are excluded, no block in any pit violates slope
  precedence, and warm-started shells over $\lambda_1 < \lambda_2 < \dots < \lambda_m$
  satisfy $\text{Pit}(\lambda_k) \subseteq \text{Pit}(\lambda_{k+1})$ and equal
  cold-start solves at every factor.

### M4: In-house simplex, branch-and-bound, pillar conflict graph, stope selection, and reserves (Underground)

- **Scope**: implement the pure-Rust revised dual simplex and branch-and-bound
  MIP solver in `crates/solver` (with proven dual bound and reported optimality
  gap, reusable by `minescheduling`); implement pairwise overlap and
  rib/sill/crown pillar distance checks (`pillar` and `fill` modes),
  deterministic greedy maximal-clique covering, connected-component
  decomposition, exact non-overlapping stope selection via the in-house
  branch-and-bound solver, optional CVaR risk-aware selection over realisations,
  and exact stope-and-level reserve tables using `wireframes` block fractions.
- **Acceptance check**: every selected stope pair respects minimum rib, sill,
  and crown pillar distances with zero forbidden overlaps; in single-level
  pillar mode the clique branch-and-bound selection matches both the 1D
  interval dynamic programme and brute-force independent-set enumeration with
  zero gap; and total selected stope tonnes and contained metal equal the sum of
  exact block-fraction tonnes and metal extracted from the input block model.
- **Status**: done: solver (sparse Markowitz LU with Forrest-Tomlin updates,
  dual steepest edge, bound flipping, cost perturbation; presolve, root clique
  cuts and odd-cycle Chvatal-Gomory and MIR cuts over up to five rounds,
  reliability pseudocost branching, rounding with 1-swap and 2-swap,
  thread-count-independent parallel search), pillar conflict graph with rib,
  sill, and `substope_pillar_m` widths and lattice-face touching across the
  section frames of model-derived frameworks, clique cover, component
  selection, CVaR risk-aware selection with its epsilon-constraint frontier,
  exact reserves, and closed solids on planar (one shell) and model-derived
  (one shell per section) frameworks pass the acceptance check. Run
  `mise run py:wireframes` once to install the sibling `wireframes` checkout
  so the cross-library block-fraction test runs instead of skipping.

### M5: Pushback selection with minimum mining width and pit reserves (Open pit)

- **Scope**: implement pushback/phase partitioning from nested shells with
  precedence-closed cone filling, minimum mining floor width and minimum
  pushback width enforcement (morphological opening with shrinking deferral and
  optional per-bench minimum-width MIP via `crates/solver`), and reserve tables
  aggregated by bench, phase, and destination.
- **Acceptance check**: every phase is closed under all slope precedence arcs
  from earlier phases, every phase floor satisfies the declared minimum width
  opening check, and total ultimate-pit rock tonnes, ore tonnes, and contained
  metal equal the sum over all benches and the sum over all phases within
  `1e-9` relative tolerance.
- **Status**: done: tonnage-bounded 1D weighted DP phase cuts from nested
  shells or expected extraction times (with equal-tonnage shell matching as
  the shell fallback), shrinking deferral with disc opening or the per-bench
  disc-cover MIP, increment components with optional splitting, and reserve
  tables by phase, bench, and panel pass
  `python/tests/test_m5_pushbacks_and_reserves.py`. Width loss from slivers
  where consecutive walls converge can be large on small pits; see the
  pushbacks guide.

### M6: Underground development layout and level access reserves (Underground)

- **Scope**: implement the 2D and 3D graded Dubins path solver in
  `crates/design` (all six LSL/LSR/RSL/RSR/RLR/LRL words plus Chitsaz-LaValle
  low, medium, and high altitude gradient loops), decline chains through level
  access waypoints avoiding stope keep-out solids, level crosscuts, footwall
  ore drives, protocol `polylines` strings and `mesh` tunnel solids (via
  `wireframes`), and iterative level-cost feedback into stope selection.
- **Acceptance check**: across 400 seeded 3D start/end pose pairs, every generated
  decline and access centreline lands on the exact target pose and elevation,
  never exceeds curvature $1/R_{\min}$ or inside-edge gradient $g_{\max}$,
  maintains at least the declared standoff distance from all selected stope
  solids, and has plan length equal to $\max(L_{\text{planar}}, L^*)$ where
  $L^*$ is the minimum grade-feasible plan length accounting for inside-edge
  curvature scaling ($L^* = |\Delta z|/g_{\max}$ when tunnel width $W = 0$).
- **Status**: done: planar Dubins words with `atan2`, graded 3D paths (low, medium
  with radius bisection or a detour arc, high with loops), decline, access, and
  footwall ore drive layout with an exact sampled standoff, combined precedence
  arcs, `polylines` centrelines and swept `mesh` tunnel shells, and level cost
  feedback into stope selection pass
  `python/tests/test_m6_underground_development.py`. Tunnel profiles are
  rectangular only; arched profiles are not implemented.

### M7: Parametric pit and dump design and shell-versus-design reconciliation (Open pit)

- **Scope**: implement the 2D time-parametrized wavefront offset and Clipper-style
  plan boolean kernel, bottom-up and top-down bench face and berm projection
  from a shell or phase (toes, crests, berms), spiral or switchback haul ramp
  insertion with inside-edge gradient control and single-lane bottom taper,
  string cleanup, pinned-string editing and recipe regeneration, closed
  triangulated pit surface generation and topography daylight clipping via
  `wireframes`, dump repose-cone projection, and shell-versus-design
  reconciliation tables.
- **Acceptance check**: on a synthetic pit shell with a spiral haul ramp, the
  design validator reports zero face-angle, berm-width, ramp-width,
  turn-radius, or inside-gradient violations; replaying the recorded recipe
  reproduces the bench strings bit-for-bit; and in the reconciliation table,
  $\text{tonnes}(\text{shell}) + \Delta\text{discretization} + \Delta\text{ramp} = \text{tonnes}(\text{design})$
  holds both per bench and for the total pit.
- **Status**: done. The pit surface carries the graded ramp road, with both
  road edges and the switchback turns as constrained edges at the station
  elevations, and the solid stays closed after the topography clip. Passing
  `python/tests/test_m7_parametric_pit_and_reconciliation.py`: the
  time-ordered wavefront event-queue offset (edge-collapse, split, and vanish
  events, with per-segment strips added for unequal distances), bench toe and
  crest projection with domain splits, spiral ramps (several per pit) with flat
  and graded Dubins switchbacks, turning-radius control at bench-run junctions,
  and an enforced exit pose (a flat exit road, or an exit road on the
  topography), the design validator, pins, segment overrides, bit-for-bit recipe
  replay, topography daylight clipping (in-house and through `wireframes`),
  constrained Delaunay pit surfaces with multi-ring benches and the ramp road built in, horizontal and
  draped dump lifts (berm setbacks on a topography included) with closed
  `to_surface` solids, reconciliation tables with per-sector achieved overall
  slope, and bench-phase panels.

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
- **Status**: done. Shipped: section cutting that follows the design topography
  behind the daylight line, one section at the maximum wall height of each sector
  run plus one every `section_spacing_m`, ramp-aware inter-ramp windows (ramps
  enter as the wide berms of the bench strings), block-model domains on the
  section plane, Morgenstern-Price, Spencer, Bishop, and Janbu from one slice
  march, circular and 12-vertex non-circular search, Mohr-Coulomb, Hoek-Brown,
  and bedding strength, tension cracks with water, and seeded Gaussian-copula
  Monte Carlo PoF.

## Decisions

Recorded from the owner interview of 2026-11-19:

1. **In-house pure-Rust LP/MIP solver**: all linear and mixed-integer solvers
   are built in-house in pure Rust. No HiGHS or other C/C++ solver dependency is
   linked, keeping wheel builds free of a C/C++ toolchain.
2. **Shared solver crates in `mineplanning`**: the shared optimization building
   blocks (`PrecedenceGraph`, Hochbaum pseudoflow maximum-closure solver,
   revised dual simplex LP solver, and branch-and-bound MIP solver) live in
   this workspace (`mineplanning-core` and `mineplanning-solver`), are published
   as Rust crates, and are reused by `minescheduling` at the Rust level only.
   Neither Python package imports the other.
3. **Protocol handoff (2026-11-22)**: this replaces item 3 of the 2026-11-19
   decisions. Functions accept any `block_model` protocol object (`__minetypes__`
   protocol version 1) or NumPy arrays and return protocol kinds `table`,
   `mesh`, and `polylines`. The grid rule from review C1 is a protocol rule:
   `origin` is the minimum corner of cell `(0, 0, 0)`, 1D indexing runs $x$
   fastest, and 3D array views have shape `(nz, ny, nx)`. `numpy` is the only
   required Python dependency. Operations are top-level functions in
   `mineplanning`.
4. **Stope optimizer formulation**: candidate stope shapes are generated per
   section by dynamic programming over the stope coordinate framework (level,
   strike span, dip, true mining width, wall continuity, and dilution skins),
   and a non-overlapping, pillar-respecting subset is selected over the
   clique-strengthened conflict graph by the in-house branch-and-bound solver
   with a proven dual bound and reported optimality gap.
5. **Full parametric pit and ramp design**: automatic pit design expands a
   shell or phase bench by bench into toes, crests, berms, and a spiral or
   switchback haul ramp of given width and inside-edge gradient, builds a
   closed triangulated pit surface (protocol kind `mesh`) through `wireframes`, and records
   pinned strings and design recipes that the user can edit and regenerate for
   reserves and shell-versus-design reconciliation. Detailed road engineering
   (super-elevation, drainage ditches, safety bunds, curve widening) is out of
   scope.

**Design approval (2026-11-19).** The owner approved the design documents in
`docs/design/` after the critical review in `docs/design/REVIEW.md`. The open
points of that review are settled with its recommended answers. Implementation
may start from M1.

## Performance

`mise run bench` runs the `criterion` benches in `crates/bench` on seeded synthetic models,
one per row below. Each workload is built and checked once (closure, nesting, mass and
metal balance, solver status, standoffs), then timed in flat sampling mode, 10 samples per
round. Rounds interleave the workloads, and `MP_BENCH_ROUNDS` sets their count (default
3). The `mineplanning` column gives the median of the round medians and, in brackets,
the lowest and highest round median.

Test machine and run (2026-12-15): Intel Core Ultra 9 275HX (24 cores, hybrid
performance and efficiency cores), 128 GB RAM, Windows 11 Business 10.0.26200, Rust
1.97.1 (`x86_64-pc-windows-gnullvm`), `cargo bench` release profile, 3 rounds,
`RAYON_NUM_THREADS` unset. No other job was started on the machine; the CPU load during
the run was not recorded. No external baseline was run, and the MineLib instances are not
measured. The slope-cone, ultimate pit and nested shell rows were measured later the same day, after slope
cones steeper than 45 degrees were corrected and the precedence builder became parallel: one round
of 10 samples for the first two (criterion's 95 % interval in brackets) and one run for the nested
shells. The corrected cones of this 46 degree slope table hold 12 times the arcs of the old ones.

| Workload | Dataset | `mineplanning` | External baseline |
| --- | --- | --- | --- |
| Slope-cone transitive reduction (M1) | $400 \times 400 \times 60$ blocks ($9.6 \times 10^6$), 8 sectors, `max_bench_span` 8; 1,210,175,384 arcs | 15.4 s [15.0 s to 15.8 s] | not measured |
| Ultimate pit pseudoflow solve (M3) | $200 \times 200 \times 25$ synthetic copper model ($10^6$ blocks, 106,503,804 arcs), `race` rule; MineLib `zuck_small` / `marvin` not measured | 4.42 s [4.31 s to 4.51 s] | not measured |
| Warm-started nested shells, 48 factors (M3) | the same $10^6$-block model, revenue factors 0.300 to 1.475 | 79.6 s, one run | not measured |
| Section-DP stope generation + clique selection (M2/M4) | 20 levels $\times$ 50 sections, 30 cells across a vein dipping 76 degrees: 3,720 candidates, 263,624 pillar conflicts, exact MIP | 9.6 s [9.0 s to 9.7 s] | not measured |
| 3D graded Dubins decline layout (M6) | 15-level vein, 85 selected stopes on 8 levels as keep-out solids | 0.38 s [0.38 s to 0.43 s] | not measured |
| Parametric pit design with spiral ramp (M7) | 30-bench cone shell ($122 \times 122 \times 30$ blocks), 20 m ramp at 10 %, 2 switchbacks | 8.3 s [8.3 s to 8.8 s] | not measured |
| 2D limit-equilibrium search + Monte Carlo PoF (M8) | 6-bench pit, 8 wall sectors, one section each, 4,000 trial surfaces per section, 1,000 to 4,000 Monte Carlo trials | 10.7 s [10.6 s to 11.7 s] | not measured |

One ultimate pit on a larger model, `mise run bench:large`: $800 \times 500 \times 130$ cells of 2 m
(52,000,000), a thin dipping lens with 256,000 cells of positive value, and 7 slope domains at 57 and
35 degrees. The graph is built with `seeds`, so it holds the positive cells and the rock above them:
11,579,556 cells and 773,472,943 arcs. One run on the same machine, with 5 % CPU load before it:
precedence 17.1 s, block value and pit 252.9 s, peak memory 37.7 GB. The limiter is not profiled.

CVaR stope selection with `method="coupled"` against `method="benders"` (M4): the same
bench, filtered with `mise run bench cvar`. Each case takes the viable candidates and
pillar conflicts of the vein above and values them in $S$ seeded scenarios, the candidate
value times a lognormal factor (log-sigma 0.3) shared by the candidates that start in the
same 10-section window. Both methods solve `lambda_ev` 0.5 and `alpha` 0.1 to an exact MIP
(`rel_gap` 0, `abs_gap` $10^{-6}$), and the build step checks that both reach status
`optimal` and the same objective. Same run as above, 3 rounds, the two methods side by side
in every round.

| Candidates $\times$ scenarios ($M S$) | Coupled MIP | Benders cuts |
| --- | --- | --- |
| 636 $\times$ 50 (31,800), 6 levels $\times$ 30 sections | 36.5 ms [32.7 ms to 42.6 ms] | 84.9 ms [81.0 ms to 113.1 ms] |
| 1,488 $\times$ 100 (148,800), 8 levels $\times$ 50 sections | 199.8 ms [169.3 ms to 216.3 ms] | 125.6 ms [83.7 ms to 133.1 ms] |
| 3,720 $\times$ 200 (744,000), 20 levels $\times$ 50 sections | 1.73 s [1.57 s to 1.75 s] | 0.71 s [0.68 s to 0.87 s] |

On this workload the switch-over lies between 31,800 and 148,800 candidate-scenario pairs:
the coupled MIP wins the smallest case and Benders the two larger ones. The limiter of each
method is not profiled, and other deposits and risk weights are not measured, so the
default stays `"coupled"`.

## Agent plugin

Without help, a coding agent guesses at `mineplanning` calls. The plugin gives it the library's rules
(grid origin and axis order, on-the-fly block value, units, missing values, and protocol handoffs) and
tells it to read each signature from the installed package so generated code matches your version. One
plugin serves Claude, Codex, ChatGPT, and Antigravity.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/mineplanning
/plugin install mineplanning@mineplanning
```

In [Codex](https://developers.openai.com/codex), and from there in the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/mineplanning
codex plugin add mineplanning@mineplanning
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/mineplanning/tree/main/packaging/plugin
```

## Documentation

The site lives at https://cratongen.github.io/mineplanning/ once the repository goes public. Until
then, build it from a clone: `mise run docs` serves a local preview, and `mise run docs-build`
runs the strict build and the site checks.

## License

MIT
