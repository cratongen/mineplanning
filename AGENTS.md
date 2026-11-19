# mineplanning

## Purpose

`mineplanning` (`import mineplanning as mp`) is a Rust-core, Python-exposed library for open-pit and underground
mine planning, committed equally from the start. It has zero dependency on
`boitata`. It requires `minetypes` (`import minetypes as mt`), accepting block
models (`mt.BlockModel`, `mt.Grid`, or raw NumPy arrays from `boitata` or
`orebodies`), 3D solids and surfaces (`mt.Mesh`, operated on via `wireframes`),
3D strings (`mt.Polylines`), and attribute tables (`mt.Table`), and it outputs
pits, phases, bench-phase panels, stopes, development layouts, and reserve
tables (`mt.Table`) for the sibling scheduling library (`minescheduling`).
Operations on shared `minetypes` types are exposed as top-level functions in
`mineplanning` rather than methods on `minetypes` classes. The primary user is
the author, and the library is published under the MIT license.

## Commands

Planned tasks, to be pinned via `mise.toml` (Python, uv) and
`rust-toolchain.toml` (Rust) in Milestone 1:

```sh
mise install        # one-time toolchain setup (planned)
mise run build      # cargo build --workspace (planned)
mise run test       # rust tests, maturin develop, pytest (planned)
mise run lint       # rustfmt --check, clippy -D warnings, ruff check + format --check (planned)
mise run verify     # lint + test; must pass before finishing any task (planned)
mise run bench      # criterion benchmarks (planned)
mise run examples   # rerun examples/NN-*/*.py (planned)
mise run docs       # mkdocs serve (planned)
mise run docs-build # mkdocs build --strict (planned)
mise run compat     # wheel install check across pip, uv, pixi, and conda (planned)
```

## Layout

Planned repository layout (arrives in Milestone 1):

- `crates/` - Rust workspace (packages `mineplanning-<short>`):
  - `core`: `minetypes` block grid views (origin at the minimum corner of cell
    `(0, 0, 0)`, $x$ fastest, 3D arrays shaped `(nz, ny, nx)`), economic
    functions, cut-off rules, slope-sector table, reserve tables (`mt.Table`),
    memory sizing, and error types (published as a Rust crate and reused by
    `minescheduling`).
  - `solver`: precedence graph (`PrecedenceGraph` with Tarjan's SCC cycle
    validation), Hochbaum pseudoflow maximum-closure solver, pure-Rust revised
    dual simplex LP solver, and pure-Rust branch-and-bound MIP solver (published
    as a Rust crate and reused by `minescheduling` at the Rust level only).
  - `pit`: slope-cone precedence builder with bench-by-bench transitive
    reduction, ultimate pit wrapper, warm-started nested shells, and pushback
    selection with minimum mining width.
  - `stope`: coordinate frameworks, section dynamic programming for mineable
    stope shapes, dilution skins, pillar conflict graphs, clique cover, and
    shape selection via `mineplanning-solver`.
  - `design`: 2D wavefront offset and boolean kernel, parametric pit benches,
    berms, and ramps, 3D graded Dubins paths for underground declines, level
    accesses, and ore drives, dump projection, and shell-versus-design
    reconciliation.
  - `slope`: 2D limit-equilibrium slope checks (Morgenstern-Price, Spencer,
    Bishop, Janbu) on sections cut from designed pits, plus Monte Carlo
    probability of failure.
  - `py`: `pyo3` (`abi3-py311`) bindings built with `maturin`.
- `python/mineplanning/` - Python package imported as `import mineplanning as mp`
  (`__init__.py`, `_mineplanning.pyi` stub, `plot.py`, `datasets.py`, `checks.py`,
  `errors.py`).
- `python/tests/` - pytest suite and `proptest` / invariant checks.
- `examples/` - numbered example scripts rendered into documentation.
- `docs/` - `mkdocs` documentation site.

## Conventions

- Follow Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`,
  `perf:`, `chore:`), one logical change per PR, and seeded synthetic or public
  datasets only.
- Every feature ships together: Rust implementation, `pyo3` binding, `.pyi`
  stub, NumPy-style docstring, runnable example, and a rerunnable acceptance
  check (for example: pseudoflow pit matches brute-force closure on a small
  model, nested shells are monotonic, and pit or stope tonnes and metal balance
  against the input block model).
- Match `boitata` and `minetypes` Python API style: flat top-level namespace
  with operations on `minetypes` objects exposed as functions rather than
  methods on those types, keyword-only optional arguments, immutable value types
  with `to_json` / `from_json` and `copyreg` pickle support, `mt.Table` reserve
  tables exposing `.to_polars()` / `.to_pandas()` / `.to_pyarrow()`, `plot`
  functions accepting `ax=None` and returning `(fig, ax)`, `numpy` and
  `minetypes` (`>=0.1,<0.2`) as the sole required runtime dependencies, and
  `matplotlib` gated behind `mineplanning[plot]`.
- Results must not depend on thread count. Parallel reductions and racing
  solvers use deterministic tie-breaking and seeded per-index RNG streams.
- Impose no fixed RAM caps in precedence graphs, flow solvers, or candidate
  pools; size working memory from available system RAM.
- Write code comments only for non-obvious invariants, coordinate conventions,
  or numerical guards.

## Domain glossary

- **Economic block value (EBV)**: net undiscounted value of extracting and
  routing a block to its best destination (mill, leach, waste) at a given
  revenue factor and cut-off rule, computed on the fly from grade and density
  arrays.
- **Slope-sector table**: table mapping geotechnical domain and wall-azimuth
  knots to face angle, bench height, berm width, minimum berm width, and
  inter-ramp angle, shared between precedence generation and pit design.
- **Maximum closure / ultimate pit**: subset of blocks closed under slope
  precedence arcs that maximizes total economic value, solved via Hochbaum's
  pseudoflow algorithm with strict minimal-closure tie-breaking.
- **Nested shells**: sequence of precedence-closed pits parameterized by
  increasing revenue factors, where each shell is a subset of every larger-factor
  shell.
- **Pushback / phase**: practical extraction stage derived from nested shells
  that honours slope precedence and minimum mining and pushback widths.
- **Stope shape**: 3D underground extraction solid on a level and strike span
  satisfying minimum and maximum true mining width, wall continuity, dilution
  skins, and rib or sill pillar spacing.
- **Dubins path**: shortest 2D or 3D gradient-constrained curve of bounded
  curvature connecting two oriented poses, used for ramp switchbacks, declines,
  and level accesses.

## Never do

- Never add AI attribution or co-author trailers (`Co-Authored-By`, "Generated
  with Claude Code") to commits or PR descriptions.
- Never use em dashes in prose, docstrings, comments, or commit messages.
- Never add `boitata` as a build or runtime dependency; exchange block models,
  grids, meshes, strings, and tables through `minetypes` (and raw NumPy arrays)
  and 3D mesh operations through `wireframes`.
- Never hardcode fixed RAM ceilings on precedence graphs or stope pools.
- Never silently clamp or auto-correct invalid geotechnical inputs (such as
  missing slope-sector tables, missing pillar widths, or negative denominator
  slices in limit equilibrium); raise an explicit error or record a warning in
  the validation report.
- Never commit client block models, proprietary formats, or files over 1 MB.
- Never guess or extrapolate performance numbers; write `"not measured"` until
  a benchmark is run.
- Never push or force-push without asking first, or call a code task done
  without running `mise run verify`.

## Definition of done

- `mise run verify` passes (once Milestone 1 lands the workspace skeleton).
- New or changed Rust functionality includes its `pyo3` binding, `.pyi` stub,
  NumPy-style docstring, invariant test, and example.
- `mise run docs-build` succeeds when documentation or examples change.
