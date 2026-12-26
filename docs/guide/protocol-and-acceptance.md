# Protocol and acceptance checks

`mineplanning` exchanges block models, meshes, polylines, and tables as plain dicts of NumPy arrays through `__minetypes__` (version 1). No `cratongen` package imports another at runtime; each reads the dict directly. Every planning module also ships deterministic acceptance checks against brute-force oracles, closed forms, and published benchmarks.

## What mineplanning reads

| Kind | Accepted by | Keys read |
| --- | --- | --- |
| `block_model` | every function taking `model` | `layout` (`"regular"`, `"masked"`, or `"subblocked"`), `origin`, `size`, `count`, `rotation`, `index`, `parent`, `offset`, `scale`, `columns`, `units`, `length_unit` |
| `grid` | every function taking `model` | `origin`, `size`, `count`, `rotation`, `columns`, `length_unit` (always regular) |
| `mesh` | `topography=` on `design_pit` and `design_dump`, `phreatic_surface=` on `check_pit_slopes` | `coords` `(n, 3)`, `triangles` `(m, 3)`, `length_unit` |
| `polylines` | `toe` on `design_dump` (or `(n, 3)` array) | `coords`, `part_offsets`, `closed` |

An object participates by defining `__minetypes__()`, returning a dict with `"protocol": 1` and `"kind"`. A plain Python dict with the same keys and no `"protocol"` or `"kind"` also works; a dict containing `"index"` reads as masked.

### Grid, unit, and missing-value rules

- **`origin` is a corner, not a centroid:** `origin` is the minimum corner of cell `(0, 0, 0)`. The first centroid sits at `origin + 0.5 * size`. Subtract `0.5 * size` if your upstream source stores cell centres.
- **Axis and linear order:** linear indices run `x` fastest: `p = ix + nx * (iy + ny * iz)`. 3D arrays on regular models have C-contiguous shape `(nz, ny, nx)`. Passing `(nx, ny, nz)` raises `InvalidInput`.
- **Units:** `length_unit` must be `None` or `"m"`. Densities are in `t/m3`, unit weights in `kN/m3`, cohesion and pore pressure in `kPa`, and azimuths in degrees clockwise from north (`+y`).
- **Air and missing domains:** density `0` or `NaN` marks air (zero tonnes, destination `-1`, no precedence arcs). Missing rock domains use `int32` `-1`; any rock block with `-1` raises `InvalidInput` when a slope or strength table is required.
- **Sub-blocked models:** `"subblocked"` layouts carry sorted `parent` indices plus `(N, 3)` `offset` and `scale` fractions. `select_stopes` and `DesignedPit.reconcile` integrate sub-blocks directly, and `StopeFramework` constructors read the parent grid. Other entry points require regular or masked models.
- **Rotation:** vertical-axis rotation shifts wall azimuths so slope tables remain in world azimuths. Dip or rake raises `InvalidInput`.

## What mineplanning writes

| Kind | Class | Returned by |
| --- | --- | --- |
| `table` | `Table` | Reserve, rejection, panel, risk, reconciliation, segment, and sector tables (`to_pandas()`, `to_polars()`, `to_pyarrow()`, `__arrow_c_stream__`) |
| `mesh` | `Mesh` | `DesignedPit.to_surface`, `DesignedDump.to_surface`, `StopeSelectionResult.to_solids`, `DevelopmentLayout.to_tunnel_mesh` (closed, outward-wound) |
| `polylines` | `Polylines` | `DesignedPit.to_polylines`, `DesignedPit.ramp_centreline`, `DevelopmentLayout.to_polylines` |

To hand off to `minescheduling`, pass the reserve `Table` outputs, `(successor, predecessor)` precedence arrays (`graph.arcs` or `layout.precedence_arcs`), and stope or development meshes. Feed scheduled extraction times back through `select_pushbacks(..., extraction_time=...)` or `evaluate_pit_reserves`.

## Error hierarchy

Every library exception subclasses `mp.MineplanningError` alongside a standard Python builtin:

| Exception | Builtin base | Raised when |
| --- | --- | --- |
| `InvalidInput` | `ValueError` | Wrong protocol version, bad array shape, non-metre units, negative density, missing domain, or out-of-range options |
| `PrecedenceCycle` | `InvalidInput` | Directed cycle in `PrecedenceGraph` (message names a sample cycle) |
| `SolverError` | `RuntimeError` | Infeasible or unbounded LP/MIP, ramp retrace failure, or non-convergent solve |
| `MemoryLimitExceeded` | `MemoryError` | Estimated working memory exceeds the configured safety limit |

## Acceptance checks and determinism

Every module ships rerunnable verification tests (`mise run test`) and asserting example scripts (`mise run examples`). Every random input uses a seeded `numpy.random.default_rng`, and parallel Rust reductions merge in fixed order so outputs do not vary with thread count.

| Area | Verified invariants |
| --- | --- |
| Block value and precedence | Cut-off ties stay waste; per-block attributes match NumPy sums; transitive reduction preserves every closure; Tarjan's SCC rejects cycles; positive-block `seeds` yield identical pits |
| Pits, shells, and pushbacks | Pseudoflow matches 3D brute-force closure; warm-started shells match cold starts mask for mask and nest strictly; pushback deferral keeps closure and minimum width; tables plus width loss equal envelope mass |
| Stopes and development | Section DP matches exhaustive search; dilution skin mass and metal balance; single-level MIP matches 1D DP; root odd-cycle cuts close $C_7$; block fractions sum to at most 1 and match `wireframes`; 400 seeded Dubins poses hit exact endpoints; development keeps standoff and acyclic precedence |
| Pit design and slope checks | Wavefront offsets and booleans match closed-form areas; shell plus discretization plus ramp equals design on every bench; `replay_pit_design` matches bit for bit; closed pit and dump surfaces match prismoidal volumes; ACADS 1(a) falls in 0.984 to 0.986; slice forces close; Monte Carlo PoF matches analytical slabs and is thread-count invariant |

## Worked example

Verify `PrecedenceCycle` error reporting and check `pseudoflow_max_closure` against brute force over all $2^{10}$ subsets of a random 10-node graph:

```python
import itertools

import mineplanning as mp
import numpy as np

try:
    mp.PrecedenceGraph(2, np.array([[0, 1], [1, 0]], dtype=np.int64))
except mp.MineplanningError as err:
    print(f"{type(err).__name__}: {err}")

rng = np.random.default_rng(3)
n = 10
arcs = np.array([(i, j) for i in range(n) for j in range(i) if rng.random() < 0.25], dtype=np.uint32)
graph = mp.PrecedenceGraph(n, arcs)
weights = np.round(rng.normal(0.0, 5.0, n), 1)

mask, total, _ = mp.pseudoflow_max_closure(graph, weights)
best = None
for bits in itertools.product([False, True], repeat=n):
    s = np.array(bits)
    if graph.is_closed(s):
        key = (round(weights[s].sum(), 9), -s.sum())
        best = max(best or (key, s), (key, s), key=lambda b: b[0])
print(f"pseudoflow {total:.1f} on {mask.sum()} nodes, brute force {best[0][0]:.1f} on {best[1].sum()} nodes")
print("exact match:", np.array_equal(mask, best[1]))
```

```text
PrecedenceCycle: precedence cycle detected involving 2 nodes (sample cycle: [0, 1])
pseudoflow 21.9 on 9 nodes, brute force 21.9 on 9 nodes
exact match: True
```
