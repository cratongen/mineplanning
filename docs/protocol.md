# Protocol

mineplanning reads and writes data as plain dicts of NumPy arrays. An object takes part by
defining `__minetypes__()`, which returns such a dict with two required keys: `"protocol"`, the
version (mineplanning reads version 1 and raises `InvalidInput` on any other), and `"kind"`. No
cratongen library imports another one to exchange data; each reads the dict.

## What mineplanning reads

| Kind | Where | Keys it uses |
| --- | --- | --- |
| `block_model` | every function that takes `model` | `layout` (`"regular"` or `"masked"`), `origin`, `size`, `count`, `rotation`, `index` (masked only), `columns`, `units`, `length_unit` |
| `grid` | the same | `origin`, `size`, `count`, `rotation`, `columns`, `length_unit`; the layout is regular |
| `mesh` | `topography=` of `design_pit` and `design_dump` | `coords` `(n, 3)`, `triangles` `(m, 3)`, `length_unit` |
| `polylines` | the toe of `design_dump` (or an `(n, 3)` array) | `coords`, `part_offsets`, `closed` |

A `model` can also be a plain mapping with the same keys and no `protocol` or `kind`, as in the
[quick start](index.md#quick-start). A mapping with an `index` reads as masked.

The rules for a block model:

- `origin`, `size` and `count` are three numbers each. `count` must be whole numbers from 1 up.
- A masked model lists its cells in `index`, a 1D array of non-negative linear indices; every
  column then has one value per listed cell.
- A `"subblocked"` layout lists sub-blocks: `parent` (linear index of the parent cell, sorted),
  and `offset` and `scale` (centre and size as fractions of the cell, shape `(N, 3)`); every
  column then has one value per sub-block. `select_stopes` and `DesignedPit.reconcile` read
  sub-blocks on the parent grid of the framework or design, and `StopeFramework.planar` and
  `model_derived` take the parent grid from one. Every other function raises `InvalidInput`:
  regularise first. Sub-blocks that carry their cell's density and grade give that cell's tonnes
  and metal to a relative 1e-6, the precision of float32 offsets and scales; halves, quarters and
  other power-of-two splits agree to 1e-9.
- `rotation` defaults to `(0, 0, 0)`. A turn about the vertical adds its azimuth to the wall
  azimuths of the slope tables, so the tables stay in world azimuths. A dip or rake raises
  `InvalidInput`.
- `length_unit` is `None` or `"m"`; anything else raises `InvalidInput`. Densities are t/m3.
- A column argument such as `density=` or `domain=` takes a name in `columns` or an array. An array
  has one value per cell, or the 3D shape `(nz, ny, nx)` on a regular model.
- A density of zero or NaN marks air. Air blocks carry no tonnes and get no precedence arcs.

A mesh topography must be in metres and cover the pit. A `mesh` dict is enough there, for example
`{"kind": "mesh", "coords": corners, "triangles": tris}`, as the
[pit design example](examples/07-pit-design.md) does.

## The grid rule

- `origin` is the minimum corner of cell `(0, 0, 0)`, not its centroid. The first centroid is
  `origin + 0.5 * size`. If you stored the first centroid, subtract half a cell from it.
- The linear index runs x fastest: `p = ix + nx * (iy + ny * iz)`.
- A 3D array of a regular model is C-contiguous with shape `(nz, ny, nx)`, so `a.ravel()` gives the
  linear order and `values.reshape(nz, ny, nx)` indexes `[iz, iy, ix]`.

Every per-block array that mineplanning returns (`BlockValuation.value`, `PitResult.mask`,
`NestedShellsResult.shell_of_block`, `PushbackResult.phase_of_block`, `DesignedPit.block_fractions`
and the rest) follows the same linear order, one value per cell of the model.

## What mineplanning writes

| Kind | Class | Returned by |
| --- | --- | --- |
| `table` | `Table` | `PitResult.to_table`, `NestedShellsResult.to_table`, `PushbackResult.by_phase`, `by_bench` and `by_panel`, `evaluate_pit_reserves`, `StopeCandidatePool.to_table`, `StopeSelectionResult.by_stope`, `by_level` and `by_domain`, `DevelopmentLayout.segments` and `by_level`, `PitReconciliation.by_bench`, `summary` and `sectors`, `pit_panels`, `SlopeCheckResult.by_sector` |
| `mesh` | `Mesh` | `DesignedPit.to_surface`, `DesignedDump.to_surface`, `StopeSelectionResult.to_solids`, `DevelopmentLayout.to_tunnel_mesh` |
| `polylines` | `Polylines` | `DesignedPit.to_polylines` and `ramp_centreline`, `DevelopmentLayout.to_polylines` |

The dicts these classes return:

- `table`: `columns` (name to a read-only 1D NumPy array, all of one length) and `units`.
  `crs` and `length_unit` are `None`. A `Table` also exposes `column_names`, `table["name"]`,
  `__arrow_c_stream__`, and `to_pandas()`, `to_polars()` and `to_pyarrow()`, each of which imports
  its library only when you call it.
- `mesh`: `coords` `(n, 3)` float64 and `triangles` `(m, 3)` vertex indices, with empty vertex and
  face columns. Solids (pit and dump surfaces, stope solids, tunnels) are
  closed and wound outward, so `Mesh.volume` is the enclosed volume.
- `polylines`: `coords` `(n, 3)`, `part_offsets` (start of each part, then the vertex count),
  `feature_offsets` (start of each feature in parts, then the part count), `closed` (one flag per
  part) and `columns` (one value per feature).

## Handoff to scheduling

minescheduling reads what mineplanning writes and imports nothing from it. A schedule needs the
blocks or panels, their tonnes and values, and the order they can come out in:

- the reserve tables above, kind `table`;
- precedence arcs as `(n, 2)` integer arrays of `(successor, predecessor)` pairs:
  `DevelopmentLayout.precedence_arcs` over headings and stopes, and for blocks the `arcs` that
  `PrecedenceGraph.to_json()` holds next to `n_nodes`;
- stope solids and development layouts, kinds `mesh` and `polylines`.

A schedule's expected extraction time per block comes back through `select_pushbacks(...,
extraction_time=...)`, and its phase assignment through `evaluate_pit_reserves`.
