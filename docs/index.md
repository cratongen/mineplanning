# mineplanning

`mineplanning` (`import mineplanning as mp`) plans open-pit and underground
mines. A Rust core does the work and Python calls it. NumPy is the only
required dependency.

Release 0.1 covers the inputs every later step needs:

- `mp.evaluate_economics` routes each block to waste or to its best process
  destination and returns its value, tonnes, and contained and recovered metal.
- `mp.SlopeSectorTable` holds inter-ramp angles by geotechnical domain and
  wall azimuth, with cosine, linear, or stepped interpolation between knots.
- `mp.build_slope_precedence` turns that table into the arcs a pit must honour:
  each block points to the blocks above it that come out first.
- `mp.PrecedenceGraph` stores those arcs, rejects cycles, and computes the
  closure of any set of blocks.
- `mp.pseudoflow_max_closure`, `mp.solve_ultimate_pit`, and
  `mp.solve_nested_shells` find the smallest maximum-value pit with Hochbaum's
  pseudoflow algorithm, and warm-start it across a run of revenue factors to
  give nested shells.
- `mp.StopeFramework`, `mp.StopeRules`, and `mp.generate_stope_candidates`
  discretize underground veins into planar or model-derived normal lattices,
  apply footwall, hangingwall, roof, and floor dilution skins at block-model
  grades, and solve the section dynamic programme for candidate stope shapes.
- `mp.build_pillar_conflicts` and `mp.select_stopes` pick the most valuable set
  of stopes that keeps rib and sill pillars, with the in-house branch-and-bound
  solver, and report exact block-fraction reserves by stope, level, and domain.
  `mp.solve_lp` and `mp.solve_mip` expose the LP and MIP solvers directly.
- `mp.PushbackRules` and `mp.select_pushbacks` cut nested shells or a
  schedule's expected extraction times into tonnage-balanced phases, enforce
  minimum mining and pushback widths bench by bench while keeping every phase
  closed, and return reserve tables by phase, bench, and panel.
  `mp.evaluate_pit_reserves` tabulates any phase assignment the same way.
- `mp.dubins_path_2d` and `mp.dubins_path_3d` find the shortest curve between two
  poses under a turning radius and, in 3D, an inside-wall gradient limit.
  `mp.design_underground_development` lays out a graded decline, level accesses,
  and footwall ore drives that keep a standoff from the selected stopes, and
  `mp.optimize_stopes_with_development` feeds each level's development cost back
  into stope selection.
- `mp.check_pit_slopes` cuts sections normal to the walls of a designed pit and
  checks them with Morgenstern-Price, Spencer, Bishop, and Janbu limit equilibrium,
  with an optional Monte Carlo probability of failure. `mp.check_section_2d` and
  `mp.solve_gle_surface` work on one profile.

## Inputs

Pass any object whose `__minetypes__()` dict has kind `block_model` (regular
or masked) or `grid`, or a plain mapping with `origin`, `size`, `count` and
`columns`. `origin` is the minimum corner of cell `(0, 0, 0)`, the linear index
runs x fastest (`p = ix + nx * (iy + ny * iz)`), and a 3D column has shape
`(nz, ny, nx)`. A boitata `BlockModel` works as it is.

Columns come by name from the model or as arrays. Density is in t/m3 and
lengths in metres. A density of zero or NaN marks air.

## Install

```sh
pip install mineplanning
```
