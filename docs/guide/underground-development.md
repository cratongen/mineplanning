# Underground development and graded Dubins paths

Selected stopes need a way in. `dubins_path_2d` and `dubins_path_3d` find the shortest drive between two poses under a turning radius and a gradient limit, `design_underground_development` uses them to lay out a decline, level accesses and ore drives, and `optimize_stopes_with_development` feeds the cost of that development back into stope selection. `locate_shaft_and_orepass` and `npv_access_junction` site a shaft, an orepass and an access junction at mine scale.

## Planar Dubins paths

`dubins_path_2d(start, end, min_radius_m=25)` takes two plan poses `(x, y, azimuth_deg)`
with azimuths clockwise from north and returns the shortest curve of turning radius at
least `r` between them. The solver converts azimuths to counter-clockwise headings
`psi = pi/2 - az`, rotates the chord onto the x axis, and evaluates all six words
`LSL`, `LSR`, `RSL`, `RSR`, `RLR`, and `LRL` (L turns counter-clockwise) in the
normalised form of Shkel and Lumelsky (2001). Every angle comes from the four-quadrant
`atan2`. A form that uses `atan(y / x)` and drops a word when `x <= 0` misses short
paths; at a chord of one turning radius it returns a longer path on 420 of 5,476 heading
pairs in the test sweep. A squared length or cosine discriminant in `[-1e-10, 0)` counts
as zero, so tangent boundary cases keep their word. The result is a `DubinsPath3D` with
zero climb.

## Graded paths

`dubins_path_3d(start, end, min_radius_m=25, max_gradient=1/7, tunnel_width_m=0)` adds
elevation to both poses, `(x, y, z, azimuth_deg)`, and keeps the inside wall of every
curve at or below `max_gradient`. On an arc of centreline radius `R` the inside wall has
radius `R - W/2`, so the centreline grade there is `g (R - W/2) / R`. A word of plan length
`L(R)` and turning angle `theta(R)` can therefore climb at most

$$\Delta z_{\max}(R) = g \left(L(R) - \tfrac{W}{2}\,\theta(R)\right)$$

and the shortest grade-feasible plan length is `L* = |dz| / g + (W/2) theta`. The solver
follows the three altitude cases of Chitsaz and LaValle (2007), reported in
`altitude_case`:

- `"low"`: the shortest planar word at radius `r` climbs enough. Every piece runs at the
  same fraction `|dz| / dz_max(r)` of its allowed grade.
- `"high"`: the excess climb needs at least one full turn. The path inserts
  `k = floor(excess / (2 pi g (r - W/2)))` full loops of radius
  `R_l = W/2 + excess / (2 pi k g)`, which lies in `[r, 2r - W/2)`, at the start pose
  (`loops_at="end"` puts them before the end pose). A loop returns to its own pose, so
  neither end moves.
- `"medium"`: less than one loop of excess. The solver scans the radius of each word in
  1% steps from `r` to `50 r` and bisects the first bracket where `dz_max(R) = |dz|`
  while the word's arcs change continuously. When no word brackets the climb, it adds a
  detour arc of radius `r` and angle `phi` at the start (or the end) and bisects `phi` so
  the detour plus the shortest word from its end climbs `|dz|` at full grade.
- `"fallback_loop"`: neither medium search closes. The path adds one loop of radius `r` at
  a reduced grade, so its plan length exceeds `L*`.

Outside the fallback the plan length equals `max(L, L*)`, with `L` the shortest planar
length at `r` (`shortest_planar_length_m`). `segments` lists every piece as
`(turn, plan_length_m, radius_m, gradient)`; `points` samples the centreline every
`sample_step_m` and always includes both ends. In the 400 seeded pose pairs of the
acceptance test none falls back.

## Development layout

`DevelopmentRules` holds the portal pose, the radius and grade limits, the stope standoff,
the footwall drive offset, a rectangular `(width, height)` profile and a cost per metre for
the decline, the level accesses, and the ore drives, and the sample step for clearance
checks. `design_underground_development(framework, selection, rules)` lays out:

1. **Plan frame.** `s` is the strike direction and `f` the horizontal footwall
   direction: `-w` of a planar framework, or the negated mean horizontal section normal of
   the selected stopes on a model-derived one.
2. **Ore drives.** Each level with selected stopes gets a drive at
   `footwall_drive_offset_m` beyond the most footwall-ward point of its stopes (core and
   skins), at the stope floor plus half the drive height, running along strike over the
   level's full stope span from a tee at the span midpoint. Ore drives sit inside the
   standoff by design and are exempt from it.
3. **Access junctions.** Each level's crosscut junction sits at
   `max(stope_standoff_m, footwall_drive_offset_m)` beyond the stopes at the span midpoint,
   pushed further into the footwall until the exact point-to-solid distance reaches the
   standoff. A straight connector joins the junction to the drive tee.
4. **Decline.** The decline spirals about a fixed plan point outside the orebody. It visits
   the levels in order of elevation distance from the portal, with one graded Dubins leg
   per level that ends heading along strike; full loops, when needed, sit at the end of a
   leg and turn toward the footwall. A graded access runs from each leg's end to the
   level's junction, arriving heading toward the orebody.
5. **Standoff.** The library samples every decline and access centreline every
   `sample_step_m` and measures the exact distance from each sample to every stope part
   (core and skin parallelepipeds). While any sample comes closer than the standoff, the
   decline axis moves into the footwall by the deficit plus 1 m and every leg and access is
   solved again. A portal inside the standoff, or 1,000 moves without success, raises
   `InvalidInput`.

Every heading keeps its exact endpoints: `segment_geometry(i)` returns the start pose and
pieces, and integrating them lands on the next heading's start.

### Outputs

- `segments` (protocol kind `table`): one row per heading with `kind` (0 decline, 1 access,
  2 ore drive), `level`, network nodes, 3D and plan lengths, profile and area, swept volume,
  cost, end points, maximum centreline and inside-wall grades, minimum turn radius, and
  minimum sampled stope clearance.
- `by_level`: metres and costs by heading kind per level. The opening cost of a level is
  its decline leg plus its access; the ore drive cost appears separately in `total_cost`.
- `precedence_arcs`: `(successor, predecessor)` pairs over nodes `0..D-1` for headings
  and `D + k` for the `k`-th selected stope. Each decline leg follows the previous one,
  each access its leg, each connector its access, each drive piece its feeder, and each
  stope the drive pieces that overlap its strike range. `dev_precedence_arcs` and
  `dev_to_stope_arcs` give the two parts separately.
- `to_polylines()` returns the sampled centrelines as protocol kind `polylines`, one part
  per heading, with `segment_id`, `kind`, `level`, and `length_m` per feature.
- `to_tunnel_mesh()` sweeps each profile along its centreline, perpendicular to the 3D
  tangent with a horizontal width, into one closed shell per heading. The shells overlap
  where headings meet, so the mesh volume is `sum(length x area)` up to the sampling error,
  not the excavated rock volume.

## Level cost feedback

`optimize_stopes_with_development` runs `select_stopes` without level costs, lays out
development for the selection, and merges each level's opening cost into a running table.
A level that a pass drops keeps the last cost it was laid out with. The next pass selects
with that table. The loop stops when a selection repeats an earlier one or after
`max_iterations` re-selections, and returns `(selection, layout, passes)`: the pass with
the highest net value (selected stope values minus the opening costs of its own layout),
its layout (`None` when nothing pays), and one `FeedbackPass` per pass.

## Example

The shortest flat path between two poses 50 m apart, with a 25 m turning radius:

```python
import mineplanning as mp

flat = mp.dubins_path_2d((0.0, 0.0, 90.0), (40.0, 30.0, 270.0), min_radius_m=25.0)
print(flat)
```

```text
DubinsPath3D(word="RSL", altitude_case="low", planar_length_m=124.905, loop_count=0)
```

The same poses with the end 60 m lower and a gradient limit of 1 in 7. The climb, not the plan geometry, sets the length, so the path adds a loop:

```python
path = mp.dubins_path_3d(
    (0.0, 0.0, 0.0, 90.0), (40.0, 30.0, -60.0, 270.0), min_radius_m=25.0, max_gradient=1 / 7
)
print(f"{path.word} {path.altitude_case}: plan {path.planar_length_m:.2f} m, {path.loop_count} loops")
print(f"60 m of drop at 1 in 7 needs {60 * 7} m of plan length")
```

```text
RSL high: plan 420.00 m, 1 loops
60 m of drop at 1 in 7 needs 420 m of plan length
```

The full script, with its checks and printed output, is on the [Underground development](../examples/06-underground-development.md) example page. It lays out the decline, accesses and drives for selected stopes and runs the cost feedback.

## Shaft, orepass and access junction

Two functions place strategic access before any graded design.

`locate_shaft_and_orepass` sites a vertical hoisting shaft and an orepass for a mine on one
or more declines, after Volz, Brazil and Thomas (AASMP ch. 34). You give the plan position,
elevation, decline and life-of-mine tonnes of every decline access point, a standoff line the
shaft must sit on, and cost rates. The function tries every haul level `L1`, every top
tipping level `L3 > L1` and every intermediate tipping level `L1 < L2 < L3`. In each tuple,
ore travels along its own decline to the cheapest tipping level that decline reaches, and the
level drives form a star: each decline access on a tipping level joins the orepass `x` with
weight `d + h t` per metre, and the orepass joins the shaft with weight `d + h sum(t)`. The
shaft sits at the foot of the perpendicular from `x` on the standoff line, so the drive cost
`sum_i w_i |x - p_i| + w_6 dist(x, l)` is convex in `x`. A Weiszfeld iteration minimises it,
with a Newton step in place of a Weiszfeld step whenever the Newton step costs less, and an
exact optimality test on the kinks at the access points and on the line. The shaft, orepass,
decline haulage and drive costs add up per tuple, and the cheapest tuple wins.
`candidates` keeps every tuple, and `tunnels` lists the drives of the winner with their
tonnes, which sum to the ore mined.

`npv_access_junction` places the junction of one access to two drawpoints that maximises NPV
under continuous discounting, after Sirinanda et al. (AASMP ch. 35). The trunk from the
breakout point goes first, then both branches at once. The vertex tests run first; otherwise
a fixed-point iteration on two angles at the junction solves the discount equations. Each step
puts the junction on the two circles that see the triangle's sides under those angles, which
replaces the source's arcsine form. The function raises `SolverError` when the fixed point
leaves the triangle or is worth less than a vertex.

Neither method holds a gradient or curvature limit: drives and links are straight segments.
The ch. 35 case-study coordinates do not reproduce its own Tables 1 and 3, so the tests check
the junction against a grid search and the mining-kb check, not against the printed numbers.
With the printed points at 10% a year the optimum is the drawpoint at (800, 800, 0).

```python
j = mp.npv_access_junction(
    (0.0, 0.0, 0.0), (900.0, 500.0, 0.0), (1000.0, -300.0, 0.0),
    value_1=60e6, value_2=40e6, cost_per_m=6000.0, advance_m_per_year=1560.0, discount_rate=0.10,
)
print(j.case, [round(float(v), 1) for v in j.junction], f"NPV {j.npv:,.0f}")
```

```text
interior [599.7, 94.8, 0.0] NPV 83,659,744
```

## References

- Dubins, L. E. (1957). On curves of minimal length with a constraint on average
  curvature, and with prescribed initial and terminal positions and tangents. *American
  Journal of Mathematics*, 79(3), 497-516.
- Shkel, A. M., and Lumelsky, V. (2001). Classification of the Dubins set. *Robotics and
  Autonomous Systems*, 34(4), 179-202.
- Chitsaz, H., and LaValle, S. M. (2007). Time-optimal paths for a Dubins airplane.
  *Proceedings of the 46th IEEE Conference on Decision and Control*, 2379-2384.
- Volz, R., Brazil, M., and Thomas, D. A. Strategic optimisation of a vertical hoisting shaft
  in the Callie underground mine. AASMP ch. 34, 591-605.
- Sirinanda, K. G., Brazil, M., Grossman, P. A., Rubinstein, J. H., and Thomas, D. A.
  Strategic underground mine access design to maximise the net present value. AASMP ch. 35,
  607-624.
