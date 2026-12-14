# M7: Parametric Pit and Dump Design and Shell-Versus-Design Reconciliation

> **Implementation status (done).** The shipped design differs from this note
> in these points: offsets run the time-ordered wavefront of this note, and with
> unequal segment distances the result is also joined with each segment's swept
> strip and round end pieces; booleans snap-round to an extent-rebased integer
> grid (Hobby snap rounding, exact ray classification); `RampRule` takes
> `min_turn_radius_m`, `switchback_radius_m`, `switchback_graded`, and
> `switchback_azimuths_deg`, and each ramp ends on a Dubins exit road to its
> exit pose (flat at the rim, or on the ground with a topography); segment wall
> azimuths come from the chord one block either side of each segment; pit
> surfaces are a height field over the top crest region: the ramp road is a
> ladder of station cross-sections with both road edges as constrained edges,
> the road wins where it crosses the strings, and the faces between strings and
> road edges triangulate with ear clipping plus Lawson flips;
> topography clipping runs through `wireframes` or an in-house triangle clipper;
> draped dumps take berm setbacks and `to_surface` builds a height-field solid;
> reconciliation is `DesignedPit.reconcile` returning a `PitReconciliation` of
> `by_bench`, `summary`, and `sectors`, and `pit_panels` builds bench-phase
> panels. Since L08 the bench height comes from the slope table when its rows
> share one, blocks need not align with benches (each block sums its exact plan
> shares over the bench prisms it crosses, weighted by height, instead of a
> `4 x 4 x 4` sub-grid), and `ramp_volume_straight`,
> `ramp_volume_constant_radius` and `ramp_volume_pappus` give screening
> estimates, with `DesignedPit.ramp_slice_volumes` for switchbacks and
> overlapping runs. Since L09 the kernel clips open paths against a ring
> (`clip_polyline`, every kept piece in path order rather than only the first),
> `clean_string` cuts the loops of open strings in step 3, and step 7 smoothing
> is the `smooth` option of `clean_string`; step 8 re-checks the smoothed string
> for self-crossings (the pit validator does not run on a bare string).

## 1. Purpose and User-Facing Workflow

Milestone 7 delivers full parametric open-pit and waste-dump design in `crates/design` (`mineplanning-design`), following the owner's 2026-11-19 decision:
1. **2D time-parametrized wavefront offset and integer Clipper-style plan boolean kernel**: offsets closed bench polygons (with per-segment distances $d_j$ and mitre, round, or square joins) and open strings (with butt ends), processes edge-collapse, split, and vanish events in time order, performs extent-rebased 64-bit integer polygon booleans (`NonZero` winding rule), and runs the 8-step string cleanup pipeline.
2. **Parametric bench, face, berm, and spiral/switchback haul ramp generator (`design_pit`)**: expands a target pit shell or pushback phase bench by bench into horizontal toe and crest strings (`BenchString`), splitting segments at geotechnical domain contacts and querying the shared `SlopeSectorTable`. Traces inside-edge gradient-controlled spiral or switchback haul ramps (with single-lane bottom bench tapers and Dubins switchbacks), iterating wall projection and ramp retracing to fixed-point convergence.
3. **Closed triangulated pit surface (kind `mesh`), pinned strings, and replayable `DesignRecipe`**: builds the constrained Delaunay triangulated pit surface through all toe, crest, and ramp strings and clips it against surface topography via `wireframes`. Records every generator and user-edit step in a `DesignRecipe` so users can pin, move, insert, or delete string vertices or override segment angles/berms and regenerate the pit deterministically.
4. **Dump and stockpile repose-cone projection (`design_dump`)**: projects non-horizontal dump toe footprints upward and inward in lifts using the exact per-vertex repose-cone Minkowski envelope and frustum capacity integration.
5. **Shell-versus-design reconciliation (`DesignedPit.reconciliation`)**: computes exact block inclusion fractions $f_b \in [0, 1]$ per bench, decomposes the variance between the target shell and the designed pit into ramp tonnage ($\Delta\text{ramp}$) and bench/berm discretization tonnage ($\Delta\text{discretization}$), and outputs designed bench-phase panels $\pi_{k,z}$ as a protocol `table` for `minescheduling`.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from mineplanning import EconomicModel, PitResult, PushbackResult, SlopeSectorTable, ValidationReport

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table, Mesh, Polylines: values this library returns (kinds "table", "mesh", "polylines").

class RampRule:
    def __init__(
        self,
        *,
        exit_point: tuple[float, float, float],
        exit_azimuth_deg: float,
        width_m: float,
        max_gradient: float = 0.10,
        clockwise: bool = True,
        single_lane_width_m: float | None = None,
        single_lane_benches: int = 0,
        switchback_radius_m: float = 25.0,
        switchback_graded: bool = False,
        switchback_azimuths_deg: Sequence[float] | None = None,
    ) -> None: ...
    @property
    def width_m(self) -> float: ...
    @property
    def max_gradient(self) -> float: ...
    @property
    def clockwise(self) -> bool: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> RampRule: ...

class BenchString:
    @property
    def bench(self) -> int: ...
    @property
    def elevation_m(self) -> float: ...
    @property
    def kind(self) -> Literal["toe", "crest"]: ...
    @property
    def coords(self) -> NDArray[np.float64]: ...        # shape (n, 3)
    @property
    def sector(self) -> NDArray[np.uint16]: ...
    @property
    def domain(self) -> NDArray[np.uint32]: ...
    @property
    def pinned(self) -> NDArray[np.bool_]: ...

class DesignRecipe:
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DesignRecipe: ...

class DesignedPit:
    @property
    def strings(self) -> tuple[BenchString, ...]: ...
    @property
    def ramp_stations(self) -> tuple[Table, ...]: ...
    @property
    def recipe(self) -> DesignRecipe: ...
    @property
    def by_bench(self) -> Table: ...                 # shell vs design reconciliation per bench
    @property
    def summary(self) -> Table: ...                  # total pit reconciliation + achieved OSA per sector
    @property
    def panels(self) -> Table: ...                   # bench-phase panels for minescheduling
    @property
    def block_fractions(self) -> NDArray[np.float64]: ... # shape (N,), f_b in [0, 1]
    @property
    def validation(self) -> ValidationReport: ...
    def to_surface(self) -> Mesh: ...                # kind "mesh" (closed/clipped pit surface)
    def to_polylines(self) -> Polylines: ...         # kind "polylines" (toes, crests, ramp edges)
    def with_pinned_vertices(
        self,
        *,
        bench: int,
        kind: Literal["toe", "crest"],
        vertex_indices: Sequence[int],
        new_coords: NDArray[np.float64],
    ) -> DesignedPit: ...
    def with_segment_override(
        self,
        *,
        bench: int,
        segment_index: int,
        face_angle_deg: float | None = None,
        berm_width_m: float | None = None,
    ) -> DesignedPit: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DesignedPit: ...

class DesignedDump:
    @property
    def strings(self) -> tuple[BenchString, ...]: ...
    @property
    def volume_m3(self) -> float: ...
    @property
    def lift_count(self) -> int: ...
    def to_surface(self) -> Mesh: ...                # kind "mesh"
    def to_polylines(self) -> Polylines: ...         # kind "polylines"
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DesignedDump: ...

def design_pit(
    model: BlockModel | Grid,
    slopes: SlopeSectorTable,
    econ: EconomicModel,
    *,
    domain: NDArray[np.int32] | NDArray[np.uint32] | str = "domain",
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    shell: PitResult | None = None,
    pushbacks: PushbackResult | None = None,
    phase: int | None = None,
    ramps: Sequence[RampRule] = (),
    topography: Mesh | None = None,                  # kind "mesh", or None
    min_floor_width_m: float = 30.0,
    revenue_factor: float = 1.0,
) -> DesignedPit: ...

def replay_pit_design(
    recipe: DesignRecipe,
    model: BlockModel | Grid,
    slopes: SlopeSectorTable,
    econ: EconomicModel,
    *,
    domain: NDArray[np.int32] | NDArray[np.uint32] | str = "domain",
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    topography: Mesh | None = None,
) -> DesignedPit: ...

def design_dump(
    toe_coords: Polylines | NDArray[np.float64],
    *,
    repose_angle_deg: float | NDArray[np.float64],
    lift_height_m: float,
    berm_setback_m: float = 0.0,
    max_lifts: int | None = None,
    target_elevation_m: float | None = None,
    target_volume_m3: float | None = None,
    topography: Mesh | None = None,
) -> DesignedDump: ...
```

### 2.2 Short Usage Sketch

```python
import mineplanning as mp

# Continuing from M1 and M3: model, slopes, econ, upit
ramp = mp.RampRule(
    exit_point=(1250.0, 2380.0, 250.0),
    exit_azimuth_deg=90.0,
    width_m=28.0,
    max_gradient=0.10,
    clockwise=True,
    single_lane_width_m=16.0,
    single_lane_benches=2,
    switchback_radius_m=25.0,
)

designed = mp.design_pit(
    model,
    slopes,
    econ,
    shell=upit,
    ramps=[ramp],
    min_floor_width_m=30.0,
)
assert len(designed.validation.errors) == 0
reconcil = designed.by_bench.to_polars()
pit_mesh = designed.to_surface()  # kind "mesh"

# Edit and pin vertex 10 on bench 3 toe, then regenerate bench 4..top
edited = designed.with_pinned_vertices(
    bench=3,
    kind="toe",
    vertex_indices=[10],
    new_coords=designed.strings[6].coords[10:11] + [[2.0, 0.0, 0.0]],
)
replayed = mp.replay_pit_design(edited.recipe, model, slopes, econ)
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 2D Wavefront Offset, Integer Plan Booleans, and 8-Step Cleanup

1. **Variable-distance wavefront offset (`offset_closed`, `offset_open`)**:
   - Every horizontal closed ring is oriented counter-clockwise (positive signed area $\frac{1}{2}\sum_{j=0}^{n-1} (x_j y_{j+1} - x_{j+1} y_j) > 0$, closing edge included).
   - For directed segment $j$ from $\mathbf{p}_j$ to $\mathbf{p}_{j+1}$ with unit tangent $\mathbf{t}_j = (t_x, t_y) = (\mathbf{p}_{j+1} - \mathbf{p}_j) / \|\mathbf{p}_{j+1} - \mathbf{p}_j\|$, the outward (right-hand) unit normal is $\mathbf{n}_j = (t_y, -t_x)$ and the counter-clockwise perpendicular to $\mathbf{n}_j$ is $\mathbf{n}_j^\perp = (-n_{j,y}, n_{j,x}) = \mathbf{t}_j$. Segment $j$ moves outward by distance $d_j \ge 0$ to line $L_j(t) = \{ \mathbf{x} \mid \mathbf{n}_j \cdot (\mathbf{x} - \mathbf{p}_j) = t d_j \}$. At time $t = 1$, consecutive offset lines $L_{j-1}(1)$ and $L_j(1)$ (which both pass through $\mathbf{p}_j$ at $t = 0$) intersect at the mitre corner:
     $$\mathbf{v}_j(1) = \mathbf{p}_j + \frac{d_{j-1} \mathbf{n}_j^\perp - d_j \mathbf{n}_{j-1}^\perp}{\mathbf{n}_{j-1} \times \mathbf{n}_j}$$
     where $\mathbf{n}_{j-1} \times \mathbf{n}_j = n_{j-1,x} n_{j,y} - n_{j-1,y} n_{j,x}$. (Check: taking the dot product with $\mathbf{n}_{j-1}$ uses $\mathbf{n}_{j-1} \cdot \mathbf{n}_{j-1}^\perp = 0$ and $\mathbf{n}_{j-1} \cdot \mathbf{n}_j^\perp = \mathbf{n}_{j-1} \times \mathbf{n}_j$, giving $\mathbf{n}_{j-1} \cdot (\mathbf{v}_j(1) - \mathbf{p}_j) = d_{j-1}$; taking the dot product with $\mathbf{n}_j$ uses $\mathbf{n}_j \cdot \mathbf{n}_j^\perp = 0$ and $-\mathbf{n}_j \cdot \mathbf{n}_{j-1}^\perp = \mathbf{n}_{j-1} \times \mathbf{n}_j$, giving $\mathbf{n}_j \cdot (\mathbf{v}_j(1) - \mathbf{p}_j) = d_j$.)
   - An event priority queue processes wavefront topological changes in ascending time $t \in (0, 1]$:
     - **Edge event**: two adjacent vertex bisectors intersect at $t_e \le 1$, collapsing edge $j$; remove edge $j$ and recompute the new corner velocity from $L_{j-1}$ and $L_{j+1}$.
     - **Split event**: a reflex vertex hits a non-adjacent edge at $t_s \le 1$; split the polygon into two rings at the contact point.
     - **Vanish event**: a ring shrinks to $< 3$ vertices or zero area; drop it.
   - **Corner joins**: faces use `"mitre"` (truncated to a `"square"` bevel touching the radius-$d_j$ arc whenever the mitre length exceeds $2 d_j$, ensuring the offset is never inside the Minkowski sum and thus never steeper than face angle $\alpha_j$). Convex berm corners and dumps use `"round"` with $5^\circ$ arc steps.
2. **Extent-rebased 64-bit integer plan booleans**:
   - Subtract the bounding-box midpoint $(x_c, y_c)$ and scale coordinates to `i64` by $S = 2^{\lfloor \log_2(4 \cdot 10^8 / \text{extent}) \rfloor}$ so precision depends only on pit extent (sub-micrometre resolution on a 4 km pit) and never on UTM easting/northing magnitude.
   - Run Vatti/Clipper-style sweep-line polygon union, intersection, and difference with the `NonZero` winding rule.
3. **8-Step string cleanup pipeline**:
   Applied in fixed order after every offset or edit:
   1. Rebase to bounding-box centre.
   2. Merge consecutive vertices closer than $\epsilon_L = \max(10^{-4}\text{ m},\; 10^{-6} \cdot \text{extent})$.
   3. Resolve self-intersections: split closed rings at crossings, keeping loops whose orientation matches the ring and dropping inverted cusp loops; cut open paths at self-crossings keeping start-to-end.
   4. Merge segments shorter than $L_{\min} = 1.0$ m into their midpoint.
   5. Remove spike vertices with interior angle $< \gamma_{\min} = 15^\circ$.
   6. Simplify via Douglas-Peucker measuring perpendicular distance to the **finite chord segment** (never the infinite line, preserving end-spikes for step 5) at tolerance $0.1$ m.
   7. Optional centred Chaikin / uniform cubic B-spline smoothing on ramp edges (off for bench faces, zero duplicated vertices).
   8. Run the design validator.

### 3.2 Bench Face and Berm Projection and Inside-Edge Haul Ramp Insertion

1. **Bench snapping (Shield S9)**:
   Snap elevation $z$ to bench index $k$ by subtracting the grid origin $z_0$ first: $k = \lfloor ((z - z_0) + 10^{-9} H) / H \rfloor$, ensuring inclusive snapping at all elevation magnitudes.
2. **Domain-contact splitting and variable-distance projection**:
   On bench $k$, split the toe ring at every cell boundary where the geotechnical domain $\delta$ changes. For each segment $j$ in domain $\delta_j$ with outward normal azimuth $\theta_j$:
   - Query `slopes.face_parameters(delta_j, theta_j)` to obtain stepped face angle $\alpha_j$, bench height $H$, and solved berm width $B_j = \max\bigl(B_{\min},\; H(\cot\beta(\delta_j, \theta_j) - \cot\alpha_j)\bigr)$.
   - Face projection from `toe[k]` at $z_k$ to `crest[k]` at $z_k + H$ is the variable-distance plan offset with $d_j = H \cot\alpha_j$ (`join="mitre"`).
   - Berm projection from `crest[k]` to `toe[k+1]` at $z_{k+1} = z_k + H$ is the variable-distance plan offset with $d_j = B_j$ (`join="round"` on convex corners).
3. **Algorithm R (Iterative Ramp Tracing and Wall Projection)**:
   - **Inside-edge gradient control**: on a horizontal curve of centreline radius $R_c$ with current ramp width $W(s)$, the inside edge has radius $R_i = R_c - W(s)/2$ and is the steepest wheel path. Therefore the centreline gradient is scaled to:
     $$g_c(s) = g_{\max} \frac{R_c - W(s)/2}{R_c}$$
     so the inside edge climbs at exactly $g_{\max}$ (10% default). On straight runs ($\kappa = 0$), $g_c = g_{\max}$.
   - **Single-lane bottom taper**: on the lowest `single_lane_benches` benches ($n_1$), the ramp uses width $W_1 = \texttt{single\_lane\_width\_m}$ and tapers linearly to full dual-lane width $W$ over one bench of plan length ($H / g_{\max}$).
   - **Switchbacks**: placed where a wall run is shorter than $H / g_{\max}$ or at declared `switchback_azimuths_deg`, routed as a planar ($g = 0$, default) or graded Dubins turn of centreline radius $R_s \ge \texttt{switchback\_radius\_m}$.
   - **Never offset an inclined 3D string**: the inside and outside ramp edges are computed in 2D plan via `offset_open` at $\pm W(s)/2$ from the plan centreline, and their $z$ elevations are assigned from the station chainage table `z(s)`.
   - **Fixed-point convergence loop (at most 5 passes)**:
     1. Trace ramp centreline top-down from `exit_point` along the target shell bench outlines.
     2. Project pit walls bottom-up from the minimum-width-opened floor `toe[0]` (`k = 0 .. n_z - 1`), unioning the ramp footprint polygon (`toe[k+1] = boolean_union(toe[k+1], ramp_footprint[k+1])`) so the wall above the ramp steps out by effective width $W_{\text{eff}} = W(s) - B_j$.
     3. Re-trace the ramp centreline on the newly projected bench strings.
     4. Stop when the maximum station displacement between consecutive passes is $\le 0.5$ m; if pass 5 still moves $> 0.5$ m, raise `SolverError` ("ramp retrace did not converge within 0.5 m in 5 passes").

### 3.3 Triangulated Surface (kind `mesh`), Pinned Strings, and Dump Projection

1. **Constrained Delaunay pit surface and topography clipping**:
   Each bench face band (between `toe[k]` and `crest[k]`) and each berm/ramp band (between `crest[k]` and `toe[k+1]`) plus the pit floor `toe[0]` is triangulated via `wireframes_build` constrained Delaunay triangulation into a manifold 3D surface (protocol kind `mesh`). When `topography` (kind `mesh`) is supplied, `wireframes_boolean::clip_by_surface` trims the top bench faces along the exact daylight intersection polyline.
2. **Pinned strings and `DesignRecipe` replay**:
   Every step (`FloorOpen`, `FaceOffset`, `BermOffset`, `RampCut`, `Cleanup`, `PinVertices`, `SegmentOverride`) is serialized in `DesignRecipe`. When a user pins vertices on bench $k_0$, `replay_pit_design` reproduces benches $0 \dots k_0$ with the pinned vertex coordinates locked and re-projects benches $k_0 + 1 \dots \text{top}$ upward from the modified ring, running the validator after regeneration.
3. **Dump and stockpile repose-cone envelope (`design_dump`)**:
   For a 3D dump toe ring (whose vertices $(x_i, y_i, z_i)$ may sit at varying elevations on topography) and per-vertex repose angle $\alpha_{r,i}$:
   - At target lift top elevation $z_t$, each vertex $i$ casts an inward horizontal circle of radius $r_i = |z_t - z_i| \cot\alpha_{r,i}$, connected by inner common tangent lines and cleaned by the plan boolean kernel to form the exact Minkowski repose envelope.
   - Lift volume between horizontal lift polygons of areas $A_1, A_2$ and height $h_\ell$ is integrated by the exact prismoidal frustum formula:
     $$V_\ell = \frac{h_\ell}{3}\bigl(A_1 + A_2 + \sqrt{A_1 A_2}\bigr)$$

### 3.4 Shell-Versus-Design Reconciliation and Ramp Tonnage

1. **Block inclusion fractions $f_b$**:
   When block height $\Delta z$ equals bench height $H$ and aligns with the bench grid, the designed prism on bench $k$ has cross-section polygon $P_k$ at mid-bench elevation $z_k + H/2$, and each block $b$ on bench $k$ has exact 2D area intersection fraction:
   $$f_b = \frac{\operatorname{area}(\text{footprint}_b \cap P_k)}{\Delta x \Delta y} \in [0, 1]$$
   When blocks do not align vertically with benches, `wireframes_query::block_fractions` (or a $4 \times 4 \times 4$ sub-grid when `topography` is open) evaluates $f_b$.
2. **Exact variance split ($\Delta\text{ramp}$ and $\Delta\text{discretization}$)**:
   During `design_pit`, the generator also evaluates the no-ramp baseline fractions $f_b^{\text{no\_ramp}}$ from the walls projected from the same floor without cutting the ramp footprints:
   $$T(\text{shell}) = \sum_{b \in \text{shell}} \rho_b V_b, \qquad T(\text{no\_ramp}) = \sum_{b=0}^{N-1} f_b^{\text{no\_ramp}} \rho_b V_b, \qquad T(\text{design}) = \sum_{b=0}^{N-1} f_b \rho_b V_b$$
   $$\Delta T_{\text{discretization}} = T(\text{no\_ramp}) - T(\text{shell}), \qquad \Delta T_{\text{ramp}} = T(\text{design}) - T(\text{no\_ramp})$$
   By construction, on every bench $k$ and for the total pit:
   $$T(\text{shell}) + \Delta T_{\text{discretization}} + \Delta T_{\text{ramp}} = T(\text{design})$$
   holds identically for rock tonnes, ore tonnes, waste tonnes, contained metal, and net economic value.

## 4. Data Structures and Rust Crate / Module Layout

```text
crates/design/
└── src/
    ├── lib.rs
    ├── dubins.rs           # (M6)
    ├── underground.rs      # (M6)
    ├── wavefront.rs        # 2D variable-distance wavefront offset (mitre, round, square, open butt)
    ├── boolean2d.rs        # Extent-rebased i64 Clipper-style plan polygon booleans & open-path clip
    ├── cleanup.rs          # 8-step polyline cleanup (rebase, dup, self-intersect, short, spike, DP, smooth)
    ├── pit_design.rs       # RampRule, BenchString, Algorithm R, wireframes CDT surface & daylight clip
    ├── dump_design.rs      # Repose-cone envelope, frustum volume integration, target capacity rollback
    ├── recipe.rs           # DesignRecipe, pinned vertices, segment overrides, deterministic replay
    ├── validator.rs        # 10-check design validator (face angle, berm, gradient, width, radius, floor)
    └── reconciliation.rs   # Exact 2D/3D block fractions, shell vs no-ramp vs design variance split, panels
```

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m7_parametric_pit_and_reconciliation.py`

1. **`test_wavefront_offset_booleans_and_cleanup_invariants`**:
   - Convex polygon outward mitre offset area equals $A + P d + d^2 \sum \tan(\varphi_i / 2)$ within $10^{-6}$ relative error; round join area equals $A + P d + \pi d^2$ within $10^{-5}$ relative error; inward offset of rectangle $a \times b$ equals $(a - 2d)(b - 2d)$ and vanishes at $d \ge b/2$.
   - Open-path left offset of $(0,0)\to(2,0)\to(2,2)$ at $d = 1$ gives $(0,1)\to(1,1)\to(1,2)$ within $10^{-9}$.
   - Segment-metric Douglas-Peucker retains a 5 m end-spike that infinite-line DP erroneously drops; bench snapping is inclusive at elevations $10$, $1\,000$, $654\,320$, and $6\,543\,210$ m.
2. **`test_parametric_pit_with_spiral_ramp_zero_validation_errors_and_consistent_cone`**:
   - On a 4-sector variable-azimuth `SlopeSectorTable`, project a 10-bench pit without ramps and assert the top crest vertices lie on the exact M1 slope-cone boundary $\sum H \cot\beta(\theta)$ within $10^{-9}$ m across all four cardinal azimuths.
   - Insert a spiral haul ramp ($W = 28$ m, $W_1 = 16$ m on bottom 2 benches, $g_{\max} = 0.10$ inside-edge) with one flat switchback ($R_s = 25$ m). Assert `designed.validation.errors` is empty (zero face-angle, berm-width, ramp-width, turn-radius, or inside-gradient violations), inside-edge gradient on every curved ramp station satisfies $g_{\text{inside}} \le 0.1005$, and the closed surface `designed.to_surface()` is a valid `wireframes.Mesh`.
3. **`test_recipe_replay_bit_identity_and_pinned_vertex_regeneration`**:
   - Serialize `designed.recipe.to_json()`, deserialize, and call `replay_pit_design`; assert every `BenchString.coords` array matches the original design bit-for-bit (`np.array_equal`).
   - Pin and shift 3 toe vertices on bench 4 by $+3.0$ m outward; assert benches $0 \dots 3$ are unchanged, bench 4 retains the exact pinned coordinates, and benches $5 \dots 9$ re-project outward above the edit with zero face-angle violations.
4. **`test_shell_versus_design_reconciliation_mass_and_metal_balance`**:
   - **Mass and metal balance assertion**:
     - On a seeded 12-bench 3D block model (`seed=202607`), assert for every bench row $k$ in `designed.by_bench` and for the total row in `designed.summary`:
       $$|T_{\text{shell}, k} + \Delta T_{\text{discretization}, k} + \Delta T_{\text{ramp}, k} - T_{\text{design}, k}| \le 10^{-9} \max(1.0, T_{\text{design}, k})$$
       $$|M_{\text{shell}, k} + \Delta M_{\text{discretization}, k} + \Delta M_{\text{ramp}, k} - M_{\text{design}, k}| \le 10^{-9} \max(1.0, M_{\text{design}, k})$$
     - Assert the sum of bench rows in `designed.by_bench` equals the total pit row in `designed.summary` and equals $\sum_{b=0}^{N-1} f_b \rho_b V_b$ (and $\sum_b f_b \rho_b V_b g_b$ for metal) within $10^{-9}$ relative tolerance.
     - For `design_dump` on a $100 \times 100$ m square toe footprint with $\alpha_r = 37^\circ$ and zero setback, assert the sum of lift frusta matches the exact pyramid volume $s^2 h / 3$ within $10^{-6}$ relative error.

## 6. Published Benchmark Problems and References

1. **Straight Skeleton and Wavefront Polygon Offsetting**:
   - Aichholzer, O., Aurenhammer, F., Alberts, D., and Gartner, B. (1995). A novel type of skeleton for polygons. *Journal of Universal Computer Science*, 1(12), 752-761.
   - Held, M. (1998). Voronoi diagrams and offset curves of curvilinear polygons. *Computer-Aided Design*, 30(4), 287-300.
2. **Polygon Clipping and Polyline Simplification**:
   - Vatti, B. R. (1992). A generic solution to polygon clipping. *Communications of the ACM*, 35(7), 56-63.
   - Douglas, D. H., and Peucker, T. K. (1973). Algorithms for the reduction of the number of points required to represent a digitized line or its caricature. *Cartographica*, 10(2), 112-122.
3. **Automated Open-Pit Ramp and Bench Design**:
   - Morales, N., Parra, A., and Nancel-Penard, P. (2017). An integer linear programming model for optimizing open pit ramp design. *Proceedings of the 38th International Symposium on the Application of Computers and Operations Research in the Mineral Industry (APCOM 2017)*, Denver, Colorado.
   - Yarmuch, J. L., Brazil, M., Rubinstein, H., and Thomas, D. A. (2020). Optimum ramp design in open pit mines. *Computers & Operations Research*, 115, 104739 (received 2017, published 2020).
   - Morales, N., Nancel-Penard, P., and Espejo, N. (2023). Development and analysis of a methodology to generate operational open-pit mine ramp designs automatically. *Optimization and Engineering*, 24(2), 711-741 (published online 2022).

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **Elevation corruption from offsetting inclined 3D ramp strings**: applying a 2D plan offset directly to a 3D inclined polyline copies the source vertex's $z$ coordinate onto a normal-shifted $(x', y')$ station at a different chainage, distorting the roadbed cross-fall and gradient. Mitigation: the offset kernel refuses non-horizontal rings; ramp edges are offset in 2D plan and re-graded from the 1D chainage station table.
- **Ramp retracing oscillation near tight pit floors**: cutting a wide ramp into a small floor can shift the next bench's perimeter enough that the retraced switchback flips sides. Mitigation: Algorithm R damps station updates if displacement increases after pass 2, enforces a strict 5-pass convergence check at $0.5$ m tolerance, and raises an explicit `SolverError` naming the bench and station if the floor cannot accommodate the ramp.

### 7.2 Deliberately Left Out
- **Detailed civil road engineering**: cross-slope super-elevation, drainage ditches, safety berms/bunds, and curve widening are deliberately excluded per the owner's 2026-11-19 decision.
- **Interactive GUI digitizer**: `mineplanning` provides programmatic `with_pinned_vertices`, `with_segment_override`, and JSON `DesignRecipe` replay rather than a stateful GUI viewport.
