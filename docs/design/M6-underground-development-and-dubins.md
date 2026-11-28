# M6: Underground Development Layout and Level Access Reserves

## 1. Purpose and User-Facing Workflow

Milestone 6 introduces `crates/design` (`mineplanning-design`) with the 2D and 3D gradient-constrained Dubins path engine and underground development layout generator:
1. **Planar and 3D graded Dubins path solver (`dubins_path_2d`, `dubins_path_3d`)**: evaluates all six Dubins words (`LSL`, `LSR`, `RSL`, `RSR`, `RLR`, `LRL`) using exact `atan2` trigonometry (avoiding negative-denominator branch drops) and lifts them to 3D with the Chitsaz-LaValle low, medium, and high altitude gradient cases so every path honours minimum turning radius $R_{\min}$ and inside-edge maximum gradient $g_{\max}$, has plan length equal to $\max(L_{\text{planar}}, L^*)$ (where $L^* = |\Delta z|/g_{\max}$ for centreline paths $W = 0$ and accounts for inside-edge curve grade reduction when tunnel width $W > 0$), and lands on the exact target 3D pose $(x, y, z, \theta)$.
2. **Underground decline, level access (crosscut), and footwall ore drive layout (`design_underground_development`)**: chains graded 3D Dubins segments from the surface portal (or existing shaft/decline tie-in) through level access waypoints in level order, enforcing geotechnical standoff $D_{\text{stand}}$ from all selected stope solids, routes crosscuts to the footwall horizon, and traces footwall ore drives at offset $D_{\text{drive}}$ past every selected stope on each level.
3. **Centreline (`polylines`) and tunnel solid (`mesh`) generation (via `wireframes`)**: exports centrelines as protocol kind `polylines`, extrudes tunnel cross-section profiles (arched or rectangular width $\times$ height) along the centrelines into closed `mesh` solids, and builds the underground precedence network (`P1` decline sequence, `P2` level access, `P3` ore drive before stope production) for `minescheduling`.
4. **Iterative level-cost feedback into stope selection**: computes total development advance metres and cost $C_\ell$ per level $\ell$, feeding $C_\ell$ back into M4's `select_stopes(..., level_opening_costs=...)` until the selected stope set converges.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from mineplanning import EconomicModel, MipSettings, ConflictGraph, StopeCandidatePool, StopeFramework, StopeRules, StopeSelectionResult

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table, Mesh, Polylines: values this library returns (kinds "table", "mesh", "polylines").

class DubinsPath3D:
    @property
    def word(self) -> Literal["LSL", "LSR", "RSL", "RSR", "RLR", "LRL"]: ...
    @property
    def altitude_case(self) -> Literal["low", "medium", "high", "fallback_loop"]: ...
    @property
    def planar_length_m(self) -> float: ...
    @property
    def total_3d_length_m(self) -> float: ...
    @property
    def turn_radius_m(self) -> float: ...
    @property
    def loop_count(self) -> int: ...
    @property
    def loop_radius_m(self) -> float | None: ...
    @property
    def max_centreline_gradient(self) -> float: ...
    @property
    def max_inside_gradient(self) -> float: ...
    @property
    def points(self) -> NDArray[np.float64]: ...        # shape (n, 3) sampled at step_m

class DevelopmentRules:
    def __init__(
        self,
        *,
        portal_pose: tuple[float, float, float, float],  # (x, y, z, azimuth_deg)
        min_radius_m: float = 25.0,
        max_gradient: float = 1.0 / 7.0,
        stope_standoff_m: float,
        footwall_drive_offset_m: float,
        decline_profile_m: tuple[float, float] = (5.5, 5.5),
        access_profile_m: tuple[float, float] = (5.0, 5.0),
        drive_profile_m: tuple[float, float] = (4.5, 4.5),
        decline_cost_per_m: float = 6500.0,
        access_cost_per_m: float = 5500.0,
        drive_cost_per_m: float = 4800.0,
        sample_step_m: float = 3.0,
    ) -> None: ...
    @property
    def min_radius_m(self) -> float: ...
    @property
    def max_gradient(self) -> float: ...
    @property
    def stope_standoff_m(self) -> float: ...
    @property
    def footwall_drive_offset_m(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DevelopmentRules: ...

class DevelopmentLayout:
    @property
    def segments(self) -> Table: ...
    @property
    def by_level(self) -> Table: ...
    @property
    def level_opening_costs(self) -> dict[int, float]: ...
    @property
    def precedence_arcs(self) -> NDArray[np.uint32]: ...      # shape (E_ug, 2) combined DAG
    @property
    def dev_precedence_arcs(self) -> NDArray[np.uint32]: ...  # shape (E_dev, 2): [succ_dev_idx, pred_dev_idx] for minescheduling
    @property
    def dev_to_stope_arcs(self) -> NDArray[np.uint32]: ...    # shape (E_acc, 2): [stope_idx, dev_idx] for minescheduling
    @property
    def min_stope_clearance_m(self) -> float: ...
    def to_polylines(self) -> Polylines: ...               # kind "polylines"
    def to_tunnel_mesh(self) -> Mesh: ...                  # kind "mesh"
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DevelopmentLayout: ...

def dubins_path_3d(
    start_pose: tuple[float, float, float, float],
    end_pose: tuple[float, float, float, float],
    *,
    min_radius_m: float = 25.0,
    max_gradient: float = 1.0 / 7.0,
    tunnel_width_m: float = 0.0,
    sample_step_m: float = 3.0,
) -> DubinsPath3D: ...

def design_underground_development(
    framework: StopeFramework,
    selection: StopeSelectionResult,
    dev_rules: DevelopmentRules,
) -> DevelopmentLayout: ...

def optimize_stopes_with_development(
    framework: StopeFramework,
    stope_rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    dev_rules: DevelopmentRules,
    econ: EconomicModel,
    model_or_density: BlockModel | Grid | NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    max_iterations: int = 5,
    mip: MipSettings | None = None,
) -> DevelopmentFeedback: ...  # (selection, layout or None, passes)
```

### 2.2 Short Usage Sketch

```python
import mineplanning as mp

# Continuing from M2 and M4: fw, rules, pool, conflicts, econ, model
dev_rules = mp.DevelopmentRules(
    portal_pose=(-120.0, -80.0, 120.0, 45.0),
    min_radius_m=25.0,
    max_gradient=1.0 / 7.0,
    stope_standoff_m=20.0,
    footwall_drive_offset_m=15.0,
    decline_cost_per_m=6500.0,
    access_cost_per_m=5500.0,
    drive_cost_per_m=4800.0,
)

sel, layout, passes = mp.optimize_stopes_with_development(
    fw,
    rules,
    pool,
    conflicts,
    dev_rules,
    econ,
    model,
    max_iterations=4,
)
print("Min stope clearance (m):", layout.min_stope_clearance_m)
dev_table = layout.by_level.to_polars()
centrelines = layout.to_polylines()  # kind "polylines"
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 Planar Dubins Words (All Six Words with `atan2`)

Given start pose $(x_0, y_0, \theta_0)$ and end pose $(x_1, y_1, \theta_1)$ with azimuths clockwise from north and minimum turning radius $r = R_{\min} > 0$:
1. Convert azimuths to counter-clockwise mathematical headings $\psi_0 = \frac{\pi}{2} - \theta_0 \frac{\pi}{180}$ and $\psi_1 = \frac{\pi}{2} - \theta_1 \frac{\pi}{180}$.
2. Let $\Delta x = x_1 - x_0$, $\Delta y = y_1 - y_0$, chord length $D = \sqrt{\Delta x^2 + \Delta y^2}$, normalized distance $d = D / r$, chord angle $\varphi = \operatorname{atan2}(\Delta y, \Delta x)$, and normalized local headings $\alpha = (\psi_0 - \varphi) \bmod 2\pi$, $\beta = (\psi_1 - \varphi) \bmod 2\pi$.
3. Evaluate all six candidate words $(t, p, q)$ in normalized radian/chord units (Dubins, 1957; Shkel and Lumelsky, 2001), accepting a word whenever its squared length or cosine discriminant satisfies $\text{disc} \ge -10^{-10}$ (clamping $\text{disc} \in [-10^{-10}, 0)$ to $0.0$ for boundary roundoff):
   - **LSL**:
     $$p^2 = 2 + d^2 - 2\cos(\alpha - \beta) + 2d(\sin\alpha - \sin\beta)$$
     $$\theta_c = \operatorname{atan2}\bigl(\cos\beta - \cos\alpha,\; d + \sin\alpha - \sin\beta\bigr)$$
     $$t = (-\alpha + \theta_c) \bmod 2\pi, \qquad q = (\beta - \theta_c) \bmod 2\pi$$
   - **RSR**:
     $$p^2 = 2 + d^2 - 2\cos(\alpha - \beta) + 2d(\sin\beta - \sin\alpha)$$
     $$\theta_c = \operatorname{atan2}\bigl(\cos\alpha - \cos\beta,\; d - \sin\alpha + \sin\beta\bigr)$$
     $$t = (\alpha - \theta_c) \bmod 2\pi, \qquad q = (-\beta + \theta_c) \bmod 2\pi$$
   - **LSR**:
     $$p^2 = -2 + d^2 + 2\cos(\alpha - \beta) + 2d(\sin\alpha + \sin\beta) \ge -10^{-10}$$
     $$p = \sqrt{\max(0, p^2)}, \qquad \theta_c = \operatorname{atan2}\bigl(-\cos\alpha - \cos\beta,\; d + \sin\alpha + \sin\beta\bigr) - \operatorname{atan2}(-2.0, p)$$
     $$t = (-\alpha + \theta_c) \bmod 2\pi, \qquad q = (-\beta + \theta_c) \bmod 2\pi$$
   - **RSL**:
     $$p^2 = -2 + d^2 + 2\cos(\alpha - \beta) - 2d(\sin\alpha + \sin\beta) \ge -10^{-10}$$
     $$p = \sqrt{\max(0, p^2)}, \qquad \theta_c = \operatorname{atan2}\bigl(\cos\alpha + \cos\beta,\; d - \sin\alpha - \sin\beta\bigr) - \operatorname{atan2}(2.0, p)$$
     $$t = (\alpha - \theta_c) \bmod 2\pi, \qquad q = (\beta - \theta_c) \bmod 2\pi$$
   - **RLR**:
     $$c_{\text{rlr}} = \frac{6 - d^2 + 2\cos(\alpha - \beta) + 2d(\sin\alpha - \sin\beta)}{8} \in [-1 - 10^{-10}, 1 + 10^{-10}]$$
     $$p = \bigl(2\pi - \arccos(\operatorname{clamp}(c_{\text{rlr}}, -1, 1))\bigr) \bmod 2\pi$$
     $$\theta_c = \operatorname{atan2}\bigl(\cos\alpha - \cos\beta,\; d - \sin\alpha + \sin\beta\bigr)$$
     $$t = \bigl(\alpha - \theta_c + \tfrac{1}{2}p\bigr) \bmod 2\pi, \qquad q = \bigl(\alpha - \beta - t + p\bigr) \bmod 2\pi$$
   - **LRL**:
     $$c_{\text{lrl}} = \frac{6 - d^2 + 2\cos(\alpha - \beta) - 2d(\sin\alpha - \sin\beta)}{8} \in [-1 - 10^{-10}, 1 + 10^{-10}]$$
     $$p = \bigl(2\pi - \arccos(\operatorname{clamp}(c_{\text{lrl}}, -1, 1))\bigr) \bmod 2\pi$$
     $$\theta_c = \operatorname{atan2}\bigl(\cos\beta - \cos\alpha,\; d + \sin\alpha - \sin\beta\bigr)$$
     $$t = \bigl(-\alpha + \theta_c + \tfrac{1}{2}p\bigr) \bmod 2\pi, \qquad q = \bigl(\beta - \alpha - t + p\bigr) \bmod 2\pi$$
4. Select the admissible word minimizing planar length $L(r) = r(t + p + q)$.
- **Numerical guard (Shield S1)**: using full four-quadrant `atan2(y, x)` for all six words eliminates the vendor `atan(y/x)` negative-denominator rejection defect.

### 3.2 3D Graded Dubins Path (Chitsaz-LaValle Low, Medium, High Altitude)

Given elevation change $\Delta z = z_1 - z_0$, maximum inside-edge gradient $g_{\max} > 0$, tunnel width $W \ge 0$, and minimum centreline radius $r = R_{\min} > W/2$:
1. **Inside-edge gradient adjustment on curves**:
   When a tunnel of width $W$ turns at centreline radius $R_c \ge r$, the inside wall has radius $R_i = R_c - W/2$, so an inside-edge gradient of $g_{\max}$ limits the centreline vertical gradient on curved segments to:
   $$g_{\text{curve}}(R_c) = g_{\max} \frac{R_c - W/2}{R_c}$$
   (When $W = 0$ or on straight segments, $g_{\text{curve}} = g_{\max}$.) For a planar Dubins word $(t, p, q)$ at turn radius $R_c$ with curved arc length $L_{\text{arc}}(R_c)$ (equal to $R_c(t + q)$ for `CSC` words or $R_c(t + p + q)$ for `CCC` words) and straight segment length $L_{\text{str}}(R_c)$ (equal to $R_c p$ for `CSC` words or $0$ for `CCC` words), the maximum vertical drop achievable at full inside-edge gradient $g_{\max}$ is:
   $$\Delta z_{\max}(R_c) = g_{\text{curve}}(R_c)\,L_{\text{arc}}(R_c) + g_{\max}\,L_{\text{str}}(R_c) = g_{\max}\!\left(L(R_c) - \frac{W}{2}\theta_{\text{turn}}(R_c)\right)$$
   where $\theta_{\text{turn}}(R_c) = L_{\text{arc}}(R_c) / R_c$ is the total turning angle in radians. Thus the minimum grade-feasible plan length for a word with turning angle $\theta_{\text{turn}}$ (plus $2\pi k$ if $k$ helical loops are inserted) is:
   $$L^* = \frac{|\Delta z|}{g_{\max}} + \frac{W}{2}\bigl(\theta_{\text{turn}} + 2\pi k\bigr)$$
   For centreline-referenced paths ($W = 0$), this reduces identically to $L^* = |\Delta z| / g_{\max}$.
2. **Three altitude regimes (Chitsaz and LaValle, 2007)**:
   Let $L = L(r)$ be the shortest planar Dubins length at radius $r$:
   - **Case 1: Low altitude ($\Delta z_{\max}(r) \ge |\Delta z|$, i.e. $L \ge L^*(k=0)$)**:
     Keep the planar Dubins path of length $L$. Scale vertical gradient uniformly by $\eta = |\Delta z| / \Delta z_{\max}(r) \le 1$ so straight segments run at $\eta g_{\max}$ and curved segments run at $\eta g_{\text{curve}}(r)$. Plan length is $L = \max(L, L^*)$.
   - **Case 2: High altitude ($\frac{|\Delta z| - \Delta z_{\max}(r)}{g_{\max}} \ge 2\pi(r - W/2)$)**:
     Keep the planar Dubins path of length $L$ and insert $k = \left\lfloor \frac{|\Delta z| - \Delta z_{\max}(r)}{2\pi g_{\max}(r - W/2)} \right\rfloor \ge 1$ full $360^\circ$ helical loops at the start pose (turning in the same sense as the first arc of the planar word) with enlarged loop radius:
     $$R_\ell = \frac{W}{2} + \frac{|\Delta z| - \Delta z_{\max}(r)}{2\pi k g_{\max}} \in [r,\; 2r - W/2)$$
     Because a full $360^\circ$ circle of radius $R_\ell \ge r$ returns to its exact start pose $(x_0, y_0, \psi_0)$ with curvature $1/R_\ell \le 1/r$ and achieves vertical change $2\pi R_\ell g_{\text{curve}}(R_\ell) = 2\pi g_{\max}(R_\ell - W/2)$, the total vertical change is $\Delta z_{\max}(r) + 2\pi k g_{\max}(R_\ell - W/2) = |\Delta z|$, the total plan length is $L + 2\pi k R_\ell = L^*$, and the end pose $(x_1, y_1, z_1, \psi_1)$ is hit at exact inside-edge gradient $g_{\max}$.
   - **Case 3: Medium altitude ($0 < |\Delta z| - \Delta z_{\max}(r) < 2\pi g_{\max}(r - W/2)$)**:
     Because $\Delta z_{\max}(R)$ is continuous and increasing in the turn radius $R \ge r$ on each fixed word family, scan $R$ upward from $r$ in geometric steps of $1\%$ ($R_{m+1} = 1.01 R_m$) up to $50 r$ to bracket an admissible word with $\Delta z_{\max}(R_m) \le |\Delta z| \le \Delta z_{\max}(R_{m+1})$, then bisect $R \in [R_m, R_{m+1}]$ to tolerance $10^{-11}$ (45 halvings) so $\Delta z_{\max}(R^*) = |\Delta z|$ (and $L(R^*) = L^*$).
     - If no bracket exists below $50 r$ (fewer than $2\%$ of random pose pairs, where start and end headings are nearly colinear), fall back to winding one full loop of radius $r$ (`altitude_case = "fallback_loop"`, plan length $L + 2\pi r > L^*$, inside-edge gradient $< g_{\max}$).

### 3.3 Waypoint Placement, Stope Standoff, and Iterative Level-Cost Feedback

1. **Footwall ore drives and level access waypoints**:
   For each level $\ell$ containing selected stopes:
   - Construct the footwall envelope polyline across the active strike span $[u_{\min}, u_{\max}]$ of selected stopes on level $\ell$, offset outward into the footwall by $D_{\text{drive}} = \texttt{footwall\_drive\_offset\_m}$ using the 2D open-path offset kernel.
   - Place the level access (crosscut) junction at the strike midpoint of the footwall drive at offset $D_{\text{stand}} = \texttt{stope\_standoff\_m}$ from the nearest stope solid boundary, and place the main decline waypoint for level $\ell$ further into the footwall at standoff $\ge D_{\text{stand}} + R_{\min}$ so the decline spiral never enters the stope keep-out zone (mined solid dilated by $D_{\text{stand}}$).
2. **Standoff verification and collision avoidance**:
   For each decline leg from level $\ell-1$ to level $\ell$, evaluate the 3D graded Dubins path and compute the minimum Euclidean distance from all sampled path points to all selected stope solids on levels $\ell-1$ and $\ell$. If any point violates $D_{\text{stand}}$, shift the level waypoint outward along the footwall normal by the deficit plus $1.0$ m and re-solve the Dubins leg until clearance $\ge D_{\text{stand}}$.
3. **Iterative level-cost feedback (`optimize_stopes_with_development`)**:
   - Pass 0: run M4 `select_stopes` with `level_opening_costs = None`.
   - Loop $i = 1 \dots \texttt{max\_iterations}$:
     - Run `design_underground_development` on the current selection.
     - For each level $\ell$, set $C_\ell$ to the cost of the decline leg reaching level $\ell$ plus the level $\ell$ crosscut access cost (`decline_cost_per_m * L_decline_leg + access_cost_per_m * L_access`).
     - Re-run `select_stopes` with `level_opening_costs = {l: C_l}`.
     - Stop as soon as `selected_ids` is unchanged from the previous pass.

## 4. Data Structures and Rust Crate / Module Layout

```text
crates/design/
├── Cargo.toml
└── src/
    ├── lib.rs
    ├── dubins.rs       # Pose2, Pose3, DubinsWord, dubins_2d, dubins_3d_graded (Chitsaz-LaValle)
    └── underground.rs  # DevelopmentRules, DevelopmentLayout, decline/access/drive builder, wireframes extrusion
```

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m6_underground_development.py`

1. **`test_planar_and_graded_dubins_400_seeded_poses`**:
   - Confirm textbook planar lengths: straight chord $D$, $90^\circ$ turn $\pi r / 2$, $180^\circ$ U-turn $\pi r$.
   - Across $400$ seeded 3D start/end pose pairs (`seed=202606`, $r = 25.0$ m, $g_{\max} = 1/7$):
     - Assert every generated path lands on the exact target $(x_1, y_1, z_1)$ within $10^{-7}$ m and target azimuth $\theta_1$ within $10^{-7}$ rad.
     - Assert curvature never exceeds $1/r + 10^{-9}$ and inside-edge gradient never exceeds $g_{\max} + 10^{-7}$.
     - For every non-fallback path ($\ge 95\%$ of the 400 pairs), assert `abs(path.planar_length_m - max(L_planar, abs(dz) / g_max)) < 1e-6`.
2. **`test_dubins_atan2_beats_guarded_atan`**:
   - Sweep the 5,476-pair heading grid and assert the `atan2` solver never returns a longer path than a negative-denominator-guarded `atan` implementation and is strictly shorter on at least 90 grid pairs.
3. **`test_development_standoff_and_precedence_dag`**:
   - On a 4-level selected stope model from M4, run `design_underground_development`:
     - Assert `layout.min_stope_clearance_m >= dev_rules.stope_standoff_m - 1e-6`.
     - Construct `mp.PrecedenceGraph(n_nodes, layout.precedence_arcs)` and assert Tarjan's SCC check confirms zero cycles and every stope production node has its ore drive, level access, and decline prefix in its transitive predecessor closure.
4. **`test_development_and_stope_reserves_mass_metal_balance`**:
   - **Mass and metal balance assertion**:
     - Run `optimize_stopes_with_development` on a 4-level vein deposit where the bottom level has a single marginal stope whose net value ($+\$120\text{k}$) is less than the decline+crosscut cost to reach that level ($-\$450\text{k}$).
     - Assert iteration 0 selects the bottom stope, iteration 1 drops the bottom level and converges in 2 passes, increasing net project value (stope value minus development cost).
     - Assert total development metres in `layout.by_level` equal the sum of individual segment lengths in `layout.segments` across `"decline"`, `"access"`, and `"ore_drive"` within $10^{-9}$ m, and total extruded tunnel volume in `layout.to_tunnel_mesh()` matches $\sum_{s} L_s A_s$ within $10^{-3}$ relative discretization tolerance.
     - Assert total selected stope rock tonnes and contained metal in `sel.by_level` equal the exact sum of `sel.by_stope` and match the exact `wireframes` block-fraction mass and metal extracted from the block model within $10^{-11}$ relative tolerance.

## 6. Published Benchmark Problems and References

1. **Dubins Curves and 3D Dubins Airplane Paths**:
   - Dubins, L. E. (1957). On curves of minimal length with a constraint on average curvature, and with prescribed initial and terminal positions and tangents. *American Journal of Mathematics*, 79(3), 497-516.
   - Shkel, A. M., and Lumelsky, V. (2001). Classification of the Dubins set. *Robotics and Autonomous Systems*, 34(4), 179-202.
   - Chitsaz, H., and LaValle, S. M. (2007). Time-optimal paths for a Dubins airplane. *Proceedings of the 46th IEEE Conference on Decision and Control (CDC)*, 2379-2384.
2. **Underground Decline and Network Optimization**:
   - Brazil, M., Lee, D. H., Rubinstein, J. H., Thomas, D. A., Weng, J. F., and Wormald, N. C. (2000). Network optimisation of underground mine design. *The Australasian Institute of Mining and Metallurgy (AusIMM) Proceedings*, 305(1), 57-65.
   - Brazil, M., Lee, D. H., Van Leuven, M., Rubinstein, J. H., Thomas, D. A., and Wormald, N. C. (2003). Optimising declines in underground mines. *Mining Technology (Transactions of the Institutions of Mining and Metallurgy: Section A)*, 112(3), 164-170.
   - Brazil, M., Grossman, P. A., Lee, D. H., Rubinstein, J. H., Thomas, D. A., and Wormald, N. C. (2008). Decline design in underground mines using constrained path optimisation. *Mining Technology (Transactions of the Institutions of Mining and Metallurgy: Section A)*, 117(2), 93-99.

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **Straight lead-in/lead-out shifting endpoints out of geotechnical corridors**: some commercial tools lengthen a steep Dubins path by inserting straight extensions before the start pose or after the end pose, which moves the portal or level breakthrough point. Mitigation: `mineplanning` uses the Chitsaz-LaValle loop radius expansion ($R_\ell \in [r, 2r)$) or medium-altitude turn-radius bisection so start and end poses never move.
- **Oscillation in iterative level-cost feedback**: in rare cases where two levels share a decline cost and alternating between them flips selection, the loop could cycle. Mitigation: `optimize_stopes_with_development` hashes the selected stope ID set at each pass, keeps the selection achieving the highest net objective $(\sum_{m \in S} v_m - \sum_{\ell \in L(S)} C_\ell)$, and halts immediately on any repeated hash or at `max_iterations`.

### 7.2 Deliberately Left Out
- **Ventilation airflow network simulation, electrical reticulation, and refuge chamber layout**: out of scope for `mineplanning`.
- **Detailed roadbed super-elevation, drainage ditches, and curve widening**: excluded by the owner's 2026-11-19 decision.

## 8. As Built

The implementation differs from the plan above in these points:

- `optimize_stopes_with_development` returns a `DevelopmentFeedback` named tuple
  `(selection, layout, passes)`: the best pass's selection, its layout (None when no stope
  pays), and one `FeedbackPass` per pass with the costs it selected under, its stope value,
  its opening cost, and its net value. Opening costs merge into a running table, so a
  dropped level keeps its last cost.
- `dubins_path_2d` takes `(x, y, azimuth_deg)` poses and returns a `DubinsPath3D` with zero
  climb. `dubins_path_3d` also takes `loop_turn` and `loops_at`.
- Medium altitude bisects only inside brackets where the word's arc angles change
  continuously with the radius. When no word brackets the climb up to `50 r`, a second
  medium search prepends (or appends) a detour arc of radius `r` and bisects its angle so
  the climb fits at full grade; the plan length still equals `L*`. On the 400 seeded pairs
  of the acceptance test no path reaches `"fallback_loop"`.
- The layout uses no offset kernel. Each level gets one straight footwall ore drive along
  strike at `footwall_drive_offset_m` beyond its most footwall-ward stope point, a crosscut
  junction at the standoff, and a straight connector between them. The decline spirals
  about one plan point; the layout moves that point into the footwall (deficit plus 1 m)
  until every sampled decline and access point keeps the standoff from every selected
  stope part, not only those on adjacent levels. Clearance is exact per sample and the
  samples are `sample_step_m` apart.
- The `segments` table stores `kind` as an integer code (0 decline, 1 access, 2 ore drive),
  since reserve tables hold numeric columns only.
- Tunnel profiles are rectangular. Arched profiles are not implemented.
- `to_tunnel_mesh` builds the swept shells in Rust and returns a protocol `mesh`; the
  `wireframes` library only reads it, in an optional test.
- Test 2 sweeps the 5,476-pair heading grid at a chord of one turning radius. Test 4 checks
  stope tonnes and metal against a closed-form box-overlap oracle on a dip-90 framework,
  where every stope part is an axis-aligned box.
