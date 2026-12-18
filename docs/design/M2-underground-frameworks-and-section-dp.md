# M2: Underground Frameworks, Dilution Skins, and Section-DP Stope Candidates

## 1. Purpose and User-Facing Workflow

Milestone 2 introduces `crates/stope` (`mineplanning-stope`) and delivers the first three stages of the underground stope optimization pipeline:
1. **Stope coordinate frameworks (`StopeFramework`)**: discretizes the target underground domain into a $(u, v, w)$ lattice where $u$ runs along strike, $v$ indexes levels along elevation or dip, and $w$ crosses the orebody from footwall to hangingwall. Supports both model-derived vein-normal unfolding and declared planar strike/dip orientation.
2. **True thickness and dilution skins (`StopeRules`)**: enforces minimum and maximum true mining thickness ($W_{\min} \le t_k \le W_{\max}$) on the designed core and adds footwall, hangingwall, roof, and floor dilution skins evaluated at their actual block-model grades (never assuming zero grade in host rock).
3. **Section dynamic programming (`generate_stope_candidates`)**: for every floating strike origin and stope length $n_u$ on each level, solves an exact dynamic programme over section wall pairs $(f_k, h_k)$ subject to wall-step continuity $|f_k - f_{k-1}| \le \delta$ and $|h_k - h_{k-1}| \le \delta$, then runs all economic, geological, width, and dilution tests on every candidate to produce both the viable candidate pool and a complete multi-reason rejection table.

By decoupling candidate generation (M2) from conflict-graph MIP selection (M4), the planner can inspect the candidate pool, verify the lattice resolution bound, and audit why sub-economic or geometrically invalid stopes were rejected before running global pillar selection.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from mineplanning import EconomicModel

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table: a value this library returns (kind "table").

class StopeFramework:
    @staticmethod
    def planar(
        model: BlockModel | Grid,
        *,
        origin: tuple[float, float, float],
        strike_deg: float,
        dip_deg: float,
        section_spacing_m: float,
        level_interval_m: float,
        cell_m: float,
        u_count: int,
        v_count: int,
        w_count: int,
    ) -> StopeFramework: ...

    @staticmethod
    def model_derived(
        model: BlockModel | Grid,
        *,
        mid_surface_coords: NDArray[np.float64],
        mid_surface_normals: NDArray[np.float64],
        section_spacing_m: float,
        level_interval_m: float,
        cell_m: float,
        u_count: int,
        v_count: int,
        w_count: int,
        fault_block_id: int = 0,
    ) -> StopeFramework: ...

    @property
    def kind(self) -> Literal["planar", "model_derived"]: ...
    @property
    def section_spacing_m(self) -> float: ...
    @property
    def level_interval_m(self) -> float: ...
    @property
    def cell_m(self) -> float: ...
    @property
    def dims(self) -> tuple[int, int, int]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeFramework: ...

class StopeRules:
    def __init__(
        self,
        *,
        length_m: tuple[float, float],
        true_width_m: tuple[float, float],
         skins_m: tuple[float, float, float, float],
        cutoff_grade: float,
        grade_attr: str,
        wall_step_cells: int = 1,
        objective: Literal["total_subject_to_cutoff", "net_above_cutoff"] = "total_subject_to_cutoff",
        max_waste_fraction: float | None = None,
        allowed_domains: Sequence[int] | None = None,
    ) -> None: ...
    @property
    def length_m(self) -> tuple[float, float]: ...
    @property
    def true_width_m(self) -> tuple[float, float]: ...
    @property
    def skins_m(self) -> tuple[float, float, float, float]: ...
    @property
    def cutoff_grade(self) -> float: ...
    @property
    def wall_step_cells(self) -> int: ...
    @property
    def objective(self) -> str: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeRules: ...

class StopeCandidate:
    @property
    def id(self) -> int: ...
    @property
    def level(self) -> int: ...
    @property
    def u_start_idx(self) -> int: ...
    @property
    def u_end_idx(self) -> int: ...
    @property
    def walls(self) -> NDArray[np.float64]: ...         # shape (n_u, 2): (f_k, h_k) in metres
    @property
    def true_widths(self) -> NDArray[np.float64]: ...   # shape (n_u,)
    @property
    def designed_tonnes(self) -> float: ...
    @property
    def skin_tonnes(self) -> float: ...
    @property
    def diluted_tonnes(self) -> float: ...
    @property
    def designed_metal(self) -> float: ...
    @property
    def skin_metal(self) -> float: ...
    @property
    def diluted_metal(self) -> float: ...
    @property
    def diluted_grade(self) -> float: ...
    @property
    def value(self) -> float: ...
    @property
    def lattice_bound_loss(self) -> float: ...
    @property
    def reject_reasons(self) -> tuple[str, ...]: ...
    @property
    def is_viable(self) -> bool: ...

class StopeCandidatePool:
    @property
    def candidates(self) -> tuple[StopeCandidate, ...]: ...
    @property
    def viable_candidates(self) -> tuple[StopeCandidate, ...]: ...
    def to_table(self, *, include_rejected: bool = False) -> Table: ...
    def rejection_summary(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeCandidatePool: ...

def generate_stope_candidates(
    framework: StopeFramework,
    rules: StopeRules,
    econ: EconomicModel,
    model_or_density: BlockModel | Grid | NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    domain: NDArray[np.int32] | NDArray[np.uint32] | str | None = None,
) -> StopeCandidatePool: ...
```

### 2.2 Short Usage Sketch

```python
import numpy as np
import mineplanning as mp

origin = np.array([0.0, 0.0, 0.0])
size = np.array([2.0, 1.0, 5.0])
count = np.array([20, 30, 12])
nx, ny, nz = 20, 30, 12
iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
# C-order ravel is x-fastest: p = ix + nx * (iy + ny * iz).
cy = origin[1] + (iy.ravel() + 0.5) * size[1]
cz = origin[2] + (iz.ravel() + 0.5) * size[2]
n_blocks = nx * ny * nz
density = np.full(n_blocks, 2.85, dtype=np.float64)
au_gpt = np.full(n_blocks, 0.4, dtype=np.float64)  # low-grade host rock halo
vein_mask = np.abs(cy - (12.0 + 0.25 * cz)) <= 2.5
au_gpt[vein_mask] = 6.5

class Blocks:
    """Any block_model protocol object. NumPy columns with origin, size, and count are accepted the same way."""

    def __minetypes__(self) -> dict:
        return {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": origin,
            "size": size,
            "count": count,
            "columns": {"density": density, "au": au_gpt},
            "units": {},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }

model = Blocks()

fw = mp.StopeFramework.planar(
    model,
    origin=(0.0, 0.0, 0.0),
    strike_deg=90.0,
    dip_deg=76.0,
    section_spacing_m=2.0,
    level_interval_m=15.0,
    cell_m=1.0,
    u_count=20,
    v_count=4,
    w_count=30,
)
rules = mp.StopeRules(
    length_m=(6.0, 12.0),
    true_width_m=(3.0, 10.0),
    skins_m=(0.5, 0.5, 0.3, 0.3),  # (fw, hw, roof, floor) required, no silent default
    cutoff_grade=2.5,
    grade_attr="au",
    wall_step_cells=1,
    objective="total_subject_to_cutoff",
)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
        mp.Destination(
            "mill",
            kind="process",
            grade_attr="au",
            price=65.0,
            recovery=0.92,
            grade_scale=1.0,
            mining_cost_per_t=45.0,
            processing_cost_per_t=25.0,
        ),
    ]
)

pool = mp.generate_stope_candidates(fw, rules, econ, model)
table = pool.to_table(include_rejected=False)
rejections = pool.rejection_summary()
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 Coordinate Frameworks and True Thickness

The stope lattice has dimensions $(N_u, N_v, N_w)$ with strike spacing $\Delta u$, level interval $H$, and transverse cell spacing $\Delta w$. Each lattice cell $(i_u, i_v, i_w)$ maps to 3D world coordinates and aggregates the underlying `BlockGrid` cells by centre-point projection (or exact 1D interval overlap along $w$ when grid axes align):
1. **Model-derived framework (`kind == "model_derived"`)**:
   The transverse axis $w$ is normal to the local vein mid-surface on section $(i_u, i_v)$. Therefore, a wall pair $(f_k, h_k)$ at indices $0 \le i_f < i_h \le N_w$ with width $w_k = (i_h - i_f)\Delta w$ already measures true thickness directly:
   $$t_k = w_k = h_k - f_k$$
2. **Declared planar framework (`kind == "planar"`)**:
   The transverse axis $w$ is horizontal and perpendicular to the declared strike azimuth. With section dip $\alpha_k \in (0^\circ, 180^\circ)$:
   $$t_k = (h_k - f_k) \sin\alpha_k$$
   Any dip $\alpha_k \le 0^\circ$ or $\alpha_k \ge 180^\circ$ is rejected at construction with `InvalidInput` ("dip_deg must be in (0, 180)").

### 3.2 Dilution Skins and Exact Metal Balance

Let $(D_{\text{fw}}, D_{\text{hw}}, D_{\text{roof}}, D_{\text{floor}}) \ge 0$ be the declared dilution skin thicknesses in metres. All four skin values are mandatory inputs on `StopeRules` (no hidden zero default).
1. **Minimum and maximum true thickness**:
   A candidate wall pair $(f_k, h_k)$ on section $k$ is width-admissible if and only if:
   $$W_{\min} - 10^{-9} \le t_k(f_k, h_k) \le W_{\max} + 10^{-9}$$
   Skins **do not** count toward $W_{\min}$, and the generator never artificially widens a sub-$W_{\min}$ ore interval in place; instead, the section DP searches directly over wall pairs that satisfy $W_{\min} \le t_k \le W_{\max}$.
2. **Skin offsets along the transverse and level axes**:
   In transverse distance along $w$, a normal skin thickness $D$ corresponds to $\Delta w_{\text{skin}} = D$ in the model-derived framework and $\Delta w_{\text{skin}} = D / \sin\alpha_k$ in the planar framework. Thus on section $k$, the mined interval is:
   $$\text{Footwall skin}: [f_k - \Delta w_{\text{fw}},\; f_k], \qquad \text{Designed core}: [f_k,\; h_k], \qquad \text{Hangingwall skin}: [h_k,\; h_k + \Delta w_{\text{hw}}]$$
   Along the level axis $v \in [v_{\text{floor}}, v_{\text{roof}}]$ of height $H = v_{\text{roof}} - v_{\text{floor}}$, the floor skin extends over $[v_{\text{floor}} - D_{\text{floor}}, v_{\text{floor}}]$ and the roof skin over $[v_{\text{roof}}, v_{\text{roof}} + D_{\text{roof}}]$ across the designed transverse span $[f_k, h_k]$.
3. **Evaluation from model grades**:
   Every cell or block overlapping the designed core or the four skin zones contributes its actual block-model density $\rho_b$ and grade $g_b$:
   $$T_{\text{designed}} = \sum_{b \in \text{core}} \phi^{\text{core}}_b T_b, \qquad M_{\text{designed}} = \sum_{b \in \text{core}} \phi^{\text{core}}_b T_b g_b$$
   $$T_{\text{skins}} = \sum_{b \in \text{skins}} \phi^{\text{skin}}_b T_b, \qquad M_{\text{skins}} = \sum_{b \in \text{skins}} \phi^{\text{skin}}_b T_b g_b$$
   $$T_{\text{diluted}} = T_{\text{designed}} + T_{\text{skins}}, \qquad M_{\text{diluted}} = M_{\text{designed}} + M_{\text{skins}}, \qquad \bar{g}_{\text{diluted}} = \frac{M_{\text{diluted}}}{T_{\text{diluted}}}$$
   When host rock outside the vein carries zero grade ($g_b = 0$), $M_{\text{skins}} = 0$ and $\bar{g}_{\text{diluted}}$ reduces to $\bar{g}_{\text{designed}} \cdot T_{\text{designed}} / T_{\text{diluted}}$.

### 3.3 Section Dynamic Programme for Candidate Generation

For a fixed level $i_v \in \{0, \dots, N_v - 1\}$, floating strike start section $u_0 \in \{0, \dots, N_u - 1\}$, and stope strike span $n_u$ sections such that $L_{\min} \le n_u \Delta u \le L_{\max}$ and $u_0 + n_u \le N_u$:
1. **Valid wall pairs per section**:
   Let $\mathcal{P}$ be the list of lattice index pairs $(i_f, i_h)$ with $0 \le i_f < i_h \le N_w$ whose true thickness satisfies $W_{\min} \le t(i_f, i_h) \le W_{\max}$. The number of valid pairs is $P = |\mathcal{P}| \le N_w(N_w + 1)/2$.
   Using 1D prefix sums of cell tonnage $T_{k, c}$ and metal $M_{k, c}$ along $w \in \{0, \dots, N_w - 1\}$ on section $k$, the core and skin tonnages and metals for any pair $(i_f, i_h) \in \mathcal{P}$ are evaluated in $O(1)$ time.
2. **Additive section weight and multi-multiplier Lagrangian sweep**:
   - Under `objective == "net_above_cutoff"`, the exact section contribution is additive:
     $$v_k(i_f, i_h) = \bigl(M_{k,\text{diluted}}(i_f, i_h) - g_c T_{k,\text{diluted}}(i_f, i_h)\bigr) \cdot p_{\text{net}}$$
     where $p_{\text{net}} = \sigma_g y (P - r)$ is the net payable value per unit metal from `EconomicModel`.
   - Under `objective == "total_subject_to_cutoff"`, the true stope value is $v(S) = M_{\text{diluted}}(S) p_{\text{net}} - T_{\text{diluted}}(S) c_{\text{stope}}$ subject to the global shape constraint $\bar{g}_{\text{diluted}}(S) \ge g_c$ (equivalently $\sum_{k} (M_{k,\text{diluted}} - g_c T_{k,\text{diluted}}) \ge 0$). Because the global cut-off ratio couples sections, running a single DP with only the direct dollar margin ($M_{k,\text{diluted}} p_{\text{net}} - T_{k,\text{diluted}} c_{\text{stope}}$) or only the excess-metal surrogate ($M_{k,\text{diluted}} - g_c T_{k,\text{diluted}}$) is a Lagrangian relaxation at $\mu = 0$ and $\mu \to \infty$ respectively: when the unconstrained dollar-maximizing path falls below $g_c$ ($g_{\text{breakeven}} < g_c$), a single surrogate can miss the true constrained optimum if an intermediate trade-off between dollar margin and cut-off grade is needed. Therefore:
     1. First run the section DP with the direct dollar margin ($\mu = 0$): $v_k^{(0)} = M_{k,\text{diluted}} p_{\text{net}} - T_{k,\text{diluted}} c_{\text{stope}}$. If the resulting path satisfies $\bar{g}_{\text{diluted}}(S^{(0)}) \ge g_c$, it is provably the exact global optimum for that window.
     2. Otherwise, also run the section DP at the excess-metal surrogate ($\mu \to \infty$): $v_k^{(\infty)} = M_{k,\text{diluted}} - g_c T_{k,\text{diluted}}$. If $\bar{g}_{\text{diluted}}(S^{(\infty)}) < g_c$, no wall sequence in $\mathcal{P}^{n_u}$ can meet $g_c$, and $S^{(\infty)}$ is recorded as rejected (`"below_cutoff"`).
     3. When $S^{(0)}$ fails $g_c$ but $S^{(\infty)}$ passes $g_c$, run a 7-step bisection on the Lagrangian multiplier $\mu > 0$ with section weight $v_k^{(\mu)} = (M_{k,\text{diluted}} p_{\text{net}} - T_{k,\text{diluted}} c_{\text{stope}}) + \mu (M_{k,\text{diluted}} - g_c T_{k,\text{diluted}})$, and retain the highest-dollar-value path among all tested multipliers that satisfies $\bar{g}_{\text{diluted}}(S) \ge g_c$.
3. **DP recurrence and backtracking**:
   For local section $s = 0$ ($k = u_0$):
   $$V_0(i_f, i_h) = v_{u_0}(i_f, i_h) \quad \forall (i_f, i_h) \in \mathcal{P}$$
   For local section $s = 1 \dots n_u - 1$ ($k = u_0 + s$) and wall-step limit $\delta = \texttt{wall\_step\_cells}$:
   $$V_s(i_f, i_h) = v_k(i_f, i_h) + \max_{\substack{(i'_f, i'_h) \in \mathcal{P} \\ |i_f - i'_f| \le \delta,\; |i_h - i'_h| \le \delta}} V_{s-1}(i'_f, i'_h)$$
   Store the backpointer `prev[s][p_idx]`. Ties in the maximum break deterministically toward the smaller predecessor pair index `(i'_f, i'_h)`.
   At $s = n_u - 1$, pick $p^* = \arg\max_{p \in \mathcal{P}} V_{n_u - 1}(p)$ and backtrack to recover the optimal wall sequence $\bigl((f_0, h_0), \dots, (f_{n_u-1}, h_{n_u-1})\bigr)$.
4. **Lattice resolution bound**:
   When $W_{\max} - W_{\min} \ge 2\Delta w$, rounding any continuous single-section wall pair to the $\Delta w$ lattice changes each wall by at most $\Delta w$ and reduces the section value by at most $2 \max_{c} |v_{k,c}|$. The generator computes and stores `lattice_bound_loss` $= \sum_{k} 2 \max_c |v_{k,c}|$ on every candidate.
- **Complexity**: $O(n_u \cdot P \cdot (2\delta + 1)^2)$ per $(i_v, u_0, n_u)$ stope window. Because windows are independent, generation runs in parallel across `(i_v, u_0, n_u)` triples and collects results in deterministic index order.

### 3.4 Multi-Reason Rejection Taxonomy

Every generated shape runs every admissibility test without short-circuiting, appending all applicable reason codes to `reject_reasons`:
- `"below_cutoff"`: $\bar{g}_{\text{diluted}} < g_c - 10^{-12}$.
- `"non_positive_value"`: $v(S) \le 10^{-9}$. Since L20, $v(S)$ is the value of section 3.3 less the fixed per-stope development cost $D \ge 0$ (`StopeRules.stope_development_cost`, default $0$), after Nhleko, Mabala and Musingwini (AusIMM Strategic Mine Planning 2026 proceedings, p607 and p611 to p612). $D$ is constant over the wall paths of a window, so the section weights and the path the DP returns do not change; only `StopeCandidate.value` and this test do.
- `"incompatible_domains"`: `allowed_domains` is set and the shape contains blocks outside the allowed set, or spans more than one structural domain when single-domain stopes are required.
- `"true_width_below_min"` / `"true_width_above_max"`: triggered if $\mathcal{P}$ was empty on the lattice for the requested $[W_{\min}, W_{\max}]$.
- `"dip_out_of_range"`: section dip $\alpha_k \notin (0^\circ, 180^\circ)$.
- `"waste_fraction_exceeded"`: `max_waste_fraction` is declared and the fraction of diluted tonnes with $g_b < g_c$ exceeds the limit.

A candidate has `is_viable == True` if and only if `reject_reasons` is empty.

## 4. Data Structures and Rust Crate / Module Layout

### 4.1 Module Layout

```text
crates/stope/
├── Cargo.toml
└── src/
    ├── lib.rs
    ├── framework.rs    # StopeFramework (Planar, ModelDerived), lattice cell mapping
    ├── rules.rs        # StopeRules, ObjectiveMode, RejectReason
    ├── dilution.rs     # True thickness, skin intervals, prefix-sum evaluator
    └── section_dp.rs   # generate_stope_candidates, section DP, lattice bound, rejection summary
```

### 4.2 Rust Data Structures

```rust
// crates/stope/src/section_dp.rs
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RejectReason {
    BelowCutoff,
    NonPositiveValue,
    ProbabilityTargetFailed,
    IncompatibleDomains,
    FilterFailed,
    TrueWidthBelowMin,
    TrueWidthAboveMax,
    DipOutOfRange,
    DipChangeExceeded,
    StrikeChangeExceeded,
    WasteFractionExceeded,
    ExclusionFractionExceeded,
    PillarWidthViolated,
    LostInSelection { winner: u32 },
    EvaluationFailed { detail: String },
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StopeCandidate {
    pub id: u32,
    pub level: i32,
    pub u_start_idx: u32,
    pub u_end_idx: u32,
    pub walls: Vec<(f64, f64)>,
    pub true_widths: Vec<f64>,
    pub designed_tonnes: f64,
    pub skin_tonnes: f64,
    pub diluted_tonnes: f64,
    pub designed_metal: f64,
    pub skin_metal: f64,
    pub diluted_metal: f64,
    pub diluted_grade: f64,
    pub value: f64,
    pub lattice_bound_loss: f64,
    pub reject_reasons: Vec<RejectReason>,
}
```

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m2_stope_candidates.py`

1. **`test_section_dp_matches_exhaustive_brute_force`**:
   - Seeded $5 \times 6$ synthetic level cross-section grid ($N_u = 5$ sections along strike, $N_w = 6$ transverse cells of $\Delta w = 1.0$ m, level height $H = 10.0$ m, `seed=202602`).
   - Run `generate_stope_candidates` with $W_{\min} = 2.0$ m, $W_{\max} = 4.0$ m, $\delta = 1$ cell under `objective="net_above_cutoff"` (exact additive objective) and under `objective="total_subject_to_cutoff"` with $g_c = g_{\text{breakeven}}$, and compare against an exhaustive Python enumeration of all $P^{n_u}$ wall sequences filtering by $|i_f(k) - i_f(k-1)| \le 1$ and $|i_h(k) - i_h(k-1)| \le 1$.
   - Assert the DP returns the exact same optimal wall sequence and total value to within $10^{-12}$ for every origin $u_0$ and length $n_u \in \{2, 3, 4, 5\}$.
   - Also test a case with $g_c > g_{\text{breakeven}}$ where the unconstrained dollar optimum ($\mu = 0$) violates $g_c$ while a cutoff-feasible path exists, and verify that the Lagrangian $\mu$-bisection recovers a cutoff-feasible stope with value at least that of the $\mu \to \infty$ excess-metal surrogate.
2. **`test_true_thickness_planar_vs_model_derived`**:
   - On a planar framework dipping at $\alpha = 30^\circ$ ($\sin 30^\circ = 0.5$) with horizontal span $w_k = 6.0$ m, assert $t_k = 3.0$ m. With $W_{\min} = 4.0$ m, assert horizontal span $6.0$ m is excluded because $t_k = 3.0 < 4.0$, whereas horizontal span $8.0$ m ($t_k = 4.0$ m) is accepted.
   - On a model-derived framework with normal span $w_k = 4.0$ m, assert $t_k = 4.0$ m regardless of vein dip.
   - Assert $\alpha = 0^\circ$ and $\alpha = 180^\circ$ raise `mp.InvalidInput`.
3. **`test_dilution_skin_mass_and_metal_balance`**:
   - **Mass and metal balance assertion**: across all generated candidates on a seeded 3-level mineralized vein model with non-zero low-grade halo in the footwall and hangingwall (`seed=404`), assert for every candidate:
     $$|T_{\text{designed}} + T_{\text{skins}} - T_{\text{diluted}}| \le 10^{-12} T_{\text{diluted}}$$
     $$|M_{\text{designed}} + M_{\text{skins}} - M_{\text{diluted}}| \le 10^{-12} \max(1.0, M_{\text{diluted}})$$
     $$\bar{g}_{\text{diluted}} = \frac{M_{\text{diluted}}}{T_{\text{diluted}}}$$
   - Set halo grades to $0.0$ and assert $\bar{g}_{\text{diluted}} = \bar{g}_{\text{designed}} \cdot (T_{\text{designed}} / T_{\text{diluted}})$ to $10^{-12}$.
4. **`test_multi_reason_rejection_accumulation_and_lattice_bound`**:
   - Construct a candidate that fails both `below_cutoff`, `non_positive_value`, and `waste_fraction_exceeded`; assert all three codes appear in `candidate.reject_reasons` and in `pool.rejection_summary()`.
   - Refine $\Delta w$ from $2.0$ m to $1.0$ m to $0.5$ m on a smooth analytical Gaussian grade profile across $w$ and assert the gap between the lattice DP optimum and the analytical continuous optimum is strictly bounded by `candidate.lattice_bound_loss` and decreases monotonically with $\Delta w$.

## 6. Published Benchmark Problems and References

1. **Stope Shape Optimization Formulations and Reviews**:
   - Ataee-pour, M. (2000). *A Heuristic Algorithm to Determine the Optimum Stope Limit*. PhD Thesis, University of Wollongong.
   - Grieco, N., and Dimitrakopoulos, R. (2007). Managing grade risk in stope design optimisation: probabilistic mathematical programming model and application in sublevel stoping. *Mining Technology (Transactions of the Institutions of Mining and Metallurgy: Section A)*, 116(2), 49-57.
   - Bai, X., Marcotte, D., and Simon, R. (2013). Underground stope optimization with network flow method. *Computers & Geosciences*, 52, 361-371.
   - Erdogan, G., Cigla, M., Topal, E., and Yavuz, M. (2017). Implementation and comparison of four stope boundary optimization algorithms in an existing underground mine. *International Journal of Mining, Reclamation and Environment*, 31(6), 389-403.
2. **Dilution and Equivalent Linear Overbreak/Slough (ELOS)**:
   - Clark, L. M., and Pakalnis, R. C. (1997). An empirical design approach for estimating unplanned dilution from open stope hangingwalls and footwalls. *CIM Annual General Meeting*, Vancouver.

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **Non-additivity of `total_subject_to_cutoff` across sections**: a single high-grade section can subsidize a low-grade section while keeping the combined stope grade above $g_c$. Mitigation: the section DP optimizes the Lagrangian surrogate $M_k - g_c T_k$ (which is positive if and only if the stope average grade exceeds $g_c$) as well as net dollar margin, guaranteeing that any cutoff-feasible wall path is found.
- **Apparent versus true width confusion on flat-dipping veins**: measuring $W_{\min}$ horizontally on a $35^\circ$ vein under-sizes true stope width by $\sin 35^\circ = 0.574$. Mitigation: `StopeRules` takes `true_width_m` only and converts via $\sin\alpha_k$ in planar mode.

### 7.2 Deliberately Left Out
- **Simulated annealing or random vertex perturbation**: excluded in favor of the exact deterministic section DP on the $(u, v, w)$ lattice.
- **Off-lattice post-DP wall movement**: moving walls off the lattice can violate the wall-step continuity constraint; users needing finer wall positioning decrease `cell_m` ($\Delta w$) and inspect `lattice_bound_loss`.
- **Blast ring layout, drill-fan angles, and stope ventilation**: operational drill-and-blast engineering is outside `mineplanning`'s scope.
