# M5: Pushback Selection with Minimum Mining Width and Pit Reserves

## 1. Purpose and User-Facing Workflow

Milestone 5 completes the open-pit shell-to-pushback workflow in `crates/pit` (`mineplanning-pit`):
1. **Pushback / phase selection (`select_pushbacks`)**: partitions nested economic pit shells (or an expected extraction time field $\bar{t}_b$ passed back from `minescheduling`) into $K$ operational extraction phases (`0..K-1`) via exact 1D tonnage-bounded dynamic programming clustering or shell-tonnage matching.
2. **Minimum mining width ($W_m$) and minimum pushback width ($W_{\text{pb}}$) enforcement**: eliminates narrow unmineable benches and wall slivers by iterative per-bench 2D binary morphological opening $(B_z \ominus D_{W_{\text{pb}}}) \oplus D_{W_{\text{pb}}}$ coupled with **shrinking deferral** (dropping any block whose predecessor was deferred, so phases only shrink monotonically into later phases and never violate slope precedence), plus an optional exact per-bench minimum-width MIP solved via `mineplanning-solver`.
3. **Disconnected increment component analysis**: identifies and reports the connected components of each phase increment $S'_k \setminus S'_{k-1}$ in the precedence graph (with an optional `split_components` flag to promote separate ore zones into sub-phases while preserving closure).
4. **Pit and phase reserve tables (`evaluate_pit_reserves`)**: aggregates rock tonnes, ore tonnes, waste tonnes, stripping ratio, grades, contained and recovered metal, and net economic value by bench, by phase, by bench-phase panel $\pi_{k,z}$, and by destination.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from mineplanning import EconomicModel, MipSettings, NestedShellsResult, PrecedenceGraph

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table: a value this library returns (kind "table").

class PushbackRules:
    def __init__(
        self,
        *,
        num_phases: int,
        min_mining_width_m: float,
        min_pushback_width_m: float,
        tonnage_bounds_ratio: tuple[float, float] = (0.5, 2.0),
        split_components: bool = False,
        width_method: Literal["morphology", "mip"] = "morphology",
        mip: MipSettings | None = None,
    ) -> None: ...
    @property
    def num_phases(self) -> int: ...
    @property
    def min_mining_width_m(self) -> float: ...
    @property
    def min_pushback_width_m(self) -> float: ...
    @property
    def tonnage_bounds_ratio(self) -> tuple[float, float]: ...
    @property
    def split_components(self) -> bool: ...
    @property
    def width_method(self) -> str: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PushbackRules: ...

class PushbackResult:
    @property
    def num_phases(self) -> int: ...
    @property
    def phase_of_block(self) -> NDArray[np.int32]: ...  # 0..K-1, or -1 if outside all phases
    @property
    def thresholds(self) -> NDArray[np.float64]: ...
    @property
    def width_loss_tonnes(self) -> float: ...
    @property
    def width_loss_value(self) -> float: ...
    @property
    def dropped_empty_phases(self) -> int: ...
    @property
    def component_tonnes_per_phase(self) -> tuple[NDArray[np.float64], ...]: ...
    @property
    def by_phase(self) -> Table: ...
    @property
    def by_bench(self) -> Table: ...
    @property
    def by_panel(self) -> Table: ...                 # bench x phase x destination
    def phase_mask(self, phase: int, *, cumulative: bool = False) -> NDArray[np.bool_]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PushbackResult: ...

def select_pushbacks(
    model: BlockModel | Grid,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    rules: PushbackRules,
    *,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    shells: NestedShellsResult | None = None,
    extraction_time: NDArray[np.float64] | None = None,
    revenue_factor: float = 1.0,
) -> PushbackResult: ...
```

### 2.2 Short Usage Sketch

```python
import mineplanning as mp

# Continuing from M1 and M3: model, graph, econ, shells
pb_rules = mp.PushbackRules(
    num_phases=4,
    min_mining_width_m=40.0,
    min_pushback_width_m=50.0,
    tonnage_bounds_ratio=(0.6, 1.6),
    width_method="morphology",
)

pushbacks = mp.select_pushbacks(
    model,
    graph,
    econ,
    pb_rules,
    shells=shells,
)
print("Width loss (t):", pushbacks.width_loss_tonnes)
phase_table = pushbacks.by_phase.to_polars()
panel_table = pushbacks.by_panel.to_polars()
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 Input Validation and Ordering Field ($v_b$)

1. **Mandatory width invariant**:
   `PushbackRules` requires both `min_mining_width_m` ($W_m > 0$) and `min_pushback_width_m` ($W_{\text{pb}} > 0$) as explicit inputs (no silent default) and enforces:
   $$W_{\text{pb}} \ge W_m$$
   If $W_{\text{pb}} < W_m$ or either width is $\le 0$, construction raises `InvalidInput` naming the offending width. Because any disc of diameter $W_{\text{pb}}$ is a union of discs of diameter $W_m$, opening each phase increment by a disc of diameter $W_{\text{pb}}$ enforces both $W_{\text{pb}}$ and $W_m$ simultaneously.
2. **Precedence-monotone ordering value $v_b$**:
   `select_pushbacks` accepts either:
   - `shells: NestedShellsResult`: for each block $b$ inside the ultimate shell, let $v_b = \lambda_{s(b)}$ be the smallest revenue factor at which block $b$ enters the nested shell sequence. Because $\text{Pit}(\lambda_1) \subseteq \dots \subseteq \text{Pit}(\lambda_m)$ are precedence-closed, every precedence arc $(i, j) \in \mathcal{E}$ (block $i$ requires $j$ above) satisfies $v_i \ge v_j$.
   - `extraction_time: NDArray[np.float64]`: the expected extraction time $\bar{t}_b = 1 + \sum_{t=1}^T (1 - X_{b,t})$ from `minescheduling` (quantized to $0.01$ period, with blocks above $\theta_{\text{out}} = T + 0.5$ excluded). By the precedence monotonicity theorem ($X_{i,t} \le X_{j,t} \implies \bar{t}_i \ge \bar{t}_j$), every threshold sublevel set $S(\tau) = \{b \mid v_b \le \tau\}$ is mathematically guaranteed to be **precedence-closed**.

### 3.2 Exact 1D Weighted Dynamic Programming Phase Clustering

Given the $n$ distinct sorted values $v_{(1)} < v_{(2)} < \dots < v_{(n)}$ of blocks inside the ultimate pit envelope, with total rock mass $m_q = \sum_{b:\, v_b = v_{(q)}} \rho_b V_b$ and total pit mass $M_{\text{pit}} = \sum_{q=1}^n m_q$:
1. **Admissible phase tonnage window $[L, U]$**:
   With $K = \texttt{num\_phases}$ and ratio bounds $(r_L, r_U) = \texttt{tonnage\_bounds\_ratio}$, each raw phase increment $k \in \{1, \dots, K\}$ must have mass in:
   $$L = r_L \frac{M_{\text{pit}}}{K}, \qquad U = r_U \frac{M_{\text{pit}}}{K}$$
2. **Prefix-sum $O(1)$ segment variance cost**:
   Precompute cumulative sums for $q = 1 \dots n$:
   $$W_q = \sum_{a=1}^q m_a, \qquad P_q = \sum_{a=1}^q m_a v_{(a)}, \qquad Q_q = \sum_{a=1}^q m_a v_{(a)}^2$$
   For any contiguous interval $[i, j]$ ($1 \le i \le j \le n$) with mass $M_{i:j} = W_j - W_{i-1} > 0$ and mean $\mu_{i:j} = (P_j - P_{i-1}) / M_{i:j}$, the weighted sum of squared errors is:
   $$\mathrm{SSE}(i, j) = (Q_j - Q_{i-1}) - \frac{(P_j - P_{i-1})^2}{M_{i:j}}$$
3. **Dynamic programming recurrence**:
   For phase $k = 1 \dots K$ and endpoint $j = 1 \dots n$:
   $$D_k(j) = \min_{\substack{1 \le i \le j \\ L \le M_{i:j} \le U}} \bigl\{ D_{k-1}(i - 1) + \mathrm{SSE}(i, j) \bigr\}$$
   with $D_0(0) = 0$ and $D_0(j) = \infty$ for $j > 0$.
   If $D_K(n) = \infty$ (for example when a single revenue-factor shell jump exceeds $U$), if the input came from discrete `NestedShellsResult` with fewer or coarser shells, fall back to RMSP-style equal-tonnage shell matching (`select_subset`: pick the $K$ shells whose cumulative tonnages are closest to $\frac{k}{K} M_{\text{pit}}$); if the input came from `extraction_time` and no partition meets $[L, U]$, raise `InvalidInput` naming $K$, $L$, and $U$ without silently relaxing the bounds.
   The resulting cut thresholds $\tau_1 < \dots < \tau_K$ define nested, precedence-closed raw cumulative phase sets $S_k = \{b \mid v_b \le \tau_k\}$ with $S_1 \subseteq S_2 \subseteq \dots \subseteq S_K$.
- **Complexity**: $O(K n^2)$ time and $O(K n)$ memory, where $n \le 49$ for nested shells or $n \le 100(T + 1)$ for quantized $\bar{t}_b$.

### 3.3 Minimum Width Enforcement by Morphological Opening and Shrinking Deferral

Raw nested shells and threshold slices often contain narrow bench floors or 1-block pinch-outs narrower than $W_{\text{pb}}$. To enforce $W_{\text{pb}}$ and $W_m$ on every bench without ever invalidating slope precedence:
1. **2D circular structuring element on bench grid**:
   On horizontal bench $i_z$ with grid spacing $(\Delta x, \Delta y)$, define the discrete circular structuring disc of diameter $W_{\text{pb}}$ (radius $R = W_{\text{pb}} / 2$):
   $$\mathcal{D}(W_{\text{pb}}) = \left\{ (\delta_x, \delta_y) \in \mathbb{Z}^2 \;\middle|\; \sqrt{(\delta_x \Delta x)^2 + (\delta_y \Delta y)^2} \le \frac{W_{\text{pb}}}{2} + 10^{-9} \right\}$$
   For any 2D binary bench mask $A \subseteq \{0, \dots, n_x-1\} \times \{0, \dots, n_y-1\}$, binary erosion $A \ominus \mathcal{D}$ keeps cells $(i_x, i_y)$ where $(i_x + \delta_x, i_y + \delta_y) \in A$ for all $(\delta_x, \delta_y) \in \mathcal{D}$, and binary dilation $(A \ominus \mathcal{D}) \oplus \mathcal{D}$ takes the union of $\mathcal{D}$ centred at all surviving eroded cells. Thus the morphological opening:
   $$\operatorname{open}(A, \mathcal{D}) = (A \ominus \mathcal{D}) \oplus \mathcal{D} \subseteq A$$
   is strictly a subset of $A$ and is a union of discrete discs of diameter $W_{\text{pb}}$.
2. **Shrinking deferral fixed-point loop**:
   Initialize $S'_0 = \emptyset$. For phase $k = 1 \dots K$:
   - Start with candidate cumulative set $C \leftarrow S_k \cup S'_{k-1}$ (so any block deferred out of phase $k-1$ automatically re-enters as a candidate for phase $k$).
   - Repeat until fixed point:
     - For each bench $i_z \in \{0, \dots, n_z - 1\}$, form the bench increment $I_{z} = C_z \setminus S'_{k-1, z}$ and apply 2D morphological opening:
       $$D_z = \operatorname{open}\bigl(I_z,\; \mathcal{D}(W_{\text{pb}})\bigr)$$
     - Form the candidate union $\tilde{C} = S'_{k-1} \cup \bigcup_{z=0}^{n_z-1} D_z$.
     - Compute the **largest precedence-closed subset** $C_{\text{new}} \subseteq \tilde{C}$ by forward topological sweep (from top bench $n_z - 1$ down to bench $0$): a block $i \in \tilde{C}$ stays in $C_{\text{new}}$ if and only if every predecessor $j$ of $i$ in `graph` belongs to $C_{\text{new}}$.
     - If $C_{\text{new}} == C$, break; otherwise set $C \leftarrow C_{\text{new}}$.
   - Set $S'_k \leftarrow C$.
3. **Mathematical guarantees**:
   - **Monotone termination**: in every pass, $D_z \subseteq I_z$ and $C_{\text{new}} \subseteq \tilde{C} \subseteq C$. Since $C$ is finite and only shrinks, the loop terminates in at most $|S_k \setminus S'_{k-1}|$ steps (typically 2 to 4 passes).
   - **Precedence closure**: $S'_k$ is precedence-closed because the last step of every iteration is `largest_closed_subset`, and $S'_{k-1}$ is already closed so no block in $S'_{k-1}$ is ever dropped ($S'_{k-1} \subseteq S'_k$).
   - **Width compliance**: at the fixed point $C_{\text{new}} == C$, every bench increment $S'_{k,z} \setminus S'_{k-1,z}$ equals its own opening $\operatorname{open}(I_z, \mathcal{D}(W_{\text{pb}}))$, so every non-empty bench increment is a union of $W_{\text{pb}}$-discs.
   - **Empty phase handling and width loss**: if $S'_k \setminus S'_{k-1} = \emptyset$, drop the empty phase, increment `dropped_empty_phases`, and renumber remaining phases. Blocks deferred out of the final phase $S'_K$ ($S_K \setminus S'_K$) are reported in `width_loss_tonnes` and `width_loss_value`.
4. **Optional exact per-bench minimum-width MIP (`width_method == "mip"`)**:
   Instead of morphological erosion+dilation on bench $z$, formulate the binary MIP over block inclusion $x_b \in \{0, 1\}$ and disc-centre activation $y_c \in \{0, 1\}$ (for valid disc centres $c \in I_z$ whose disc $\mathcal{D}_c \subseteq I_z$) on bench $z$:
   $$\min_{x, y} \sum_{b \in I_z} w^{\text{retain}}_b (1 - x_b) \quad \text{s.t.} \quad y_c \le x_b \;\;\forall b \in \mathcal{D}_c, \quad x_b \le \sum_{c:\, b \in \mathcal{D}_c} y_c \;\;\forall b \in I_z$$
   where the positive retention weight is $w^{\text{retain}}_b = m_b \max\bigl(10^{-6},\; \tau_k - v_b + (\tau_k - \tau_{k-1})\bigr) > 0$, rewarding retention of the highest-priority (earliest-$v_b$) blocks inside phase $k$'s envelope rather than penalizing distance from the phase mean $\mu_k$. Solved via `mineplanning_solver::BranchAndBoundSolver`, then intersected with `largest_closed_subset` in the same shrinking deferral loop.

### 3.4 Connected Components of Phase Increments

For each phase increment $\Delta S'_k = S'_k \setminus S'_{k-1}$:
1. Construct the undirected subgraph induced by $\Delta S'_k$ on `graph` (ignoring arc orientation) and extract connected components $U_{k,1}, \dots, U_{k,q}$.
2. Because two disconnected ore pods on the same bench can share an upper waste block inside $\Delta S'_k$ (forming a "V" where both pods are in the same undirected component, yet one pod has a directed path to a waste block that has no directed path back to the first pod), promoting subsets of $\Delta S'_k$ into sequential sub-phases requires **directed precedence-order condensation**:
   - Notice that every arc leaving $\Delta S'_k$ terminates in $S'_{k-1}$ (because $S'_k$ is closed).
   - If $\Delta S'_k$ is partitioned into sub-increments $C_{k,1}, \dots, C_{k,r}$ ordered by ascending tonnage-weighted mean $\bar{v}$, we enforce sub-phase closure by setting each cumulative sub-phase to the **closure inside $S'_k$**:
     $$S'_{k,a} = S'_{k-1} \cup \operatorname{closure}_{\Delta S'_k}\!\left(\bigcup_{j=1}^a U_{k,j}\right), \qquad C_{k,a} = S'_{k,a} \setminus S'_{k,a-1}$$
   - For components $U_{k,a}$ and $U_{k,b}$ of the undirected induced subgraph of $\Delta S'_k$, no arc of `graph` connects $U_{k,a}$ and $U_{k,b}$ in either direction, so $\operatorname{closure}_{\Delta S'_k}(U_{k,a}) = U_{k,a}$, and $S'_{k-1} \cup U_{k,1} \cup \dots \cup U_{k,a}$ is guaranteed to be precedence-closed for every $a = 1 \dots q$ under any ordering of $U_{k,1}, \dots, U_{k,q}$!
- `component_tonnes_per_phase` always reports the component tonnages per phase; when `split_components=True`, each non-empty component becomes its own sub-phase.

## 4. Data Structures and Rust Crate / Module Layout

```text
crates/pit/
└── src/
    ├── lib.rs
    ├── precedence.rs   # (M1)
    ├── upit.rs         # (M3)
    ├── shells.rs       # (M3)
    ├── morphology.rs   # 2D disc structuring element, erosion, dilation, opening, min-width MIP
    ├── pushbacks.rs    # PushbackRules, 1D DP clustering, shrinking deferral, component splitting
    └── reserves.rs     # by_phase, by_bench, by_panel reserve aggregation
```

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m5_pushbacks_and_reserves.py`

1. **`test_1d_cluster_dp_matches_brute_force`**:
   - On 20 seeded $5 \times 14$ 2D sections (`seed=202605`) with fractional expected extraction times $\bar{t}_b$, assert the 1D weighted DP clustering matches an exhaustive enumeration over all $\binom{n-1}{K-1}$ cut positions to within $10^{-9}$, and raises `mp.InvalidInput` naming $K, L, U$ when tonnage bounds are infeasible.
2. **`test_shrinking_deferral_preserves_closure_nesting_and_min_width`**:
   - On a $30 \times 30 \times 12$ 3D block model ($\Delta x = \Delta y = \Delta z = 10$ m) with 4 phases, $W_m = 30.0$ m, $W_{\text{pb}} = 30.0$ m:
     - Assert every cumulative phase mask `pushbacks.phase_mask(k, cumulative=True)` satisfies `graph.is_closed(mask) == True`.
     - Assert strict cumulative nesting $S'_0 \subset S'_1 \subset \dots \subset S'_{K-1} \subseteq S_{\text{upit}}$.
     - Assert every bench slice of every phase increment $S'_{k,z} \setminus S'_{k-1,z}$ is invariant under 2D morphological opening by $\mathcal{D}(W_{\text{pb}})$ (zero blocks change on re-opening).
     - Assert $W_{\text{pb}} < W_m$ raises `mp.InvalidInput`.
3. **`test_increment_components_extend_closed`**:
   - On a two-zone deposit fixture (east ore pod and west ore pod separated by waste), assert `component_tonnes_per_phase` detects the two components per phase and that adding components one by one with `split_components=True` yields precedence-closed sub-phases at every step.
4. **`test_pit_reserves_mass_and_metal_balance_across_benches_and_phases`**:
   - **Mass and metal balance assertion**: let $U = \bigcup_{k=0}^{K-1} \Delta S'_k$ be the union of all width-enforced phases (`pushbacks.phase_of_block >= 0`):
     - Total rock tonnes in `by_phase`, `by_bench`, and `by_panel` each sum to $\sum_{i \in U} \rho_i V_i$ within $10^{-9}$ relative tolerance.
     - Total ore tonnes and waste tonnes in `by_phase`, `by_bench`, and `by_panel` each sum to $\sum_{i \in U_{\text{ore}}} \rho_i V_i$ and $\sum_{i \in U_{\text{waste}}} \rho_i V_i$ within $10^{-9}$ relative tolerance.
     - Total contained metal, recovered metal, and net economic value in `by_phase`, `by_bench`, and `by_panel` each equal the direct block sum over $U$ within $10^{-9}$ relative tolerance.
     - Adding `pushbacks.width_loss_tonnes` to the total phase rock tonnes reproduces the pre-smoothing ultimate pit rock tonnes $\sum_{i \in S_K} \rho_i V_i$ to within $10^{-9}$ relative tolerance.

## 6. Published Benchmark Problems and References

1. **Mathematical Morphology for Minimum Mining Width and Pushbacks**:
   - Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press, London.
   - Tabesh, M., and Askari-Nasab, H. (2011). Two-stage clustering algorithm for block aggregation in open pit mines. *Mining Technology (Transactions of the Institutions of Mining and Metallurgy: Section A)*, 120(3), 158-169.
   - Tabesh, M., Mieth, C., and Askari-Nasab, H. (2014). A multi-step approach to long-term open-pit production planning. *International Journal of Mining and Mineral Engineering*, 5(4), 273-298.
   - Nancel-Penard, P., and Morales, N. (2022). Optimizing pushback design considering minimum mining width for open pit strategic planning. *Engineering Optimization*, 54(9), 1494-1508 (published online 2021).
2. **Schedule-Driven Pushbacks and Expected Extraction Time Monotonicity**:
   - Chicoisne, R., Espinoza, D., Goycoolea, M., Moreno, E., and Rubio, E. (2012). A new algorithm for the open-pit mine production scheduling problem. *Operations Research*, 60(3), 517-528.
   - Exact 1D weighted $k$-means clustering via dynamic programming: Wang, H., and Song, M. (2011). Ckmeans.1d.dp: optimal $k$-means clustering in one dimension by dynamic programming. *The R Journal*, 3(2), 29-33.

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **Aggressive morphological opening eroding small deep pit floors**: if the bottom 1-2 benches of a phase are narrower than $W_{\text{pb}}$, opening removes them and defers them to the next phase (or out of the final pit). Mitigation: `width_loss_tonnes` and `width_loss_value` quantify the exact tonnage and dollar trade-off of the declared $W_{\text{pb}}$, allowing the planner to compare equipment width choices.
- **Upward cone repair causing phase expansion and target overshoot**: legacy tools add missing predecessors upward after smoothing, which can blow up a phase's waste stripping and invade later phases. Mitigation: `mineplanning` uses shrinking deferral only ($S'_k \subseteq S_k \cup S'_{k-1}$), never adding predecessors outside the phase envelope.

### 7.2 Deliberately Left Out
- **Fuzzy c-means 4D space-time clustering with empirical slider polynomials**: excluded because fuzzy c-means lacks a global optimality bound, mixes spatial metres with time periods via arbitrary scaling constants, and produces non-closed clusters requiring ad-hoc cone repair.
- **Period-by-period capacity scheduling of bench-phase panels**: panel scheduling over time lives in `minescheduling`.

## 8. As Built

- Increment components join blocks along precedence arcs and also between edge-adjacent cells on the same bench. The coarser partition keeps the closure property of section 3.4 (no arc crosses between components) and stops a single-bench increment from splitting into one component per block.
- `PushbackResult` also reports `clustering` (`"dp"` or `"shell_matching"`), `cluster_objective`, and `phase_parent` (the width-enforced phase each output phase came from when `split_components=True`). `component_tonnes_per_phase` is indexed by width-enforced phase, before splitting.
- `select_pushbacks` takes `periods` (the horizon $T$) to apply $\theta_{\text{out}} = T + 0.5$; NaN or infinite extraction times are outside the envelope.
- `evaluate_pit_reserves(model, econ, phase_of_block)` returns `(by_phase, by_bench, by_panel)` for any phase assignment.
- The deferral fixed point is the largest set inside $S_k$ that is closed and whose bench increments over $S'_{k-1}$ are unions of $W_{\text{pb}}$ discs, because that family is closed under union. On the 40 x 40 x 12 example with four phases and $W_{\text{pb}} = 30$ m, 2.56 Mt of a 5.37 Mt envelope ends up as width loss: slivers where consecutive walls converge remove every increment block whose cone reaches them.
