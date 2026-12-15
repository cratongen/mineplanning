# M1: Workspace Skeleton, Precedence Graph, Economic Block Value, and Slope-Cone Builder

## 1. Purpose and User-Facing Workflow

Milestone 1 establishes the `mineplanning` workspace (`crates/core`, `crates/solver`, `crates/pit`, `crates/py`), the `mise.toml` toolchain tasks, the protocol readers, and the foundational open-pit inputs:
1. **`block_model` and `grid` protocol inputs**: regular 3D block model geometry and indexing with no `boitata` dependency, following the protocol grid rule (`origin` at the minimum corner of cell `(0, 0, 0)`, $x$ fastest linear index `p = ix + nx * (iy + ny * iz)`, 3D arrays shaped `(nz, ny, nx)`). The same fields arrive as NumPy arrays.
2. **`EconomicModel`, `Destination`, and `evaluate_economics`**: on-the-fly multi-destination economic block value (EBV) and cut-off grade evaluation (breakeven and marginal cut-offs) from any `block_model` protocol object or from raw grade and density arrays, at any revenue factor $\lambda$.
3. **`SlopeSectorTable`**: the shared geotechnical domain-by-azimuth slope table with cosine, linear, or stepped azimuth interpolation, used identically by the M1 precedence builder and the M7 parametric pit designer.
4. **`PrecedenceGraph` and `build_slope_precedence`**: bench-by-bench transitively reduced slope-cone precedence generation with conservative domain-contact splitting and Tarjan's strongly connected components (SCC) cycle verification.

In a typical workflow, the planner passes a `block_model` protocol object or NumPy arrays, constructs a `SlopeSectorTable` from geotechnical domain studies, builds a transitively reduced `PrecedenceGraph` via `mp.build_slope_precedence`, and defines an `EconomicModel` with mill, leach, and waste destinations ready for ultimate pit and nested shell optimization in M3 or direct handoff to `minescheduling`.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table: a value this library returns (kind "table").

class Destination:
    def __init__(
        self,
        name: str,
        *,
        kind: Literal["process", "waste"] = "process",
        grade_attr: str | None = None,
        price: float = 0.0,
        selling_cost: float = 0.0,
        recovery: float = 1.0,
        grade_scale: float = 1.0,
        mining_cost_per_t: float = 0.0,
        processing_cost_per_t: float = 0.0,
        depth_cost_per_t_m: float = 0.0,
        reference_z: float | None = None,
        revenue_per_t_attr: str | None = None,
        cost_per_t_attr: str | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def breakeven_cutoff(self) -> float | None: ...
    @property
    def marginal_cutoff(self) -> float | None: ...

class BlockValuation:
    @property
    def value(self) -> NDArray[np.float64]: ...
    @property
    def destination_idx(self) -> NDArray[np.int32]: ...
    @property
    def tonnes(self) -> NDArray[np.float64]: ...
    @property
    def ore_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def contained_metal(self) -> NDArray[np.float64]: ...
    @property
    def recovered_metal(self) -> NDArray[np.float64]: ...
    def to_table(self) -> Table: ...

class EconomicModel:
    def __init__(self, destinations: Sequence[Destination]) -> None: ...
    @property
    def destinations(self) -> tuple[Destination, ...]: ...
    def with_revenue_factor(self, revenue_factor: float) -> EconomicModel: ...
    def evaluate(
        self,
        model: BlockModel | Grid,
        density: NDArray[np.float64] | str = "density",
        grades: Mapping[str, NDArray[np.float64]] | None = None,
        *,
        revenue_factor: float = 1.0,
    ) -> BlockValuation: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> EconomicModel: ...

def evaluate_economics(
    model: BlockModel | Grid,
    econ: EconomicModel,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    revenue_factor: float = 1.0,
) -> BlockValuation: ...

class SlopeSectorRow:
    def __init__(
        self,
        domain: int,
        azimuth_deg: float,
        face_angle_deg: float,
        bench_height_m: float,
        berm_width_m: float,
        min_berm_width_m: float,
        inter_ramp_deg: float | None = None,
        *,
        ramp_allowance_deg: float | None = None,
    ) -> None: ...

class SlopeSectorTable:
    def __init__(
        self,
        rows: Sequence[SlopeSectorRow],
        *,
        interp: Literal["cosine", "linear", "none"] = "cosine",
    ) -> None: ...
    @property
    def interp(self) -> str: ...
    def inter_ramp_angle(self, domain: int, wall_azimuth_deg: float, *, use_ramp_allowance: bool = True) -> float: ...
    def face_parameters(self, domain: int, wall_azimuth_deg: float) -> tuple[float, float, float, bool]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeSectorTable: ...

class PrecedenceGraph:
    def __init__(self, n_nodes: int, arcs: NDArray[np.uint32]) -> None: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def n_arcs(self) -> int: ...
    @property
    def arcs(self) -> NDArray[np.uint32]: ...
    def predecessors_of(self, node: int) -> NDArray[np.uint32]: ...
    def successors_of(self, node: int) -> NDArray[np.uint32]: ...
    def is_closed(self, mask: NDArray[np.bool_]) -> bool: ...
    def closure_of(self, mask: NDArray[np.bool_]) -> NDArray[np.bool_]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PrecedenceGraph: ...

def build_slope_precedence(
    model: BlockModel | Grid,
    slopes: SlopeSectorTable,
    *,
    domain: NDArray[np.int32] | NDArray[np.uint32] | str = "domain",
    max_bench_span: int = 8,
    density: NDArray[np.float64] | str | None = "density",
    seeds: NDArray[np.bool_] | str | None = None,
    use_ramp_allowance: bool = True,
    memory_budget_bytes: int | None = None,
) -> PrecedenceGraph: ...
```

### 2.2 Short Usage Sketch

```python
import numpy as np
import mineplanning as mp

n_blocks = 40 * 40 * 15
density = np.full(n_blocks, 2.75, dtype=np.float64)
cu_pct = np.random.default_rng(42).lognormal(mean=-0.8, sigma=0.5, size=n_blocks)
domain = np.ones(n_blocks, dtype=np.int32)

class Blocks:
    """Any object implementing __minetypes__ with kind 'block_model' is accepted."""

    def __minetypes__(self) -> dict:
        return {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": np.array([1000.0, 2000.0, 100.0]),  # minimum corner of cell (0, 0, 0)
            "size": np.array([10.0, 10.0, 10.0]),
            "count": np.array([40, 40, 15]),
            "columns": {"density": density, "cu": cu_pct, "domain": domain},
            "units": {},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }

model = Blocks()

slopes = mp.SlopeSectorTable(
    [
        mp.SlopeSectorRow(1, 0.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=6.0, min_berm_width_m=4.0),
        mp.SlopeSectorRow(1, 180.0, face_angle_deg=60.0, bench_height_m=10.0, berm_width_m=7.0, min_berm_width_m=4.5),
    ],
    interp="cosine",
)
graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)

econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.50),
        mp.Destination(
            "mill",
            kind="process",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.50,
            processing_cost_per_t=14.00,
        ),
    ]
)
val = mp.evaluate_economics(model, econ, revenue_factor=1.0)
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 Multi-Destination Economic Valuation and Cut-Off Grades

For block $i$ at bench $i_z$ with centroid elevation $z_i = z_0 + (i_z + 0.5) \Delta z$ (where $z_0$ is the minimum corner of cell `(0, 0, 0)`), volume $V = \Delta x \Delta y \Delta z$, and density $\rho_i$:
1. **Air blocks**: if $\rho_i = 0$ or $\operatorname{isnan}(\rho_i)$, then mass $m_i = 0$ and block value $w_i(\lambda) = 0$.
2. **Depth-adjusted mining cost**: for destination $d$ with base mining cost $c_{m,d}$ and depth increment $c_{z,d}$ below reference elevation $z_{\text{ref}}$ (defaulting to the top bench centroid elevation $z_0 + (n_z - 0.5)\Delta z$):
   $$m_{i,d} = c_{m,d} + c_{z,d} \max(0,\; z_{\text{ref}} - z_i)$$
3. **Destination value at revenue factor $\lambda > 0$**:
   - If `kind == "waste"`:
     $$R_{i,d} = 0, \qquad C_{i,d} = m_i \cdot m_{i,d}, \qquad f_d(a_i; \lambda) = -C_{i,d}$$
   - If `kind == "process"` with grade $g_i \ge 0$, scale $\sigma_g$ (for example $0.01$ for percent, $10^{-6}$ for ppm/g/t), recovery $y_d \in (0, 1]$, price $P_d$, selling cost $r_d$, and processing cost $c_{p,d}$:
     $$R_{i,d} = m_i \cdot (g_i \sigma_g) \cdot y_d \cdot (P_d - r_d), \qquad C_{i,d} = m_i \cdot (m_{i,d} + c_{p,d})$$
     $$f_d(a_i; \lambda) = \lambda R_{i,d} - C_{i,d}$$
4. **Best destination and tie-breaking**:
   $$w_i(\lambda) = \max_{d \in \mathcal{D}} f_d(a_i; \lambda)$$
   To guarantee that blocks at the marginal cut-off do not flip arbitrarily under floating-point roundoff, destinations are sorted and evaluated in ascending order of total unit cost (`"waste"` first, then `"process"` destinations by ascending $c_{m,d} + c_{p,d}$), and destination $d'$ replaces the current best $d$ only if:
   $$f_{d'}(a_i; \lambda) > f_d(a_i; \lambda) + 10^{-12} \max(1,\; |f_d(a_i; \lambda)|)$$
5. **Cut-off grades**: for each process destination $d$ against the baseline waste destination mining cost $c_{m,\text{waste}}$ (at reference elevation, where marginal ore already pays the waste mining cost $c_{m,\text{waste}}$ and must cover incremental mining cost $c_{m,d} - c_{m,\text{waste}}$ plus processing cost $c_{p,d}$):
   $$g_{\text{marginal}, d}(\lambda) = \frac{(c_{m,d} - c_{m,\text{waste}}) + c_{p,d}}{\lambda \cdot \sigma_g \cdot y_d \cdot (P_d - r_d)}, \qquad g_{\text{breakeven}, d}(\lambda) = \frac{c_{m,d} + c_{p,d}}{\lambda \cdot \sigma_g \cdot y_d \cdot (P_d - r_d)}$$
   When $c_{m,d} = c_{m,\text{waste}}$ (open-pit ore and waste mined at the same base cost per tonne), $g_{\text{marginal}, d}(\lambda)$ simplifies to $c_{p,d} / (\lambda \sigma_g y_d (P_d - r_d))$. On a standalone `Destination` instance (where $c_{m,\text{waste}}$ is not yet bound to an `EconomicModel`), `dest.marginal_cutoff` evaluates assuming $c_{m,\text{waste}} = c_{m,d}$, while `econ.marginal_cutoff(name, revenue_factor=1.0)` uses the model's declared `"waste"` destination mining cost $c_{m,\text{waste}}$.
- **Complexity**: $O(N |\mathcal{D}|)$ time, $O(N)$ output memory, parallelized over fixed 4096-block chunks.

### 3.2 Shared Slope-Sector Table and Azimuth Interpolation

Given rows sorted by knot azimuth $0^\circ \le \theta_0 < \theta_1 < \dots < \theta_{K-1} < 360^\circ$ within each geotechnical domain $\delta$:
1. **Bench geometry consistency check at construction**:
   For each row, the bench inter-ramp angle is:
   $$\beta_{\text{bench}} = \arctan\!\left(\frac{H}{H \cot\alpha + B}\right)$$
   If `inter_ramp_deg` is omitted (`None`), it defaults to $\beta_{\text{bench}}$. If both `berm_width_m` and `inter_ramp_deg` are given and $|\beta - \beta_{\text{bench}}| > 0.05^\circ$, construction fails with `InvalidInput`. All rows for the same domain $\delta$ must share identical `bench_height_m` $H > 0$, $0^\circ < \alpha < 90^\circ$, $0 < \beta < \alpha$, and $0 \le B_{\min} \le B$.
2. **Azimuth wrap-around and interpolation**:
   For query wall azimuth $\theta \in \mathbb{R}$, normalize $\tilde{\theta} = \theta \bmod 360^\circ \in [0^\circ, 360^\circ)$. Locate the enclosing interval $[\theta_k, \theta_{k+1})$ with wrap-around $\theta_K = \theta_0 + 360^\circ$:
   $$t = \frac{(\tilde{\theta} - \theta_k) \bmod 360^\circ}{(\theta_{(k+1) \bmod K} - \theta_k) \bmod 360^\circ} \in [0, 1)$$
   When $K = 1$, $t = 0$ and $\beta(\theta) = \beta_0$. Otherwise:
   $$\beta(\theta) = \beta_k + w(t)\bigl(\beta_{(k+1) \bmod K} - \beta_k\bigr), \qquad w(t) = \begin{cases} \tfrac{1}{2}(1 - \cos(\pi t)) & \text{if } \texttt{cosine} \\ t & \text{if } \texttt{linear} \\ 0 & \text{if } \texttt{none} \end{cases}$$
   Under `cosine` mode, $\frac{dw}{dt}(0) = \frac{dw}{dt}(1) = 0$, eliminating slope kinks at sector boundaries and across $0^\circ / 360^\circ$.
   If `use_ramp_allowance` is true and row $k$ declares `ramp_allowance_deg`, the effective knot angle uses that flatter angle.
3. **Solved berm width for M7 design**:
   At azimuth $\theta$, face angle $\alpha_k$ is stepped from sector $k$, and the berm width required to achieve $\beta(\theta)$ is:
   $$B(\theta) = H\bigl(\cot\beta(\theta) - \cot\alpha_k\bigr)$$
   If $B(\theta) < B_{\min, k}$, it clamps to $B_{\min, k}$ and returns `clamped = true`.

### 3.3 Bench-by-Bench Transitively Reduced Slope-Cone Builder

For a block grid with spacing $(\Delta x, \Delta y, \Delta z)$ and maximum vertical cone look-ahead $K = \texttt{max\_bench\_span}$ benches ($1 \le \Delta i_z \le K$):
1. **Candidate offset enumeration**:
   For each bench step $\Delta i_z \in \{1, \dots, K\}$, maximum horizontal reach is $R_{\max}(\Delta i_z) = \Delta i_z \Delta z \cot(\beta_{\min})$, where $\beta_{\min}$ is the smallest inter-ramp angle in the table. Enumerate integer grid offsets $(\Delta i_x, \Delta i_y, \Delta i_z)$ with $\Delta i_z > 0$ and $\sqrt{(\Delta i_x \Delta x)^2 + (\Delta i_y \Delta y)^2} \le R_{\max}(\Delta i_z) + \max(\Delta x, \Delta y)$.
2. **Cone inclusion rule for domain $\delta$**:
   For an offset $(\Delta i_x, \Delta i_y, \Delta i_z)$ with horizontal distance $r = \sqrt{(\Delta i_x \Delta x)^2 + (\Delta i_y \Delta y)^2}$ and azimuth $\theta = \operatorname{atan2}(\Delta i_x \Delta x,\; \Delta i_y \Delta y) \bmod 360^\circ$:
   - Always include the vertical column predecessor $(0, 0, 1)$.
   - For $r > 0$, compute the required horizontal run at elevation $\Delta z = \Delta i_z \Delta z$: $R(\theta) = \Delta z \cot\beta(\delta, \theta)$. An offset is inside the slope cone if $r \le R(\theta) + 10^{-9}$, or if $(\Delta i_x, \Delta i_y)$ is the nearest grid cell along azimuth $\theta$ at $\Delta i_z = 1$ when $R(\theta) < \min(\Delta x, \Delta y)$.
3. **Bench-by-bench transitive reduction of the template**:
   Per domain $\delta$, let $\mathcal{T}_\delta$ be the set of cone offsets ordered by ascending $\Delta i_z$, then ascending $r^2$, then lexicographical $(\Delta i_x, \Delta i_y)$. Maintain the boolean reachability mask on the local offset lattice $[-M_x, M_x] \times [-M_y, M_y] \times [0, K]$:
   - Initialize `reachable(0, 0, 0) = true`, all others `false`; accepted template $\mathcal{T}^{\text{red}}_\delta = \emptyset$.
   - For $\Delta i_z = 1 \dots K$:
     - First propagate reachability from already accepted offsets: if `reachable(u_x, u_y, u_z)` is true and $(v_x, v_y, v_z) \in \mathcal{T}^{\text{red}}_\delta$ with $u_z + v_z = \Delta i_z$, mark `reachable(u_x + v_x, u_y + v_y, \Delta i_z) = true`.
     - For each cone offset $\mathbf{o} = (\Delta i_x, \Delta i_y, \Delta i_z)$ at level $\Delta i_z$: if not `reachable(\Delta i_x, \Delta i_y, \Delta i_z)`, add $\mathbf{o}$ to $\mathcal{T}^{\text{red}}_\delta$ and immediately update `reachable(u_x + \Delta i_x, u_y + \Delta i_y, u_z + \Delta i_z) = true` for all previously reachable $\mathbf{u}$ with $u_z + \Delta i_z \le K$.
   This guarantees that $\mathcal{T}^{\text{red}}_\delta$ has the exact same transitive closure on the local lattice as the unreduced cone $\mathcal{T}_\delta$ while dropping all redundant multi-bench arcs.
4. **Conservative domain-contact rule**:
   When instantiating arcs for block $i = (i_x, i_y, i_z)$ in domain $\delta_i$ to candidate target $j = (i_x + \Delta i_x, i_y + \Delta i_y, i_z + \Delta i_z)$ in domain $\delta_j$:
   - If every block in the local cone above $i$ belongs to domain $\delta_i$, use template $\mathcal{T}^{\text{red}}_{\delta_i}$.
   - If any target $j$ in block $i$'s local cone has $\delta_j \ne \delta_i$ (a domain contact lies inside block $i$'s cone), evaluate the effective contact angle $\beta_{\text{contact}}(\theta) = \min\bigl(\beta(\delta_i, \theta), \beta(\delta_j, \theta)\bigr)$ (the flatter of the two domains) against the **unreduced** cone union $\mathcal{T}_{\delta_i} \cup \mathcal{T}_{\delta_j}$: include every offset $\mathbf{o} \in \mathcal{T}_{\delta_i} \cup \mathcal{T}_{\delta_j}$ that satisfies $r \le \Delta z \cot\beta_{\text{contact}}(\theta) + 10^{-9}$, and then run local transitive reduction over block $i$'s accepted contact cone (dropping any arc $i \to j$ where $j$ is already reachable from $i$ via a path $i \to k_1 \to \dots \to j$ of accepted non-air blocks). Using the unreduced union $\mathcal{T}_{\delta_i} \cup \mathcal{T}_{\delta_j}$ before local reduction prevents holes where an offset in $\mathcal{T}_{\delta_j}$ was pruned from $\mathcal{T}^{\text{red}}_{\delta_j}$ via an intermediate block $k$ that sits in the steeper domain $\delta_i$ and was not emitted by $i$.
   - Skip target $j$ if `density` is provided and $\rho_j = 0$ or $\operatorname{isnan}(\rho_j)$ (air block above topography), or if $\rho_i = 0$ or $\operatorname{isnan}(\rho_i)$. If an intermediate block $k$ on a transitive path $i \to k \to j$ is an air block ($\rho_k = 0$), do not prune the direct arc $i \to j$ unless $j$ is also air.

### 3.4 Tarjan Strongly Connected Components Cycle Check

The slope-cone builder only writes arcs that climb, which rules out cycles, and it checks that order. Every other `PrecedenceGraph` runs Tarjan's iterative strongly connected components algorithm upon construction (to avoid stack overflow on deep graphs):
- Maintain `index: Vec<u32>`, `lowlink: Vec<u32>`, `on_stack: Vec<bool>`, an explicit DFS call stack `Vec<(u32, usize)>`, and the component stack `Vec<u32>`.
- Because all slope-cone arcs strictly satisfy $i_z(i) < i_z(j)$, any valid slope precedence graph is a DAG. If a user-supplied custom arc array contains a cycle (an SCC with $> 1$ node or a self-loop $i \to i$), construction immediately returns `MineplanningError::PrecedenceCycle` listing the cycle nodes.
- **Complexity**: $O(V + E)$ time and $O(V)$ auxiliary memory.

## 4. Data Structures and Rust Crate / Module Layout

### 4.1 Module Layout

```text
crates/
├── core/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       ├── error.rs        # MineplanningError, ValidationReport, ValidationFinding
│       ├── grid.rs         # BlockGrid, indexing, coordinate views
│       ├── economics.rs    # Destination, EconomicModel, BlockValuation
│       ├── slope_table.rs  # SlopeSectorRow, SlopeSectorTable, AzimuthInterp
│       ├── table.rs        # ReserveTable / Columnar Table
│       ├── memory.rs       # MemoryBudget, NeumaierSum
│       └── rng.rs          # SplitMix64, Xoshiro256PlusPlus
├── solver/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       └── graph.rs        # PrecedenceGraph (CSR forward/backward + Tarjan SCC)
├── pit/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       └── precedence.rs   # build_slope_precedence, transitive reduction
└── py/
    ├── Cargo.toml
    └── src/
        ├── lib.rs
        ├── grid.rs
        ├── economics.rs
        ├── slope_table.rs
        └── precedence.rs
```

### 4.2 Core Data Structures

```rust
// crates/solver/src/graph.rs
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PrecedenceGraph {
    n_nodes: u32,
    /// CSR row offsets for outgoing arcs (node -> predecessors above it), length n_nodes + 1
    out_offsets: Vec<u32>,
    /// CSR column targets (predecessor indices), length n_arcs
    out_targets: Vec<u32>,
    /// CSR row offsets for incoming arcs (predecessor -> dependent nodes below it), length n_nodes + 1
    in_offsets: Vec<u32>,
    /// CSR column sources, length n_arcs
    in_sources: Vec<u32>,
}
```

Storing the graph in dual CSR (`out_offsets`/`out_targets` and `in_offsets`/`in_sources`) takes $8 N + 8 E$ bytes (against $24 E$ bytes for `Vec<Vec<u32>>`), keeps outgoing and incoming neighbours contiguous in L1/L2 cache for pseudoflow in M3, and allows $O(V + E)$ forward and backward closure traversals.

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m1_precedence_and_ebv.py`

1. **`test_transitive_reduction_preserves_exact_closure`**:
   - Seeded synthetic $16 \times 16 \times 8$ block model ($2048$ blocks, $\Delta x = \Delta y = \Delta z = 10$ m) with two geotechnical domains ($\delta = 1$ in the west half at $\beta = 45^\circ$, $\delta = 2$ in the east half at $\beta = 38^\circ$ north / $50^\circ$ south).
   - Construct both the unreduced dense cone graph $G_{\text{dense}}$ and the transitively reduced graph $G_{\text{red}}$ with `max_bench_span=6`.
   - Assert $G_{\text{red}}\text{.n\_arcs} < 0.35 \cdot G_{\text{dense}}\text{.n\_arcs}$, and for every single block $i \in \{0, \dots, 2047\}$ and 50 random block subsets $S$ (seeded with `seed=20261119`), `G_red.closure_of(S)` equals `G_dense.closure_of(S)` bit-for-bit.
2. **`test_azimuth_interpolation_wrap_and_zero_knot_derivative`**:
   - 4-sector table with knots at $0^\circ (40^\circ), 90^\circ (45^\circ), 180^\circ (50^\circ), 270^\circ (55^\circ)$.
   - Under `interp="cosine"`, assert exact knot recovery, continuity across $360^\circ / 0^\circ$ ($|\beta(359.999^\circ) - \beta(0.001^\circ)| < 10^{-5}$), exact midpoint values ($42.5^\circ$ at $45^\circ$, $47.5^\circ$ at $315^\circ$ within $10^{-12}$), and numerical central-difference derivative $|\beta'(\theta_k)| < 10^{-7}$ at every knot.
3. **`test_tarjan_scc_rejects_cycles_and_passes_dag`**:
   - Assert `build_slope_precedence` passes Tarjan's check with zero cycles.
   - Inject a 3-node cycle $10 \to 25 \to 40 \to 10$ into `PrecedenceGraph(100, arcs)` and assert `mp.InvalidInput` is raised naming the cycle nodes.
4. **`test_ebv_multi_destination_and_mass_metal_balance`**:
   - Seeded $20 \times 20 \times 10$ block model (`seed=101`) with air blocks ($\rho = 0$ on top bench), waste, low-grade leach, and high-grade mill destinations.
   - **Mass and metal balance assertion**:
     - Total rock mass $\sum_i \text{val.tonnes}[i] = \sum_i \rho_i V$ within $10^{-12}$ relative error.
     - Ore mass $\sum_{i} \text{val.ore\_tonnes}[i] = \sum_{i: d^*_i \in \{\text{leach}, \text{mill}\}} \rho_i V$ exactly.
     - Contained metal $\sum_i \text{val.contained\_metal}[i] = \sum_i \rho_i V g_i \sigma_g$ over routed ore blocks, and $\text{recovered\_metal}[i] = y_{d^*_i} \cdot \text{contained\_metal}[i]$ elementwise to $10^{-12}$.
     - A block whose grade equals $g_{\text{marginal}, \text{mill}}$ has net mill value equal to net waste value ($-m_i c_{m,\text{waste}}$) to $10^{-11}$, and a block at $g_{\text{breakeven}, \text{mill}}$ has net value $0.0$ to $10^{-11}$.

## 6. Published Benchmark Problems and References

1. **MineLib Precedence Graphs (`newman1`, `zuck_small`, `kd`, `marvin`)**:
   - Espinoza, D., Goycoolea, M., Moreno, E., and Newman, A. (2013). MineLib: a library of open pit mining problems. *Annals of Operations Research*, 206(1), 93-114.
   - Used to validate CSR graph loading, Tarjan DAG verification, and reachability closure sizes against published arc counts.
2. **Variable Slope Azimuth and Transitive Cone Reduction**:
   - Lerchs, H., and Grossmann, I. F. (1965). Optimum design of open-pit mines. *CIM Bulletin*, 58(633), 47-54 (Transactions of the Canadian Institute of Mining and Metallurgy, Vol. LXVIII, 17-24).
   - Khalokakaie, R., Dowd, P. A., and Fowell, R. J. (2000). Lerchs-Grossmann algorithm with variable slope angles. *Mining Technology (Transactions of the Institutions of Mining and Metallurgy: Section A)*, 109(2), 77-85. (Also indexed under *Mineral Resources Engineering*).
3. **Cycle Detection in Directed Precedence Graphs**:
   - Tarjan, R. (1972). Depth-first search and linear graph algorithms. *SIAM Journal on Computing*, 1(2), 146-160.
4. **Cut-Off Grade Definitions**:
   - Lane, K. F. (1988). *The Economic Definition of Ore: Cut-Off Grades in Theory and Practice*. Mining Journal Books, London.

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **Grid discretization bias at narrow bench spans**: a short span makes walls steeper than $\beta(\theta)$, never flatter. Mitigation: `max_bench_span` defaults to $8$ benches, which gives $58.0^\circ$ on the axes and $59.5^\circ$ on the diagonals for $\beta = 57^\circ$ on cubes, and a span that cannot reach the next block sideways is `InvalidInput`. The bench-by-bench transitive reduction removes the redundant intermediate arcs.
- **Steep angle inheritance across geotechnical domain contacts**: if a block in a weak domain ($35^\circ$) sits adjacent to a hard domain ($55^\circ$), using only the source or only the target domain's angle can violate the weak domain's stability limit. Mitigation: cross-domain arcs take $\min\bigl(\beta(\delta_i, \theta), \beta(\delta_j, \theta)\bigr)$.

### 7.2 Deliberately Left Out
- **Persisted EBV columns on block models**: EBV is always evaluated on the fly from `EconomicModel` so revenue factors, recoveries, and realizations can vary without mutating or duplicating block model arrays.
- **Rotated or sub-blocked octree grids in M1**: M1 operates on regular axis-aligned SMU grids (consistent with `boitata` SMU regularisation); rotated models pass coordinates in their local mine frame.
- **Discounting or time-varying prices**: discounting over periods belongs to `minescheduling`.
