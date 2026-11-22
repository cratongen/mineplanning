# M3: Hochbaum Pseudoflow Ultimate Pit and Warm-Started Nested Shells

## 1. Purpose and User-Facing Workflow

Milestone 3 implements the core maximum-closure engine in `crates/solver` (`mineplanning-solver`) and the ultimate pit and nested shell solvers in `crates/pit` (`mineplanning-pit`):
1. **Hochbaum's pseudoflow maximum-closure solver (`pseudoflow_max_closure`)**: solves the maximum-weight closure problem on any acyclic `PrecedenceGraph` using a normalized forest of rooted trees, supporting highest-label FIFO, lowest-label FIFO, and a dual-thread race that terminates as soon as the faster thread clears all active excesses.
2. **Strict minimal-closure tie-breaking**: excludes zero-value boundary waste and floating-point roundoff noise by accepting only nodes whose root excess exceeds the scaled threshold $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$.
3. **Ultimate pit (`solve_ultimate_pit`) and warm-started nested shells (`solve_nested_shells`)**: evaluates multi-destination block values on the fly across any increasing or decreasing sequence of revenue factors $\lambda_1, \dots, \lambda_m$ and transfers the normalized pseudoflow forest, arc flows, and distance labels from $\lambda_k$ to $\lambda_{k+1}$, cutting only modified nodes to subtree roots.

Because `mineplanning-solver` is shared with `minescheduling` at the Rust level, this exact same pseudoflow engine serves both M3 ultimate pit / nested shells and `minescheduling`'s Bienstock-Zuckerberg (BZ) time-expanded closure pricing subproblems.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from mineplanning import EconomicModel, PrecedenceGraph

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table: a value this library returns (kind "table").
# minetypes is the optional reference spec for the dict.

class SolveRecord:
    @property
    def variant_used(self) -> Literal["lowest_label", "highest_label"]: ...
    @property
    def solve_time_s(self) -> float: ...
    @property
    def warm_started(self) -> bool: ...
    @property
    def mergers(self) -> int: ...

class PitResult:
    @property
    def revenue_factor(self) -> float: ...
    @property
    def mask(self) -> NDArray[np.bool_]: ...
    @property
    def total_tonnes(self) -> float: ...
    @property
    def ore_tonnes(self) -> float: ...
    @property
    def waste_tonnes(self) -> float: ...
    @property
    def strip_ratio(self) -> float: ...
    @property
    def total_value(self) -> float: ...
    @property
    def destination_idx(self) -> NDArray[np.int32]: ...
    @property
    def record(self) -> SolveRecord: ...
    def to_table(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PitResult: ...

class NestedShellsResult:
    @property
    def revenue_factors(self) -> NDArray[np.float64]: ...
    @property
    def shells(self) -> tuple[PitResult, ...]: ...
    @property
    def shell_of_block(self) -> NDArray[np.int32]: ...  # 0..m-1 index of first shell containing block, -1 if unmined
    def to_table(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> NestedShellsResult: ...

def pseudoflow_max_closure(
    graph: PrecedenceGraph,
    weights: NDArray[np.float64],
    *,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
) -> tuple[NDArray[np.bool_], float, SolveRecord]: ...

def solve_ultimate_pit(
    model: BlockModel | Grid,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    revenue_factor: float = 1.0,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
) -> PitResult: ...

def solve_nested_shells(
    model: BlockModel | Grid,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    revenue_factors: Sequence[float] | NDArray[np.float64] | None = None,
    warm_start: bool = True,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
) -> NestedShellsResult: ...
```

### 2.2 Short Usage Sketch

```python
import numpy as np
import mineplanning as mp

# Using model, graph, and econ from M1
upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)

rfs = np.linspace(0.30, 1.50, 49)
shells = mp.solve_nested_shells(
    model,
    graph,
    econ,
    revenue_factors=rfs,
    warm_start=True,
    rule="race",
)
summary = shells.to_table().to_polars()
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 Maximum-Weight Closure and Picard Reduction

Given $N$ blocks with weights $w_i \in \mathbb{R}$ and precedence arcs $\mathcal{E}$ where $(i, j) \in \mathcal{E}$ means block $i$ requires predecessor $j$ above it:
$$\max_{x \in \{0, 1\}^N} \sum_{i=0}^{N-1} w_i x_i \quad \text{subject to} \quad x_i - x_j \le 0 \quad \forall (i, j) \in \mathcal{E}$$
By Picard's theorem (1976), this reduces to an $s$-$t$ minimum cut on a flow network $G = (V \cup \{s, t\}, E')$ where:
- Each block $i$ with $w_i > 0$ has source arc $(s, i)$ of capacity $c(s, i) = w_i$.
- Each block $j$ with $w_j < 0$ has sink arc $(j, t)$ of capacity $c(j, t) = -w_j$.
- Each precedence arc $(i, j) \in \mathcal{E}$ has infinite capacity $c(i, j) = \infty$.

### 3.2 Hochbaum's Pseudoflow Algorithm (Step-by-Step)

Instead of maintaining a feasible flow or standard push-relabel preflows on explicit source/sink arcs, Hochbaum's pseudoflow algorithm (Hochbaum, 2008; Chandran and Hochbaum, 2009) maintains a **normalized forest of rooted trees** over the block vertices $V = \{0, \dots, N-1\}$:

1. **Scaled tie and neutrality threshold**:
   $$\varepsilon = 10^{-9} \cdot \max\Bigl(1.0,\; \max_{0 \le i < N} |w_i|\Bigr)$$
   Any excess $|e(u)| \le \varepsilon$ is treated as strictly zero to prevent floating-point cancellation cycles on weights up to $10^8$.
2. **Initialization**:
   - Every node $i \in V$ starts as the singleton root of its own tree (`parent[i] = NONE`), with initial excess $e(i) = w_i$, distance label $d(i) = 1$, and current-arc cursor `cur_arc[i] = 0`.
   - A root node $r$ is **strong** (active) if $e(r) > \varepsilon$ and $d(r) < N$, and **weak** if $e(r) \le \varepsilon$.
   - Insert all strong roots with $d(r) = 1$ into label bucket `buckets[1]`.
3. **Main forest loop (Highest-Label or Lowest-Label FIFO)**:
   While there exists a non-empty bucket at label $L \in \{1, \dots, N-1\}$ (selecting the largest active $L$ in `HighestLabel` mode or the smallest active $L$ in `LowestLabel` mode):
   - Pop or inspect the front strong root $r$ of `buckets[L]`.
   - Find an active node $u$ in the tree of $r$ with $d(u) = L$ that has an admissible residual arc $(u, v)$ with residual capacity $c_f(u, v) > \varepsilon$ and $d(v) = L - 1$:
     - Scan $u$'s outgoing precedence arcs $(u, v) \in \mathcal{E}$ (infinite capacity $c_f(u, v) = \infty$) and incoming precedence arcs $(v, u) \in \mathcal{E}$ carrying positive tree/residual flow $f(v, u) > \varepsilon$ (residual backward capacity $c_f(u, v) = f(v, u)$).
     - If no admissible arc exists at $u$, relabel $d(u) \leftarrow \min \{ d(v) + 1 \mid c_f(u, v) > \varepsilon \} \cup \{N\}$ and advance the tree DFS scan to the next node in $T(r)$.
   - **Merger along admissible arc $(u, v)$**:
     Let $r_v = \text{root}(v)$ be the root of $v$'s tree ($r_v \ne r$ because tree edges always satisfy $d \le L$ and $d(v) = L - 1$).
     - **Path reversal in $T(r)$**: invert the parent-child edges along the unique tree path from $r$ to $u$ so that $u$ becomes the root of $T(r)$ and then attach $u$ as a child of $v$ via edge $(u, v)$.
     - **Flow push (renormalization) from $r$ to $r_v$**: push $\delta = e(r) > \varepsilon$ along the path $r \leadsto u \to v \leadsto r_v$. For each edge on the path, if the push exceeds the capacity of a backward tree edge $(a, b)$ of capacity $c_f < \delta$, split the tree at the bottleneck edge $(a, b)$, saturating $(a, b)$ so the upper subtree becomes a new strong root with excess $\delta - c_f$, and continue pushing $c_f$ down to $r_v$.
     - At $r_v$, update $e(r_v) \leftarrow e(r_v) + \delta_{\text{arrived}}$. If $r_v$ was weak ($e(r_v) \le 0$) and now satisfies $e(r_v) > \varepsilon$ with $d(r_v) < N$, insert $r_v$ into `buckets[d(r_v)]`.
4. **Strict minimal maximum closure extraction**:
   When no strong root remains with $d(r) < N$, the minimal maximum closure is the exact set of nodes belonging to trees whose root carries strictly positive excess above $\varepsilon$:
   $$x_i^* = 1 \iff e\bigl(\text{root}(i)\bigr) > \varepsilon$$
   Zero-value or zero-excess trees ($|e(\text{root}(i))| \le \varepsilon$) stay on the sink side ($x_i^* = 0$), guaranteeing the unique minimal-cardinality maximum-weight closure.
- **Complexity**: $O(V E \log V)$ worst-case time, near-linear in practice on 3D slope DAGs; $O(V + E)$ space.

### 3.3 Dual-Thread Racing Execution and Determinism

In `rule="race"` (the default):
1. Spawn two threads sharing an `AtomicBool` stop flag and read-only access to `PrecedenceGraph` and `weights`:
   - Thread 0 runs `LowestLabel` FIFO.
   - Thread 1 runs `HighestLabel` FIFO.
2. Each thread checks the stop flag every $256$ mergers. The first thread to finish sets the stop flag, aborting the slower thread.
3. Because both rules enforce strict minimal closure $e(\text{root}(i)) > \varepsilon$, and the minimal maximum closure of any network is mathematically unique, **both threads always return the exact same boolean mask `x^*`**. If both finish before setting the flag, `LowestLabel` is selected deterministically.

### 3.4 Warm-Started Nested Shell Forest Transfer

Given a sequence of revenue factors $\lambda_1, \lambda_2, \dots, \lambda_m$ (default: 49 factors from $0.30$ to $1.50$ in steps of $0.025$):
1. Solve $\lambda_1$ from a cold start and retain the `PseudoflowWorkspace` (the forest topology `parent`, tree edge flows `arc_flow`, root excesses `excess`, and distance labels `label`).
2. For each subsequent factor $\lambda_{k+1}$:
   - Compute new weights $w_i(\lambda_{k+1}) = \max_{d \in \mathcal{D}} \bigl(\lambda_{k+1} R_{i,d} - C_{i,d}\bigr)$ and weight deltas $\Delta_i = w_i(\lambda_{k+1}) - w_i(\lambda_k)$.
   - **Why tree cutting requires flow conservation compensation**: in Hochbaum's normalized pseudoflow forest (Hochbaum 2008), a tree edge $e = (a, b)$ between child $i$ and parent $p = \text{parent}[i]$ carries a tree flow $f_e \ne 0$ that was pushed across $(a, b)$ to balance excesses between the subtree $T(i)$ and the rest of $p$'s tree. Simply severing $(i, p)$ and returning $f_e$ to zero without adjusting the endpoint excesses would violate the flow-balance invariant $\sum_{v \in V} e(v) = \sum_{v \in V} w_v$ by $\pm f_e$ and produce wrong root excesses!
   - **Two exact parametric update paths**:
     - **Path A (Monotone parametric root push, $\lambda_{k+1} \ge \lambda_k$, default for increasing revenue factors)**: because $R_{i,d} \ge 0$, every delta satisfies $\Delta_i \ge 0$. Keep the entire normalized forest topology (`parent` and `arc_flow`) and existing distance labels $d(i)$ intact! For each node $i$ with $\Delta_i > 0$, add an external excess $\Delta_i$ at $i$ and push $\Delta_i$ along the unique tree path from $i$ to its current root $r = \text{root}(i)$ (splitting at any backward bottleneck tree edge $(a, b)$ whose residual capacity $c_f < \delta$ is saturated along the way, just as in Step 3's renormalization). Every subtree remains normalized, total excess $\sum_{r} e(r) = \sum_i w_i(\lambda_{k+1})$ is conserved identically, and all existing distance labels remain valid because no new residual arcs pointing to lower labels were created outside the active roots.
     - **Path B (General sign delta / decreasing revenue factors, with exact cut flow restoration)**: for each node $i$ with $|\Delta_i| > 0$, if $i$ is not a root, sever the tree edge $e$ between $i$ and $p = \text{parent}[i]$ carrying directed flow $f(a \to b) = \text{arc\_flow}[e]$: set $\text{arc\_flow}[e] \leftarrow 0$, add $+f(a \to b)$ to $\text{excess}[\text{root}(a)]$ and $-f(a \to b)$ to $\text{excess}[\text{root}(b)]$ (restoring exact flow conservation across the cut), make $i$ a subtree root (`parent[i] = NONE`), and update $e(i) \leftarrow e(i) + \Delta_i$. When any $\Delta_i < -\varepsilon$ (or any cut creates a negative root excess on a previously strong tree), reset distance labels $d(v) \leftarrow 1$ for all $v \in V$ so no residual arc violates the validity condition $d(u) \le d(v) + 1$.
   - Rebuild the active FIFO label buckets from roots with $e(r) > \varepsilon$ and $d(r) < N$, and run the main pseudoflow loop to completion.

Because $w_i(\lambda) = \max_d (\lambda R_{i,d} - C_{i,d})$ is non-decreasing in $\lambda$ ($R_{i,d} \ge 0$), warm-started and cold-started minimal maximum closures satisfy strict nesting:
$$\lambda_k \le \lambda_{k+1} \implies \text{Pit}(\lambda_k) \subseteq \text{Pit}(\lambda_{k+1})$$
and the warm-started closure equals the cold-started closure bit-for-bit at every factor $\lambda_k$.

## 4. Data Structures and Rust Crate / Module Layout

### 4.1 Module Layout

```text
crates/
├── solver/
│   └── src/
│       ├── lib.rs
│       ├── graph.rs        # PrecedenceGraph (from M1)
│       └── pseudoflow.rs   # PseudoflowWorkspace, SelectionRule, solve_max_closure, warm_update
└── pit/
    └── src/
        ├── lib.rs
        ├── precedence.rs   # (from M1)
        ├── upit.rs         # solve_ultimate_pit, PitResult
        └── shells.rs       # solve_nested_shells, NestedShellsResult
```

### 4.2 Rust Data Structures

```rust
// crates/solver/src/pseudoflow.rs
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SelectionRule {
    LowestLabel,
    HighestLabel,
    Race,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SolveRecord {
    pub variant_used: SelectionRule,
    pub solve_time_s: f64,
    pub warm_started: bool,
    pub mergers: u64,
}

pub struct PseudoflowWorkspace {
    pub n_nodes: usize,
    pub weights: Vec<f64>,
    pub excess: Vec<f64>,
    pub label: Vec<u32>,
    pub parent: Vec<u32>,           // u32::MAX = root
    pub parent_arc: Vec<u32>,       // index into CSR or reverse arc
    pub first_child: Vec<u32>,      // intrusive doubly-linked sibling list for O(1) cut/link
    pub next_sibling: Vec<u32>,
    pub prev_sibling: Vec<u32>,
    pub arc_flow: Vec<f64>,         // flow on each precedence arc
    pub tie_threshold: f64,
}
```

Using an intrusive child/sibling linked list (`first_child`, `next_sibling`, `prev_sibling` as `Vec<u32>`) avoids per-node `Vec<usize>` heap allocations inside the inner loop and makes tree cuts and path reversals $O(1)$ per edge.

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m3_pseudoflow_and_shells.py`

1. **`test_pseudoflow_matches_brute_force_3d_and_60_sections`**:
   - On a $4 \times 4 \times 3$ synthetic 3D block model ($48$ blocks with $45^\circ$ slope precedences) and $60$ seeded 2D cross-sections (`seed=202603`), assert `HighestLabel`, `LowestLabel`, and `Race` all return the exact same closure mask as an exhaustive brute-force search over all precedence-closed subsets and an independent Dinic max-flow oracle.
2. **`test_strict_minimal_closure_and_scaled_threshold`**:
   - Place zero-value perimeter waste blocks ($w_i = 0.0$) and float-noise blocks ($w_i = 3.7 \times 10^{-9}$) adjacent to a high-value ore block ($w_i = 3.0 \times 10^8$).
   - Assert the scaled threshold $\varepsilon = 10^{-9} \cdot 3.0 \times 10^8 = 0.3$ excludes both the zero-value and float-noise blocks from the pit mask.
3. **`test_warm_start_equals_cold_start_and_nests_monotonically`**:
   - Across 25 seeded 2D sections and a $20 \times 20 \times 10$ 3D multi-destination block model (waste, leach, mill) over 15 revenue factors $\lambda \in [0.3, 1.5]$:
     - Assert `warm_start=True` produces the exact same boolean mask as `warm_start=False` at every factor $\lambda_k$, for both increasing and decreasing factor sequences.
     - Assert strict subset nesting: $\text{Pit}(\lambda_k) \subseteq \text{Pit}(\lambda_{k+1})$ for all $k$.
     - Assert total mergers under `warm_start=True` on the increasing sequence is strictly less than half the sum of cold-start mergers.
4. **`test_pit_and_shells_mass_metal_balance`**:
   - **Mass and metal balance assertion**: for every shell $k$ in `NestedShellsResult`:
     - `graph.is_closed(shell.mask)` is `True`.
     - `shell.total_tonnes == np.sum(val.tonnes[shell.mask])` within $10^{-12}$ relative tolerance.
     - `shell.ore_tonnes + shell.waste_tonnes == shell.total_tonnes` within $10^{-12}$ relative tolerance.
     - `shell.total_value == np.sum(val.value[shell.mask])` within $10^{-11}$ relative tolerance.
     - Summing the incremental shell slices (`shells.shell_of_block == k` for $k = 0 \dots m-1$) reproduces the largest shell's total rock tonnes, ore tonnes, and contained metal within $10^{-12}$ relative tolerance.

## 6. Published Benchmark Problems and References

1. **Hochbaum's Pseudoflow and Maximum Closure**:
   - Picard, J. C. (1976). Maximal closure of a graph and applications to combinatorial problems. *Management Science*, 22(11), 1268-1272.
   - Hochbaum, D. S. (2001). A new-old algorithm for minimum-cut and maximum-flow in closure graphs. *Networks*, 37(4), 171-193.
   - Hochbaum, D. S. (2008). The pseudoflow algorithm: a new algorithm for the maximum-flow problem. *Operations Research*, 56(4), 992-1009.
   - Chandran, B. G., and Hochbaum, D. S. (2009). A computational study of the pseudoflow and push-relabel algorithms for the maximum flow problem. *Operations Research*, 57(2), 358-376.
2. **MineLib Ultimate Pit Benchmark Instances (`newman1`, `zuck_small`, `kd`, `marvin`, `p4hd`, `w23`)**:
   - Espinoza, D., Goycoolea, M., Moreno, E., and Newman, A. (2013). MineLib: a library of open pit mining problems. *Annals of Operations Research*, 206(1), 93-114.
   - `pseudoflow_max_closure` will be validated against the published optimal objective values of the MineLib `.upit` instances (`newman1`, `zuck_small`, `kd`, `marvin`).

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **Floating-point cycling in pseudoflow push-relabel**: unscaled epsilon thresholds ($10^{-9}$) fail when block values are in hundreds of millions of dollars, because IEEE-754 `f64` ULP at $10^8$ is $\approx 1.5 \times 10^{-8}$. Mitigation: $\varepsilon = 10^{-9} \max(1, \max_i |w_i|)$ scales automatically with the problem's magnitude.
- **Deep recursion on elongated tree paths**: recursive DFS over pseudoflow trees can overflow the call stack on $10^6$-block models. Mitigation: all tree traversals, path reversals, and root lookups in `PseudoflowWorkspace` are written iteratively using explicit index loops.

### 7.2 Deliberately Left Out
- **Legacy Lerchs-Grossmann (1965) tree algorithm**: Hochbaum's pseudoflow solves the exact same Picard closure problem with superior asymptotic and empirical complexity and direct warm-start forest reuse.
- **Interval-bisection shell search by block count**: deciding whether a shell is "new" by block count collapses distinct pits of equal block count into one; `mineplanning` evaluates the declared parametric revenue factor grid directly.
