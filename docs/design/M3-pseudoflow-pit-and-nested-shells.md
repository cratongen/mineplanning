# M3: Hochbaum Pseudoflow Ultimate Pit and Warm-Started Nested Shells

## 1. Purpose and User-Facing Workflow

Milestone 3 implements the core maximum-closure engine in `crates/solver` (`mineplanning-solver`) and the ultimate pit and nested shell solvers in `crates/pit` (`mineplanning-pit`):
1. **Hochbaum's pseudoflow maximum-closure solver (`pseudoflow_max_closure`)**: solves the maximum-weight closure problem on any acyclic `PrecedenceGraph` using a normalized forest of rooted trees, supporting highest-label FIFO, lowest-label FIFO, and a dual-thread race that terminates as soon as the faster thread clears all active excesses.
2. **Strict minimal-closure tie-breaking**: excludes zero-value boundary waste and floating-point roundoff noise by accepting only nodes whose root excess exceeds the scaled threshold $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$.
3. **Ultimate pit (`solve_ultimate_pit`) and warm-started nested shells (`solve_nested_shells`)**: evaluates multi-destination block values on the fly across any increasing or decreasing sequence of revenue factors $\lambda_1, \dots, \lambda_m$ and transfers the normalized pseudoflow forest, arc flows, and distance labels from $\lambda_k$ to $\lambda_{k+1}$, moving each weight change along its tree path to the root.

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
   - Every node $i \in V$ starts as the singleton root of its own tree (`parent[i] = NONE`) with excess $e(i) = w_i$.
   - A root $r$ is **strong** when $e(r) > \varepsilon$ and $d(r) < N$. Every other root is **weak**: a deficit root has $e(r) < -\varepsilon$, and a zero root has $|e(r)| \le \varepsilon$.
   - Distance labels start at $d(v) = 1$ on strong trees and $d(v) = 0$ on weak trees. Any labels in $\{0, 1\}$ that are constant on each tree satisfy the validity condition $d(u) \le d(v) + 1$ on every residual arc $(u, v)$, whatever the current flow.
   - Insert the strong roots into label buckets; `label_count[L]` counts the nodes at each label.
3. **Main forest loop (Highest-Label or Lowest-Label FIFO)**, following Hochbaum's `hpf` reference code (`processRoot`, `findWeakNode`, `checkChildren`, `liftAll`):
   - Take the front strong root $r$ of the highest (`HighestLabel`) or lowest (`LowestLabel`) non-empty bucket $L$.
   - **Gap**: if $L > 0$ and `label_count[L - 1] = 0`, no residual arc leaves the nodes at labels $\ge L$ toward a lower label, so no residual path leads from $T(r)$ to a deficit root (deficit roots keep label 0). Lift every node of $T(r)$ to label $N$ and take the next root.
   - **Scan**: walk $T(r)$ depth-first over the nodes with $d(u) = L$. At each node, look for a residual arc $(u, v)$ with $d(v) = L - 1$: an out-arc $(u, v) \in \mathcal{E}$ (infinite capacity) or an in-arc $(v, u) \in \mathcal{E}$ with flow $f(v, u) > \varepsilon$.
   - **Relabel**: when a node has no such arc and no child left at label $L$, set $d(u) \leftarrow L + 1$ in post-order. Labels then stay non-decreasing from each root toward its leaves. If the scan ends without a merger, $r$ goes back into bucket $L + 1$.
   - **Merger along $(u, v)$**: reverse the tree path from $r$ to $u$, attach $u$ below $v$, and push $e(r)$ along $u \to v \leadsto \text{root}(v)$. At a tree edge with residual capacity $c < $ the amount still moving, push $c$, cut the edge, and keep the rest as the excess of the cut-off subtree, which becomes a strong root at its own label. The root of $v$'s tree enters a bucket if its excess now exceeds $\varepsilon$.
4. **Minimal maximum closure and optimality certificate**:
   When no strong root remains, the minimal maximum closure is the residual reach of the strong roots:
   $$x_i^* = 1 \iff i \text{ is reachable in the residual graph from a root } r \text{ with } e(r) > \varepsilon.$$
   Every node has $w_i = e(i) + f(\delta^+(i)) - f(\delta^-(i))$ with $e(i) = 0$ off the roots, so a closure $C$ has $w(C) = e(C) - f(\bar C \to C)$, which is at most the total positive excess $P$. The reach set $S$ is residual-closed, so $f(\bar C \to C) = 0$ for $C = S$, and it reaches no deficit root (checked below), so $w(S) = P$ and $S$ is optimal. Any optimal closure must hold every positive root and admit no flow from outside, so it is residual-closed and contains $S$. This makes $S$ the unique minimal maximum closure. Zero-value boundary blocks and roundoff noise ($|e| \le \varepsilon$) stay out unless a residual path forces them in.
   The solver checks that no root with $e(r) < -\varepsilon$ lies in $S$. A failed check would mean a lifted tree still reaches a deficit; the solver then resets the labels from the current flow (step 2) and resumes, and it returns `SolverError` after $\max(N, 64)$ resets. The Rust stress tests (60 layered DAGs times 9 revenue factors, both rules, cold and warm) record zero resets.
   A strong tree's nodes are not all in $S$: a tree edge that carries no flow toward the root has no residual arc back from the root, and the node below it stays out. The first version of this design took $x_i^* = 1 \iff e(\text{root}(i)) > \varepsilon$, and treated zero roots as deficits in the certificate. That version returned non-minimal pits on ties and could not certify finished runs.
- **Complexity**: Hochbaum (2008) bounds the labeling pseudoflow algorithm with dynamic trees at $O(mn \log n)$. This implementation walks tree paths without dynamic trees and has no proved bound of its own here. Run time is not measured. Space is $O(V + E)$.

### 3.3 Dual-Thread Racing Execution and Determinism

In `rule="race"` (the default):
1. Spawn two threads sharing an `AtomicBool` stop flag and read-only access to `PrecedenceGraph` and `weights`:
   - Thread 0 runs `LowestLabel` FIFO.
   - Thread 1 runs `HighestLabel` FIFO.
2. Each thread checks the stop flag every $256$ mergers. The first thread to finish sets the stop flag, aborting the slower thread.
3. The minimal maximum closure is unique, and both rules finish at a flow whose residual reach of the strong roots is that closure, so **both threads return the same boolean mask `x^*`**. If both finish before the flag is set, the solver picks `LowestLabel`. Graphs with $N \le 64$ skip the second thread and run `LowestLabel` alone.

### 3.4 Warm-Started Nested Shell Forest Transfer

Given a sequence of revenue factors $\lambda_1, \lambda_2, \dots, \lambda_m$ (default: 49 factors from $0.30$ to $1.50$ in steps of $0.025$):
1. Solve $\lambda_1$ from a cold start and retain the `PseudoflowWorkspace` (the forest topology `parent`, tree edge flows `arc_flow`, root excesses `excess`, and distance labels `label`).
2. For each subsequent factor $\lambda_{k+1}$:
   - Compute new weights $w_i(\lambda_{k+1}) = \max_{d \in \mathcal{D}} \bigl(\lambda_{k+1} R_{i,d} - C_{i,d}\bigr)$ and weight deltas $\Delta_i = w_i(\lambda_{k+1}) - w_i(\lambda_k)$.
   - **Delta transfer along tree paths**: a delta at a non-root node must reach its root through the tree, because the root holds the excess of the whole tree. For $\Delta_i > 0$, push $\Delta_i$ from $i$ to $\text{root}(i)$ as in a merger, cutting at any tree edge whose residual capacity runs out and leaving the remainder as the excess of the cut-off subtree. For $\Delta_i < 0$, pull $|\Delta_i|$ the same way: each tree edge on the path gives back flow toward $i$, and at an edge with too little flow to give, the solver cuts it and the cut-off subtree keeps the remaining deficit. Flow conservation holds at every node after each step.
   - **Labels**: pushes add residual arcs only from a parent to a child, and labels never decrease from parent to child, so when every $\Delta_i \ge 0$ (an increasing revenue factor) the labels stay valid and the solver keeps them. A pull can leave a deficit root at a high label, which breaks the gap argument of step 3, so any $\Delta_i < 0$ resets the labels as in step 2.
   - **An earlier design rejected here** severed the parent edge of each changed node and booked its flow on the two root excesses. That left the flow on the tree path above the cut unchanged, so node balances no longer matched the excesses and the warm and cold closures could differ.
   - Rebuild the label buckets from roots with $e(r) > \varepsilon$ and $d(r) < N$, and run the main loop and the certificate of step 4.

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
