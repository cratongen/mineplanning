# M4: In-House Simplex, Branch-and-Bound, Pillar Conflict Graph, Stope Selection, and Reserves

## 1. Purpose and User-Facing Workflow

Milestone 4 implements the pure-Rust LP and MIP engines in `crates/solver` (`mineplanning-solver`) required by the owner's 2026-11-19 decisions and completes the underground stope optimization workflow in `crates/stope` (`mineplanning-stope`):
1. **In-house revised dual simplex LP solver (`SimplexSolver`) and branch-and-bound MIP solver (`BranchAndBoundSolver`)**: pure-Rust linear and mixed-integer solvers with sparse LU basis factorization, dual steepest-edge pricing, clique and bound tightening presolve, pseudocost/most-fractional branching, deterministic parallel tree search, a proven dual bound, and an always-reported optimality gap. Published in `mineplanning-solver` and reused at the Rust level by `minescheduling`.
2. **Pillar conflict graph and deterministic maximal-clique cover (`build_pillar_conflicts`)**: checks pairwise 3D overlap and rib, sill/crown, and stope-substope pillar spacing in `"pillar"` (open stoping) or `"fill"` (backfilled primary/secondary) modes, then strengthens the pairwise conflict edges into a greedy maximal-clique cover $\mathcal{K}$.
3. **Connected-component decomposition and exact / CVaR stope selection (`select_stopes`, `select_stopes_cvar`, `stope_cvar_frontier`)**: decomposes the conflict graph into independent connected components, solves each component via the in-house branch-and-bound solver (with optional level-opening access costs $C_\ell$ and Rockafellar-Uryasev lower-tail $\mathrm{CVaR}_\alpha$ over block-major streamed realisations), and traces the full Pareto frontier via the $\varepsilon$-constraint loop.
4. **Exact stope-and-level reserve tables (`evaluate_stope_reserves`)**: builds closed 3D triangulated solids (protocol kind `mesh`) for all selected stopes and their dilution skins, queries exact solid-against-block inclusion fractions $\phi_b \in [0, 1]$ via `wireframes`, and aggregates designed core versus dilution skin reserves as protocol `table` reports by stope, level, and structural domain.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Mapping, Sequence
import numpy as np
from numpy.typing import NDArray
from mineplanning import EconomicModel, StopeCandidatePool, StopeFramework, StopeRules

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table, Mesh: values this library returns (kinds "table", "mesh").

class PillarRules:
    def __init__(
        self,
        *,
        mode: Literal["pillar", "fill"] = "pillar",
        rib_pillar_m: float,
        sill_pillar_m: float,
        substope_pillar_m: float = 0.0,
    ) -> None: ...
    @property
    def mode(self) -> str: ...
    @property
    def rib_pillar_m(self) -> float: ...
    @property
    def sill_pillar_m(self) -> float: ...
    @property
    def substope_pillar_m(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PillarRules: ...

class MipSettings:
    def __init__(
        self,
        *,
        rel_gap: float = 1e-4,
        abs_gap: float = 1e-6,
        time_limit_s: float = 600.0,
        threads: int = 1,
        seed: int = 42,
    ) -> None: ...
    @property
    def rel_gap(self) -> float: ...
    @property
    def abs_gap(self) -> float: ...
    @property
    def time_limit_s(self) -> float: ...
    @property
    def threads(self) -> int: ...
    @property
    def seed(self) -> int: ...

class MipReport:
    @property
    def status(self) -> Literal["optimal", "time_limit", "infeasible"]: ...
    @property
    def incumbent(self) -> float: ...
    @property
    def bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def nodes_explored(self) -> int: ...
    @property
    def nodes_failed(self) -> int: ...
    @property
    def solve_time_s(self) -> float: ...

class ConflictGraph:
    @property
    def candidate_ids(self) -> NDArray[np.uint32]: ...
    @property
    def edges(self) -> NDArray[np.uint32]: ...          # shape (E, 2)
    @property
    def cliques(self) -> tuple[NDArray[np.uint32], ...]: ...
    @property
    def n_components(self) -> int: ...

class StopeSelectionResult:
    @property
    def selected_ids(self) -> NDArray[np.uint32]: ...
    @property
    def report(self) -> MipReport: ...
    @property
    def expected_value(self) -> float: ...
    @property
    def cvar(self) -> float | None: ...
    @property
    def by_stope(self) -> Table: ...
    @property
    def by_level(self) -> Table: ...
    @property
    def by_domain(self) -> Table: ...
    @property
    def shared_faces(self) -> NDArray[np.uint32]: ...   # shape (F, 2): touching selected stopes (d_mn == 0) for minescheduling
    @property
    def vertical_arcs(self) -> NDArray[np.uint32]: ...  # shape (E_vert, 2): adjacent-level selected stope pairs for minescheduling
    def to_solids(self) -> tuple[Mesh, ...]: ...     # kind "mesh"
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeSelectionResult: ...

def build_pillar_conflicts(
    framework: StopeFramework,
    pool: StopeCandidatePool,
    pillars: PillarRules,
) -> ConflictGraph: ...

def select_stopes(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    model_or_density: BlockModel | Grid | NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: MipSettings | None = None,
    exact_fractions: bool = True,
) -> StopeSelectionResult: ...

def select_stopes_cvar(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    model_or_density: BlockModel | Grid | NDArray[np.float64],
    grade_realisations: Mapping[str, NDArray[np.float64]],  # shape (N, S) or (S, N) block-major
    *,
    lambda_ev: float = 0.5,
    alpha: float = 0.10,
    probability_target: float = 0.0,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: MipSettings | None = None,
) -> StopeSelectionResult: ...
```

### 2.2 Short Usage Sketch

```python
import mineplanning as mp

# Continuing from M2: fw, rules, econ, model, pool
pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)
conflicts = mp.build_pillar_conflicts(fw, pool, pillars)

sel = mp.select_stopes(
    fw,
    rules,
    pool,
    conflicts,
    econ,
    model,
    mip=mp.MipSettings(rel_gap=1e-4, time_limit_s=60.0, seed=42),
)
print(sel.report.status, sel.report.incumbent, sel.report.bound, sel.report.gap_rel)
level_reserves = sel.by_level.to_polars()
stope_meshes = sel.to_solids()  # kind "mesh"
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 In-House Pure-Rust Revised Dual Simplex Solver (`crates/solver/src/simplex.rs`)

The LP solver solves standard-form problems in computational form with boxed variables:
$$\max_{\mathbf{x}} \; \mathbf{c}^\top \mathbf{x} \quad \text{subject to} \quad A\mathbf{x} + \mathbf{s} = \mathbf{b}, \quad \mathbf{l} \le (\mathbf{x}, \mathbf{s}) \le \mathbf{u}$$
where $A \in \mathbb{R}^{m \times n}$ is stored in compressed sparse column (CSC) and compressed sparse row (CSR) formats:
1. **Equilibration scaling**: scale rows and columns by geometric-mean powers of two ($2^{k}$) so all non-zero matrix entries sit near $1.0$ without introducing binary mantissa rounding error during scaling.
2. **Sparse LU basis factorization with Forrest-Tomlin updates**:
   - Factorize the $m \times m$ basis matrix $B = L U$ by pivoting column and row singletons first, then in Markowitz order over a bounded number of candidates from count buckets, with threshold pivoting ($|u_{kk}| \ge u_{\text{tol}} \max_{i} |u_{ik}|$, $u_{\text{tol}} = 0.1$) to bound fill-in and condition number.
   - Maintain the basis factorization across simplex pivots using Forrest-Tomlin rank-1 updates, and refactorize from scratch when the non-zeros that updates added, summed over the updates, pass $4$ times the non-zeros of the matrix and the factors, after $500$ pivots, or whenever the FTRAN/BTRAN residual $\|B\mathbf{d} - \mathbf{a}\|_\infty > 10^{-8}$.
3. **Dual simplex phase I and phase II with Harris ratio test and steepest-edge pricing**:
   - Dual simplex is the primary engine because adding clique rows or branching on variable bounds in branch-and-bound leaves the dual basis feasible and allows immediate warm-start without a Phase I reset.
   - **Pricing**: maintain dual steepest-edge weights $\gamma_i = \|B^{-1} \mathbf{e}_i\|_2^2$ updated recursively at each pivot (unit weights on a caller's basis, the parent's final weights at a branch-and-bound node), selecting the leaving basic variable $i^* = \arg\max_i (\Delta_i^2 / \gamma_i)$ where $\Delta_i$ is the primal bound violation exceeding primal feasibility tolerance $\epsilon_p = 10^{-7}$.
   - **Harris two-pass ratio test**: select the entering non-basic variable $j^*$ within dual feasibility tolerance $\epsilon_d = 10^{-7}$ that maximizes pivot magnitude $| \bar{a}_{i^* j} |$ within the expanded Harris dual step window, preventing tiny pivots and stalling.
   - **Bound-flipping (long-step) dual simplex**: when non-basic variables have finite lower and upper bounds $[l_j, u_j]$ (as in binary $z_m \in [0, 1]$ and CVaR multipliers), flip variables across their bounds along the dual ray before taking the basis pivot.
   - **Cost shifting**: the Harris window lets a reduced cost pass zero by up to $\epsilon_d$. Shift its cost by $-d_j$ so that $d_j = 0$ and the duals always belong to the working costs. Without the shift, the gaps add up between refactorizations and return as bound flips, which can cycle on dual-degenerate models.
   - **Perturbation anti-cycling**: after $50$ pivots without a new highest dual objective, move every non-basic cost away from zero reduced cost by $10^{-7} (1 + |c_j|)(1 + \text{hash}(j))$. At the optimum of the working costs, restore the model's costs and go on. After $10$ perturbations and restorations, use the exact ratio test, and Bland's rule while the dual objective stalls.

### 3.2 In-House Pure-Rust Branch-and-Bound MIP Solver (`crates/solver/src/bnb.rs`)

Given an MIP with integer/binary variable subset $\mathcal{I} \subseteq \{0, \dots, n-1\}$ and closed contract settings `MipSettings { rel_gap, abs_gap, time_limit_s, threads, seed }`:
1. **Presolve and clique strengthening**:
   - Bound tightening, fixed-variable elimination, and duplicate clique absorption.
2. **Root LP relaxation and cutting planes**:
   - Solve the root LP via `SimplexSolver`.
   - For set-packing / conflict rows, separate violated clique inequalities and Chvatal-Gomory / mixed-integer rounding cuts at the root node (up to 5 separation rounds) to tighten the root dual bound $U_{\text{root}}$.
   - **Total unimodularity on single-level `"pillar"` mode and clique-cover completion**: by Fulkerson and Gross (1965), the maximal-clique vs vertex incidence matrix of an interval graph has the consecutive-ones property and is **totally unimodular (TU)**, so its root LP relaxation is already integral ($z_m^* \in \{0, 1\}$) with zero optimality gap. However, a single-pass greedy edge cover does not always emit *all* maximal cliques of an interval graph (if three pairwise-conflicting intervals have all three edges covered by three different larger cliques, the triangle $\{a, b, c\}$ can remain uncovered as a 3-clique and admit the fractional root LP point $z_a = z_b = z_c = 0.5$). Therefore:
     - Within each single-level conflict subgraph (which is a 1D strike interval graph under `"pillar"` mode when transverse envelopes conflict on overlapping strike spans), the conflict builder sweeps the sorted strike interval endpoints $[u_{\text{start}}(m) - \Delta w_m,\; u_{\text{end}}(m) + W_{\text{rib}}]$ and emits every exact maximal clique at each interval right-endpoint transitions in $O(M_\ell \log M_\ell)$ time.
     - For cross-level sill/crown edges and `"fill"` mode edges, the greedy maximal-clique cover (Section 3.3.2) is supplemented at the root LP node by exact violated-clique separation over the conflict neighbourhood of fractional variables ($0 < z_m^{\text{LP}} < 1$), guaranteeing zero fractional odd holes on single-level `"pillar"` instances.
3. **Primal heuristics**:
   - At the root and every $16$ search nodes, run a deterministic LP-guided greedy rounding heuristic (sorting fractional binary variables by descending $z_m^{\text{LP}} \cdot v_m$ and fixing $z_m = 1$ while propagating conflict-clique zeroes $z_n = 0$ for all $n \in K \ni m$), followed by 1-swap / 2-swap local search to improve the primal incumbent $L^*$.
4. **Branching and node selection**:
   - **Reliability pseudocost branching**: initialize variable up/down pseudocosts with strong branching on the top $8$ most-fractional variables at early depth, then branch on $j^* = \arg\max_{j \in \mathcal{I}} \bigl(0.8 \min(\Psi_j^-, \Psi_j^+) + 0.2 \max(\Psi_j^-, \Psi_j^+)\bigr)$, breaking ties by smallest variable index $j$.
   - **Best-bound with diving search**: maintain a global priority queue of open nodes ordered by descending dual bound $U(\text{node})$ (ties broken by ascending node creation ID), diving down the child branch to warm-start the dual simplex basis in one FTRAN/BTRAN step before popping the highest-bound open node.
5. **Termination and reported gap**:
   - At any point, the proven global upper bound is $U^* = \max_{\text{open } q} U(q)$ (or $L^*$ when the queue is empty) and the incumbent is $L^*$.
   - Absolute gap is $\text{gap}_{\text{abs}} = \max(0.0,\; U^* - L^*)$, and relative gap is $\text{gap}_{\text{rel}} = \text{gap}_{\text{abs}} / \max(10^{-12},\; |U^*|)$.
   - Stop when $\text{gap}_{\text{rel}} \le \texttt{rel\_gap}$ or $\text{gap}_{\text{abs}} \le \texttt{abs\_gap}$ (`status = "optimal"`) or when elapsed time reaches `time_limit_s` (`status = "time_limit"`). A node LP that fails from the parent's basis is solved again from the slack basis; if that fails too, $U(q)$ of its parent stays in $U^*$, the node is counted in `nodes_failed`, and the search ends with `status = "node_limit"` unless the gap closes anyway. Every solve returns `MipReport` with `incumbent`, `bound`, `gap_abs`, and `gap_rel`.

### 3.3 Pillar Conflict Graph, Greedy Clique Cover, and Component Decomposition

1. **Pairwise pillar distance $d_{mn}$**:
   For two viable candidates $S_m, S_n$, let $d_{mn}$ be the minimum Euclidean distance between their mined envelopes (negative if their interiors overlap, $0$ if they share a boundary face without interior overlap, and $> 0$ if separated):
   - Same level ($v_m = v_n$): compare against rib pillar width $W_{\text{rib}}$ (`rib_pillar_m`).
   - Adjacent levels ($|v_m - v_n| = 1$): compare against sill/crown pillar width $W_{\text{sill}}$ (`sill_pillar_m`).
   - Substopes of one stope column (different levels, identical strike window $[u_{\text{start}}, u_{\text{end}})$): compare against $W_{\text{sub}}$ (`substope_pillar_m`, default $0$, finite and $\ge 0$ in both modes), which replaces $W_{\text{sill}}$ for those pairs. JSON written without the field loads with $0$.
   - On a model-derived framework every section and level has its own affine frame, so boxes of neighbouring sections do not meet exactly in world space. Boxes in different frames have $d_{mn} = 0$ when their lattice boxes share a face or edge, $d_{mn} < 0$ when their lattice boxes overlap or their world parallelepipeds meet although the lattice separates them, and otherwise the world distance.
   - Both `rib_pillar_m` and `sill_pillar_m` are required inputs on `PillarRules` ($> 0$ in `"pillar"` mode; $\ge 0$ in `"fill"` mode).
   - Two candidates conflict if and only if:
     $$\text{conflict}(m, n) \iff d_{mn} < 0 \;\lor\; (0 < d_{mn} < W_p) \;\lor\; (d_{mn} = 0 \land \text{mode} = \texttt{"pillar"})$$
     In `"fill"` mode, touching shapes ($d_{mn} = 0$) are compatible because primary stopes are backfilled before adjacent secondary stopes are mined, while thin unmineable rock slivers ($0 < d_{mn} < W_p$) remain forbidden.
2. **Deterministic greedy maximal-clique cover**:
   - Sort conflict edges $(m, n)$ lexicographically by `(min(m, n), max(m, n))`.
   - Mark all edges uncovered. Iterate through the sorted edges: for each uncovered edge $(u, v)$, initialize clique $K = \{u, v\}$, find all common conflict neighbours $C = N(u) \cap N(v)$, sort $C$ by descending degree in the conflict graph (ties broken by ascending node ID), and greedily add each $w \in C$ that is adjacent to every current member of $K$. Mark all edges inside $K \times K$ covered.
   - Remove any clique $K$ that is a subset of another generated clique $K'$.
3. **Exact three-step reduction and decomposition**:
   - **Step 1 (Value filter)**: drop any candidate with $v_m \le 0$.
   - **Step 2 (Connected components)**: build the undirected graph whose edges are the conflict edges plus (when `level_opening_costs` is active) edges coupling candidates on the same level $\ell$. Partition into connected components $C_1, \dots, C_r$ via breadth-first search.
   - **Step 3 (Per-component MIP)**: solve each component independently with `BranchAndBoundSolver`:
     $$\max_{z, y} \sum_{m \in C_a} v_m z_m - \sum_{\ell \in L(C_a)} C_\ell y_\ell \quad \text{s.t.} \quad \sum_{m \in K} z_m \le 1 \;\; \forall K \in \mathcal{K}(C_a), \quad z_m \le y_{\ell(m)}, \quad z_m, y_\ell \in \{0, 1\}$$
     Sum the component incumbents and component dual bounds to form the global incumbent and global dual bound. Candidates not selected receive `RejectReason::LostInSelection { winner }` naming the highest-value selected neighbour in their conflict clique.
   - **Per-stope development cost (L20)**: $v_m$ is the pool value, net of the fixed development cost $D$ of one stope (`StopeRules.stope_development_cost`, default $0$), after Nhleko, Mabala and Musingwini (AusIMM Strategic Mine Planning 2026 proceedings, p607 and p611 to p612). $-D$ is a constant shift of the objective coefficient of $z_m$, so the clique rows, the decomposition, and the dual bound are unchanged. The `by_stope` value recomputed from exact fractions deducts the same $D$, and in section 3.4 every $v_{m,s}$ carries $-D$.

4. **Design alternatives over several frameworks (L23)**: after MacRae and Petro (AusIMM Strategic Mine Planning 2026 proceedings, p592 to p596), a design alternative $d$ is a layout the mine either develops or not: a level base elevation, or a drift layout on an elevation. It has a binary $y_d$ and an opening cost $C_d \ge 0$, which generalises the level cost $C_\ell$ of step 3.
   - **Model** (`DesignAlternatives` in `select.rs`, optional on `SelectionProblem` and `CvarProblem`): design ids and costs, parent links $p(d)$ (one parent per design, no cycle, any depth), conflict sets $K_D$, and a tag $d(m)$ per candidate. A candidate without a tag needs no design. The rows added to the component MIP are
     $$z_m \le y_{d(m)}, \qquad y_d \le y_{p(d)}, \qquad \sum_{d \in K_D} y_d \le 1 .$$
     Only designs in use enter: the designs of the kept candidates and their ancestors.
   - **Decomposition**: Step 2 also links the candidates of one design, and the designs that a parent link or a conflict set joins (union-find over the designs in use). Each such group lands in one component, so the per-component optima still add up to the global optimum and the component bounds to a valid global bound.
   - **Equivalence with level costs**: with one design per costed level in level order, no parents and no conflict sets, the design columns and rows take the places of the level columns and rows, and the greedy start makes the same choices. The MIP is the same matrix; `select.rs` tests compare incumbent, bound, node and iteration counts, and the CVaR scenario values bit for bit.
   - **Merged pools** (`merge_stope_pools` in `conflict.rs`): each alternative is a `StopeFramework` on the same block grid with its own pool. Part $k$ keeps its candidate ids plus an offset, the number of ids of the parts before it. Inside a part the edges are those of item 1. Across parts, pairs whose designs exclude each other (a conflict set holds a design of one chain and a different design of the other) get no edge. Every other pair is classified in world space: overlap when two envelope parallelepipeds interpenetrate (separating-axis depth over the 6 face normals and 9 edge cross products, `parallelepiped_penetration` in `solid.rs`), otherwise by the exact distance against $W_{\text{rib}}$ when the elevation ranges of the two levels overlap and against $W_{\text{sill}}$ when they do not. $W_{\text{sub}}$ is read inside a part only. The clique cover runs once over the merged edge list, seeded with the cliques of every part.
   - **Reserves** (`select_and_evaluate_designs` and `select_and_evaluate_designs_cvar` in `reserves.rs`): the joint selection is split by id range, and each part goes through the reserve evaluation of section 3.5 on its own framework. `DesignSelectionResult` holds the joint selection and report, the selected designs, one `StopeSelectionResult` per part, and the touching pairs and primary colouring over the whole pool. Level costs do not enter the design path; a level cost is a design.
   - **Left out**: `vertical_arcs` across frameworks, precomputed `fractions`, sub-blocked models, and a design frontier (`cvar_frontier` accepts designs in Rust; no Python entry point). The scheduling of design development belongs to `minescheduling` L23, which reads `selected_designs`, `by_design`, and the parts through arrays.
   - **Acceptance**: `python/tests/test_stope_design_alternatives.py` enumerates every feasible selection of a 21-candidate layout (levels at $z = 0$ and $20$, the elevation $z = 10$ with two drift layouts) for the deterministic MIP and for the CVaR MIP over 10 realisations, both methods; checks cross-framework sill conflicts against box distances on a 24-candidate layout; and compares one design per level with `level_opening_costs` exactly.

### 3.4 CVaR Risk-Aware Stope Selection and $\varepsilon$-Constraint Frontier

Over $S$ realisations streamed in block-major chunks (`grade_realisations`):
1. Evaluate $v_{m,s}$ for each viable candidate $m \in \{1, \dots, M\}$ and scenario $s \in \{1, \dots, S\}$ in one block-major matrix-vector pass $V = \Phi G$ requiring $O(\text{nnz}(\Phi) + M S)$ memory.
2. If `probability_target` $> 0$, reject any candidate whose pass fraction across the $S$ scenarios is below `probability_target` with `RejectReason::ProbabilityTargetFailed`. A scenario passes when $v_{m,s} > 0$, the diluted grade of the stope in that scenario is at or above `cutoff_grade`, and, when `max_waste_fraction` is set, the tonnage fraction of blocks below `cutoff_grade` in that scenario is within it (owner decision 2026-12-13).
3. Solve the Rockafellar-Uryasev (2000) linear MIP with binary $z_m \in \{0, 1\}$, free VaR variable $\eta \in \mathbb{R}$, and shortfall variables $u_s \ge 0$:
   $$\max_{z, \eta, u} \; \lambda \frac{1}{S} \sum_{s=1}^S V_s(z) + (1 - \lambda)\left(\eta - \frac{1}{\alpha S} \sum_{s=1}^S u_s\right)$$
   $$\text{s.t.} \quad \sum_{m \in K} z_m \le 1 \;\; \forall K \in \mathcal{K}, \quad V_s(z) = \sum_{m=1}^M v_{m,s} z_m, \quad u_s + V_s(z) - \eta \ge 0 \;\; \forall s, \quad u_s \ge 0$$
   With `method="benders"` (L05) the $S$ shortfall rows stay out of the MIP: a master MIP replaces $\eta - \frac{1}{\alpha S}\sum_s u_s$ by one column $\theta$ bounded by cuts $\theta \le \sum_s q_s V_s(z)$, where $q$ puts $\frac{1}{\alpha S}$ on the worst $\lfloor \alpha S \rfloor$ scenarios of an earlier master selection and the remainder on the next. Each round adds the cut at the master's selection and stops when $\theta$ equals the true CVaR of that selection or the gap between the best true objective and the smallest master bound closes. The $\varepsilon$ floor becomes the lower bound of $\theta$.
4. For the Pareto trade-off report (`stope_cvar_frontier`), run the $\varepsilon$-constraint loop (up to 25 points): maximize expected value $\frac{1}{S}\sum_s V_s(z)$ subject to $\eta - \frac{1}{\alpha S}\sum_s u_s \ge \varepsilon_q$, incrementing $\varepsilon_{q+1} = \mathrm{CVaR}_\alpha(z^{(q)}) + 10^{-3} \Delta_{\mathrm{CVaR}}$, which recovers unsupported non-dominated binary solutions that a linear $\lambda$ sweep misses.
5. **Destination recourse per realisation (L19, owner decision 2026-12-17)**: `recourse` on `select_stopes_cvar` and `stope_cvar_frontier` sets where scenario $s$ sends a blasted stope, after Nhleko, Mabala and Musingwini (AusIMM Strategic Mine Planning 2026 proceedings, p607, equations 4 and 5). With $T_{m,s}$ and $M_{m,s}$ the diluted tonnes and metal of candidate $m$ in scenario $s$ from the pass of step 1, $p$ the net metal price, $c_m$ and $c_p$ the mill's mining and processing cost per tonne, $c_w$ the mining cost of a tonne sent to waste, and $D$ the development cost:
   $$v_{m,s} = \begin{cases} p\,M_{m,s} - (c_m + c_p)\,T_{m,s} - D & \text{milled} \\ -c_w\,T_{m,s} - D & \text{waste} \end{cases}$$
   - `"always_mill"` (default) mills every stope in every scenario. $v_{m,s}$ is then linear in grade, as before L19, and every recorded result keeps its value.
   - `"cutoff_waste"` mills when $T_{m,s} > 0$ and $M_{m,s} / T_{m,s} \ge g_c - 10^{-12}$, with $g_c$ the `cutoff_grade` of the rules.
   - `"best_destination"` mills when the milled value is at least the waste value, which switches at the marginal cut-off $(c_m - c_w + c_p) / p$.
   - $c_w$ is the `mining_cost_per_t` of the waste destination of the economic model, or $c_m$ when the model has no waste destination. A waste destination that reads its cost from a block attribute is an error under a waste route.
   - The routing runs in step 1, before the MIP, so $V$ is still a constant matrix. The programme of step 3, the Benders cuts, the $\varepsilon$-constraint loop of step 4, and the dual bound keep their form. The probability target of step 2 reads the routed $v_{m,s}$.
   - Both waste routes need `ObjectiveMode::TotalSubjectToCutoff`: the excess-metal objective holds no cost to price the waste route, and the call is an error.
   - Reporting: `scenario_milled_tonnes`, `scenario_waste_tonnes` and `scenario_milled_metal` hold the mill feed and the waste of the selection in each scenario, with $\text{milled}_s + \text{waste}_s = \sum_{m \in \text{selected}} T_{m,s}$. Under a waste route `by_stope.value` is $\frac{1}{S}\sum_s v_{m,s}$, since the value at the mean grade no longer equals the mean value; tonnes and metal columns still count all blasted rock.
   - Limit: the route reads the realised grade of the whole stope, as if grade control knew it at the blast. The values under `"cutoff_waste"` and `"best_destination"` are therefore an upper bound on what grade control can deliver.
   - Design alternatives (L23): with designs, the programme of step 3 gains the columns $y_d$ and the rows of section 3.3 item 4, and every scenario value loses the cost of the selected designs: $V_s(z, y) = \sum_m v_{m,s} z_m - \sum_d C_d y_d$. The Benders cuts carry the same design terms, so both methods keep their proven bound.
   - Acceptance: `python/tests/test_stope_recourse.py` holds the two-realisation hand calculation of the issue, the brute-force optimum for `"coupled"` and `"benders"` under each rule, and the mass and value balance per scenario.

6. **Inventory over realisations (L22)**: after Elkington and Santos (AusIMM Strategic Mine Planning 2026 proceedings, p254 to p256), who optimise mineable shapes on every realisation and report the inventory by level, since the tonnes of a level vary less between realisations than the stope outlines do. Both functions live in `risk.rs` and read $S$ equally likely realisations; neither adds a solver.
   - **One layout per realisation** (`solve_realisation_stopes`): for $s = 1, \dots, S$ in order, extract the density, grade and (when given per realisation) domain of realisation $s$ and call `generate_stope_candidates`, `build_pillar_conflicts` and `select_and_evaluate` on them. `results[s]` is the `StopeSelectionResult` of that realisation, with the `MipReport` of its own component MIPs (section 3.3), so every layout keeps its proven bound. Candidate ids number the pool of their realisation. An error names its realisation.
   - **Inclusion probability**: $P_b = \frac{1}{S} \, \#\{ s : \sum_{m \in \text{sel}_s} \phi^{\text{diluted}}_{m,b} > 10^{-9} \}$ with the exact fractions of section 3.5. The threshold keeps round-off of the clipping from counting a block that a solid only touches.
   - **Tables** (`RealisationStopes`): `by_realisation` and `level_by_realisation` hold `n_stopes`, `diluted_tonnes`, `diluted_metal`, `diluted_grade` and `value` from the `by_stope` and `by_level` tables of each result; a level row exists for every level of the framework and holds 0 where a layout has no stope. `value` is the exact-fraction value of section 3.5 net of level opening costs, so it differs from the MIP incumbent wherever the pool value of a candidate differs from its exact-fraction value. `summary` and `level_summary` hold the mean, minimum, maximum and the quantiles: the quantile at level $q$ is the smallest total whose cumulative frequency reaches $q$ (the rule of `shell_risk_profile` in `crates/pit`), in a column `_p<100 q>`.
   - **Fixed layouts over realisations** (`stope_risk_profile`): for each layout, the selected stopes go through the scenario pass of section 3.4 step 1 (`scenario_inputs` with no probability target), which returns $T_{m,s}$, $M_{m,s}$ and the routed value $v_{m,s}$ under `recourse` (step 5). Stope rows hold those; level rows sum their stopes and subtract the opening cost the layout paid for the level; layout rows sum the levels. `milled_tonnes` and `milled_metal` count the stopes a realisation mills. With the recourse of a CVaR layout, the layout `value` of realisation $s$ equals its `scenario_values[s]`.
   - **Balance**: $\frac{1}{S} \sum_s T_{m,s} = \sum_b \phi_{m,b} V_b \bar\rho_b$ and $\frac{1}{S} \sum_s M_{m,s} = \sum_b \phi_{m,b} V_b \bar\rho_b \bar g_b$ with $\bar\rho_b$ the mean density and $\bar g_b$ the tonnage-weighted mean grade of block $b$, because both totals are linear in $\rho_{b,s}$ and $\rho_{b,s} g_{b,s}$.
   - **Left out**: realisation probabilities, sub-blocked models, layouts selected with precomputed `fractions` (an error: the result does not keep them), design alternatives and their opening costs, and a parallel loop over realisations (each realisation already runs the parallel section programme and MIP). Performance: not measured.
   - **Acceptance**: `crates/stope/src/risk.rs` tests and `python/tests/test_stope_realisation_risk.py` on a seeded 3-level vein with $S = 10$: each layout against the three calls on its realisation (stopes, tonnes, metal, incumbent, bound), the inclusion probability against the frequency, the profile means against the reserves on the mean model to $10^{-9}$ relative under the three recourse rules, and levels against layout totals in every realisation.

### 3.5 Exact Solid-Block Fraction Reserves (`wireframes` Integration)

For every selected stope $m$, `crates/stope` builds two closed 3D triangulated solids (protocol kind `mesh`): the designed core solid $S_m^{\text{core}}$ and the full diluted solid $S_m^{\text{diluted}}$, by lofting the section wall quadrilaterals $[f_k, h_k] \times [v_{\text{floor}}, v_{\text{roof}}]$ across sections $k = u_{\text{start}} \dots u_{\text{end}}$ and capping the ends. On a planar framework the solid is one closed shell. On a model-derived framework the lattice map changes at every section, so the mesh holds one closed shell per section in that section's frame; its enclosed volume is the sum of the section volumes the reserves integrate. Calling `wireframes::block_fraction(mesh, model)` (analytic clamped-column divergence integration) returns exact block fractions $\phi_b^{\text{core}}$ and $\phi_b^{\text{diluted}} \in [0, 1]$, with skin fraction $\phi_b^{\text{skin}} = \phi_b^{\text{diluted}} - \phi_b^{\text{core}} \ge 0$.

To prepare the direct handoff to `minescheduling` (M2 and M4), `StopeSelectionResult` also populates:
- `by_stope` (protocol kind `table`): columns `stope_id` (`int32`), `level` (`int32`), `u_start` (`float64`), `u_end` (`float64`), `centroid_x` (`float64`), `centroid_y` (`float64`), `centroid_z` (`float64`), `designed_tonnes` (`float64`), `skin_tonnes` (`float64`), `diluted_tonnes` (`float64`), grade columns, `designed_metal` (`float64`), `skin_metal` (`float64`), `diluted_metal` (`float64`), `value` (`float64`), `backfill_volume_m3` (`float64`, exact diluted solid volume in $\text{m}^3$), `cure_lag_days` (`float64`), and `is_primary` (`bool_`, two-coloured across touching faces in `"fill"` mode or `True` in `"pillar"` mode).
- `shared_faces` (`(F, 2)` `uint32`): all pairs of selected stopes with $d_{mn} = 0$ (touching boundaries in `"fill"` mode).
- `vertical_arcs` (`(E_vert, 2)` `uint32`): all pairs of selected stopes $(m_{\text{upper}}, m_{\text{lower}})$ on adjacent levels whose horizontal strike spans overlap.

## 4. Data Structures and Rust Crate / Module Layout

```text
crates/
├── solver/
│   └── src/
│       ├── lib.rs
│       ├── graph.rs        # PrecedenceGraph (M1)
│       ├── pseudoflow.rs   # PseudoflowWorkspace (M3)
│       ├── lu.rs           # Sparse LU factorization with Markowitz pivoting & Forrest-Tomlin update
│       ├── simplex.rs      # SimplexSolver, LpModel, LpSolution, dual steepest-edge, Harris ratio
│       └── bnb.rs          # BranchAndBoundSolver, MipModel, MipSettings, MipReport, clique cuts
└── stope/
    └── src/
        ├── lib.rs
        ├── framework.rs    # (M2)
        ├── rules.rs        # (M2)
        ├── dilution.rs     # (M2)
        ├── section_dp.rs   # (M2)
        ├── conflict.rs     # PillarRules, ConflictGraph, greedy maximal-clique cover, components, DesignPool, merge_stope_pools
        ├── select.rs       # select_stopes, select_stopes_cvar, epsilon-constraint frontier, DesignAlternatives
        ├── reserves.rs     # wireframes lofted stope solids, exact block-fraction reserve tables, DesignSelectionResult
        └── risk.rs         # solve_realisation_stopes, stope_risk_profile (L22)
```

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m4_stope_selection_and_solver.py`

1. **`test_single_level_pillar_mode_matches_1d_dp_and_brute_force_with_zero_gap`**:
   - On 20 seeded single-level strike instances (`seed=202604`) with 15 to 25 overlapping stope candidates and rib pillar $W_{\text{rib}} = 4.0$ m:
     - Assert the point-clique constraint matrix has the consecutive-ones property.
     - Assert `select_stopes` solves at the root LP relaxation (`report.nodes_explored <= 1`, `report.gap_abs < 1e-9`) and matches both the 1D weighted-interval dynamic programme and exhaustive independent-set enumeration to $10^{-11}$, while edge-only LP relaxation admits fractional $z = 0.5$ triangles with strictly larger LP objective.
2. **`test_fill_mode_counterexample_and_multi_level_pillar_compliance`**:
   - Construct the 3-shape `"fill"` mode counterexample where shapes 1 and 3 touch ($d_{13} = 0$, compatible in `"fill"` mode) while shape 2 sits separated from 3 by $0 < d_{23} < W_{\text{rib}}$ (incompatible thin sliver). Assert the 1D prefix DP fails by picking an invalid pair, whereas `select_stopes` with `BranchAndBoundSolver` returns the exact valid optimum.
   - Across a 3-level $\times$ 10-section 3D model, assert every selected stope pair $(m, n)$ satisfies $d_{mn} \ge W_{\text{rib}}$ on the same level and $d_{mn} \ge W_{\text{sill}}$ on adjacent levels with zero forbidden overlaps.
3. **`test_component_decomposition_and_cvar_frontier`**:
   - On 40 seeded multi-component conflict graphs (with and without `level_opening_costs`), assert component-wise selection equals whole-graph MIP selection and brute-force enumeration to $10^{-11}$.
   - On a 6-shape, 30-realisation stochastic instance, assert `select_stopes_cvar` with $\lambda = 1.0$ matches expected-value selection, $S = 1$ matches deterministic selection for any $\lambda \in [0, 1]$, $\lambda = 0.0$ selects the low-variance stope combination maximizing the worst-$10\%$ tail mean, and the $\varepsilon$-constraint frontier finds all 3 non-dominated points (including the unsupported middle point missed by a 101-point $\lambda$ sweep).
4. **`test_exact_block_fraction_stope_reserves_mass_metal_balance`**:
   - **Mass and metal balance assertion**: for the selected stope set on the 3-level 3D block model:
     - Since selected stopes have pairwise disjoint diluted solids ($d_{mn} \ge 0$), their block inclusion fractions satisfy $\sum_{m \in \text{selected}} \phi_{m,b}^{\text{diluted}} \le 1.0 + 10^{-12}$ for every block $b$.
     - Total selected designed tonnes plus skin tonnes equals total diluted tonnes:
       $$\sum_m T_m^{\text{designed}} + \sum_m T_m^{\text{skins}} = \sum_m T_m^{\text{diluted}} = \sum_{b=0}^{N-1} \left(\sum_{m \in \text{selected}} \phi_{m,b}^{\text{diluted}}\right) \rho_b V_b$$
       within $10^{-11}$ relative tolerance.
     - Total selected contained metal in `sel.by_stope`, `sel.by_level`, and `sel.by_domain` all sum to the exact block-fraction metal sum $\sum_{b} \left(\sum_{m} \phi_{m,b}^{\text{diluted}}\right) \rho_b V_b g_b$ within $10^{-11}$ relative tolerance.

## 6. Published Benchmark Problems and References

1. **Clique Formulation for Stope Envelope Optimization and Interval Graphs**:
   - Fulkerson, D. R., and Gross, O. A. (1965). Incidence matrices and interval graphs. *Pacific Journal of Mathematics*, 15(3), 835-855.
   - Grieco, N., and Dimitrakopoulos, R. (2007). Managing grade risk in stope design optimisation: probabilistic mathematical programming model and application in sublevel stoping. *Mining Technology (Transactions of the Institutions of Mining and Metallurgy: Section A)*, 116(2), 49-57.
   - Alford, C., Brazil, M., and Lee, D. H. (2007). Optimisation in underground mining. In Weintraub, A., Romero, C., Bjorndal, T., Epstein, R., and Miranda, J. (eds.), *Handbook of Operations Research in Natural Resources*, Springer, New York, 561-577.
   - Bootsma, M. T. (2013). *Cut-Off Grade Based Sublevel Stope Mine Optimisation*. MSc Thesis, Delft University of Technology (to verify whether a 2018 journal version with Alford and Brazil exists).
2. **CVaR Linear Programming Formulation**:
   - Rockafellar, R. T., and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21-41.
3. **Dual Simplex and Forrest-Tomlin Sparse LU Updates**:
   - Forrest, J. J. H., and Tomlin, J. A. (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. *Mathematical Programming*, 2(1), 263-278.
   - Harris, P. M. J. (1973). Pivot selection methods of the Devex LP code. *Mathematical Programming*, 5(1), 1-28.
   - Forrest, J. J. H., and Goldfarb, D. (1992). Steepest-edge simplex algorithms for linear programming. *Mathematical Programming*, 57(1), 341-374.

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **In-house MIP performance on dense conflict graphs**: without clique strengthening, pairwise conflict edge LPs have weak $0.5$ relaxations on odd cycles and cause combinatorial branching blow-up. Mitigation: greedy maximal-clique covering turns every local overlap cluster into a single set-packing row $\sum_{m \in K} z_m \le 1$, making single-level subproblems totally unimodular and reducing multi-level branch-and-bound trees to a handful of nodes, while connected-component decomposition splits independent lenses and levels into separate tiny MIPs.
- **Degeneracy cycling in dual simplex on set-packing LPs**: set-packing constraints have many tied zero reduced costs. Mitigation: Harris two-pass ratio test combined with deterministic lexicographic cost perturbation after $50$ stalled pivots prevents cycling.

### 7.2 Deliberately Left Out
- **External C/C++ LP/MIP solvers (HiGHS, CBC, GLPK, CPLEX, Gurobi)**: excluded by the owner's 2026-11-19 decision so the entire workspace remains 100% pure Rust with no C/C++ build step.
- **Heuristic-only stope selection without a dual bound**: every stope selection run solves the clique MIP and reports `incumbent`, `bound`, and `gap_rel`.
