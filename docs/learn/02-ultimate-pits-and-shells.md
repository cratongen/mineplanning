# Ultimate pits and shells

Given a valued block model and a slope precedence graph, which blocks should actually be mined? That question is a classic combinatorial optimization problem: **maximum closure on a directed graph**.

!!! learn "What you'll learn"
    - Why the ultimate pit limit is a maximum-closure problem solved via minimum $s$-$t$ cut.
    - How Hochbaum pseudoflow warm-starts across revenue factors to build nested shells.
    - How to read a pit-by-pit tonnage and base-case value chart.
    - Why shells above `RF = 1.0` lose value when evaluated at base prices.

## Maximum closure and Hochbaum pseudoflow

Every block $b$ has a scalar weight $v_b$ (positive for high-margin ore, negative for waste or marginal rock). A subset of blocks $S$ is **closed** if for every block $b \in S$, all its slope predecessors $p$ are also in $S$. We want the closed subset $S^*$ with the highest total weight $\sum_{b \in S} v_b$.

<figure class="bt-figure">
--8<-- "svg/l02-pseudoflow-shells.svg"
<figcaption><b>Figure 1.</b> Left: mapping block values and infinite-capacity precedence arcs onto an $s$-$t$ flow network whose minimum cut yields the exact maximum closure. Right: monotonically expanding nested shells as the revenue factor rises.</figcaption>
</figure>

??? math "The math: Picard's reduction and parametric nesting"
    Connect a super-source $s$ to every positive block $b$ ($v_b > 0$) with capacity $v_b$, connect every negative block $w$ ($v_w < 0$) to a super-sink $t$ with capacity $-v_w$, and assign capacity $+\infty$ to every slope precedence arc $(b, p)$. Any finite-capacity $s$-$t$ cut $(A, B)$ with $s \in A, t \in B$ cannot cross an infinite arc, so $A \setminus \{s\}$ is automatically slope-closed, and:

    $$\sum_{b \in A \setminus \{s\}} v_b = \sum_{b : v_b > 0} v_b - \operatorname{cap}(A, B)$$

    Minimizing cut capacity therefore maximizes pit value globally. Scaling metal prices by a revenue factor $\lambda > 0$ raises capacities out of $s$ and lowers capacities into $t$ monotonically, guaranteeing **nesting**: $S^*(\lambda_1) \subseteq S^*(\lambda_2)$ whenever $\lambda_1 < \lambda_2$.

!!! key "Key idea"
    For monotonic economic models, `solve_nested_shells(..., warm_start=True)` solves the largest revenue factor first and then runs parallel divide-and-conquer subgraph contraction: each recursive subproblem only solves the contracted band of blocks between neighbouring shells, falling back to sequential residual-tree warm-starting on small leaves (4 or fewer shells) or non-monotonic models.

## Reading nested shells and pit-by-pit curves

Running `solve_nested_shells` across 15 revenue factors from `0.35` to `1.25` on the Cordillera Cu-Au porphyry from Chapter 1 produces a strictly nested family of pits:

```python
rfs = np.linspace(0.35, 1.25, 15)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
val_rf1 = mp.evaluate_economics(model, econ, revenue_factor=1.0)
print(
    f"upit blocks={int(upit.mask.sum())}, ore={upit.ore_tonnes / 1e6:.2f} Mt, "
    f"waste={upit.waste_tonnes / 1e6:.2f} Mt, SR={upit.strip_ratio:.2f}, val=${upit.total_value / 1e6:.2f}M"
)
print(f"RF={rfs[2]:.2f} blocks={int(shells.shells[2].mask.sum())}, val@RF1=${val_rf1.value[shells.shells[2].mask].sum()/1e6:.2f}M")
print(f"RF={rfs[-1]:.2f} blocks={int(shells.shells[-1].mask.sum())}, val@RF1=${val_rf1.value[shells.shells[-1].mask].sum()/1e6:.2f}M")
```

```text
upit blocks=9175, ore=43.84 Mt, waste=34.82 Mt, SR=0.79, val=$686.41M
RF=0.48 blocks=5120, val@RF1=$575.58M
RF=1.25 blocks=10857, val@RF1=$678.16M
```

![Nested shells section and pit-by-pit curve](images/l02_shells_and_pit_by_pit.png)

Look closely at the two panels:

1. On the left, the pit walls reflect the three geotechnical domains beneath the 3D terrain: flatter through the weathered cap and east shear zone, steeper in the competent west volcaniclastics.
2. On the right, evaluating every shell at **base prices (`RF = 1.0`)** reveals the classic pit-by-pit plateau: the small `RF = 0.48` starter core already captures `$575.58M` (`83.9%` of ultimate value), value peaks at `RF = 1.00` (`$686.41M`, `SR = 0.79`), and pushing out to `RF = 1.25` strips extra low-grade rock that lowers base-case value to `$678.16M`.

!!! pitfall "Pitfall"
    Do not confuse a shell's value at its own scaled revenue factor `s.total_value` with its value at base-case prices `val_rf1.value[s.mask].sum()`. Only the base-case value peaks at `RF = 1.00`; scaled value rises forever as price increases.

!!! check "Check before you move on"
    - Is every shell closed under `graph.is_closed(s.mask)`?
    - Does every shell nest inside the next: `np.all(shells.shells[k].mask <= shells.shells[k+1].mask)`?
    - Do incremental shell slices (`shells.shell_of_block == k`) sum exactly to the largest shell's tonnes and contained metal?

!!! seealso "See also"
    - Guide: [Ultimate pit and nested shells](../guide/ultimate-pit-and-shells.md)
    - Example: [03 Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md)
    - Next chapter: [3. Pushbacks, design and slopes](03-pushbacks-design-and-slopes.md)
