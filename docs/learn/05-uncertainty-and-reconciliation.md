# Uncertainty and risk

A deterministic kriged block model (the **E-type** mean) smooths away geological variability. Because destination routing (`max(waste, leach, mill)`) and cut-off decisions are nonlinear, planning on the average grade is not the same as maximizing expected value, and it says nothing about how badly a mine plan performs in pessimistic realisations.

!!! learn "What you'll learn"
    - Why an expected-value (EV) pit beats an E-type pit under Jensen's inequality.
    - How per-realisation pits yield slope-closed **probability shells** ($P_{20}, P_{50}, P_{80}$).
    - How Conditional Value at Risk (**CVaR**) quantifies downside tail exposure for both pits and stopes.
    - How to read a risk-return frontier and check exact ensemble balance invariants.

## Expected value, CVaR, and the risk frontier

Given $S$ equiprobable geological realisations (for example from Sequential Gaussian Simulation in boitata, passed as a block-major `(N, S)` array in `grades={"cu": sims}`), any fixed mine plan earns a distribution of $S$ realised values $V_1, \dots, V_S$.

<figure class="bt-figure">
--8<-- "svg/l05-uncertainty-and-cvar.svg"
<figcaption><b>Figure 1.</b> Left: distribution of realised plan values showing expected value $E[V]$ alongside the worst $\alpha$-tail mean ($\operatorname{CVaR}_\alpha$). Right: trading a small slice of expected value along the Pareto frontier often yields substantial downside protection.</figcaption>
</figure>

??? math "The math: Jensen's inequality and Rockafellar-Uryasev CVaR"
    Because block value $v(g) = \max_d v_d(g)$ is a **convex** function of grade $g$, Jensen's inequality guarantees:

    $$\mathbb{E}\!\left[\max_d v_d(G_b)\right] \;\ge\; \max_d v_d(\mathbb{E}[G_b])$$

    with strict inequality whenever a block flips destination across realisations. Solving the maximum closure on the expected block values $\bar{v}_b = \frac{1}{S}\sum_{s=1}^S v_{b,s}$ gives the **expected-value (EV) pit**.

    To protect against downside tail outcomes at level $\alpha \in (0, 1)$, Rockafellar-Uryasev linearizes $\operatorname{CVaR}_\alpha$ via auxiliary threshold $\eta$ and shortfall variables $u_s \ge 0$:

    $$\operatorname{CVaR}_\alpha(V) = \max_{\eta} \left(\eta - \frac{1}{\alpha S} \sum_{s=1}^S \max(0, \eta - V_s)\right)$$

    In `select_stopes_cvar`, maximizing $\lambda \mathbb{E}[V] + (1 - \lambda)\operatorname{CVaR}_\alpha(V)$ sweeps smoothly from risk-neutral ($\lambda = 1$) to worst-tail protection ($\lambda = 0$). For open pits, `pit_risk_frontier` traces the analogous risk-return frontier by maximizing the Lagrangian downside semi-deviation objective $\mathbb{E}[V] - \kappa \cdot \operatorname{SD}(V)$ (Deutsch, Deutsch and Deutsch, 2026) and reports $\operatorname{CVaR}_\alpha(V)$ diagnostically for each shell along the frontier.

## Open-pit probability shells vs EV pit

Evaluating 20 lognormal grade realisations on our copper model compares four candidate shells: the deterministic `E-type` pit, the `EV` pit, and three probability shells (`P20`, `P50`, `P80`, where `P80` contains blocks mined in at least 80% of individual realisation pits):

```python
ev_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims})
etype_pit = mp.solve_ultimate_pit(model, graph, econ, grades={"cu": sims.mean(axis=1)})
risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": sims})
p_shells = risk.probability_shells([0.2, 0.5, 0.8])
summary, _ = mp.shell_risk_profile(
    model, econ, np.vstack([p_shells, etype_pit.mask, ev_pit.mask]), grades={"cu": sims}
)
print(f"E-type pit blocks={int(etype_pit.mask.sum())}, mean val=${summary['value_mean'][3]:,.0f}, P10=${summary['value_p10'][3]:,.0f}")
print(f"EV pit     blocks={int(ev_pit.mask.sum())}, mean val=${summary['value_mean'][4]:,.0f}, P10=${summary['value_p10'][4]:,.0f}")
print(f"P80 shell  blocks={int(p_shells[2].sum())}, mean val=${summary['value_mean'][2]:,.0f}, P10=${summary['value_p10'][2]:,.0f}")
```

```text
E-type pit blocks=2819, mean val=$46,901,010, P10=$44,792,991
EV pit     blocks=3057, mean val=$47,067,519, P10=$44,965,399
P80 shell  blocks=2832, mean val=$46,396,076, P10=$44,298,031
```

![Block mining probability and realised value spread](images/l05_probability_shells_and_spread.png)

Notice three mathematical facts guaranteed by `mineplanning`:

1. Every probability shell $P_q$ is **automatically closed** under slope precedence without any repair heuristic, because if block $b$ appears in at least $q$ of the closed realisation pits, every predecessor of $b$ must also appear in at least those same pits.
2. The EV pit achieves the highest expected value across all closed pits (`$47.07M`), beating the E-type pit (`$46.90M`) on both mean and P10 here.
3. For underground stopes, `select_stopes_cvar`, `stope_cvar_frontier`, `solve_realisation_stopes`, and `stope_risk_profile` deliver the same stochastic discipline: exact per-realisation mass/metal/value balance, optional destination recourse (`cutoff_waste` or `best_destination`), and Benders scenario cuts for large ensembles.

!!! key "Key idea"
    No single realisation's optimal mine plan is the plan you should build. Use per-realisation runs to measure **inclusion probability** and **level inventory quantiles**, then optimize one physical layout across the full ensemble with `EV`, `pit_risk_frontier`, or `select_stopes_cvar`.

!!! pitfall "Pitfall"
    Passing `grades={"cu": sims}` with shape `(S, N)` instead of block-major `(N, S)` fails validation or mismatches block counts. Always orient realisation matrices as `(n_blocks, n_realisations)`.

!!! check "Check before you move on"
    - Is every probability shell `P_q` closed (`graph.is_closed(shell)`) and monotonically nested (`P80 <= P50 <= P20`)?
    - Does `summary["value_mean"]` equal the matrix product of shell masks with expected block values?
    - For stopes, does `cvar` equal the exact mean of the worst $\alpha$ fraction of `scenario_values`?

!!! seealso "See also"
    - Case study: [3. Geological uncertainty and risk](../case-studies/03-geological-uncertainty-and-risk.md)
    - Guide: [Acceptance checks](../guide/acceptance-checks.md)
    - Examples: [03 Pseudoflow pit and shells](../examples/03-pseudoflow-pit-and-shells.md), [04 Stope selection](../examples/04-stope-selection.md)
