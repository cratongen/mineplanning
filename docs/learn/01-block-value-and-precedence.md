# Block value and precedence

Every open-pit mine plan begins with two questions for every block in the resource model: **what is this block worth if we mine it**, and **which blocks above it must be removed first to reach it safely**?

!!! learn "What you'll learn"
    - How multi-destination routing turns block grades and costs into a single block economic value.
    - The difference between marginal cut-off grade and break-even cut-off grade.
    - How geotechnical domain and azimuth rules become a directed 3D precedence graph.
    - Why mining every positive-value block naively ignores stripping economics.

## Destination routing and cut-off grades

Once a block is blasted, the mine must choose where to send it: waste dump, heap leach, concentrator mill, or another process stream. Each `Destination` carries a mining cost, processing cost, metallurgical recovery, and net metal price (price minus selling cost). For a single block, the optimal destination is simply the one with the highest net dollar value per tonne.

<figure class="bt-figure">
--8<-- "svg/l01-value-and-precedence.svg"
<figcaption><b>Figure 1.</b> Left: piecewise-linear net value per tonne across waste, leach, and mill destinations, showing the marginal and break-even cut-off grades. Right: the upward 3D slope precedence cone that constrains access to block <code>b</code>.</figcaption>
</figure>

??? math "The math: block economic value and cut-offs"
    For a block of mass $T_b = \rho_b \Delta x \Delta y \Delta z$ (tonnes) and grade $g_b$, the net value at destination $d$ under revenue factor $\lambda > 0$ is:

    $$v_{b,d} = T_b \left( \lambda s_d g_b R_d (P_d - S_d) - c^{\text{proc}}_d - c^{\text{mine}}_d \right)$$

    where $s_d$ is the grade unit scale (for example $0.01$ for `% Cu`), $R_d$ is metallurgical recovery, $P_d - S_d$ is net price, $c^{\text{proc}}_d$ is processing cost per tonne, and $c^{\text{mine}}_d$ is mining cost per tonne. A waste destination has value $v_{b,\text{waste}} = -T_b (c^{\text{mine}}_{\text{waste}} + c^{\text{proc}}_{\text{waste}})$, where $c^{\text{proc}}_{\text{waste}}$ accounts for acid rock drainage or rehandling treatment when non-zero. The block's economic value is $v_b = \max_d v_{b,d}$.

    - **Marginal cut-off** (breakeven vs the cheapest active waste destination once mined): $g_{\text{marg}} = \dfrac{(c^{\text{mine}}_d - c^{\text{mine}}_{\text{waste}}) + (c^{\text{proc}}_d - c^{\text{proc}}_{\text{waste}})}{\lambda s_d R_d (P_d - S_d)}$. When ore and waste share the same mining cost, waste treatment is zero, and $\lambda = 1$, this simplifies to $\dfrac{c^{\text{proc}}_d}{s_d R_d (P_d - S_d)}$.
    - **Break-even cut-off** (covers mining plus processing): $g_{\text{BE}} = \dfrac{c^{\text{proc}}_d + c^{\text{mine}}_d}{\lambda s_d R_d (P_d - S_d)}$.

    Note that `evaluate_economics` models metallurgical recovery $R_d$ only and assumes pre-diluted SMU block grades; apply mining dilution and mining recovery to the input grades or `revenue_per_t_attr` when modelling open-pit ore loss separately.

!!! key "Key idea"
    Blocks between the marginal cut-off and the break-even cut-off have negative total value ($v_b < 0$), yet they still go to the mill or leach pad **if** they have to be excavated anyway to expose deeper ore, because processing them loses less money than dumping them as waste.

## Slope precedence graphs

Open-pit walls cannot stand vertically. Geotechnical engineers divide the deposit into domains and specify face angle, bench height, and catch-berm width by wall azimuth in a `SlopeSectorTable`. Note that `wall_azimuth_deg` uses the **outward wall normal** (north wall `0`, east wall `90`, south wall `180`, west wall `270`), which is 180 degrees opposite to geotechnical wall dip direction (into the pit). From those inter-ramp angles, `build_slope_precedence` builds a `PrecedenceGraph` of directed `(successor, predecessor)` arcs: mining block `b` requires mining every block inside the upward cone above `b` up to `max_bench_span` benches high.

On a synthetic 24 x 24 x 10 copper block model split into a steeper west domain (`68 deg` face, `5.5 m` berm) and a flatter east domain (`60 deg` face, `7.0 m` berm):

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 24, 24, 10
n = nx * ny * nz
rng = np.random.default_rng(101)
idx = np.arange(n)
ix, iy, iz = idx % nx, (idx // nx) % ny, idx // (nx * ny)
r2 = ((ix - 11.5) / 5.5) ** 2 + ((iy - 11.5) / 5.5) ** 2
cu = rng.lognormal(-0.55, 0.32, n) * np.exp(-0.5 * r2) * (0.65 + 0.045 * iz)

model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {
        "density": np.full(n, 2.7),
        "cu": cu,
        "domain": np.where(ix < nx // 2, 1, 2).astype(np.int32),
    },
}
slopes = mp.SlopeSectorTable(
    [
        mp.SlopeSectorRow(1, 0.0, 68.0, 10.0, 5.5, 4.0),
        mp.SlopeSectorRow(2, 0.0, 60.0, 10.0, 7.0, 4.5),
    ]
)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination("leach", grade_attr="cu", price=8500.0, selling_cost=500.0, recovery=0.55, grade_scale=0.01, mining_cost_per_t=2.5, processing_cost_per_t=4.0),
        mp.Destination("mill", grade_attr="cu", price=8500.0, selling_cost=500.0, recovery=0.88, grade_scale=0.01, mining_cost_per_t=2.5, processing_cost_per_t=14.0),
    ]
)
graph = mp.build_slope_precedence(model, slopes, max_bench_span=8)
val = mp.evaluate_economics(model, econ)
ore = val.ore_tonnes > 0
closure = graph.closure_of(ore)
print(f"leach marginal={econ.marginal_cutoff('leach'):.3f}, breakeven={econ.breakeven_cutoff('leach'):.3f}")
print(f"mill  marginal={econ.marginal_cutoff('mill'):.3f}, breakeven={econ.breakeven_cutoff('mill'):.3f}")
print(graph)
print(f"ore blocks={int(ore.sum())}, ore value=${val.value[ore].sum():,.0f}")
print(f"closure blocks={int(closure.sum())}, closure value=${val.value[closure].sum():,.0f}")
```

```text
leach marginal=0.091, breakeven=0.148
mill  marginal=0.199, breakeven=0.234
PrecedenceGraph(5760 nodes, 208122 arcs)
ore blocks=3205, ore value=$45,013,860
closure blocks=4959, closure value=$33,174,360
```

![Block destinations and economic value curve](images/l01_destinations_and_section.png)

Notice what just happened: taking the slope closure of **all** 3,205 ore blocks forces the mine to strip 1,754 additional waste blocks above deep marginal ore, dropping total value from `$45.01M` to `$33.17M`. Chapter 2 shows how to pick the exact closed subset that maximizes total value.

!!! pitfall "Pitfall"
    Setting `max_bench_span` too low distorts pit walls on cubic blocks: `max_bench_span=1` produces a coarse staircase that can distort diagonal wall angles by more than 10 degrees, and even `max_bench_span=4` can steepen a `46.4 deg` inter-ramp wall to `53.1 deg` along grid axes. Keep `max_bench_span=8` so multi-bench knight's-move arcs capture both steep angles and intermediate azimuths accurately.

!!! check "Check before you move on"
    - Does `val.tonnes.sum()` equal the sum of `density * cell_volume` over all non-air blocks?
    - Does `graph.is_closed(closure)` return `True`?
    - Do you understand why `closure_of(ore)` is feasible for slopes, yet rarely optimal?

!!! seealso "See also"
    - Guide: [Block value and slope precedence](../guide/value-and-precedence.md)
    - Example: [01 Value and precedence](../examples/01-value-and-precedence.md)
    - Next chapter: [2. Ultimate pits and shells](02-ultimate-pits-and-shells.md)
