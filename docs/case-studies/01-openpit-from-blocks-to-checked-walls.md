# Open-pit from blocks to checked walls

This study follows a copper porphyry deposit (36 x 36 x 10 grid of 10 m blocks) through the complete open-pit engineering pipeline: multi-destination valuation, anisotropic slope precedence, warm-started nested shells, width-enforced pushbacks, parametric bench-berm-ramp design, exact reconciliation, waste dump sizing, and 2D limit-equilibrium slope checks under both dry and groundwater conditions.

!!! learn "Study scope and decision"
    - **Deposit**: 12,960 blocks with two structural domains (west steep `68 deg`, east flatter `60 deg`) and two rock-mass weathering zones (weathered above `z = 60 m`, fresh below).
    - **Destinations**: waste dump, heap leach (`55%` recovery), and concentrator mill (`88%` recovery).
    - **Key engineering question**: does the designed pit with an `18 m` spiral ramp keep its reserve value and pass a `FoS >= 1.30`, `PoF <= 0.05` overall slope criterion once a tilted water table is present?

!!! step "Step 1: Block valuation, precedence graph, and nested shells"
    Build the two-domain `SlopeSectorTable`, generate the 3D `PrecedenceGraph` (`max_bench_span=4`), and run warm-started Hochbaum pseudoflow across 14 revenue factors (`0.35` to `1.20`):

```python
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
rfs = np.linspace(0.35, 1.20, 14)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
```

```text
PrecedenceGraph(12960 nodes, 345960 arcs)
Ultimate pit (RF=1.0): 4085 blocks, ore=9.31 Mt, waste=1.41 Mt, SR=0.15, value=$68.71M
```

!!! step "Step 2: Width-enforced pushbacks"
    Cut 3 tonnage-balanced mining phases from the nested shells while enforcing a `20 m` floor mining width and a `30 m` pushback cutback width:

```python
pb = mp.select_pushbacks(
    model,
    graph,
    econ,
    mp.PushbackRules(
        num_phases=3,
        min_mining_width_m=20.0,
        min_pushback_width_m=30.0,
        tonnage_bounds_ratio=(0.45, 2.2),
    ),
    shells=pb_shells,
)
```

<div class="bt-compare" markdown>

| Phase | Rock (Mt) | Ore (Mt) | Strip ratio | Ore Cu (%) | Value (M$) |
| --- | --- | --- | --- | --- | --- |
| Phase 0 | 4.57 | 4.54 | 0.01 | 0.380 | 54.27 |
| Phase 1 | 0.25 | 0.10 | 1.41 | 0.136 | -0.42 |
| Phase 2 | 3.40 | 2.50 | 0.36 | 0.198 | 3.50 |
| Width loss | 2.50 | - | - | - | - |

</div>

![Nested pit shells and width-enforced pushbacks](images/cs01_shells_and_pushbacks.png)

Phase 0 captures `$54.27M` (79% of ultimate pit value) at `0.380% Cu` and virtually zero strip ratio (`0.01`), creating an immediate cash-flow starter pit. Enforcing `30 m` pushback width trims `2.50 Mt` of narrow slivers from the raw shell envelope, accounted for explicitly in `pb.width_loss_tonnes`.

!!! step "Step 3: Parametric pit design, spiral ramp, reconciliation, and dump"
    Turn the ultimate pit shell into 10 designed benches with an `18 m` wide spiral haul ramp at `10%` gradient exiting north at `(180, 385, 100)`, replay its recipe to verify bit-for-bit determinism, reconcile every bench back to the block model, and design a 7-lift waste dump:

```python
ramp = mp.RampRule(
    exit_point=(180.0, 385.0, 100.0),
    exit_azimuth_deg=0.0,
    width_m=18.0,
    max_gradient=0.10,
    min_turn_radius_m=16.0,
)
pit = mp.design_pit(
    design_model, upit.mask, design_slopes, ramps=[ramp], min_floor_width_m=30.0, smoothing_radius_m=20.0
)
rec = pit.reconcile(design_model, econ)
dump = mp.design_dump(toe, repose_angle_deg=37.0, lift_height_m=10.0, berm_setback_m=8.0)
```

```text
DesignedPit(10 benches, floor 0.0 m, 1051 ramp stations, 0 validation errors), ramp plan=1222 m
Reconciliation tonnes: shell=10.72 Mt, disc=+0.54 Mt, ramp=+0.88 Mt, design=12.14 Mt
Reconciliation value:  shell=$68.71M, disc=$-1.39M, ramp=$-1.46M, design=$65.86M
Waste dump: DesignedDump(7 lifts, volume_m3=1839661.2, stop="apex")
```

![Designed pit strings, spiral ramp, and bench-by-bench reconciliation](images/cs01_design_and_reconciliation.png)

The bench-by-bench accounting shows the true cost of making the shell mineable: smoothing bench strings adds `+0.54 Mt` of extra stripping (`-$1.39M`), and cutting the `1,222 m` spiral ramp adds `+0.88 Mt` (`-$1.46M`), bringing final reconciled design value to `$65.86M` (`95.9%` of the mathematical shell).

!!! step "Step 4: 2D limit-equilibrium slope checks (dry vs phreatic surface)"
    Check all four wall sectors against `SlopeAcceptance(scale="overall", fos_min=1.30, pof_max=0.05)` under dry walls and under a tilted groundwater table `z_w(x, y) = 30 + 0.03 (x - 180)`:

<div class="bt-compare" markdown>

| Wall sector | Dry MP FoS | Dry pass | Water-table MP FoS | Water-table PoF | Wet pass |
| --- | --- | --- | --- | --- | --- |
| Sector 0 | 1.86 | True | 1.11 | 0.3638 | False |
| Sector 1 | 1.75 | True | 1.05 | 0.4725 | False |
| Sector 2 | 1.83 | True | 1.27 | 0.4075 | False |
| Sector 3 | 1.85 | True | 1.18 | 0.3550 | False |

</div>

![Worst wet wall section and dry vs phreatic sector FoS](images/cs01_slope_stability.png)

!!! key "Engineering decision"
    Under dry conditions every sector comfortably clears `FoS >= 1.30` (`1.75` to `1.86`). Under the undepressurized phreatic surface, pore pressure along the lower fresh benches drops overall FoS to `1.05` to `1.27` with probabilities of failure between `35.5%` and `47.3%`. **Action**: install perimeter dewatering wells and horizontal drain holes to depressurize the walls below `z = 15 m` before committing to the deeper pushback, or flatten the lower inter-ramp angles and re-run Step 1.

!!! check "Invariants verified in this study"
    - Every nested shell and pushback phase passes `graph.is_closed(...)` and monotonic nesting.
    - `DesignedPit.is_valid` reports `0` geometry errors and `replay_pit_design` reproduces every vertex bit for bit.
    - On every bench, `tonnes_shell + tonnes_delta_discretization + tonnes_delta_ramp == tonnes_design` to `1e-11`.
    - Every slice of the worst limit-equilibrium section closes vertical force balance to `1e-10`.

!!! seealso "See also"
    - Guide: [Parametric pit and dump design](../guide/pit-design.md), [Limit-equilibrium slope checks](../guide/slope-checks.md)
    - Next case study: [2. Underground vein stopes and decline](02-underground-vein-stopes-and-decline.md)
