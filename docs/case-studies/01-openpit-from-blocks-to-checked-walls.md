# Open-pit from blocks to checked walls

This study follows a copper porphyry deposit (36 x 36 x 10 grid of 10 m blocks) through the complete open-pit engineering pipeline: multi-destination valuation, anisotropic slope precedence, warm-started nested shells, width-enforced pushbacks, parametric bench-berm-ramp design, exact reconciliation, waste dump sizing, and 2D limit-equilibrium slope checks under both dry and groundwater conditions.

!!! learn "Study scope and decision"
    - **Deposit**: 12,960 blocks with two structural domains (west steep `68 deg`, east flatter `60 deg`) and two rock-mass weathering zones (weathered above `z = 60 m`, fresh below).
    - **Destinations**: waste dump, heap leach (`55%` recovery), and concentrator mill (`88%` recovery).
    - **Key engineering question**: does the designed pit with an `18 m` two-lane spiral ramp (for ~50-60 t trucks at `3.5x` truck width; 100-240 t haulers require `25-35 m`) keep its reserve value and pass a `FoS >= 1.30`, `PoF <= 0.05` overall slope criterion once an undepressurized phreatic surface is present?

!!! step "Step 1: Block valuation, precedence graph, and nested shells"
    Build the two-domain `SlopeSectorTable`, generate the 3D `PrecedenceGraph` (`max_bench_span=8` so `46.4 deg` walls stay within ~2.5 deg of the design IRA on cubic 10 m blocks), and run warm-started Hochbaum pseudoflow across 14 revenue factors (`0.35` to `1.20`):

```python
graph = mp.build_slope_precedence(model, slopes, max_bench_span=8)
rfs = np.linspace(0.35, 1.20, 14)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
```

```text
PrecedenceGraph(12960 nodes, 517086 arcs)
Ultimate pit (RF=1.0): 4085 blocks, ore=9.27 Mt, waste=1.45 Mt, SR=0.16, value=$68.59M
```

!!! step "Step 2: Width-enforced pushbacks"
    Cut 3 tonnage-balanced mining phases from the nested shells while enforcing a `20 m` starter-pit mining width (`Phase 0`) and a `30 m` pushback cutback width (`Phases 1 and 2`):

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
| Phase 0 | 4.58 | 4.55 | 0.01 | 0.383 | 55.14 |
| Phase 1 | 0.10 | 0.05 | 1.11 | 0.136 | -0.15 |
| Phase 2 | 3.38 | 2.25 | 0.50 | 0.186 | 1.08 |
| Width loss | 2.66 | - | - | - | - |

</div>

![Nested pit shells and width-enforced pushbacks](images/cs01_shells_and_pushbacks.png)

Phase 0 captures `$55.14M` (80% of ultimate pit value) at `0.383% Cu` and virtually zero strip ratio (`0.01`), creating an immediate cash-flow starter pit. Notice the practical diagnostic in Phases 1 and 2: enforcing a `30 m` cutback width across 3 phases on this compact `360 m` pipe defers most of the intermediate shell out of Phase 1 into Phase 2, leaving a thin, slightly negative-value Phase 1 (`0.10 Mt`, `-$0.15M`) and `2.66 Mt` (`24.8%`) of total width loss in `pb.width_loss_tonnes`. In practice, a small intermediate sliver with negative standalone value signals that the deposit should be mined in 2 pushbacks (or with a narrower cutback width / smaller shovel class) rather than forcing 3 separate stages.

!!! step "Step 3: Parametric pit design, spiral ramp, reconciliation, and dump"
    Turn the ultimate pit shell into 10 designed benches with an `18 m` wide two-lane spiral haul ramp (~50-60 t truck class) at `10%` gradient exiting north at `(180, 385, 100)`, replay its recipe to verify bit-for-bit determinism, reconcile every bench back to the block model, and design a 7-lift waste dump:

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
DesignedPit(10 benches, floor 0.0 m, 1056 ramp stations, 0 validation errors), ramp plan=1222 m
Reconciliation tonnes: shell=10.72 Mt, disc=+0.47 Mt, ramp=+0.88 Mt, design=12.07 Mt
Reconciliation value:  shell=$68.59M, disc=$-1.06M, ramp=$-1.49M, design=$66.04M
Waste dump: DesignedDump(7 lifts, volume_m3=1839661.2, stop="apex")
```

![Designed pit strings, spiral ramp, and bench-by-bench reconciliation](images/cs01_design_and_reconciliation.png)

The bench-by-bench accounting shows the true cost of making the shell mineable: smoothing bench strings adds `+0.47 Mt` of extra stripping (`-$1.06M`), and cutting the `1,222 m` spiral ramp adds `+0.88 Mt` (`-$1.49M`), bringing final reconciled design value to `$66.04M` (`96.3%` of the mathematical shell).

!!! step "Step 4: 2D limit-equilibrium slope checks (dry vs phreatic surface)"
    Check all four wall sectors against `SlopeAcceptance(scale="overall", fos_min=1.30, pof_max=0.05)` under dry walls and under a tilted undepressurized groundwater table at the weathered/fresh contact `z_w(x, y) = 60 + 0.03 (x - 180)`:

<div class="bt-compare" markdown>

| Wall sector | Dry MP FoS | Dry pass | Water-table MP FoS | Water-table PoF | Wet pass |
| --- | --- | --- | --- | --- | --- |
| Sector 0 | 1.86 | True | 0.98 | 0.5500 | False |
| Sector 1 | 1.78 | True | 1.01 | 0.4813 | False |
| Sector 2 | 1.78 | True | 1.05 | 0.2512 | False |
| Sector 3 | 1.85 | True | 0.99 | 0.5337 | False |

</div>

![Worst wet wall section and dry vs phreatic sector FoS](images/cs01_slope_stability.png)

!!! key "Engineering decision"
    Under dry conditions every sector comfortably clears `FoS >= 1.30` (`1.78` to `1.86`). Under the undepressurized phreatic surface (`z_w ≈ 60 m`), pore pressure along the lower fresh benches drops overall FoS to `0.98` to `1.05` with probabilities of failure between `25.1%` and `55.0%`. **Action**: install perimeter dewatering wells and horizontal drain holes to depressurize the walls below `z = 30 m` (where wet FoS recovers to `1.39` to `1.41` and `PoF <= 0.0015`) before committing to the deeper pushback, or flatten the lower inter-ramp angles and re-run Step 1.

!!! check "Invariants verified in this study"
    - Every nested shell and pushback phase passes `graph.is_closed(...)` and monotonic nesting.
    - `DesignedPit.is_valid` reports `0` geometry errors and `replay_pit_design` reproduces every vertex bit for bit.
    - On every bench, `tonnes_shell + tonnes_delta_discretization + tonnes_delta_ramp == tonnes_design` to `1e-11`.
    - Every slice of the worst limit-equilibrium section closes vertical force balance to `1e-10`.

!!! seealso "See also"
    - Guide: [Parametric pit and dump design](../guide/pit-design.md), [Limit-equilibrium slope checks](../guide/slope-checks.md)
    - Next case study: [2. Underground vein stopes and decline](02-underground-vein-stopes-and-decline.md)
