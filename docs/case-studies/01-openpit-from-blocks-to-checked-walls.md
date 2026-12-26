# Open-pit from blocks to checked walls

This study runs the open-pit workflow on the Cordillera Cu-Au porphyry (`mp.datasets.porphyry_cu_au(scale="standard")`, 56 x 56 x 18 blocks of 15 m, 47,218 rock blocks beneath 3D terrain). You value blocks across waste, heap leach, and flotation mill destinations, build multi-domain slope precedence, solve warm-started nested shells, cut width-enforced pushbacks, design 17 benches with a 28 m spiral ramp under 3D topography, reconcile every bench, size a waste dump, and check 2D limit-equilibrium slope stability dry and under groundwater.

!!! note "Study basis and question"
    - **Deposit:** 840 x 840 x 270 m block model (2,220 to 2,490 m RL) with a barren 45 m leached cap, supergene chalcocite blanket, two-lobe hypogene sulphide core, post-mineral dacite dike, and four geotechnical domains (weathered cap, west volcanics, east fractured shear, deep potassic intrusive).
    - **Economics:** Cu `$9,200/t`, TC/RC and freight `$650/t`, mining `$2.85/t`, heap leach (`58%` recovery, `$5.40/t`), flotation mill (`89%` recovery, `$15.50/t`).
    - **Engineering question:** Does a 17-bench design with a `28 m` two-lane spiral ramp preserve reserve value under 3D topography and satisfy Read and Stacey (2009) overall wall acceptance (`FoS >= 1.30`, `PoF <= 0.05`) when an undepressurized phreatic surface is present?

## Step 1: Block valuation, precedence graph, and nested shells

Load the deposit bundle, build the multi-domain `PrecedenceGraph` (`max_bench_span=6`), and run warm-started Hochbaum pseudoflow across 19 revenue factors (`0.30` to `1.20`):

```python
bundle = mp.datasets.porphyry_cu_au(seed=2026, scale="standard")
model, slopes, econ = bundle["model"], bundle["slopes"], bundle["econ"]
graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
rfs = np.linspace(0.30, 1.20, 19)
shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=rfs, warm_start=True)
upit = mp.solve_ultimate_pit(model, graph, econ, revenue_factor=1.0)
```

```text
PrecedenceGraph(56448 nodes, 1446273 arcs) (47218 rock blocks)
Ultimate pit (RF=1.0): 14955 blocks, ore=71.16 Mt, waste=58.53 Mt, SR=0.82, value=$637.68M
```

## Step 2: Width-enforced pushbacks

Cut 3 tonnage-balanced mining phases from 16 nested shells (`RF = 0.25` to `1.00`) with a `30 m` starter floor width and `22 m` minimum pushback cutback width:

```python
pb = mp.select_pushbacks(
    model,
    graph,
    econ,
    mp.PushbackRules(
        num_phases=3,
        min_mining_width_m=30.0,
        min_pushback_width_m=22.0,
        tonnage_bounds_ratio=(0.35, 2.2),
    ),
    shells=pb_shells,
)
```

<div class="bt-compare" markdown>

| Phase | Rock (Mt) | Ore (Mt) | Strip ratio | Ore Cu (%) | Value (M$) |
| --- | --- | --- | --- | --- | --- |
| Phase 0 (starter) | 64.69 | 36.68 | 0.76 | 0.411 | 462.40 |
| Phase 1 (SE lobe) | 38.94 | 23.15 | 0.68 | 0.308 | 150.48 |
| Phase 2 (final cutback) | 26.06 | 11.33 | 1.30 | 0.270 | 24.80 |
| Width loss | 0.00 | 0.00 | - | - | 0.00 |

</div>

![Nested pit shells and width-enforced pushbacks](images/cs01_shells_and_pushbacks.png)

All three pushbacks earn positive standalone margin with zero width loss against the `129.70 Mt` ultimate pit envelope. Phase 0 targets the NW supergene and hypogene core, bringing forward `$462.40M` (`72.5%` of pit value) at `0.411% Cu`. Phase 1 expands into the SE lobe (`$150.48M`), and Phase 2 mines the final `1.30` strip-ratio cutback (`$24.80M`).

## Step 3: Parametric pit design, reconciliation, and waste dump

Convert the ultimate pit shell into 17 designed 15 m benches (`2,220 m RL` floor) clipped to the 3D terrain mesh, insert a `28 m` two-lane spiral haul ramp at `10%` maximum gradient exiting SW into the valley, reconcile every bench against the block model, and size the western valley starter waste dump:

```python
pit = mp.design_pit(
    design_model,
    upit.mask,
    bundle["design_slopes"],
    ramps=[bundle["ramp"]],
    min_floor_width_m=60.0,
    smoothing_radius_m=30.0,
    topography=bundle["topography"],
)
rec = pit.reconcile(design_model, econ)
dump = mp.design_dump(bundle["dump_toe"], repose_angle_deg=37.0, lift_height_m=15.0, berm_setback_m=10.0)
```

```text
DesignedPit(17 benches, floor 2220.0 m, 2183 ramp stations, 0 validation errors), ramp plan=2567 m
Reconciliation tonnes: shell=129.70 Mt, disc=+13.53 Mt, ramp=+9.40 Mt, design=152.63 Mt
Reconciliation value:  shell=$637.68M, disc=$-47.72M, ramp=$-24.68M, design=$565.29M
Waste dump: DesignedDump(7 lifts, volume_m3=8178522.1, stop="apex") (8.18 Mm3 loose capacity)
```

![Designed pit strings, spiral ramp, and bench-by-bench reconciliation](images/cs01_design_and_reconciliation.png)

Turning the block shell into a truck-mineable design adds `+13.53 Mt` from bench smoothing and minimum floor width (`-$47.72M`) plus `+9.40 Mt` for the `2,567 m` spiral ramp (`-$24.68M`). The reconciled design preserves `$565.29M` (`88.6%` of shell value). The `550 x 380 m` starter valley dump holds `8.18 Mm3` loose capacity across 7 lifts, enough for early pre-stripping while showing that full life-of-mine waste (about `40 Mm3` loose at 1.35 swell) needs a second dump stage.

## Step 4: 2D limit-equilibrium slope checks

Check all four azimuthal wall sectors across the four geotechnical domains against `SlopeAcceptance(scale="overall", fos_min=1.30, pof_max=0.05, source="Read & Stacey (2009)")` under dry conditions and under an undepressurized phreatic surface:

<div class="bt-compare" markdown>

| Wall sector | Dry MP FoS | Dry pass | Water-table MP FoS | Water-table PoF | Wet pass |
| --- | --- | --- | --- | --- | --- |
| Sector 0 (NE) | 1.37 | True | 0.93 | 0.8363 | False |
| Sector 1 (SE) | 1.43 | True | 1.03 | 0.2825 | False |
| Sector 2 (SW) | 1.55 | True | 1.30 | 0.0015 | False |
| Sector 3 (NW) | 1.35 | True | 0.97 | 0.6763 | False |

</div>

![Worst wet wall section and dry vs phreatic sector FoS](images/cs01_slope_stability.png)

## Engineering decision

Every wall sector meets Read and Stacey acceptance when drained (`FoS = 1.35` to `1.55`). Under an undepressurized water table, pore pressures behind the 220 m walls drop Morgenstern-Price FoS to `0.93` to `1.03` on the NE, SE, and NW sectors (`PoF = 28%` to `84%`) and hold the SW sector on the `1.30` limit. Commit to perimeter dewatering wells and sub-horizontal drain holes ahead of Phase 1, or flatten the NE and NW inter-ramp angles and rerun Step 1.

## Verified invariants

- Every nested shell and pushback passes `graph.is_closed(...)` and monotonic nesting.
- `DesignedPit.is_valid` reports `0` geometry errors under 3D topography, and `replay_pit_design` reproduces every vertex bit for bit.
- On every bench, `tonnes_shell + tonnes_delta_discretization + tonnes_delta_ramp == tonnes_design` holds within `1e-11`.
- Every slice on the critical limit-equilibrium section closes vertical force balance within `1e-10`.

Run the script from a clone with `mise exec -- uv run --no-sync python docs/case-studies/scripts/cs01_openpit.py`.

!!! seealso "See also"
    - Guide: [Parametric pit and dump design](../guide/pit-design.md), [Limit-equilibrium slope checks](../guide/slope-checks.md)
    - Next study: [2. Underground vein stopes and decline](02-underground-vein-stopes-and-decline.md)
