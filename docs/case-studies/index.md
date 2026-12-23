# Case studies

Three worked mine planning studies built on the realistic 3D deposits in `mp.datasets`,
taking industry-scale block models from raw geology to verified engineering decisions.
Every number, table, and figure is produced by a runnable script that asserts exact mass,
metal, geometry, and limit-equilibrium invariants.

<div class="grid cards" markdown>

-   :material-terrain: **[1. Open-pit from blocks to checked walls](01-openpit-from-blocks-to-checked-walls.md)**

    ---

    Cordillera Cu-Au porphyry (56,448 blocks of 15 m beneath 3D terrain): four geotechnical
    domains, warm-started nested shells, 3 positive-value pushbacks, 17-bench pit design
    with a 28 m spiral haul ramp, bench reconciliation, waste dump sizing, and 2D dry vs
    groundwater slope stability checks.

-   :material-mine: **[2. Underground vein stopes and decline](02-underground-vein-stopes-and-decline.md)**

    ---

    Archean steeply dipping gold vein (6 sublevels across plunging ore shoots): oriented
    stope framework with dilution skins, paste-fill fixed-cost sizing, coupled 2.3 km
    graded Dubins decline, deep hoisting shaft and orepass placement (26.2 Mt), and NPV
    junction optimization.

-   :material-chart-bell-curve-cumulative: **[3. Geological uncertainty and risk](03-geological-uncertainty-and-risk.md)**

    ---

    20 spatially correlated 3D grade realisations on both deposits: E-type vs EV pits,
    slope-closed probability shells, open-pit risk frontiers, underground CVaR Pareto
    frontiers with union candidate pools, destination recourse, and per-level tonnage risk.

</div>

!!! seealso "See also"
    - [Learn](../learn/index.md): conceptual foundations behind the methods used in these studies.
    - [Examples](../examples/01-value-and-precedence.md): focused single-topic scripts with recorded outputs.
    - [Datasets](../api/datasets.md): the deterministic 3D deposit generators and MineLib loader.
    - [Acceptance checks](../guide/acceptance-checks.md): the exact mathematical invariants verified across every workflow.
