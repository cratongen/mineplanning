---
title: mineplanning
hide: [navigation, toc]
---

# mineplanning

<div class="mp-hero" markdown>

![mineplanning](brand/wordmark-black.svg#only-light){ width="372" }
![mineplanning](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="mp-pitch">Open-pit and underground mine planning on a block model: block value, slope precedence, pits and pushbacks, stopes and their development, parametric pit and dump design, and limit-equilibrium slope checks.</p>

[Install](install.md){ .md-button .md-button--primary }
[Examples](examples/01-value-and-precedence.md){ .md-button }
[API](api/value-and-precedence.md){ .md-button }

</div>

`mineplanning` turns a block model into checked open-pit and underground engineering plans. You run every kernel in double-precision Rust through Python bindings (`import mineplanning as mp`), with NumPy as the sole required runtime dependency and deterministic outputs across thread counts.

## Start here

<ol class="bt-path" markdown>
<li markdown="block">**[Install](install.md)**

Install prebuilt wheels with `pip install "mineplanning[plot]"` or build from source with `mise`.
</li>
<li markdown="block">**[Guide](guide/value-and-precedence.md)**

Six domain guides covering block economics, pits, pushbacks, stopes, development, pit design, slopes, and `__minetypes__`.
</li>
<li markdown="block">**[Examples](examples/01-value-and-precedence.md)**

Six runnable scripts with recorded outputs, quantitative assertions, and engineering figures.
</li>
<li markdown="block">**[Case studies](case-studies/index.md)**

Three full deposit studies taking 3D models from raw blocks to checked walls, declines, and risk frontiers.
</li>
</ol>

## Quick start

Find the ultimate pit of a seeded copper deposit (20 x 20 x 8 blocks of 10 m):

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 20, 20, 8
i = np.arange(nx * ny * nz)
ix, iy, iz = i % nx, (i // nx) % ny, i // (nx * ny)
cu = 1.2 * np.exp(-(((ix - 9.5) / 4) ** 2 + ((iy - 9.5) / 4) ** 2)) * (0.6 + 0.05 * iz)
model = {
    "origin": (0.0, 0.0, 0.0),  # minimum corner of cell (0, 0, 0)
    "size": (10.0, 10.0, 10.0),
    "count": (nx, ny, nz),
    "columns": {"density": np.full(i.size, 2.7), "cu": cu, "domain": np.ones(i.size, np.int32)},
}
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 65.0, 10.0, 5.3, 4.0)])
graph = mp.build_slope_precedence(model, slopes, max_bench_span=4)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.5,
            processing_cost_per_t=14.0,
        ),
    ]
)
pit = mp.solve_ultimate_pit(model, graph, econ)
print(graph)
print(f"{pit.mask.sum()} blocks, ore {pit.ore_tonnes:,.0f} t, strip ratio {pit.strip_ratio:.2f}")
print(f"value {pit.total_value:,.0f}, closed: {graph.is_closed(pit.mask)}")
```

```text
PrecedenceGraph(3200 nodes, 73512 arcs)
980 blocks, ore 1,501,200 t, strip ratio 0.76
value 25,362,880, closed: True
```

The model above is a plain dict of NumPy arrays. Any object whose `__minetypes__()` dict has kind `block_model` or `grid` works the same way ([Protocol and acceptance checks](guide/protocol-and-acceptance.md)).

## Modules

<div class="grid cards" markdown>

-   :material-currency-usd: **[Block value and slope precedence](guide/value-and-precedence.md)**

    ---

    Multi-destination block economics, per-block revenue and cost columns, cut-off grades, and anisotropic 3D slope precedence graphs.

-   :material-layers-triple-outline: **[Ultimate pits and pushbacks](guide/ultimate-pits-and-pushbacks.md)**

    ---

    Warm-started Hochbaum pseudoflow shells, probability shells, risk frontiers, width-enforced pushbacks, and bench-phase reserve tables.

-   :material-graph-outline: **[Underground stopes and development](guide/stopes-and-development.md)**

    ---

    Oriented vein frameworks, dilution skins, pillar-conflict MIP and CVaR selection, graded 3D Dubins declines, shafts, and NPV junctions.

-   :material-compass-outline: **[Parametric pit and dump design](guide/pit-design.md)**

    ---

    Bench-berm-ramp pit strings, draped waste dumps, deterministic replay, exact shell-to-design reconciliation, and closed meshes.

-   :material-slope-downhill: **[Limit-equilibrium slope checks](guide/slope-checks.md)**

    ---

    Automated 2D wall sections, Bishop, Spencer, and Morgenstern-Price slices, 3D phreatic surfaces, Hoek-Brown strengths, and Monte Carlo PoF.

-   :material-swap-horizontal: **[Protocol and acceptance checks](guide/protocol-and-acceptance.md)**

    ---

    Plain-dict `__minetypes__` data exchange, grid and unit conventions, error hierarchy, and verification tests.

</div>
