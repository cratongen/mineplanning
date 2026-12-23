---
title: mineplanning
hide: [navigation, toc]
---

# mineplanning

<div class="mp-hero" markdown>

![mineplanning](brand/wordmark-black.svg#only-light){ width="372" }
![mineplanning](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="mp-pitch">Open-pit and underground mine planning on a block model: block value, slope precedence, pits and pushbacks, stopes and their development, parametric pit and dump design, and limit-equilibrium slope checks.</p>

[Get started](#start-here){ .md-button .md-button--primary }
[Examples](examples/01-value-and-precedence.md){ .md-button }
[API reference](api/value-and-precedence.md){ .md-button }

</div>

mineplanning turns a block model into checked open-pit and underground engineering plans. The core is Rust in double precision with Python bindings (`import mineplanning as mp`), NumPy is the only runtime dependency, every operation is a top-level function, and results are deterministic across thread counts.

## Start here

<ol class="bt-path" markdown>
<li markdown="block">**[Install](install.md)**

Install from PyPI with `pip install "mineplanning[plot]"` or build from source.
</li>
<li markdown="block">**[Learning track](learn/01-block-value-and-precedence.md)**

Five chapters from block economics and slope precedence to stochastic risk.
</li>
<li markdown="block">**[Quick tour](examples/01-value-and-precedence.md)**

Eight runnable scripts with verified outputs and rendered engineering figures.
</li>
<li markdown="block">**[Case studies](case-studies/index.md)**

Three full deposit studies, from raw block models to checked mine designs.
</li>
</ol>

## Quick start

Find the ultimate pit of a small copper deposit (20 x 20 x 8 blocks of 10 m):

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

The model is a plain dict of NumPy arrays. Any object whose `__minetypes__()` dict has kind `block_model` or `grid` works the same way ([Protocol](protocol.md)).

## With a coding agent

mineplanning ships complete `.pyi` type stubs, NumPy-style docstrings, and a zero-dependency plain-dict protocol (`__minetypes__`). Point a coding agent at the [organization guide](guide/organization.md) and [page finder](guide/finder.md), and inspect exact signatures straight from the installed package:

```sh
mise exec -- uv run --no-sync python -c "import inspect, mineplanning as mp; print(inspect.signature(mp.solve_nested_shells))"
```

## Modules

<div class="grid cards" markdown>

-   :material-school-outline: **[Learn](learn/index.md)**

    ---

    Five progressive chapters covering open-pit optimization, underground stoping, pit design, slope stability, and geological uncertainty.

-   :material-sitemap-outline: **[Guide](guide/organization.md)**

    ---

    How the library is organized, conventions, error hierarchy, and [which page answers your question](guide/finder.md).

-   :material-book-open-page-variant-outline: **[Case studies](case-studies/index.md)**

    ---

    Three end-to-end engineering studies: open-pit design to checked walls, underground vein stopes and decline, and stochastic risk frontiers.

-   :material-currency-usd: **[Block value and precedence](guide/value-and-precedence.md)**

    ---

    Multi-destination block economics, grade-dependent recovery, cut-off grades, and anisotropic 3D slope precedence graphs.

-   :material-layers-triple-outline: **[Ultimate pits and nested shells](guide/ultimate-pit-and-shells.md)**

    ---

    Warm-started Hochbaum pseudoflow maximum closure across revenue factors, expected-value pits, probability shells, and pit risk frontiers.

-   :material-chart-bar-stacked: **[Pushbacks and pit reserves](guide/pushbacks-and-pit-reserves.md)**

    ---

    Tonnage-balanced mining phases with morphological minimum-width enforcement and bench-phase-destination reserve tables.

-   :material-vector-polygon: **[Stope frameworks and candidates](guide/stope-candidates.md)**

    ---

    Oriented 3D vein lattices, section dynamic programming, planned hangingwall and footwall dilution skins, and rejection audits.

-   :material-graph-outline: **[Pillar conflicts and stope selection](guide/stope-selection.md)**

    ---

    Rib, sill, and substope conflict graphs, branch-and-cut MIP selection, design alternatives, destination recourse, and CVaR frontiers.

-   :material-road-variant: **[Underground development](guide/underground-development.md)**

    ---

    Graded 3D Dubins declines, level accesses, footwall drives, cost-coupled stope re-selection, shaft/orepass placement, and NPV junctions.

-   :material-compass-outline: **[Parametric pit and dump design](guide/pit-design.md)**

    ---

    Bench-berm-ramp pit strings, draped waste dumps, deterministic design replay, sub-blocked shell-to-design reconciliation, and closed meshes.

-   :material-slope-downhill: **[Limit-equilibrium slope checks](guide/slope-checks.md)**

    ---

    Automated 2D wall sections, Bishop, Spencer, and Morgenstern-Price slices, phreatic surfaces, Hoek-Brown and Mohr-Coulomb strengths, and PoF.

-   :material-swap-horizontal: **[Protocol and cratongen family](protocol.md)**

    ---

    Zero-coupling data exchange with boitata, orebodies, wireframes, and minescheduling via versioned `__minetypes__` dicts.

</div>
