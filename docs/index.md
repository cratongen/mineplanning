---
title: mineplanning
---

# mineplanning

<div class="mp-hero" markdown>

![mineplanning](brand/wordmark-black.svg#only-light){ width="372" }
![mineplanning](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="mp-pitch">Open-pit and underground mine planning on a block model: block value, slope precedence, pits and pushbacks, stopes and their development, pit and dump design, and slope checks.</p>

[Install](install.md){ .md-button .md-button--primary }
[Guide](guide/value-and-precedence.md){ .md-button }
[Examples](examples/01-value-and-precedence.md){ .md-button }

</div>

mineplanning takes a block model and turns it into mine plans. On the open-pit side it values each
block, builds the slope precedence, finds the ultimate pit and nested shells, cuts pushbacks that keep
a minimum mining width, designs benches, berms, ramps and dumps, and checks the designed walls with
limit equilibrium. On the underground side it lays a stope framework over a vein, generates stope
shapes with dilution skins, selects the most valuable set that keeps its pillars, and lays out the
decline, accesses and ore drives that reach it.

The core is Rust and the Python package is `import mineplanning as mp`. NumPy is the only runtime
dependency. Every operation is a top-level function, and every result is the same on any number of
threads. Lengths are metres and densities t/m3.

mineplanning is alpha software at version 0.1.0 and is not on PyPI yet. You build it from source
([Install](install.md)).

## Quick start

Build it from a clone of the repository, then run Python in its environment:

```sh
mise install
mise run py:build
mise exec -- uv run --no-sync python
```

Find the ultimate pit of a small copper deposit, 20 x 20 x 8 blocks of 10 m:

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

The model here is a plain mapping of NumPy arrays. Any object whose `__minetypes__()` dict has kind
`block_model` or `grid` works the same way ([Protocol](protocol.md)).

## Areas

| Area | Entry points | Guide |
| --- | --- | --- |
| Block value and slope precedence | `EconomicModel`, `evaluate_economics`, `SlopeSectorTable`, `build_slope_precedence` | [Block value and slope precedence](guide/value-and-precedence.md) |
| Ultimate pit and nested shells | `solve_ultimate_pit`, `solve_nested_shells`, `pseudoflow_max_closure` | [Ultimate pit and nested shells](guide/ultimate-pit-and-shells.md) |
| Pushbacks and pit reserves | `select_pushbacks`, `evaluate_pit_reserves` | [Pushbacks and pit reserves](guide/pushbacks-and-pit-reserves.md) |
| Stope frameworks and candidates | `StopeFramework`, `StopeRules`, `generate_stope_candidates` | [Underground frameworks and stope candidates](guide/stope-candidates.md) |
| Pillar conflicts and stope selection | `build_pillar_conflicts`, `select_stopes`, `select_stopes_cvar`, `merge_stope_pools`, `select_stope_designs`, `solve_realisation_stopes`, `stope_risk_profile`, `solve_lp`, `solve_mip` | [Pillar conflicts and stope selection](guide/stope-selection.md) |
| Underground development | `dubins_path_3d`, `design_underground_development`, `optimize_stopes_with_development`, `locate_shaft_and_orepass`, `npv_access_junction` | [Underground development and graded Dubins paths](guide/underground-development.md) |
| Pit and dump design | `design_pit`, `DesignedPit.reconcile`, `pit_panels`, `design_dump` | [Parametric pit and dump design](guide/pit-design.md) |
| Slope checks | `check_pit_slopes`, `check_section_2d` | [Limit-equilibrium slope checks](guide/slope-checks.md) |
| Acceptance checks | the tests and the asserts in each example | [Acceptance checks](guide/acceptance-checks.md) |

## In the cratongen family

mineplanning imports no other cratongen library, and none imports it. The libraries exchange data as
plain dicts of NumPy arrays: an object hands one out from its `__minetypes__()` method, with a
`protocol` version (1) and a `kind`.

- Block models come in from boitata (a `BlockModel`, kind
  `block_model`) and from orebodies (seeded synthetic
  deposits, passed as their arrays in a mapping with `origin`, `size`, `count` and `columns`).
- Solids, surfaces and strings go out as kind `mesh` and `polylines`, which
  wireframes reads for mesh booleans, clipping and block
  fractions. When wireframes is installed, `DesignedPit.to_surface` uses it to clip a pit to the
  ground.
- Reserve tables (kind `table`), precedence arcs, bench-phase panels, stope solids and development
  layouts go out to minescheduling, which schedules
  them. minescheduling also reuses the Rust crates `mineplanning-core` and `mineplanning-solver`.

[Protocol](protocol.md) lists every kind mineplanning reads and writes, with the grid rule.

## Where to go next

| Page | What it covers |
| --- | --- |
| [Install](install.md) | A build from source with mise, the Python versions, the optional sibling checkout |
| [Guide](guide/value-and-precedence.md) | Each area: what it computes, its arguments and rules, and a short example |
| [Examples](examples/01-value-and-precedence.md) | One full script per area on seeded data, with its printed output |
| [Protocol](protocol.md) | The `__minetypes__` kinds mineplanning reads and writes |
| [API reference](api/value-and-precedence.md) | Every public class and function, from the docstrings |
