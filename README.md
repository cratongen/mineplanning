<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/mineplanning/main/docs/brand/mark-white.svg">
    <img src="https://raw.githubusercontent.com/cratongen/mineplanning/main/docs/brand/mark-black.svg" alt="mineplanning" width="120">
  </picture>
</p>

<h1 align="center">mineplanning</h1>

<p align="center">
  Open-pit and underground mine planning with a Rust core and Python bindings.<br>
  <a href="https://cratongen.github.io/mineplanning/">Docs</a> ·
  <a href="https://cratongen.github.io/mineplanning/examples/01-value-and-precedence/">Examples</a> ·
  <a href="https://cratongen.github.io/mineplanning/api/value-and-precedence/">API</a>
</p>

<p align="center">
  <a href="https://github.com/cratongen/mineplanning/actions/workflows/ci.yml"><img src="https://github.com/cratongen/mineplanning/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/cratongen/mineplanning/actions/workflows/docs.yml"><img src="https://github.com/cratongen/mineplanning/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://github.com/cratongen/mineplanning/actions/workflows/release.yml"><img src="https://github.com/cratongen/mineplanning/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://pypi.org/project/mineplanning/"><img src="https://img.shields.io/pypi/v/mineplanning" alt="PyPI"></a>
  <a href="https://github.com/cratongen/mineplanning/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-black.svg" alt="License: MIT"></a>
</p>

`mineplanning` turns a block model into checked open-pit and underground mine plans. You import it as `import mineplanning as mp`, pass plain dicts of NumPy arrays (or any `__minetypes__` object), and run every solver in double-precision Rust with NumPy as the sole required runtime dependency.

The package covers multi-destination block valuation, anisotropic 3D slope precedence, Hochbaum pseudoflow ultimate pits, warm-started nested shells, width-enforced pushbacks, parametric pit and dump design, 2D limit-equilibrium slope checks, stope shape optimization with dilution skins, pillar-conflict and CVaR stope selection, 3D graded Dubins development layout, and reserve reconciliation.

## Install

```sh
pip install mineplanning
pip install "mineplanning[plot]"
```

Prebuilt `cp311-abi3` wheels support Linux (`x86_64` and `aarch64`, manylinux and musllinux), macOS (Intel and Apple Silicon), and Windows (`x64`) on Python 3.11 and newer. NumPy is the only required dependency. The `plot` extra adds Matplotlib for figures.

Read the [install guide](https://cratongen.github.io/mineplanning/install/) for source builds with [mise](https://mise.jdx.dev/), sibling `wireframes` setup, and verification tasks.

## Quick start

Solve the ultimate pit on a seeded 20 x 20 x 8 copper block model and verify slope closure:

```python
import mineplanning as mp
import numpy as np

nx, ny, nz = 20, 20, 8
i = np.arange(nx * ny * nz)
ix, iy, iz = i % nx, (i // nx) % ny, i // (nx * ny)
cu = 1.2 * np.exp(-(((ix - 9.5) / 4) ** 2 + ((iy - 9.5) / 4) ** 2)) * (0.6 + 0.05 * iz)
model = {
    "origin": (0.0, 0.0, 0.0),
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
assert graph.is_closed(pit.mask)
print(f"{pit.mask.sum()} blocks, ore {pit.ore_tonnes:,.0f} t, value {pit.total_value:,.0f}")
```

## Documentation and examples

- [Documentation](https://cratongen.github.io/mineplanning/): domain guides, case studies, and API reference.
- [Examples](https://cratongen.github.io/mineplanning/examples/01-value-and-precedence/): 6 runnable scripts in [examples/](https://github.com/cratongen/mineplanning/tree/main/examples) covering valuation, pits and pushbacks, stopes and CVaR selection, underground development, pit and dump design, and slope checks.
- [Case studies](https://cratongen.github.io/mineplanning/case-studies/): 3 full 3D deposit studies built on `mp.datasets`.

## Agent plugin

Install the `mineplanning` agent plugin to give coding agents the package rules (grid origin, axis order, on-the-fly block value, units, missing values, and `__minetypes__` handoffs) and direct signature lookups from the installed package.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/mineplanning
/plugin install mineplanning@mineplanning
```

In [Codex](https://developers.openai.com/codex) and the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/mineplanning
codex plugin add mineplanning@mineplanning
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/mineplanning/tree/main/packaging/plugin
```

## License

MIT
