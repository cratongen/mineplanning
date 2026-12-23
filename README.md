<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/mineplanning/main/docs/brand/mark-white.svg">
    <img src="https://raw.githubusercontent.com/cratongen/mineplanning/main/docs/brand/mark-black.svg" alt="mineplanning" width="120">
  </picture>
</p>

<h1 align="center">mineplanning</h1>

<p align="center">
  Open-pit and underground mine planning with a pure-Rust core and Python bindings.<br>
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

`mineplanning` covers open-pit and underground mine planning on an in-house pure-Rust solver core: multi-destination block economic value and cut-offs, variable-sector slope precedence, Hochbaum pseudoflow ultimate pits and warm-started nested shells, pushbacks with minimum mining width, parametric pit and ramp design, 2D limit-equilibrium slope checks, stope shape optimization with dilution skins and pillar-conflict selection (including CVaR), 3D graded Dubins development layout, and reserve reconciliation.

Imported as `import mineplanning as mp`, it is standalone with NumPy as its only runtime dependency (optional `plot` extra for Matplotlib) and exchanges block models, meshes, polylines, and Arrow tables with the rest of the `cratongen` family via the `__minetypes__` protocol and NumPy arrays.

## Install

```sh
pip install mineplanning
```

Published on PyPI as `0.1.0` and imported as `import mineplanning as mp`. Wheels (`cp311-abi3`) cover Linux (x86_64 and aarch64, manylinux and musllinux), macOS (Intel and Apple Silicon), and Windows (x64) for Python >= 3.11. NumPy is the only runtime dependency; `pip install "mineplanning[plot]"` adds Matplotlib.

See the [install page](https://cratongen.github.io/mineplanning/install/) for source builds with [mise](https://mise.jdx.dev/), sibling `wireframes` setup, and verification tasks.

## Agent plugin

Without help, a coding agent guesses at `mineplanning` calls. The plugin gives it the library's rules (grid origin and axis order, on-the-fly block value, units, missing values, and protocol handoffs) and tells it to read each signature from the installed package so generated code matches your version. One plugin serves Claude, Codex, ChatGPT and Antigravity.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/mineplanning
/plugin install mineplanning@mineplanning
```

In [Codex](https://developers.openai.com/codex), and from there in the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/mineplanning
codex plugin add mineplanning@mineplanning
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/mineplanning/tree/main/packaging/plugin
```

## Examples

The [examples folder](https://github.com/cratongen/mineplanning/tree/main/examples) holds 8 worked scripts covering open-pit and underground workflows from block value and slope precedence through stope selection, development layout, pit design, and slope checks; the [docs render them with recorded outputs](https://cratongen.github.io/mineplanning/examples/01-value-and-precedence/).

## License

MIT
