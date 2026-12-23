# Install

Install `mineplanning` from PyPI:

```sh
pip install mineplanning           # numpy is the only runtime dependency
pip install "mineplanning[plot]"   # adds matplotlib for figures
```

Prebuilt `cp311-abi3` wheels are published for Linux (`x86_64` and `aarch64`, manylinux and
musllinux), macOS (Intel and Apple Silicon), and Windows (`x64`) on CPython 3.11 and newer. On
other platforms pip builds from the source distribution, which requires a Rust 1.97+ toolchain.

## From source with mise

You need [mise](https://mise.jdx.dev/) and [rustup](https://rustup.rs/). mise installs Python and uv
from `mise.toml`. rustup reads `rust-toolchain.toml`, which pins Rust 1.97.1 with rustfmt and
clippy; the workspace needs Rust 1.97 or newer (edition 2024).

In a clone of the repository:

```sh
mise install
mise run py:build
```

`py:build` syncs the `.venv` with uv and runs `maturin develop --release` into it. Check the
install:

```sh
mise exec -- uv run --no-sync python -c "import mineplanning as mp; print(mp.__version__)"
```

```text
0.1.0
```

The extension is `abi3` (`cp311-abi3`), so one build works on every CPython from 3.11 up.
`mise.toml` pins Python 3.13 for development, 3.11 (the floor) and 3.15. NumPy is the only runtime
dependency.

## Tasks

| Task | What it runs |
| --- | --- |
| `mise run build` | `cargo build --workspace` |
| `mise run py:build` | the Python extension into `.venv` |
| `mise run test` | the Rust tests, then `py:build` and pytest |
| `mise run lint` | rustfmt, clippy with `-D warnings`, ruff check and ruff format |
| `mise run lint-ci` | actionlint (with shellcheck) over `.github/workflows` |
| `mise run verify` | `lint`, `lint-ci` and `test`; every change passes it |
| `mise run examples` | every `examples/NN-*/*.py` script, writing each one's `output.txt` |
| `mise run docs` | `mkdocs serve`, a local preview of this site |
| `mise run docs-build` | `mkdocs build --strict` into `site/`, then the theme and page checks |
| `mise run wheel` | release `abi3` wheel into `dist/` with build paths remapped |
| `mise run sdist` | source distribution into `dist/` |
| `mise run dist` | `wheel` and `sdist` |
| `mise run test-wheel` | install `dist/`'s wheel into a fresh Python 3.11 venv and run pytest outside the checkout |
| `mise run dist:check` | `twine check --strict` and `python/tests/test_dist.py` over `dist/` |

## Sibling checkouts

The build needs no other cratongen library. A few tests compare against a sibling and skip when it is
not installed: the block fractions and the tunnel mesh against wireframes, and the block model
input against boitata. To run the wireframes ones, check it out beside this repository:

```text
cratongen/
  mineplanning/
  wireframes/
```

and build it into the same `.venv`:

```sh
mise run py:wireframes
```

`WIREFRAMES_DIR` in `mise.toml` points at `../wireframes`; set it in `mise.local.toml` for
another layout. With wireframes installed, `DesignedPit.to_surface` also uses it to clip a pit
surface to the topography.

## Documentation

The site builds locally:

```sh
mise run docs        # preview at http://127.0.0.1:8000/
mise run docs-build  # strict build into site/, then the theme and page checks
```

`.github/workflows/docs.yml` builds the same site on GitHub with `mise run docs-build`. Its deploy
job publishes to <https://cratongen.github.io/mineplanning/> only from `main` and only while the
repository is public. The organization's free plan serves Pages from public repositories, so the
deploy job is skipped while the repository is private.
