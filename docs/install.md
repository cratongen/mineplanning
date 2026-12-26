# Install

Install `mineplanning` from PyPI:

```sh
pip install mineplanning           # numpy is the only runtime dependency
pip install "mineplanning[plot]"   # adds matplotlib for figures
```

Prebuilt `cp311-abi3` wheels cover Linux (`x86_64` and `aarch64`, manylinux and musllinux), macOS (Intel and Apple Silicon), and Windows (`x64`) on CPython 3.11 and newer. On other platforms pip builds from the source distribution, which requires a Rust 1.97 or newer toolchain.

## Build from source with mise

Install [mise](https://mise.jdx.dev/) and [rustup](https://rustup.rs/). `mise` installs Python and `uv` from `mise.toml`. `rustup` reads `rust-toolchain.toml`, which pins Rust 1.97.1 with `rustfmt` and `clippy`. The Rust workspace requires edition 2024 (Rust 1.97 or newer).

In a clone of the repository, sync the toolchain and build the extension into `.venv`:

```sh
mise install
mise run py:build
```

Verify the installed version:

```sh
mise exec -- uv run --no-sync python -c "import mineplanning as mp; print(mp.__version__)"
```

```text
0.1.0
```

The compiled module uses the `cp311-abi3` stable ABI, so one wheel runs on every CPython from 3.11 upward. `mise.toml` pins Python 3.13 for development alongside 3.11 and 3.15.

## Development tasks

| Task | Command action |
| --- | --- |
| `mise run build` | Build the Rust workspace with `cargo build --workspace` |
| `mise run py:build` | Compile and install the Python extension into `.venv` |
| `mise run test` | Run Rust tests, rebuild the extension, and run `pytest -q` |
| `mise run lint` | Run `rustfmt`, `clippy -D warnings`, `ruff check`, and `ruff format --check` |
| `mise run lint-ci` | Run `actionlint` (with `shellcheck`) over `.github/workflows` |
| `mise run verify` | Run `lint`, `lint-ci`, and `test` |
| `mise run examples` | Run every `examples/NN-*/*.py` script and update its `output.txt` |
| `mise run docs` | Preview this site locally with `mkdocs serve` |
| `mise run docs-build` | Run `mkdocs build --strict` into `site/` and execute theme and page tests |
| `mise run wheel` | Build a release `abi3` wheel into `dist/` with remapped paths |
| `mise run sdist` | Build the source distribution into `dist/` |
| `mise run dist` | Build both `wheel` and `sdist` |
| `mise run test-wheel` | Install `dist/` wheel in a fresh Python 3.11 venv and run pytest outside the checkout |
| `mise run dist:check` | Run `twine check --strict` and `python/tests/test_dist.py` over `dist/` |

## Sibling checkouts

Building `mineplanning` requires no other `cratongen` package. A few optional tests compare results against sibling packages (`wireframes` for block fractions and tunnel meshes, `boitata` for block model inputs) and skip when those packages are absent.

To run the `wireframes` checks, place a checkout beside `mineplanning`:

```text
cratongen/
  mineplanning/
  wireframes/
```

Install `wireframes` into the same `.venv`:

```sh
mise run py:wireframes
```

`WIREFRAMES_DIR` in `mise.toml` defaults to `../wireframes`. Override it in `mise.local.toml` if your checkout lives elsewhere. When `wireframes` is installed, `DesignedPit.to_surface` uses it by default to clip pit surfaces to topography.

## Local documentation

Preview or build the documentation site locally:

```sh
mise run docs        # preview at http://127.0.0.1:8000/
mise run docs-build  # strict build into site/ plus theme and page checks
```

`.github/workflows/docs.yml` runs `mise run docs-build` on GitHub and deploys `site/` to <https://cratongen.github.io/mineplanning/> from `main` while the repository is public.
