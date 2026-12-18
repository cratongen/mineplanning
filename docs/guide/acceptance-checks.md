# Acceptance checks

Each area ships with checks you can rerun. They compare a result with an independent answer: a brute
force on a small case, a closed form, a published benchmark, or a balance against the block model.
They run in two places:

- `mise run test` runs the Rust tests and the pytest suite in `python/tests/`, one file per
  milestone (`test_m1_...` to `test_m8_...`) plus `test_inputs.py` for the protocol reader.
- `mise run examples` runs every example script. Each script ends with `assert` lines that check
  its own result, so a script that runs is a script whose checks hold.

The Python blocks on these pages run too: `python/tests/test_doc_blocks.py` runs every page in a
fresh directory and compares each printed output with the `text` block under it.

## A check you can run

Pseudoflow against a brute force over every subset of a random 10-node precedence graph. The
maximum closure is the subset with the largest weight that holds every predecessor of its members;
among subsets of equal weight, mineplanning returns the smallest.

```python
import itertools

import mineplanning as mp
import numpy as np

rng = np.random.default_rng(3)
n = 10
arcs = np.array([(i, j) for i in range(n) for j in range(i) if rng.random() < 0.25], dtype=np.uint32)
graph = mp.PrecedenceGraph(n, arcs)
weights = np.round(rng.normal(0.0, 5.0, n), 1)

mask, total, _ = mp.pseudoflow_max_closure(graph, weights)
best = None
for bits in itertools.product([False, True], repeat=n):
    s = np.array(bits)
    if graph.is_closed(s):
        key = (round(weights[s].sum(), 9), -s.sum())
        best = max(best or (key, s), (key, s), key=lambda b: b[0])
print(f"pseudoflow {total:.1f} on {mask.sum()} nodes, brute force {best[0][0]:.1f} on {best[1].sum()} nodes")
print(np.array_equal(mask, best[1]))
```

```text
pseudoflow 21.9 on 9 nodes, brute force 21.9 on 9 nodes
True
```

## The checks by area

| Area | What the tests compare |
| --- | --- |
| Protocol input | grid and block model kinds give the same values; masked models drop absent cells; air gets no arcs; a turn about the vertical turns the wall azimuths; bad dicts name the bad key; a boitata `BlockModel` reads as it is (skipped without boitata) |
| Block value | multi-destination values with a mass and metal balance; ties at the cut-off stay waste; depth cost below the reference elevation; revenue and cost read per block against the same sum in NumPy; the expectation over realisations against the mean of one valuation per realisation |
| Slope precedence | the transitive reduction keeps every closure exact; the azimuth interpolation wraps through north with zero slope at each knot; Tarjan's algorithm rejects cycles; a graph of the positive blocks gives the pits, shells and pushbacks of the whole graph, and blocks it does not cover raise `InvalidInput` |
| Ultimate pit and shells | pseudoflow against a brute-force closure in 3D and on 60 sections; the strict minimal closure and its scaled threshold; warm start equal to cold start, shell for shell, and nested; mass and metal balance of pits and shell slices |
| Pushbacks | the 1D clustering programme against a brute force; deferral keeps closure, nesting and the minimum width; the MIP width method returns the morphology result; reserve tables balance across benches and phases |
| Stope candidates | the section programme against an exhaustive search; true thickness on planar and model-derived frameworks; skin mass and metal balance; every rejection reason recorded |
| Stope selection | single-level selection against a 1D programme and a brute force at zero gap; pillar compliance across levels; exact block-fraction reserves balance; the stope fractions match wireframes (skipped without wireframes); root odd-cycle cuts close odd holes; the MIP result does not depend on the thread count; each layout of `solve_realisation_stopes` against the three deterministic calls on its realisation, and the inclusion probability against the frequency over the layouts; `stope_risk_profile` against the reserves on the mean model, with levels adding up to the layout in every realisation |
| Development | planar and graded Dubins paths on 400 seeded pose pairs; development keeps its standoff and its precedence is acyclic; stope reserves still balance after the feedback |
| Pit and dump design | offsets and booleans against closed-form areas; bench strings at their closed-form wall positions; reconciliation balance, also on blocks shorter than the benches against exact clipped fractions and a 4 x 4 x 4 sub-grid; ramp-volume screening against cross-section integration, the constant-radius closed form, and Monte Carlo volumes in conical and cylindrical pits; closed pit surfaces with the prismoidal volume; ramp gradient and turning radius; replay bit for bit; dump volumes against pyramid and frustum closed forms |
| Slope checks | the ACADS 1(a) benchmark; moment-point invariance of the general limit equilibrium; slice force balance; Hoek-Brown and infinite-slope closed forms; Monte Carlo probability of failure against a closed form and bit-identical across thread counts |

## Seeds and threads

Every random input in the tests and examples comes from a seeded `numpy.random.default_rng`. The
library has no unseeded randomness, and its parallel parts merge results in a fixed order, so a
rerun on any number of threads gives the same output. `SolveRecord.variant_used` and the solve
times are the exceptions: they report which pseudoflow rule finished first and how long it took.
Performance: not measured.
