"""M7 acceptance: parametric pit and dump design and shell-versus-design reconciliation.

Every check compares against an independent oracle:

* offsets and booleans against exact closed forms (mitre and circumscribed-round
  offset areas of a convex polygon, inclusion-exclusion areas far from the origin);
* bench strings of a rectangular shell against the closed-form wall positions
  `edge + (k + 1) H cot(face) + k berm`, with face and berm read from the slope table
  on each wall azimuth;
* block fractions against a Sutherland-Hodgman clip of each boundary cell written
  here, and an even-odd point test for every other cell;
* reconciliation tonnes against `sum(fraction * tonnes)` per bench;
* ramp gradients and turning radii recomputed from the returned road-edge and
  centreline polylines;
* pit surface volume against the prismoidal rule on the mesh's own sections just
  inside each bench and at mid-height (exact for a polyhedron whose vertices lie on
  the bench planes), and its closedness by directed-edge pairing;
* the ramp road in the pit surface: both road edges after local loop removal
  (recomputed here and checked simple) and every station cross-section are chains
  of mesh edges on the straight grade between their ends, the mesh is a closed
  2-manifold with V - E + F = 2, and its downward faces cover the cap exactly once
  at seeded sample points;
* the void below a flat or inclined topography against the exact integral of
  `min(rim, ground) - pit bottom` over the plan triangles of the unclipped surface,
  and as a strict closed 2-manifold, also on flat ground at the road's last
  station elevation;
* the achieved overall slope angle of a box pit against
  `atan(n H / (n H cot(face) + (n - 1) berm))`;
* switchback stations against the switchback radius and the gradient limit, and
  the exit connector against the exit pose;
* a dump draped on an inclined plane against the exact integral of the lower
  envelope of its repose cones, `min(x (T - s), (a - x)(T + s), y K, (a - y) K)`;
* bench-phase panels against the cumulative design tonnes;
* dump volumes against the square pyramid `s^2 h / 3` and the frustum sums
  `h / 3 (A1 + A2 + sqrt(A1 A2))`.
"""

from __future__ import annotations

import itertools
import math
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import split_cells, subblock_boxes

DX = 10.0
NX = NY = 40
NZ = 6


def model_with(shell_fn, domain=None, grade=None):
    iz, iy, ix = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
    cx, cy = (ix + 0.5) * DX, (iy + 0.5) * DX
    n = NX * NY * NZ
    cols = {
        "domain": np.ones(n, np.int32) if domain is None else domain(cx, cy).reshape(-1).astype(np.int32),
        "density": np.full(n, 2.7),
        "au": (np.where(np.hypot(cx - 200, cy - 200) < 60, 2.0, 0.2) if grade is None else grade).reshape(-1),
    }
    model = {"origin": (0.0, 0.0, 0.0), "size": (DX, DX, DX), "count": (NX, NY, NZ), "columns": cols}
    return model, shell_fn(ix, iy, iz, cx, cy).reshape(-1)


def ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ring_crossings(ring, axis, value):
    """Coordinates on the other axis where the closed ring crosses `axis = value`."""
    a, b = ring[:, :2], np.roll(ring[:, :2], -1, axis=0)
    hit = (a[:, axis] - value) * (b[:, axis] - value) <= 0
    hit &= a[:, axis] != b[:, axis]
    t = (value - a[hit, axis]) / (b[hit, axis] - a[hit, axis])
    return a[hit, 1 - axis] + t * (b[hit, 1 - axis] - a[hit, 1 - axis])


def distance_to_rings(rings, pts):
    best = np.full(len(pts), np.inf)
    for r in rings:
        a, b = r[:, :2], np.roll(r[:, :2], -1, axis=0)
        for p, q in zip(a, b, strict=True):
            d = q - p
            t = np.clip(((pts - p) @ d) / max(float(d @ d), 1e-300), 0.0, 1.0)
            best = np.minimum(best, np.hypot(*(pts - p - t[:, None] * d).T))
    return best


def slice_area(mesh, z):
    """Signed area of the horizontal section of a closed oriented mesh at height z."""
    v = np.asarray(mesh.coords, dtype=float)
    total = 0.0
    for tri in np.asarray(mesh.triangles):
        p = v[tri]
        above = p[:, 2] > z
        if above.all() or (~above).all():
            continue
        pts = []
        for i in range(3):
            u, w = p[i], p[(i + 1) % 3]
            if (u[2] > z) != (w[2] > z):
                pts.append(u[:2] + (z - u[2]) / (w[2] - u[2]) * (w[:2] - u[:2]))
        n = np.cross(p[1] - p[0], p[2] - p[0])
        s, e = pts
        if (e - s) @ np.array([-n[1], n[0]]) < 0:
            s, e = e, s
        total += 0.5 * (s[0] * e[1] - e[0] * s[1])
    return total


def turning_angles(ring):
    e = np.roll(ring, -1, axis=0) - ring
    a = np.arctan2(e[:, 1], e[:, 0])
    return np.mod(a - np.roll(a, 1) + np.pi, 2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# 2D kernel
# ---------------------------------------------------------------------------

PENTAGON = np.array([[0.0, 0.0], [40.0, -5.0], [55.0, 20.0], [30.0, 45.0], [-5.0, 30.0]])


def test_mitre_and_round_offsets_match_closed_form_areas():
    a0 = ring_area(PENTAGON)
    perim = float(np.sum(np.hypot(*(np.roll(PENTAGON, -1, axis=0) - PENTAGON).T)))
    phi = turning_angles(PENTAGON)
    assert np.all(phi > 0) and np.all(phi < np.radians(120))
    d = 3.0
    (mitre,) = mp.offset_polygon(PENTAGON, d, join="mitre")
    assert ring_area(mitre) == pytest.approx(a0 + perim * d + d * d * np.sum(np.tan(phi / 2)), rel=1e-9)
    step = 5.0
    m = np.ceil(np.degrees(phi) / step - 1e-12)
    (rnd,) = mp.offset_polygon(PENTAGON, d, join="round", arc_step_deg=step)
    expected = a0 + perim * d + d * d * np.sum(m * np.tan(phi / (2 * m)))
    # The round arcs pass through the integer snap-rounding frame (about 1e-7 m cells).
    assert ring_area(rnd) == pytest.approx(expected, rel=1e-8)
    # Circumscribed arcs never fall inside the exact Minkowski sum (pi d^2 per turn).
    assert ring_area(rnd) >= a0 + perim * d + math.pi * d * d
    # Clockwise input and per-segment distances read the same ring.
    (cw,) = mp.offset_polygon(PENTAGON[::-1].copy(), np.full(5, d), join="mitre")
    assert ring_area(cw) == pytest.approx(ring_area(mitre), rel=1e-12)


def test_inward_offset_of_a_rectangle_and_open_offset():
    rect = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]])
    (inner,) = mp.offset_polygon(rect, -3.0)
    assert ring_area(inner) == pytest.approx(34.0 * 14.0, rel=1e-12)
    assert mp.offset_polygon(rect, -10.0) == ()
    path = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    left = mp.offset_polyline(path, 1.0)
    np.testing.assert_allclose(left, [[0.0, 1.0], [9.0, 1.0], [9.0, 10.0]], atol=1e-12)


def test_booleans_are_exact_far_from_the_origin():
    x0, y0 = 654_321.0, 7_812_345.0
    sq = lambda x, y, s: np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]])
    a, b = [sq(x0, y0, 100.0)], [sq(x0 + 60.0, y0 + 30.0, 100.0)]
    inter = 40.0 * 70.0
    areas = {
        op: sum(ring_area(r) for r in mp.polygon_boolean(a, b, op))
        for op in ("union", "intersection", "difference", "xor")
    }
    assert areas["union"] == pytest.approx(2e4 - inter, abs=1e-6)
    assert areas["intersection"] == pytest.approx(inter, abs=1e-6)
    assert areas["difference"] == pytest.approx(1e4 - inter, abs=1e-6)
    assert areas["xor"] == pytest.approx(2e4 - 2 * inter, abs=1e-6)


def test_simplify_keeps_an_end_spike_and_snap_bench_is_exact():
    path = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 0.001]])
    np.testing.assert_array_equal(mp.simplify_polyline(path, 0.1), path)
    line = np.array([[0.0, 0.0], [5.0, 0.01], [10.0, 0.0]])
    np.testing.assert_array_equal(mp.simplify_polyline(line, 0.1), line[[0, 2]])
    for z0 in (0.0, 1000.0, 654_320.0, 6_543_210.0):
        assert mp.snap_bench(z0 + 30.0, z0, 10.0) == 3
        assert mp.snap_bench(z0 + 30.0 - 1e-6, z0, 10.0) == 2
        assert mp.snap_bench(z0 - 0.5, z0, 10.0) == -1
    dirty = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.00001], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])
    clean = mp.clean_string(dirty, closed=True)
    assert len(clean) == 4 and ring_area(clean) == pytest.approx(200.0, abs=1e-3)


def test_clip_polyline_pieces_and_open_string_crossing_cleanup():
    square = np.array([[1.0, -1.0], [3.0, -1.0], [3.0, 1.0], [1.0, 1.0]])
    segment = np.array([[0.0, 0.0], [4.0, 0.0]])
    for ring in (square, square[::-1].copy()):
        (inside,) = mp.clip_polyline(segment, ring)
        np.testing.assert_allclose(inside, [[1.0, 0.0], [3.0, 0.0]], atol=1e-9)
        left, right = mp.clip_polyline(segment, ring, keep_inside=False)
        np.testing.assert_allclose(left, [[0.0, 0.0], [1.0, 0.0]], atol=1e-9)
        np.testing.assert_allclose(right, [[3.0, 0.0], [4.0, 0.0]], atol=1e-9)
    # A zigzag through a U-shaped ring: several pieces each way, in path order, and
    # the inside and outside pieces add up to the path length.
    u_ring = np.array([[0, 0], [6, 0], [6, 4], [4, 4], [4, 1], [2, 1], [2, 4], [0, 4]], dtype=float)
    path = np.array([[-1, 2], [1, 2], [1, 3], [7, 3], [7, 0], [5, 0]], dtype=float)
    inside = mp.clip_polyline(path, u_ring)
    outside = mp.clip_polyline(path, u_ring, keep_inside=False)
    assert [len(p) for p in inside] == [4, 2, 2] and [len(p) for p in outside] == [2, 2, 4]
    np.testing.assert_allclose(inside[1], [[4.0, 3.0], [6.0, 3.0]], atol=1e-9)
    length = lambda p: float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
    assert sum(map(length, inside + outside)) == pytest.approx(length(path), abs=1e-9)
    with pytest.raises(mp.InvalidInput):
        mp.clip_polyline(segment, square[:2])

    # Open crossing cleanup keeps start and end and inserts the crossing node.
    crossed = np.array([[0.0, 0.0], [20.0, 10.0], [0.0, 10.0], [20.0, 0.0]])
    kept = mp.clean_string(crossed)
    np.testing.assert_allclose(kept, [[0.0, 0.0], [10.0, 5.0], [20.0, 0.0]], atol=1e-9)
    far = np.array([654_321.0, 7_812_345.0])
    looped = np.array([[0, 0], [60, 0], [60, 20], [40, 20], [40, -20], [100, -20]], dtype=float) + far
    kept = mp.clean_string(looped)
    np.testing.assert_allclose(kept[[0, -1]], looped[[0, -1]], atol=1e-9)
    np.testing.assert_allclose(kept - looped[0], [[0, 0], [40, 0], [40, -20], [100, -20]], atol=1e-9)


def test_clean_string_smoothing_has_no_duplicate_vertices():
    zigzag = np.array([[0, 0], [10, 5], [20, 0], [30, 5], [40, 0], [50, 5]], dtype=float)
    ring = np.array([[0, 0], [40, 0], [40, 30], [0, 30]], dtype=float)
    for smooth in ("bspline", "chaikin"):
        for steps in (1, 4, 8):
            out = mp.clean_string(zigzag, smooth=smooth, smooth_steps=steps)
            assert np.hypot(*np.diff(out, axis=0).T).min() > 1e-6
            np.testing.assert_array_equal(out[[0, -1]], zigzag[[0, -1]])
            closed = mp.clean_string(ring, closed=True, smooth=smooth, smooth_steps=steps)
            gaps = np.hypot(*(np.roll(closed, -1, axis=0) - closed).T)
            assert gaps.min() > 1e-6 and 0.0 < ring_area(closed) < 1200.0
    out = mp.clean_string(zigzag, smooth="bspline", smooth_steps=8)
    assert len(out) == (len(zigzag) - 1) * 8 + 1
    np.testing.assert_array_equal(mp.clean_string(zigzag), mp.clean_string(zigzag, smooth=None))
    for bad in ({"smooth": "spline"}, {"smooth": "bspline", "smooth_steps": 0}, {"smooth_steps": -1}):
        with pytest.raises(mp.InvalidInput):
            mp.clean_string(zigzag, **bad)


# ---------------------------------------------------------------------------
# Benches on a rectangular shell
# ---------------------------------------------------------------------------

ROWS = [(315.0, 75.0, 8.0), (45.0, 65.0, 6.0), (135.0, 70.0, 7.0), (225.0, 60.0, 9.0)]
SLOPES = mp.SlopeSectorTable([mp.SlopeSectorRow(1, az, face, 10.0, berm, 4.0) for az, face, berm in ROWS])
X0, X1, Y0, Y1 = 150.0, 250.0, 150.0, 230.0


def column_shell(ix, iy, iz, cx, cy):
    return (cx > X0) & (cx < X1) & (cy > Y0) & (cy < Y1)


@pytest.fixture(scope="module")
def box():
    model, shell = model_with(column_shell)
    return model, shell, mp.design_pit(model, shell, SLOPES, min_floor_width_m=30.0)


def test_bench_strings_match_the_closed_form_wall_positions(box):
    _, _, pit = box
    assert pit.is_valid, pit.validation
    assert pit.n_benches == NZ and pit.floor_elevation_m == 0.0
    # Wall azimuths come from the chord one block either side of each segment, so
    # the closed form holds on the straight middle third of each wall.
    walls = {0.0: (1, 1, Y1), 90.0: (0, 1, X1), 180.0: (1, -1, Y0), 270.0: (0, -1, X0)}
    middle = {0: 0.5 * (Y0 + Y1), 1: 0.5 * (X0 + X1)}
    for az, (axis, sign, edge) in walls.items():
        face, height, berm, _ = SLOPES.face_parameters(1, az)
        run = height / math.tan(math.radians(face))
        for k in range(pit.n_benches):
            for kind, expected in (
                ("toe", edge + sign * k * (run + berm)),
                ("crest", edge + sign * ((k + 1) * run + k * berm)),
            ):
                c = pit.string(k, kind).coords
                for at in middle[axis] + np.array([-10.0, 0.0, 10.0]):
                    hits = ring_crossings(c, 1 - axis, at)
                    got = hits.max() if sign > 0 else hits.min()
                    assert got == pytest.approx(expected, abs=1e-5)
    s = pit.string(2, "crest")
    assert s.elevation_m == 30.0 and s.coords.shape[1] == 3 and np.all(s.coords[:, 2] == 30.0)
    poly = pit.to_polylines()
    assert len(poly) == len(pit.strings) and set(poly.columns["kind"]) == {"toe", "crest"}


def test_domain_contacts_split_strings(box):
    _, shell, _ = box
    m2, _ = model_with(column_shell, domain=lambda cx, cy: np.where(cx < 200.0, 1, 2))
    rows = [mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0), mp.SlopeSectorRow(2, 0.0, 55.0, 10.0, 6.0, 4.0)]
    pit = mp.design_pit(m2, shell, mp.SlopeSectorTable(rows), min_floor_width_m=30.0)
    assert pit.is_valid, pit.validation
    toe = pit.string(1, "toe")
    assert set(toe.domain.tolist()) == {1, 2}
    for dom, face in ((1, 70.0), (2, 55.0)):
        np.testing.assert_allclose(
            toe.offset_m[toe.domain == dom], 10.0 / math.tan(math.radians(face)), rtol=1e-12
        )
    east = pit.string(1, "crest").coords[:, 0].max()
    assert east == pytest.approx(X1 + 2 * 10.0 / math.tan(math.radians(55.0)) + 6.0, abs=1e-5)


def test_pins_and_overrides_replay_and_validate(box):
    model, _, pit = box
    toe = pit.string(3, "toe").coords
    east = np.where(toe[:, 0] > toe[:, 0].max() - 0.5)[0]
    assert len(east) >= 2
    moved = toe[east, :2] + [3.0, 0.0]
    pinned = pit.with_pinned_vertices(3, "toe", east, moved)
    for k in range(3):
        for kind in ("toe", "crest"):
            np.testing.assert_array_equal(pit.string(k, kind).coords, pinned.string(k, kind).coords)
    np.testing.assert_array_equal(pinned.string(3, "toe").coords[east, :2], moved)
    assert pinned.string(3, "toe").pinned[east].all()
    face, h, _, _ = SLOPES.face_parameters(1, 90.0)
    run = h / math.tan(math.radians(face))
    assert pinned.string(3, "crest").coords[:, 0].max() == pytest.approx(moved[:, 0].max() + run, abs=0.05)
    assert pinned.is_valid, pinned.validation
    assert pinned.recipe.n_pins == 1 and "PinVertices(bench=3, kind=toe)" in pinned.recipe.steps
    with pytest.raises(mp.InvalidInput, match="outside"):
        pit.with_pinned_vertices(3, "toe", [10_000], [[0.0, 0.0]])

    steep = pit.with_segment_override(2, 0, face_angle_deg=85.0)
    assert any(sev == "error" and msg.startswith("face angle") for sev, msg in steep.validation)
    narrow = pit.with_segment_override(2, 0, berm_width_m=1.0)
    assert any(sev == "error" and msg.startswith("berm width") for sev, msg in narrow.validation)
    replayed = mp.replay_pit_design(mp.DesignRecipe.from_json(narrow.recipe.to_json()), model, SLOPES)
    for a, b in zip(narrow.strings, replayed.strings, strict=True):
        np.testing.assert_array_equal(a.coords, b.coords)


def sh_clip_area(ring, x0, y0, x1, y1):
    poly = [np.asarray(p, dtype=float) for p in ring]
    for axis, val, keep_hi in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        out = []
        for i, p in enumerate(poly):
            q = poly[(i + 1) % len(poly)]
            pin = p[axis] >= val if keep_hi else p[axis] <= val
            qin = q[axis] >= val if keep_hi else q[axis] <= val
            if pin:
                out.append(p)
            if pin != qin:
                out.append(p + (val - p[axis]) / (q[axis] - p[axis]) * (q - p))
        poly = out
        if len(poly) < 3:
            return 0.0
    return ring_area(np.asarray(poly))


def inside_even_odd(rings, pts):
    inside = np.zeros(len(pts), bool)
    for r in rings:
        a, b = r, np.roll(r, -1, axis=0)
        for (ax, ay), (bx, by) in zip(a, b, strict=True):
            cond = (ay > pts[:, 1]) != (by > pts[:, 1])
            xc = ax + (pts[:, 1] - ay) * (bx - ax) / np.where(by == ay, 1.0, by - ay)
            inside ^= cond & (pts[:, 0] < xc)
    return inside


def check_fractions(pit):
    f = np.asarray(pit.block_fractions)
    bench = np.asarray(pit.bench_of_block)
    node = np.arange(len(f))
    ix, iy = node % NX, (node // NX) % NY
    for k, rings in enumerate(pit.sections):
        sel = np.where(bench == k)[0]
        partial = sel[(f[sel] > 0) & (f[sel] < 1)]
        assert len(partial) > 0
        for b in partial:
            x0, y0 = ix[b] * DX, iy[b] * DX
            area = sum(sh_clip_area(r, x0, y0, x0 + DX, y0 + DX) for r in rings)
            assert f[b] == pytest.approx(area / DX**2, abs=1e-9)
        whole = sel[(f[sel] == 0) | (f[sel] == 1)]
        centres = np.column_stack([(ix[whole] + 0.5) * DX, (iy[whole] + 0.5) * DX])
        np.testing.assert_array_equal(inside_even_odd(rings, centres), f[whole] == 1)
    assert np.all(f[bench < 0] == 0)


ECON = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.0),
        mp.Destination(
            "mill",
            grade_attr="au",
            price=50.0,
            recovery=0.9,
            processing_cost_per_t=10.0,
            mining_cost_per_t=2.0,
        ),
    ]
)


def check_reconciliation(pit, model, shell):
    rec = pit.reconcile(model, ECON)
    by_bench, summary = rec.by_bench, rec.summary
    bv = mp.evaluate_economics(model, ECON)
    t = np.asarray(bv.tonnes)
    layer = np.arange(len(t)) // (NX * NY) - pit.floor_layer
    f, g = np.asarray(pit.block_fractions), np.asarray(pit.block_fractions_no_ramp)
    for row, k in enumerate(by_bench["bench"]):
        on = layer == k
        assert by_bench["tonnes_design"][row] == pytest.approx(np.sum(f[on] * t[on]), rel=1e-12)
        assert by_bench["tonnes_shell"][row] == pytest.approx(np.sum(shell[on] * t[on]), rel=1e-12)
    for q in ("tonnes", "ore_tonnes", "waste_tonnes", "contained_metal", "value"):
        lhs = by_bench[f"{q}_shell"] + by_bench[f"{q}_delta_discretization"] + by_bench[f"{q}_delta_ramp"]
        np.testing.assert_allclose(lhs, by_bench[f"{q}_design"], rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(
        by_bench["ore_tonnes_design"] + by_bench["waste_tonnes_design"], by_bench["tonnes_design"], rtol=1e-12
    )
    np.testing.assert_allclose(
        summary["design"], [np.sum(by_bench[f"{q}_design"]) for q in summary["quantity"]], rtol=1e-10
    )
    assert summary["design"][0] == pytest.approx(np.sum(f * t), rel=1e-12)
    assert summary["no_ramp"][0] == pytest.approx(np.sum(g * t), rel=1e-12)
    return by_bench, summary


def test_block_fractions_and_reconciliation_balance(box):
    model, shell, pit = box
    check_fractions(pit)
    _, summary = check_reconciliation(pit, model, shell)
    np.testing.assert_array_equal(summary["delta_ramp"], 0.0)
    assert summary["delta_discretization"][0] > 0  # the walls lie back from the shell


def test_surface_is_a_closed_solid_with_the_prismoidal_volume(box):
    _, _, pit = box
    mesh = pit.to_surface()
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    codes = directed[:, 0] * len(mesh.coords) + directed[:, 1]
    rev = directed[:, 1] * len(mesh.coords) + directed[:, 0]
    assert len(np.unique(codes)) == len(codes)
    assert np.all(np.isin(rev, codes))
    # Each bench is a prismatoid (all vertices on its toe and crest planes), so the
    # prismoidal rule on the mesh's own sections is exact.
    expected = prismoidal_volume(mesh, pit)
    assert mesh.volume == pytest.approx(expected, rel=1e-9)
    # The triangulated walls stay within a small fraction of the exact offsets.
    h = pit.bench_height_m
    for k in range(pit.n_benches):
        z0 = pit.floor_elevation_m + k * h
        exact = sum(ring_area(r) for r in pit.sections[k])
        assert slice_area(mesh, z0 + 0.5 * h) == pytest.approx(exact, rel=2e-3)
        crest = sum(ring_area(s.coords) for s in pit.strings if s.bench == k and s.kind == "crest")
        assert slice_area(mesh, z0 + h * (1 - 1e-9)) == pytest.approx(crest, rel=2e-3)
    wf = pytest.importorskip("wireframes")
    assert wf.Mesh.from_minetypes(mesh).is_closed


def prismoidal_volume(mesh, pit):
    expected = 0.0
    h = pit.bench_height_m
    eps = 1e-9 * h
    for k in range(pit.n_benches):
        z0 = pit.floor_elevation_m + k * h
        a0, am, a1 = (slice_area(mesh, z) for z in (z0 + eps, z0 + 0.5 * h, z0 + h - eps))
        expected += h / 6.0 * (a0 + 4.0 * am + a1)
    return expected


def closed_by_edge_pairing(mesh):
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    codes = directed[:, 0] * len(mesh.coords) + directed[:, 1]
    rev = directed[:, 1] * len(mesh.coords) + directed[:, 0]
    return len(np.unique(codes)) == len(codes) and bool(np.all(np.isin(rev, codes)))


def test_two_pits_give_two_rings_per_bench_and_one_closed_surface():
    def two_columns(ix, iy, iz, cx, cy):
        return ((cx > 60) & (cx < 120) | (cx > 280) & (cx < 340)) & (cy > Y0) & (cy < Y1)

    model, shell = model_with(two_columns)
    pit = mp.design_pit(model, shell, SLOPES, min_floor_width_m=30.0)
    assert pit.is_valid, pit.validation
    for k in range(pit.n_benches):
        for kind in ("toe", "crest"):
            assert sum(s.bench == k and s.kind == kind for s in pit.strings) == 2
    mesh = pit.to_surface()
    assert closed_by_edge_pairing(mesh)
    assert mesh.volume == pytest.approx(prismoidal_volume(mesh, pit), rel=1e-9)
    h = pit.bench_height_m
    for k in range(pit.n_benches):
        assert len(pit.sections[k]) == 2
        exact = sum(ring_area(r) for r in pit.sections[k])
        assert slice_area(mesh, pit.floor_elevation_m + (k + 0.5) * h) == pytest.approx(exact, rel=2e-3)


# ---------------------------------------------------------------------------
# Spiral ramp on a conical shell
# ---------------------------------------------------------------------------

CONE_SLOPES = mp.SlopeSectorTable([mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0)])
RAMP = mp.RampRule(
    exit_point=(200.0, 380.0, 60.0),
    exit_azimuth_deg=0.0,
    width_m=20.0,
    max_gradient=0.10,
    min_turn_radius_m=15.0,
)


def cone_shell(ix, iy, iz, cx, cy):
    return np.hypot(cx - 200.0, cy - 200.0) < 50.0 + 18.0 * iz


@pytest.fixture(scope="module")
def cone():
    model, shell = model_with(cone_shell)
    pit = mp.design_pit(
        model, shell, CONE_SLOPES, ramps=[RAMP], min_floor_width_m=30.0, smoothing_radius_m=20.0
    )
    return model, shell, pit


def test_ramp_edges_hold_the_gradient_and_turning_radius(cone):
    _, _, pit = cone
    assert pit.is_valid, pit.validation
    assert not any(sev == "warning" for sev, _ in pit.validation), pit.validation
    r = pit.ramp
    z = np.asarray(r["z"])
    assert (
        z[0] == pit.floor_elevation_m and z[-1] == pit.floor_elevation_m + pit.n_benches * pit.bench_height_m
    )
    assert np.all(np.diff(z) >= 0)
    for side in ("left", "right"):
        xy = np.column_stack([r[f"{side}_x"], r[f"{side}_y"]])
        step = np.hypot(*np.diff(xy, axis=0).T)
        for w in (1, 5, 20):
            run = np.convolve(step, np.ones(w), "valid")
            assert np.max((z[w:] - z[:-w]) / run) <= 0.1005
    np.testing.assert_allclose(
        np.hypot(np.asarray(r["left_x"]) - r["right_x"], np.asarray(r["left_y"]) - r["right_y"]),
        20.0,
        rtol=1e-9,
    )
    p = np.column_stack([r["x"], r["y"]])
    a, b, c = p[:-10], p[5:-5], p[10:]
    ab, bc, ca = (np.hypot(*(u - v).T) for u, v in ((a, b), (b, c), (c, a)))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    radius = np.where(cross > 1e-9, ab * bc * ca / (2 * np.maximum(cross, 1e-300)), np.inf)
    assert radius.min() >= RAMP.min_turn_radius_m * (1 - 1e-9)
    # The flat exit connector ends on the exit pose.
    ex = np.asarray(r["exit"])
    assert ex.any() and np.all(z[ex] == z[-1])
    np.testing.assert_allclose(p[-1], RAMP.exit_point[:2], atol=1e-6)
    chord = p[-1] - p[-2]
    heading = math.degrees(math.atan2(chord[0], chord[1])) % 360.0
    # The last 1 m chord of an arc of radius R lags the end tangent by at most 0.5 / R rad.
    assert min(heading, 360.0 - heading) <= math.degrees(0.5 / RAMP.min_turn_radius_m) + 1e-6
    # The ramp road is excavated: both edges of every station lie inside the next toe.
    bench = np.asarray(r["bench"])
    for k in range(pit.n_benches - 1):
        sel = bench == k
        rings = [s.coords[:, :2] for s in pit.strings if s.bench == k + 1 and s.kind == "toe"]
        for side in ("left", "right"):
            pts = np.column_stack([r[f"{side}_x"], r[f"{side}_y"]])[sel]
            inner = inside_even_odd(rings, pts) | (distance_to_rings(rings, pts) <= 1e-5)
            assert inner.all()


def test_ramp_design_reconciles_and_replays_bit_for_bit(cone):
    model, shell, pit = cone
    check_fractions(pit)
    _, summary = check_reconciliation(pit, model, shell)
    assert summary["delta_ramp"][0] > 0  # the ramp cut adds rock
    recipe = mp.DesignRecipe.from_json(pit.recipe.to_json())
    assert recipe.ramp_anchor_rad == pit.recipe.ramp_anchor_rad is not None
    again = mp.replay_pit_design(recipe, model, CONE_SLOPES)
    assert again.ramp_passes == 0
    assert len(again.strings) == len(pit.strings)
    for a, b in zip(pit.strings, again.strings, strict=True):
        np.testing.assert_array_equal(a.coords, b.coords)
    for name in ("x", "y", "z", "left_x", "right_y"):
        np.testing.assert_array_equal(pit.ramp[name], again.ramp[name])
    np.testing.assert_array_equal(pit.block_fractions, again.block_fractions)
    back = pickle.loads(pickle.dumps(pit))
    np.testing.assert_array_equal(back.block_fractions, pit.block_fractions)
    loaded = mp.DesignedPit.from_json(pit.to_json())
    np.testing.assert_array_equal(loaded.ramp["z"], pit.ramp["z"])
    with pytest.raises(mp.InvalidInput, match="replay_pit_design"):
        loaded.with_segment_override(0, 0, face_angle_deg=60.0)
    line = pit.ramp_centreline()
    assert len(line) == 1 and line.coords.shape == (len(pit.ramp), 3)


def circumradius(p):
    a, b, c = p[:-2], p[1:-1], p[2:]
    ab, bc, ca = (np.hypot(*(u - v).T) for u, v in ((a, b), (b, c), (c, a)))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    return np.where(cross > 1e-9, ab * bc * ca / (2 * np.maximum(cross, 1e-300)), np.inf)


def heading_deg(v):
    return math.degrees(math.atan2(v[0], v[1])) % 360.0


@pytest.mark.parametrize(("graded", "radius"), [(False, 20.0), (True, 15.0)])
def test_switchbacks_hold_their_radius_and_the_gradient(graded, radius):
    model, shell = model_with(cone_shell)
    rule = mp.RampRule(
        exit_point=(190.0, 380.0, 60.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
        switchback_radius_m=radius,
        switchback_graded=graded,
        switchback_azimuths_deg=[270.0],
    )
    pit = mp.design_pit(
        model, shell, CONE_SLOPES, ramps=[rule], min_floor_width_m=30.0, smoothing_radius_m=20.0
    )
    assert pit.is_valid, pit.validation
    assert any(s.startswith("Switchback(") for s in pit.recipe.steps)
    r = pit.ramp
    sw = np.asarray(r["switchback"])
    assert sw.sum() > 10
    idx = np.flatnonzero(sw)
    assert np.all(np.diff(idx) == 1)  # one contiguous turn
    lo, hi = idx[0] - 1, idx[-1]  # the turn starts on the last station of the leg before it
    p = np.column_stack([r["x"], r["y"]])[lo : hi + 1]
    z = np.asarray(r["z"])[lo : hi + 1]
    # Every station of the turn: the Dubins arcs never turn tighter than the switchback radius.
    assert circumradius(p).min() >= radius * (1 - 1e-9)
    assert np.all(np.asarray(r["radius_m"])[idx] >= radius * (1 - 1e-9))
    step = np.hypot(*np.diff(p, axis=0).T)
    if graded:
        assert z[-1] > z[0]
        assert np.max(np.diff(z) / step) <= rule.max_gradient
    else:
        np.testing.assert_array_equal(z, z[0])
    # The turn reverses the direction of travel.
    turn = (heading_deg(p[-1] - p[-2]) - heading_deg(p[1] - p[0]) + 180.0) % 360.0 - 180.0
    assert abs(abs(turn) - 180.0) <= math.degrees(1.0 / radius) + 1e-6
    # The whole road still holds the gradient on both edges and ends on the exit pose.
    zz = np.asarray(r["z"])
    for side in ("left", "right"):
        xy = np.column_stack([r[f"{side}_x"], r[f"{side}_y"]])
        run = np.hypot(*np.diff(xy, axis=0).T)
        assert np.max(np.diff(zz) / np.maximum(run, 1e-12)) <= 0.1005
    np.testing.assert_allclose(np.column_stack([r["x"], r["y"]])[-1], rule.exit_point[:2], atol=1e-6)
    again = mp.replay_pit_design(mp.DesignRecipe.from_json(pit.recipe.to_json()), model, CONE_SLOPES)
    np.testing.assert_array_equal(again.ramp["x"], r["x"])


@pytest.mark.parametrize(
    "exit_point",
    [
        (190.0, 380.0, 60.0),
        (380.0, 200.0, 60.0),
        (20.0, 210.0, 60.0),
        (200.0, 20.0, 60.0),
        (330.0, 330.0, 60.0),
    ],
)
def test_graded_switchbacks_hold_the_turning_radius_at_bench_junctions(exit_point):
    model, shell = model_with(cone_shell)
    rule = mp.RampRule(
        exit_point=exit_point,
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
        switchback_radius_m=20.0,
        switchback_graded=True,
        switchback_azimuths_deg=[270.0],
    )
    pit = mp.design_pit(
        model, shell, CONE_SLOPES, ramps=[rule], min_floor_width_m=30.0, smoothing_radius_m=20.0
    )
    assert not any(msg.startswith("turn radius") for _, msg in pit.validation), pit.validation
    assert pit.is_valid, pit.validation
    r = pit.ramp
    assert np.min(r["radius_m"]) >= 15.0 * (1 - 1e-6)
    assert np.any(r["switchback"])


def test_two_ramps_each_reach_their_exit():
    model, shell = model_with(cone_shell)
    north = mp.RampRule(
        exit_point=(200.0, 380.0, 60.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
    )
    south = mp.RampRule(
        exit_point=(200.0, 20.0, 60.0),
        exit_azimuth_deg=180.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
    )
    pit = mp.design_pit(
        model, shell, CONE_SLOPES, ramps=[north, south], min_floor_width_m=30.0, smoothing_radius_m=20.0
    )
    assert pit.is_valid, pit.validation
    assert len(pit.recipe.ramp_anchors_rad) == 2
    r = pit.ramp
    ramp = np.asarray(r["ramp"])
    p = np.column_stack([r["x"], r["y"]])
    z = np.asarray(r["z"])
    top = pit.floor_elevation_m + pit.n_benches * pit.bench_height_m
    for i, rule in enumerate((north, south)):
        sel = ramp == i
        q, zi = p[sel], z[sel]
        assert zi[0] == pit.floor_elevation_m and zi[-1] == top
        assert np.all(np.diff(zi) >= 0)
        np.testing.assert_allclose(q[-1], rule.exit_point[:2], atol=1e-6)
        d = (heading_deg(q[-1] - q[-2]) - rule.exit_azimuth_deg + 180.0) % 360.0 - 180.0
        assert abs(d) <= math.degrees(0.5 / rule.min_turn_radius_m) + 1e-6
    assert len(pit.ramp_centreline()) == 2
    check_fractions(pit)
    check_reconciliation(pit, model, shell)
    again = mp.replay_pit_design(mp.DesignRecipe.from_json(pit.recipe.to_json()), model, CONE_SLOPES)
    assert again.ramp_passes == 0
    np.testing.assert_array_equal(again.ramp["y"], r["y"])


@pytest.mark.parametrize("fixture", ["box", "cone"])
def test_subblocked_model_reconciles_to_its_parents_and_clips_each_footprint(fixture, request):
    model, _, pit = request.getfixturevalue(fixture)
    base = pit.reconcile(model, ECON)
    # Halves are exact in float32 and agree to 1e-9; thirds carry float32 extents, 1e-6.
    halves = [((0, 0, 0), (0.5, 1, 1)), ((0.5, 0, 0), (1, 0.5, 1)), ((0.5, 0.5, 0), (1, 1, 1))]
    thirds = [((0, 0, 0), (1 / 3, 1, 1)), ((1 / 3, 0, 0), (1, 2 / 3, 0.5)), ((1 / 3, 0, 0.5), (1, 2 / 3, 1))]
    thirds.append(((1 / 3, 2 / 3, 0), (1, 1, 1)))
    for parts, rtol in ((halves, 1e-9), (thirds, 1e-6)):
        rec = pit.reconcile({**model, **split_cells(model["count"], model["columns"], parts)}, ECON)
        np.testing.assert_array_equal(rec.by_bench["bench"], base.by_bench["bench"])
        for name in ("shell", "no_ramp", "design"):
            np.testing.assert_allclose(rec.summary[name], base.summary[name], rtol=rtol)
            for q in ("tonnes", "contained_metal"):
                np.testing.assert_allclose(
                    rec.by_bench[f"{q}_{name}"], base.by_bench[f"{q}_{name}"], rtol=rtol
                )

    # Sub-blocks with their own grades: design tonnes and metal against a Sutherland-Hodgman
    # clip of each footprint cut by a wall, and routing by the closed-form break-even grade.
    keys = split_cells(model["count"], model["columns"], thirds)
    rng = np.random.default_rng(3)
    g = keys["columns"]["au"] * rng.uniform(0.5, 1.5, len(keys["parent"]))
    keys["columns"]["au"] = g
    rec = pit.reconcile({**model, **keys}, ECON)
    lo, hi = subblock_boxes(model["origin"], model["size"], model["count"], keys)
    parent = keys["parent"].astype(np.int64)
    f = np.asarray(pit.block_fractions)[parent]
    partial = np.where((f > 0) & (f < 1))[0]
    assert len(partial) > 0
    for i in partial:
        k = int(parent[i] // (NX * NY)) - pit.floor_layer
        area = sum(sh_clip_area(r, lo[i, 0], lo[i, 1], hi[i, 0], hi[i, 1]) for r in pit.sections[k])
        f[i] = area / ((hi[i, 0] - lo[i, 0]) * (hi[i, 1] - lo[i, 1]))
    t = keys["columns"]["density"] * np.prod(hi - lo, axis=1)
    ore = 45.0 * g - 12.0 > -2.0
    design = dict(zip(rec.summary["quantity"], rec.summary["design"]))
    assert design["tonnes"] == pytest.approx(float(np.sum(f * t)), rel=1e-7)
    assert design["ore_tonnes"] == pytest.approx(float(np.sum((f * t)[ore])), rel=1e-7)
    assert design["contained_metal"] == pytest.approx(float(np.sum((f * t * g)[ore])), rel=1e-7)

    with pytest.raises(mp.InvalidInput, match="designed on"):
        pit.reconcile({**model, **keys, "origin": (5.0, 0.0, 0.0)}, ECON)
    for call in (
        lambda: mp.design_pit({**model, **keys}, np.ones(len(g), bool), SLOPES),
        lambda: mp.pit_panels([pit], {**model, **keys}, ECON),
    ):
        with pytest.raises(mp.InvalidInput, match="sub-blocked"):
            call()


def test_box_sector_osa_matches_the_bench_geometry():
    model, shell = model_with(column_shell)
    pit = mp.design_pit(model, shell, CONE_SLOPES, min_floor_width_m=30.0)
    assert pit.is_valid, pit.validation
    n, h = pit.n_benches, pit.bench_height_m
    expected = math.degrees(math.atan2(n * h, n * h / math.tan(math.radians(70.0)) + (n - 1) * 6.0))
    osa = pit.sector_osa()
    # The offsets are exact to the kernel's snapping tolerance.
    np.testing.assert_allclose(osa["osa_deg"], expected, rtol=1e-7)
    np.testing.assert_allclose(osa["height_m"], n * h)
    rec = pit.reconcile(model, ECON)
    np.testing.assert_array_equal(rec.sectors["osa_deg"], osa["osa_deg"])
    np.testing.assert_array_equal(rec.sectors["azimuth_deg"], [0.0, 90.0, 180.0, 270.0])


def test_pit_panels_balance_against_the_cumulative_designs():
    def inner(ix, iy, iz, cx, cy):
        return (cx > X0 + 20) & (cx < X1 - 20) & (cy > Y0 + 10) & (cy < Y1 - 10)

    model, outer_shell = model_with(column_shell)
    _, inner_shell = model_with(inner)
    phases = [mp.design_pit(model, s, SLOPES, min_floor_width_m=30.0) for s in (inner_shell, outer_shell)]
    panels = mp.pit_panels(phases, model, ECON)
    t = np.asarray(mp.evaluate_economics(model, ECON).tonnes)
    f = [np.asarray(p.block_fractions) for p in phases]
    cum = np.maximum(f[0], f[1])
    phase = np.asarray(panels["phase"])
    assert set(phase) == {0, 1}
    tonnes = np.asarray(panels["tonnes"])
    assert np.sum(tonnes[phase == 0]) == pytest.approx(np.sum(f[0] * t), rel=1e-12)
    assert np.sum(tonnes) == pytest.approx(np.sum(cum * t), rel=1e-12)
    assert np.all(tonnes > 0)
    np.testing.assert_allclose(np.asarray(panels["ore_tonnes"]) + panels["waste_tonnes"], tonnes, rtol=1e-12)
    layer = np.arange(len(t)) // (NX * NY)
    for row in range(len(phase)):
        on = layer == panels["layer"][row]
        w = f[0] if phase[row] == 0 else cum - f[0]
        assert tonnes[row] == pytest.approx(np.sum(w[on] * t[on]), rel=1e-12)
        assert panels["elevation"][row] == panels["layer"][row] * DX


# ---------------------------------------------------------------------------
# Topography
# ---------------------------------------------------------------------------


def plane(z0, sx, lo=-100.0, hi=500.0):
    v = np.array([[x, y, z0 + sx * (x - 200.0)] for y in (lo, hi) for x in (lo, hi)])
    return {"kind": "mesh", "coords": v, "triangles": np.array([[0, 1, 3], [0, 3, 2]])}


def clip_poly(poly, f):
    """Clip a plan polygon to ``f >= 0`` for a linear ``f``."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        fa, fb = f(a), f(b)
        if fa >= 0:
            out.append(a)
        if (fa >= 0) != (fb >= 0):
            out.append(a + (b - a) * (fa / (fa - fb)))
    return out


def integral_linear(poly, f):
    """Exact integral of a linear ``f`` over a plan polygon: area times f(centroid)."""
    if len(poly) < 3:
        return 0.0
    p = np.asarray(poly) - poly[0]
    c = p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]
    a = 0.5 * c.sum()
    if abs(a) < 1e-300:
        return 0.0
    g = np.array([((p[:, 0] + np.roll(p[:, 0], -1)) * c).sum(), ((p[:, 1] + np.roll(p[:, 1], -1)) * c).sum()])
    return abs(a) * f(poly[0] + g / (6.0 * a))


def void_oracle(mesh, ground, cap):
    """Volume of ``bottom < z < min(ground, cap)`` over the lower faces of a closed pit solid."""
    v = np.asarray(mesh.coords)
    total = 0.0
    for t in np.asarray(mesh.triangles):
        q = v[t]
        nz = (q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[1, 1] - q[0, 1]) * (q[2, 0] - q[0, 0])
        if nz >= -1e-12:
            continue  # the cap and vertical walls
        coef = np.linalg.solve(np.column_stack([q[:, :2], np.ones(3)]), q[:, 2])

        def bottom(p, coef=coef):
            return coef[0] * p[0] + coef[1] * p[1] + coef[2]

        tri = list(q[:, :2])
        low = clip_poly(clip_poly(tri, lambda p: cap - ground(p)), lambda p, b=bottom: ground(p) - b(p))
        high = clip_poly(clip_poly(tri, lambda p: ground(p) - cap), lambda p, b=bottom: cap - b(p))
        total += integral_linear(low, lambda p, b=bottom: ground(p) - b(p))
        total += integral_linear(high, lambda p, b=bottom: cap - b(p))
    return total


@pytest.mark.parametrize("slope", [0.0, 0.05])
def test_topography_clips_the_pit_at_the_daylight_line(slope):
    model, shell = model_with(column_shell)
    topo = plane(35.0, slope)

    def ground(p):
        return 35.0 + slope * (p[0] - 200.0)

    pit = mp.design_pit(model, shell, SLOPES, min_floor_width_m=30.0, topography=topo)
    assert pit.is_valid, pit.validation
    assert pit.recipe.has_topography
    # The top crest stands above the ground everywhere, the bench below does not.
    top = pit.string(pit.n_benches - 1, "crest")
    assert np.all(top.elevation_m >= np.array([ground(p) for p in top.coords]))
    below = pit.string(pit.n_benches - 2, "crest")
    assert np.any(below.elevation_m < np.array([ground(p) for p in below.coords]))
    for s in pit.clipped_strings:
        assert np.all(s.coords[:, 2] <= np.array([ground(p) for p in s.coords]) + 1e-9)
    loops = pit.daylight
    assert len(loops) == 1
    np.testing.assert_allclose(loops[0][:, 2], [ground(p) for p in loops[0]], atol=1e-9)
    full = pit.to_surface(clip_to_topography=False)
    expected = void_oracle(full, ground, top.elevation_m)
    void = pit.to_surface(engine="in-house")
    assert void.volume == pytest.approx(expected, rel=1e-9)
    assert is_two_manifold_sphere(void)
    assert void.volume < full.volume
    again = mp.replay_pit_design(mp.DesignRecipe.from_json(pit.recipe.to_json()), model, SLOPES)
    assert again.recipe.has_topography
    np.testing.assert_array_equal(again.to_surface(engine="in-house").coords, void.coords)
    wf = pytest.importorskip("wireframes")
    other = pit.to_surface(engine="wireframes")
    assert other.volume == pytest.approx(expected, rel=1e-6)
    assert wf.Mesh.from_minetypes(void).is_closed


@pytest.mark.parametrize("slope", [0.0, 0.03])
def test_ramp_exit_road_runs_on_the_ground_to_the_exit_pose(slope):
    model, shell = model_with(cone_shell)
    topo = plane(35.0, slope)
    rule = mp.RampRule(
        exit_point=(200.0, 390.0, 35.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
    )
    pit = mp.design_pit(
        model,
        shell,
        CONE_SLOPES,
        ramps=[rule],
        min_floor_width_m=30.0,
        smoothing_radius_m=20.0,
        topography=topo,
    )
    assert pit.is_valid, pit.validation
    r = pit.ramp
    x, y, z = (np.asarray(r[c]) for c in ("x", "y", "z"))
    exit_road = np.asarray(r["exit"])
    assert exit_road.sum() > 10 and exit_road[-1]
    # The road ends on the exit pose and runs on the ground.
    assert math.hypot(x[-1] - 200.0, y[-1] - 390.0) < 1e-6
    np.testing.assert_allclose(z[exit_road], 35.0 + slope * (x[exit_road] - 200.0), atol=1e-9)
    # Last chord heading plus half its turn from the chord before (exact on an arc).
    h1 = math.atan2(x[-1] - x[-2], y[-1] - y[-2])
    h0 = math.atan2(x[-2] - x[-3], y[-2] - y[-3])
    turn = math.remainder(h1 - h0, math.tau)
    assert abs(math.degrees(h1 + 0.5 * turn)) < 0.5
    assert np.min(r["radius_m"]) >= 15.0 * (1 - 1e-6)


# ---------------------------------------------------------------------------
# Ramp road in the pit surface
# ---------------------------------------------------------------------------


def is_two_manifold_sphere(mesh):
    """Directed-edge pairing, one fan cycle around every vertex, and V - E + F = 2."""
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    if not closed_by_edge_pairing(mesh):
        return False
    used = np.unique(tri)
    if len(used) != len(mesh.coords):
        return False
    fan = {}
    for t in tri:
        for i in range(3):
            fan.setdefault(int(t[i]), {})[int(t[(i + 1) % 3])] = int(t[(i + 2) % 3])
    for nxt in fan.values():
        start = next(iter(nxt))
        cur, steps = nxt[start], 1
        while cur != start and cur in nxt and steps <= len(nxt):
            cur, steps = nxt[cur], steps + 1
        if cur != start or steps != len(nxt):
            return False
    return len(used) - 3 * len(tri) // 2 + len(tri) == 2


def crossing(a, b, c, d):
    """Parameter along a-b where it crosses c-d (both parameters in [0, 1]), or None."""
    r, s = b - a, d - c
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) <= 1e-12 * math.hypot(*r) * math.hypot(*s):
        return None
    w = c - a
    t = (w[0] * s[1] - w[1] * s[0]) / den
    u = (w[0] * r[1] - w[1] * r[0]) / den
    return t if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0 else None


def trim_edge(e, c, z, chainage, reach):
    """Local loop removal of one road edge polyline (stations `e`, centreline `c`).

    From the last edge vertex, the farthest later segment (within `reach` of chainage)
    that the next segment crosses closes a loop: the crossing becomes a vertex and the
    stations of the loop sit on it. A step back against the centreline that crosses
    nothing closes a loop at the last vertex. The first and last stations are kept.
    Returns the trimmed points, their elevations (a crossing linear in length between
    the kept stations beside it), each station's position on the trimmed edge, and the
    number of crossings.
    """
    n = len(e) - 1
    pts, kept, at, k, n_cross = [e[0]], [True], [0] * (n + 1), 0, 0
    while k < n:
        cur, nxt = pts[-1], e[k + 1]
        cut = None
        for j in range(k + 2, n):
            if chainage[j] - chainage[k + 1] > reach:
                break
            t = crossing(cur, nxt, e[j], e[j + 1])
            if t is not None and t * math.hypot(*(nxt - cur)) > 1e-9:
                cut = (j, t)
        if cut is not None:
            j, t = cut
            pts.append(cur + t * (nxt - cur))
            kept.append(False)
            at[k + 1 : j + 1] = [len(pts) - 1] * (j - k)
            k, n_cross = j, n_cross + 1
        elif k + 1 < n and np.dot(nxt - cur, c[k + 1] - c[k]) <= 0:
            at[k + 1] = len(pts) - 1
            k += 1
        else:
            pts.append(nxt)
            kept.append(True)
            at[k + 1] = len(pts) - 1
            k += 1
    pts = np.array(pts)
    station = {p: j for j, p in reversed(list(enumerate(at)))}
    zs = np.array([z[station[i]] if kept[i] else np.nan for i in range(len(pts))])
    for i in np.flatnonzero(~np.array(kept)):
        a = max(q for q in range(i) if kept[q])
        b = min(q for q in range(i, len(pts)) if kept[q])
        run = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts[a : b + 1], axis=0).T))]
        zs[i] = zs[a] + run[i - a] / run[-1] * (zs[b] - zs[a])
    return pts, zs, at, n_cross


def road_edges(pit):
    """Per ramp, both road edges of the in-pit stations (duplicates at run junctions
    merged) after local loop removal, as (points, elevations, station positions,
    crossings)."""
    r = pit.ramp
    names = ("x", "y", "z", "left_x", "left_y", "right_x", "right_y", "chainage_m", "width_m")
    cols = {c: np.asarray(r[c]) for c in names}
    ramp_id, ex = np.asarray(r["ramp"]), np.asarray(r["exit"])
    out = []
    for rid in np.unique(ramp_id):
        idx = np.flatnonzero((ramp_id == rid) & ~ex)
        rows = np.column_stack([cols[c][idx] for c in names])
        rows = rows[np.r_[True, np.any(np.diff(rows[:, :7], axis=0) != 0, axis=1)]]
        c, z, ch = rows[:, :2], rows[:, 2], rows[:, 7]
        reach = math.pi * rows[:, 8].max()
        out.append([trim_edge(e, c, z, ch, reach) for e in (rows[:, 3:5], rows[:, 5:7])])
    return out


def assert_simple(pts):
    """No two non-adjacent segments of the open polyline meet."""
    for i, j in itertools.combinations(range(len(pts) - 1), 2):
        if j > i + 1:
            assert crossing(pts[i], pts[i + 1], pts[j], pts[j + 1]) is None, (i, j)


def assert_road_in_surface(pit, mesh):
    """Every trimmed road edge segment and every station rung is a chain of mesh edges
    on the straight grade between its end vertices. Returns the number of trimmed
    stations and of loop crossings."""
    v = np.asarray(mesh.coords)
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    edges = {tuple(sorted(p)) for t in tri for p in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    tol = 1e-6 * np.ptp(v[:, :2], axis=0).max()

    def chain(a, b, za, zb):
        """Mesh vertices on plan segment a-b, in order, joined by mesh edges, with z on
        the straight grade between its ends."""
        d = b - a
        t = (v[:, :2] - a) @ d / (d @ d)
        off = np.hypot(*(v[:, :2] - a - np.outer(t, d)).T)
        on = np.flatnonzero((off <= tol) & (t >= -1e-9) & (t <= 1 + 1e-9))
        grade = np.abs(v[on, 2] - (za + np.clip(t[on], 0, 1) * (zb - za))) <= 1e-9
        # A road edge on the rim also carries the cut wall's twin vertices at the cap
        # elevation; every plan position on the segment has a vertex on the grade.
        assert {tuple(p) for p in v[on, :2]} == {tuple(p) for p in v[on[grade], :2]}
        on = on[grade]
        on = on[np.argsort(t[on])]
        assert len(on) >= 2
        np.testing.assert_allclose(v[on[[0, -1]], :2], [a, b], atol=1e-9)
        assert all(tuple(sorted((int(p), int(q)))) in edges for p, q in itertools.pairwise(on))

    n_segments = n_trimmed = n_cross = 0
    for sides in road_edges(pit):
        for pts, zs, at, nc in sides:
            assert_simple(pts)
            # 100% of the trimmed edge segments are mesh edge chains.
            for i in range(len(pts) - 1):
                chain(pts[i], pts[i + 1], zs[i], zs[i + 1])
                n_segments += 1
            # Stations not on a vertex of their own sit on a crossing or a step back.
            n_trimmed += len(at) - (len(pts) - nc)
            n_cross += nc
        (lp, lz, la, _), (rp, rz, ra, _) = sides
        for j in range(len(la)):
            chain(lp[la[j]], rp[ra[j]], lz[la[j]], rz[ra[j]])
    assert n_segments > 100
    return n_trimmed, n_cross


def assert_single_cover_in_plan(mesh, seed=7):
    """The pit faces (facing down) never overlap in plan and cover exactly the cap."""
    v = np.asarray(mesh.coords)
    q = v[np.asarray(mesh.triangles)]
    nz = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (
        q[:, 2, 0] - q[:, 0, 0]
    )
    scale = np.ptp(v[:, :2], axis=0).max() ** 2
    down, up = q[nz < -1e-12 * scale], q[nz > 1e-12 * scale]
    assert -nz[nz < 0].sum() == pytest.approx(nz[nz > 0].sum(), rel=1e-9)
    rng = np.random.default_rng(seed)
    lo, hi = v[:, :2].min(axis=0), v[:, :2].max(axis=0)
    pts = lo + rng.random((3000, 2)) * (hi - lo)

    def cover(tris, p):
        a, b, c = (tris[:, i, None, :2] for i in range(3))

        def side(u, w):
            return (w[..., 0] - u[..., 0]) * (p[None, :, 1] - u[..., 1]) - (w[..., 1] - u[..., 1]) * (
                p[None, :, 0] - u[..., 0]
            )

        s = np.stack([side(a, b), side(b, c), side(c, a)])
        return (np.all(s > 0, axis=0) | np.all(s < 0, axis=0)).sum(axis=0)

    for chunk in np.array_split(pts, 15):
        n_down, n_up = cover(down, chunk), cover(up, chunk)
        assert n_down.max() <= 1
        np.testing.assert_array_equal(n_down, n_up)
    assert 0 < cover(up, pts).sum() < len(pts)


def switchback_pit(graded, radius):
    model, shell = model_with(cone_shell)
    rule = mp.RampRule(
        exit_point=(190.0, 380.0, 60.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
        switchback_radius_m=radius,
        switchback_graded=graded,
        switchback_azimuths_deg=[270.0],
    )
    return mp.design_pit(
        model, shell, CONE_SLOPES, ramps=[rule], min_floor_width_m=30.0, smoothing_radius_m=20.0
    )


def test_spiral_ramp_road_is_built_into_a_closed_pit_surface(cone):
    _, _, pit = cone
    mesh = pit.to_surface()
    assert is_two_manifold_sphere(mesh)
    n_trimmed, _ = assert_road_in_surface(pit, mesh)
    assert n_trimmed <= 0.02 * len(pit.ramp)
    assert_single_cover_in_plan(mesh)
    np.testing.assert_array_equal(mesh.coords, pit.to_surface().coords)


@pytest.mark.parametrize(("graded", "radius"), [(False, 20.0), (True, 15.0)])
def test_switchback_road_is_built_into_a_closed_pit_surface(graded, radius):
    pit = switchback_pit(graded, radius)
    assert pit.is_valid, pit.validation
    mesh = pit.to_surface()
    assert is_two_manifold_sphere(mesh)
    n_trimmed, _ = assert_road_in_surface(pit, mesh)
    assert n_trimmed <= 0.02 * len(pit.ramp)
    assert_single_cover_in_plan(mesh)


def test_tight_turn_inside_edge_loops_are_trimmed_into_the_surface():
    # A 28 m road on 15 m switchbacks: the inside edge sits 1 m from the turn centre,
    # so the station-scale turn folds it back on itself.
    model, shell = model_with(cone_shell)
    rule = mp.RampRule(
        exit_point=(190.0, 380.0, 60.0),
        exit_azimuth_deg=0.0,
        width_m=28.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
        switchback_radius_m=15.0,
        switchback_azimuths_deg=[270.0],
    )
    pit = mp.design_pit(
        model, shell, CONE_SLOPES, ramps=[rule], min_floor_width_m=30.0, smoothing_radius_m=20.0
    )
    assert pit.is_valid, pit.validation
    mesh = pit.to_surface()
    assert is_two_manifold_sphere(mesh)
    n_trimmed, n_cross = assert_road_in_surface(pit, mesh)
    assert n_cross >= 1 and n_trimmed > n_cross
    assert_single_cover_in_plan(mesh)


@pytest.mark.parametrize("slope", [0.0, 0.03])
def test_ramp_road_surface_is_clipped_at_the_daylight_line(slope):
    model, shell = model_with(cone_shell)
    rule = mp.RampRule(
        exit_point=(200.0, 390.0, 35.0),
        exit_azimuth_deg=0.0,
        width_m=20.0,
        max_gradient=0.10,
        min_turn_radius_m=15.0,
    )
    pit = mp.design_pit(
        model,
        shell,
        CONE_SLOPES,
        ramps=[rule],
        min_floor_width_m=30.0,
        smoothing_radius_m=20.0,
        topography=plane(35.0, slope),
    )

    def ground(p):
        return 35.0 + slope * (p[0] - 200.0)

    full = pit.to_surface(clip_to_topography=False)
    assert is_two_manifold_sphere(full)
    assert_road_in_surface(pit, full)
    assert_single_cover_in_plan(full)
    top = pit.string(pit.n_benches - 1, "crest").elevation_m
    void = pit.to_surface(engine="in-house")
    assert void.volume == pytest.approx(void_oracle(full, ground, top), rel=1e-9)
    # Flat ground at the elevation of the road's last station touches the pit surface
    # from both sides along part of that cross-section: the sheets are split there, so
    # the void is still a strict closed 2-manifold.
    assert is_two_manifold_sphere(void)


def test_topography_must_cover_the_pit():
    model, shell = model_with(column_shell)
    pit = mp.design_pit(
        model, shell, SLOPES, min_floor_width_m=30.0, topography=plane(35.0, 0.0, 180.0, 220.0)
    )
    assert not pit.is_valid
    assert any(sev == "error" and m.startswith("topography coverage") for sev, m in pit.validation)


def test_invalid_inputs_raise():
    model, shell = model_with(column_shell)
    # Benches need one height: a domain whose rows disagree with the rest is refused.
    split, _ = model_with(column_shell, domain=lambda cx, cy: np.where(cx < 200.0, 1, 2))
    rows = [mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 4.0), mp.SlopeSectorRow(2, 0.0, 70.0, 15.0, 6.0, 4.0)]
    with pytest.raises(mp.InvalidInput, match="bench height"):
        mp.design_pit(split, shell, mp.SlopeSectorTable(rows), min_floor_width_m=30.0)
    missing, _ = model_with(column_shell, domain=lambda cx, cy: np.where(cx > 240.0, -1, 1))
    with pytest.raises(mp.InvalidInput, match="domain"):
        mp.design_pit(missing, shell, SLOPES, min_floor_width_m=30.0)
    rotated = dict(model, rotation=(10.0, 0.0, 0.0))
    with pytest.raises(mp.InvalidInput, match="unrotated"):
        mp.design_pit(rotated, shell, SLOPES)
    with pytest.raises(mp.SolverError, match="min_floor_width_m"):
        mp.design_pit(model, shell, SLOPES, min_floor_width_m=200.0)
    with pytest.raises(mp.InvalidInput, match="min_turn_radius_m"):
        mp.RampRule(exit_point=(0.0, 0.0, 0.0), exit_azimuth_deg=0.0, width_m=20.0, min_turn_radius_m=5.0)


# ---------------------------------------------------------------------------
# Dumps
# ---------------------------------------------------------------------------

SQUARE = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 100.0, 0.0], [0.0, 100.0, 0.0]])


def frustum(a1, a2, h):
    return h / 3.0 * (a1 + a2 + math.sqrt(a1 * a2))


def test_dump_volumes_match_pyramid_and_frustum_closed_forms():
    pyramid = mp.design_dump(SQUARE, repose_angle_deg=45.0, lift_height_m=10.0)
    assert pyramid.stop_reason == "apex" and pyramid.lift_count == 5
    assert pyramid.volume_m3 == pytest.approx(100.0**2 * 50.0 / 3.0, rel=1e-9)
    assert pyramid.to_surface().volume == pytest.approx(pyramid.volume_m3, rel=1e-9)

    berms = mp.design_dump(SQUARE[::-1].copy(), repose_angle_deg=45.0, lift_height_m=10.0, berm_setback_m=5.0)
    side, expected = 100.0, 0.0
    while side > 0:
        h = min(10.0, side / 2.0)
        top = side - 2.0 * h
        expected += frustum(side**2, top**2, h)
        side = top - 10.0
    assert berms.volume_m3 == pytest.approx(expected, rel=1e-9)
    cols = berms.lift_columns
    np.testing.assert_allclose(cols["base_area_m2"], [1e4, 70.0**2, 40.0**2, 10.0**2], rtol=1e-9)

    steep = math.degrees(math.atan(2.0))
    capped = mp.design_dump(SQUARE, repose_angle_deg=steep, lift_height_m=10.0, target_volume_m3=150_000.0)
    assert capped.stop_reason == "target_volume"
    assert capped.volume_m3 == pytest.approx(150_000.0, rel=1e-9)
    tall = mp.design_dump(SQUARE, repose_angle_deg=steep, lift_height_m=10.0, target_elevation_m=25.0)
    assert tall.stop_reason == "target_elevation" and tall.lift_columns["top_z"][-1] == pytest.approx(25.0)
    expected = sum(
        frustum((100 - z / 1.0) ** 2, (100 - (z + h) / 1.0) ** 2, h) for z, h in ((0, 10), (10, 10), (20, 5))
    )
    assert tall.volume_m3 == pytest.approx(expected, rel=1e-9)
    assert mp.DesignedDump.from_json(tall.to_json()).volume_m3 == tall.volume_m3
    with pytest.raises(mp.InvalidInput, match="needs a topography"):
        mp.design_dump(
            SQUARE + [[0, 0, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]], repose_angle_deg=37.0, lift_height_m=10.0
        )


def lower_envelope_integral(fs, a):
    """Exact integral over [0, a]^2 of the minimum of the linear functions ``fs``."""
    square = [np.array(p, float) for p in ((0, 0), (a, 0), (a, a), (0, a))]
    total = 0.0
    for i, fi in enumerate(fs):
        poly = square
        for j, fj in enumerate(fs):
            if j != i and poly:
                poly = clip_poly(poly, lambda p, fi=fi, fj=fj: fj(p) - fi(p))
        total += integral_linear(poly, fi)
    return total


def test_draped_dump_matches_the_repose_envelope_on_an_inclined_base():
    a, s, alpha = 100.0, 0.2, 37.0
    topo = plane(0.2 * 200.0, s)  # z = 0.2 x
    toe = np.array([[0.0, 0.0, 0.0], [a, 0.0, s * a], [a, a, s * a], [0.0, a, 0.0]])
    dump = mp.design_dump(toe, repose_angle_deg=alpha, lift_height_m=10.0, topography=topo)
    assert dump.draped and dump.stop_reason == "apex"
    tan_a = math.tan(math.radians(alpha))
    k = math.sqrt(tan_a * tan_a - s * s)
    fs = [
        lambda p: p[0] * (tan_a - s),
        lambda p: (a - p[0]) * (tan_a + s),
        lambda p: p[1] * k,
        lambda p: (a - p[1]) * k,
    ]
    assert dump.volume_m3 == pytest.approx(lower_envelope_integral(fs, a), rel=1e-6)
    assert mp.DesignedDump.from_json(dump.to_json()).volume_m3 == dump.volume_m3
    flat = mp.design_dump(SQUARE, repose_angle_deg=45.0, lift_height_m=10.0, topography=plane(0.0, 0.0))
    assert flat.draped
    assert flat.volume_m3 == pytest.approx(100.0**2 * 50.0 / 3.0, rel=1e-6)


def is_closed(mesh):
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    codes = directed[:, 0] * len(mesh.coords) + directed[:, 1]
    rev = directed[:, 1] * len(mesh.coords) + directed[:, 0]
    return len(np.unique(codes)) == len(codes) and bool(np.all(np.isin(rev, codes)))


def test_draped_dump_surface_is_a_closed_solid_of_the_dump_volume():
    a, s, alpha = 100.0, 0.2, 37.0
    topo = plane(0.2 * 200.0, s)
    toe = np.array([[0.0, 0.0, 0.0], [a, 0.0, s * a], [a, a, s * a], [0.0, a, 0.0]])
    for kw in ({}, {"target_volume_m3": 50_000.0}, {"target_elevation_m": 20.0}):
        dump = mp.design_dump(toe, repose_angle_deg=alpha, lift_height_m=10.0, topography=topo, **kw)
        mesh = dump.to_surface()
        assert is_closed(mesh)
        # A height field between the ground and the capped cone envelope, linear on a
        # plan grid of 1/256 of the toe diagonal.
        assert mesh.volume == pytest.approx(dump.volume_m3, rel=5e-4)
        z = np.asarray(mesh.coords)[:, 2]
        x = np.asarray(mesh.coords)[:, 0]
        assert np.all(z >= s * x - 1e-9)
        above = z > s * x + 1e-9
        assert z[above].max() <= dump.lift_columns["top_z"][-1] + 1e-9


def test_draped_dump_berm_setbacks_match_the_horizontal_lifts_on_flat_ground():
    flat = mp.design_dump(
        SQUARE, repose_angle_deg=45.0, lift_height_m=10.0, berm_setback_m=5.0, topography=plane(0.0, 0.0)
    )
    level = mp.design_dump(SQUARE, repose_angle_deg=45.0, lift_height_m=10.0, berm_setback_m=5.0)
    assert flat.draped and flat.lift_count == level.lift_count
    assert flat.volume_m3 == pytest.approx(level.volume_m3, rel=1e-6)
    np.testing.assert_allclose(flat.lift_columns["base_area_m2"][1:], [70.0**2, 40.0**2, 10.0**2], rtol=1e-6)
    mesh = flat.to_surface()
    assert is_closed(mesh) and mesh.volume == pytest.approx(flat.volume_m3, rel=5e-4)

    a, s, alpha = 100.0, 0.2, 37.0
    topo = plane(0.2 * 200.0, s)
    toe = np.array([[0.0, 0.0, 0.0], [a, 0.0, s * a], [a, a, s * a], [0.0, a, 0.0]])
    plain = mp.design_dump(toe, repose_angle_deg=alpha, lift_height_m=10.0, topography=topo)
    berms = mp.design_dump(
        toe, repose_angle_deg=alpha, lift_height_m=10.0, berm_setback_m=5.0, topography=topo
    )
    # The first lift is the same envelope; the setbacks only take volume away above it.
    assert berms.lift_columns["volume_m3"][0] == pytest.approx(plain.lift_columns["volume_m3"][0], rel=1e-12)
    assert berms.volume_m3 < plain.volume_m3
    mesh = berms.to_surface()
    assert is_closed(mesh) and mesh.volume == pytest.approx(berms.volume_m3, rel=5e-4)
