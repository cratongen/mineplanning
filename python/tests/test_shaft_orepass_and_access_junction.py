"""Shaft and orepass location (AASMP ch. 34) and the NPV access junction (AASMP ch. 35).

Oracles: the mining-kb checks literature/kb/underground/py/test_shaft_location.py and
test_npv_access_djpa.py (their Weiszfeld, nested ternary search, direct search and critical
angles, re-implemented here in NumPy), and brute-force grid searches written here. The
routing and vertical costs of every level tuple are recomputed here from the docstring rules.
"""

from __future__ import annotations

import itertools
import math

import mineplanning as mp
import numpy as np
import pytest

D_DEV, H_HAUL = 3265.0, 0.75  # $/m and $/(t.km)
UP, DOWN = 0.75, 0.85
RATES = {
    "drive_cost_per_m": D_DEV,
    "drive_haul_cost_per_tkm": H_HAUL,
    "decline_up_cost_per_tkm": UP,
    "decline_down_cost_per_tkm": DOWN,
    "orepass_cost_per_m": 1210.0,
    "orepass_fixed_cost": 1.0e6,
    "shaft_cost_per_m": 25000.0,
    "shaft_sump_m": 120.0,
}


def _grid_min(f, lo, hi, n=41, zooms=30):
    """Brute force on a 2D box: grid search zoomed onto its best node; f takes (k, 2) arrays."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    best = None
    for _ in range(zooms):
        xs, ys = np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)
        grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        vals = f(grid)
        i = int(np.argmin(vals))
        best = (grid[i], float(vals[i]))
        half = 0.1 * (hi - lo)
        lo, hi = best[0] - half, best[0] + half
    return best


def _star(pts, w, w6, a, n):
    """Reduced star cost of section 2.3 for many orepass positions x, shape (k, 2)."""
    pts = np.asarray(pts, float)

    def f(x):
        x = np.atleast_2d(x)
        cost = sum(wi * np.linalg.norm(x - p, axis=1) for p, wi in zip(pts, w))
        return cost + w6 * np.abs((x - a) @ n)

    return f


def _kb_weiszfeld(pts, w, a, n, tol=1e-11, max_iter=200000):
    """The alternating Weiszfeld of the KB check (p = proj_l(x), then one weighted step)."""
    x = np.average(pts, axis=0, weights=w[:-1])
    for _ in range(max_iter):
        p = x - ((x - a) @ n) * n
        anchors = np.vstack([pts, p])
        coef = w / np.maximum(np.linalg.norm(anchors - x, axis=1), 1e-12)
        x_new = (coef[:, None] * anchors).sum(axis=0) / coef.sum()
        if np.linalg.norm(x_new - x) < tol:
            return x_new
        x = x_new
    return x


def _kb_nested_minimum(f, box=(-2000.0, 3000.0)):
    """Reference minimum of a convex 2D cost by nested ternary search (KB check)."""

    def ternary(g, lo, hi, iters=200):
        for _ in range(iters):
            m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
            lo, hi = (lo, m2) if g(m1) <= g(m2) else (m1, hi)
        return 0.5 * (lo + hi)

    def best_y(x0):
        return ternary(lambda y: float(f(np.array([x0, y]))[0]), *box)

    x0 = ternary(lambda x0: float(f(np.array([x0, best_y(x0)]))[0]), *box, iters=120)
    return np.array([x0, best_y(x0)])


def test_star_matches_the_kb_toy_star():
    """The KB toy star (five decline points, a slanted standoff line) as a two-tip tuple."""
    pts = np.array([[0.0, 0.0], [600.0, 150.0], [150.0, 420.0], [320.0, 700.0], [780.0, 560.0]])
    t = np.array([4.0e6, 1.5e6, 2.0e6, 3.0e6, 1.0e6])
    a = np.array([1400.0, 0.0])
    n = np.array([0.97, 0.243]) / np.linalg.norm([0.97, 0.243])
    tangent = np.array([-n[1], n[0]])
    # p1, p2 on L1; p3 on L2 (decline 0 only); p4, p5 on L3. Each point tips its own tonnes.
    rl = np.array([-300.0, -300.0, -100.0, 100.0, 100.0])
    loc = mp.locate_shaft_and_orepass(
        pts,
        rl,
        t,
        decline=[0, 1, 0, 0, 1],
        standoff_line=(tuple(a), tuple(a + 500.0 * tangent)),
        surface_rl=600.0,
        **RATES,
    )
    c = loc.candidates
    row = int(np.flatnonzero((c["haul_level_rl"] == -300.0) & (c["intermediate_rl"] == -100.0))[0])
    assert c["decline_haul_cost"][row] == 0.0
    w = np.append(D_DEV + H_HAUL * 1e-3 * t, D_DEV + H_HAUL * 1e-3 * t.sum())
    f = _star(pts, w[:-1], w[-1], a, n)
    x = np.array([c["orepass_x"][row], c["orepass_y"][row]])
    ref = _kb_nested_minimum(f)
    kb = _kb_weiszfeld(pts, w, a, n)
    f_ref = float(f(ref)[0])
    assert abs(c["drive_cost"][row] - f_ref) <= 1e-6 * f_ref
    assert c["drive_cost"][row] <= float(f(kb)[0]) + 1e-6
    assert np.linalg.norm(x - ref) < 0.5
    shaft = np.array([c["shaft_x"][row], c["shaft_y"][row]])
    assert abs((shaft - a) @ n) < 1e-8 and abs((x - shaft) @ tangent) < 1e-8


def _toy_mine():
    """Two declines; decline 1 misses the bottom two levels."""
    levels = np.arange(300.0, -301.0, -100.0)
    tonnes0 = np.array([0.4, 0.8, 1.6, 2.2, 2.0, 1.4, 0.6]) * 1.0e6
    xy0 = np.column_stack([0.9 * (300.0 - levels), np.zeros(7)])
    keep = levels >= -100.0
    xy1 = np.column_stack([0.6 * (300.0 - levels[keep]), 120.0 + 0.3 * (300.0 - levels[keep])])
    tonnes1 = np.array([0.2, 0.5, 0.9, 0.7, 0.3]) * 1.0e6
    xy = np.vstack([xy0, xy1])
    rl = np.concatenate([levels, levels[keep]])
    tonnes = np.concatenate([tonnes0, tonnes1])
    decline = np.array([0] * 7 + [1] * 5)
    return xy, rl, tonnes, decline


def _brute_tuple(tips, xy, rl, tonnes, decline, grad, line, surface, rates):
    """Total cost of one level tuple from the docstring rules, with a grid-searched star."""
    a = np.asarray(line[0], float)
    d = np.subtract(line[1], line[0])
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    routed = np.zeros(len(rl))
    decline_cost = 0.0
    for k in sorted(set(decline.tolist())):
        on_k = np.flatnonzero(decline == k)
        tip_rows = [i for tip in tips for i in on_k if rl[i] == tip]
        if not tip_rows:
            if tonnes[on_k].sum() > 0:
                return None
            continue
        per_vertical = math.sqrt(1.0 + 1.0 / grad[k] ** 2)
        for i in on_k:
            costs = [
                (
                    (UP if rl[j] > rl[i] else DOWN) * 1e-3 * abs(rl[j] - rl[i]) * per_vertical * tonnes[i],
                    rl[j],
                    j,
                )
                for j in tip_rows
            ]
            c, _, j = min(costs)
            decline_cost += c
            routed[j] += tonnes[i]
    star = [
        i
        for tip in tips
        for k in sorted(set(decline.tolist()))
        for i in np.flatnonzero((decline == k) & (rl == tip))
    ]
    w = D_DEV + H_HAUL * 1e-3 * routed[star]
    f = _star(xy[star], w, D_DEV + H_HAUL * 1e-3 * tonnes.sum(), a, n)
    _, drive = _grid_min(f, [-1500.0, -1500.0], [2500.0, 2500.0])
    vertical = rates["shaft_cost_per_m"] * (surface - tips[0] + rates["shaft_sump_m"])
    if len(tips) > 1:
        vertical += rates["orepass_cost_per_m"] * (tips[-1] - tips[0]) + rates["orepass_fixed_cost"]
    return vertical + decline_cost + drive, routed


@pytest.mark.parametrize("shaft_cost", [25000.0, 75000.0])
def test_level_enumeration_matches_brute_force(shaft_cost):
    xy, rl, tonnes, decline = _toy_mine()
    grad = [1.0 / 7.0, 1.0 / 6.0]
    line = ((900.0, -200.0), (950.0, 600.0))
    rates = {**RATES, "shaft_cost_per_m": shaft_cost}
    loc = mp.locate_shaft_and_orepass(
        xy, rl, tonnes, decline=decline, decline_gradient=grad, standoff_line=line, surface_rl=1000.0, **rates
    )
    levels = sorted(set(rl.tolist()))
    brute = {}
    for size in (1, 2, 3):
        for tips in itertools.combinations(levels, size):
            res = _brute_tuple(tips, xy, rl, tonnes, decline, grad, line, 1000.0, rates)
            if res is not None:
                brute[tips] = res[0]
    c = loc.candidates
    got = {}
    for i in range(len(c)):
        tips = tuple(
            float(c[k][i]) for k in ("haul_level_rl", "intermediate_rl", "top_rl") if not np.isnan(c[k][i])
        )
        got[tips] = float(c["total_cost"][i])
    assert set(got) == set(brute)  # every tuple, and only the feasible ones
    assert len(got) == len(levels) + math.comb(len(levels), 2) + math.comb(len(levels), 3) - 3
    for tips, total in got.items():
        assert total <= brute[tips] * (1 + 1e-9), tips
        assert total >= brute[tips] * (1 - 1e-7), tips
    best = min(brute, key=brute.get)
    assert (loc.haul_level_rl, *loc.tipping_levels_rl) == best
    assert loc.total_cost == pytest.approx(min(got.values()), rel=1e-12)
    parts = loc.shaft_cost + loc.orepass_cost + loc.decline_haul_cost + loc.drive_cost
    assert loc.total_cost == pytest.approx(parts, rel=1e-12)


def test_tonnes_balance_through_the_star():
    xy, rl, tonnes, decline = _toy_mine()
    line = ((900.0, -200.0), (950.0, 600.0))
    loc = mp.locate_shaft_and_orepass(
        xy, rl, tonnes, decline=decline, standoff_line=line, surface_rl=1000.0, **RATES
    )
    tun = loc.tunnels
    shaft = tun["access"] == -1
    assert shaft.sum() == 1
    assert tun["tonnes"][shaft][0] == pytest.approx(tonnes.sum(), rel=1e-12)
    assert tun["tonnes"][~shaft].sum() == pytest.approx(tonnes.sum(), rel=1e-12)
    assert tun["cost"].sum() == pytest.approx(loc.drive_cost, rel=1e-9)
    ends = xy[tun["access"][~shaft]]
    assert np.allclose(np.linalg.norm(ends - loc.orepass_xy, axis=1), tun["length_m"][~shaft])
    assert tun["length_m"][shaft][0] == pytest.approx(np.linalg.norm(loc.orepass_xy - loc.shaft_xy))
    d = np.subtract(line[1], line[0])
    e = loc.shaft_xy - np.array(line[0])
    assert abs(d[0] * e[1] - d[1] * e[0]) < 1e-6 * np.linalg.norm(d)


def test_dearer_shaft_does_not_lower_the_haul_level():
    xy, rl, tonnes, decline = _toy_mine()
    best = []
    for shaft_cost in (25000.0, 50000.0, 75000.0):
        rates = {**RATES, "shaft_cost_per_m": shaft_cost}
        loc = mp.locate_shaft_and_orepass(
            xy,
            rl,
            tonnes,
            decline=decline,
            standoff_line=((900.0, -200.0), (950.0, 600.0)),
            surface_rl=1000.0,
            **rates,
        )
        best.append(loc.haul_level_rl)
    assert best[0] <= best[1] <= best[2]


def test_shaft_inputs_are_checked():
    xy, rl, tonnes, decline = _toy_mine()
    ok = {"standoff_line": ((900.0, -200.0), (950.0, 600.0)), "surface_rl": 1000.0, **RATES}
    with pytest.raises(mp.InvalidInput):
        mp.locate_shaft_and_orepass(xy, rl, -tonnes, decline=decline, **ok)
    with pytest.raises(mp.InvalidInput):
        mp.locate_shaft_and_orepass(xy, rl, tonnes, decline=decline, **{**ok, "surface_rl": 0.0})
    with pytest.raises(mp.InvalidInput):
        mp.locate_shaft_and_orepass(
            xy, rl, tonnes, decline=decline, **{**ok, "standoff_line": ((1, 1), (1, 1))}
        )
    with pytest.raises(mp.InvalidInput):
        mp.locate_shaft_and_orepass(xy, rl, tonnes, **ok)  # decline 0 twice on a level
    with pytest.raises(mp.InvalidInput):
        mp.locate_shaft_and_orepass(xy, rl, tonnes, decline=decline, decline_gradient=[0.1, 0.0], **ok)


# ---------------------------------------------------------------------------
# NPV access junction
# ---------------------------------------------------------------------------

V1, V2, C_RATE, D_RATE = 60.0e6, 40.0e6, 6000.0, 1560.0
BENIGN = [np.array([0.0, 0.0]), np.array([900.0, 500.0]), np.array([1000.0, -300.0])]


def _npv(s, pts, r):
    """Corrected objective of KB chapter 04, section 2.2, for junctions s of shape (k, 2)."""
    s = np.atleast_2d(s)
    l0, l1, l2 = (np.linalg.norm(s - p, axis=1) for p in pts)
    vc = C_RATE * D_RATE / math.log(r)
    return (
        (V1 + vc) * r ** (-(l0 + l1) / D_RATE)
        + (V2 + vc) * r ** (-(l0 + l2) / D_RATE)
        - vc * (r ** (-l0 / D_RATE) + 1.0)
    )


def _junction(pts, d):
    p3 = [(*p, 0.0) for p in pts] if len(pts[0]) == 2 else pts
    return mp.npv_access_junction(
        *p3, value_1=V1, value_2=V2, cost_per_m=C_RATE, advance_m_per_year=D_RATE, discount_rate=d
    )


def test_junction_matches_a_grid_search():
    previous = None
    for d in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
        r = 1.0 + d
        j = _junction(BENIGN, d)
        assert j.case == "interior" and 0 < j.iterations < 200
        s, neg = _grid_min(lambda z, r=r: -_npv(z, BENIGN, r), [-100.0, -400.0], [1100.0, 600.0])
        assert np.linalg.norm(j.junction[:2] - s) < 0.05
        assert j.npv >= -neg - 1e-9 * abs(neg)
        assert j.npv == pytest.approx(float(_npv(j.junction[:2], BENIGN, r)[0]), rel=1e-12)
        assert np.allclose([np.linalg.norm(j.junction[:2] - p) for p in BENIGN], j.link_lengths_m)
        # The force balance of section 2.3 holds at the junction.
        u = [(j.junction[:2] - p) / np.linalg.norm(j.junction[:2] - p) for p in BENIGN]
        a = (V1 * math.log(r) / D_RATE + C_RATE) * r ** (-j.link_lengths_m[1] / D_RATE)
        b = (V2 * math.log(r) / D_RATE + C_RATE) * r ** (-j.link_lengths_m[2] / D_RATE)
        force = (a + b - C_RATE) * u[0] + a * u[1] + b * u[2]
        assert np.linalg.norm(force) < 1e-6 * C_RATE
        if previous is not None:  # a higher rate pulls the junction toward the portal
            assert j.link_lengths_m[0] < previous.link_lengths_m[0] and j.npv < previous.npv
        previous = j


def _triangle(d_a, d_b, apex_angle, apex):
    q0, qa = np.array([0.0, 0.0]), np.array([d_a, 0.0])
    qb = d_b * np.array([math.cos(apex_angle), math.sin(apex_angle)])
    return {"p0": [q0, qa, qb], "p1": [qa, q0, qb], "p2": [qa, qb, q0]}[apex]


def test_vertex_tests_follow_the_critical_angles():
    """The KB critical angles: 0.08 rad above the angle the vertex is optimal, below it not."""
    r = 1.10
    k1 = V1 * math.log(r) / D_RATE + C_RATE
    k2 = V2 * math.log(r) / D_RATE + C_RATE
    cases = []
    a, b = k1 * r ** (-600.0 / D_RATE), k2 * r ** (-700.0 / D_RATE)
    cases.append(
        ("p0", 600.0, 700.0, math.acos(1 + C_RATE * (C_RATE - 2 * a - 2 * b) / (2 * a * b)), "portal")
    )
    a, b = k1, k2 * r ** (-300.0 / D_RATE)
    phi = math.acos(-1 + C_RATE * (C_RATE - 2 * a) / (2 * b * (C_RATE - a - b)))
    cases.append(("p1", 900.0, 300.0, phi, "drawpoint_1"))
    a, b = k1 * r ** (-300.0 / D_RATE), k2
    phi = math.acos(-1 + C_RATE * (C_RATE - 2 * b) / (2 * a * (C_RATE - a - b)))
    cases.append(("p2", 900.0, 300.0, phi, "drawpoint_2"))
    for apex, da, db, critical, name in cases:
        for delta, at_vertex in ((0.08, True), (-0.08, False)):
            pts = _triangle(da, db, critical + delta, apex)
            j = _junction(pts, 0.10)
            assert (j.case == name) == at_vertex, (apex, delta, j.case)
            lo, hi = np.min(pts, axis=0) - 20.0, np.max(pts, axis=0) + 20.0
            s, neg = _grid_min(lambda z, pts=pts: -_npv(z, pts, r), lo, hi)
            assert np.linalg.norm(j.junction[:2] - s) < 0.05
            assert j.npv >= -neg - 1e-9 * abs(neg)


def test_printed_case_study_coordinates_give_a_vertex():
    """KB chapter 04, section 6: the printed points put the optimum on (800, 800, 0)."""
    p0, pa, pb = (0.0, 400.0, 400.0), (800.0, 800.0, 0.0), (1000.0, 1000.0, 0.0)
    kw = {"cost_per_m": C_RATE, "advance_m_per_year": D_RATE, "discount_rate": 0.10}
    j = mp.npv_access_junction(p0, pa, pb, value_1=V1, value_2=V2, **kw)
    assert j.case == "drawpoint_1" and np.allclose(j.junction, pa)
    assert j.npv / 1e6 == pytest.approx(86.253, abs=2e-3)
    j = mp.npv_access_junction(p0, pb, pa, value_1=V1, value_2=V2, **kw)
    assert j.case == "drawpoint_2" and np.allclose(j.junction, pa)
    assert j.npv / 1e6 == pytest.approx(85.930, abs=2e-3)
    assert j.npv < 86.872e6  # below the printed Table 1 NPV


def test_junction_in_3d_lies_in_the_plane_of_the_triangle():
    rot = np.array([[0.6, 0.0, -0.8], [0.0, 1.0, 0.0], [0.8, 0.0, 0.6]])
    shift = np.array([100.0, -50.0, 30.0])
    pts3 = [rot @ np.append(p, 0.0) + shift for p in BENIGN]
    j3 = _junction(pts3, 0.10)
    j2 = _junction(BENIGN, 0.10)
    assert np.allclose(j3.junction, rot @ np.append(j2.junction[:2], 0.0) + shift, atol=1e-6)
    assert j3.npv == pytest.approx(j2.npv, rel=1e-12)


def test_junction_inputs_are_checked():
    with pytest.raises(mp.InvalidInput):
        _junction(BENIGN, 0.0)
    with pytest.raises(mp.InvalidInput):
        _junction([np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([2.0, 2.0])], 0.1)
    with pytest.raises(mp.InvalidInput):
        mp.npv_access_junction(
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            value_1=-1.0,
            value_2=1.0,
            cost_per_m=1.0,
            advance_m_per_year=1.0,
            discount_rate=0.1,
        )
