"""M6 acceptance checks from docs/design/M6-underground-development-and-dubins.md section 5.

The planar oracle builds every Dubins word from turning circles and their tangent lines,
independently of the Rust `atan2` word formulas. Paths are checked by integrating their
reported arcs and straights in closed form here. The development model uses strike 0 and
dip 90, so every stope part is an axis-aligned box and clearances, drive offsets, and block
overlaps have closed forms in NumPy.
"""

import collections
import json
import math
import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks

TAU = 2.0 * math.pi
R_MIN, G_MAX = 25.0, 1.0 / 7.0


def _heading(az):
    return math.pi / 2.0 - math.radians(az)


def _turn(a, b, side):
    return (b - a) % TAU if side == "L" else (a - b) % TAU


def _centre(p, psi, side, r):
    off = r * np.array([-math.sin(psi), math.cos(psi)])
    return np.asarray(p, dtype=float) + (off if side == "L" else -off)


def _oracle_planar(start, end, r):
    """Shortest Dubins length from turning circles: tangent lines (CSC) and a third circle (CCC)."""
    p0, p1 = np.array(start[:2], dtype=float), np.array(end[:2], dtype=float)
    h0, h1 = _heading(start[2]), _heading(end[2])
    best = math.inf
    for a in "LR":
        for b in "LR":
            c0, c1 = _centre(p0, h0, a, r), _centre(p1, h1, b, r)
            v = c1 - c0
            dist = float(np.hypot(*v))
            if a == b:
                hu, straight = (h0, 0.0) if dist == 0.0 else (math.atan2(v[1], v[0]), dist)
            else:
                if dist < 2.0 * r:
                    continue
                straight = math.sqrt(dist * dist - 4.0 * r * r)
                k = math.atan2(2.0 * r, straight)
                hu = math.atan2(v[1], v[0]) + (k if a == "L" else -k)
            best = min(best, r * (_turn(h0, hu, a) + _turn(hu, h1, b)) + straight)
    for a, mid in (("L", "R"), ("R", "L")):
        c0, c1 = _centre(p0, h0, a, r), _centre(p1, h1, a, r)
        v = c1 - c0
        dist = float(np.hypot(*v))
        if dist > 4.0 * r or dist == 0.0:
            continue
        h = math.sqrt(4.0 * r * r - (dist / 2.0) ** 2)
        u = v / dist
        n = np.array([-u[1], u[0]])
        for sg in (1.0, -1.0):
            c2 = c0 + v / 2.0 + sg * h * n
            m1, m2 = (c0 + c2) / 2.0, (c2 + c1) / 2.0

            def tangent_heading(pt, c, side):
                o = (pt - c) / r
                return math.atan2(o[0], -o[1]) if side == "L" else math.atan2(-o[0], o[1])

            hm1, hm2 = tangent_heading(m1, c0, a), tangent_heading(m2, c1, a)
            best = min(best, r * (_turn(h0, hm1, a) + _turn(hm1, hm2, mid) + _turn(hm2, h1, a)))
    return best


def _integrate(start, pieces):
    """End (x, y, z, psi) of arcs and straights from start (x, y, z, azimuth_deg)."""
    x, y, z = start[:3]
    psi = _heading(start[3])
    for turn, s, r, g in pieces:
        if turn == "S":
            x, y = x + s * math.cos(psi), y + s * math.sin(psi)
        elif turn == "L":
            cx, cy = x - r * math.sin(psi), y + r * math.cos(psi)
            psi += s / r
            x, y = cx + r * math.sin(psi), cy - r * math.cos(psi)
        else:
            cx, cy = x + r * math.sin(psi), y - r * math.cos(psi)
            psi -= s / r
            x, y = cx - r * math.sin(psi), cy + r * math.cos(psi)
        z += g * s
    return x, y, z, psi


def _angle_gap(a, b):
    d = (a - b) % TAU
    return min(d, TAU - d)


def _check_limits(pieces, r, g, width):
    for turn, s, radius, grad in pieces:
        assert s >= 0.0
        if turn == "S" or s == 0.0:
            assert abs(grad) <= g + 1e-7
        else:
            assert 1.0 / radius <= 1.0 / r + 1e-9
            assert abs(grad) * radius / (radius - width / 2.0) <= g + 1e-7


def test_planar_and_graded_dubins_400_seeded_poses():
    r = R_MIN
    for end, length in (
        ((0.0, 80.0, 0.0), 80.0),
        ((r, r, 90.0), math.pi * r / 2.0),
        ((2.0 * r, 0.0, 180.0), math.pi * r),
    ):
        p = mp.dubins_path_2d((0.0, 0.0, 0.0), end, min_radius_m=r)
        assert p.planar_length_m == pytest.approx(length, abs=1e-9)
        assert _oracle_planar((0.0, 0.0, 0.0), end, r) == pytest.approx(length, abs=1e-9)

    rng = np.random.default_rng(202606)
    cases = collections.Counter()
    for width in (0.0, 5.5):
        for _ in range(400 if width == 0.0 else 100):
            start = (rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-20, 20), rng.uniform(0, 360))
            end = (rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(-60, 60), rng.uniform(0, 360))
            path = mp.dubins_path_3d(start, end, min_radius_m=r, max_gradient=G_MAX, tunnel_width_m=width)
            pieces = path.segments
            x, y, z, psi = _integrate(start, pieces)
            assert abs(x - end[0]) < 1e-7 and abs(y - end[1]) < 1e-7 and abs(z - end[2]) < 1e-7
            assert _angle_gap(psi, _heading(end[3])) < 1e-7
            np.testing.assert_allclose(path.points[0], start[:3], atol=1e-9)
            np.testing.assert_allclose(path.points[-1], end[:3], atol=1e-7)
            _check_limits(pieces, r, G_MAX, width)
            assert path.max_inside_gradient <= G_MAX + 1e-7

            planar = _oracle_planar((start[0], start[1], start[3]), (end[0], end[1], end[3]), r)
            assert path.shortest_planar_length_m == pytest.approx(planar, rel=1e-10, abs=1e-9)
            plan = sum(p[1] for p in pieces)
            assert plan == pytest.approx(path.planar_length_m, rel=1e-12)
            theta = sum(p[1] / p[2] for p in pieces if p[0] != "S")
            dz = abs(end[2] - start[2])
            if width == 0.0:
                cases[path.altitude_case] += 1
            if path.altitude_case == "fallback_loop":
                continue
            l_star = dz / G_MAX + width / 2.0 * theta
            if path.altitude_case == "low":
                assert plan == pytest.approx(planar, rel=1e-10, abs=1e-9)
                assert planar >= l_star - 1e-9
            else:
                assert plan == pytest.approx(l_star, abs=1e-6)
            if width == 0.0:
                assert abs(plan - max(planar, dz / G_MAX)) < 1e-6
    assert cases["fallback_loop"] <= 20
    assert all(cases[c] > 0 for c in ("low", "medium", "high"))


def _guarded_atan_length(alpha, beta, d, r):
    """Shortest length when every word's angle uses atan(y / x) and x <= 0 drops the word."""
    sa, ca, sb, cb = math.sin(alpha), math.cos(alpha), math.sin(beta), math.cos(beta)
    cab = math.cos(alpha - beta)

    def angle(y, x):
        return math.atan(y / x) if x > 0 else None

    out = []
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    th = angle(cb - ca, d + sa - sb)
    if p2 >= 0 and th is not None:
        out.append(((th - alpha) % TAU, math.sqrt(p2), (beta - th) % TAU))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    th = angle(ca - cb, d - sa + sb)
    if p2 >= 0 and th is not None:
        out.append(((alpha - th) % TAU, math.sqrt(p2), (th - beta) % TAU))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        th1 = angle(-ca - cb, d + sa + sb)
        th2 = angle(-2.0, p)
        if th1 is not None and th2 is not None:
            th = th1 - th2
            out.append(((th - alpha) % TAU, p, (th - beta) % TAU))
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        th1 = angle(ca + cb, d - sa - sb)
        th2 = angle(2.0, p)
        if th1 is not None and th2 is not None:
            th = th1 - th2
            out.append(((alpha - th) % TAU, p, (beta - th) % TAU))
    c = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    th = angle(ca - cb, d - sa + sb)
    if abs(c) <= 1 and th is not None:
        p = (TAU - math.acos(c)) % TAU
        t = (alpha - th + p / 2) % TAU
        out.append((t, p, (alpha - beta - t + p) % TAU))
    c = (6 - d * d + 2 * cab - 2 * d * (sa - sb)) / 8
    th = angle(cb - ca, d + sa - sb)
    if abs(c) <= 1 and th is not None:
        p = (TAU - math.acos(c)) % TAU
        t = (-alpha + th + p / 2) % TAU
        out.append((t, p, (beta - alpha - t + p) % TAU))
    return min((r * sum(w) for w in out), default=math.inf)


def test_dubins_atan2_beats_guarded_atan():
    # One turning radius apart (d = 1), where the atan denominators change sign most often.
    r, chord = R_MIN, R_MIN
    grid = np.arange(74) * (360.0 / 74)
    shorter = 0
    for az0 in grid:
        for az1 in grid:
            path = mp.dubins_path_2d((0.0, 0.0, az0), (chord, 0.0, az1), min_radius_m=r)
            alpha, beta = _heading(az0) % TAU, _heading(az1) % TAU
            guarded = _guarded_atan_length(alpha, beta, chord / r, r)
            assert path.planar_length_m <= guarded + 1e-9
            assert path.planar_length_m == pytest.approx(
                _oracle_planar((0.0, 0.0, az0), (chord, 0.0, az1), r), rel=1e-10, abs=1e-9
            )
            shorter += path.planar_length_m < guarded - 1e-9
    assert shorter >= 90


# Development model: blocks of 1 m (x, across), DU m (y, strike), 5 m (z); 4 levels of 20 m.
DU, LEVEL, NU, NV, NW = 2.0, 20.0, 30, 4, 14
SKINS = (0.5, 0.5, 0.0, 0.0)


def _dev_model(seed=0):
    nz = NV * int(LEVEL / 5.0)
    count = (NW, NU, nz)
    rng = np.random.default_rng(seed)
    n = NW * NU * nz
    cols = {
        "density": rng.uniform(2.6, 2.9, n),
        "au": rng.uniform(0.0, 6.0, n),
        "domain": (np.arange(n) % 2).astype(np.int32),
    }
    return Blocks(count, size=(1.0, DU, 5.0), columns=cols), cols


def _dev_framework(model):
    return mp.StopeFramework.planar(
        model,
        origin=(0.0, 0.0, 0.0),
        strike_deg=0.0,
        dip_deg=90.0,
        section_spacing_m=DU,
        level_interval_m=LEVEL,
        cell_m=1.0,
        u_count=NU,
        v_count=NV,
        w_count=NW,
    )


def _cand(cid, level, u0, u1, f, h, value):
    return {
        "id": cid,
        "level": level,
        "u_start_idx": u0,
        "u_end_idx": u1,
        "walls": [[float(f), float(h)]] * (u1 - u0),
        "true_widths": [float(h - f)] * (u1 - u0),
        "designed_tonnes": 1.0,
        "skin_tonnes": 0.0,
        "diluted_tonnes": 1.0,
        "designed_metal": 1.0,
        "skin_metal": 0.0,
        "diluted_metal": 1.0,
        "diluted_grade": 1.0,
        "value": float(value),
        "lattice_bound_loss": 0.0,
        "reject_reasons": [],
    }


def _econ():
    return mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
            mp.Destination(
                "mill", grade_attr="au", price=60.0, mining_cost_per_t=30.0, processing_cost_per_t=30.0
            ),
        ]
    )


def _stope_rules():
    return mp.StopeRules(
        length_m=(2.0, 60.0), true_width_m=(1.0, 12.0), skins_m=SKINS, cutoff_grade=0.0, grade_attr="au"
    )


def _boxes(c):
    """Disjoint (part, lo, hi) world boxes of a candidate: x = w, y = u, z = v."""
    fw_s, hw_s, _, _ = SKINS
    vf, vr = c.level * LEVEL, (c.level + 1) * LEVEL
    out = []
    for s, (f, h) in enumerate(np.asarray(c.walls)):
        y0, y1 = (c.u_start_idx + s) * DU, (c.u_start_idx + s + 1) * DU
        out.append(("core", (f, y0, vf), (h, y1, vr)))
        out.append(("skin", (f - fw_s, y0, vf), (f, y1, vr)))
        out.append(("skin", (h, y0, vf), (h + hw_s, y1, vr)))
    return out


def _clearance(points, stopes):
    """Closed-form distance from each point to the nearest stope box."""
    lo = np.array([b[1] for c in stopes for b in _boxes(c)])
    hi = np.array([b[2] for c in stopes for b in _boxes(c)])
    gap = np.maximum(np.maximum(lo[None] - points[:, None], points[:, None] - hi[None]), 0.0)
    return np.sqrt((gap**2).sum(-1)).min(1)


def _dev_rules(**kw):
    args = {
        "portal_pose": (-160.0, 30.0, 120.0, 90.0),
        "stope_standoff_m": 20.0,
        "footwall_drive_offset_m": 10.0,
        "sample_step_m": 1.0,
    }
    args.update(kw)
    return mp.DevelopmentRules(**args)


def _setup(cands):
    model, cols = _dev_model()
    fw = _dev_framework(model)
    rules = _stope_rules()
    pool = mp.StopeCandidatePool.from_json(json.dumps({"candidates": cands}))
    graph = mp.build_pillar_conflicts(
        fw, rules, pool, mp.PillarRules(mode="fill", rib_pillar_m=2.0, sill_pillar_m=0.0)
    )
    return model, cols, fw, rules, pool, graph


def test_development_standoff_and_precedence_dag():
    cands = [
        _cand(0, 0, 2, 9, 4, 8, 4e6),
        _cand(1, 0, 14, 22, 5, 9, 4e6),
        _cand(2, 1, 4, 12, 3, 7, 4e6),
        _cand(3, 2, 6, 15, 4, 9, 4e6),
        _cand(4, 2, 18, 26, 6, 10, 4e6),
        _cand(5, 3, 8, 20, 5, 8, 4e6),
    ]
    model, _, fw, rules, pool, graph = _setup(cands)
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
    assert sorted(sel.selected_ids.tolist()) == list(range(6))
    dev = _dev_rules()
    layout = mp.design_underground_development(fw, sel, dev)
    seg = layout.segments
    kind, level = seg["kind"], seg["level"]
    stopes = sel.selected

    # Standoff, against the closed-form box distance at every exported centreline vertex.
    lines = layout.to_polylines()
    assert len(lines) == layout.n_segments
    oracle = np.array([_clearance(lines.part(i), stopes).min() for i in range(len(lines))])
    np.testing.assert_allclose(seg["min_stope_clearance_m"], oracle, rtol=1e-12, atol=1e-9)
    assert layout.min_stope_clearance_m == pytest.approx(oracle[kind != 2].min(), abs=1e-9)
    assert layout.min_stope_clearance_m >= dev.stope_standoff_m - 1e-6

    # Every heading lands where the next starts, within the curvature and grade limits.
    ends = {}
    for i in range(layout.n_segments):
        start, pieces = layout.segment_geometry(i)
        x, y, z, _ = _integrate(start, pieces)
        np.testing.assert_allclose((x, y, z), (seg["end_x"][i], seg["end_y"][i], seg["end_z"][i]), atol=1e-7)
        _check_limits(pieces, dev.min_radius_m, dev.max_gradient, seg["width_m"][i])
        ends[int(seg["to_node"][i])] = (x, y, z)
    for i in range(layout.n_segments):
        frm = int(seg["from_node"][i])
        start = (seg["start_x"][i], seg["start_y"][i], seg["start_z"][i])
        expect = dev.portal_pose[:3] if frm == 0 else ends[frm]
        np.testing.assert_allclose(start, expect, atol=1e-7)

    # Ore drives: footwall_drive_offset_m beyond the level's most footwall-ward stope point
    # (smallest x), along strike past every stope of the level.
    for lv in range(NV):
        boxes = [b for c in stopes if c.level == lv for b in _boxes(c)]
        x_fw = min(b[1][0] for b in boxes)
        y_lo, y_hi = min(b[1][1] for b in boxes), max(b[2][1] for b in boxes)
        drives = np.flatnonzero((kind == 2) & (level == lv))
        along = [i for i in drives if abs(seg["start_x"][i] - seg["end_x"][i]) < 1e-9]
        for i in along:
            assert seg["start_x"][i] == pytest.approx(x_fw - dev.footwall_drive_offset_m, abs=1e-9)
        ys = [seg["start_y"][i] for i in along] + [seg["end_y"][i] for i in along]
        assert min(ys) == pytest.approx(y_lo, abs=1e-9) and max(ys) == pytest.approx(y_hi, abs=1e-9)

    # The combined network is a DAG (PrecedenceGraph runs Tarjan's check) and every stope
    # needs its ore drive, its level access, and the decline from the portal to its level.
    n_dev = layout.n_segments
    arcs = layout.precedence_arcs
    graph_dag = mp.PrecedenceGraph(n_dev + len(stopes), arcs)
    assert graph_dag.n_arcs == len(arcs)
    preds = collections.defaultdict(set)
    for s_, p_ in arcs.tolist():
        preds[s_].add(p_)
    decline_order = [i for i in range(n_dev) if kind[i] == 0]
    for k, c in enumerate(stopes):
        seen, stack = set(), [n_dev + k]
        while stack:
            for p_ in preds[stack.pop()]:
                if p_ not in seen:
                    seen.add(p_)
                    stack.append(p_)
        mine = c.level
        assert any(kind[i] == 2 and level[i] == mine for i in seen)
        assert any(kind[i] == 1 and level[i] == mine for i in seen)
        reach = decline_order.index(next(i for i in decline_order if level[i] == mine))
        assert set(decline_order[: reach + 1]) <= seen
        # Each drive piece the stope waits for overlaps the stope along strike.
        y0, y1 = c.u_start_idx * DU, c.u_end_idx * DU
        for s_, d_ in layout.dev_to_stope_arcs.tolist():
            if s_ == k and kind[d_] == 2:
                lo_y = min(seg["start_y"][d_], seg["end_y"][d_])
                hi_y = max(seg["start_y"][d_], seg["end_y"][d_])
                assert lo_y < y1 and hi_y > y0
    assert layout.stope_ids.tolist() == sel.selected_ids.tolist()

    # Round trips.
    assert mp.DevelopmentLayout.from_json(layout.to_json()) == layout
    assert pickle.loads(pickle.dumps(layout)) == layout
    assert pickle.loads(pickle.dumps(dev)) == dev and mp.DevelopmentRules.from_json(dev.to_json()) == dev
    p = mp.dubins_path_3d((0, 0, 0, 10), (90, -40, -30, 250))
    assert mp.DubinsPath3D.from_json(p.to_json()) == p and pickle.loads(pickle.dumps(p)) == p
    poly = lines.__minetypes__()
    assert poly["kind"] == "polylines" and poly["part_offsets"][-1] == len(poly["coords"])


def _overlap_fractions(c, count, size):
    """Exact diluted block fractions of a candidate by box overlap per axis."""
    nx, ny, nz = count
    edges = [np.arange(n + 1) * s for n, s in zip((nx, ny, nz), size)]
    dil = np.zeros((nz, ny, nx))
    for _, lo, hi in _boxes(c):
        ov = [
            np.clip(np.minimum(e[1:], hi[k]) - np.maximum(e[:-1], lo[k]), 0, None)
            for k, e in enumerate(edges)
        ]
        dil += ov[2][:, None, None] * ov[1][None, :, None] * ov[0][None, None, :]
    return dil.ravel() / (size[0] * size[1] * size[2])


def test_development_and_stope_reserves_mass_metal_balance():
    marginal = 1.2e5
    cands = [
        _cand(0, 0, 10, 14, 4, 8, marginal),
        _cand(1, 1, 4, 12, 3, 7, 4e6),
        _cand(2, 1, 16, 24, 5, 9, 4e6),
        _cand(3, 2, 6, 15, 4, 9, 4e6),
        _cand(4, 3, 8, 20, 5, 8, 5e6),
        _cand(5, 3, 22, 28, 4, 7, 5e6),
    ]
    model, cols, fw, rules, pool, graph = _setup(cands)
    dev = _dev_rules()
    econ = _econ()
    first = mp.select_stopes(fw, rules, pool, graph, econ, model)
    assert 0 in first.selected_ids.tolist()

    sel, layout, passes = mp.optimize_stopes_with_development(
        fw, rules, pool, graph, dev, econ, model, max_iterations=4
    )
    assert len(passes) == 2
    assert 0 in passes[0].selected_ids and 0 not in passes[1].selected_ids
    assert passes[1].level_opening_costs[0] > marginal
    assert passes[1].net_value > passes[0].net_value
    assert sorted(sel.selected_ids.tolist()) == [1, 2, 3, 4, 5]
    assert 0 not in layout.by_level["level"].tolist()
    assert layout.min_stope_clearance_m >= dev.stope_standoff_m - 1e-6

    # Development metres and costs balance between the level and segment tables.
    seg, lv = layout.segments, layout.by_level
    for k, name in ((0, "decline_m"), (1, "access_m"), (2, "ore_drive_m")):
        assert lv[name].sum() == pytest.approx(seg["length_m"][seg["kind"] == k].sum(), abs=1e-9)
    assert lv["total_m"].sum() == pytest.approx(seg["length_m"].sum(), abs=1e-9)
    assert lv["total_cost"].sum() == pytest.approx(seg["cost"].sum(), rel=1e-12)
    costs = layout.level_opening_costs
    for row, level in enumerate(lv["level"].tolist()):
        assert costs[level] == pytest.approx(lv["decline_cost"][row] + lv["access_cost"][row], rel=1e-12)

    # Swept tunnel volume against sum(L A), and the mesh is closed.
    mesh = layout.to_tunnel_mesh()
    expect = float((seg["length_m"] * seg["area_m2"]).sum())
    assert mesh.volume == pytest.approx(expect, rel=1e-3)
    tri = mesh.triangles.astype(np.int64)
    directed = collections.Counter(
        (int(a), int(b)) for t in tri for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
    )
    assert all(n == 1 and directed[(b, a)] == 1 for (a, b), n in directed.items())

    # Stope reserves: level table equals the stope table, and both equal the closed-form
    # block-overlap mass and metal of the selected solids.
    count, size = model.count, model.size
    cell = size[0] * size[1] * size[2]
    phi = sum(_overlap_fractions(c, count, size) for c in sel.selected)
    tonnes = float((phi * cell * cols["density"]).sum())
    metal = float((phi * cell * cols["density"] * cols["au"]).sum())
    for name, total in (("diluted_tonnes", tonnes), ("diluted_metal", metal)):
        assert sel.by_level[name].sum() == pytest.approx(sel.by_stope[name].sum(), rel=1e-12)
        assert sel.by_stope[name].sum() == pytest.approx(total, rel=1e-11)


def test_development_inputs_are_checked():
    with pytest.raises(mp.InvalidInput):
        mp.dubins_path_3d((0, 0, 0, 0), (10, 0, 0, 0), tunnel_width_m=60.0)
    with pytest.raises(mp.InvalidInput):
        mp.dubins_path_3d((0, 0, 0, 0), (10, 0, float("nan"), 0))
    with pytest.raises(mp.InvalidInput):
        mp.dubins_path_3d((0, 0, 0, 0), (10, 0, 0, 0), loop_turn="S")
    with pytest.raises(mp.InvalidInput):
        _dev_rules(stope_standoff_m=-1.0)
    with pytest.raises(mp.InvalidInput):
        _dev_rules(decline_profile_m=(60.0, 5.0))
    model, _, fw, rules, pool, graph = _setup([_cand(0, 1, 4, 12, 3, 7, -1.0)])
    empty = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
    with pytest.raises(mp.InvalidInput):
        mp.design_underground_development(fw, empty, _dev_rules())
    # A portal inside the keep-out zone cannot keep the standoff.
    model, _, fw, rules, pool, graph = _setup([_cand(0, 1, 4, 12, 3, 7, 1.0)])
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
    with pytest.raises(mp.InvalidInput):
        mp.design_underground_development(fw, sel, _dev_rules(portal_pose=(5.0, 16.0, 30.0, 0.0)))


def test_wireframes_reads_the_tunnel_mesh_and_centrelines():
    wf = pytest.importorskip("wireframes")
    model, _, fw, rules, pool, graph = _setup([_cand(0, 1, 4, 12, 3, 7, 1.0), _cand(1, 2, 6, 14, 4, 8, 1.0)])
    sel = mp.select_stopes(fw, rules, pool, graph, _econ(), model)
    layout = mp.design_underground_development(fw, sel, _dev_rules())
    mesh = layout.to_tunnel_mesh()
    w = wf.Mesh.from_minetypes(mesh)
    assert w.is_closed
    assert w.volume == pytest.approx(mesh.volume, rel=1e-9)
    wf.Polylines.from_minetypes(layout.to_polylines())
