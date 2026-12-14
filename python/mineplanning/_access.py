"""Shaft and orepass location over haul and tipping levels, and the NPV-optimal access junction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from mineplanning import _mineplanning as _ext
from mineplanning._protocol import Table
from mineplanning.errors import InvalidInput


class ShaftLocation(NamedTuple):
    """The cheapest shaft and orepass layout (see :func:`locate_shaft_and_orepass`).

    Attributes
    ----------
    haul_level_rl : float
        Shaft haul level ``L1``.
    tipping_levels_rl : tuple of float
        Orepass tipping levels above ``L1``, lowest first: empty without an orepass,
        ``(L3,)`` or ``(L2, L3)``.
    orepass_xy : numpy.ndarray
        Plan position of the orepass, shape ``(2,)``. Without an orepass it is the junction of
        the haul-level drives.
    shaft_xy : numpy.ndarray
        Plan position of the shaft, the foot of the perpendicular from ``orepass_xy`` on the
        standoff line.
    shaft_cost, orepass_cost, decline_haul_cost, drive_cost, total_cost : float
        Cost of the shaft, of the orepass with its fit-out, of hauling ore along the declines
        to the tipping levels, and of the level drives (development plus haulage), and their
        sum.
    tunnels : Table
        One row per straight drive of the star: ``access`` (row of the access point, -1 for
        the orepass-to-shaft drive), ``level_rl``, ``length_m``, ``cost_per_m`` (``d + h t``),
        ``tonnes`` and ``cost``. ``cost`` sums to ``drive_cost``.
    candidates : Table
        One row per evaluated level tuple, in enumeration order: ``haul_level_rl``,
        ``intermediate_rl`` and ``top_rl`` (NaN when absent), ``orepass_tips`` (0, 1 or 2),
        the four costs, ``total_cost``, ``orepass_x``, ``orepass_y``, ``shaft_x``, ``shaft_y``
        and the Weiszfeld ``iterations``.
    """

    haul_level_rl: float
    tipping_levels_rl: tuple[float, ...]
    orepass_xy: np.ndarray
    shaft_xy: np.ndarray
    shaft_cost: float
    orepass_cost: float
    decline_haul_cost: float
    drive_cost: float
    total_cost: float
    tunnels: Table
    candidates: Table


class AccessJunction(NamedTuple):
    """The NPV-optimal junction of one access to two drawpoints (see :func:`npv_access_junction`).

    Attributes
    ----------
    case : str
        ``"portal"``, ``"drawpoint_1"`` or ``"drawpoint_2"`` when a vertex test holds, else
        ``"interior"``.
    junction : numpy.ndarray
        Junction ``s``, shape ``(3,)``, in the plane of the portal and the two drawpoints.
    link_lengths_m : tuple of float
        ``(l0, l1, l2)``: the trunk from the portal and the two branches.
    npv : float
        NPV of development and ore values at the junction, without fixed costs.
    iterations : int
        Fixed-point iterations on the two angles, 0 at a vertex.
    """

    case: str
    junction: np.ndarray
    link_lengths_m: tuple[float, float, float]
    npv: float
    iterations: int


def locate_shaft_and_orepass(
    access_xy: Any,
    access_rl: Any,
    tonnes: Any,
    *,
    standoff_line: tuple[tuple[float, float], tuple[float, float]],
    surface_rl: float,
    shaft_cost_per_m: float,
    orepass_cost_per_m: float,
    drive_cost_per_m: float,
    drive_haul_cost_per_tkm: float,
    decline_up_cost_per_tkm: float,
    decline_down_cost_per_tkm: float,
    decline: Any = None,
    decline_gradient: float | Sequence[float] = 1.0 / 7.0,
    shaft_sump_m: float = 0.0,
    orepass_fixed_cost: float = 0.0,
) -> ShaftLocation:
    """Plan position and levels of a vertical hoisting shaft and an orepass (AASMP ch. 34).

    The function tries every haul level ``L1`` (no orepass), every top tipping level
    ``L3 > L1`` (one tipping level) and every intermediate tipping level ``L1 < L2 < L3`` (two
    tipping levels), over the distinct elevations of ``access_rl``. For each tuple:

    1. Each access point sends its tonnes along its own decline to the cheapest tipping
       level that decline has an access on, at ``decline_up_cost_per_tkm`` going up and
       ``decline_down_cost_per_tkm`` going down, over ``|dz| sqrt(1 + 1/g^2)`` metres of
       decline at gradient ``g``. The lowest level wins a tie. A tuple that leaves a decline
       with ore no tipping access is skipped.
    2. Each decline access on a tipping level joins the orepass ``x`` by a straight drive of
       weight ``w_i = d + h t_i`` per metre, with ``t_i`` the tonnes it tips, and the orepass
       joins the shaft ``p`` on the standoff line ``l`` by a drive of weight
       ``w_6 = d + h sum(t)``. The shaft lies at the foot of the perpendicular from ``x`` on
       ``l``, so the drive cost reduces to the convex function
       ``sum_i w_i |x - p_i| + w_6 dist(x, l)``, which a Weiszfeld iteration minimises.
    3. The tuple costs ``shaft_cost_per_m (surface_rl - L1 + shaft_sump_m)`` for the shaft,
       ``orepass_cost_per_m (L3 - L1) + orepass_fixed_cost`` for an orepass, the decline
       haulage of step 1 and the drives of step 2.

    The cheapest tuple wins (the first in enumeration order on a tie). The objective sums
    undiscounted life-of-mine costs.

    Limits: the drives are straight plan segments with no gradient or curvature limit, the
    standoff zone is one straight line, decline positions and tonnages are fixed inputs, and
    the shaft hoisting cost per metre is left out. Every decline access on a tipping level
    gets a drive, also when it tips no ore (it still costs ``d`` per metre).

    Parameters
    ----------
    access_xy
        Plan position of each decline access point, shape ``(n, 2)``.
    access_rl
        Elevation of each access point. Equal values on two declines mean the same level.
    tonnes
        Life-of-mine ore tonnes mined through each access point, ``>= 0``.
    standoff_line
        Two distinct plan points of the line the shaft must sit on.
    surface_rl
        Collar elevation of the shaft, at or above every level.
    shaft_cost_per_m, orepass_cost_per_m
        Development cost per vertical metre.
    drive_cost_per_m
        Level and haulage drive development cost per metre, ``d``.
    drive_haul_cost_per_tkm
        Haulage cost along the level drives per tonne-kilometre, ``h``.
    decline_up_cost_per_tkm, decline_down_cost_per_tkm
        Haulage cost along the declines per tonne-kilometre, up and down.
    decline
        Decline of each access point, integers from 0; ``None`` puts every point on decline 0.
    decline_gradient
        Gradient (rise over run) of each decline, one value for all or one per decline.
    shaft_sump_m
        Shaft depth below ``L1``.
    orepass_fixed_cost
        Fit-out cost of an orepass.

    Returns
    -------
    ShaftLocation
        The cheapest layout, its drives and every evaluated tuple.

    Raises
    ------
    InvalidInput
        On mismatched shapes, non-finite values, negative tonnes or costs, a gradient that is
        not positive, two access points of one decline on one level, no tonnes, a surface
        below a level, coinciding standoff points, or no feasible tuple.
    SolverError
        When a Weiszfeld iteration does not converge.

    Examples
    --------
    >>> import mineplanning as mp
    >>> loc = mp.locate_shaft_and_orepass(
    ...     [[0.0, 0.0], [90.0, 0.0], [180.0, 0.0]], [0.0, 100.0, 200.0], [1e6, 1e6, 1e6],
    ...     standoff_line=((500.0, -100.0), (500.0, 100.0)), surface_rl=400.0,
    ...     shaft_cost_per_m=50000.0, orepass_cost_per_m=1210.0, drive_cost_per_m=3265.0,
    ...     drive_haul_cost_per_tkm=0.75, decline_up_cost_per_tkm=0.75,
    ...     decline_down_cost_per_tkm=0.85,
    ... )
    >>> loc.haul_level_rl, loc.tipping_levels_rl, len(loc.candidates)
    (200.0, (), 7)
    """
    xy = np.ascontiguousarray(access_xy, dtype=np.float64)
    rl = np.ascontiguousarray(access_rl, dtype=np.float64)
    t = np.ascontiguousarray(tonnes, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise InvalidInput(f"access_xy must have shape (n, 2); got {xy.shape}")
    if rl.ndim != 1 or t.ndim != 1:
        raise InvalidInput("access_rl and tonnes must be one-dimensional")
    if decline is None:
        dec = np.zeros(len(rl), dtype=np.uint32)
    else:
        raw = np.asarray(decline)
        if raw.ndim != 1 or raw.dtype.kind not in "iu" or (raw.size and raw.min() < 0):
            raise InvalidInput("decline must be a 1D array of integers >= 0")
        dec = np.ascontiguousarray(raw, dtype=np.uint32)
    n_declines = int(dec.max()) + 1 if dec.size else 1
    g = np.asarray(decline_gradient, dtype=np.float64)
    if g.ndim > 1 or (g.ndim == 1 and len(g) != n_declines):
        raise InvalidInput(f"decline_gradient must be one value or {n_declines} values")
    grad = np.ascontiguousarray(np.broadcast_to(g, (n_declines,)))
    rates = [
        float(v)
        for v in (
            surface_rl,
            shaft_sump_m,
            shaft_cost_per_m,
            orepass_cost_per_m,
            orepass_fixed_cost,
            drive_cost_per_m,
            drive_haul_cost_per_tkm,
            decline_up_cost_per_tkm,
            decline_down_cost_per_tkm,
        )
    ]
    (a0, a1), (b0, b1) = standoff_line
    line = ((float(a0), float(a1)), (float(b0), float(b1)))
    cols, best, tunnels = _ext._locate_shaft_and_orepass(xy, rl, t, dec, grad, line, rates)
    tips = tuple(float(cols[k][best]) for k in ("intermediate_rl", "top_rl") if not np.isnan(cols[k][best]))
    return ShaftLocation(
        haul_level_rl=float(cols["haul_level_rl"][best]),
        tipping_levels_rl=tips,
        orepass_xy=np.array([cols["orepass_x"][best], cols["orepass_y"][best]]),
        shaft_xy=np.array([cols["shaft_x"][best], cols["shaft_y"][best]]),
        shaft_cost=float(cols["shaft_cost"][best]),
        orepass_cost=float(cols["orepass_cost"][best]),
        decline_haul_cost=float(cols["decline_haul_cost"][best]),
        drive_cost=float(cols["drive_cost"][best]),
        total_cost=float(cols["total_cost"][best]),
        tunnels=Table(tunnels, units={"level_rl": "m", "length_m": "m", "tonnes": "t"}),
        candidates=Table(cols, units={"haul_level_rl": "m", "intermediate_rl": "m", "top_rl": "m"}),
    )


def npv_access_junction(
    portal: Sequence[float],
    drawpoint_1: Sequence[float],
    drawpoint_2: Sequence[float],
    *,
    value_1: float,
    value_2: float,
    cost_per_m: float,
    advance_m_per_year: float,
    discount_rate: float,
) -> AccessJunction:
    """Junction of one access to two drawpoints that maximises NPV (AASMP ch. 35, DJPA).

    A jumbo drives the trunk from ``portal`` to the junction ``s``, then both branches to the
    drawpoints at the same time, each face at ``advance_m_per_year``. Each drawpoint's value
    arrives when its branch breaks through. With ``r = 1 + discount_rate``,
    ``D = advance_m_per_year``, ``C = cost_per_m`` and ``Vc = C D / ln r``, continuous
    discounting gives

        NPV(s) = (V1 + Vc) r^-(l0 + l1)/D + (V2 + Vc) r^-(l0 + l2)/D - Vc (r^-l0/D + 1)

    with ``l0, l1, l2`` the distances from ``s`` to the portal and the two drawpoints (the
    corrected objective of the source; its printed eq. 3 has ``- 1`` in place of ``+ 1``).

    The vertex tests run first, portal, then drawpoint 1, then drawpoint 2. With
    ``A = (V1 ln r / D + C) r^-l1/D`` and ``B = (V2 ln r / D + C) r^-l2/D``, a vertex is the
    optimum when the pull of the two other links, weighted ``(A + B - C, A, B)``, is no
    larger than the weight of its own link: the source's critical-angle test, written with
    forces. Otherwise the function iterates the two discount equations

        cos(theta1) = 1 + C (C - 2A - 2B) / (2 A B)
        cos(theta2) = -1 + C (C - 2A) / (2 B (C - A - B))

    from ``theta1 = theta2 = 2 pi / 3`` until both angles move less than 1e-12 rad. Here
    ``theta1`` is the angle at ``s`` between the two branches and ``theta2`` the angle between
    branch 2 and the trunk. Each step places ``s`` on the two circles that see drawpoint 1 to
    drawpoint 2 under ``theta1`` and drawpoint 2 to the portal under ``theta2``. This
    replaces the source's arcsine form of the geometric equations, which takes the wrong
    branch when the triangle it solves has an obtuse angle.

    Limits: the links are straight segments with no gradient or curvature limit, the model
    handles one junction and two lump-sum values, and the source proves no convergence. The
    source's case-study coordinates do not reproduce its own Tables 1 and 3: with the
    printed points at 10% the optimum is the drawpoint at (800, 800, 0), with an NPV of about
    86.25 M rather than the printed 86.87 M.

    Parameters
    ----------
    portal, drawpoint_1, drawpoint_2
        ``(x, y, z)`` of the breakout point and the two drawpoints, not collinear.
    value_1, value_2
        Undiscounted values realised at the drawpoints, ``>= 0``.
    cost_per_m
        Development cost per metre, ``C > 0``.
    advance_m_per_year
        Advance rate of one face, ``D > 0``.
    discount_rate
        Annual discount rate, ``> 0``.

    Returns
    -------
    AccessJunction
        The case, the junction, the three link lengths, the NPV and the iterations. Fixed
        costs add a constant to the NPV and do not move the junction.

    Raises
    ------
    InvalidInput
        On non-finite points, collinear points, a negative value, or a cost, advance rate or
        discount rate that is not positive.
    SolverError
        When the angles leave the range of the cosine, do not converge in 10,000 iterations,
        or converge to a point outside the triangle or worth less than a vertex.

    Examples
    --------
    >>> import mineplanning as mp
    >>> j = mp.npv_access_junction(
    ...     (0.0, 0.0, 0.0), (900.0, 500.0, 0.0), (1000.0, -300.0, 0.0),
    ...     value_1=60e6, value_2=40e6, cost_per_m=6000.0, advance_m_per_year=1560.0,
    ...     discount_rate=0.10,
    ... )
    >>> j.case
    'interior'
    """
    pts = []
    for name, p in (("portal", portal), ("drawpoint_1", drawpoint_1), ("drawpoint_2", drawpoint_2)):
        arr = np.asarray(p, dtype=np.float64)
        if arr.shape != (3,):
            raise InvalidInput(f"{name} must be (x, y, z); got shape {arr.shape}")
        pts.append(tuple(float(v) for v in arr))
    case, junction, lengths, npv, iterations = _ext._npv_access_junction(
        *pts,
        (float(value_1), float(value_2)),
        float(cost_per_m),
        float(advance_m_per_year),
        float(discount_rate),
    )
    return AccessJunction(case, junction, lengths, npv, iterations)
