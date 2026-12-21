"""Block-model input from the __minetypes__ protocol or NumPy arrays, and table output."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NamedTuple

import numpy as np

from mineplanning import _mineplanning as _ext
from mineplanning.errors import InvalidInput

PROTOCOL = 1
# Density units that give tonnes from cubic metres without a factor.
_TONNES_PER_M3 = {None, "t/m3", "t/m^3", "t/m³", "g/cm3", "g/cm^3", "g/cm³", "g/cc"}


class Model(NamedTuple):
    grid: tuple[Any, ...]
    n: int
    shape: tuple[int, int, int] | None
    columns: Mapping[str, Any]
    units: Mapping[str, Any]
    length_unit: str | None
    # Sub-blocked layout: parent cell and (N, 3) low and high corners in fractions of it.
    sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _triple(d: Mapping[str, Any], key: str, default: Any = None) -> np.ndarray:
    if key not in d or d[key] is None:
        if default is None:
            raise InvalidInput(f"the block model has no {key!r}")
        return np.asarray(default, dtype=np.float64)
    value = np.asarray(d[key])
    if value.shape != (3,) or value.dtype.kind not in "iuf":
        raise InvalidInput(f"{key!r} must be 3 numbers; got {d[key]!r}")
    return value


def _subblocks(d: Mapping[str, Any], count: tuple[int, int, int]) -> tuple[np.ndarray, ...]:
    """Parent cells and low and high corners, in fractions of the cell, of sub-blocks."""
    for key in ("parent", "offset", "scale"):
        if d.get(key) is None:
            raise InvalidInput(f"a sub-blocked block model needs {key!r}")
    parent = np.asarray(d["parent"])
    if parent.ndim != 1 or parent.dtype.kind not in "iu" or (parent.size and parent.min() < 0):
        raise InvalidInput("sub-block 'parent' must be a 1D array of non-negative integers")
    if parent.size and parent.max() >= count[0] * count[1] * count[2]:
        raise InvalidInput("sub-block 'parent' names a cell outside the parent grid")
    if np.any(np.diff(parent.astype(np.int64)) < 0):
        raise InvalidInput("sub-block 'parent' must be sorted non-decreasing")
    offset, scale = (np.asarray(d[key]) for key in ("offset", "scale"))
    for key, arr in (("offset", offset), ("scale", scale)):
        if arr.shape != (len(parent), 3) or arr.dtype.kind not in "iuf" or not np.all(np.isfinite(arr)):
            raise InvalidInput(f"sub-block {key!r} must be finite numbers of shape ({len(parent)}, 3)")
    offset, scale = offset.astype(np.float64), scale.astype(np.float64)
    if np.any((offset <= 0) | (offset >= 1)) or np.any((scale <= 0) | (scale > 1)):
        raise InvalidInput("sub-block 'offset' must lie in (0, 1) and 'scale' in (0, 1]")
    lo, hi = offset - 0.5 * scale, offset + 0.5 * scale
    # float32 offsets and scales put a corner on the cell face to within about 1e-7.
    if np.any(lo < -1e-6) or np.any(hi > 1 + 1e-6):
        raise InvalidInput("sub-block 'offset' and 'scale' put a sub-block outside its parent cell")
    return (
        np.ascontiguousarray(parent, dtype=np.uint64),
        np.ascontiguousarray(np.clip(lo, 0.0, 1.0)),
        np.ascontiguousarray(np.clip(hi, 0.0, 1.0)),
    )


def read_model(model: Any, *, subblocked: bool = False) -> Model:
    """Geometry and columns of a protocol block model or grid, or of a mapping of arrays.

    Only callers that read sub-blocks (stope reserves and pit-design reconciliation) pass
    ``subblocked=True``; everywhere else a sub-blocked model raises ``InvalidInput``.
    """
    if hasattr(type(model), "__minetypes__"):
        d = model.__minetypes__()
        if not isinstance(d, Mapping):
            raise InvalidInput("__minetypes__() must return a dict")
        version = d.get("protocol")
        if version != PROTOCOL:
            raise InvalidInput(
                f"__minetypes__ protocol {version!r} is not supported; mineplanning reads version {PROTOCOL}"
            )
        kind = d.get("kind")
        if kind == "grid":
            layout = "regular"
        elif kind == "block_model":
            layout = d.get("layout")
        else:
            raise InvalidInput(f"kind {kind!r} is not a block model; pass kind 'block_model' or 'grid'")
    elif isinstance(model, Mapping):
        d = model
        layout = d.get("layout", "masked" if d.get("index") is not None else "regular")
    else:
        raise InvalidInput(
            f"{type(model).__name__} is not a block model: pass an object with __minetypes__ "
            "or a mapping with origin, size, and count"
        )
    if layout == "subblocked" and not subblocked:
        raise InvalidInput(
            "this function reads regular and masked block models; regularise a sub-blocked model "
            "first (select_stopes and DesignedPit.reconcile read sub-blocks)"
        )
    if layout not in ("regular", "masked", "subblocked"):
        raise InvalidInput(f"block model layout {layout!r} is not 'regular', 'masked' or 'subblocked'")

    origin = _triple(d, "origin").astype(np.float64)
    size = _triple(d, "size").astype(np.float64)
    rotation = _triple(d, "rotation", (0.0, 0.0, 0.0)).astype(np.float64)
    count = _triple(d, "count")
    if count.dtype.kind == "f" and not np.all(np.isfinite(count) & (count == np.round(count))):
        raise InvalidInput(f"count must be whole numbers; got {d['count']!r}")
    if np.any(count < 1) or np.any(count > np.iinfo(np.uint32).max):
        raise InvalidInput(f"count must be in [1, 2**32); got {d['count']!r}")
    count_t = tuple(int(c) for c in count)
    nx, ny, nz = count_t

    index = sub = None
    if layout == "subblocked":
        sub = _subblocks(d, count_t)
        n, shape = len(sub[0]), None
    elif layout == "masked":
        raw = d.get("index")
        if raw is None:
            raise InvalidInput("a masked block model needs 'index'")
        raw = np.asarray(raw)
        if raw.ndim != 1 or raw.dtype.kind not in "iu" or (raw.size and raw.min() < 0):
            raise InvalidInput("masked 'index' must be a 1D array of non-negative integers")
        index = np.ascontiguousarray(raw, dtype=np.uint64)
        n, shape = len(index), None
    else:
        n, shape = nx * ny * nz, (nz, ny, nx)

    grid = (tuple(origin.tolist()), tuple(size.tolist()), count_t, tuple(rotation.tolist()), index)
    return Model(grid, n, shape, d.get("columns") or {}, d.get("units") or {}, d.get("length_unit"), sub)


def column(m: Model, value: Any, what: str) -> np.ndarray:
    """A named column of `m`, or an array, as a 1D array of length N."""
    if isinstance(value, str):
        if value not in m.columns:
            names = ", ".join(map(repr, m.columns)) or "none"
            raise InvalidInput(f"{what} column {value!r} is not on the block model (columns: {names})")
        value = m.columns[value]
    arr = np.asarray(value)
    if m.shape is not None and arr.shape == m.shape:
        arr = arr.reshape(-1)
    if arr.shape != (m.n,):
        want = f"({m.n},)" if m.shape is None else f"({m.n},) or {m.shape}"
        raise InvalidInput(f"{what} has shape {arr.shape}; the block model needs {want}")
    return arr


def floats(arr: np.ndarray, what: str) -> np.ndarray:
    if arr.dtype.kind not in "iuf":
        raise InvalidInput(f"{what} must be numeric; got dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def codes(arr: np.ndarray, what: str) -> np.ndarray:
    """Integer domain codes. Float columns must hold whole numbers; NaN becomes -1."""
    if arr.dtype.kind == "f":
        missing = np.isnan(arr)
        if not np.all(missing | (arr == np.round(arr))):
            raise InvalidInput(f"{what} must hold whole-number codes")
        arr = np.where(missing, -1, arr)
    elif arr.dtype.kind not in "iu":
        raise InvalidInput(f"{what} must hold integer codes; got dtype {arr.dtype}")
    if arr.size and (arr.min() < -1 or arr.max() > np.iinfo(np.int32).max):
        raise InvalidInput(f"{what} codes must be in [-1, 2**31)")
    return np.ascontiguousarray(arr, dtype=np.int32)


def evaluate_economics(
    model: Any,
    econ: _ext.EconomicModel,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    *,
    revenue_factor: float | None = None,
    probabilities: Any = None,
) -> _ext.BlockValuation:
    """Route every block to its best destination and value it.

    With realisations (any density or grade array of shape ``(N, S)``), each block is
    routed to its best destination in every realisation and valued at the expectation
    ``w_i = sum_s p_s max_d f_d(a_is)``. Where destination switching occurs this is
    larger than the value at the mean grade, because the destination is chosen after the
    grade is known.

    Parameters
    ----------
    model
        A ``__minetypes__`` object of kind ``block_model`` (regular or masked) or
        ``grid``, or a mapping with ``origin``, ``size``, ``count`` and optional
        ``rotation``, ``index``, and ``columns``. Lengths are metres.
    econ
        The destinations.
    density
        Column name or array in t/m3, shape ``(N,)`` or ``(N, S)`` with one column
        per realisation. Zero or NaN marks air, which gets value 0 and destination
        index -1.
    grades
        Arrays keyed by each destination's ``grade_attr``, ``revenue_per_t_attr`` and
        ``cost_per_t_attr``, shape ``(N,)`` or ``(N, S)``. A missing key reads the column of
        that name from ``model``. An ``(N,)`` array holds in every realisation. Grades and
        revenues must be >= 0 on rock blocks; costs may be negative.
    revenue_factor
        Multiplies revenue. None uses ``econ.revenue_factor``.
    probabilities
        Probability of each of the ``S`` realisations, non-negative and summing to 1.
        None weighs them equally. Needs at least one ``(N, S)`` array.

    Returns
    -------
    BlockValuation
        Value, destination index, tonnes, ore tonnes, and contained and
        recovered metal per block, in block order. Over realisations, value, tonnes and
        metal are expectations and the destination index is the most probable
        destination.

    Raises
    ------
    InvalidInput
        On a shape mismatch, realisation arrays with different ``S``, or
        probabilities that are negative, do not sum to 1, or come without realisations.

    Examples
    --------
    >>> val = mp.evaluate_economics(model, econ, grades={"cu": cu_sims})  # doctest: +SKIP
    >>> val.value  # doctest: +SKIP
    """
    m = read_model(model)
    if m.length_unit not in (None, "m"):
        raise InvalidInput(
            f"evaluate_economics needs lengths in metres; the model's length_unit is {m.length_unit!r}"
        )
    rho, cols, n_s, probs = _economics_arrays(m, econ, density, grades, probabilities)
    return _ext._evaluate_economics(m.grid, econ, rho, cols, revenue_factor, n_s, probs)


def _attributes(econ: _ext.EconomicModel) -> set[str]:
    """Block attributes the destinations read: grades, and revenue and cost per tonne."""
    read = ((d.grade_attr, d.revenue_per_t_attr, d.cost_per_t_attr) for d in econ.destinations)
    return {name for names in read for name in names if name is not None}


def _scenario_column(m: Model, value: Any, what: str) -> np.ndarray:
    """A column or array as (N,) or block-major (N, S) floats."""
    if not isinstance(value, str) and np.ndim(value) == 2:
        arr = np.asarray(value)
        if arr.shape[0] != m.n:
            raise InvalidInput(f"{what} has shape {arr.shape}; realisations need shape ({m.n}, S)")
        return floats(arr, what)
    return floats(column(m, value, what), what)


def _economics_arrays(
    m: Model,
    econ: _ext.EconomicModel,
    density: Any,
    grades: Mapping[str, Any] | None,
    probabilities: Any,
) -> tuple[np.ndarray, dict[str, np.ndarray], int | None, np.ndarray | None]:
    """Flat density and grade arrays, the realisation count (None without realisations) and
    the probabilities."""
    if isinstance(density, str) and m.units.get(density) not in _TONNES_PER_M3:
        raise InvalidInput(f"density column {density!r} is in {m.units[density]!r}; pass t/m3")
    rho = _scenario_column(m, density, "density")
    given = dict(grades or {})
    needed = _attributes(econ)
    cols = {name: _scenario_column(m, given.get(name, name), f"grade {name!r}") for name in needed}
    counts = {a.shape[1] for a in (rho, *cols.values()) if a.ndim == 2}
    if len(counts) > 1:
        raise InvalidInput(f"realisation arrays have different realisation counts {sorted(counts)}")
    if not counts:
        if probabilities is not None:
            raise InvalidInput("probabilities need density or grade realisations of shape (N, S)")
        return rho, cols, None, None
    (n_s,) = counts
    probs = None
    if probabilities is not None:
        probs = floats(np.asarray(probabilities), "probabilities")
        if probs.shape != (n_s,):
            raise InvalidInput(f"probabilities has shape {probs.shape}; the realisations need ({n_s},)")
    flat = {name: np.ascontiguousarray(a).reshape(-1) for name, a in cols.items()}
    return np.ascontiguousarray(rho).reshape(-1), flat, n_s, probs


def _model_economics_inputs(
    model: Any,
    econ: _ext.EconomicModel,
    density: Any,
    grades: Mapping[str, Any] | None,
    caller: str,
) -> tuple[tuple[Any, ...], np.ndarray, dict[str, np.ndarray]]:
    return _economics_inputs(read_model(model), econ, density, grades, caller)


def _economics_inputs(
    m: Model,
    econ: _ext.EconomicModel,
    density: Any,
    grades: Mapping[str, Any] | None,
    caller: str,
) -> tuple[tuple[Any, ...], np.ndarray, dict[str, np.ndarray]]:
    if m.length_unit not in (None, "m"):
        raise InvalidInput(f"{caller} needs lengths in metres; the model's length_unit is {m.length_unit!r}")
    if isinstance(density, str) and m.units.get(density) not in _TONNES_PER_M3:
        raise InvalidInput(f"density column {density!r} is in {m.units[density]!r}; pass t/m3")
    rho = floats(column(m, density, "density"), "density")
    given = dict(grades or {})
    needed = _attributes(econ)
    cols = {
        name: floats(column(m, given.get(name, name), f"grade {name!r}"), f"grade {name!r}")
        for name in needed
    }
    return m.grid, rho, cols


def _model_scenario_inputs(
    model: Any,
    econ: _ext.EconomicModel,
    density: Any,
    grades: Mapping[str, Any] | None,
    probabilities: Any,
    caller: str,
) -> tuple[tuple[Any, ...], np.ndarray, dict[str, np.ndarray], int | None, np.ndarray | None]:
    m = read_model(model)
    if m.length_unit not in (None, "m"):
        raise InvalidInput(f"{caller} needs lengths in metres; the model's length_unit is {m.length_unit!r}")
    return (m.grid, *_economics_arrays(m, econ, density, grades, probabilities))


def pseudoflow_max_closure(
    graph: _ext.PrecedenceGraph,
    weights: Any,
    *,
    rule: str = "race",
) -> tuple[np.ndarray, float, _ext.SolveRecord]:
    """Solve the maximum-weight closure problem on ``graph`` with Hochbaum's pseudoflow algorithm.

    Parameters
    ----------
    graph
        Acyclic precedence graph where arc ``(i, j)`` requires predecessor ``j``
        to be included whenever node ``i`` is included.
    weights
        1D numeric array of node weights of length ``graph.n_nodes``.
    rule
        Active-root selection rule: ``"race"``, ``"highest_label"``, or
        ``"lowest_label"``.

    Returns
    -------
    tuple[numpy.ndarray, float, SolveRecord]
        Boolean minimal maximum-closure mask, total closure weight, and solver
        telemetry record.
    """
    arr = np.asarray(weights)
    if arr.ndim != 1:
        raise InvalidInput(f"weights must be a 1D array; got shape {arr.shape}")
    w = floats(arr, "weights")
    return _ext._pseudoflow_max_closure(graph, w, rule=rule)


def solve_ultimate_pit(
    model: Any,
    graph: _ext.PrecedenceGraph,
    econ: _ext.EconomicModel,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    *,
    revenue_factor: float = 1.0,
    rule: str = "race",
    probabilities: Any = None,
) -> _ext.PitResult:
    """Value every block at ``revenue_factor`` and solve the ultimate pit closure.

    With realisations (``(N, S)`` density or grade arrays), the block weights are the
    expected values of :func:`evaluate_economics`, so the pit is the expected-value pit
    with the destination chosen per realisation.

    Parameters
    ----------
    model
        A ``__minetypes__`` object of kind ``block_model`` (regular or masked) or
        ``grid``, or a mapping with ``origin``, ``size``, ``count`` and optional
        ``rotation``, ``index``, and ``columns``. Lengths are metres.
    graph
        Precedence graph over the blocks of ``model``.
    econ
        Economic model with waste and process destinations.
    density
        Column name or array in t/m3, shape ``(N,)`` or ``(N, S)``. Zero or NaN marks air.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``, shape
        ``(N,)`` or ``(N, S)``. A missing key reads the column of that name from
        ``model``.
    revenue_factor
        Positive factor multiplying process destination revenues.
    rule
        Active-root selection rule: ``"race"``, ``"highest_label"``, or
        ``"lowest_label"``.
    probabilities
        As in :func:`evaluate_economics`.

    Returns
    -------
    PitResult
        Closure mask, rock/ore/waste tonnages, stripping ratio, total value,
        per-block destination index, and solver record. Over realisations, tonnages
        and value are expectations.
    """
    grid, rho, cols, n_s, probs = _model_scenario_inputs(
        model, econ, density, grades, probabilities, "solve_ultimate_pit"
    )
    return _ext._solve_ultimate_pit(
        grid,
        graph,
        econ,
        rho,
        cols,
        revenue_factor=float(revenue_factor),
        rule=rule,
        n_scenarios=n_s,
        probabilities=probs,
    )


def solve_nested_shells(
    model: Any,
    graph: _ext.PrecedenceGraph,
    econ: _ext.EconomicModel,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    *,
    revenue_factors: Any = None,
    warm_start: bool = True,
    rule: str = "race",
    probabilities: Any = None,
) -> _ext.NestedShellsResult:
    """Solve nested pit shells across an increasing or decreasing sequence of revenue factors.

    With realisations (``(N, S)`` density or grade arrays), every shell uses the
    expected-value weights of :func:`evaluate_economics`. Each weight is a weighted sum of
    per-realisation best-destination values, which do not decrease with the revenue
    factor, so the shells stay nested.

    Parameters
    ----------
    model
        As in :func:`solve_ultimate_pit`.
    graph
        Precedence graph over the blocks of ``model``.
    econ
        Economic model with waste and process destinations.
    density
        Column name or array in t/m3, shape ``(N,)`` or ``(N, S)``. Zero or NaN marks air.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``, shape
        ``(N,)`` or ``(N, S)``.
    revenue_factors
        1D sequence or array of strictly increasing or strictly decreasing
        positive revenue factors. None uses 49 factors from 0.30 to 1.50 in
        steps of 0.025.
    warm_start
        Transfer the normalized pseudoflow forest, arc flows, and distance
        labels from each revenue factor to the next.
    rule
        Active-root selection rule: ``"race"``, ``"highest_label"``, or
        ``"lowest_label"``.
    probabilities
        As in :func:`evaluate_economics`.

    Returns
    -------
    NestedShellsResult
        Revenue factors, tuple of ``PitResult`` shells, and ``shell_of_block``
        index array (``0..m-1``, or ``-1`` if unmined).
    """
    grid, rho, cols, n_s, probs = _model_scenario_inputs(
        model, econ, density, grades, probabilities, "solve_nested_shells"
    )
    rfs = None
    if revenue_factors is not None:
        arr = np.asarray(revenue_factors)
        if arr.ndim != 1:
            raise InvalidInput(f"revenue_factors must be 1D; got shape {arr.shape}")
        rfs = floats(arr, "revenue_factors")
    return _ext._solve_nested_shells(
        grid,
        graph,
        econ,
        rho,
        cols,
        revenue_factors=rfs,
        warm_start=bool(warm_start),
        rule=rule,
        n_scenarios=n_s,
        probabilities=probs,
    )


def solve_realisation_pits(
    model: Any,
    graph: _ext.PrecedenceGraph,
    econ: _ext.EconomicModel,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    *,
    revenue_factor: float = 1.0,
    rule: str = "race",
    probabilities: Any = None,
) -> _ext.RealisationPits:
    """Solve one ultimate pit per grade realisation and count how often each block is mined.

    Realisation ``s`` values every block at its best destination with the attributes of
    that realisation alone, and pseudoflow returns the smallest maximum closure on those
    values. The mining probability of block ``i`` is ``sum_s p_s [i in pit_s]``. Use
    :meth:`RealisationPits.probability_shells` for the probability shells ``P_q`` and
    :func:`shell_risk_profile` for the spread of any shell's totals over the realisations.

    Parameters
    ----------
    model
        As in :func:`solve_ultimate_pit`.
    graph
        Precedence graph over the blocks of ``model``.
    econ
        Economic model with waste and process destinations.
    density
        Column name or array in t/m3, shape ``(N,)`` or ``(N, S)``. Zero or NaN marks air.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``, shape
        ``(N,)`` or ``(N, S)``. A missing key reads the column of that name from
        ``model``. With no ``(N, S)`` array there is one realisation.
    revenue_factor
        Positive factor multiplying process destination revenues.
    rule
        Active-root selection rule: ``"race"``, ``"highest_label"``, or
        ``"lowest_label"``.
    probabilities
        As in :func:`evaluate_economics`.

    Returns
    -------
    RealisationPits
        ``pits`` (one ``PitResult`` per realisation), ``probabilities``, and
        ``mining_probability`` per block.

    Raises
    ------
    InvalidInput
        On a shape mismatch, bad probabilities, or a bad grade or density in a realisation
        (the message names the realisation).

    Examples
    --------
    >>> risk = mp.solve_realisation_pits(model, graph, econ, grades={"cu": cu_sims})  # doctest: +SKIP
    >>> p50 = risk.probability_shells([0.5])[0]  # doctest: +SKIP
    """
    grid, rho, cols, n_s, probs = _model_scenario_inputs(
        model, econ, density, grades, probabilities, "solve_realisation_pits"
    )
    return _ext._solve_realisation_pits(
        grid,
        graph,
        econ,
        rho,
        cols,
        n_s or 1,
        revenue_factor=float(revenue_factor),
        rule=rule,
        probabilities=probs,
    )


def shell_risk_profile(
    model: Any,
    econ: _ext.EconomicModel,
    sets: Any,
    *,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    revenue_factor: float = 1.0,
    probabilities: Any = None,
    quantiles: Any = (0.1, 0.5, 0.9),
    target: float | None = None,
    alpha: float = 0.1,
) -> tuple[Table, Table]:
    """Total each block set in every realisation and summarise the spread and the downside.

    Each realisation routes every block to its best destination with its own attributes.
    The mean of a set's totals over the realisations equals its total on the
    expected-value block weights of :func:`evaluate_economics`, so the mean value of a
    shell is the value an expected-value plan gives it. The summary also measures the
    downside of each set's value: its semi-deviation below a target, its lower-tail CVaR
    and its coefficient of variation.

    Parameters
    ----------
    model
        As in :func:`solve_ultimate_pit`.
    econ
        Economic model that routes and values the blocks.
    sets
        The block sets: a :class:`NestedShellsResult` (one set per shell), a boolean mask
        of shape ``(N,)``, or a boolean array of shape ``(K, N)`` such as the output of
        :meth:`RealisationPits.probability_shells`. For a shell increment pass
        ``outer & ~inner``.
    density, grades, probabilities
        As in :func:`solve_realisation_pits`.
    revenue_factor
        Factor at which blocks are valued.
    quantiles
        Strictly increasing levels in ``[0, 1]``. The quantile at level ``q`` is the
        smallest total whose cumulative realisation probability reaches ``q`` (NumPy's
        ``inverted_cdf`` method when the realisations are equally likely).
    target
        Value ``T`` below which a realisation counts as a shortfall, in currency. ``None``
        (default) measures each set against its own mean value.
    alpha
        Tail share of the CVaR, in ``(0, 1]``.

    Returns
    -------
    tuple[Table, Table]
        ``(summary, by_realisation)``. ``summary`` has one row per set: ``set``,
        ``blocks``, and for each of ``total_tonnes``, ``ore_tonnes``,
        ``contained_metal``, ``recovered_metal`` and ``value`` the columns
        ``<total>_mean`` (probability-weighted), ``<total>_min``, ``<total>_max`` and
        one ``<total>_p<percent>`` per quantile, for example ``value_p10``. Minimum,
        maximum and quantiles skip realisations of zero probability. Four more columns
        measure the downside of the value ``V_s``: ``value_target`` (``T``),
        ``value_semi_deviation`` (``sqrt(sum_s p_s max(0, T - V_s)^2)``), ``value_cvar``
        (the mean value over the worst ``alpha`` share of the probability, the realisation
        that crosses ``alpha`` counted for the part below it) and ``value_cv`` (standard
        deviation over mean, NaN at a mean of 0).
        ``by_realisation`` has one row per set and realisation: ``set``,
        ``realisation``, ``probability`` and the five totals.

    Raises
    ------
    InvalidInput
        On a set that is not boolean or has the wrong length, bad quantiles, a target that
        is not finite, ``alpha`` outside ``(0, 1]``, or the errors of
        :func:`solve_realisation_pits`.

    Examples
    --------
    >>> summary, per_real = mp.shell_risk_profile(model, econ, shells, grades={"cu": cu_sims})  # doctest: +SKIP
    >>> summary["value_p10"]  # doctest: +SKIP
    """
    grid, rho, cols, n_s, probs = _model_scenario_inputs(
        model, econ, density, grades, probabilities, "shell_risk_profile"
    )
    if isinstance(sets, _ext.NestedShellsResult):
        masks = np.stack([s.mask for s in sets.shells])
    else:
        masks = np.asarray(sets)
        if masks.ndim == 1:
            masks = masks[None, :]
    if masks.dtype != np.bool_ or masks.ndim != 2:
        raise InvalidInput(
            f"sets must be boolean masks of shape (N,) or (K, N); got {masks.dtype} {masks.shape}"
        )
    qs = floats(np.atleast_1d(np.asarray(quantiles)), "quantiles")
    if qs.ndim != 1:
        raise InvalidInput(f"quantiles must be 1D; got shape {qs.shape}")
    return _ext._shell_risk_profile(
        grid,
        econ,
        rho,
        cols,
        np.ascontiguousarray(masks),
        n_s or 1,
        qs,
        revenue_factor=float(revenue_factor),
        probabilities=probs,
        target=None if target is None else float(target),
        alpha=float(alpha),
    )


def pit_risk_frontier(
    model: Any,
    graph: _ext.PrecedenceGraph,
    econ: _ext.EconomicModel,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    *,
    target: float | None = None,
    alpha: float = 0.1,
    risk_aversions: Any = None,
    max_iterations: int = 20,
    warm_start: bool = True,
    revenue_factor: float = 1.0,
    rule: str = "race",
    probabilities: Any = None,
) -> _ext.PitRiskFrontier:
    """Pits that trade expected value against downside risk over grade realisations.

    The risk of a pit is the semi-deviation of its value below a target ``T``,
    ``SD = sqrt(sum_s p_s max(0, T - V_s)^2)``, with ``V_s`` the value of the pit in
    realisation ``s``. The method follows Deutsch, Deutsch and Deutsch (AusIMM Strategic
    Mine Planning 2026 proceedings, p343 to p345): relax the shortfall of each realisation
    into a multiplier, and solve the weighted ultimate pit again and again.

    A risk aversion ``kappa`` sets the relaxed objective ``F = EV - kappa * SD``, which is
    concave in the ``V_s``. Its gradient at a point is one weight per realisation,
    ``w_s = p_s + mu_s``, where the multiplier ``mu_s >= 0`` grows with the shortfall of
    realisation ``s``. When ``T`` is the pit's own mean the target moves with the pit, and
    every weight loses the same share of ``p_s``, so a weight can turn negative.
    Warm-started pseudoflow returns the smallest maximum closure of the block weights
    ``sum_s w_s v_{b,s}``, and that solve also bounds ``F`` from above over every closure.

    The sweep starts at the expected-value pit and walks ``risk_aversions`` upward. At each
    ``kappa`` it starts from the best pit solved so far and takes Frank-Wolfe steps: solve
    at the gradient of the current point, then move the point toward the values of the new
    pit. A first solve that returns the starting pit proves that it maximizes ``F``, and
    the sweep moves on. The sweep ends at a ``kappa`` whose best pit has no semi-deviation.
    Every solved pit is valued in every realisation, and so is the empty pit.

    The result holds the pits with the largest ``F`` among the solved ones for some
    ``kappa >= 0``. A pit between two of them that maximizes ``F`` for no ``kappa`` is not
    returned, even when no pit beats it on both criteria (the gap problem of p345).

    Parameters
    ----------
    model, graph, econ, density, grades
        As in :func:`solve_realisation_pits`. Build ``graph`` for every block: a graph of
        ``seeds`` can miss a block whose weighted value turns positive, and the solver
        then raises ``InvalidInput``.
    target
        Value ``T`` below which a realisation counts as a shortfall, in currency. ``None``
        (default) measures each pit against its own expected value; the frontier then
        ends at the empty pit, which has no value and no risk.
    alpha
        Tail share of the reported CVaR, in ``(0, 1]``.
    risk_aversions
        Strictly increasing ``kappa > 0`` to sweep. ``None`` (default) uses 33 values from
        0.01 to 100, eight per decade.
    max_iterations
        Most solves at one ``kappa``.
    warm_start
        Carry the pseudoflow forest from one solve to the next. The pits are the same
        with ``False``.
    revenue_factor, rule, probabilities
        As in :func:`solve_realisation_pits`.

    Returns
    -------
    PitRiskFrontier
        ``pits`` by descending expected value, the first one the expected-value pit of
        :func:`solve_ultimate_pit`; ``masks``, ``realisation_values`` and
        ``scenario_weights`` with one row per pit; and ``to_table()`` with the columns
        ``point``, ``risk_aversion``, ``blocks``, ``total_tonnes``, ``ore_tonnes``,
        ``waste_tonnes``, ``strip_ratio``, ``expected_value``, ``target``,
        ``semi_deviation``, ``cvar``, ``cv`` and ``lagrangian_gap``. Tonnes are on the
        expected-value block weights. ``risk_aversion`` is the break-even ``kappa`` against
        the pit before: the expected value given up per unit of semi-deviation removed.
        No pit with at most a row's semi-deviation has an expected value higher by more
        than its ``lagrangian_gap``; at 0 no pit has both more expected value and less
        semi-deviation.

    Raises
    ------
    InvalidInput
        On a target that is not finite, ``alpha`` outside ``(0, 1]``, risk aversions that
        are not positive and increasing, ``max_iterations`` below 1, or the errors of
        :func:`solve_realisation_pits`.
    MemoryLimitExceeded
        When one value per block and realisation does not fit in 70% of the available RAM.

    Notes
    -----
    Run time and memory on large models: not measured.

    Examples
    --------
    >>> front = mp.pit_risk_frontier(model, graph, econ, grades={"cu": cu_sims})  # doctest: +SKIP
    >>> front.to_table()["semi_deviation"]  # doctest: +SKIP
    """
    grid, rho, cols, n_s, probs = _model_scenario_inputs(
        model, econ, density, grades, probabilities, "pit_risk_frontier"
    )
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)):
        raise InvalidInput(f"max_iterations must be an integer; got {max_iterations!r}")
    if max_iterations < 1:
        raise InvalidInput(f"max_iterations must be at least 1; got {max_iterations}")
    ladder = None
    if risk_aversions is not None:
        ladder = floats(np.atleast_1d(np.asarray(risk_aversions)), "risk_aversions")
        if ladder.ndim != 1:
            raise InvalidInput(f"risk_aversions must be 1D; got shape {ladder.shape}")
        ladder = ladder.tolist()
    return _ext._pit_risk_frontier(
        grid,
        graph,
        econ,
        rho,
        cols,
        n_s or 1,
        target=None if target is None else float(target),
        alpha=float(alpha),
        risk_aversions=ladder,
        max_iterations=int(max_iterations),
        warm_start=bool(warm_start),
        revenue_factor=float(revenue_factor),
        rule=rule,
        probabilities=probs,
    )


def select_pushbacks(
    model: Any,
    graph: _ext.PrecedenceGraph,
    econ: _ext.EconomicModel,
    rules: _ext.PushbackRules,
    *,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    shells: _ext.NestedShellsResult | None = None,
    extraction_time: Any = None,
    periods: int | None = None,
    revenue_factor: float = 1.0,
) -> _ext.PushbackResult:
    """Cut nested shells or an expected extraction time into width-enforced pushbacks.

    The ordering field ``v_b`` is the revenue factor of the smallest shell that
    holds block ``b`` (from ``shells``) or its expected extraction time quantized
    to 0.01 period (from ``extraction_time``). An exact tonnage-bounded 1D
    weighted dynamic programme cuts ``v`` into ``rules.num_phases`` raw nested
    phases ``S_k = {b : v_b <= tau_k}``. Shrinking deferral then opens every bench
    increment by the ``rules.min_pushback_width_m`` disc and keeps the largest
    precedence-closed subset, repeating until nothing changes, so blocks only move
    to later phases or out of the pit and every phase stays closed.

    Parameters
    ----------
    model
        A ``__minetypes__`` object of kind ``block_model`` (regular or masked) or
        ``grid``, or a mapping with ``origin``, ``size``, ``count`` and optional
        ``rotation``, ``index``, and ``columns``. Lengths are metres; grid layers
        are benches.
    graph
        Precedence graph over the blocks of ``model``.
    econ
        Economic model that routes and values the blocks for the reserve tables.
    rules
        Phase count, minimum widths, tonnage window, and width method.
    density
        Column name or array in t/m3. Zero or NaN marks air.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``. A
        missing key reads the column of that name from ``model``.
    shells
        Nested shells whose union is the phase envelope. Exactly one of
        ``shells`` and ``extraction_time`` is required.
    extraction_time
        Expected extraction time per block, for example ``1 + sum_t (1 - X_bt)``
        from a schedule. NaN or infinite marks a block outside the envelope.
    periods
        Schedule horizon ``T``; times above ``T + 0.5`` are outside the envelope.
    revenue_factor
        Factor at which blocks are valued for the reserve tables and width loss.

    Returns
    -------
    PushbackResult
        Phase of every block, raw thresholds, width loss, increment components,
        and reserve tables by phase, bench, and panel.

    Raises
    ------
    InvalidInput
        When the ordering is not precedence-monotone, the envelope is empty, or
        no partition of ``extraction_time`` meets the tonnage window (the message
        names ``K``, ``L``, and ``U``). Nested shells whose window cannot be met
        fall back to equal-tonnage shell matching (``clustering ==
        "shell_matching"``).
    """
    if (shells is None) == (extraction_time is None):
        raise InvalidInput("pass exactly one of shells and extraction_time")
    m = read_model(model)
    grid, rho, cols = _model_economics_inputs(model, econ, density, grades, "select_pushbacks")
    times = None
    if extraction_time is not None:
        times = floats(column(m, extraction_time, "extraction_time"), "extraction_time")
    if periods is not None and (int(periods) != periods or periods < 0):
        raise InvalidInput(f"periods must be a non-negative integer; got {periods!r}")
    return _ext._select_pushbacks(
        grid,
        graph,
        econ,
        rules,
        rho,
        cols,
        shells=shells,
        extraction_time=times,
        periods=None if periods is None else int(periods),
        revenue_factor=float(revenue_factor),
    )


def evaluate_pit_reserves(
    model: Any,
    econ: _ext.EconomicModel,
    phase_of_block: Any,
    *,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    revenue_factor: float = 1.0,
) -> tuple[Table, Table, Table]:
    """Tabulate the reserves of a phase assignment by phase, by bench, and by panel.

    Parameters
    ----------
    model
        As in :func:`select_pushbacks`.
    econ
        Economic model that routes and values the blocks.
    phase_of_block
        Integer phase per block, ``-1`` outside every phase.
    density
        Column name or array in t/m3. Zero or NaN marks air.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``.
    revenue_factor
        Factor at which blocks are valued.

    Returns
    -------
    tuple[Table, Table, Table]
        ``(by_phase, by_bench, by_panel)``. Each row holds ``blocks``,
        ``rock_tonnes``, ``ore_tonnes``, ``waste_tonnes``, ``strip_ratio``,
        ore-weighted ``grade_<attr>`` (0 without ore), ``contained_metal``,
        ``recovered_metal``, and ``value``. ``by_bench`` lists benches top first
        with their centroid ``elevation``; ``by_panel`` has one row per
        ``(phase, bench, destination_idx)`` that holds blocks.
    """
    m = read_model(model)
    grid, rho, cols = _model_economics_inputs(model, econ, density, grades, "evaluate_pit_reserves")
    phases = column(m, phase_of_block, "phase_of_block")
    if phases.dtype.kind not in "iu" or (phases.size and phases.min() < -1):
        raise InvalidInput("phase_of_block must hold integers >= -1")
    phases = np.ascontiguousarray(phases, dtype=np.int32)
    return _ext._evaluate_pit_reserves(grid, econ, rho, cols, phases, revenue_factor=float(revenue_factor))


def build_slope_precedence(
    model: Any,
    slopes: _ext.SlopeSectorTable,
    *,
    domain: Any = "domain",
    max_bench_span: int = 8,
    density: Any = "density",
    seeds: Any = None,
    use_ramp_allowance: bool = True,
    reduce: bool = True,
    memory_budget_bytes: int | None = None,
) -> _ext.PrecedenceGraph:
    """Slope-cone precedence arcs from each block to the blocks above it.

    Parameters
    ----------
    model
        As in :func:`evaluate_economics`. A grid turned about the vertical adds
        its azimuth to the wall azimuths. Dip or rake raises ``InvalidInput``.
    slopes
        Inter-ramp angle by geotechnical domain and wall azimuth. The wall
        azimuth of an arc is the direction from the lower block to the upper one.
    domain
        Column name or integer codes. Each rock block's code must be in ``slopes``.
    max_bench_span
        Benches one arc may climb. Longer spans follow the interpolated angle
        closer. A cone is never flatter than the table angle, and a span too short
        to reach the next block sideways raises ``InvalidInput``.
    density
        Column name, array, or None. Zero or NaN marks air: air blocks get no
        arcs and no block depends on them.
    seeds
        Column name or boolean array of the blocks with a positive value, or None for every
        block. Only the seeds and the blocks above them in their cones get arcs. An ultimate
        pit never leaves that set, so it is the same pit on a smaller graph. Take the seeds
        at the largest revenue factor you solve, and over realisations take the blocks that
        are positive in any of them. A solver raises ``InvalidInput`` when a block with a
        positive value is outside the set.
    use_ramp_allowance
        Use each row's flatter ramp allowance angle where it has one.
    reduce
        Drop arcs implied by other arcs. The closure of any set is unchanged.
    memory_budget_bytes
        Upper bound on the graph's estimated size. None uses 70% of available RAM.

    Returns
    -------
    PrecedenceGraph
        One node per block of ``model``, with or without ``seeds``. Every arc climbs, so the
        graph has no cycle. ``covered`` marks the blocks whose arcs it holds.

    Examples
    --------
    >>> value = mp.evaluate_economics(model, econ).value  # doctest: +SKIP
    >>> graph = mp.build_slope_precedence(model, slopes, seeds=value > 0)  # doctest: +SKIP
    """
    m = read_model(model)
    dom = codes(column(m, domain, "domain"), "domain")
    rho = None if density is None else floats(column(m, density, "density"), "density")
    if seeds is not None:
        seeds = column(m, seeds, "seeds")
        if seeds.dtype.kind != "b":
            raise InvalidInput(f"seeds must be boolean; got dtype {seeds.dtype}")
        seeds = np.ascontiguousarray(seeds)
    if isinstance(max_bench_span, bool) or int(max_bench_span) != max_bench_span:
        raise InvalidInput(f"max_bench_span must be an integer; got {max_bench_span!r}")
    if not 1 <= max_bench_span <= np.iinfo(np.int32).max:
        raise InvalidInput(f"max_bench_span must be >= 1; got {max_bench_span}")
    if memory_budget_bytes is not None and memory_budget_bytes < 0:
        raise InvalidInput("memory_budget_bytes must be >= 0")
    return _ext._build_slope_precedence(
        m.grid,
        slopes,
        dom,
        rho,
        seeds,
        int(max_bench_span),
        bool(use_ramp_allowance),
        bool(reduce),
        memory_budget_bytes,
    )


def _stope_inputs(
    fname: str,
    rules: _ext.StopeRules,
    model_or_density: Any,
    grades: Mapping[str, Any] | None,
    domain: Any,
    *,
    model_domain: bool = False,
    subblocked: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None, tuple[Any, ...] | None]:
    """Density, grade, and domain arrays of a stope call from a block model or arrays, and
    the parent grid and sub-blocks of a sub-blocked model (None otherwise)."""
    given = dict(grades or {})
    attr = rules.grade_attr
    sub = None

    if hasattr(type(model_or_density), "__minetypes__") or isinstance(model_or_density, Mapping):
        m = read_model(model_or_density, subblocked=subblocked)
        if m.sub is not None:
            sub = (m.grid, m.sub)
        if m.length_unit not in (None, "m"):
            raise InvalidInput(
                f"{fname} needs lengths in metres; the model's length_unit is {m.length_unit!r}"
            )
        dens = given.pop("density", "density")
        if isinstance(dens, str) and m.units.get(dens) not in _TONNES_PER_M3:
            raise InvalidInput(f"density column {dens!r} is in {m.units[dens]!r}; pass t/m3")
        rho = floats(column(m, dens, "density"), "density")
        grade_col = floats(column(m, given.get(attr, attr), f"grade {attr!r}"), f"grade {attr!r}")
        cols = {attr: grade_col}
        if domain is not None:
            dom = codes(column(m, domain, "domain"), "domain")
        elif rules.allowed_domains is not None or (model_domain and "domain" in m.columns):
            dom = codes(column(m, "domain", "domain"), "domain")
        else:
            dom = None
    else:
        arr = np.asarray(model_or_density)
        rho = floats(arr.reshape(-1), "density")
        n = len(rho)
        if attr not in given:
            raise InvalidInput(
                f"grade {attr!r} must be passed in grades when model_or_density is a density array"
            )
        g_arr = np.asarray(given[attr]).reshape(-1)
        if len(g_arr) != n:
            raise InvalidInput(f"grade {attr!r} has length {len(g_arr)}; density has length {n}")
        cols = {attr: floats(g_arr, f"grade {attr!r}")}
        if domain is not None:
            if isinstance(domain, str):
                raise InvalidInput("domain cannot be a column name when model_or_density is a density array")
            d_arr = np.asarray(domain).reshape(-1)
            if len(d_arr) != n:
                raise InvalidInput(f"domain has length {len(d_arr)}; density has length {n}")
            dom = codes(d_arr, "domain")
        else:
            dom = None

    return rho, cols, dom, sub


def _exclusion(model_or_density: Any, exclusion: Any, n: int) -> np.ndarray | None:
    """The excluded fraction of each block from a column name, an array or a boolean mask."""
    if exclusion is None:
        return None
    if hasattr(type(model_or_density), "__minetypes__") or isinstance(model_or_density, Mapping):
        arr = column(read_model(model_or_density), exclusion, "exclusion")
    elif isinstance(exclusion, str):
        raise InvalidInput("exclusion cannot be a column name when model_or_density is a density array")
    else:
        arr = np.asarray(exclusion).reshape(-1)
        if len(arr) != n:
            raise InvalidInput(f"exclusion has length {len(arr)}; density has length {n}")
    return floats(arr.astype(np.float64) if arr.dtype.kind == "b" else arr, "exclusion")


def generate_stope_candidates(
    framework: _ext.StopeFramework,
    rules: _ext.StopeRules,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, Any] | None = None,
    *,
    domain: Any = None,
    exclusion: Any = None,
) -> _ext.StopeCandidatePool:
    """Generate underground stope candidates across all levels and strike windows via section DP.

    Parameters
    ----------
    framework
        A :class:`StopeFramework` built with :meth:`StopeFramework.planar` or
        :meth:`StopeFramework.model_derived`.
    rules
        A :class:`StopeRules` specifying strike length bounds, true-thickness
        bounds, footwall/hangingwall/roof/floor dilution skins, cut-off grade,
        wall-step continuity limit, and objective mode. Each candidate's value is
        its margin less ``rules.stope_development_cost``, deducted once before the
        ``"non_positive_value"`` test.
    econ
        The :class:`EconomicModel` with a process destination matching
        ``rules.grade_attr``.
    model_or_density
        A ``__minetypes__`` object of kind ``block_model`` or ``grid``, a mapping
        with ``origin``, ``size``, ``count`` and ``columns``, or a 1D/3D density
        NumPy array in t/m3 matching ``framework``.
    grades
        Grade arrays keyed by attribute name. When ``model_or_density`` is a
        block model, missing keys are read from its columns.
    domain
        Optional structural domain column name or integer array. Required when
        ``rules.allowed_domains`` is set.
    exclusion
        Column name or array giving the excluded fraction of each block in ``[0, 1]``
        (a boolean mask works), for example old workings or a no-go zone. A candidate
        whose diluted volume lies in excluded blocks by more than
        ``rules.max_exclusion_fraction`` is rejected with
        ``"exclusion_fraction_exceeded"``. Required when that rule is set.

    Returns
    -------
    StopeCandidatePool
        All evaluated candidates (viable and rejected) with their wall coordinates,
        true widths, designed and dilution skin tonnages and metals, lattice
        resolution bounds, and multi-reason rejection codes.
    """
    if not isinstance(framework, _ext.StopeFramework):
        raise InvalidInput(f"framework must be a StopeFramework; got {type(framework).__name__}")
    if not isinstance(rules, _ext.StopeRules):
        raise InvalidInput(f"rules must be a StopeRules; got {type(rules).__name__}")
    if not isinstance(econ, _ext.EconomicModel):
        raise InvalidInput(f"econ must be an EconomicModel; got {type(econ).__name__}")

    rho, cols, dom, _ = _stope_inputs("generate_stope_candidates", rules, model_or_density, grades, domain)
    excl = _exclusion(model_or_density, exclusion, len(rho))
    return _ext._generate_stope_candidates(framework, rules, econ, rho, cols, dom, excl)


class Table:
    """Equal-length named columns, protocol kind ``table``. Columns are read-only."""

    __slots__ = ("_columns", "_units")

    def __init__(self, columns: Mapping[str, Any], *, units: Mapping[str, str] | None = None) -> None:
        cols: dict[str, np.ndarray] = {}
        rows = None
        for name, values in columns.items():
            arr = np.asarray(values).view()
            if arr.ndim != 1:
                raise InvalidInput(f"column {name!r} is not 1D")
            if rows is None:
                rows = len(arr)
            elif len(arr) != rows:
                raise InvalidInput(f"column {name!r} has {len(arr)} rows; the table has {rows}")
            arr.flags.writeable = False
            cols[str(name)] = arr
        units = dict(units or {})
        unknown = set(units) - set(cols)
        if unknown:
            raise InvalidInput(f"units name columns the table lacks: {sorted(unknown)}")
        self._columns = cols
        self._units = units

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self._columns)

    @property
    def units(self) -> dict[str, str]:
        return dict(self._units)

    def __len__(self) -> int:
        return len(next(iter(self._columns.values()))) if self._columns else 0

    def __getitem__(self, name: str) -> np.ndarray:
        return self._columns[name]

    def __repr__(self) -> str:
        return f"Table({len(self)} rows, columns={list(self._columns)})"

    def __minetypes__(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "kind": "table",
            "columns": dict(self._columns),
            "units": dict(self._units),
            "categories": {},
            "crs": None,
            "length_unit": None,
        }

    def to_pandas(self) -> Any:
        import pandas as pd

        return pd.DataFrame(self._columns)

    def to_polars(self) -> Any:
        import polars as pl

        return pl.DataFrame(self._columns)

    def to_pyarrow(self) -> Any:
        import pyarrow as pa

        fields = [
            pa.field(
                name,
                pa.string() if arr.dtype.kind in ("U", "S") else pa.from_numpy_dtype(arr.dtype),
                metadata={"unit": self._units[name]} if name in self._units else None,
            )
            for name, arr in self._columns.items()
        ]
        return pa.table(list(self._columns.values()), schema=pa.schema(fields))

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_pyarrow().__arrow_c_stream__(requested_schema)


def build_pillar_conflicts(
    framework: _ext.StopeFramework,
    rules: _ext.StopeRules,
    pool: _ext.StopeCandidatePool,
    pillars: _ext.PillarRules,
) -> _ext.ConflictGraph:
    """Pairwise overlap and pillar-width checks between the viable candidates of a pool.

    Each candidate's mined envelope is its core plus the dilution skins of ``rules``, one
    parallelepiped per section and part in world space. Two candidates conflict when their
    envelopes overlap, when the exact Euclidean distance between them is positive but below
    the pillar width (``rib_pillar_m`` on one level, ``substope_pillar_m`` between
    substopes of one stope column, that is candidates on different levels with the same
    strike window, and ``sill_pillar_m`` between other levels), or, in ``"pillar"`` mode,
    when they touch. On a model-derived framework the boxes of different section frames
    touch where they share a lattice face or edge, and overlap where they overlap in the
    lattice or in world space. The conflicts are then covered by cliques with a
    deterministic greedy maximal-clique cover; on a level whose conflicts form an interval
    graph along strike, every maximal clique is added, so a single-level problem has a
    totally unimodular clique matrix.

    Parameters
    ----------
    framework
        The :class:`StopeFramework` the pool was generated on.
    rules
        The :class:`StopeRules` the pool was generated with; its skins widen the envelopes.
    pool
        A :class:`StopeCandidatePool`. Only viable candidates enter the graph.
    pillars
        The :class:`PillarRules` with the mode and the rib, sill, and substope pillar widths.

    Returns
    -------
    ConflictGraph
        Candidate ids, conflict edges, touching pairs (``"fill"`` mode), clique cover, and
        the number of connected components.

    Raises
    ------
    InvalidInput
        When a candidate lies outside the framework lattice or ids repeat.

    Examples
    --------
    >>> pillars = mp.PillarRules(mode="pillar", rib_pillar_m=4.0, sill_pillar_m=5.0)  # doctest: +SKIP
    >>> graph = mp.build_pillar_conflicts(fw, rules, pool, pillars)  # doctest: +SKIP
    """
    for name, value, cls in (
        ("framework", framework, _ext.StopeFramework),
        ("rules", rules, _ext.StopeRules),
        ("pool", pool, _ext.StopeCandidatePool),
        ("pillars", pillars, _ext.PillarRules),
    ):
        if not isinstance(value, cls):
            raise InvalidInput(f"{name} must be a {cls.__name__}; got {type(value).__name__}")
    return _ext._build_pillar_conflicts(framework, rules, pool, pillars)


def select_stopes(
    framework: _ext.StopeFramework,
    rules: _ext.StopeRules,
    pool: _ext.StopeCandidatePool,
    conflicts: _ext.ConflictGraph,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, Any] | None = None,
    *,
    domain: Any = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: _ext.MipSettings | None = None,
    fractions: Mapping[int, tuple[Any, Any]] | None = None,
    cure_lag_days: float = 0.0,
) -> _ext.StopeSelectionResult:
    """Exact non-overlapping stope selection with reserves from exact block fractions.

    Candidates with a positive value are split into connected components of the conflict
    graph (candidates on one level are linked when that level has an opening cost), and each
    component is solved as a set-packing MIP with the in-house branch-and-bound solver:
    maximize the sum of selected candidate values minus the opening costs of the levels used,
    with one row ``sum z <= 1`` per clique. Component incumbents and proven bounds add up to
    the reported totals. Reserves of the selected stopes come from the exact volume of each
    solid inside each block, so their tonnes and metal balance against the block model.

    Parameters
    ----------
    framework, rules, pool, conflicts
        The framework, rules, and pool of :func:`generate_stope_candidates` and the graph of
        :func:`build_pillar_conflicts` built from them.
    econ
        The :class:`EconomicModel`; reserve values are recomputed from exact tonnes and
        metal with the process destination of ``rules.grade_attr``, less
        ``rules.stope_development_cost`` per stope. The pool values the selection
        maximizes carry the same deduction when the pool comes from the same rules.
    model_or_density
        A ``__minetypes__`` ``block_model`` or ``grid``, a mapping with ``origin``, ``size``,
        ``count`` and ``columns``, or a density array in t/m3 matching ``framework``. A
        sub-blocked model (layout ``subblocked`` with ``parent``, ``offset`` and ``scale``)
        on the framework's parent grid gives reserves from the exact volume of each solid
        inside each sub-block; the selection itself uses the candidate values of ``pool``.
        Sub-blocks that carry their parent cell's density and grade give the parent model's
        tonnes and metal to a relative 1e-9.
    grades
        Grade arrays keyed by attribute name; missing keys are read from the model columns.
    domain
        Domain column name or integer array for ``by_domain``. By default the model's
        ``domain`` column when there is one; without domains ``by_domain`` has one row, -1.
    level_opening_costs
        Cost paid once for each level that gets at least one stope, by level index.
    mip
        :class:`MipSettings`; defaults to a relative gap of 1e-4 and 600 s.
    fractions
        Precomputed dense block fractions ``{stope_id: (core, diluted)}``, for example from a
        mesh block-fraction routine applied to :meth:`StopeSelectionResult.to_solids`. Every
        selected stope needs an entry. By default the fractions are computed exactly here.
        Not taken with a sub-blocked model.
    cure_lag_days
        Backfill cure time copied into ``by_stope`` for a scheduler.

    Returns
    -------
    StopeSelectionResult
        Selected ids, summed and per-component MIP reports, ``by_stope``, ``by_level``, and
        ``by_domain`` reserve tables, ``rejections``, ``shared_faces``, ``vertical_arcs``,
        and closed solids through ``to_solids``.

    Raises
    ------
    InvalidInput
        On a graph built from another pool, a negative opening cost, a missing or invalid
        fraction entry, block arrays that do not match the framework, or a sub-blocked model
        on another parent grid or with overlapping sub-blocks.

    Examples
    --------
    >>> sel = mp.select_stopes(fw, rules, pool, graph, econ, model)  # doctest: +SKIP
    >>> sel.report.status, sel.report.gap_rel  # doctest: +SKIP
    """
    for name, value, cls in (
        ("framework", framework, _ext.StopeFramework),
        ("rules", rules, _ext.StopeRules),
        ("pool", pool, _ext.StopeCandidatePool),
        ("conflicts", conflicts, _ext.ConflictGraph),
        ("econ", econ, _ext.EconomicModel),
    ):
        if not isinstance(value, cls):
            raise InvalidInput(f"{name} must be a {cls.__name__}; got {type(value).__name__}")
    if mip is not None and not isinstance(mip, _ext.MipSettings):
        raise InvalidInput(f"mip must be a MipSettings; got {type(mip).__name__}")
    rho, cols, dom, sub = _stope_inputs(
        "select_stopes", rules, model_or_density, grades, domain, model_domain=True, subblocked=True
    )
    costs = {int(k): float(v) for k, v in (level_opening_costs or {}).items()}
    fr = None
    if fractions is not None:
        fr = {}
        for k, pair in fractions.items():
            core, dil = pair
            fr[int(k)] = (
                np.ascontiguousarray(core, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(dil, dtype=np.float64).reshape(-1),
            )
    return _ext._select_stopes(
        framework,
        rules,
        pool,
        conflicts,
        econ,
        rho,
        cols[rules.grade_attr],
        dom,
        costs,
        mip,
        fr,
        float(cure_lag_days),
        sub,
    )


def _block_major(arr: np.ndarray, n: int, what: str, n_s: int | None = None) -> np.ndarray:
    """An (N, S) or (S, N) array as block-major (N, S); a 1D (N,) array becomes (N, 1)."""
    if arr.ndim == 1 and arr.shape[0] == n and n_s is None:
        return arr.reshape(n, 1)
    if arr.ndim != 2 or n not in arr.shape:
        raise InvalidInput(f"{what} has shape {arr.shape}; pass (N, S) or (S, N) with N = {n}")
    if arr.shape[0] != n:
        arr = arr.T
    if n_s is not None and arr.shape != (n, n_s):
        raise InvalidInput(f"{what} has shape {arr.shape}; the grade realisations need ({n}, {n_s})")
    return arr


def _realisation_inputs(
    fname: str,
    rules: _ext.StopeRules,
    model_or_density: Any,
    grade_realisations: Mapping[str, Any],
    domain: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Density, block-major (N, S) grade realisations, and domain codes of a CVaR call.

    Density and domain come back flat with N values, or N * S block-major values when they
    change between realisations.
    """
    attr = rules.grade_attr
    if not isinstance(grade_realisations, Mapping) or attr not in grade_realisations:
        raise InvalidInput(f"{fname} needs grade_realisations[{attr!r}] with shape (N, S) or (S, N)")
    given = dict(grade_realisations)
    real = np.asarray(given.pop(attr))
    if hasattr(type(model_or_density), "__minetypes__") or isinstance(model_or_density, Mapping):
        n = read_model(model_or_density).n
    else:
        n = np.asarray(model_or_density).size
    real = _block_major(real, n, f"grade_realisations[{attr!r}]")
    n_s = real.shape[1]
    rho_real = None
    if not isinstance(given.get("density"), str) and np.ndim(given.get("density")) == 2:
        rho_real = _block_major(np.asarray(given.pop("density")), n, "density realisations", n_s)
        given["density"] = np.ones(n)
    dom_real = None
    if not isinstance(domain, str) and np.ndim(domain) == 2:
        dom_real = codes(_block_major(np.asarray(domain), n, "domain realisations", n_s), "domain")
        # One realisation stands in below, so the reader does not look for a model column.
        domain = dom_real[:, 0]
    rho, _, dom, _ = _stope_inputs(
        fname, rules, model_or_density, {**given, attr: np.zeros(n)}, domain, model_domain=True
    )
    if rho_real is not None:
        rho = floats(rho_real, "density realisations").reshape(-1)
    if dom_real is not None:
        dom = np.ascontiguousarray(dom_real).reshape(-1)
    return rho, floats(real, f"grade realisations {attr!r}"), dom


def _check_selection_args(framework, rules, pool, conflicts, econ, mip) -> None:
    for name, value, cls in (
        ("framework", framework, _ext.StopeFramework),
        ("rules", rules, _ext.StopeRules),
        ("pool", pool, _ext.StopeCandidatePool),
        ("conflicts", conflicts, _ext.ConflictGraph),
        ("econ", econ, _ext.EconomicModel),
    ):
        if not isinstance(value, cls):
            raise InvalidInput(f"{name} must be a {cls.__name__}; got {type(value).__name__}")
    if mip is not None and not isinstance(mip, _ext.MipSettings):
        raise InvalidInput(f"mip must be a MipSettings; got {type(mip).__name__}")


def _dense_fractions(fractions: Mapping[int, tuple[Any, Any]] | None) -> dict | None:
    if fractions is None:
        return None
    out = {}
    for k, pair in fractions.items():
        core, dil = pair
        out[int(k)] = (
            np.ascontiguousarray(core, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(dil, dtype=np.float64).reshape(-1),
        )
    return out


def select_stopes_cvar(
    framework: _ext.StopeFramework,
    rules: _ext.StopeRules,
    pool: _ext.StopeCandidatePool,
    conflicts: _ext.ConflictGraph,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, Any],
    *,
    lambda_ev: float = 0.5,
    alpha: float = 0.10,
    probability_target: float = 0.0,
    domain: Any = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: _ext.MipSettings | None = None,
    fractions: Mapping[int, tuple[Any, Any]] | None = None,
    cure_lag_days: float = 0.0,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
) -> _ext.StopeSelectionResult:
    """Risk-aware stope selection over grade realisations with a CVaR mixed-integer programme.

    Every viable candidate is valued in every realisation in one pass over its exact diluted
    block fractions, ``V = Phi G``. With ``V_s(z)`` the value of a selection in
    realisation ``s`` net of level opening costs and of ``rules.stope_development_cost``
    for each selected stope, the Rockafellar-Uryasev MIP maximizes
    ``lambda_ev * mean_s V_s(z) + (1 - lambda_ev) * CVaR_alpha(V(z))``, where the lower-tail
    CVaR is ``max_eta eta - sum_s max(0, eta - V_s(z)) / (alpha S)``: the mean of the worst
    ``alpha`` fraction of the realisations. Clique rows keep the selection conflict-free.
    Unlike :func:`select_stopes`, candidates with a negative mean stay in the model, since
    they can hedge the tail, and the realisations couple every component into one MIP.
    With a ``recourse`` other than ``"always_mill"``, each realisation routes the candidate
    to the mill or to waste before the MIP, which keeps its rows and its proven bound.

    Parameters
    ----------
    framework, rules, pool, conflicts, econ
        As in :func:`select_stopes`.
    model_or_density
        A ``__minetypes__`` ``block_model`` or ``grid``, a mapping with ``origin``,
        ``size``, ``count`` and ``columns``, or a density array in t/m3.
    grade_realisations
        Equally likely realisations keyed by grade attribute; ``rules.grade_attr`` must be
        present with shape ``(N, S)`` (block-major) or ``(S, N)``. A ``"density"`` key
        names or holds the density column, as ``grades`` does in :func:`select_stopes`,
        or holds per-realisation densities in t/m3 with the shape of the grades.
    lambda_ev
        Weight of the expected value in ``[0, 1]``; 1 is expected-value selection and 0
        maximizes the CVaR alone.
    alpha
        Tail fraction in ``(0, 1]``.
    probability_target
        A candidate passes a realisation when its value is positive, its diluted grade
        meets the cut-off, and its waste fraction meets ``rules.max_waste_fraction``.
        When ``domain`` is passed or ``rules.allowed_domains`` is set, its rock blocks
        must also hold one domain code (or only codes in ``rules.allowed_domains``), as
        in :func:`generate_stope_candidates`. Candidates that pass in fewer than this
        fraction of the realisations are rejected with reason
        ``probability_target_failed`` before the MIP.
    domain
        As in :func:`select_stopes`, or an integer array of shape ``(N, S)`` or
        ``(S, N)`` with the domain code of every block in every realisation. Reserves by
        domain then add each realisation's tonnes and metal to that realisation's domain
        and divide by ``S``.
    level_opening_costs, mip, fractions, cure_lag_days
        As in :func:`select_stopes`; with ``fractions`` every viable candidate needs an
        entry, since every candidate is valued in every realisation.
    method
        ``"coupled"`` solves one MIP with a value-at-risk column, a shortfall column and a
        dense row per realisation. ``"benders"`` solves the same problem by L-shaped
        scenario cuts: a master MIP with one CVaR column and one cut per round, each cut
        built from the worst ``alpha`` fraction of the realisations at the last master
        selection, until the master's CVaR equals the true CVaR of its selection or the gap
        closes. Both return the exact portfolio CVaR optimum within the gaps of ``mip``;
        the Benders report sums nodes and LP iterations over its master solves.
    recourse
        Where each realisation sends a blasted stope. ``"always_mill"`` (default) mills
        every stope in every realisation, so a stope's value is linear in its grade.
        ``"cutoff_waste"`` mills a stope when its diluted grade in that realisation is at or
        above ``rules.cutoff_grade`` and otherwise sends it to waste, where it pays its
        mining cost and no processing cost (Nhleko, Mabala and Musingwini, SMP2026
        proceedings, p607). ``"best_destination"`` takes the better of the two routes in
        each realisation, which switches at the marginal cut-off of the mill. A stope sent
        to waste pays the ``mining_cost_per_t`` of the waste destination of ``econ``, or of
        the mill when ``econ`` has no waste destination, and it still pays
        ``rules.stope_development_cost``. Declare that waste mining cost: a waste
        destination left at its default cost of 0 raises ``InvalidInput``. Both waste routes assume you know
        the realised grade of a stope when you blast it, so their values are an upper bound
        on what grade control can deliver. They need
        ``objective="total_subject_to_cutoff"``.

    Returns
    -------
    StopeSelectionResult
        Selected ids, the MIP report (its objective is the weighted sum above),
        ``expected_value``, ``cvar``, ``alpha``, ``scenario_values``, and reserve tables
        at the mean density and tonnage-weighted mean grade of the realisations, whose
        ``value`` column sums to the mean net value before level costs.
        ``scenario_milled_tonnes``, ``scenario_waste_tonnes`` and ``scenario_milled_metal``
        hold what each realisation sends to the mill and to waste; the two tonnages add up
        to the tonnes blasted. Under a waste route the ``value`` column is the mean value of
        each stope over the realisations, and the tonnes and metal columns still count all
        blasted rock.

    Raises
    ------
    InvalidInput
        On a shape mismatch, a negative or non-finite grade at a rock block, ``lambda_ev``,
        ``alpha`` or ``probability_target`` out of range, an unknown ``method`` or
        ``recourse``, a waste route with ``objective="net_above_cutoff"``, with a waste
        cost read from a block attribute or with a waste mining cost of 0, or the errors of
        :func:`select_stopes`.

    Examples
    --------
    >>> sel = mp.select_stopes_cvar(fw, rules, pool, graph, econ, model, {"au": sims}, lambda_ev=0.0)  # doctest: +SKIP
    >>> sel.expected_value, sel.cvar  # doctest: +SKIP
    """
    _check_selection_args(framework, rules, pool, conflicts, econ, mip)
    rho, real, dom = _realisation_inputs(
        "select_stopes_cvar", rules, model_or_density, grade_realisations, domain
    )
    costs = {int(k): float(v) for k, v in (level_opening_costs or {}).items()}
    return _ext._select_stopes_cvar(
        framework,
        rules,
        pool,
        conflicts,
        econ,
        rho,
        real,
        dom,
        costs,
        mip,
        _dense_fractions(fractions),
        float(cure_lag_days),
        float(lambda_ev),
        float(alpha),
        float(probability_target),
        domain is not None or rules.allowed_domains is not None,
        method,
        recourse,
    )


def _design_id(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < 2**32:
        raise InvalidInput(f"{what} must be an integer in [0, 2**32); got {value!r}")
    return int(value)


def merge_stope_pools(
    parts: Any,
    pillars: _ext.PillarRules,
    *,
    design_costs: Mapping[int, float],
    design_parents: Mapping[int, int] | None = None,
    design_conflicts: Any = (),
) -> _ext.StopeDesignPool:
    """Merge the candidate pools of several frameworks into one pool tagged by design alternative.

    A mine design chooses among alternatives that cannot coexist: level base elevations that
    overlap vertically, or drift layouts shifted along strike on one elevation (MacRae and
    Petro, SMP2026 proceedings, pp. 592-596). Generate one candidate pool per alternative,
    each on its own :class:`StopeFramework` over the same block model, and merge them here.
    :func:`select_stope_designs` then picks stopes and designs in one MIP.

    Candidates are renumbered part by part: a candidate keeps its id plus the offset of its
    part, the number of ids of the parts before it. Inside a part the conflicts are those of
    :func:`build_pillar_conflicts`. Across parts, two candidates whose designs can both be
    selected conflict when their envelopes overlap in world space, when they are closer
    than the pillar width, or, in ``"pillar"`` mode, when they touch. The width is
    ``rib_pillar_m`` when the elevation ranges of the two levels overlap and
    ``sill_pillar_m`` otherwise; ``substope_pillar_m`` applies inside a part only. A pair
    whose designs exclude each other, directly or through a parent, gets no edge, because
    the design conflict already keeps the two apart.

    Parameters
    ----------
    parts
        A sequence of ``(framework, rules, pool, level_designs)``, one per framework.
        ``level_designs`` maps a level index of that framework to the id of its design
        alternative. Candidates on a level left out need no design. The frameworks must
        read the same block grid, and the rules the same ``grade_attr``.
    pillars
        The :class:`PillarRules` of every part and of the pairs across parts.
    design_costs
        ``{design id: opening cost}``, one entry per design alternative. A selection pays
        the cost once when it takes the design. This generalises the
        ``level_opening_costs`` of :func:`select_stopes`.
    design_parents
        ``{child: parent}``. A child design can be selected only with its parent, for
        example a drift layout with its level elevation. Chains of any depth are accepted.
    design_conflicts
        Sets of design ids of which a selection takes at most one. A conflict on a parent
        also separates its children.

    Returns
    -------
    StopeDesignPool
        The parts under merged ids (``frameworks``, ``rules``, ``pools``, ``offsets``,
        ``level_designs``), the designs (``design_ids``, ``design_costs``,
        ``design_parents``, ``design_conflicts``, ``candidate_designs``), and the merged
        ``conflicts`` graph.

    Raises
    ------
    InvalidInput
        On no parts, frameworks on different block grids, rules with different grade
        attributes, a level a framework does not have, an unknown design id, a negative or
        non-finite cost, a design with two parents, a cycle of parents, a conflict set with
        fewer than two distinct designs, or the errors of :func:`build_pillar_conflicts`.

    Examples
    --------
    >>> merged = mp.merge_stope_pools(  # doctest: +SKIP
    ...     [(fw_a, rules, pool_a, {0: 0, 1: 1}), (fw_b, rules, pool_b, {0: 2})],
    ...     pillars,
    ...     design_costs={0: 5.0e4, 1: 5.0e4, 2: 8.0e4},
    ...     design_conflicts=[(0, 2), (1, 2)],
    ... )
    >>> merged.offsets, merged.conflicts.edges  # doctest: +SKIP
    """
    if not isinstance(pillars, _ext.PillarRules):
        raise InvalidInput(f"pillars must be a PillarRules; got {type(pillars).__name__}")
    if isinstance(parts, (str, bytes, Mapping)) or not hasattr(parts, "__iter__"):
        raise InvalidInput("parts must be a sequence of (framework, rules, pool, level_designs)")
    checked = []
    for k, part in enumerate(parts):
        if not isinstance(part, (tuple, list)) or len(part) != 4:
            raise InvalidInput(f"parts[{k}] must be (framework, rules, pool, level_designs)")
        framework, rules, pool, level_designs = part
        for name, value, cls in (
            ("framework", framework, _ext.StopeFramework),
            ("rules", rules, _ext.StopeRules),
            ("pool", pool, _ext.StopeCandidatePool),
        ):
            if not isinstance(value, cls):
                raise InvalidInput(f"parts[{k}] {name} must be a {cls.__name__}; got {type(value).__name__}")
        if not isinstance(level_designs, Mapping):
            raise InvalidInput(f"parts[{k}] level_designs must map level index to design id")
        levels = {}
        for level, design in level_designs.items():
            if isinstance(level, bool) or not isinstance(level, (int, np.integer)):
                raise InvalidInput(f"parts[{k}] level {level!r} must be an integer level index")
            levels[int(level)] = _design_id(design, f"parts[{k}] design of level {level}")
        checked.append((framework, rules, pool, levels))
    if not isinstance(design_costs, Mapping):
        raise InvalidInput("design_costs must map design id to opening cost")
    costs = {_design_id(d, "a design id in design_costs"): float(c) for d, c in design_costs.items()}
    ids = sorted(costs)
    if not isinstance(design_parents or {}, Mapping):
        raise InvalidInput("design_parents must map child design id to parent design id")
    parents = sorted(
        (_design_id(c, "a child in design_parents"), _design_id(p, "a parent in design_parents"))
        for c, p in (design_parents or {}).items()
    )
    conflicts = [
        [_design_id(d, "a design id in design_conflicts") for d in group] for group in design_conflicts
    ]
    return _ext._merge_stope_pools(checked, pillars, ids, [costs[d] for d in ids], parents, conflicts)


def _design_inputs(design_pool: Any, econ: Any, mip: Any) -> _ext.StopeRules:
    """Checks the arguments of a design selection; returns the rules that read the block columns."""
    for name, value, cls in (
        ("design_pool", design_pool, _ext.StopeDesignPool),
        ("econ", econ, _ext.EconomicModel),
    ):
        if not isinstance(value, cls):
            raise InvalidInput(f"{name} must be a {cls.__name__}; got {type(value).__name__}")
    if mip is not None and not isinstance(mip, _ext.MipSettings):
        raise InvalidInput(f"mip must be a MipSettings; got {type(mip).__name__}")
    rules = design_pool.rules
    if not rules:
        raise InvalidInput("design_pool has no parts")
    # Every part reads the same grade; a part with allowed domains makes the model's domain
    # column required.
    return next((r for r in rules if r.allowed_domains is not None), rules[0])


def select_stope_designs(
    design_pool: _ext.StopeDesignPool,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, Any] | None = None,
    *,
    domain: Any = None,
    mip: _ext.MipSettings | None = None,
    cure_lag_days: float = 0.0,
) -> _ext.StopeDesignSelection:
    """Select stopes and design alternatives together, exactly, over a merged pool.

    The MIP has a binary ``z`` per candidate with a positive value and a binary ``y`` per
    design alternative in use. It maximizes the sum of selected candidate values minus the
    opening costs of the selected designs, subject to one row ``sum z <= 1`` per clique of
    the merged conflict graph, ``z <= y`` from each candidate to its design, ``y_child <=
    y_parent`` along the design hierarchy, and ``sum y <= 1`` per design conflict set.
    Candidates are split into connected components of the conflict graph after linking the
    candidates of one design and the designs joined by a parent or a conflict, so the
    decomposition stays exact. The in-house branch-and-bound solver solves each component,
    and the incumbents and proven bounds add up to the reported totals.

    Parameters
    ----------
    design_pool
        The :class:`StopeDesignPool` of :func:`merge_stope_pools`.
    econ
        The :class:`EconomicModel`; reserve values are recomputed from exact tonnes and
        metal as in :func:`select_stopes`.
    model_or_density
        A ``__minetypes__`` ``block_model`` or ``grid``, a mapping with ``origin``,
        ``size``, ``count`` and ``columns``, or a density array in t/m3 matching the block
        grid of the pool. Sub-blocked models are not taken here.
    grades
        Grade arrays keyed by attribute name; missing keys are read from the model columns.
    domain
        Domain column name or integer array for the ``by_domain`` table of each part.
    mip
        :class:`MipSettings`; defaults to a relative gap of 1e-4 and 600 s.
    cure_lag_days
        Backfill cure time copied into ``by_stope`` for a scheduler.

    Returns
    -------
    StopeDesignSelection
        ``selected_ids`` in merged ids, ``selected_designs``, the summed ``report`` with
        ``incumbent``, ``bound`` and ``gap_rel``, the per-component reports, the
        ``by_design`` table, and ``parts``: one :class:`StopeSelectionResult` per framework
        with the reserve tables and solids of its selected stopes. The ``value`` columns of
        the parts sum to the incumbent plus the opening costs of the selected designs when
        the pools were generated from the same block model.

    Raises
    ------
    InvalidInput
        On block arrays that do not match the block grid of the pool, or a negative
        ``cure_lag_days``.

    Examples
    --------
    >>> sel = mp.select_stope_designs(merged, econ, model)  # doctest: +SKIP
    >>> sel.selected_designs, sel.report.bound, sel.report.gap_rel  # doctest: +SKIP
    """
    rules = _design_inputs(design_pool, econ, mip)
    rho, cols, dom, _ = _stope_inputs(
        "select_stope_designs", rules, model_or_density, grades, domain, model_domain=True
    )
    return _ext._select_stope_designs(
        design_pool, econ, rho, cols[rules.grade_attr], dom, mip, float(cure_lag_days)
    )


def select_stope_designs_cvar(
    design_pool: _ext.StopeDesignPool,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, Any],
    *,
    lambda_ev: float = 0.5,
    alpha: float = 0.10,
    probability_target: float = 0.0,
    domain: Any = None,
    mip: _ext.MipSettings | None = None,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
    cure_lag_days: float = 0.0,
) -> _ext.StopeDesignSelection:
    """Risk-aware selection of stopes and design alternatives over grade realisations.

    One MIP over the whole merged pool maximizes ``lambda_ev * E[value] + (1 - lambda_ev) *
    CVaR_alpha[value]``, as :func:`select_stopes_cvar` does on one framework, with the
    design binaries, linkage rows, and conflict rows of :func:`select_stope_designs`. A
    selected design pays its opening cost in every realisation.

    Parameters
    ----------
    design_pool
        The :class:`StopeDesignPool` of :func:`merge_stope_pools`.
    econ, model_or_density, domain, mip, cure_lag_days
        As in :func:`select_stope_designs`.
    grade_realisations
        ``{grade_attr: array}`` with shape ``(N, S)`` or ``(S, N)``, and optionally a 2D
        ``"density"``, as in :func:`select_stopes_cvar`.
    lambda_ev, alpha, probability_target, method, recourse
        As in :func:`select_stopes_cvar`. ``method="benders"`` solves the same MIP with
        scenario cuts.

    Returns
    -------
    StopeDesignSelection
        The joint selection with ``expected_value``, ``cvar``, ``alpha``, and
        ``scenario_values`` net of design costs, and one :class:`StopeSelectionResult` per
        part at the mean grade. The ``scenario_values`` of the parts count the stopes
        alone: summed over the parts, less the opening costs of the selected designs, they
        give the joint ``scenario_values``.

    Raises
    ------
    InvalidInput
        On the errors of :func:`select_stopes_cvar` and :func:`select_stope_designs`.

    Examples
    --------
    >>> sel = mp.select_stope_designs_cvar(merged, econ, model, {"au": sims}, lambda_ev=0.0)  # doctest: +SKIP
    >>> sel.selected_designs, sel.cvar  # doctest: +SKIP
    """
    rules = _design_inputs(design_pool, econ, mip)
    rho, real, dom = _realisation_inputs(
        "select_stope_designs_cvar", rules, model_or_density, grade_realisations, domain
    )
    return _ext._select_stope_designs_cvar(
        design_pool,
        econ,
        rho,
        real,
        dom,
        mip,
        float(cure_lag_days),
        float(lambda_ev),
        float(alpha),
        float(probability_target),
        domain is not None or any(r.allowed_domains is not None for r in design_pool.rules),
        method,
        recourse,
    )


def stope_cvar_frontier(
    framework: _ext.StopeFramework,
    rules: _ext.StopeRules,
    pool: _ext.StopeCandidatePool,
    conflicts: _ext.ConflictGraph,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, Any],
    *,
    alpha: float = 0.10,
    probability_target: float = 0.0,
    max_points: int = 25,
    domain: Any = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: _ext.MipSettings | None = None,
    fractions: Mapping[int, tuple[Any, Any]] | None = None,
    cure_lag_days: float = 0.0,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
) -> tuple[_ext.StopeSelectionResult, ...]:
    """Expected value versus CVaR Pareto frontier of stope selections by the epsilon-constraint method.

    The first point maximizes expected value. Each next point maximizes expected value
    subject to ``CVaR_alpha >= eps_q``, with ``eps_q = CVaR(previous) + 1e-3 * Delta`` and
    ``Delta`` the CVaR range between the expected-value optimum and the CVaR optimum. The
    loop ends at the largest CVaR, when no selection meets the constraint, or after
    ``max_points`` points. Unlike a sweep of ``lambda_ev`` in :func:`select_stopes_cvar`, it
    finds non-dominated selections that lie inside the convex hull of the frontier.
    Non-dominated points closer than ``1e-3 * Delta`` in CVaR to the previous point can be
    skipped.

    Parameters
    ----------
    framework, rules, pool, conflicts, econ, model_or_density, grade_realisations
        As in :func:`select_stopes_cvar`.
    alpha
        Tail fraction in ``(0, 1]``.
    probability_target
        As in :func:`select_stopes_cvar`.
    max_points
        Largest number of points, in ``[1, 25]``.
    domain, level_opening_costs, mip, fractions, cure_lag_days
        As in :func:`select_stopes_cvar`. Each point is one MIP solve under ``mip``; pass
        ``rel_gap=0`` for exactly non-dominated points.
    method
        As in :func:`select_stopes_cvar`; with ``"benders"`` the CVaR floor of each point
        is the lower bound of the master's CVaR column.
    recourse
        As in :func:`select_stopes_cvar`. The frontier then trades the expected value and
        the CVaR of the routed values.

    Returns
    -------
    tuple of StopeSelectionResult
        The non-dominated selections by ascending ``cvar`` (so by descending
        ``expected_value``), each with reserves at the mean grade.

    Raises
    ------
    InvalidInput
        On ``max_points`` out of range or the errors of :func:`select_stopes_cvar`.

    Examples
    --------
    >>> front = mp.stope_cvar_frontier(fw, rules, pool, graph, econ, model, {"au": sims})  # doctest: +SKIP
    >>> [(p.expected_value, p.cvar) for p in front]  # doctest: +SKIP
    """
    _check_selection_args(framework, rules, pool, conflicts, econ, mip)
    rho, real, dom = _realisation_inputs(
        "stope_cvar_frontier", rules, model_or_density, grade_realisations, domain
    )
    costs = {int(k): float(v) for k, v in (level_opening_costs or {}).items()}
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points < 1:
        raise InvalidInput(f"max_points must be a positive integer; got {max_points!r}")
    return _ext._stope_cvar_frontier(
        framework,
        rules,
        pool,
        conflicts,
        econ,
        rho,
        real,
        dom,
        costs,
        mip,
        _dense_fractions(fractions),
        float(cure_lag_days),
        float(alpha),
        float(probability_target),
        int(max_points),
        domain is not None or rules.allowed_domains is not None,
        method,
        recourse,
    )


def _quantiles(quantiles: Any) -> np.ndarray:
    qs = floats(np.atleast_1d(np.asarray(quantiles)), "quantiles")
    if qs.ndim != 1:
        raise InvalidInput(f"quantiles must be 1D; got shape {qs.shape}")
    return qs


def solve_realisation_stopes(
    framework: _ext.StopeFramework,
    rules: _ext.StopeRules,
    pillars: _ext.PillarRules,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, Any],
    *,
    domain: Any = None,
    exclusion: Any = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: _ext.MipSettings | None = None,
    cure_lag_days: float = 0.0,
    quantiles: Any = (0.1, 0.5, 0.9),
) -> _ext.RealisationStopes:
    """Optimise one stope layout per grade realisation and count how often each block is mined.

    Realisation ``s`` runs :func:`generate_stope_candidates`, :func:`build_pillar_conflicts` and
    :func:`select_stopes` on its own density, grade and domain. Each layout is the exact
    selection for that realisation: it has its own candidate pool, MIP report and proven
    bound, and its reserves come from exact block fractions. Elkington and Santos (SMP2026
    proceedings, p254 to p256) run mineable shapes on every realisation this way and read
    the inventory by level, where their case study varies less than the stope outlines do.
    Use :func:`stope_risk_profile` to evaluate one fixed layout in every realisation.

    Parameters
    ----------
    framework, rules, econ
        As in :func:`generate_stope_candidates`.
    pillars
        The :class:`PillarRules` of :func:`build_pillar_conflicts`.
    model_or_density
        A ``__minetypes__`` ``block_model`` or ``grid``, a mapping with ``origin``,
        ``size``, ``count`` and ``columns``, or a density array in t/m3.
    grade_realisations
        Equally likely realisations keyed by grade attribute, as in
        :func:`select_stopes_cvar`: ``rules.grade_attr`` with shape ``(N, S)`` or ``(S, N)``,
        and an optional ``"density"`` key that names the density column or holds
        per-realisation densities.
    domain
        Domain column name, integer array of shape ``(N,)``, or integer array of shape
        ``(N, S)`` or ``(S, N)`` with one code per block and realisation. The candidates read
        it when you pass it or set ``rules.allowed_domains``. The ``by_domain`` reserves of each
        layout also read the model's ``domain`` column when there is one.
    exclusion
        As in :func:`generate_stope_candidates`, the same in every realisation.
    level_opening_costs, mip, cure_lag_days
        As in :func:`select_stopes`; every realisation uses the same settings.
    quantiles
        Strictly increasing levels in ``[0, 1]`` for the summary tables. The quantile at
        level ``q`` is the smallest total whose cumulative frequency reaches ``q`` (NumPy's
        ``inverted_cdf`` method).

    Returns
    -------
    RealisationStopes
        ``results`` (one :class:`StopeSelectionResult` per realisation),
        ``inclusion_probability`` per block, and the tables ``summary``, ``by_realisation``,
        ``level_summary`` and ``level_by_realisation`` with the diluted tonnes, metal and grade
        and the value of the layouts. The level rows add up to the whole layout in every
        realisation, and each layout's tonnes and metal balance against the blocks of its
        realisation.

    Raises
    ------
    InvalidInput
        On a shape mismatch, bad quantiles, or an error of the three functions above in one
        realisation (the message names the realisation).

    Examples
    --------
    >>> risk = mp.solve_realisation_stopes(fw, rules, pillars, econ, model, {"au": sims})  # doctest: +SKIP
    >>> risk.level_summary["diluted_tonnes_p10"]  # doctest: +SKIP
    >>> often = risk.inclusion_probability >= 0.8  # doctest: +SKIP
    """
    for name, value, cls in (
        ("framework", framework, _ext.StopeFramework),
        ("rules", rules, _ext.StopeRules),
        ("pillars", pillars, _ext.PillarRules),
        ("econ", econ, _ext.EconomicModel),
    ):
        if not isinstance(value, cls):
            raise InvalidInput(f"{name} must be a {cls.__name__}; got {type(value).__name__}")
    if mip is not None and not isinstance(mip, _ext.MipSettings):
        raise InvalidInput(f"mip must be a MipSettings; got {type(mip).__name__}")
    rho, real, dom = _realisation_inputs(
        "solve_realisation_stopes", rules, model_or_density, grade_realisations, domain
    )
    return _ext._solve_realisation_stopes(
        framework,
        rules,
        pillars,
        econ,
        rho,
        real,
        dom,
        _exclusion(model_or_density, exclusion, real.shape[0]),
        {int(k): float(v) for k, v in (level_opening_costs or {}).items()},
        mip,
        float(cure_lag_days),
        _quantiles(quantiles),
        domain is not None or rules.allowed_domains is not None,
    )


class StopeRiskProfile(NamedTuple):
    """The tables of :func:`stope_risk_profile`.

    Each summary table holds, for each of ``diluted_tonnes``, ``diluted_metal``,
    ``diluted_grade``, ``milled_tonnes``, ``milled_metal`` and ``value``, the columns
    ``<total>_mean``, ``<total>_min``, ``<total>_max`` and one ``<total>_p<percent>`` per
    quantile over the realisations. Each ``by_realisation`` table holds the six totals of every
    row in every realisation, keyed by ``realisation``.
    """

    summary: Table
    """One row per layout: ``layout`` and ``n_stopes``."""
    by_realisation: Table
    """One row per layout and realisation."""
    level_summary: Table
    """One row per layout and level: ``layout``, ``level`` and ``n_stopes``."""
    level_by_realisation: Table
    """One row per layout, level and realisation."""
    stope_summary: Table
    """One row per layout and stope: ``layout``, ``stope_id`` and ``level``."""
    stope_by_realisation: Table
    """One row per layout, stope and realisation."""


def stope_risk_profile(
    layouts: Any,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, Any],
    *,
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
    quantiles: Any = (0.1, 0.5, 0.9),
) -> StopeRiskProfile:
    """Total fixed stope layouts in every grade realisation, by stope, by level and overall.

    Each realisation cuts every stope of a layout out of its own density and grade with the
    stope's exact diluted block fractions, then routes it by ``recourse`` as
    :func:`select_stopes_cvar` does. Tonnes and metal are linear in the block attributes, so
    their mean over the realisations equals the layout's reserves on the mean density and the
    tonnage-weighted mean grade. With the ``recourse`` a CVaR layout was selected under, its
    ``value`` per realisation equals the ``scenario_values`` of that selection.

    Parameters
    ----------
    layouts
        A :class:`StopeSelectionResult`, a sequence of them, or a :class:`RealisationStopes`
        (one layout per realisation, for a cross-evaluation). The layouts share one block
        grid and one ``rules.grade_attr``. A layout selected with ``fractions`` is rejected,
        since the result does not keep them. A part of a :class:`StopeDesignSelection` counts
        its stopes alone, before design costs.
    econ
        The :class:`EconomicModel` that prices the stopes.
    model_or_density, grade_realisations
        As in :func:`select_stopes_cvar`: equally likely realisations of the grade, and of the
        density when the ``"density"`` key holds an ``(N, S)`` array.
    recourse
        Where each realisation sends a blasted stope, as in :func:`select_stopes_cvar`. The
        default mills every stope. The same rule applies to every layout; pass a layout's
        own ``recourse`` to reproduce its ``scenario_values``.
    quantiles
        As in :func:`solve_realisation_stopes`.

    Returns
    -------
    StopeRiskProfile
        ``summary`` and ``by_realisation`` for each whole layout, ``level_summary`` and
        ``level_by_realisation`` for its levels, ``stope_summary`` and ``stope_by_realisation``
        for its stopes. ``diluted_tonnes`` and ``diluted_metal`` count the rock blasted and
        ``milled_tonnes`` and ``milled_metal`` the part the realisation mills. A stope's
        ``value`` is net of ``rules.stope_development_cost`` and a level's value is also net
        of the opening cost the layout paid for it, so stopes add up to levels and levels to
        the layout in every realisation. ``diluted_grade`` is metal over tonnes in each
        realisation, and 0 where a row has no tonnes.

    Raises
    ------
    InvalidInput
        On no layout, layouts with different grade attributes, a layout selected with
        ``fractions``, a shape mismatch, bad quantiles, or the errors of
        :func:`select_stopes_cvar` for the realisations and the ``recourse`` (the message names
        the layout).

    Examples
    --------
    >>> prof = mp.stope_risk_profile(sel, econ, model, {"au": sims}, recourse=sel.recourse)  # doctest: +SKIP
    >>> prof.level_summary["diluted_tonnes_p10"]  # doctest: +SKIP
    """
    if isinstance(layouts, _ext.RealisationStopes):
        layouts = layouts.results
    elif isinstance(layouts, _ext.StopeSelectionResult):
        layouts = (layouts,)
    layouts = list(layouts)
    if not layouts or not all(isinstance(layout, _ext.StopeSelectionResult) for layout in layouts):
        raise InvalidInput(
            "layouts must be a StopeSelectionResult, a sequence of them, or a RealisationStopes"
        )
    if not isinstance(econ, _ext.EconomicModel):
        raise InvalidInput(f"econ must be an EconomicModel; got {type(econ).__name__}")
    if hasattr(type(model_or_density), "__minetypes__") or isinstance(model_or_density, Mapping):
        n = read_model(model_or_density).n
    else:
        n = np.asarray(model_or_density).size
    # The profile reads no domains; the placeholder keeps the reader off the model's column.
    rho, real, _ = _realisation_inputs(
        "stope_risk_profile",
        layouts[0].rules,
        model_or_density,
        grade_realisations,
        np.zeros(n, dtype=np.int32),
    )
    return StopeRiskProfile(
        *_ext._stope_risk_profile(layouts, econ, rho, real, recourse, _quantiles(quantiles))
    )


class Mesh:
    """Closed triangulated solid, protocol kind ``mesh``, with outward (counter-clockwise) faces."""

    __slots__ = ("_coords", "_crs", "_length_unit", "_triangles")

    def __init__(
        self, coords: Any, triangles: Any, *, crs: str | None = None, length_unit: str | None = None
    ) -> None:
        c = np.ascontiguousarray(coords, dtype=np.float64)
        t = np.ascontiguousarray(triangles, dtype=np.uint32)
        if c.ndim != 2 or c.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3:
            raise InvalidInput("coords and triangles must have shape (n, 3)")
        if t.size and int(t.max()) >= len(c):
            raise InvalidInput("triangles index a vertex that coords does not have")
        c.flags.writeable = False
        t.flags.writeable = False
        self._coords, self._triangles = c, t
        self._crs, self._length_unit = crs, length_unit

    @property
    def coords(self) -> np.ndarray:
        return self._coords

    @property
    def triangles(self) -> np.ndarray:
        return self._triangles

    @property
    def volume(self) -> float:
        """Enclosed volume by the divergence theorem."""
        a, b, c = (self._coords[self._triangles[:, k]] for k in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def __repr__(self) -> str:
        return f"Mesh({len(self._coords)} vertices, {len(self._triangles)} triangles)"

    def __minetypes__(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "kind": "mesh",
            "coords": self._coords,
            "triangles": self._triangles,
            "columns": {},
            "units": {},
            "categories": {},
            "vertex_columns": {},
            "vertex_units": {},
            "vertex_categories": {},
            "face_columns": {},
            "face_units": {},
            "face_categories": {},
            "crs": self._crs,
            "length_unit": self._length_unit,
        }


class Polylines:
    """3D strings, protocol kind ``polylines``: parts of vertices grouped into features."""

    __slots__ = (
        "_closed",
        "_columns",
        "_coords",
        "_crs",
        "_feature_offsets",
        "_length_unit",
        "_offsets",
        "_units",
    )

    def __init__(
        self,
        coords: Any,
        part_offsets: Any,
        *,
        feature_offsets: Any = None,
        closed: Any = None,
        columns: Mapping[str, Any] | None = None,
        units: Mapping[str, str] | None = None,
        crs: str | None = None,
        length_unit: str | None = None,
    ) -> None:
        c = np.ascontiguousarray(coords, dtype=np.float64)
        if c.ndim != 2 or c.shape[1] != 3 or not np.all(np.isfinite(c)):
            raise InvalidInput("coords must be finite with shape (V, 3)")
        off = np.ascontiguousarray(part_offsets, dtype=np.uint32)
        if (
            off.ndim != 1
            or len(off) < 1
            or off[0] != 0
            or off[-1] != len(c)
            or np.any(np.diff(off.astype(np.int64)) < 0)
        ):
            raise InvalidInput("part_offsets must run non-decreasing from 0 to the vertex count")
        n_parts = len(off) - 1
        feat = np.arange(n_parts + 1, dtype=np.uint32) if feature_offsets is None else feature_offsets
        feat = np.ascontiguousarray(feat, dtype=np.uint32)
        if (
            feat.ndim != 1
            or len(feat) < 1
            or feat[0] != 0
            or feat[-1] != n_parts
            or np.any(np.diff(feat.astype(np.int64)) < 0)
        ):
            raise InvalidInput("feature_offsets must run non-decreasing from 0 to the part count")
        shut = np.zeros(n_parts, dtype=bool) if closed is None else np.ascontiguousarray(closed, dtype=bool)
        if shut.shape != (n_parts,):
            raise InvalidInput(f"closed must have shape ({n_parts},)")
        sizes = np.diff(off.astype(np.int64))
        if np.any(sizes < np.where(shut, 3, 2)):
            raise InvalidInput("an open part needs 2 vertices and a closed part 3")
        cols = {}
        for name, values in (columns or {}).items():
            arr = np.ascontiguousarray(values)
            if arr.shape != (len(feat) - 1,):
                raise InvalidInput(f"feature column {name!r} must have one value per feature")
            arr.flags.writeable = False
            cols[str(name)] = arr
        for arr in (c, off, feat, shut):
            arr.flags.writeable = False
        self._coords, self._offsets, self._feature_offsets, self._closed = c, off, feat, shut
        self._columns, self._units = cols, dict(units or {})
        self._crs, self._length_unit = crs, length_unit

    @property
    def coords(self) -> np.ndarray:
        return self._coords

    @property
    def part_offsets(self) -> np.ndarray:
        return self._offsets

    @property
    def feature_offsets(self) -> np.ndarray:
        return self._feature_offsets

    @property
    def closed(self) -> np.ndarray:
        return self._closed

    @property
    def columns(self) -> dict[str, np.ndarray]:
        return dict(self._columns)

    def part(self, p: int) -> np.ndarray:
        """Vertices of part ``p``, shape ``(n, 3)``."""
        return self._coords[self._offsets[p] : self._offsets[p + 1]]

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __repr__(self) -> str:
        return f"Polylines({len(self)} parts, {len(self._coords)} vertices)"

    def __minetypes__(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "kind": "polylines",
            "coords": self._coords,
            "part_offsets": self._offsets,
            "feature_offsets": self._feature_offsets,
            "closed": self._closed,
            "columns": dict(self._columns),
            "units": dict(self._units),
            "categories": {},
            "vertex_columns": {},
            "vertex_units": {},
            "vertex_categories": {},
            "crs": self._crs,
            "length_unit": self._length_unit,
        }


def design_underground_development(
    framework: _ext.StopeFramework,
    selection: _ext.StopeSelectionResult,
    dev_rules: _ext.DevelopmentRules,
) -> _ext.DevelopmentLayout:
    """Lay out the decline, level crosscuts, and footwall ore drives of a stope selection.

    The decline is a chain of graded 3D Dubins legs from ``dev_rules.portal_pose`` to one
    waypoint per level with selected stopes, nearest level to the portal first. All
    waypoints share one plan point at the strike midpoint of the selected stopes, in the
    footwall, with heading along strike, and every leg puts its helical loops at the
    waypoint, turning toward the footwall, so the decline is a spiral whose loops lie on the
    far side of that point from the orebody. Each level gets a crosscut from its waypoint to
    a junction at the level's strike midpoint, and an ore drive from the junction to a line
    ``footwall_drive_offset_m`` beyond the most footwall-ward point of the level's stopes,
    then both ways along strike past every stope of the level. Centrelines run at the
    level's stope floor plus half the drive height.

    Junctions start at ``max(stope_standoff_m, footwall_drive_offset_m)`` from the level's
    stopes and the decline ``2 min_radius_m`` beyond the farthest junction; both move
    outward along the footwall normal until every sampled decline and crosscut point keeps
    ``stope_standoff_m`` from every selected stope solid (core plus skins, exact
    point-to-parallelepiped distances). Ore drives serve the stopes and are exempt.

    Parameters
    ----------
    framework
        The framework the selection was made on.
    selection
        A :class:`StopeSelectionResult` with at least one stope.
    dev_rules
        :class:`DevelopmentRules`.

    Returns
    -------
    DevelopmentLayout
        Segments and per-level tables, opening costs, the precedence network (decline legs
        in order, crosscut after its leg, ore drives after the crosscut, each stope after
        the drive pieces that pass it), centrelines, and tunnel solids.

    Raises
    ------
    InvalidInput
        When the selection is empty or made on another framework, or when no position keeps
        the standoff (for example a portal inside the keep-out zone).

    Examples
    --------
    >>> layout = mp.design_underground_development(fw, sel, dev_rules)  # doctest: +SKIP
    >>> layout.min_stope_clearance_m >= dev_rules.stope_standoff_m  # doctest: +SKIP
    True
    """
    for name, value, cls in (
        ("framework", framework, _ext.StopeFramework),
        ("selection", selection, _ext.StopeSelectionResult),
        ("dev_rules", dev_rules, _ext.DevelopmentRules),
    ):
        if not isinstance(value, cls):
            raise InvalidInput(f"{name} must be a {cls.__name__}; got {type(value).__name__}")
    return _ext._design_underground_development(framework, selection, dev_rules)


class FeedbackPass(NamedTuple):
    """One selection and layout of :func:`optimize_stopes_with_development`."""

    selected_ids: tuple[int, ...]
    level_opening_costs: dict[int, float]
    stope_value: float
    opening_cost: float
    net_value: float


class DevelopmentFeedback(NamedTuple):
    """Best selection and layout of the level-cost feedback loop, and every pass."""

    selection: _ext.StopeSelectionResult
    layout: _ext.DevelopmentLayout | None
    passes: tuple[FeedbackPass, ...]


def optimize_stopes_with_development(
    framework: _ext.StopeFramework,
    stope_rules: _ext.StopeRules,
    pool: _ext.StopeCandidatePool,
    conflicts: _ext.ConflictGraph,
    dev_rules: _ext.DevelopmentRules,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, Any] | None = None,
    *,
    domain: Any = None,
    max_iterations: int = 5,
    mip: _ext.MipSettings | None = None,
    fractions: Mapping[int, tuple[Any, Any]] | None = None,
    cure_lag_days: float = 0.0,
) -> DevelopmentFeedback:
    """Feed level development costs back into stope selection until the selection repeats.

    Pass 0 selects stopes with no level costs. Every pass lays out development for its
    selection, then merges that layout's opening costs (decline leg plus crosscut) into the
    running cost table, so a level keeps the last cost it was laid out with after it is
    dropped. The next pass selects with that table. The loop stops when a selection repeats
    an earlier one (converged, or a cycle) or after ``max_iterations`` re-selections, and
    returns the pass with the highest net value: selected candidate values minus the
    opening costs of its own layout (ties keep the earlier pass).

    Parameters
    ----------
    framework, stope_rules, pool, conflicts, econ, model_or_density, grades
        As in :func:`select_stopes`.
    dev_rules
        :class:`DevelopmentRules`.
    domain, mip, fractions, cure_lag_days
        Passed to :func:`select_stopes`.
    max_iterations
        Maximum number of re-selections after pass 0.

    Returns
    -------
    DevelopmentFeedback
        ``(selection, layout, passes)``: the best pass's selection and layout (None when
        nothing is selected) and a :class:`FeedbackPass` per laid-out selection.

    Examples
    --------
    >>> sel, layout, passes = mp.optimize_stopes_with_development(
    ...     fw, rules, pool, graph, dev_rules, econ, model)  # doctest: +SKIP
    """
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0:
        raise InvalidInput(f"max_iterations must be a non-negative integer; got {max_iterations!r}")
    if not isinstance(dev_rules, _ext.DevelopmentRules):
        raise InvalidInput(f"dev_rules must be a DevelopmentRules; got {type(dev_rules).__name__}")
    costs: dict[int, float] = {}
    seen: set[tuple[int, ...]] = set()
    passes: list[FeedbackPass] = []
    best: tuple[float, Any, Any] | None = None
    for _ in range(int(max_iterations) + 1):
        sel = select_stopes(
            framework,
            stope_rules,
            pool,
            conflicts,
            econ,
            model_or_density,
            grades,
            domain=domain,
            level_opening_costs=costs or None,
            mip=mip,
            fractions=fractions,
            cure_lag_days=cure_lag_days,
        )
        key = tuple(sorted(int(i) for i in sel.selected_ids))
        if key in seen:
            break
        seen.add(key)
        if not key:
            passes.append(FeedbackPass(key, dict(costs), 0.0, 0.0, 0.0))
            if best is None or best[0] < 0.0:
                best = (0.0, sel, None)
            break
        layout = design_underground_development(framework, sel, dev_rules)
        value = float(sum(c.value for c in sel.selected))
        opening = float(sum(layout.level_opening_costs.values()))
        passes.append(FeedbackPass(key, dict(costs), value, opening, value - opening))
        if best is None or value - opening > best[0]:
            best = (value - opening, sel, layout)
        costs = {**costs, **layout.level_opening_costs}
    assert best is not None
    return DevelopmentFeedback(best[1], best[2], tuple(passes))
