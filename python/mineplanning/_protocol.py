"""Block-model input from the __minetypes__ protocol or NumPy arrays, and table output."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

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


def _triple(d: Mapping[str, Any], key: str, default: Any = None) -> np.ndarray:
    if key not in d or d[key] is None:
        if default is None:
            raise InvalidInput(f"the block model has no {key!r}")
        return np.asarray(default, dtype=np.float64)
    value = np.asarray(d[key])
    if value.shape != (3,) or value.dtype.kind not in "iuf":
        raise InvalidInput(f"{key!r} must be 3 numbers; got {d[key]!r}")
    return value


def read_model(model: Any) -> Model:
    """Geometry and columns of a protocol block model or grid, or of a mapping of arrays."""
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
    if layout == "subblocked":
        raise InvalidInput("M1 reads regular and masked block models; regularise a sub-blocked model first")
    if layout not in ("regular", "masked"):
        raise InvalidInput(f"block model layout {layout!r} is not 'regular' or 'masked'")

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

    index = None
    if layout == "masked":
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
    return Model(grid, n, shape, d.get("columns") or {}, d.get("units") or {}, d.get("length_unit"))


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
) -> _ext.BlockValuation:
    """Route every block to its best destination and value it.

    Parameters
    ----------
    model
        A ``__minetypes__`` object of kind ``block_model`` (regular or masked) or
        ``grid``, or a mapping with ``origin``, ``size``, ``count`` and optional
        ``rotation``, ``index``, and ``columns``. Lengths are metres.
    econ
        The destinations.
    density
        Column name or array in t/m3. Zero or NaN marks air, which gets value 0
        and destination index -1.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``. A
        missing key reads the column of that name from ``model``.
    revenue_factor
        Multiplies revenue. None uses ``econ.revenue_factor``.

    Returns
    -------
    BlockValuation
        Value, destination index, tonnes, ore tonnes, and contained and
        recovered metal per block, in block order.
    """
    m = read_model(model)
    if m.length_unit not in (None, "m"):
        raise InvalidInput(
            f"evaluate_economics needs lengths in metres; the model's length_unit is {m.length_unit!r}"
        )
    if isinstance(density, str) and m.units.get(density) not in _TONNES_PER_M3:
        raise InvalidInput(f"density column {density!r} is in {m.units[density]!r}; pass t/m3")
    rho = floats(column(m, density, "density"), "density")
    given = dict(grades or {})
    needed = {d.grade_attr for d in econ.destinations if d.kind == "process"}
    cols = {
        name: floats(column(m, given.get(name, name), f"grade {name!r}"), f"grade {name!r}")
        for name in needed
    }
    return _ext._evaluate_economics(m.grid, econ, rho, cols, revenue_factor)


def _model_economics_inputs(
    model: Any,
    econ: _ext.EconomicModel,
    density: Any,
    grades: Mapping[str, Any] | None,
    caller: str,
) -> tuple[tuple[Any, ...], np.ndarray, dict[str, np.ndarray]]:
    m = read_model(model)
    if m.length_unit not in (None, "m"):
        raise InvalidInput(f"{caller} needs lengths in metres; the model's length_unit is {m.length_unit!r}")
    if isinstance(density, str) and m.units.get(density) not in _TONNES_PER_M3:
        raise InvalidInput(f"density column {density!r} is in {m.units[density]!r}; pass t/m3")
    rho = floats(column(m, density, "density"), "density")
    given = dict(grades or {})
    needed = {d.grade_attr for d in econ.destinations if d.kind == "process"}
    cols = {
        name: floats(column(m, given.get(name, name), f"grade {name!r}"), f"grade {name!r}")
        for name in needed
    }
    return m.grid, rho, cols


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
) -> _ext.PitResult:
    """Value every block at ``revenue_factor`` and solve the ultimate pit closure.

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
        Column name or array in t/m3. Zero or NaN marks air.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``. A
        missing key reads the column of that name from ``model``.
    revenue_factor
        Positive factor multiplying process destination revenues.
    rule
        Active-root selection rule: ``"race"``, ``"highest_label"``, or
        ``"lowest_label"``.

    Returns
    -------
    PitResult
        Closure mask, rock/ore/waste tonnages, stripping ratio, total value,
        per-block destination index, and solver record.
    """
    grid, rho, cols = _model_economics_inputs(model, econ, density, grades, "solve_ultimate_pit")
    return _ext._solve_ultimate_pit(
        grid,
        graph,
        econ,
        rho,
        cols,
        revenue_factor=float(revenue_factor),
        rule=rule,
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
) -> _ext.NestedShellsResult:
    """Solve nested pit shells across an increasing or decreasing sequence of revenue factors.

    Parameters
    ----------
    model
        As in :func:`solve_ultimate_pit`.
    graph
        Precedence graph over the blocks of ``model``.
    econ
        Economic model with waste and process destinations.
    density
        Column name or array in t/m3. Zero or NaN marks air.
    grades
        Grade arrays keyed by each process destination's ``grade_attr``.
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

    Returns
    -------
    NestedShellsResult
        Revenue factors, tuple of ``PitResult`` shells, and ``shell_of_block``
        index array (``0..m-1``, or ``-1`` if unmined).
    """
    grid, rho, cols = _model_economics_inputs(model, econ, density, grades, "solve_nested_shells")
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
    )


def build_slope_precedence(
    model: Any,
    slopes: _ext.SlopeSectorTable,
    *,
    domain: Any = "domain",
    max_bench_span: int = 8,
    density: Any = "density",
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
        closer, since a one-bench cone on a cubic grid is a 45 degree octagon.
    density
        Column name, array, or None. Zero or NaN marks air: air blocks get no
        arcs and no block depends on them.
    use_ramp_allowance
        Use each row's flatter ramp allowance angle where it has one.
    reduce
        Drop arcs implied by other arcs. The closure of any set is unchanged.
    memory_budget_bytes
        Upper bound on the graph's estimated size. None uses 70% of available RAM.

    Returns
    -------
    PrecedenceGraph
        Checked acyclic with Tarjan's strongly connected components.
    """
    m = read_model(model)
    dom = codes(column(m, domain, "domain"), "domain")
    rho = None if density is None else floats(column(m, density, "density"), "density")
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
        int(max_bench_span),
        bool(use_ramp_allowance),
        bool(reduce),
        memory_budget_bytes,
    )


def generate_stope_candidates(
    framework: _ext.StopeFramework,
    rules: _ext.StopeRules,
    econ: _ext.EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, Any] | None = None,
    *,
    domain: Any = None,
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
        wall-step continuity limit, and objective mode.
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

    given = dict(grades or {})
    attr = rules.grade_attr

    if hasattr(type(model_or_density), "__minetypes__") or isinstance(model_or_density, Mapping):
        m = read_model(model_or_density)
        if m.length_unit not in (None, "m"):
            raise InvalidInput(
                f"generate_stope_candidates needs lengths in metres; the model's length_unit is {m.length_unit!r}"
            )
        dens = given.pop("density", "density")
        if isinstance(dens, str) and m.units.get(dens) not in _TONNES_PER_M3:
            raise InvalidInput(f"density column {dens!r} is in {m.units[dens]!r}; pass t/m3")
        rho = floats(column(m, dens, "density"), "density")
        grade_col = floats(column(m, given.get(attr, attr), f"grade {attr!r}"), f"grade {attr!r}")
        cols = {attr: grade_col}
        if domain is not None:
            dom = codes(column(m, domain, "domain"), "domain")
        elif rules.allowed_domains is not None:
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

    return _ext._generate_stope_candidates(framework, rules, econ, rho, cols, dom)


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
