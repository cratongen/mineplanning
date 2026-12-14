"""Parametric pit and dump design and shell-versus-design reconciliation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from mineplanning import _mineplanning as _ext
from mineplanning._protocol import (
    Mesh,
    Polylines,
    Table,
    _economics_inputs,
    codes,
    column,
    read_model,
)
from mineplanning.errors import InvalidInput

_QUANTITIES = ("tonnes", "ore_tonnes", "waste_tonnes", "contained_metal", "value")


def _shell_mask(m: Any, shell: Any) -> np.ndarray:
    if isinstance(shell, _ext.PitResult):
        shell = shell.mask
    arr = column(m, shell, "shell")
    if arr.dtype.kind != "b":
        if arr.dtype.kind not in "iu" or (arr.size and not np.isin(arr, (0, 1)).all()):
            raise InvalidInput("shell must be a boolean mask (or 0/1 integers) or a PitResult")
        arr = arr.astype(bool)
    return np.ascontiguousarray(arr, dtype=bool)


def _topography(obj: Any, what: str = "topography") -> tuple[np.ndarray, np.ndarray] | None:
    """Vertices and triangles of a protocol ``mesh`` (or ``None``)."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        d = obj
    elif hasattr(obj, "__minetypes__"):
        d = obj.__minetypes__()
    else:
        raise InvalidInput(f"{what} must be a protocol mesh; got {type(obj).__name__}")
    if d.get("kind") != "mesh":
        raise InvalidInput(f"{what} of kind {d.get('kind')!r} is not a mesh")
    unit = d.get("length_unit")
    if unit not in (None, "m"):
        raise InvalidInput(f"{what} lengths must be in metres; got {unit!r}")
    v = np.ascontiguousarray(d["coords"], dtype=np.float64)
    t = np.ascontiguousarray(d["triangles"], dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3:
        raise InvalidInput(f"{what} needs (n, 3) coordinates and (m, 3) triangles")
    return v, t


def _ray_hit(ring: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """Distance from ``c`` along unit ``d`` to the first crossing of the closed ring."""
    a = ring[:, :2]
    e = np.roll(a, -1, axis=0) - a
    w = a - c
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    ok = np.abs(den) > 1e-12
    safe = np.where(ok, den, 1.0)
    t = np.where(ok, (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / safe, np.inf)
    u = np.where(ok, (w[:, 0] * d[1] - w[:, 1] * d[0]) / safe, -1.0)
    hit = ok & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
    if not hit.any():
        raise InvalidInput("a sector ray does not cross the pit strings")
    return float(t[hit].min())


def _centroid(ring: np.ndarray) -> np.ndarray:
    p = ring[:, :2] - ring[0, :2]
    q = np.roll(p, -1, axis=0)
    c = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    a = c.sum()
    if abs(a) < 1e-300:
        return ring[0, :2].copy()
    s = np.array([((p[:, 0] + q[:, 0]) * c).sum(), ((p[:, 1] + q[:, 1]) * c).sum()])
    return ring[0, :2] + s / (3.0 * a)


class PitReconciliation(NamedTuple):
    """Shell-versus-design reconciliation of one design.

    Attributes
    ----------
    by_bench : Table
        One row per bench slab with shell or design rock.
    summary : Table
        One row per quantity.
    sectors : Table
        Achieved overall slope angle per wall sector (see :meth:`DesignedPit.sector_osa`).
    """

    by_bench: Table
    summary: Table
    sectors: Table


def _layer_of_block(grid: tuple[Any, ...], n: int) -> np.ndarray:
    count, index = grid[2], grid[4]
    node = np.arange(n, dtype=np.int64) if index is None else index.astype(np.int64)
    return node // (int(count[0]) * int(count[1]))


class DesignedPit:
    """A pit designed around a target shell: bench strings, ramp, validation, and fractions.

    Built by :func:`design_pit` or :func:`replay_pit_design`. Pit design objects are
    immutable; the edit methods return a new design rebuilt from the recorded inputs.
    """

    __slots__ = ("_core", "_inputs")

    def __init__(self, core: Any, inputs: dict[str, Any] | None) -> None:
        self._core = core
        self._inputs = inputs

    @property
    def floor_elevation_m(self) -> float:
        """Elevation of the bench 0 toe (the floor)."""
        return self._core.floor_elevation

    @property
    def floor_layer(self) -> int:
        """Block layer index ``iz`` of bench 0."""
        return self._core.floor_layer

    @property
    def bench_height_m(self) -> float:
        return self._core.bench_height

    @property
    def n_benches(self) -> int:
        return self._core.n_benches

    @property
    def strings(self) -> list[_ext.BenchString]:
        """Toe and crest strings, bench by bench from the floor up."""
        return self._core.strings

    def string(self, bench: int, kind: str, ring: int = 0) -> _ext.BenchString:
        """The ``kind`` (``"toe"`` or ``"crest"``) string of ``bench``; ring 0 is the main ring."""
        for s in self._core.strings:
            if s.bench == bench and s.kind == kind and s.ring == ring:
                return s
        raise InvalidInput(f"bench {bench} has no {kind} ring {ring}")

    @property
    def clipped_strings(self) -> list[_ext.BenchString]:
        """Toe and crest regions cut to the ground above their elevation (empty without topography).

        Each bench string is intersected with the plan region where the topography stands
        at or above the string elevation, so a ring follows the designed string below the
        ground and the topography contour where the string daylights.
        """
        return self._core.clipped_strings

    @property
    def daylight(self) -> list[np.ndarray]:
        """Closed ``(n, 3)`` loops where the pit walls meet the topography (in-house clipper)."""
        if not self._core.recipe.has_topography:
            raise InvalidInput("the design has no topography")
        return self._core.void()[2]

    @property
    def ramp(self) -> Table:
        """Ramp stations: chainage, centreline and road-edge positions, width, radius, gradients.

        ``ramp`` is the ramp index (rule order), ``switchback`` marks stations on a switchback
        turn, and ``exit`` the stations of the exit road (flat at the rim, or on the
        ground with a topography).
        """
        cols = self._core.ramp_columns
        units = {k: "m" for k in ("chainage_m", "x", "y", "z", "width_m", "radius_m")}
        return Table(cols, units=units)

    @property
    def validation(self) -> list[tuple[str, str]]:
        """Findings as ``(severity, message)``; severity is error, warning, or info."""
        return self._core.findings

    @property
    def is_valid(self) -> bool:
        """True when the validator reports no error."""
        return not any(sev == "error" for sev, _ in self._core.findings)

    @property
    def recipe(self) -> _ext.DesignRecipe:
        return self._core.recipe

    @property
    def ramp_passes(self) -> int:
        """Ramp traces run to land the ramp exit (0 when replayed or without a ramp)."""
        return self._core.ramp_passes

    @property
    def block_fractions(self) -> np.ndarray:
        """Fraction of each block inside the design.

        The design inside bench ``k`` is the vertical prism of its mid-height section. A
        block's fraction is the share of its plan area inside that section, summed over the
        bench slabs the block crosses with the share of its height on each slab as weight.
        """
        return self._core.fractions

    @property
    def block_fractions_no_ramp(self) -> np.ndarray:
        """As :attr:`block_fractions` for the same floor and walls without the ramp."""
        return self._core.fractions_no_ramp

    @property
    def bench_of_block(self) -> np.ndarray:
        """Design bench of each block's centre, -1 outside the designed benches."""
        return self._core.bench_of_block

    @property
    def sections(self) -> list[tuple[np.ndarray, ...]]:
        """Mid-height plan section of each bench: rings, outer counter-clockwise."""
        return self._core.sections

    def to_polylines(self) -> Polylines:
        """All toe and crest strings as closed 3D parts, protocol kind ``polylines``."""
        return _strings_polylines(self._core.strings)

    def ramp_centreline(self) -> Polylines:
        """The ramp centrelines, one open 3D part per ramp in rule order (empty design raises)."""
        cols = self._core.ramp_columns
        if len(cols["x"]) < 2:
            raise InvalidInput("the design has no ramp")
        xyz = np.column_stack([cols["x"], cols["y"], cols["z"]])
        ramp = np.asarray(cols["ramp"])
        starts = np.flatnonzero(np.r_[True, ramp[1:] != ramp[:-1]])
        return Polylines(xyz, [*starts.tolist(), len(xyz)], length_unit="m")

    def to_surface(self, *, clip_to_topography: bool = True, engine: str = "auto") -> Mesh:
        """Closed triangulated solid of the pit void, protocol kind ``mesh``.

        The floor, every bench face and berm, the graded ramp road, and a flat cap at the
        top crest elevation, with outward faces. Both road edges of every ramp are
        constrained edges: each station of the road is a mesh vertex at its station
        elevation, and each station interval is triangulated on its own, so the mesh
        follows the road gradient. Where a road strip crosses the toe and crest strings
        the road wins, and a vertical cut wall closes the solid where the road runs
        below the rim. The rest of the plan is a constrained Delaunay triangulation of
        the faces between strings and road edges. Where the inside edge of a tight
        turn (tighter than half the road width at station scale) steps back and
        crosses itself, the loop is cut out at the crossing, and the cross-sections of
        the stations in the loop end on the crossing vertex, so every segment of both
        trimmed edges is a constrained edge. Its volume is the excavated void below
        the cap. Clipped to a topography, sheets of the void that touch along an edge
        or at a vertex get separate vertices there, so the void is a closed 2-manifold.

        Parameters
        ----------
        clip_to_topography
            With a design topography, cut the solid at the ground and keep the part below
            it (the void that is mined). Ignored without a topography.
        engine
            ``"wireframes"`` clips with ``wireframes.Mesh.clip_by_surface``, ``"in-house"``
            with mineplanning's own triangle clipper, and ``"auto"`` uses wireframes when
            it can be imported.

        Raises
        ------
        InvalidInput
            For an unknown engine, or ``engine="wireframes"`` without the package.
        SolverError
            When strings touch, a ramp road overlaps itself or another ramp in plan, or
            the cap stands below the ground.
        """
        if engine not in ("auto", "wireframes", "in-house"):
            raise InvalidInput(f"engine must be 'auto', 'wireframes', or 'in-house'; got {engine!r}")
        topo = self._topography_mesh()
        if not clip_to_topography or topo is None:
            coords, tris = self._core.surface()
            return Mesh(coords, tris, length_unit="m")
        wf = None
        if engine != "in-house":
            try:
                import wireframes as wf  # type: ignore[import-not-found,no-redef]
            except ImportError:
                if engine == "wireframes":
                    raise InvalidInput("engine='wireframes' needs the wireframes package") from None
        if wf is None:
            coords, tris, _ = self._core.void()
            return Mesh(coords, tris, length_unit="m")
        coords, tris = self._core.surface()
        solid = wf.Mesh.from_minetypes(Mesh(coords, tris, length_unit="m"))
        below, _ = solid.clip_by_surface(wf.Mesh.from_minetypes(topo))
        d = below.__minetypes__()
        return Mesh(np.asarray(d["coords"]), np.asarray(d["triangles"]), length_unit="m")

    def _topography_mesh(self) -> Mesh | None:
        t = json.loads(self._core.recipe.to_json())["params"].get("topography")
        if t is None:
            return None
        return Mesh(
            np.asarray(t["vertices"], dtype=np.float64),
            np.asarray(t["triangles"], dtype=np.int64),
            length_unit="m",
        )

    def sector_osa(self, azimuths_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0)) -> Table:
        """Achieved overall slope angle on rays from the floor centroid.

        Along each azimuth (degrees clockwise from north) the ray from the centroid of the
        bench 0 toe crosses the bench 0 toe at ``toe_distance_m`` and the top crest at
        ``crest_distance_m``; ``osa_deg = atan(height_m / (crest - toe))`` with ``height_m``
        from the floor to the top crest. A ray across the ramp reports the flatter angle
        the ramp makes.

        Returns
        -------
        Table
            ``azimuth_deg``, ``toe_distance_m``, ``crest_distance_m``, ``height_m``, ``osa_deg``.
        """
        toe = self.string(0, "toe").coords
        top = self.string(self.n_benches - 1, "crest")
        crest = top.coords
        c = _centroid(toe)
        height = top.elevation_m - self.floor_elevation_m
        az = np.asarray(azimuths_deg, dtype=np.float64)
        td, cd = [], []
        for a in az:
            d = np.array([np.sin(np.radians(a)), np.cos(np.radians(a))])
            td.append(_ray_hit(toe, c, d))
            cd.append(_ray_hit(crest, c, d))
        t, k = np.asarray(td), np.asarray(cd)
        return Table(
            {
                "azimuth_deg": az,
                "toe_distance_m": t,
                "crest_distance_m": k,
                "height_m": np.full(len(az), height),
                "osa_deg": np.degrees(np.arctan2(height, k - t)),
            },
            units={"toe_distance_m": "m", "crest_distance_m": "m", "height_m": "m"},
        )

    def reconcile(
        self,
        model: Any,
        econ: _ext.EconomicModel,
        *,
        density: Any = "density",
        grades: Mapping[str, Any] | None = None,
        revenue_factor: float | None = None,
        sector_azimuths_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
    ) -> PitReconciliation:
        """Tonnes, ore, waste, metal, and value of the shell against the design.

        Each block counts in the shell with weight 1 when it is in the target shell; in the
        design with its :attr:`block_fractions`; and in the no-ramp design with
        :attr:`block_fractions_no_ramp`. ``delta_discretization = no_ramp - shell`` and
        ``delta_ramp = design - no_ramp``, so ``shell + delta_discretization + delta_ramp``
        equals ``design`` on every row.

        A bench is the vertical prism of its mid-height section. When the block height is
        not the bench height, a block crosses several bench slabs: it counts on each with
        the share of its height on that slab, times the share of its plan footprint inside
        that bench's section in the design and no-ramp weights, so the bench rows of every
        quantity add up to the totals. Blocks aligned with the benches give one slab each.

        A sub-blocked model on the same parent grid (layout ``subblocked`` with ``parent``,
        ``offset`` and ``scale``) is read sub-block by sub-block. A sub-block counts in the
        shell when its parent cell does, and in each design with the share of its plan
        footprint inside the section of each bench slab it crosses, as for
        :attr:`block_fractions`. It is routed and valued at its own volume and centroid
        elevation. Sub-blocks that carry their parent cell's density and grade give the
        parent model's tonnes and metal to a relative 1e-9.

        Parameters
        ----------
        model
            The block model the pit was designed on, or a sub-blocked model on its grid.
        econ
            Economic model that routes and values the blocks.
        density, grades, revenue_factor
            As in :func:`evaluate_economics`.

        Returns
        -------
        PitReconciliation
            ``(by_bench, summary, sectors)``; ``sectors`` is :meth:`sector_osa` on
            ``sector_azimuths_deg``. ``by_bench`` has a row per bench slab that holds shell
            or design rock (bench index relative to the design floor, negative below it, and
            ``elevation`` its bottom) with
            ``<quantity>_<shell|no_ramp|design|delta_discretization|delta_ramp>`` columns;
            ``summary`` has one row per quantity.
        """
        if self._inputs is None:
            raise InvalidInput("reconcile needs the design inputs; rebuild it with replay_pit_design")
        inp = self._inputs
        m = read_model(model, subblocked=True)
        if m.sub is not None:
            if tuple(m.grid[:4]) != tuple(inp["grid"][:4]):
                raise InvalidInput(
                    "the sub-blocked model's parent grid is not the grid the pit was designed on"
                )
            parent = m.sub[0].astype(np.int64)
            node = parent
            if inp["grid"][4] is not None:
                index = np.asarray(inp["grid"][4], dtype=np.int64)
                node = np.minimum(np.searchsorted(index, parent), max(len(index) - 1, 0))
                if len(parent) and not np.array_equal(index[node], parent):
                    raise InvalidInput(
                        "every sub-block's parent cell must be a block of the model the pit was designed on"
                    )
            _, rho, cols = _economics_inputs(m, econ, density, grades, "reconcile")
            bv = _ext._evaluate_subblock_economics(m.grid, econ, m.sub, rho, cols, revenue_factor)
            shell = inp["shell"][node]
            item, bench, height, design, no_ramp = self._core.bench_shares(inp["grid"], m.sub)
        else:
            if m.n != len(self._core.fractions):
                raise InvalidInput(
                    f"the design covers {len(self._core.fractions)} blocks; the model has {m.n}"
                )
            bv = _ext_eval(model, econ, density, grades, revenue_factor)
            shell = inp["shell"]
            item, bench, height, design, no_ramp = self._core.bench_shares(inp["grid"])
        weights = {
            "shell": shell[item] * height,
            "no_ramp": height * no_ramp,
            "design": height * design,
        }
        tonnes = np.asarray(bv.tonnes)
        ore = np.asarray(bv.ore_tonnes)
        per = {
            "tonnes": tonnes,
            "ore_tonnes": ore,
            "waste_tonnes": tonnes - ore,
            "contained_metal": np.asarray(bv.contained_metal),
            "value": np.asarray(bv.value),
        }
        held = (weights["shell"] > 0) | (weights["design"] > 0) | (weights["no_ramp"] > 0)
        benches = np.unique(bench[held])
        pos = np.searchsorted(benches, bench[held])
        cols: dict[str, np.ndarray] = {
            "bench": benches.astype(np.int32),
            "elevation": self.floor_elevation_m + benches * self.bench_height_m,
        }
        summary: dict[str, list[float]] = {k: [] for k in ("shell", "no_ramp", "design")}
        for q in _QUANTITIES:
            pq = per[q][item]
            for w, wv in weights.items():
                cols[f"{q}_{w}"] = np.bincount(pos, weights=(pq * wv)[held], minlength=len(benches))
                summary[w].append(float(np.sum(pq * wv)))
            cols[f"{q}_delta_discretization"] = cols[f"{q}_no_ramp"] - cols[f"{q}_shell"]
            cols[f"{q}_delta_ramp"] = cols[f"{q}_design"] - cols[f"{q}_no_ramp"]
        s = {k: np.asarray(v) for k, v in summary.items()}
        summary_table = Table(
            {
                "quantity": np.asarray(_QUANTITIES),
                "shell": s["shell"],
                "no_ramp": s["no_ramp"],
                "design": s["design"],
                "delta_discretization": s["no_ramp"] - s["shell"],
                "delta_ramp": s["design"] - s["no_ramp"],
            }
        )
        return PitReconciliation(
            Table(cols, units={"elevation": "m"}), summary_table, self.sector_osa(sector_azimuths_deg)
        )

    def ramp_slice_volumes(self) -> np.ndarray:
        """Volume the ramps add on each bench, from the bench sections alone.

        Bench ``k`` adds ``H (area(section_k) - area(no_ramp_section_k))`` cubic metres: the
        bench-slice difference between the design and the same design without ramps, with
        no block model involved. Where the block model covers the benches, the blocks
        weighted by ``block_fractions - block_fractions_no_ramp`` hold the same volume.
        These are the volumes :func:`ramp_volume_pappus` takes for switchbacks and
        overlapping runs.

        Returns
        -------
        numpy.ndarray
            One volume per bench, in cubic metres.

        Raises
        ------
        InvalidInput
            For a design loaded from a JSON that predates the stored no-ramp sections.
        """
        return self._core.ramp_slice_volumes()

    def _rebuild(self, pins: list[Any], overrides: list[Any]) -> DesignedPit:
        if self._inputs is None:
            raise InvalidInput(
                "this design was loaded from JSON without its inputs; rebuild it with replay_pit_design"
            )
        inp = dict(self._inputs, pins=pins, overrides=overrides)
        return DesignedPit(_run(inp, anchors=self.recipe.ramp_anchors_rad), inp)

    def with_pinned_vertices(self, bench: int, kind: str, indices: Sequence[int], coords: Any) -> DesignedPit:
        """A new design with vertices of one bench's main string moved to fixed plan positions.

        The pins are recorded in the recipe and replayed; benches above the pinned one are
        projected from the pinned string.

        Parameters
        ----------
        bench
            Bench index (0 is the floor).
        kind
            ``"toe"`` or ``"crest"``.
        indices
            Vertex indices on the bench's main string (ring 0) of this design.
        coords
            New plan positions, shape ``(k, 2)`` or ``(k, 3)``; a z column must match the
            string elevation.
        """
        if kind not in ("toe", "crest"):
            raise InvalidInput(f"kind must be 'toe' or 'crest'; got {kind!r}")
        c = np.asarray(coords, dtype=np.float64)
        idx = [int(i) for i in indices]
        if c.ndim != 2 or c.shape[1] not in (2, 3) or len(c) != len(idx):
            raise InvalidInput("coords needs one (x, y) or (x, y, z) row per index")
        if c.shape[1] == 3:
            z = self.string(bench, kind).elevation_m
            if not np.allclose(c[:, 2], z, rtol=0, atol=1e-6):
                raise InvalidInput(f"pinned z must equal the {kind} elevation {z} of bench {bench}")
        pin = (int(bench), kind, idx, [(float(x), float(y)) for x, y in c[:, :2]])
        return self._rebuild([*self._inputs["pins"], pin] if self._inputs else [], self._ov())

    def with_segment_override(
        self,
        bench: int,
        segment: int,
        *,
        face_angle_deg: float | None = None,
        berm_width_m: float | None = None,
    ) -> DesignedPit:
        """A new design with one segment's face angle (toe) or berm width (crest) overridden.

        A face steeper than the slope table, or a berm below its minimum, is kept and
        reported as a validation error.
        """
        if face_angle_deg is None and berm_width_m is None:
            raise InvalidInput("give face_angle_deg or berm_width_m")
        ov = (int(bench), int(segment), face_angle_deg, berm_width_m)
        return self._rebuild(list(self._inputs["pins"]) if self._inputs else [], [*self._ov(), ov])

    def _ov(self) -> list[Any]:
        return list(self._inputs["overrides"]) if self._inputs else []

    def to_json(self) -> str:
        """Strings, ramp, sections, fractions, validation, and recipe (not the block model)."""
        return self._core.to_json()

    @staticmethod
    def from_json(json_str: str) -> DesignedPit:
        """Load a design. Edits and reconciliation need :func:`replay_pit_design` instead."""
        return DesignedPit(_ext._PitDesignCore.from_json(json_str), None)

    def __getstate__(self) -> tuple[str, dict[str, Any] | None]:
        return (self._core.to_json(), self._inputs)

    def __setstate__(self, state: tuple[str, dict[str, Any] | None]) -> None:
        self._core = _ext._PitDesignCore.from_json(state[0])
        self._inputs = state[1]

    def __repr__(self) -> str:
        errors = sum(sev == "error" for sev, _ in self.validation)
        return (
            f"DesignedPit({self.n_benches} benches, floor {self.floor_elevation_m} m, "
            f"{len(self.ramp)} ramp stations, {errors} validation errors)"
        )


def _ext_eval(model: Any, econ: Any, density: Any, grades: Any, revenue_factor: Any) -> Any:
    from mineplanning._protocol import evaluate_economics

    return evaluate_economics(model, econ, density, grades, revenue_factor=revenue_factor)


def _strings_polylines(strings: Sequence[_ext.BenchString]) -> Polylines:
    coords = [s.coords for s in strings]
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in coords])]).astype(np.uint32)
    return Polylines(
        np.concatenate(coords) if coords else np.zeros((0, 3)),
        offsets,
        closed=np.ones(len(strings), dtype=bool),
        columns={
            "bench": np.asarray([s.bench for s in strings], dtype=np.int32),
            "kind": np.asarray([s.kind for s in strings]),
            "ring": np.asarray([s.ring for s in strings], dtype=np.int32),
            "elevation": np.asarray([s.elevation_m for s in strings], dtype=np.float64),
        },
        units={"elevation": "m"},
        length_unit="m",
    )


def _run(inp: dict[str, Any], anchors: Sequence[float] | None) -> Any:
    return _ext._design_pit(
        inp["grid"],
        inp["domain"],
        inp["shell"],
        inp["slopes"],
        min_floor_width_m=inp["min_floor_width_m"],
        smoothing_radius_m=inp["smoothing_radius_m"],
        arc_step_deg=inp["arc_step_deg"],
        ramps=list(inp["ramps"]),
        pins=list(inp["pins"]),
        overrides=list(inp["overrides"]),
        anchors=None if anchors is None else [float(a) for a in anchors],
        topography=inp.get("topography"),
    )


def _design_inputs(model: Any, slopes: Any, domain: Any, caller: str) -> tuple[Any, Any, np.ndarray]:
    if not isinstance(slopes, _ext.SlopeSectorTable):
        raise InvalidInput(f"slopes must be a SlopeSectorTable; got {type(slopes).__name__}")
    m = read_model(model)
    if m.length_unit not in (None, "m"):
        raise InvalidInput(f"{caller} needs lengths in metres; the model's length_unit is {m.length_unit!r}")
    if any(r != 0.0 for r in m.grid[3]):
        raise InvalidInput(f"{caller} needs an unrotated block model")
    return m, m.grid, codes(column(m, domain, "domain"), "domain")


def design_pit(
    model: Any,
    shell: Any,
    slopes: _ext.SlopeSectorTable,
    *,
    domain: Any = "domain",
    ramps: Sequence[_ext.RampRule] = (),
    min_floor_width_m: float = 20.0,
    smoothing_radius_m: float = 0.0,
    arc_step_deg: float = 5.0,
    topography: Any = None,
) -> DesignedPit:
    """Design benches, berms, and haul ramps around a target shell.

    The floor is the lowest block layer of the shell whose footprint survives an opening
    by ``max(min_floor_width_m / 2, smoothing_radius_m)`` and a closing by
    ``smoothing_radius_m`` (round joins). The bench height ``H`` is the slope table's when
    all its rows share one, else the block height. Bench ``k`` spans ``floor + k H`` to
    ``floor + (k + 1) H`` (block layer ``floor_layer + k`` when ``H`` is the block height).
    Its toe is the previous crest offset outward by the slope-table berm width of each
    segment (round joins), united with the smoothed shell footprint of the block layers the
    bench overlaps and the ramp cut; its crest is the toe offset outward by
    ``H cot(face angle)`` of each segment (mitre joins). Strings are split
    where the wall-rock domain changes; each segment takes the face angle and berm of its
    domain and outward azimuth from ``slopes``.

    Each ramp starts on the floor and climbs one bench per run between the current bench
    and the next crest, keeping both road edges and the centreline at or below
    ``max_gradient``. At the end of a bench leg that sweeps past the rule's next switchback
    azimuth it reverses with a planar Dubins U-turn of radius ``switchback_radius_m`` (flat,
    or graded on the shorter road edge), whose pad is cut into the next bench. Without a
    topography the ramp leaves the top bench through a flat Dubins exit connector that
    ends on the exit point with the exit azimuth; its floor anchor is retraced (at most 12
    passes) until the in-pit end lands within 0.5 m of the rim point with the shortest
    connector. The resolved anchors are recorded in the recipe.

    With a ``topography`` the benches continue above the shell until the whole crest
    (ramp cuts included) stands above the ground; bench sections and block fractions are
    cut to the ground, each ramp stops where its centreline meets the ground (the retrace
    aims that point at the exit point) and continues on an exit road whose stations lie on
    the ground and that ends on the exit pose, :attr:`DesignedPit.clipped_strings` holds the
    strings cut at the daylight line, and :meth:`DesignedPit.to_surface` returns the void
    below the ground.

    Parameters
    ----------
    model
        A protocol block model or mapping, unrotated, in metres.
    shell
        Boolean mask of the target shell blocks, or a :class:`PitResult`.
    slopes
        Slope-sector table. Every domain on a wall needs a row. When the rows disagree on
        the bench height, each wall domain's bench height must equal the block height.
    domain
        Column name or integer codes of the geotechnical domain.
    ramps
        Any number of :class:`RampRule` objects, one ramp each. Stations of different
        ramps, or of one ramp beyond a switchback's reach, that share road in plan at
        different elevations are reported as validation errors.
    min_floor_width_m
        Narrowest floor a mining fleet works.
    smoothing_radius_m
        Opening and closing radius applied to every shell footprint.
    arc_step_deg
        Largest turn of one piece of a round join.
    topography
        Optional ground surface, a protocol ``mesh`` in metres that is a height field (no
        two triangles overlap in plan, none vertical). It is recorded in the recipe.

    Returns
    -------
    DesignedPit
        Strings, ramp, validation report, block fractions, and recipe.

    Raises
    ------
    InvalidInput
        For a rotated model, a missing domain or slope row, or a wall domain whose bench
        height differs from the design bench height.
    SolverError
        When no shell layer is wide enough for the floor, a ramp guide or switchback lane
        vanishes, a graded switchback climbs a full bench, or (with a topography) the walls
        reach the top of the block model before they daylight.

    Examples
    --------
    >>> pit = mp.design_pit(model, shell_mask, slopes, ramps=[ramp])  # doctest: +SKIP
    >>> pit.is_valid  # doctest: +SKIP
    True
    """
    m, grid, dom = _design_inputs(model, slopes, domain, "design_pit")
    ramps = list(ramps)
    for r in ramps:
        if not isinstance(r, _ext.RampRule):
            raise InvalidInput(f"ramps must hold RampRule objects; got {type(r).__name__}")
    inp = {
        "grid": grid,
        "domain": dom,
        "shell": _shell_mask(m, shell),
        "slopes": slopes,
        "min_floor_width_m": float(min_floor_width_m),
        "smoothing_radius_m": float(smoothing_radius_m),
        "arc_step_deg": float(arc_step_deg),
        "ramps": ramps,
        "pins": [],
        "overrides": [],
        "topography": _topography(topography),
    }
    return DesignedPit(_run(inp, anchors=None), inp)


def replay_pit_design(
    recipe: _ext.DesignRecipe,
    model: Any,
    slopes: _ext.SlopeSectorTable,
    *,
    domain: Any = "domain",
) -> DesignedPit:
    """Rebuild a design from its recipe on the same block model and slope table.

    The recorded ramp anchor is reused, so the strings match the original bit for bit.

    Parameters
    ----------
    recipe
        A :class:`DesignRecipe` (for example ``DesignRecipe.from_json(text)``).
    model, slopes, domain
        As in :func:`design_pit`.

    Returns
    -------
    DesignedPit
        A design whose edit methods and :meth:`DesignedPit.reconcile` work.
    """
    if not isinstance(recipe, _ext.DesignRecipe):
        raise InvalidInput(f"recipe must be a DesignRecipe; got {type(recipe).__name__}")
    m, grid, dom = _design_inputs(model, slopes, domain, "replay_pit_design")
    core = _ext._replay_pit_design(recipe, grid, dom, slopes)
    r = json.loads(recipe.to_json())
    shell = np.zeros(m.n, dtype=bool)
    shell[np.asarray(r["shell"], dtype=np.int64)] = True
    p = r["params"]
    inp = {
        "grid": grid,
        "domain": dom,
        "shell": shell,
        "slopes": slopes,
        "min_floor_width_m": p["min_floor_width_m"],
        "smoothing_radius_m": p["smoothing_radius_m"],
        "arc_step_deg": p["arc_step_deg"],
        "ramps": [_ext.RampRule.from_json(json.dumps(x)) for x in p["ramps"]],
        "pins": [(q["bench"], q["kind"], q["indices"], [tuple(c) for c in q["coords"]]) for q in r["pins"]],
        "overrides": [
            (o["bench"], o["segment"], o["face_angle_deg"], o["berm_width_m"]) for o in r["overrides"]
        ],
        "topography": None
        if p.get("topography") is None
        else (
            np.asarray(p["topography"]["vertices"], dtype=np.float64),
            np.asarray(p["topography"]["triangles"], dtype=np.int64),
        ),
    }
    return DesignedPit(core, inp)


def design_dump(
    toe: Any,
    *,
    repose_angle_deg: float | Sequence[float],
    lift_height_m: float,
    berm_setback_m: float = 0.0,
    max_lifts: int | None = None,
    target_elevation_m: float | None = None,
    target_volume_m3: float | None = None,
    arc_step_deg: float = 5.0,
    topography: Any = None,
) -> _ext.DesignedDump:
    """Project a waste dump or stockpile in lifts from its toe ring.

    Each lift's top is its base offset inward by ``h cot(repose angle)`` of the nearest toe
    segment (round joins); the next lift starts ``berm_setback_m`` inside that top. Lift
    volume is the prismoidal rule on base, mid-height, and top sections. Projection stops at
    the apex (bisected), when a setback closes the top, or at ``max_lifts``,
    ``target_elevation_m`` (partial last lift), or ``target_volume_m3`` (last lift
    height bisected to the volume).

    With a ``topography`` the toe is draped on the ground (its z values are replaced by the
    ground elevation, with a vertex added wherever a toe segment crosses a topography
    edge) and the dump is the lower envelope of repose cones from every toe point standing
    on the ground: the section at elevation ``z`` is the toe polygon, minus the ground at or
    above ``z``, minus the discs of radius ``(z - z_q) cot(alpha)`` about every toe point
    ``q`` (per segment, the exact hull of its two end discs). Lifts start at the lowest
    ground inside the toe; lift volumes integrate the section area by adaptive Simpson
    quadrature. With ``berm_setback_m > 0`` each later lift also keeps off the zone below
    its base (the toe polygon minus the lift-below top and the ground above the base),
    grown by the setback plus the repose run above the base. ``to_surface`` returns the
    closed height-field solid between the ground and the dump top.

    Parameters
    ----------
    toe
        Toe ring, shape ``(n, 3)``, either orientation, or a :class:`Polylines` whose first
        part is that ring. Without a topography every vertex needs the same elevation.
    repose_angle_deg
        One angle, or one per toe segment (vertex ``i`` to ``i + 1`` as given).
    lift_height_m
        Full lift height.
    berm_setback_m
        Berm between a lift's top and the next lift's toe.
    max_lifts, target_elevation_m, target_volume_m3
        Optional stopping rules; the first reached wins.
    arc_step_deg
        Largest turn of one piece of a round join.
    topography
        Optional ground surface, a protocol ``mesh`` height field in metres.

    Returns
    -------
    DesignedDump
        Lift strings, per-lift areas and volumes, total volume, and stop reason.

    Examples
    --------
    >>> toe = [[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]]
    >>> d = mp.design_dump(toe, repose_angle_deg=45.0, lift_height_m=10.0)
    >>> d.stop_reason
    'apex'
    """
    if hasattr(type(toe), "__minetypes__") and not isinstance(toe, np.ndarray):
        d = toe.__minetypes__()
        if d.get("kind") != "polylines":
            raise InvalidInput(f"toe of kind {d.get('kind')!r} is not polylines")
        off = np.asarray(d["part_offsets"])
        toe = np.asarray(d["coords"])[off[0] : off[1]]
    t = np.ascontiguousarray(toe, dtype=np.float64)
    if t.ndim != 2 or t.shape[1] != 3:
        raise InvalidInput("toe must have shape (n, 3)")
    if len(t) > 3 and np.array_equal(t[0], t[-1]):
        t = t[:-1]
    angles = (
        [float(repose_angle_deg)] if np.ndim(repose_angle_deg) == 0 else [float(a) for a in repose_angle_deg]
    )  # type: ignore[union-attr]
    if max_lifts is not None and (
        isinstance(max_lifts, bool) or int(max_lifts) != max_lifts or max_lifts < 1
    ):
        raise InvalidInput(f"max_lifts must be a positive integer; got {max_lifts!r}")
    return _ext._design_dump(
        t,
        angles,
        float(lift_height_m),
        float(berm_setback_m),
        None if max_lifts is None else int(max_lifts),
        None if target_elevation_m is None else float(target_elevation_m),
        None if target_volume_m3 is None else float(target_volume_m3),
        float(arc_step_deg),
        _topography(topography),
    )


def pit_panels(
    designs: Sequence[DesignedPit],
    model: Any,
    econ: _ext.EconomicModel,
    *,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    revenue_factor: float | None = None,
) -> Table:
    """Bench-phase panels of a sequence of designed phases, for scheduling.

    Phase ``p`` mines each block's fraction ``max(f_0, ..., f_p) - max(f_0, ..., f_{p-1})``,
    with ``f_i`` the :attr:`DesignedPit.block_fractions` of design ``i``, so the phases never
    mine a block twice and together mine the union of the designs. Each panel is one phase
    on one block layer.

    Parameters
    ----------
    designs
        Designed phases in mining order, all on ``model``.
    model, econ, density, grades, revenue_factor
        As in :meth:`DesignedPit.reconcile`.

    Returns
    -------
    Table
        One row per panel with rock: ``phase``, ``layer`` (block layer index ``iz``),
        ``elevation`` (bottom of the layer), ``tonnes``, ``ore_tonnes``, ``waste_tonnes``,
        ``contained_metal``, and ``value``. Summed over panels each quantity equals the
        quantity of the cumulative design.

    Examples
    --------
    >>> panels = mp.pit_panels([phase1, phase2], model, econ)  # doctest: +SKIP
    """
    designs = list(designs)
    if not designs:
        raise InvalidInput("pit_panels needs at least one design")
    m = read_model(model)
    for i, d in enumerate(designs):
        if not isinstance(d, DesignedPit):
            raise InvalidInput(f"designs[{i}] is not a DesignedPit")
        if len(d.block_fractions) != m.n:
            raise InvalidInput(f"designs[{i}] covers {len(d.block_fractions)} blocks; the model has {m.n}")
    bv = _ext_eval(model, econ, density, grades, revenue_factor)
    tonnes = np.asarray(bv.tonnes)
    ore = np.asarray(bv.ore_tonnes)
    per = {
        "tonnes": tonnes,
        "ore_tonnes": ore,
        "waste_tonnes": tonnes - ore,
        "contained_metal": np.asarray(bv.contained_metal),
        "value": np.asarray(bv.value),
    }
    layer = _layer_of_block(m.grid, m.n)
    z0, dz = float(m.grid[0][2]), float(m.grid[1][2])
    done = np.zeros(m.n)
    cols: dict[str, list[Any]] = {k: [] for k in ("phase", "layer", "elevation", *_QUANTITIES)}
    for p, d in enumerate(designs):
        cum = np.maximum(done, np.asarray(d.block_fractions, dtype=np.float64))
        w = cum - done
        done = cum
        held = w > 0
        if not held.any():
            continue
        layers = np.unique(layer[held])
        pos = np.searchsorted(layers, layer[held])
        sums = {q: np.bincount(pos, weights=(per[q] * w)[held], minlength=len(layers)) for q in _QUANTITIES}
        for j, iz in enumerate(layers):
            cols["phase"].append(p)
            cols["layer"].append(int(iz))
            cols["elevation"].append(z0 + float(iz) * dz)
            for q in _QUANTITIES:
                cols[q].append(float(sums[q][j]))
    out = {
        "phase": np.asarray(cols["phase"], dtype=np.int32),
        "layer": np.asarray(cols["layer"], dtype=np.int32),
        "elevation": np.asarray(cols["elevation"], dtype=np.float64),
    }
    for qn in _QUANTITIES:
        out[qn] = np.asarray(cols[qn], dtype=np.float64)
    return Table(out, units={"elevation": "m", "tonnes": "t", "ore_tonnes": "t", "waste_tonnes": "t"})


class RampVolume(NamedTuple):
    """A Pappus ramp-volume screening estimate (see :func:`ramp_volume_pappus`).

    Attributes
    ----------
    volume_m3 : float
        ``pappus_m3 + slice_m3``.
    pappus_m3 : float
        Pappus integral over the station intervals that sweep without overlap.
    slice_m3 : float
        Bench-slice volumes of the benches the excluded intervals cross, each bench once.
    overlap : numpy.ndarray
        Per station, whether the swept section overlaps its neighbours.
    slice_benches : numpy.ndarray
        Benches whose slice volume stands in for the excluded intervals.
    """

    volume_m3: float
    pappus_m3: float
    slice_m3: float
    overlap: np.ndarray
    slice_benches: np.ndarray


def ramp_volume_pappus(
    chainage_m: Any,
    wall_height_m: Any,
    curvature: Any,
    *,
    w_eff_m: Any,
    wall_angle_deg: Any = 90.0,
    switchback: Any = None,
    bench: Any = None,
    bench_slice_m3: Any = None,
) -> RampVolume:
    """Curved-wall screening estimate of the rock a haul ramp adds (Pappus integral).

    A ramp of effective width ``W_eff`` cut into a wall pushes the wall above it outward by
    ``W_eff``. At inside-edge chainage ``s`` the added section is a parallelogram of area
    ``A = W_eff h`` (``h`` the wall height above the road) whose centroid lies
    ``x_bar = W_eff / 2 + h cot(beta) / 2`` outward of the inside edge, with ``beta`` the wall
    angle. Swept along the inside edge, Pappus' theorem for a varying section gives

        V = integral of A(s) (1 + kappa(s) x_bar(s)) ds,

    evaluated by the trapezoid rule over the stations. ``kappa`` is the plan curvature of
    the inside edge, positive when its centre lies on the pit side. ``kappa = 0`` gives
    :func:`ramp_volume_straight` and a constant ``kappa = 1 / rho`` on a vertical wall gives
    :func:`ramp_volume_constant_radius`.

    The integral holds only while neighbouring sections do not overlap,
    ``1 + kappa (W_eff + h cot(beta)) > 0``. An interval with an overlapping station or a
    switchback station at either end is left out of the integral; its volume comes from
    ``bench_slice_m3`` of the benches its two stations lie on, each bench counted once (for
    example :meth:`DesignedPit.ramp_slice_volumes` with ``DesignedPit.ramp["bench"]``).

    Parameters
    ----------
    chainage_m
        Inside-edge chainage of each station, non-decreasing.
    wall_height_m
        Wall height above the road at each station.
    curvature
        Plan curvature of the inside edge at each station, in 1/m.
    w_eff_m
        Effective ramp width, one value or one per station.
    wall_angle_deg
        Wall angle above the road, in (0, 90], one value or one per station.
    switchback
        Optional boolean per station: stations of a switchback bay.
    bench
        Bench of each station; needed when an interval is excluded.
    bench_slice_m3
        Slice volume per bench; needed when an interval is excluded.

    Returns
    -------
    RampVolume
        ``(volume_m3, pappus_m3, slice_m3, overlap, slice_benches)``.

    Raises
    ------
    InvalidInput
        For mismatched lengths, fewer than two stations, a decreasing chainage, a negative
        wall height, a width that is not positive, a wall angle outside (0, 90], or an
        excluded interval without ``bench`` and ``bench_slice_m3``.

    Examples
    --------
    >>> s = np.linspace(0.0, 1000.0, 101)
    >>> v = mp.ramp_volume_pappus(s, 0.1 * s, np.zeros_like(s), w_eff_m=20.0)
    >>> round(v.volume_m3)
    1000000
    """
    s = np.ascontiguousarray(chainage_m, dtype=np.float64)
    if s.ndim != 1:
        raise InvalidInput("chainage_m must be one-dimensional")
    n = len(s)

    def per_station(v: Any, name: str, dtype: Any) -> np.ndarray:
        a = np.asarray(v, dtype=dtype)
        if a.ndim == 0:
            a = np.full(n, a, dtype=dtype)
        if a.shape != (n,):
            raise InvalidInput(f"{name} needs one value per station ({n}); got shape {a.shape}")
        return np.ascontiguousarray(a)

    sw = np.zeros(n, dtype=bool) if switchback is None else per_station(switchback, "switchback", bool)
    b = None
    if bench is not None:
        b = per_station(bench, "bench", np.int64)
        if np.any(b < 0):
            raise InvalidInput("bench indices must be >= 0")
        b = b.astype(np.uint32)
    vols = (
        None if bench_slice_m3 is None else np.ascontiguousarray(bench_slice_m3, dtype=np.float64).reshape(-1)
    )
    volume, pappus, slice_m3, overlap, benches = _ext._ramp_volume_pappus(
        s,
        per_station(wall_height_m, "wall_height_m", np.float64),
        per_station(curvature, "curvature", np.float64),
        per_station(w_eff_m, "w_eff_m", np.float64),
        per_station(wall_angle_deg, "wall_angle_deg", np.float64),
        sw,
        b,
        vols,
    )
    return RampVolume(volume, pappus, slice_m3, overlap, benches)
