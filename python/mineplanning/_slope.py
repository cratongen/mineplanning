"""Slope checks on designed pits: section cutting and the pit-wide check."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mineplanning import _mineplanning as _ext
from mineplanning.errors import InvalidInput


def _strings(designed_pit: Any) -> tuple[list[Any], Any]:
    strings = getattr(designed_pit, "strings", None)
    recipe = getattr(designed_pit, "recipe", None)
    if strings is None or recipe is None:
        raise InvalidInput("designed_pit must be a DesignedPit (from design_pit or replay_pit_design)")
    return list(strings), recipe


def cut_slope_sections(
    designed_pit: Any,
    slopes: _ext.SlopeSectorTable,
    *,
    section_spacing_m: float = 100.0,
) -> list[_ext.SlopeSection]:
    """Cut vertical sections normal to every wall sector of a designed pit.

    Sections start on the top crest ring. Each run of crest segments that falls in one
    slope-table sector is sampled every 2 m of crest (every quarter
    ``section_spacing_m`` when that is shorter). One section goes through the sample
    with the largest wall height (ties go to the sample nearest the middle of the run),
    and one through the sample nearest each point every ``section_spacing_m`` of crest
    from it. Samples whose normal line leaves the pit before it reaches the floor toe,
    such as the sides of a ramp exit, do not section a wall and are passed over.

    The wall height is the elevation where the wall meets the ground minus the floor toe
    elevation. Without a design topography the ground is flat at the top crest. With
    one, the profile follows the design below the ground and the topography above it:
    from 1.5 wall heights behind the daylight point (at least to the top crest) down to
    one wall height inside the floor toe (less when the opposite toe is closer). Benches
    above the ground drop out of the profile and the check windows. Ramps cross a
    section as wide berms at the elevation of the bench they run on.

    Parameters
    ----------
    designed_pit : DesignedPit
        Pit from :func:`design_pit` or :func:`replay_pit_design`.
    slopes : SlopeSectorTable
        Table that assigns each crest segment to a sector (the row whose knot starts
        the azimuth interval) and gives the nominal berm used to spot ramp crossings.
    section_spacing_m : float, default 100.0
        Crest distance between sections in one sector.

    Returns
    -------
    list of SlopeSection
        Sections whose profile face descends toward ``+x``, in crest order.

    Warns
    -----
    UserWarning
        For each sector run with no sample whose section reaches the floor toe (for
        example every line crosses a vertical face or leaves the topography).
    """
    import warnings

    strings, recipe = _strings(designed_pit)
    cuts, skipped = _ext._cut_slope_sections(
        strings, slopes, section_spacing_m=section_spacing_m, recipe=recipe
    )
    for message in skipped:
        warnings.warn(message, stacklevel=2)
    return cuts


def check_pit_slopes(
    designed_pit: Any,
    model: Any,
    slopes: _ext.SlopeSectorTable,
    strengths: Sequence[_ext.DomainStrength],
    *,
    domain: Any = "domain",
    params: _ext.SlopeCheckParams | None = None,
    uncertainty: Sequence[_ext.StrengthUncertainty] = (),
    acceptance: Sequence[_ext.SlopeAcceptance] = (),
    phreatic_surface: Any = None,
) -> _ext.SlopeCheckResult:
    """Limit-equilibrium checks on sections cut normal to each designed wall sector.

    Each section from :func:`cut_slope_sections` is checked at the overall scale and,
    when it crosses a ramp (a berm wider than twice the table berm plus 1 m), on each
    inter-ramp stack. Each window runs the circular search ranked by Bishop simplified,
    refines the best circles with Morgenstern-Price, optionally refines a 12-vertex
    non-circular surface, and runs Gaussian-copula Monte Carlo on the critical surface
    when an uncertainty matches a domain on the section. Slice materials come from the
    block-model domain under each point of the section plane. The check is advisory: it
    never changes the design or the slope table.

    Every input error is gathered before any solve and raised as one ``InvalidInput``
    that lists them all: each bad strength, uncertainty or acceptance value, every domain
    met on a section with no strength, and every section a phreatic surface does not
    cover. :func:`validate_slope_inputs` runs the row checks on their own.

    A critical surface with interslice tension (``E < 0``) or tension at a slice base
    (``N - u l < 0``) adds a warning that names the slices and quotes the Rankine crack
    depth ``z_c = (2 c' / gamma) tan(45 + phi' / 2)``. No crack is inserted; enter the
    depth as ``SlopeCheckParams(tension_crack_depth_m=...)`` to model one.

    Parameters
    ----------
    designed_pit : DesignedPit
        Pit from :func:`design_pit` or :func:`replay_pit_design`.
    model : block model or grid
        Unrotated model in metres that holds the geotechnical domains.
    slopes : SlopeSectorTable
        Slope table the design used.
    strengths : sequence of DomainStrength
        One strength per domain met on a section. Pore pressure uses ``ru`` or
        ``phreatic_surface``; piezometric lines are section coordinates and are refused here.
    domain : str or array of int, default "domain"
        Domain column name or per-block codes. Blocks outside the model, outside a
        masked layout, coded ``-1``, or above the ground take the domain of the wall
        crest segment that the section starts on.
    params : SlopeCheckParams, optional
        Search, slice, and Monte Carlo settings (defaults when omitted).
    uncertainty : sequence of StrengthUncertainty, default ()
        Mohr-Coulomb domains to sample for the probability of failure.
    acceptance : sequence of SlopeAcceptance, default ()
        Caller-stated FoS and PoF limits per scale. No default limits exist.
    phreatic_surface : mesh, optional
        3D water table as a protocol ``mesh`` (metres, triangles that do not overlap in
        plan). Each section takes its trace along the section line as the piezometric line
        of every domain, so pore pressure at a slice base is
        ``9.81 * max(0, z_water - y_base)`` kPa. Every strength must then have ``ru = 0``, and
        the surface must cover every section line.

    Returns
    -------
    SlopeCheckResult
        Sections, the per-sector summary table, and warnings for sections below their
        acceptance limits or skipped.

    Raises
    ------
    InvalidInput
        Listing every input error: a domain met on a section with no strength, a strength
        with a piezometric line (or with ``ru > 0`` beside a phreatic surface), an
        out-of-range value, or a section the phreatic surface does not cover.

    Examples
    --------
    >>> rock = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=26.0, cohesion_kpa=80.0, friction_deg=33.0)
    >>> check = mp.check_pit_slopes(pit, model, slopes, [rock])  # doctest: +SKIP
    >>> check.by_sector["fos_morgenstern_price"]  # doctest: +SKIP
    """
    from mineplanning._pit_design import _design_inputs, _topography

    _, grid, dom = _design_inputs(model, slopes, domain, "check_pit_slopes")
    phreatic = _topography(phreatic_surface, "phreatic_surface")
    strings, recipe = _strings(designed_pit)
    return _ext._check_pit_slopes(
        strings,
        grid,
        dom,
        slopes,
        list(strengths),
        params=params,
        uncertainty=list(uncertainty),
        acceptance=list(acceptance),
        recipe=recipe,
        phreatic=phreatic,
    )
