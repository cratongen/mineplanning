# Pushbacks, design and slopes

An ultimate pit shell is a mathematical block mask, not yet a mineable excavation. Turning nested shells into an engineered open pit requires three physical steps: cutting wide **pushbacks**, designing **benches, berms, and haul ramps**, and verifying **geotechnical wall stability**.

!!! learn "What you'll learn"
    - Why raw nested shell gaps are often too narrow for haul trucks and shovels, and how morphological opening enforces minimum mining width.
    - How parametric pit design turns a block shell into toe/crest bench strings, catch berms, and a graded spiral ramp.
    - How shell-to-design reconciliation splits differences into discretization and ramp terms.
    - How 2D limit equilibrium (Bishop, Spencer, Morgenstern-Price) checks designed pit walls.

## From nested shells to checked pit walls

<figure class="bt-figure">
--8<-- "svg/l03-pushbacks-and-slopes.svg"
<figcaption><b>Figure 1.</b> Left: morphological opening trims narrow bench slivers below minimum mining width $W_{\min}$. Centre: adding a haul ramp widens one bench and flattens the overall slope angle (OSA) below the inter-ramp angle (IRA). Right: 2D limit-equilibrium slices balance normal and shear forces along the critical slip surface.</figcaption>
</figure>

### 1. Pushbacks and minimum mining width

Raw shell increments can produce 5 m slivers along a bench wall that no excavator can mine. `select_pushbacks` clusters nested shells into tonnage-balanced phases, opens the starter pit (phase 0) with a circular structuring element of diameter `min_mining_width_m` and every subsequent pushback cutback with diameter `min_pushback_width_m`, then restores slope closure. The trimmed rock is accounted for explicitly as `width_loss_tonnes` and `width_loss_value` so nothing vanishes silently.

### 2. Parametric pit design and reconciliation

`design_pit` converts a pit shell into smooth bench toe and crest polygons (`BenchString`), inserts a graded spiral haul ramp (`RampRule`) that exits onto surface, clips walls against topography when supplied, and records an exact deterministic `DesignRecipe` that replays bit for bit.

Calling `pit.reconcile(model, econ)` decomposes every reserve quantity (total tonnes, ore tonnes, waste tonnes, contained metal, value) bench by bench into an exact accounting identity:

??? math "The math: reconciliation identity and limit equilibrium"
    On every bench $b$ and overall, shell-to-design reconciliation satisfies:

    $$Q_{\text{design}} = Q_{\text{shell}} + \Delta Q_{\text{discretization}} + \Delta Q_{\text{ramp}}$$

    where $\Delta Q_{\text{discretization}}$ measures smooth bench-string clipping against blocky cell faces (using exact `block_fractions` or sub-blocks) and $\Delta Q_{\text{ramp}}$ isolates the additional cut or ore loss caused by inserting the haul road.

    On each 2D wall section cut normal to a geotechnical sector, Morgenstern-Price limit equilibrium divides the sliding mass into slices $i = 1, \dots, m$ and solves simultaneously for the factor of safety $F$ and interslice shear scaling $\lambda$ satisfying both force and moment equilibrium:

    $$\tau_i = \frac{1}{F}\left(c'_i + (\sigma_{n,i} - u_i)\tan\phi'_i\right), \qquad X_i = \lambda f(x_i) E_i$$

## Worked example: design, reconciliation, and slope check

On a 36 x 36 x 6 conical pit with weathered rock (`geotech = 1`) above `z = 30 m` and fresh rock (`geotech = 2`) below, we design benches and an `18 m` wide two-lane haul ramp (sized for ~50-60 t rigid/articulated haul trucks under the standard `3.5x` truck-width guideline; 100-240 t haulers require `25-35 m` ramps) at `10%` grade, reconcile against the shell, and run `check_pit_slopes`:

```python
ramp = mp.RampRule(exit_point=(180.0, 340.0, 60.0), exit_azimuth_deg=0.0, width_m=18.0, max_gradient=0.10)
dpit = mp.design_pit(dmodel, shell, dslopes, ramps=[ramp], min_floor_width_m=30.0, smoothing_radius_m=18.0)
rec = dpit.reconcile(dmodel, econ)
strengths = [
    mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=24.0, cohesion_kpa=85.0, friction_deg=33.0, ru=0.12),
    mp.DomainStrength.mohr_coulomb(2, unit_weight_kn_m3=27.0, cohesion_kpa=145.0, friction_deg=38.0, ru=0.08),
]
chk = mp.check_pit_slopes(
    dpit, dmodel, dslopes, strengths, domain="geotech",
    params=mp.SlopeCheckParams(search_counts=(8, 8, 6), non_circular=False),
)
worst = min(chk.sections, key=lambda s: s.fos_morgenstern_price)
print(
    f"design tonnes={rec.summary['design'][0]:,.0f} t "
    f"(shell {rec.summary['shell'][0]:,.0f}, disc {rec.summary['delta_discretization'][0]:+,.0f}, "
    f"ramp {rec.summary['delta_ramp'][0]:+,.0f})"
)
print(
    f"worst slope FoS: Bishop={worst.fos_bishop:.2f}, Spencer={worst.fos_spencer:.2f}, "
    f"MP={worst.fos_morgenstern_price:.2f}"
)
```

```text
design tonnes=4,125,065 t (shell 4,039,200, disc +23,266, ramp +62,599)
worst slope FoS: Bishop=1.92, Spencer=1.93, MP=1.94
```

![Parametric pit design and critical 2D slope section](images/l03_design_and_slope_check.png)

!!! key "Key idea"
    Adding a spiral ramp inevitably flattens the overall slope angle (OSA) relative to the inter-ramp angle (IRA) used in block-level precedence. Always close the loop: reconcile the designed pit back against the block model and check the designed walls with limit equilibrium.

!!! pitfall "Pitfall"
    Passing an arbitrary rock-mass cohesion without checking tension at the crest can hide tensile slices near the top of steep walls. Inspect `check.validation`: `check_pit_slopes` flags any tensile entry slices and reports the exact Rankine crack depth `z_c` so you can re-run with `tension_crack_depth_m`.

!!! check "Check before you move on"
    - Does `dpit.is_valid` pass with zero geometry errors?
    - Does `tonnes_shell + tonnes_delta_discretization + tonnes_delta_ramp == tonnes_design` on every bench?
    - Does vertical force balance close on every slice of `worst.slice_table`?

!!! seealso "See also"
    - Guides: [Pushbacks and pit reserves](../guide/pushbacks-and-pit-reserves.md), [Parametric pit and dump design](../guide/pit-design.md), [Limit-equilibrium slope checks](../guide/slope-checks.md)
    - Case study: [1. Open-pit from blocks to checked walls](../case-studies/01-openpit-from-blocks-to-checked-walls.md)
    - Next chapter: [4. Stopes and development](04-underground-stopes-and-development.md)
