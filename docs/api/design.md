# Pit and dump design

`design_pit` turns a pit shell into benches, berms, and haul ramps under `RampRule` and returns a `DesignedPit`. `replay_pit_design` rebuilds a design from its `DesignRecipe`, `pit_panels` builds bench-phase panels, and `design_dump` projects flat or terrain-draped waste dumps. `ramp_volume_straight`, `ramp_volume_constant_radius`, and `ramp_volume_pappus` screen ramp volumes before bench projection. The plan geometry functions expose the underlying 2D kernel. Read [Parametric pit and dump design](../guide/pit-design.md) for the rules.

::: mineplanning.RampRule

::: mineplanning.design_pit

::: mineplanning.DesignedPit

::: mineplanning.BenchString

::: mineplanning.DesignRecipe

::: mineplanning.replay_pit_design

::: mineplanning.PitReconciliation

::: mineplanning.pit_panels

::: mineplanning.ramp_volume_straight

::: mineplanning.ramp_volume_constant_radius

::: mineplanning.ramp_volume_pappus

::: mineplanning.RampVolume

::: mineplanning.design_dump

::: mineplanning.DesignedDump

::: mineplanning.offset_polygon

::: mineplanning.offset_polyline

::: mineplanning.polygon_boolean

::: mineplanning.simplify_polyline

::: mineplanning.clean_string

::: mineplanning.clip_polyline

::: mineplanning.snap_bench
