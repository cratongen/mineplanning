# Pit and dump design

`design_pit` turns a pit shell into benches, berms and a haul ramp under a `RampRule` and returns a `DesignedPit`. `replay_pit_design` rebuilds a design from its `DesignRecipe`, `pit_panels` cuts it into bench panels, and `design_dump` builds a waste dump. `ramp_volume_straight`, `ramp_volume_constant_radius` and `ramp_volume_pappus` screen ramp volumes before any bench is projected. The plan geometry functions at the end are the 2D kernel those designs use. See [Parametric pit and dump design](../guide/pit-design.md).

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
