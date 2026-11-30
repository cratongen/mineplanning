# Value and precedence

An `EconomicModel` routes each block to its best `Destination`, and `evaluate_economics` returns the per-block arrays as a `BlockValuation`. A `SlopeSectorTable` of `SlopeSectorRow` knots gives the inter-ramp angle by domain and wall azimuth, and `build_slope_precedence` turns it into a `PrecedenceGraph`. The [guide page](../guide/value-and-precedence.md) explains the rules.

::: mineplanning.Destination

::: mineplanning.EconomicModel

::: mineplanning.evaluate_economics

::: mineplanning.BlockValuation

::: mineplanning.SlopeSectorRow

::: mineplanning.SlopeSectorTable

::: mineplanning.build_slope_precedence

::: mineplanning.PrecedenceGraph
