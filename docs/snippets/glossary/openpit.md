*[block economic value]: Net dollar value of mining one block and sending it to its best destination (waste, leach, mill, or another process).
*[cut-off grade]: Grade where processing revenue equals net processing plus differential mining cost against the cheapest waste destination (marginal cut-off) or total mining plus processing cost (break-even cut-off), scaled by 1 over the revenue factor.
*[precedence graph]: Directed acyclic graph of (successor, predecessor) arcs encoding which overlying blocks must be mined before a block is exposed.
*[maximum closure]: Subset of nodes in a directed graph with maximum total weight such that every predecessor of a selected node is also selected.
*[Hochbaum pseudoflow]: Maximum-closure and minimum-cut network flow algorithm used by `pseudoflow_max_closure`, warm-started across revenue factors.
*[revenue factor]: Scalar multiplier applied to net metal price (price minus selling cost) and any per-tonne block revenue attribute to generate nested pit shells from high-margin core to ultimate pit.
*[nested shells]: Sequence of monotonically expanding maximum-closure pits obtained as the revenue factor increases.
*[pushback]: Practical mining phase cut from nested shells and trimmed via shrinking deferral so every bench increment keeps a workable width.
*[minimum mining width]: Smallest horizontal working space required by shovels and trucks on a bench floor or pushback cutback.
*[strip ratio]: Ratio of waste tonnes to ore tonnes mined within a pit, shell, or pushback.
