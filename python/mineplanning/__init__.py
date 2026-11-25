"""Open-pit and underground mine planning: block value, slope precedence, pits and nested shells, stope candidates, and shared solvers."""

import copyreg

from mineplanning._mineplanning import (
    BlockValuation,
    Destination,
    EconomicModel,
    NestedShellsResult,
    PitResult,
    PrecedenceGraph,
    SlopeSectorRow,
    SlopeSectorTable,
    SolveRecord,
    StopeCandidate,
    StopeCandidatePool,
    StopeFramework,
    StopeRules,
    __version__,
)
from mineplanning._protocol import (
    Table,
    build_slope_precedence,
    evaluate_economics,
    generate_stope_candidates,
    pseudoflow_max_closure,
    solve_nested_shells,
    solve_ultimate_pit,
)
from mineplanning.errors import (
    InvalidInput,
    MemoryLimitExceeded,
    MineplanningError,
    PrecedenceCycle,
    SolverError,
)

for _cls in (
    Destination,
    EconomicModel,
    NestedShellsResult,
    PitResult,
    PrecedenceGraph,
    SlopeSectorRow,
    SlopeSectorTable,
    SolveRecord,
    StopeCandidate,
    StopeCandidatePool,
    StopeFramework,
    StopeRules,
):
    copyreg.pickle(_cls, lambda obj, cls=_cls: (cls.from_json, (obj.to_json(),)))
del _cls

__all__ = [
    "BlockValuation",
    "Destination",
    "EconomicModel",
    "InvalidInput",
    "MemoryLimitExceeded",
    "MineplanningError",
    "NestedShellsResult",
    "PitResult",
    "PrecedenceCycle",
    "PrecedenceGraph",
    "SlopeSectorRow",
    "SlopeSectorTable",
    "SolveRecord",
    "SolverError",
    "StopeCandidate",
    "StopeCandidatePool",
    "StopeFramework",
    "StopeRules",
    "Table",
    "__version__",
    "build_slope_precedence",
    "evaluate_economics",
    "generate_stope_candidates",
    "pseudoflow_max_closure",
    "solve_nested_shells",
    "solve_ultimate_pit",
]
