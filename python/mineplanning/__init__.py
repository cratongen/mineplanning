"""Open-pit and underground mine planning: block value, slope precedence, stope candidates, and shared solvers."""

import copyreg

from mineplanning._mineplanning import (
    BlockValuation,
    Destination,
    EconomicModel,
    PrecedenceGraph,
    SlopeSectorRow,
    SlopeSectorTable,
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
    PrecedenceGraph,
    SlopeSectorRow,
    SlopeSectorTable,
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
    "PrecedenceCycle",
    "PrecedenceGraph",
    "SlopeSectorRow",
    "SlopeSectorTable",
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
]
