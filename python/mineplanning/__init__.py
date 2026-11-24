"""Open-pit and underground mine planning: block value, slope precedence, and shared solvers."""

import copyreg

from mineplanning._mineplanning import (
    BlockValuation,
    Destination,
    EconomicModel,
    PrecedenceGraph,
    SlopeSectorRow,
    SlopeSectorTable,
    __version__,
)
from mineplanning._protocol import Table, build_slope_precedence, evaluate_economics
from mineplanning.errors import (
    InvalidInput,
    MemoryLimitExceeded,
    MineplanningError,
    PrecedenceCycle,
    SolverError,
)

for _cls in (Destination, EconomicModel, PrecedenceGraph, SlopeSectorRow, SlopeSectorTable):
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
    "Table",
    "__version__",
    "build_slope_precedence",
    "evaluate_economics",
]
