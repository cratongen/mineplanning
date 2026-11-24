"""Exceptions raised by mineplanning. Each one also subclasses the matching builtin."""


class MineplanningError(Exception):
    """Root of every mineplanning error."""


class InvalidInput(MineplanningError, ValueError):
    """An argument, array, or protocol dict that mineplanning cannot use."""


class PrecedenceCycle(InvalidInput):
    """Precedence arcs that form a cycle. The message lists the cycle's nodes."""


class SolverError(MineplanningError, RuntimeError):
    """A solver that stopped without a usable answer."""


class MemoryLimitExceeded(MineplanningError, MemoryError):
    """Work that needs more memory than the budget allows."""
