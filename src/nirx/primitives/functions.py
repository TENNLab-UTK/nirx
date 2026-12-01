"""The builtins usable inside ``step()``.

``step()`` is parsed, not executed, so lowering recognizes these names whether or not
they are imported. They exist so a primitive body type-checks, lints and autocompletes.
Calling one raises.

This module shadows the builtins ``min``, ``max`` and ``abs`` and must not use them.
"""

from __future__ import annotations

from nirx.primitives.value import Value, _not_executable

__all__ = [
    "abs",
    "ceil",
    "clamp",
    "exp",
    "floor",
    "log",
    "max",
    "min",
    "sigmoid",
    "tanh",
    "uniform",
]

Operand = Value | float | int | bool


def exp(x: Operand) -> Value:
    """e**x. Free when x is compile-time constant, a lookup table when it is state."""
    raise _not_executable("exp")


def log(x: Operand) -> Value:
    raise _not_executable("log")


def tanh(x: Operand) -> Value:
    raise _not_executable("tanh")


def sigmoid(x: Operand) -> Value:
    raise _not_executable("sigmoid")


def clamp(x: Operand, lo: Operand, hi: Operand) -> Value:
    """Force x into [lo, hi]. Unlike ``State(range=...)`` this changes the dynamics."""
    raise _not_executable("clamp")


def min(x: Operand, y: Operand) -> Value:
    raise _not_executable("min")


def max(x: Operand, y: Operand) -> Value:
    raise _not_executable("max")


def abs(x: Operand) -> Value:
    raise _not_executable("abs")


def floor(x: Operand) -> Value:
    """Round toward negative infinity, returning an int.

    This and `ceil` are the only real-to-int conversions. There is no ``int()`` cast,
    because Python's truncates toward zero; flooring keeps ``v >> 1`` and ``v // 2`` in
    agreement on negative values.
    """
    raise _not_executable("floor")


def ceil(x: Operand) -> Value:
    raise _not_executable("ceil")


def uniform() -> Value:
    """One draw from U[0, 1).

    Each occurrence in the source is an independent draw. A primitive that draws is
    stochastic and not bit-comparable across targets.
    """
    raise _not_executable("uniform")
