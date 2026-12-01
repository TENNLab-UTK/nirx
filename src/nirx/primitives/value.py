"""`Value`: the type checker's view of an expression inside ``step()``.

Primitive bodies are parsed, never executed, so nothing here has runtime behavior. It
lets ``decay * self.v`` type-check under ``mypy --strict`` and pass ruff. Every
operator raises, so calling ``step()`` directly fails immediately with a clear message.
"""

from __future__ import annotations

__all__ = ["Value"]


def _not_executable(what: str) -> TypeError:
    return TypeError(
        f"{what} has no runtime behavior: primitive bodies are parsed, not executed. "
        f"Calling step() directly is never correct — compile the primitive instead."
    )


class Value:
    """An expression under construction. Never instantiated at runtime."""

    __slots__ = ()

    def __init__(self) -> None:
        raise _not_executable("Value")

    # -- arithmetic --------------------------------------------------------------

    def __add__(self, other: Operand) -> Value:
        raise _not_executable("+")

    def __radd__(self, other: Operand) -> Value:
        raise _not_executable("+")

    def __sub__(self, other: Operand) -> Value:
        raise _not_executable("-")

    def __rsub__(self, other: Operand) -> Value:
        raise _not_executable("-")

    def __mul__(self, other: Operand) -> Value:
        raise _not_executable("*")

    def __rmul__(self, other: Operand) -> Value:
        raise _not_executable("*")

    def __truediv__(self, other: Operand) -> Value:
        raise _not_executable("/")

    def __rtruediv__(self, other: Operand) -> Value:
        raise _not_executable("/")

    def __floordiv__(self, other: Operand) -> Value:
        raise _not_executable("//")

    def __rfloordiv__(self, other: Operand) -> Value:
        raise _not_executable("//")

    def __mod__(self, other: Operand) -> Value:
        raise _not_executable("%")

    def __rmod__(self, other: Operand) -> Value:
        raise _not_executable("%")

    def __neg__(self) -> Value:
        raise _not_executable("unary -")

    def __pos__(self) -> Value:
        raise _not_executable("unary +")

    # -- bitwise and shifts ------------------------------------------------------

    def __lshift__(self, other: Operand) -> Value:
        raise _not_executable("<<")

    def __rlshift__(self, other: Operand) -> Value:
        raise _not_executable("<<")

    def __rshift__(self, other: Operand) -> Value:
        raise _not_executable(">>")

    def __rrshift__(self, other: Operand) -> Value:
        raise _not_executable(">>")

    def __and__(self, other: Operand) -> Value:
        raise _not_executable("&")

    def __rand__(self, other: Operand) -> Value:
        raise _not_executable("&")

    def __or__(self, other: Operand) -> Value:
        raise _not_executable("|")

    def __ror__(self, other: Operand) -> Value:
        raise _not_executable("|")

    def __xor__(self, other: Operand) -> Value:
        raise _not_executable("^")

    def __rxor__(self, other: Operand) -> Value:
        raise _not_executable("^")

    def __invert__(self) -> Value:
        raise _not_executable("~")

    # -- comparison --------------------------------------------------------------

    def __lt__(self, other: Operand) -> Value:
        raise _not_executable("<")

    def __le__(self, other: Operand) -> Value:
        raise _not_executable("<=")

    def __gt__(self, other: Operand) -> Value:
        raise _not_executable(">")

    def __ge__(self, other: Operand) -> Value:
        raise _not_executable(">=")

    def __eq__(self, other: object) -> Value:  # type: ignore[override]
        raise _not_executable("==")

    def __ne__(self, other: object) -> Value:  # type: ignore[override]
        raise _not_executable("!=")

    # Overriding __eq__ drops the inherited __hash__; restore it.
    __hash__ = object.__hash__

    def __bool__(self) -> bool:
        # Reachable only by executing a body, where `and`/`or`/chained comparison would
        # otherwise silently pick one arm.
        raise _not_executable("truth-testing a Value")


Operand = Value | float | int | bool
