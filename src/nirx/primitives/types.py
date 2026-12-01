"""The three abstract value types and their promotion order.

Declared types are ``real``, ``int`` and ``bool``; nothing narrower can be spelled.
Concrete formats (``float64``, fixed point, native integers) are chosen per target.
Declarations use Python builtins, so ``State(dtype=int)`` is valid and ``float`` means
``real``.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "DType",
    "dtype_from_python",
    "promote",
    "python_from_dtype",
    "widens_to",
]


class DType(StrEnum):
    """An abstract value type. The string value is what canonical JSON carries."""

    BOOL = "bool"
    INT = "int"
    REAL = "real"


# bool -> int -> real. Widening is implicit; narrowing never is.
_RANK = {DType.BOOL: 0, DType.INT: 1, DType.REAL: 2}

_FROM_PYTHON = {bool: DType.BOOL, int: DType.INT, float: DType.REAL}
_TO_PYTHON = {DType.BOOL: bool, DType.INT: int, DType.REAL: float}


def promote(left: DType, right: DType) -> DType:
    """The common type of two operands, widening only."""
    return left if _RANK[left] >= _RANK[right] else right


def widens_to(source: DType, target: DType) -> bool:
    """Whether ``source`` may be implicitly converted to ``target``."""
    return _RANK[source] <= _RANK[target]


def dtype_from_python(declared: type) -> DType:
    """Map a builtin used in a declaration (``float``/``int``/``bool``) to a `DType`."""
    try:
        return _FROM_PYTHON[declared]
    except KeyError:
        raise ValueError(
            f"dtype must be float (real), int, or bool; got {declared!r}"
        ) from None


def python_from_dtype(dtype: DType) -> type:
    """The builtin a `DType` is spelled with, for the pretty-printer."""
    return _TO_PYTHON[dtype]
