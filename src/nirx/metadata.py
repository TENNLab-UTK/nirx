"""The `nirx.*` node metadata keys.

``nirx.semantics`` overrides the graph-wide semantics set for one node,
``nirx.dtype`` and ``nirx.range`` describe an `Input` or `Output` boundary's values.
Keys outside the ``nirx.`` namespace belong to other tools and are carried verbatim.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nirx.primitives.types import DType

__all__ = [
    "KNOWN_KEYS",
    "NAMESPACE",
    "as_str",
    "parse_dtype",
    "parse_range",
    "split_metadata",
]

NAMESPACE = "nirx."

#: Every key NIRX defines. Any other key in the namespace is an error, so a typo such as
#: ``nirx.sematics`` cannot silently fall back to a default.
KNOWN_KEYS = frozenset({"nirx.semantics", "nirx.dtype", "nirx.range"})


def split_metadata(metadata: Any) -> tuple[dict[str, object], dict[str, Any]]:
    """``(carried, nirx)``: foreign keys verbatim, and the ``nirx.`` keys."""
    if not isinstance(metadata, dict):
        return {}, {}
    carried: dict[str, object] = {}
    owned: dict[str, Any] = {}
    for raw_key, value in metadata.items():
        key = as_str(raw_key)
        (owned if key.startswith(NAMESPACE) else carried)[key] = value
    return carried, owned


def parse_dtype(raw: Any) -> DType:
    """A ``nirx.dtype`` value. Raises `ValueError` if it names no dtype."""
    return DType(as_str(raw))


def parse_range(raw: Any) -> tuple[float, float]:
    """A ``nirx.range`` value as ``(lo, hi)``. Raises `ValueError` unless two values."""
    values = np.atleast_1d(np.asarray(raw, dtype=float))
    if values.size != 2:
        raise ValueError(f"nirx.range has {values.size} values; expected two")
    return float(values[0]), float(values[1])


def as_str(value: Any) -> str:
    """A metadata key or value as `str`; HDF5 returns bytes or 0-d arrays."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray) and value.shape == ():
        return as_str(value.item())
    return str(value)
