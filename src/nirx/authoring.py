"""The authoring surface: building a graph, and instantiating a primitive.

A `.nirx` file is written by the same kind of code that writes a `.nir` file, so the
vanilla node set is re-exported here and `nirx.NIRGraph` is a `nir.NIRGraph`.

A primitive class is a node type, and calling it binds values: ``ALIF(...)`` returns a
`PrimitiveInstance` carrying the definition as data. A reader then needs no authoring
code, and two classes defining the same primitive produce the same file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import nir
import numpy as np

# The vanilla node set. `NIRGraph` is absent: the subclass below shadows it.
from nir import (
    IF,
    LI,
    LIF,
    Affine,
    AvgPool2d,
    Conv1d,
    Conv2d,
    CubaLI,
    CubaLIF,
    Delay,
    Flatten,
    I,
    Input,
    Linear,
    Output,
    Scale,
    SumPool2d,
    Threshold,
)

from nirx.diagnostics import NirxError
from nirx.primitives.dsl import Primitive
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.types import DType

__all__ = [
    "IF",
    "LI",
    "LIF",
    "PORT_SEPARATOR",
    "Affine",
    "AvgPool2d",
    "Conv1d",
    "Conv2d",
    "CubaLI",
    "CubaLIF",
    "Delay",
    "Flatten",
    "I",
    "Input",
    "Linear",
    "NIRGraph",
    "Output",
    "ParamValue",
    "PrimitiveInstance",
    "Scale",
    "SumPool2d",
    "Threshold",
    "endpoint",
    "instantiate",
]

#: Values a parameter may take on a node. A scalar means "this value for every neuron".
ParamValue = np.ndarray | float | int | bool

#: How an edge names a port: ``"latch:gate"``. Not allowed in node names.
PORT_SEPARATOR = ":"

#: The node type string of a custom node in a file. Shared by spiking and non-spiking
#: primitives; the definition JSON records which one it is.
NODE_TYPE = "nirx.Primitive"


def endpoint(name: str) -> tuple[str, str | None]:
    """Split ``"latch:gate"`` into its node and its port; a bare name has no port.

    A bare endpoint resolves against the node's declared ports; on a multi-port node it
    is `error[ambiguous-port]`.
    """
    node, separator, port = name.partition(PORT_SEPARATOR)
    return (node, port) if separator else (name, None)


@dataclass(eq=False)
class PrimitiveInstance(nir.NIRNode):
    """One node of a custom primitive: a definition, plus this node's values.

    ``params`` binds every declared parameter; a scalar means "this value for every
    neuron in this node" and an array means one value each.

    ``init`` overrides a state's initial value for this node only; the definition's
    ``init=`` is a scalar shared by every node using the primitive.

    ``range`` overrides a state's declared bound for this node only. Like the
    definition-level ``range=``, it is an assertion, not a clamp: it is checked against
    range inference (`error[range-violated]`).
    """

    primitive: PrimitiveDef
    params: dict[str, ParamValue]
    shape: tuple[int, ...]
    init: dict[str, ParamValue] = field(default_factory=dict)
    range: dict[str, tuple[ParamValue, ParamValue]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A primitive is elementwise, so every port carries the population shape and a
        # file stores `shape` alone.
        extent = np.array(self.shape, dtype=np.int64)
        self.input_type = {decl.name: extent for decl in self.primitive.inputs}
        self.output_type = {decl.name: extent for decl in self.primitive.outputs}

    @property
    def primitive_name(self) -> str:
        """The `/primitives` key this node references."""
        return self.primitive.name

    def to_dict(self) -> dict[str, Any]:
        """The file image of this node, minus the registry blob the writer owns.

        Parameters are plain siblings of ``type``, so downgrading a custom node to a
        vanilla one means deleting /primitives and rewriting the type string.
        `RESERVED_NODE_FIELDS` keeps a parameter from colliding with the keys around it.
        """
        image: dict[str, Any] = {
            "type": NODE_TYPE,
            "primitive": self.primitive.name,
            "shape": np.array(self.shape, dtype=np.int64),
        }
        image.update(self.params)
        if self.init:
            image["init"] = dict(self.init)
        if self.range:
            # `lo` and `hi` are stored separately, not stacked into one array, because
            # each may independently be a scalar or a per-neuron array. Stacking would
            # turn a scalar into an array and break round-trip fidelity.
            image["range"] = {
                name: {"lo": pair[0], "hi": pair[1]}
                for name, pair in self.range.items()
            }
        image["metadata"] = dict(self.metadata)
        return image


class NIRGraph(nir.NIRGraph):
    """A graph that may contain custom nodes. Otherwise the same as `nir.NIRGraph`.

    The library's type checking is off by default, because `check_types` raises
    ``NotImplementedError`` on any node with more than one input port. Instead, edges
    must name existing nodes and every node must be an instance rather than a class.
    """

    def __init__(
        self,
        nodes: dict[str, nir.NIRNode],
        edges: list[tuple[str, str]],
        metadata: dict[str, Any] | None = None,
        type_check: bool = False,
    ) -> None:
        _check_nodes(nodes)
        _check_edges(nodes, edges)
        super().__init__(
            nodes=nodes,
            edges=[(str(src), str(dst)) for src, dst in edges],
            metadata=dict(metadata or {}),
            type_check=type_check,
        )
        #: Versions recovered by `nirx.read`; `None` for a graph built in memory.
        self.nir_version: str | None = None
        self.nirx_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The file image, without going through ``asdict``.

        The library's version deep-copies every field first, which for a custom node
        means needlessly copying a whole `PrimitiveDef`.
        """
        return {
            "type": "NIRGraph",
            "nodes": {name: node.to_dict() for name, node in self.nodes.items()},
            "edges": list(self.edges),
            "metadata": dict(self.metadata),
        }


def _check_nodes(nodes: dict[str, nir.NIRNode]) -> None:
    for name, node in nodes.items():
        if isinstance(node, type) and issubclass(node, Primitive):
            raise NirxError(
                "type",
                f"node {name!r} is the class {node.__name__} rather than a node. A "
                f"primitive class is a node *type*: write {node.__name__}(...) with "
                f"its parameter values",
            )
        if not isinstance(node, nir.NIRNode):
            raise NirxError(
                "type", f"node {name!r} is a {type(node).__name__}, not a NIR node"
            )


def _check_edges(
    nodes: dict[str, nir.NIRNode], edges: list[tuple[str, str]]
) -> None:
    for edge in edges:
        if len(tuple(edge)) != 2:
            raise NirxError(
                "type", f"edge {edge!r} is not a (source, destination) pair"
            )
        for side in edge:
            name = endpoint(str(side))[0]
            if name not in nodes:
                raise NirxError(
                    "dangling-edge",
                    f"edge {tuple(edge)!r} names {name!r}, which is not a node in this "
                    f"graph. Nodes are {', '.join(sorted(nodes))}",
                )


# -- instantiation ---------------------------------------------------------------------


def instantiate(cls: type[Primitive], kwargs: dict[str, Any]) -> PrimitiveInstance:
    """Build a node from a primitive class and its parameter values.

    Errors are raised here so they point at the user's line.
    """
    ast = cls.primitive
    shape = kwargs.pop("shape", None)
    init = kwargs.pop("init", None) or {}
    node_range = kwargs.pop("range", None) or {}
    metadata = kwargs.pop("metadata", None) or {}

    declared = {decl.name: decl.dtype for decl in ast.params}
    unknown = sorted(set(kwargs) - set(declared))
    if unknown:
        raise NirxError(
            "unknown-param",
            f"{cls.__name__} has no parameter {', '.join(repr(n) for n in unknown)}; "
            f"it declares {', '.join(sorted(declared)) or 'none'}",
        )
    missing = sorted(set(declared) - set(kwargs))
    if missing:
        raise NirxError(
            "missing-param",
            f"{cls.__name__} needs a value for "
            f"{', '.join(repr(n) for n in missing)}. A parameter is a compile-time "
            f"constant with no default: every node binds every one",
        )

    params = {
        name: _coerce(kwargs[name], declared[name], f"{cls.__name__}.{name}")
        for name in sorted(kwargs)
    }
    states = {decl.name: decl.dtype for decl in ast.state}
    unknown_init = sorted(set(init) - set(states))
    if unknown_init:
        raise NirxError(
            "unknown-param",
            f"init={{...}} names {', '.join(repr(n) for n in unknown_init)}, which "
            f"{cls.__name__} does not declare as state; its state is "
            f"{', '.join(sorted(states)) or 'none'}",
        )
    overrides = {
        name: _coerce(init[name], states[name], f"{cls.__name__}.init[{name!r}]")
        for name in sorted(init)
    }

    unknown_range = sorted(set(node_range) - set(states))
    if unknown_range:
        raise NirxError(
            "unknown-param",
            f"range={{...}} names {', '.join(repr(n) for n in unknown_range)}, which "
            f"{cls.__name__} does not declare as state; its state is "
            f"{', '.join(sorted(states)) or 'none'}",
        )
    range_overrides: dict[str, tuple[ParamValue, ParamValue]] = {}
    for name in sorted(node_range):
        pair = node_range[name]
        if not isinstance(pair, tuple | list) or len(pair) != 2:
            raise NirxError(
                "type",
                f"{cls.__name__}.range[{name!r}] is {pair!r}; a node-level range is a "
                f"(lo, hi) pair, the same shape `State(range=...)` takes at the "
                f"definition level",
            )
        lo = _coerce(pair[0], states[name], f"{cls.__name__}.range[{name!r}][0]")
        hi = _coerce(pair[1], states[name], f"{cls.__name__}.range[{name!r}][1]")
        # `lo > hi` is a malformed pair, not a range violation, so it is a type error
        # raised here at the user's line.
        if np.any(np.asarray(lo) > np.asarray(hi)):
            raise NirxError(
                "type",
                f"{cls.__name__}.range[{name!r}] = ({lo!r}, {hi!r}) has lo > hi",
            )
        range_overrides[name] = (lo, hi)

    return PrimitiveInstance(
        primitive=ast,
        params=params,
        shape=_resolve_shape(cls, shape, params, overrides, range_overrides),
        init=overrides,
        range=range_overrides,
        metadata=dict(metadata),
    )


def _resolve_shape(
    cls: type[Primitive],
    declared: object,
    params: dict[str, ParamValue],
    init: dict[str, ParamValue],
    range_overrides: dict[str, tuple[ParamValue, ParamValue]],
) -> tuple[int, ...]:
    """The population shape: from the array values, or from ``shape=``.

    Arrays in ``params``, ``init`` and node-level ``range`` all count. An all-scalar
    node carries no size, so it must pass ``shape=``.
    """
    range_halves = {
        f"{name}[{half}]": value
        for name, pair in range_overrides.items()
        for half, value in zip(("lo", "hi"), pair, strict=True)
    }
    arrays = {
        name: value.shape
        for name, value in (*params.items(), *init.items(), *range_halves.items())
        if isinstance(value, np.ndarray)
    }
    inferred = sorted(set(arrays.values()))
    if len(inferred) > 1:
        spelled = "; ".join(
            f"{name}{tuple(shape)}" for name, shape in sorted(arrays.items())
        )
        raise NirxError(
            "shape-mismatch",
            f"{cls.__name__}'s array values disagree about the population shape: "
            f"{spelled}",
        )

    if declared is None:
        if not inferred:
            raise NirxError(
                "missing-shape",
                f"{cls.__name__} was given only scalar values, so its population size "
                f"is unknown. Pass shape=(N,) — a scalar means 'this value for every "
                f"neuron', which says nothing about how many there are",
            )
        return tuple(int(dim) for dim in inferred[0])

    stated = tuple(
        int(dim) for dim in np.atleast_1d(np.asarray(declared, dtype=np.int64))
    )
    if inferred and inferred[0] != stated:
        spelled = "; ".join(
            f"{name}{tuple(shape)}" for name, shape in sorted(arrays.items())
        )
        raise NirxError(
            "shape-mismatch",
            f"{cls.__name__} was given shape={stated}, but its array values are "
            f"shaped {spelled}",
        )
    return stated


def _coerce(value: object, dtype: DType, what: str) -> ParamValue:
    """Normalize a bound value, and hold it to its declared type.

    Every value becomes a Python scalar or an ndarray, here and on read alike, so a
    graph equals its round trip: HDF5 returns numpy scalars or 0-d arrays where the user
    wrote Python floats.
    """
    if isinstance(value, np.generic | np.ndarray) and np.ndim(value) == 0:
        value = value.item()
    elif isinstance(value, list | tuple | np.ndarray):
        value = np.asarray(value)

    if not isinstance(value, bool | int | float | np.ndarray):
        raise NirxError(
            "type",
            f"{what} is a {type(value).__name__}; a parameter value is a scalar or an "
            f"array of them",
        )
    return _to_dtype(value, dtype, what)


def _to_dtype(value: ParamValue, dtype: DType, what: str) -> ParamValue:
    """Narrow an integral value to its declared type; reject one that is not integral.

    A `real` declaration accepts any number; its storage is decided per target.
    """
    if dtype is DType.REAL:
        return value
    if isinstance(value, np.ndarray):
        if not np.all(np.isfinite(value)) or not np.all(value == np.floor(value)):
            raise NirxError(
                "type",
                f"{what} is declared {dtype} but was given non-integral values",
            )
        return value.astype(np.bool_ if dtype is DType.BOOL else np.int64)
    if isinstance(value, bool):
        return value if dtype is DType.BOOL else int(value)
    if float(value) != int(value):
        raise NirxError(
            "type", f"{what} is declared {dtype} but was given {value!r}"
        )
    return bool(value) if dtype is DType.BOOL else int(value)
