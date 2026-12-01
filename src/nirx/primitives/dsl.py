"""Primitive declarations and the two primitive base classes.

A primitive class is a type descriptor, not a class you instantiate. Defining one
lowers it immediately, so a malformed body fails at import with an exact source line.
Declarations take a Python builtin as dtype (``State(dtype=int)``); ``float`` means
``real``, the default.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, overload

from nirx.diagnostics import NirxError
from nirx.primitives.expr import PrimitiveDef
from nirx.primitives.types import DType, dtype_from_python
from nirx.primitives.value import Value

__all__ = [
    "InputPort",
    "NonSpikingPrimitive",
    "OutputPort",
    "Param",
    "Primitive",
    "SpikingPrimitive",
    "State",
]

Scalar = bool | int | float
Assignable = Value | float | int | bool


class _Declaration:
    """Common machinery for the four declaration kinds."""

    __slots__ = ("dtype", "name", "order")

    _counter: ClassVar[int] = 0

    def __init__(self, dtype: type) -> None:
        self.dtype: DType = dtype_from_python(dtype)
        self.name: str = ""
        _Declaration._counter += 1
        self.order: int = _Declaration._counter

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    # The overloads make `self.v` a Value inside step() while `Klass.v` stays the
    # declaration, so both the DSL body and introspection type-check.
    @overload
    def __get__(self, obj: None, objtype: type | None = None) -> Any: ...

    @overload
    def __get__(self, obj: object, objtype: type | None = None) -> Value: ...

    def __get__(self, obj: object | None, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        raise NirxError(
            "not-executable",
            f"{self.name!r} has no runtime value: primitive bodies are parsed, not "
            f"executed",
        )

    def __set__(self, obj: object, value: Assignable) -> None:
        raise NirxError(
            "not-executable",
            f"{self.name!r} cannot be assigned at runtime: primitive bodies are "
            f"parsed, not executed",
        )


class State(_Declaration):
    """Per-neuron state, mutable at runtime. The only mutable declaration kind.

    ``init`` is the value at ``t = 0``. It is a scalar because the definition is shared
    by every node using it; a node may override it with a scalar or an array.

    ``range`` is an assertion, not a clamp: it promises the value stays inside the
    interval, which lets a compiler narrow the register. A violation is reported as an
    error.
    """

    __slots__ = ("init", "range")

    def __init__(
        self,
        *,
        dtype: type = float,
        init: Scalar = 0.0,
        range: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(dtype)
        self.init = init
        self.range = range


class Param(_Declaration):
    """A compile-time constant.

    Whether it is uniform or per-neuron depends on the values each node binds.
    """

    __slots__ = ()

    def __init__(self, *, dtype: type = float) -> None:
        super().__init__(dtype)


class InputPort(_Declaration):
    """A named input, already weighted and summed by upstream nodes.

    Connectivity belongs to the NIR graph: a custom primitive sits downstream of an
    `Affine`, never in place of one.
    """

    __slots__ = ()

    def __init__(self, *, dtype: type = float) -> None:
        super().__init__(dtype)


class OutputPort(_Declaration):
    """An additional named output. ``output`` always exists without being declared.

    The dtype is inferred from what ``step()`` assigns.
    """

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__(float)


class Primitive:
    """Base of both primitive kinds. Not usable directly.

    Subclasses are lowered at class-creation time; the resulting AST is on
    ``cls.primitive`` and its registry key on ``cls.primitive_name``.
    """

    kind: ClassVar[Literal["spiking", "non_spiking"]]
    primitive: ClassVar[PrimitiveDef]
    primitive_name: ClassVar[str]

    #: Assigned by ``step()`` in a spiking primitive; unavailable otherwise.
    fired: Value
    #: The default output port. Writing to it in ``step()`` defines it.
    output: Value
    #: Reads of state as of the start of the timestep.
    prev: _Prev

    def __init_subclass__(
        cls, *, primitive_name: str | None = None, **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__name__ in ("SpikingPrimitive", "NonSpikingPrimitive"):
            return
        base = cls.__mro__[1]
        if base not in (SpikingPrimitive, NonSpikingPrimitive):
            raise NirxError(
                "primitive-inheritance",
                f"{cls.__name__} subclasses {base.__name__}, but a primitive may only "
                f"derive directly from SpikingPrimitive or NonSpikingPrimitive. "
                f"Primitive identity is the AST, not the Python class, so inheritance "
                f"buys no reuse — write a second definition",
            )
        from nirx.primitives.lower import lower_class

        cls.primitive_name = primitive_name or cls.__name__
        cls.primitive = lower_class(cls)

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        """Bind parameter values, producing a graph node rather than a ``cls``.

        Returns a `PrimitiveInstance` carrying the AST. Python skips ``__init__`` when
        ``__new__`` returns something that is not an instance of the class.

        The import is local because `nirx.authoring` imports `nir`, and the DSL must
        work without it.
        """
        from nirx.authoring import instantiate

        if args:
            raise NirxError(
                "type",
                f"{cls.__name__}(...) takes parameter values by keyword: the "
                f"declaration order of a primitive is not part of its interface",
            )
        return instantiate(cls, kwargs)

    def step(self) -> None:
        """One discrete timestep. Overridden by every primitive; never executed."""
        raise NotImplementedError


class _Prev:
    """Typing shim for ``self.prev.v``; resolved structurally during lowering."""

    def __getattr__(self, name: str) -> Value:  # pragma: no cover - typing only
        raise NirxError(
            "not-executable", "primitive bodies are parsed, not executed"
        )


class SpikingPrimitive(Primitive):
    """A primitive that assigns ``self.fired`` exactly once, at statement top level."""

    kind: ClassVar[Literal["spiking", "non_spiking"]] = "spiking"


class NonSpikingPrimitive(Primitive):
    """A primitive that never assigns or reads ``self.fired``."""

    kind: ClassVar[Literal["spiking", "non_spiking"]] = "non_spiking"


def declarations(cls: type[Primitive]) -> list[_Declaration]:
    """Every declaration on a primitive class, in source order."""
    found = [
        value for value in cls.__dict__.values() if isinstance(value, _Declaration)
    ]
    return sorted(found, key=lambda decl: decl.order)
