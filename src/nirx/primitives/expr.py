"""The primitive AST: one flat value table per primitive, plus result maps.

The table is a hash-consed, topologically ordered DAG. Statement order matters only
during lowering, where it decides which value a read of ``self.v`` resolves to; after
that the table is evaluated in a single forward pass.

Phases (``pre_fire``, ``fire``, ``post_fire``) partition the table, so a value used both
before and after the ``self.fired`` assignment is one node. Each value belongs to the
phase it is first defined in; hoisting a pure expression earlier is always legal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from nirx.diagnostics import NirxError, Span
from nirx.primitives.ops import LEAVES, Literal, TypeRule, result_type, signature
from nirx.primitives.types import DType, widens_to

__all__ = [
    "Builder",
    "ExprNode",
    "InputDecl",
    "Literal",
    "OutputDecl",
    "ParamDecl",
    "Phases",
    "PrimitiveDef",
    "StateDecl",
    "canonicalize",
    "prune",
]


@dataclass(frozen=True, slots=True)
class ExprNode:
    """One entry in the value table.

    Leaves are ops with no arguments, so every node has the same shape. ``name`` is set
    for ``param``/``state_in``/``input``, ``value`` for ``const``, ``index`` for
    ``rng``.
    """

    op: str
    args: tuple[int, ...]
    type: DType
    name: str | None = None
    value: Literal | None = None
    index: int | None = None

    @property
    def key(self) -> tuple[object, ...]:
        return (self.op, self.args, self.type, self.name, self.value, self.index)


@dataclass(frozen=True, slots=True)
class StateDecl:
    name: str
    dtype: DType
    init: Literal
    range: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class ParamDecl:
    name: str
    dtype: DType


@dataclass(frozen=True, slots=True)
class InputDecl:
    name: str
    dtype: DType


@dataclass(frozen=True, slots=True)
class OutputDecl:
    """Output dtypes are inferred from the assigned expression, never declared."""

    name: str
    dtype: DType


@dataclass(frozen=True, slots=True)
class Phases:
    """A partition of the value table. Non-spiking primitives use ``pre_fire`` only."""

    pre_fire: tuple[int, ...] = ()
    fire: tuple[int, ...] = ()
    post_fire: tuple[int, ...] = ()

    def of(self, value_id: int) -> str:
        if value_id in self.fire:
            return "fire"
        if value_id in self.post_fire:
            return "post_fire"
        return "pre_fire"


@dataclass(frozen=True, slots=True)
class PrimitiveDef:
    """A complete primitive definition. This, not a Python class, is the identity."""

    name: str
    kind: str  # "spiking" | "non_spiking"
    state: tuple[StateDecl, ...]
    params: tuple[ParamDecl, ...]
    inputs: tuple[InputDecl, ...]
    outputs: tuple[OutputDecl, ...]
    values: tuple[ExprNode, ...]
    phases: Phases
    state_next: dict[str, int]
    output_values: dict[str, int]
    fired: int | None = None
    schema: int = 1
    spans: dict[int, Span] = field(default_factory=dict, compare=False)

    @property
    def rng_taps(self) -> int:
        return sum(1 for node in self.values if node.op == "rng")

    @property
    def stochastic(self) -> bool:
        """An inferred property, not a declaration."""
        return self.rng_taps > 0


def canonicalize(ast: PrimitiveDef) -> PrimitiveDef:
    """Renumber the value table into a structural order, independent of authoring order.

    Without this, two spellings of the same DAG serialize to different bytes, and
    ``parse(print(ast)) == ast`` fails because the printer reconstructs statements
    rather than reproducing them.

    The order is a Kahn topological sort run per phase, so the phase partition survives,
    with ties broken by a total structural key. Canonicalizing a canonical AST is the
    identity.
    """
    assigned: dict[int, int] = {}
    order: list[int] = []

    def canonical_args(node: ExprNode) -> tuple[int, ...]:
        """Remapped operands, re-sorted for commutative binary ops.

        The builder sorted them by build ids, which renumbering invalidates; without
        re-sorting, ``a * b`` would not round-trip. Hash-consing already merged both
        orders, so re-sorting never collides two distinct nodes.
        """
        args = tuple(assigned[arg] for arg in node.args)
        if len(args) == 2 and signature(node.op).commutative:
            return tuple(sorted(args))
        return args

    def key(value_id: int) -> tuple[object, ...]:
        node = ast.values[value_id]
        return (
            node.op,
            str(node.type),
            node.name or "",
            repr(node.value),
            -1 if node.index is None else node.index,
            canonical_args(node),
        )

    for phase_ids in (ast.phases.pre_fire, ast.phases.fire, ast.phases.post_fire):
        remaining = set(phase_ids)
        while remaining:
            ready = [
                value_id for value_id in remaining
                if all(arg in assigned for arg in ast.values[value_id].args)
            ]
            if not ready:  # pragma: no cover - the DAG is acyclic by construction
                raise NirxError("internal", "value table is not acyclic")
            for value_id in sorted(ready, key=key):
                assigned[value_id] = len(order)
                order.append(value_id)
                remaining.discard(value_id)

    values = tuple(
        ExprNode(
            node.op,
            canonical_args(node),
            node.type,
            node.name,
            node.value,
            node.index,
        )
        for node in (ast.values[old] for old in order)
    )
    return PrimitiveDef(
        name=ast.name,
        kind=ast.kind,
        state=ast.state,
        params=ast.params,
        inputs=ast.inputs,
        outputs=ast.outputs,
        values=values,
        phases=Phases(
            pre_fire=tuple(sorted(assigned[i] for i in ast.phases.pre_fire)),
            fire=tuple(sorted(assigned[i] for i in ast.phases.fire)),
            post_fire=tuple(sorted(assigned[i] for i in ast.phases.post_fire)),
        ),
        state_next={name: assigned[i] for name, i in ast.state_next.items()},
        output_values={name: assigned[i] for name, i in ast.output_values.items()},
        fired=None if ast.fired is None else assigned[ast.fired],
        schema=ast.schema,
        spans={
            assigned[old]: span
            for old, span in ast.spans.items()
            if old in assigned
        },
    )


def prune(ast: PrimitiveDef) -> PrimitiveDef:
    """Drop values unreachable from the result maps, then renumber and canonicalize.

    Constant folding also needs this: an `if` on a compile-time condition deletes the
    untaken arm and everything only it used.

    ξ taps are renumbered densely: consumers read *k* taps as indices ``0..k-1``, so a
    dropped ``uniform()`` must not leave a gap.

    Assumes ids are topologically ordered.
    """
    roots = set(ast.state_next.values()) | set(ast.output_values.values())
    if ast.fired is not None:
        roots.add(ast.fired)

    live: set[int] = set()
    stack = list(roots)
    while stack:
        value_id = stack.pop()
        if value_id in live:
            continue
        live.add(value_id)
        stack.extend(ast.values[value_id].args)

    old_ids = sorted(live)
    remap = {old: new for new, old in enumerate(old_ids)}

    rng_index = 0
    values: list[ExprNode] = []
    for old in old_ids:
        node = ast.values[old]
        if node.op == "rng":
            values.append(ExprNode("rng", (), node.type, index=rng_index))
            rng_index += 1
        else:
            values.append(
                ExprNode(
                    node.op,
                    tuple(remap[arg] for arg in node.args),
                    node.type,
                    node.name,
                    node.value,
                    node.index,
                )
            )

    return canonicalize(
        PrimitiveDef(
            name=ast.name,
            kind=ast.kind,
            state=ast.state,
            params=ast.params,
            inputs=ast.inputs,
            outputs=ast.outputs,
            values=tuple(values),
            phases=Phases(
                pre_fire=tuple(remap[i] for i in ast.phases.pre_fire if i in remap),
                fire=tuple(remap[i] for i in ast.phases.fire if i in remap),
                post_fire=tuple(remap[i] for i in ast.phases.post_fire if i in remap),
            ),
            state_next={name: remap[i] for name, i in ast.state_next.items()},
            output_values={name: remap[i] for name, i in ast.output_values.items()},
            fired=None if ast.fired is None else remap[ast.fired],
            schema=ast.schema,
            spans={remap[old]: span for old, span in ast.spans.items() if old in remap},
        )
    )


class Builder:
    """Interns nodes into a value table.

    Hash-consing makes identical subexpressions one node, so sharing is explicit in the
    DAG. Commutative operands are sorted before interning, so ``a + b`` and ``b + a``
    are one node. Each ``uniform()`` occurrence is a distinct ``rng(k)`` leaf, so draws
    stay independent.
    """

    def __init__(self) -> None:
        self._nodes: list[ExprNode] = []
        self._index: dict[tuple[object, ...], int] = {}
        self._spans: dict[int, Span] = {}
        self._rng_count = 0

    # -- interning ---------------------------------------------------------------

    def _intern(self, node: ExprNode, span: Span | None) -> int:
        existing = self._index.get(node.key)
        if existing is not None:
            return existing
        value_id = len(self._nodes)
        self._nodes.append(node)
        self._index[node.key] = value_id
        if span is not None:
            # First occurrence wins: diagnostics point at the first spelling.
            self._spans[value_id] = span
        return value_id

    # -- leaves ------------------------------------------------------------------

    def const(self, value: Literal, span: Span | None = None) -> int:
        if isinstance(value, bool):
            dtype = DType.BOOL
        elif isinstance(value, int):
            dtype = DType.INT
        else:
            if not math.isfinite(value):
                raise NirxError(
                    "non-finite", f"{value!r} has no JSON encoding and is rejected",
                    span
                )
            # Normalize -0.0, so identical primitives cannot differ over a signed zero.
            if value == 0.0:
                value = 0.0
            dtype = DType.REAL
        return self._intern(ExprNode("const", (), dtype, value=value), span)

    def param(self, name: str, dtype: DType, span: Span | None = None) -> int:
        return self._intern(ExprNode("param", (), dtype, name=name), span)

    def state_in(self, name: str, dtype: DType, span: Span | None = None) -> int:
        return self._intern(ExprNode("state_in", (), dtype, name=name), span)

    def input(self, name: str, dtype: DType, span: Span | None = None) -> int:
        return self._intern(ExprNode("input", (), dtype, name=name), span)

    def rng(self, span: Span | None = None) -> int:
        index = self._rng_count
        self._rng_count += 1
        return self._intern(ExprNode("rng", (), DType.REAL, index=index), span)

    # -- operations --------------------------------------------------------------

    def op(self, name: str, *args: int, span: Span | None = None) -> int:
        sig = signature(name)
        if name in LEAVES:
            raise NirxError(
                "arity", f"{name} is a leaf and takes no arguments", span
            )
        arg_ids = self._widen_literals(name, tuple(args))
        if sig.commutative and len(arg_ids) == 2:
            # Binary operands only. Chains are never reassociated: (a+b)+c and a+(b+c)
            # differ in floating point and overflow differently in fixed point.
            arg_ids = tuple(sorted(arg_ids))
        try:
            dtype = result_type(name, tuple(self._nodes[i].type for i in arg_ids))
        except NirxError as error:
            raise NirxError(error.code, error.message, span) from None
        return self._intern(ExprNode(name, arg_ids, dtype), span)

    def _widen_literals(self, name: str, arg_ids: tuple[int, ...]) -> tuple[int, ...]:
        """Rewrite an int or bool literal to a real one when it meets a real operand.

        ``self.a + 1`` must mean ``self.a + 1.0``. In fixed point a real is stored
        scaled by ``2**f`` while an integer operand is not, so an unrewritten ``1``
        would add ``1/2**f``. ``mul`` is exempt: a real times an integer is already
        correct at scale ``f``, and a real constant would make it a truncating multiply.
        Only literals are rewritten; a runtime int or bool value mixed with a real is
        rejected at compile time.
        """
        sig = signature(name)
        if name == "mul" or sig.rule not in (
            TypeRule.PROMOTE, TypeRule.COMPARE, TypeRule.SELECT
        ):
            return arg_ids
        # a select's condition stays bool
        first = 1 if sig.rule is TypeRule.SELECT else 0
        if not any(self._nodes[i].type is DType.REAL for i in arg_ids[first:]):
            return arg_ids
        widened = []
        for position, i in enumerate(arg_ids):
            node = self._nodes[i]
            literal = node.op == "const" and node.type is not DType.REAL
            widen = position >= first and literal
            widened.append(self.coerce(i, DType.REAL) if widen else i)
        return tuple(widened)

    # -- access ------------------------------------------------------------------

    def type_of(self, value_id: int) -> DType:
        return self._nodes[value_id].type

    def node(self, value_id: int) -> ExprNode:
        return self._nodes[value_id]

    @property
    def nodes(self) -> list[ExprNode]:
        return self._nodes

    @property
    def spans(self) -> dict[int, Span]:
        return self._spans

    def coerce(self, value_id: int, target: DType, span: Span | None = None) -> int:
        """Check that a value may be widened to ``target``; never narrow implicitly.

        There is no cast op: ``bool -> int`` and ``int -> real`` are exact widenings,
        and every node carries its type. Literals are rewritten (``0`` to ``0.0``), so
        ``1.0 if fired else 0`` and ``1.0 if fired else 0.0`` become one node.
        """
        current = self.type_of(value_id)
        if current is target:
            return value_id
        if not widens_to(current, target):
            raise NirxError(
                "type",
                f"cannot narrow {current} to {target} implicitly; "
                f"use floor() or ceil()",
                span,
            )
        node = self._nodes[value_id]
        if node.op == "const" and node.value is not None:
            literal: Literal = (
                float(node.value) if target is DType.REAL else int(node.value)
            )
            return self.const(literal, span)
        return value_id
