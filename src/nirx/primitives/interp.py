"""The reference interpreter: one primitive, one neuron, one timestep.

A graph-level evaluator wraps this kernel in a driver that walks the graph, applies
delays and routes edges. It shares `ops.apply` with constant folding, so evaluating a
primitive before and after folding checks that folding preserves meaning.

Evaluation is a single forward pass: value ids are topologically ordered, so every
operand is computed before it is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nirx.diagnostics import NirxError
from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.ops import apply, coerce_literal
from nirx.primitives.types import DType

__all__ = ["StepResult", "initial_state", "step"]


@dataclass(frozen=True, slots=True)
class StepResult:
    """What one timestep produces. ``fired`` is ``None`` for a non-spiking primitive."""

    state: dict[str, Literal]
    outputs: dict[str, Literal]
    fired: bool | None


def initial_state(ast: PrimitiveDef) -> dict[str, Literal]:
    """The state register contents at ``t = 0``, from the declared ``init=`` values.

    An `init` value never binds ``state_in`` for constant folding: the register is
    mutable from the first timestep on.
    """
    return {decl.name: coerce_literal(decl.init, decl.dtype) for decl in ast.state}


def _supplied(
    values: Mapping[str, Literal], name: str, kind: str, dtype: DType
) -> Literal:
    try:
        value = values[name]
    except KeyError:
        raise NirxError(
            "unbound", f"no value supplied for {kind} {name!r}"
        ) from None
    # Only an input port gets a user-facing context: its value comes from graph data,
    # so a non-integral value on an `int` port is a user error. State is only ever
    # set through `coerce_literal` here, and parameters are checked at graph level.
    context = f"input port {name!r}" if kind == "input port" else None
    return coerce_literal(value, dtype, context=context)


def _check_declared(
    values: Mapping[str, Literal], declared: frozenset[str], kind: str
) -> None:
    extra = sorted(set(values) - declared)
    if extra:
        raise NirxError("unbound", f"{extra[0]!r} is not a {kind} of this primitive")


def step(
    ast: PrimitiveDef,
    *,
    params: Mapping[str, Literal],
    state: Mapping[str, Literal],
    inputs: Mapping[str, Literal],
    rng: Sequence[float] = (),
) -> StepResult:
    """Evaluate one timestep.

    ``rng`` supplies the ξ taps in index order; ``ast.rng_taps`` says how many a
    primitive draws. Taking them as input keeps this function pure.
    """
    _check_declared(params, frozenset(decl.name for decl in ast.params), "parameter")
    _check_declared(state, frozenset(decl.name for decl in ast.state), "state variable")
    _check_declared(inputs, frozenset(decl.name for decl in ast.inputs), "input port")

    computed: list[Literal] = []
    for node in ast.values:
        value: Literal
        match node.op:
            case "const":
                if node.value is None:  # pragma: no cover - lowering guarantees it
                    raise NirxError("internal", "const node carries no value")
                value = coerce_literal(node.value, node.type)
            case "param":
                value = _supplied(params, node.name or "", "parameter", node.type)
            case "state_in":
                value = _supplied(state, node.name or "", "state variable", node.type)
            case "input":
                value = _supplied(inputs, node.name or "", "input port", node.type)
            case "rng":
                index = node.index or 0
                if index >= len(rng):
                    raise NirxError(
                        "unbound",
                        f"this primitive draws {ast.rng_taps} uniform() value(s); "
                        f"{len(rng)} supplied",
                    )
                value = coerce_literal(rng[index], node.type)
            case _:
                value = apply(
                    node.op, [computed[arg] for arg in node.args], node.type
                )
        computed.append(value)

    dtypes = {decl.name: decl.dtype for decl in ast.state}
    return StepResult(
        state={
            name: coerce_literal(computed[value_id], dtypes[name])
            for name, value_id in ast.state_next.items()
        },
        outputs={
            name: computed[value_id] for name, value_id in ast.output_values.items()
        },
        fired=None if ast.fired is None else bool(computed[ast.fired]),
    )
