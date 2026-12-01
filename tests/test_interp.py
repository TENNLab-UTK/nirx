"""Reference semantics, the per-neuron kernel, and that folding preserves meaning.

Structural tests pass with a wrong ``shr``; these do not.
"""

from __future__ import annotations

import math
import random

import pytest

from nirx.diagnostics import NirxError
from nirx.primitives.dsl import Primitive
from nirx.primitives.expr import Literal, PrimitiveDef
from nirx.primitives.interp import StepResult, initial_state, step
from nirx.primitives.ops import LEAVES, OPS, apply
from nirx.primitives.types import DType
from tests.corpus import BINDINGS

TRIALS = 25


def _random_value(dtype: DType, rng: random.Random) -> Literal:
    match dtype:
        case DType.BOOL:
            return rng.choice([True, False])
        case DType.INT:
            return rng.randint(-8, 8)
        case DType.REAL:
            return rng.uniform(-2.0, 2.0)
    raise AssertionError(dtype)  # pragma: no cover


def _random_environment(
    ast: PrimitiveDef, rng: random.Random
) -> tuple[dict[str, Literal], dict[str, Literal], list[float]]:
    state = {decl.name: _random_value(decl.dtype, rng) for decl in ast.state}
    inputs = {decl.name: _random_value(decl.dtype, rng) for decl in ast.inputs}
    taps = [rng.random() for _ in range(ast.rng_taps)]
    return state, inputs, taps


# -- the registry ----------------------------------------------------------------------


def test_every_op_has_reference_semantics() -> None:
    """Every non-leaf op has an ``fn``."""
    for name, sig in OPS.items():
        if name in LEAVES:
            assert sig.fn is None, f"{name} is a leaf and computes nothing"
        else:
            assert sig.fn is not None, f"{name} has no reference semantics"


# -- the pinned identities -------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "amount", "expected"),
    [(8, 1, 4), (-7, 1, -4), (-1, 3, -1), (7, 0, 7), (5, 40, 0), (-5, 40, -1)],
)
def test_shr_is_floor_division_by_a_power_of_two(
    value: int, amount: int, expected: int
) -> None:
    """`x >> k == floor(x / 2**k)`, not C-style truncation."""
    assert apply("shr", [value, amount], DType.INT) == expected
    assert expected == math.floor(value / 2**amount)


@pytest.mark.parametrize("value", [-9, -8, -1, 0, 1, 7, 8])
def test_shift_and_divide_agree(value: int) -> None:
    """`v >> 1` and `v // 2` agree on negative values."""
    assert apply("shr", [value, 1], DType.INT) == apply(
        "floordiv", [value, 2], DType.INT
    )
    assert apply("shl", [value, 3], DType.INT) == value * 8


@pytest.mark.parametrize("value", [-7, -1, 0, 1, 7])
def test_mod_is_floored_and_consistent_with_floordiv(value: int) -> None:
    quotient = apply("floordiv", [value, 3], DType.INT)
    remainder = apply("mod", [value, 3], DType.INT)
    assert quotient * 3 + remainder == value


def test_sigmoid_does_not_overflow_on_a_large_negative_input() -> None:
    """The naive sigmoid overflows on large negative inputs."""
    assert apply("sigmoid", [-800.0], DType.REAL) == pytest.approx(0.0)
    assert apply("sigmoid", [800.0], DType.REAL) == pytest.approx(1.0)


def test_clamp_bounds_from_both_sides() -> None:
    assert apply("clamp", [5.0, 0.0, 1.0], DType.REAL) == 1.0
    assert apply("clamp", [-5.0, 0.0, 1.0], DType.REAL) == 0.0


def test_results_are_coerced_to_the_call_sites_type() -> None:
    """Python's promotions are not the DSL's: `min(True, 2)` is `True`, not `1`."""
    assert apply("min", [True, 2], DType.INT) == 1
    assert isinstance(apply("min", [True, 2], DType.INT), int)
    assert apply("add", [1, 2], DType.REAL) == 3.0


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("div", [1.0, 0.0], "division-by-zero"),
        ("floordiv", [1, 0], "division-by-zero"),
        ("mod", [1, 0], "division-by-zero"),
        ("log", [0.0], "log-domain"),
        ("log", [-1.0], "log-domain"),
        ("exp", [1000.0], "non-finite"),
        ("shr", [1, -1], "negative-shift"),
        ("shl", [1, -1], "negative-shift"),
    ],
)
def test_domain_errors_carry_their_own_code(
    name: str, args: list[Literal], code: str
) -> None:
    with pytest.raises(NirxError) as caught:
        apply(name, args, DType.REAL if name in {"div", "log", "exp"} else DType.INT)
    assert caught.value.code == code
    assert caught.value.span is None, "the caller attaches the span, not the table"


# -- the kernel ------------------------------------------------------------------------


def test_initial_state_comes_from_the_declarations(
    corpus_primitive: type[Primitive],
) -> None:
    ast = corpus_primitive.primitive
    assert initial_state(ast) == {decl.name: decl.init for decl in ast.state}


def test_a_step_produces_every_result(corpus_primitive: type[Primitive]) -> None:
    ast = corpus_primitive.primitive
    rng = random.Random(0)
    state, inputs, taps = _random_environment(ast, rng)
    result = step(
        ast,
        params=BINDINGS[corpus_primitive.primitive_name],
        state=state,
        inputs=inputs,
        rng=taps,
    )
    assert set(result.state) == {decl.name: 0 for decl in ast.state}.keys()
    assert set(result.outputs) == set(ast.output_values)
    assert (result.fired is None) is (ast.kind == "non_spiking")


def test_evaluation_is_deterministic(corpus_primitive: type[Primitive]) -> None:
    ast = corpus_primitive.primitive
    params = BINDINGS[corpus_primitive.primitive_name]
    state, inputs, taps = _random_environment(ast, random.Random(1))
    first = step(ast, params=params, state=state, inputs=inputs, rng=taps)
    second = step(ast, params=params, state=state, inputs=inputs, rng=taps)
    assert first == second


def test_a_missing_binding_is_reported(corpus_primitive: type[Primitive]) -> None:
    ast = corpus_primitive.primitive
    if not ast.params:
        pytest.skip("no parameters to omit")
    state, inputs, taps = _random_environment(ast, random.Random(2))
    with pytest.raises(NirxError) as caught:
        step(ast, params={}, state=state, inputs=inputs, rng=taps)
    assert caught.value.code == "unbound"


def test_an_undeclared_binding_is_reported() -> None:
    from tests.corpus.primitives import Scale

    with pytest.raises(NirxError) as caught:
        step(
            Scale.primitive,
            params={"scale": 2.0, "nope": 1.0},
            state={},
            inputs={"i": 1.0},
        )
    assert caught.value.code == "unbound"


def test_too_few_rng_taps_are_reported() -> None:
    from tests.corpus.primitives import NoisyLIF

    ast = NoisyLIF.primitive
    with pytest.raises(NirxError) as caught:
        step(
            ast,
            params=BINDINGS["NoisyLIF"],
            state=initial_state(ast),
            inputs={"i": 0.5},
            rng=[0.5],
        )
    assert caught.value.code == "unbound"


# -- folding preserves meaning ---------------------------------------------------------


def _agree(left: StepResult, right: StepResult) -> None:
    assert left.fired == right.fired
    assert set(left.state) == set(right.state)
    for name, value in left.state.items():
        assert value == pytest.approx(right.state[name])
    for name, value in left.outputs.items():
        assert value == pytest.approx(right.outputs[name])






