"""The op registry's type rules, and the DSL-level behavior that depends on them."""

from __future__ import annotations

from pathlib import Path

import pytest

from nirx.diagnostics import NirxError
from nirx.primitives.expr import Builder
from nirx.primitives.ops import OPS, CostTier, result_type
from nirx.primitives.types import DType, promote
from tests.conftest import load_primitive

REAL, INT, BOOL = DType.REAL, DType.INT, DType.BOOL


@pytest.mark.parametrize(
    ("op", "args", "expected"),
    [
        # Arithmetic promotes, and never yields bool: `a + fired` counts spikes.
        ("add", (INT, REAL), REAL),
        ("add", (BOOL, BOOL), INT),
        ("add", (BOOL, REAL), REAL),
        ("mul", (INT, INT), INT),
        ("neg", (BOOL,), INT),
        ("clamp", (INT, INT, REAL), REAL),
        # True division is always real, which is why it is never integer-closed.
        ("div", (INT, INT), REAL),
        ("exp", (INT,), REAL),
        # Integer-only ops.
        ("floordiv", (INT, INT), INT),
        ("shr", (INT, BOOL), INT),
        ("bitand", (INT, INT), INT),
        # Booleans.
        ("and", (BOOL, BOOL), BOOL),
        ("not", (BOOL,), BOOL),
        # Comparison always yields bool, whatever it compares.
        ("lt", (REAL, INT), BOOL),
        ("eq", (BOOL, BOOL), BOOL),
        # The only real-to-int paths.
        ("floor", (REAL,), INT),
        ("ceil", (REAL,), INT),
        ("select", (BOOL, INT, REAL), REAL),
    ],
)
def test_result_types(op: str, args: tuple[DType, ...], expected: DType) -> None:
    assert result_type(op, args) is expected


@pytest.mark.parametrize(
    ("op", "args"),
    [
        ("floordiv", (REAL, INT)),  # integer-only rejects reals
        ("mod", (INT, REAL)),
        ("shl", (REAL, INT)),
        ("and", (INT, BOOL)),  # no truthiness
        ("not", (REAL,)),
        ("select", (INT, INT, INT)),  # condition must be bool
    ],
)
def test_type_violations(op: str, args: tuple[DType, ...]) -> None:
    with pytest.raises(NirxError) as caught:
        result_type(op, args)
    assert caught.value.code == "type"


def test_arity_is_enforced() -> None:
    with pytest.raises(NirxError) as caught:
        result_type("add", (INT,))
    assert caught.value.code == "arity"


def test_promotion_lattice() -> None:
    assert promote(BOOL, INT) is INT
    assert promote(INT, REAL) is REAL
    assert promote(REAL, BOOL) is REAL
    assert promote(INT, INT) is INT


def test_every_op_has_a_cost_tier() -> None:
    assert all(isinstance(sig.cost, CostTier) for sig in OPS.values())


def test_variable_shifts_are_cheap_not_free() -> None:
    """A runtime shift amount is a barrel shifter, not a wire."""
    assert OPS["shl"].cost is CostTier.CHEAP
    assert OPS["shr"].cost is CostTier.CHEAP
    assert OPS["add"].cost is CostTier.FREE
    assert OPS["exp"].cost is CostTier.EXPENSIVE


def test_integer_closure_flags() -> None:
    """The ``integer_closed`` flags of the ops."""
    assert OPS["shr"].integer_closed
    assert OPS["floordiv"].integer_closed
    assert not OPS["div"].integer_closed
    assert not OPS["exp"].integer_closed


def test_commutative_operands_are_sorted() -> None:
    """`a + b` and `b + a` intern to one node."""
    builder = Builder()
    a = builder.param("a", REAL)
    b = builder.param("b", REAL)
    assert builder.op("add", a, b) == builder.op("add", b, a)
    assert builder.op("sub", a, b) != builder.op("sub", b, a)


def test_hash_consing_shares_identical_expressions() -> None:
    builder = Builder()
    tau = builder.param("tau", REAL)
    one = builder.const(1)
    assert builder.op("div", one, tau) == builder.op("div", one, tau)


def test_uniform_draws_are_independent() -> None:
    """Each `uniform()` is a distinct input; hash-consing must not merge them."""
    builder = Builder()
    assert builder.rng() != builder.rng()


# -- the rules as a user meets them ---------------------------------------------


def test_shift_by_a_runtime_amount_is_allowed(tmp_path: Path) -> None:
    ast = load_primitive(
        "class P(nirx.SpikingPrimitive):\n"
        "    v = nirx.State(dtype=int, init=0)\n"
        "    k = nirx.Param(dtype=int)\n"
        "    v_th = nirx.Param(dtype=int)\n"
        "    i = nirx.InputPort(dtype=int)\n\n"
        "    def step(self) -> None:\n"
        "        self.v = (self.v >> self.k) + self.i\n"
        "        self.fired = self.v >= self.v_th\n",
        tmp_path,
    )
    shift = next(node for node in ast.values if node.op == "shr")
    assert ast.values[shift.args[1]].op == "param"


def test_chained_comparison_shares_its_middle_value(tmp_path: Path) -> None:
    ast = load_primitive(
        "class P(nirx.SpikingPrimitive):\n"
        "    v = nirx.State(init=0.0)\n"
        "    i = nirx.InputPort()\n\n"
        "    def step(self) -> None:\n"
        "        self.v = self.i\n"
        "        self.fired = 0.0 < self.v < 1.0\n",
        tmp_path,
    )
    assert sum(1 for node in ast.values if node.op == "and") == 1
    assert sum(1 for node in ast.values if node.op == "input") == 1


def test_for_loops_unroll(tmp_path: Path) -> None:
    ast = load_primitive(
        "class P(nirx.NonSpikingPrimitive):\n"
        "    i = nirx.InputPort()\n\n"
        "    def step(self) -> None:\n"
        "        total = self.i\n"
        "        for k in range(3):\n"
        "            total = total + k\n"
        "        self.output = total\n",
        tmp_path,
    )
    # Three unrolled additions; `+ 0` is not folded away.
    assert sum(1 for node in ast.values if node.op == "add") == 3


def test_augmented_assignment_is_sugar(tmp_path: Path) -> None:
    plain = load_primitive(
        "class P(nirx.NonSpikingPrimitive):\n"
        "    v = nirx.State(init=0.0)\n"
        "    i = nirx.InputPort()\n\n"
        "    def step(self) -> None:\n"
        "        self.v = self.v + self.i\n"
        "        self.output = self.v\n",
        tmp_path,
    )
    sugared = load_primitive(
        "class P(nirx.NonSpikingPrimitive):\n"
        "    v = nirx.State(init=0.0)\n"
        "    i = nirx.InputPort()\n\n"
        "    def step(self) -> None:\n"
        "        self.v += self.i\n"
        "        self.output = self.v\n",
        tmp_path,
    )
    from nirx.primitives import encode

    assert encode(plain) == encode(sugared)


def test_stochastic_is_inferred() -> None:
    from nirx.library import ALIF
    from tests.corpus.primitives import NoisyLIF

    assert NoisyLIF.primitive.stochastic
    assert NoisyLIF.primitive.rng_taps == 2
    assert not ALIF.primitive.stochastic


def test_tuple_assignment_is_parallel(tmp_path: Path) -> None:
    """`a, b = b, a` swaps rather than duplicating."""
    ast = load_primitive(
        "class P(nirx.NonSpikingPrimitive):\n"
        "    a = nirx.State(init=1.0)\n"
        "    b = nirx.State(init=2.0)\n"
        "    i = nirx.InputPort()\n\n"
        "    def step(self) -> None:\n"
        "        self.a, self.b = self.b, self.a\n"
        "        self.output = self.a + self.b + self.i * 0.0\n",
        tmp_path,
    )
    assert ast.values[ast.state_next["a"]].name == "b"
    assert ast.values[ast.state_next["b"]].name == "a"
