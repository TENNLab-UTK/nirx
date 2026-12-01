"""The core op registry: signatures and reference semantics in one table.

Each op has a signature (arity, type rule), a reference implementation ``fn``, an
interval transfer function ``interval``, and the static facts ``commutative`` (operand
sorting), ``integer_closed`` (integer-only detection) and ``cost``. Keeping them in one
record means an op cannot be added without all of them.

Constant folding and the reference evaluator both evaluate through `apply`, so a folded
literal and a simulated value are the same number, not two numbers within a tolerance.

Domain errors (``1/0``, ``log(0)``, overflow to infinity, a negative shift) raise
`NirxError` without a span. The evaluator lets it propagate; the folder catches it and
poisons the value, so an error in a branch that folding deletes never reaches the user.
Interval functions never raise: a concrete domain error may never happen at runtime,
so they return a conservative bound instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum

import numpy as np

from nirx.diagnostics import NirxError
from nirx.primitives import interval as ivl
from nirx.primitives.interval import Interval
from nirx.primitives.types import DType, promote

__all__ = [
    "LEAVES",
    "OPS",
    "CostTier",
    "Literal",
    "OpSig",
    "TypeRule",
    "apply",
    "coerce_literal",
    "result_type",
    "signature",
]

#: Every value the DSL can hold. Mirrors `expr.Literal`, which imports it from here.
Literal = bool | int | float


class TypeRule(Enum):
    """How an op derives its result type from its argument types."""

    PROMOTE = "promote"  # common type of the arguments
    REAL_RESULT = "real_result"  # arguments widened to real, result real
    INT_ONLY = "int_only"  # arguments must be int (bool widens), result int
    BOOL_ONLY = "bool_only"  # arguments must be bool exactly, result bool
    COMPARE = "compare"  # arguments promoted, result bool
    REAL_TO_INT = "real_to_int"  # real or int argument, result int
    SELECT = "select"  # (bool, a, b) -> common type of a and b
    LEAF = "leaf"  # type comes from a declaration or a literal


class CostTier(StrEnum):
    """The cost of an operation, assuming runtime operands.

    A call site whose operands are all compile-time constants is `FREE`. A shift by a
    constant amount is a wire; the tier here assumes a runtime amount (a barrel
    shifter).
    """

    FREE = "free"
    CHEAP = "cheap"
    EXPENSIVE = "expensive"


@dataclass(frozen=True, slots=True)
class OpSig:
    name: str
    arity: int
    rule: TypeRule
    cost: CostTier
    commutative: bool = False
    integer_closed: bool = True
    #: Reference semantics. ``None`` for leaves. `apply` coerces the result to the call
    #: site's type, so an implementation may return whatever Python produces.
    fn: Callable[..., Literal] | None = None
    #: The interval transfer function: sound operand bounds in, a sound result bound
    #: out. ``None`` for leaves, whose bounds come from context.
    interval: Callable[..., Interval] | None = None


def _sig(
    name: str,
    arity: int,
    rule: TypeRule,
    cost: CostTier,
    fn: Callable[..., Literal] | None = None,
    *,
    commutative: bool = False,
    integer_closed: bool = True,
    interval: Callable[..., Interval] | None = None,
) -> OpSig:
    return OpSig(name, arity, rule, cost, commutative, integer_closed, fn, interval)


# -- reference semantics ---------------------------------------------------------------
#
# Named functions only where a bare Python operator is not enough: a domain guard, a
# numerically stable form, or a pinned rounding rule.


def _div(left: Literal, right: Literal) -> float:
    if right == 0:
        raise NirxError("division-by-zero", f"{left} / {right} divides by zero")
    return left / right


def _floordiv(left: Literal, right: Literal) -> int:
    if right == 0:
        raise NirxError("division-by-zero", f"{left} // {right} divides by zero")
    # Python's `//` floors, so `v // 2` and `v >> 1` agree on negative values.
    return int(left) // int(right)


def _mod(left: Literal, right: Literal) -> int:
    if right == 0:
        raise NirxError(
            "division-by-zero", f"{left} % {right} takes a modulus of zero"
        )
    # Floored, matching `_floordiv`, so `a == (a // b) * b + a % b` holds.
    return int(left) % int(right)


def _shift_amount(k: Literal) -> int:
    if k < 0:
        # Not a wrap, a mask, or a shift the other way.
        raise NirxError("negative-shift", f"shift amount {k} is negative")
    return int(k)


def _shl(value: Literal, k: Literal) -> int:
    # `x * 2**k`, exact and typed as an int.
    return int(value) * (1 << _shift_amount(k))


def _shr(value: Literal, k: Literal) -> int:
    # `floor(x / 2**k)`: Python's `>>` floors negative values too, unlike truncation.
    return int(value) >> _shift_amount(k)


def _exp(x: Literal) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        raise NirxError("non-finite", f"exp({x}) overflows to infinity") from None


def _log(x: Literal) -> float:
    if x <= 0:
        raise NirxError(
            "log-domain", f"log({x}) is undefined for a non-positive value"
        )
    return math.log(x)


def _sigmoid(x: Literal) -> float:
    # Branch on the sign so the exponent is never positive: the naive form overflows for
    # large negative x.
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    positive = math.exp(x)
    return positive / (1.0 + positive)


def _clamp(value: Literal, low: Literal, high: Literal) -> Literal:
    # `low > high` is not an error: this order makes `high` win.
    return min(max(value, low), high)


# -- interval semantics ---------------------------------------------------------------
#
# These never raise; a concrete domain error gets a conservative bound instead. Ops
# whose transfer function is in `interval.py` (`add`, `mul`, `div`, `exp`, `floor`,
# ...) have none here.


def _interval_sub(a: Interval, b: Interval) -> Interval:
    return Interval(a.lo - b.hi, a.hi - b.lo)


def _interval_neg(a: Interval) -> Interval:
    return Interval(-a.hi, -a.lo)


def _interval_min(a: Interval, b: Interval) -> Interval:
    return Interval(np.minimum(a.lo, b.lo), np.minimum(a.hi, b.hi))


def _interval_max(a: Interval, b: Interval) -> Interval:
    return Interval(np.maximum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def _interval_abs(a: Interval) -> Interval:
    nonneg = a.lo >= 0
    nonpos = a.hi <= 0
    lo = np.where(nonneg, a.lo, np.where(nonpos, -a.hi, 0.0))
    hi = np.where(nonneg, a.hi, np.where(nonpos, -a.lo, np.maximum(-a.lo, a.hi)))
    return Interval(lo, hi)


def _interval_clamp(x: Interval, low: Interval, high: Interval) -> Interval:
    return _interval_min(_interval_max(x, low), high)


def _log_no_raise(x: float) -> float:
    """`math.log`, returning ``-inf`` for a non-positive input instead of raising."""
    return math.log(x) if x > 0 else -math.inf


def _interval_log(a: Interval) -> Interval:
    # Monotonic increasing for `x > 0`; an endpoint at or below zero gives `-inf`.
    # Computed with `math.log`, as in the reference semantics, not `np.log`.
    lo = ivl.map_scalar(_log_no_raise, a.lo)
    hi = ivl.map_scalar(_log_no_raise, a.hi)
    return ivl.nudge_outward(Interval(np.minimum(lo, hi), np.maximum(lo, hi)))


def _interval_tanh(a: Interval) -> Interval:
    # Monotonic increasing; `math.tanh` saturates to ±1.0 at ±inf. Computed with the
    # reference function, not `np.tanh` (see `ivl.map_scalar`).
    return ivl.nudge_outward(
        Interval(ivl.map_scalar(math.tanh, a.lo), ivl.map_scalar(math.tanh, a.hi))
    )


def _interval_sigmoid(a: Interval) -> Interval:
    # Reuses the reference `_sigmoid`, which never raises.
    return ivl.nudge_outward(
        Interval(ivl.map_scalar(_sigmoid, a.lo), ivl.map_scalar(_sigmoid, a.hi))
    )


def _interval_floordiv(a: Interval, b: Interval) -> Interval:
    return ivl.floor(ivl.divide(a, b))


def _interval_mod(a: Interval, b: Interval) -> Interval:
    # Floored modulo is not monotonic, so the bound is loose: the result's magnitude is
    # below the largest possible modulus. A divisor that may be zero, or is unbounded,
    # gives the unbounded interval.
    bound = np.maximum(np.abs(b.lo), np.abs(b.hi))
    unresolved = ((b.lo <= 0) & (b.hi >= 0)) | ~np.isfinite(bound)
    lo = np.where(unresolved, -np.inf, -bound)
    hi = np.where(unresolved, np.inf, bound)
    return Interval(lo, hi)


def _power_of_two(k: Interval) -> Interval:
    # `2**k`, monotonic in `k`; turns `shl`/`shr` into a multiply/divide.
    with np.errstate(over="ignore"):
        low = np.exp2(k.lo)
        high = np.exp2(k.hi)
    return Interval(np.minimum(low, high), np.maximum(low, high))


def _interval_shl(value: Interval, k: Interval) -> Interval:
    return ivl.multiply(value, _power_of_two(k))


def _interval_shr(value: Interval, k: Interval) -> Interval:
    return ivl.floor(ivl.divide(value, _power_of_two(k)))


def _interval_bitand(a: Interval, b: Interval) -> Interval:
    # Non-negative operands: AND is in [0, min(hi)]. Signed operands would need
    # bit-width reasoning, so they get the unbounded interval.
    non_negative = (a.lo >= 0) & (b.lo >= 0)
    lo = np.where(non_negative, 0.0, -np.inf)
    hi = np.where(non_negative, np.minimum(a.hi, b.hi), np.inf)
    return Interval(lo, hi)


def _interval_bitor(a: Interval, b: Interval) -> Interval:
    # `a | b <= a + b` for non-negative operands (equality when no bits overlap).
    non_negative = (a.lo >= 0) & (b.lo >= 0)
    lo = np.where(non_negative, np.maximum(a.lo, b.lo), -np.inf)
    hi = np.where(non_negative, a.hi + b.hi, np.inf)
    return Interval(lo, hi)


def _interval_bitxor(a: Interval, b: Interval) -> Interval:
    non_negative = (a.lo >= 0) & (b.lo >= 0)
    lo = np.where(non_negative, 0.0, -np.inf)
    hi = np.where(non_negative, a.hi + b.hi, np.inf)
    return Interval(lo, hi)


def _interval_bitnot(a: Interval) -> Interval:
    # `~x = -x - 1` is an exact affine identity, so this is tight, not merely sound.
    return Interval(-a.hi - 1.0, -a.lo - 1.0)


def _maybe_true(a: Interval) -> np.ndarray:
    """Whether ``a`` could be true (``a.hi`` reaches 1)."""
    return a.hi >= 1.0


def _always_true(a: Interval) -> np.ndarray:
    """Whether ``a`` is forced true (``a.lo`` is already 1)."""
    return a.lo >= 1.0


def _bool_interval(always: np.ndarray, maybe: np.ndarray) -> Interval:
    return Interval(np.where(always, 1.0, 0.0), np.where(maybe, 1.0, 0.0))


def _interval_and(a: Interval, b: Interval) -> Interval:
    always = _always_true(a) & _always_true(b)
    maybe = _maybe_true(a) & _maybe_true(b)
    return _bool_interval(always, maybe)


def _interval_or(a: Interval, b: Interval) -> Interval:
    always = _always_true(a) | _always_true(b)
    maybe = _maybe_true(a) | _maybe_true(b)
    return _bool_interval(always, maybe)


def _interval_xor(a: Interval, b: Interval) -> Interval:
    # Exact only when both operands are single values; otherwise either result.
    point = (a.lo == a.hi) & (b.lo == b.hi)
    differs = _always_true(a) != _always_true(b)
    lo = np.where(point & differs, 1.0, 0.0)
    hi = np.where(point, np.where(differs, 1.0, 0.0), 1.0)
    return Interval(lo, hi)


def _interval_not(a: Interval) -> Interval:
    return _bool_interval(~_maybe_true(a), ~_always_true(a))


def _compare_interval(must: np.ndarray, can: np.ndarray) -> Interval:
    return Interval(np.where(must, 1.0, 0.0), np.where(can, 1.0, 0.0))


def _interval_lt(a: Interval, b: Interval) -> Interval:
    return _compare_interval(a.hi < b.lo, a.lo < b.hi)


def _interval_le(a: Interval, b: Interval) -> Interval:
    return _compare_interval(a.hi <= b.lo, a.lo <= b.hi)


def _interval_gt(a: Interval, b: Interval) -> Interval:
    return _compare_interval(a.lo > b.hi, a.hi > b.lo)


def _interval_ge(a: Interval, b: Interval) -> Interval:
    return _compare_interval(a.lo >= b.hi, a.hi >= b.lo)


def _interval_eq(a: Interval, b: Interval) -> Interval:
    point_equal = (a.lo == a.hi) & (b.lo == b.hi) & (a.lo == b.lo)
    overlap = (a.lo <= b.hi) & (b.lo <= a.hi)
    return _compare_interval(point_equal, overlap)


def _interval_ne(a: Interval, b: Interval) -> Interval:
    disjoint = (a.hi < b.lo) | (b.hi < a.lo)
    point_equal = (a.lo == a.hi) & (b.lo == b.hi) & (a.lo == b.lo)
    return _compare_interval(disjoint, ~point_equal)


def _interval_select(cond: Interval, a: Interval, b: Interval) -> Interval:
    # A forced condition takes one arm; otherwise the union of both.
    always = _always_true(cond)
    never = ~_maybe_true(cond)
    lo = np.where(always, a.lo, np.where(never, b.lo, np.minimum(a.lo, b.lo)))
    hi = np.where(always, a.hi, np.where(never, b.hi, np.maximum(a.hi, b.hi)))
    return Interval(lo, hi)


_ALL = [
    # Arithmetic: promote to the common type.
    _sig("add", 2, TypeRule.PROMOTE, CostTier.FREE, lambda a, b: a + b,
         commutative=True, interval=ivl.add),
    _sig("sub", 2, TypeRule.PROMOTE, CostTier.FREE, lambda a, b: a - b,
         interval=_interval_sub),
    _sig("mul", 2, TypeRule.PROMOTE, CostTier.CHEAP, lambda a, b: a * b,
         commutative=True, interval=ivl.multiply),
    _sig("neg", 1, TypeRule.PROMOTE, CostTier.FREE, lambda a: -a,
         interval=_interval_neg),
    _sig("min", 2, TypeRule.PROMOTE, CostTier.CHEAP, min, commutative=True,
         interval=_interval_min),
    _sig("max", 2, TypeRule.PROMOTE, CostTier.CHEAP, max, commutative=True,
         interval=_interval_max),
    _sig("abs", 1, TypeRule.PROMOTE, CostTier.CHEAP, abs, interval=_interval_abs),
    _sig("clamp", 3, TypeRule.PROMOTE, CostTier.CHEAP, _clamp,
         interval=_interval_clamp),
    # Real-valued. `div` is true division: always real, never integer-closed.
    _sig("div", 2, TypeRule.REAL_RESULT, CostTier.EXPENSIVE, _div,
         integer_closed=False, interval=ivl.divide),
    _sig("exp", 1, TypeRule.REAL_RESULT, CostTier.EXPENSIVE, _exp,
         integer_closed=False, interval=ivl.exp),
    _sig("log", 1, TypeRule.REAL_RESULT, CostTier.EXPENSIVE, _log,
         integer_closed=False, interval=_interval_log),
    _sig("tanh", 1, TypeRule.REAL_RESULT, CostTier.EXPENSIVE, math.tanh,
         integer_closed=False, interval=_interval_tanh),
    _sig("sigmoid", 1, TypeRule.REAL_RESULT, CostTier.EXPENSIVE, _sigmoid,
         integer_closed=False, interval=_interval_sigmoid),
    # Integer-only. `floordiv` floors, so `v >> 1` and `v // 2` agree.
    _sig("floordiv", 2, TypeRule.INT_ONLY, CostTier.EXPENSIVE, _floordiv,
         interval=_interval_floordiv),
    _sig("mod", 2, TypeRule.INT_ONLY, CostTier.EXPENSIVE, _mod, interval=_interval_mod),
    _sig("shl", 2, TypeRule.INT_ONLY, CostTier.CHEAP, _shl, interval=_interval_shl),
    _sig("shr", 2, TypeRule.INT_ONLY, CostTier.CHEAP, _shr, interval=_interval_shr),
    _sig("bitand", 2, TypeRule.INT_ONLY, CostTier.FREE, lambda a, b: int(a) & int(b),
         commutative=True, interval=_interval_bitand),
    _sig("bitor", 2, TypeRule.INT_ONLY, CostTier.FREE, lambda a, b: int(a) | int(b),
         commutative=True, interval=_interval_bitor),
    _sig("bitxor", 2, TypeRule.INT_ONLY, CostTier.FREE, lambda a, b: int(a) ^ int(b),
         commutative=True, interval=_interval_bitxor),
    _sig("bitnot", 1, TypeRule.INT_ONLY, CostTier.FREE, lambda a: ~int(a),
         interval=_interval_bitnot),
    # Boolean. No short-circuit: `if` is predication, so both operands are always
    # evaluated, which makes them commutative.
    _sig("and", 2, TypeRule.BOOL_ONLY, CostTier.FREE, lambda a, b: bool(a) and bool(b),
         commutative=True, interval=_interval_and),
    _sig("or", 2, TypeRule.BOOL_ONLY, CostTier.FREE, lambda a, b: bool(a) or bool(b),
         commutative=True, interval=_interval_or),
    _sig("xor", 2, TypeRule.BOOL_ONLY, CostTier.FREE, lambda a, b: bool(a) != bool(b),
         commutative=True, interval=_interval_xor),
    _sig("not", 1, TypeRule.BOOL_ONLY, CostTier.FREE, lambda a: not a,
         interval=_interval_not),
    # Comparison.
    _sig("lt", 2, TypeRule.COMPARE, CostTier.FREE, lambda a, b: a < b,
         interval=_interval_lt),
    _sig("le", 2, TypeRule.COMPARE, CostTier.FREE, lambda a, b: a <= b,
         interval=_interval_le),
    _sig("gt", 2, TypeRule.COMPARE, CostTier.FREE, lambda a, b: a > b,
         interval=_interval_gt),
    _sig("ge", 2, TypeRule.COMPARE, CostTier.FREE, lambda a, b: a >= b,
         interval=_interval_ge),
    _sig("eq", 2, TypeRule.COMPARE, CostTier.FREE, lambda a, b: a == b,
         commutative=True, interval=_interval_eq),
    _sig("ne", 2, TypeRule.COMPARE, CostTier.FREE, lambda a, b: a != b,
         commutative=True, interval=_interval_ne),
    # The only real-to-int paths. There is no `int()` cast, which truncates toward
    # zero.
    _sig("floor", 1, TypeRule.REAL_TO_INT, CostTier.FREE, math.floor,
         integer_closed=False, interval=ivl.floor),
    _sig("ceil", 1, TypeRule.REAL_TO_INT, CostTier.FREE, math.ceil,
         integer_closed=False, interval=ivl.ceil),
    _sig("select", 3, TypeRule.SELECT, CostTier.FREE, lambda c, a, b: a if c else b,
         interval=_interval_select),
    # Leaves: ops with no arguments, so every node has one shape. Their values and
    # bounds are supplied, not computed.
    _sig("const", 0, TypeRule.LEAF, CostTier.FREE),
    _sig("param", 0, TypeRule.LEAF, CostTier.FREE),
    _sig("state_in", 0, TypeRule.LEAF, CostTier.FREE),
    _sig("input", 0, TypeRule.LEAF, CostTier.FREE),
    _sig("rng", 0, TypeRule.LEAF, CostTier.FREE, integer_closed=False),
]

OPS: dict[str, OpSig] = {sig.name: sig for sig in _ALL}
LEAVES = frozenset({"const", "param", "state_in", "input", "rng"})


def signature(name: str) -> OpSig:
    try:
        return OPS[name]
    except KeyError:
        raise NirxError("unknown-op", f"no such op {name!r}") from None


def result_type(name: str, args: tuple[DType, ...]) -> DType:
    """Type-check a call site and return its result type.

    Raises `NirxError` with code ``type`` on a violation, naming the op and the argument
    types.
    """
    sig = signature(name)
    if len(args) != sig.arity:
        raise NirxError(
            "arity", f"{name} takes {sig.arity} argument(s), got {len(args)}"
        )

    match sig.rule:
        case TypeRule.PROMOTE:
            # bool widens to int in arithmetic, as in Python: arithmetic never yields
            # bool, so `self.a + self.fired` counts spikes rather than or-ing flags.
            common = DType.INT
            for arg in args:
                common = promote(common, arg)
            return common
        case TypeRule.REAL_RESULT:
            return DType.REAL
        case TypeRule.INT_ONLY:
            for arg in args:
                if arg is DType.REAL:
                    raise NirxError(
                        "type",
                        f"{name} is integer-only; got a real operand. Real operands "
                        f"need an explicit floor()/ceil() first",
                    )
            return DType.INT
        case TypeRule.BOOL_ONLY:
            for arg in args:
                if arg is not DType.BOOL:
                    raise NirxError(
                        "type",
                        f"{name} requires bool operands, got {arg}. There is no "
                        f"truthiness in the DSL — write an explicit comparison",
                    )
            return DType.BOOL
        case TypeRule.COMPARE:
            return DType.BOOL
        case TypeRule.REAL_TO_INT:
            return DType.INT
        case TypeRule.SELECT:
            if args[0] is not DType.BOOL:
                raise NirxError(
                    "type", f"select condition must be bool, got {args[0]}"
                )
            return promote(args[1], args[2])
        case TypeRule.LEAF:
            raise NirxError("arity", f"{name} is a leaf and takes no arguments")
    raise AssertionError(f"unhandled type rule {sig.rule}")  # pragma: no cover


def coerce_literal(
    value: Literal, dtype: DType, *, context: str | None = None
) -> Literal:
    """Force a computed value into the Python type its `DType` is spelled with.

    Python's promotions differ from the DSL's: ``min(True, 2)`` is ``True`` where the
    type rules say ``int``. Coercing here means no op implementation has to care.

    Real results must be finite; an infinity has no JSON encoding and would propagate
    through a folded literal.

    ``context`` names an externally supplied value (``"input port 'drive'"``). A
    non-integral value for an ``int`` type is then ``error[non-integral-source]``, a
    user error; without ``context`` it can only be a type-rule bug, ``error[internal]``.
    """
    match dtype:
        case DType.BOOL:
            return bool(value)
        case DType.INT:
            if isinstance(value, float) and not value.is_integer():
                if context is not None:
                    raise NirxError(
                        "non-integral-source",
                        f"{context} received {value!r}, which is not integral, but "
                        f"is declared int; an int-declared value needs a datapath "
                        f"that cannot produce a fraction",
                    )
                raise NirxError(  # pragma: no cover - type-rule bug, not user input
                    "internal", f"{value!r} is not integral but the result type is int"
                )
            return int(value)
        case DType.REAL:
            result = float(value)
            if not math.isfinite(result):
                raise NirxError(
                    "non-finite", f"{result} has no finite representation"
                )
            # Normalize -0.0, as `Builder.const` does.
            return 0.0 if result == 0.0 else result
    raise AssertionError(f"unhandled dtype {dtype}")  # pragma: no cover


def apply(name: str, args: Sequence[Literal], result: DType) -> Literal:
    """Evaluate one call site under the reference semantics.

    Raises `NirxError` on a domain violation, with no span; the caller attaches one.
    """
    sig = signature(name)
    if sig.fn is None:
        raise NirxError(
            "internal", f"{name} is a leaf and has no reference semantics"
        )
    if len(args) != sig.arity:
        raise NirxError(
            "arity", f"{name} takes {sig.arity} argument(s), got {len(args)}"
        )
    return coerce_literal(sig.fn(*args), result)
