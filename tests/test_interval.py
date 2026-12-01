"""Interval arithmetic: the abstract domain of range inference.

Every op's ``interval`` transfer function must be sound: for concrete operands drawn
from the input intervals, the reference result (``fn``) lies inside the interval
result. Checked here by random sampling per op family.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nirx.primitives.interval import (
    Interval,
    add,
    divide,
    exp,
    join,
    multiply,
    widen,
)
from nirx.primitives.ops import OpSig, signature

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

_REAL_BINARY = ["add", "sub", "mul", "div", "min", "max"]
_REAL_UNARY = ["neg", "abs", "tanh", "sigmoid", "floor", "ceil"]
_BOUND = 1e6

def _sorted_pair[T: (int, float)](
    strategy: st.SearchStrategy[T],
) -> st.SearchStrategy[tuple[T, T]]:
    return st.tuples(strategy, strategy).map(lambda pair: (min(pair), max(pair)))


def _bounded_floats() -> st.SearchStrategy[float]:
    return st.floats(
        min_value=-_BOUND, max_value=_BOUND, allow_nan=False, allow_infinity=False
    )


def _intervals() -> st.SearchStrategy[tuple[float, float]]:
    return _sorted_pair(_bounded_floats())


def _int_intervals(low: int, high: int) -> st.SearchStrategy[tuple[int, int]]:
    return _sorted_pair(st.integers(low, high))


def _point_in(bounds: tuple[float, float], fraction: float) -> float:
    """A point inside ``[lo, hi]``, clamped.

    Interpolating between floats of very different magnitude can round outside the
    interval (``lo=-1.0, hi=-5e-161`` makes ``hi - lo`` round to ``1.0``).
    """
    lo, hi = bounds
    x = lo + fraction * (hi - lo)
    return min(max(x, lo), hi)


def _op(name: str) -> OpSig:
    sig = signature(name)
    assert sig.fn is not None
    assert sig.interval is not None
    return sig


# -- generic soundness properties ---------------------------------------------------


@settings(max_examples=100)
@given(
    op=st.sampled_from(_REAL_BINARY),
    a=_intervals(),
    b=_intervals(),
    fraction_a=st.floats(0, 1),
    fraction_b=st.floats(0, 1),
)
def test_real_binary_ops_are_sound(
    op: str,
    a: tuple[float, float],
    b: tuple[float, float],
    fraction_a: float,
    fraction_b: float,
) -> None:
    x = _point_in(a, fraction_a)
    y = _point_in(b, fraction_b)
    if op == "div" and y == 0:
        return  # the concrete op is undefined there; the interval need not cover it
    sig = _op(op)
    assert sig.fn is not None and sig.interval is not None
    concrete = sig.fn(x, y)
    bound = sig.interval(Interval.of(*a), Interval.of(*b))
    assert bound.contains(concrete), (op, a, b, x, y, concrete, bound)


@settings(max_examples=100)
@given(op=st.sampled_from(_REAL_UNARY), a=_intervals(), fraction=st.floats(0, 1))
def test_real_unary_ops_are_sound(
    op: str, a: tuple[float, float], fraction: float
) -> None:
    x = _point_in(a, fraction)
    sig = _op(op)
    assert sig.fn is not None and sig.interval is not None
    concrete = sig.fn(x)
    bound = sig.interval(Interval.of(*a))
    assert bound.contains(concrete), (op, a, x, concrete, bound)


@settings(max_examples=50)
@given(a=_sorted_pair(st.floats(-40.0, 40.0)), fraction=st.floats(0, 1))
def test_exp_is_sound(a: tuple[float, float], fraction: float) -> None:
    # The reference exp raises on overflow and the interval one does not, so inputs are
    # capped to keep the concrete side finite.
    x = _point_in(a, fraction)
    concrete = math.exp(x)
    bound = exp(Interval.of(*a))
    assert bound.contains(concrete)


@settings(max_examples=50)
@given(a=_sorted_pair(st.floats(1e-9, _BOUND)), fraction=st.floats(0, 1))
def test_log_is_sound(a: tuple[float, float], fraction: float) -> None:
    x = _point_in(a, fraction)
    sig = _op("log")
    assert sig.fn is not None and sig.interval is not None
    concrete = sig.fn(x)
    bound = sig.interval(Interval.of(*a))
    assert bound.contains(concrete)


@settings(max_examples=100)
@given(
    a=_int_intervals(-1000, 1000),
    b=_int_intervals(-1000, 1000),
    xa=st.integers(0, 1000),
    xb=st.integers(0, 1000),
)
def test_floordiv_and_mod_are_sound(
    a: tuple[int, int], b: tuple[int, int], xa: int, xb: int
) -> None:
    x = a[0] + xa % (a[1] - a[0] + 1)
    y = b[0] + xb % (b[1] - b[0] + 1)
    if y == 0:
        return
    for op in ("floordiv", "mod"):
        sig = _op(op)
        assert sig.fn is not None and sig.interval is not None
        concrete = sig.fn(x, y)
        bound = sig.interval(Interval.of(*a), Interval.of(*b))
        assert bound.contains(concrete), (op, a, b, x, y, concrete, bound)


@settings(max_examples=100)
@given(
    value=st.integers(-10_000, 10_000),
    lo_k=st.integers(0, 20),
    hi_extra=st.integers(0, 10),
    xk=st.integers(0, 30),
)
def test_shl_and_shr_are_sound(
    value: int, lo_k: int, hi_extra: int, xk: int
) -> None:
    hi_k = lo_k + hi_extra
    k = lo_k + xk % (hi_k - lo_k + 1)
    for op in ("shl", "shr"):
        sig = _op(op)
        assert sig.fn is not None and sig.interval is not None
        concrete = sig.fn(value, k)
        k_bound = Interval.of(float(lo_k), float(hi_k))
        bound = sig.interval(Interval.point(float(value)), k_bound)
        assert bound.contains(concrete), (op, value, k, lo_k, hi_k, concrete, bound)


@settings(max_examples=100)
@given(
    a=_int_intervals(0, 500),
    b=_int_intervals(0, 500),
    xa=st.integers(0, 500),
    xb=st.integers(0, 500),
)
def test_non_negative_bitwise_ops_are_sound(
    a: tuple[int, int], b: tuple[int, int], xa: int, xb: int
) -> None:
    x = a[0] + xa % (a[1] - a[0] + 1)
    y = b[0] + xb % (b[1] - b[0] + 1)
    for op in ("bitand", "bitor", "bitxor"):
        sig = _op(op)
        assert sig.fn is not None and sig.interval is not None
        concrete = sig.fn(x, y)
        bound = sig.interval(Interval.of(*a), Interval.of(*b))
        assert bound.contains(concrete), (op, a, b, x, y, concrete, bound)


# -- corner cases ------------------------------------------------------------------


def test_multiply_treats_zero_times_infinity_as_zero() -> None:
    """A factor that is exactly zero forces the product to zero, whatever the other."""
    zero = Interval.point(0.0)
    unbounded = Interval.unbounded()
    result = multiply(zero, unbounded)
    assert result.lo == 0.0 and result.hi == 0.0


def test_multiply_four_corners() -> None:
    result = multiply(Interval.of(-2.0, 3.0), Interval.of(-1.0, 4.0))
    # corners: -2*-1=2, -2*4=-8, 3*-1=-3, 3*4=12, each nudged outward by one ULP.
    assert result.lo == np.nextafter(-8.0, -np.inf)
    assert result.hi == np.nextafter(12.0, np.inf)


def test_divide_by_a_zero_containing_interval_is_fully_unbounded() -> None:
    result = divide(Interval.of(1.0, 2.0), Interval.of(-1.0, 1.0))
    assert result.lo == -np.inf and result.hi == np.inf


def test_divide_by_a_zero_free_interval_is_tight() -> None:
    result = divide(Interval.of(1.0, 1.0), Interval.of(2.0, 4.0))
    assert result.lo == 0.25 and result.hi == 0.5


def test_bitnot_is_exact() -> None:
    """`~x = -x - 1` is exact, unlike `bitand`/`bitor`/`bitxor`."""
    a = Interval.of(-5.0, 10.0)
    interval = _op("bitnot").interval
    assert interval is not None
    result = interval(a)
    assert result.lo == -11.0 and result.hi == 4.0
    for x in range(-5, 11):
        assert result.contains(float(~x))


def test_boolean_ops_are_exact_on_point_intervals() -> None:
    true, false = Interval.point(1.0), Interval.point(0.0)
    and_ = _op("and").interval
    or_ = _op("or").interval
    xor_ = _op("xor").interval
    not_ = _op("not").interval
    assert and_ is not None
    assert or_ is not None
    assert xor_ is not None
    assert not_ is not None
    assert and_(true, true).lo == and_(true, true).hi == 1.0
    assert and_(true, false).lo == and_(true, false).hi == 0.0
    assert or_(false, false).lo == or_(false, false).hi == 0.0
    assert or_(true, false).lo == or_(true, false).hi == 1.0
    assert xor_(true, false).lo == xor_(true, false).hi == 1.0
    assert xor_(true, true).lo == xor_(true, true).hi == 0.0
    assert not_(true).lo == not_(true).hi == 0.0
    assert not_(false).lo == not_(false).hi == 1.0


def test_boolean_ops_are_conservative_when_undetermined() -> None:
    unresolved = Interval.of(0.0, 1.0)
    true = Interval.point(1.0)
    interval = _op("and").interval
    assert interval is not None
    result = interval(unresolved, true)
    assert result.lo == 0.0 and result.hi == 1.0


@pytest.mark.parametrize(
    ("op", "must_true_a", "must_true_b", "must_false_a", "must_false_b"),
    [
        ("lt", (0.0, 1.0), (2.0, 3.0), (2.0, 3.0), (0.0, 1.0)),
        ("gt", (2.0, 3.0), (0.0, 1.0), (0.0, 1.0), (2.0, 3.0)),
    ],
)
def test_comparisons_are_exact_on_disjoint_intervals(
    op: str,
    must_true_a: tuple[float, float],
    must_true_b: tuple[float, float],
    must_false_a: tuple[float, float],
    must_false_b: tuple[float, float],
) -> None:
    interval = _op(op).interval
    assert interval is not None
    true_case = interval(Interval.of(*must_true_a), Interval.of(*must_true_b))
    assert true_case.lo == true_case.hi == 1.0
    false_case = interval(Interval.of(*must_false_a), Interval.of(*must_false_b))
    assert false_case.lo == false_case.hi == 0.0


def test_comparisons_are_undetermined_on_overlapping_intervals() -> None:
    a = Interval.of(0.0, 2.0)
    b = Interval.of(1.0, 3.0)
    interval = _op("lt").interval
    assert interval is not None
    result = interval(a, b)
    assert result.lo == 0.0 and result.hi == 1.0


def test_select_takes_the_forced_branch_exactly() -> None:
    select = _op("select").interval
    assert select is not None
    a, b = Interval.point(5.0), Interval.point(-5.0)
    always_true = Interval.point(1.0)
    always_false = Interval.point(0.0)
    assert select(always_true, a, b).lo == select(always_true, a, b).hi == 5.0
    assert select(always_false, a, b).lo == select(always_false, a, b).hi == -5.0


def test_select_unions_both_arms_when_undetermined() -> None:
    select = _op("select").interval
    assert select is not None
    unresolved = Interval.of(0.0, 1.0)
    result = select(unresolved, Interval.point(5.0), Interval.point(-5.0))
    assert result.lo == -5.0 and result.hi == 5.0


def test_add_is_associative_enough_for_fan_in_summing() -> None:
    """Interval addition is exactly associative, so fan-in summation order does not
    matter.
    """
    a, b, c = Interval.of(-1, 1), Interval.of(-2, 2), Interval.of(-3, 3)
    left = add(add(a, b), c)
    right = add(a, add(b, c))
    assert left.lo == right.lo and left.hi == right.hi


# -- join / widen ------------------------------------------------------------------


def test_join_is_union() -> None:
    result = join(Interval.of(-1.0, 2.0), Interval.of(0.0, 5.0))
    assert result.lo == -1.0 and result.hi == 5.0


def test_empty_is_the_bottom_of_join() -> None:
    a = Interval.of(-3.0, 4.0)
    result = join(Interval.empty(), a)
    assert result.lo == a.lo and result.hi == a.hi


def test_widen_pushes_a_growing_endpoint_to_infinity() -> None:
    old = Interval.of(-1.0, 1.0)
    grown = Interval.of(-1.5, 1.5)
    result = widen(old, grown)
    assert result.lo == -np.inf and result.hi == np.inf


def test_widen_leaves_a_stable_endpoint_alone() -> None:
    old = Interval.of(-1.0, 1.0)
    same = Interval.of(-1.0, 1.0)
    result = widen(old, same)
    assert result.lo == -1.0 and result.hi == 1.0


def test_widen_is_one_sided() -> None:
    """Only a growing endpoint is pushed to infinity."""
    old = Interval.of(-2.0, 2.0)
    mixed = Interval.of(-1.0, 3.0)  # lo shrank, hi grew
    result = widen(old, mixed)
    assert result.lo == -2.0  # unchanged: lo did not grow past old.lo
    assert result.hi == np.inf


# -- subset / disjoint -------------------------------------------------------------


def test_subset_of() -> None:
    assert Interval.of(-1.0, 1.0).subset_of(Interval.of(-2.0, 2.0))
    assert not Interval.of(-3.0, 1.0).subset_of(Interval.of(-2.0, 2.0))


def test_disjoint_from() -> None:
    assert Interval.of(10.0, 20.0).disjoint_from(Interval.of(-1.0, 1.0))
    assert not Interval.of(-1.0, 1.0).disjoint_from(Interval.of(0.5, 5.0))
    # A declared range strictly inside the true bound overlaps it: unprovable, not
    # violated.
    assert not Interval.of(-2.0, 2.0).disjoint_from(Interval.of(-0.5, 0.5))
