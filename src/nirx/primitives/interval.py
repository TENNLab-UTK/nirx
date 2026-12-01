"""Interval arithmetic: the abstract domain for range inference.

Bounds are numpy arrays, so a per-neuron parameter (shape ``(n,)``) and a uniform one
(shape ``()``) flow through the same code by broadcasting.

Every transfer function returns a sound over-approximation: the result contains every
value the concrete op can produce for operands inside the input intervals, but may be
wider than the tightest such interval. There is no narrowing operator.

``join`` (union with the previous guess) and ``widen`` (push a still-growing endpoint
to ±∞) are the two steps of a standard Kleene iteration that terminates.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Interval",
    "add",
    "ceil",
    "divide",
    "exp",
    "floor",
    "join",
    "map_scalar",
    "multiply",
    "nudge_outward",
    "reciprocal",
    "widen",
]


@dataclass(frozen=True, slots=True)
class Interval:
    """A bound ``[lo, hi]``, elementwise over its owner's shape.

    ``lo`` and ``hi`` are ``float64`` arrays: shape ``()`` for a uniform quantity,
    ``(n,)`` for a per-neuron one. Ops combine the two by broadcasting.
    """

    lo: np.ndarray
    hi: np.ndarray

    @staticmethod
    def point(value: object) -> Interval:
        """A degenerate interval: exactly the given value(s)."""
        arr = np.asarray(value, dtype=np.float64)
        return Interval(arr, arr)

    @staticmethod
    def of(lo: object, hi: object) -> Interval:
        return Interval(
            np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        )

    @staticmethod
    def unbounded(shape: tuple[int, ...] = ()) -> Interval:
        """Nothing is known: the top of the lattice over the reals."""
        return Interval(np.full(shape, -np.inf), np.full(shape, np.inf))

    @staticmethod
    def empty(shape: tuple[int, ...] = ()) -> Interval:
        """The bottom of the lattice: no value is possible yet.

        ``lo = +inf, hi = -inf`` needs no special casing: plain ``min``/``max`` already
        give ``join(empty, x) == x``.
        """
        return Interval(np.full(shape, np.inf), np.full(shape, -np.inf))

    def contains(self, value: object) -> bool:
        """Whether every element of ``value`` falls inside ``[lo, hi]``.

        Soundness means a concrete run's value is always contained in its inferred
        bound.
        """
        arr = np.asarray(value, dtype=np.float64)
        return bool(np.all(arr >= self.lo) and np.all(arr <= self.hi))

    def subset_of(self, other: Interval) -> bool:
        return bool(np.all(self.lo >= other.lo) and np.all(self.hi <= other.hi))

    def disjoint_from(self, other: Interval) -> bool:
        """Whether no value can satisfy both.

        Only then is a ``range=`` assertion provably violated; anything less is
        accepted.
        """
        return bool(np.any(self.hi < other.lo) or np.any(self.lo > other.hi))


def join(a: Interval, b: Interval) -> Interval:
    """Union: the ascending-chain step of a Kleene iteration."""
    return Interval(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def widen(old: Interval, new: Interval) -> Interval:
    """Push any endpoint still moving outward to ±∞.

    A slow leak (``decay=0.999``) needs thousands of plain join steps to settle, and a
    non-leaky integrator never does. Widening bounds the number of iterations, at the
    cost of conservatism, and turns "would iterate forever" into "is unbounded".
    """
    return Interval(
        np.where(new.lo < old.lo, -np.inf, old.lo),
        np.where(new.hi > old.hi, np.inf, old.hi),
    )


# -- arithmetic shared by the per-op transfer functions and fan-in summing ------------


def add(a: Interval, b: Interval) -> Interval:
    return Interval(a.lo + b.lo, a.hi + b.hi)


def _multiply_corner(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One corner product as a sound ``(lo, hi)`` pair.

    ``0 * ±∞ = 0`` here (IEEE 754 gives NaN), and a corner forced to zero by a zero
    factor is exact, so it is returned untouched. Every other corner is rounded to
    nearest, which can move a nonzero true product (for example, two subnormal factors
    underflowing to ``0.0``), so it is nudged outward by one representable float.

    Overflow is also sound: a finite product too large for ``float64`` rounds to signed
    infinity, the correct over-approximating direction. `nextafter` either leaves it
    there or steps it back to the largest finite double, which is still a valid bound.
    """
    forced_zero = (x == 0) | (y == 0)
    with np.errstate(invalid="ignore", over="ignore"):
        raw = np.where(forced_zero, 0.0, x * y)
    lo = np.where(forced_zero, raw, np.nextafter(raw, -np.inf))
    hi = np.where(forced_zero, raw, np.nextafter(raw, np.inf))
    return lo, hi


def multiply(a: Interval, b: Interval) -> Interval:
    """Interval multiplication: min and max of the four corner products.

    Each corner is nudged outward by one ULP (see `_multiply_corner`).
    """
    corners = [
        _multiply_corner(a.lo, b.lo),
        _multiply_corner(a.lo, b.hi),
        _multiply_corner(a.hi, b.lo),
        _multiply_corner(a.hi, b.hi),
    ]
    los = np.stack([lo for lo, _ in corners])
    his = np.stack([hi for _, hi in corners])
    return Interval(np.min(los, axis=0), np.max(his, axis=0))


def reciprocal(b: Interval) -> Interval:
    """``1/b``, or the unbounded interval when ``b`` may contain 0."""
    zero_free = (b.lo > 0) | (b.hi < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(zero_free, 1.0 / b.hi, -np.inf)
        hi = np.where(zero_free, 1.0 / b.lo, np.inf)
    return Interval(lo, hi)


def divide(a: Interval, b: Interval) -> Interval:
    """``a / b``, or the unbounded interval when ``b`` may contain 0.

    Not ``multiply(a, reciprocal(b))``: two roundings can turn an exact quotient such as
    ``249 / 249`` into ``0.9999999999999998``, which floors one integer too low for
    `floordiv` and `shr`. Direct corner division rounds once, so exact quotients stay
    exact.
    """
    zero_free = (b.lo > 0) | (b.hi < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        corners = np.stack([a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi])
        lo = np.where(zero_free, np.min(corners, axis=0), -np.inf)
        hi = np.where(zero_free, np.max(corners, axis=0), np.inf)
    return Interval(lo, hi)


def floor(a: Interval) -> Interval:
    """Exact: ``floor`` is non-decreasing, so ``[floor(lo), floor(hi)]`` is sound and
    tight.

    numpy's ``floor`` handles ±∞, unlike ``math.floor``.
    """
    return Interval(np.floor(a.lo), np.floor(a.hi))


def ceil(a: Interval) -> Interval:
    return Interval(np.ceil(a.lo), np.ceil(a.hi))


def nudge_outward(bound: Interval) -> Interval:
    """Widen by one representable float in each direction.

    A safety margin for transcendental endpoints, which `map_scalar` already computes
    with the reference function. Plain arithmetic needs no margin.
    """
    return Interval(np.nextafter(bound.lo, -np.inf), np.nextafter(bound.hi, np.inf))


def map_scalar(fn: Callable[[float], float], values: np.ndarray) -> np.ndarray:
    """Apply a scalar function elementwise at Python ``float`` precision, not via a
    ufunc.

    Transcendental endpoints are computed with the same function as the reference
    semantics (`Signature.fn`). numpy's ``tanh``, ``exp`` and ``log`` are not correctly
    rounded and can differ from :mod:`math` by more than one ULP (two ULPs for
    ``tanh(0.515625)``), so no fixed margin is safe. The Python loop is slow, but it
    only runs during range inference.
    """
    flat = np.atleast_1d(np.asarray(values, dtype=np.float64)).ravel()
    result = np.fromiter(
        (fn(float(x)) for x in flat), dtype=np.float64, count=flat.size
    )
    return result.reshape(np.shape(values))


def _exp_no_raise(x: float) -> float:
    """`math.exp`, returning ``inf`` on overflow instead of raising."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def exp(a: Interval) -> Interval:
    """Interval ``exp``; monotonic increasing.

    Never raises: an operand large enough to overflow gives ``hi = inf``. Endpoints are
    computed with `math.exp`, as in the reference semantics.
    """
    return nudge_outward(
        Interval(map_scalar(_exp_no_raise, a.lo), map_scalar(_exp_no_raise, a.hi))
    )
