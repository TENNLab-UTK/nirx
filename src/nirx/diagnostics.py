"""Errors and warnings.

An error means a definition or file is wrong or would produce a wrong result; a warning
means a tool made an implicit decision or the user likely did not intend something.

Tools built on NIRX subclass `NirxError` and `NirxWarning` and pass their classes to
:func:`emit` and :func:`raise_if_errors`. Warnings go to :mod:`warnings` by default.
Inside a :func:`collect` block, warnings and errors accumulate in a list instead, so
validation can report every problem at once; :func:`raise_if_errors` turns the batch
into one :class:`NirxErrors`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

__all__ = [
    "Diagnostic",
    "NirxError",
    "NirxErrors",
    "NirxWarning",
    "Severity",
    "Span",
    "batch",
    "collect",
    "emit",
    "raise_if_errors",
]


@dataclass(frozen=True, slots=True)
class Span:
    """A location in user source.

    Spans are never serialized into canonical JSON: printed source has different line
    numbers from the original, and two identical neurons written at different lines
    must compare equal.
    """

    file: str
    line: int
    col: int
    end_line: int | None = None
    end_col: int | None = None

    def __str__(self) -> str:
        return f"{self.file}:{self.line}:{self.col + 1}"


class NirxError(Exception):
    """An error, carrying a diagnostic code and an optional source span."""

    def __init__(self, code: str, message: str, span: Span | None = None) -> None:
        self.code = code
        self.message = message
        self.span = span
        location = f"{span}: " if span is not None else ""
        super().__init__(f"{location}error[{code}]: {message}")


class NirxWarning(UserWarning):
    """Base class for warnings from NIRX and tools built on it."""


class Severity:
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    severity: str
    code: str
    message: str
    span: Span | None = None

    def render(self) -> str:
        location = f"{self.span}: " if self.span is not None else ""
        return f"{location}{self.severity}[{self.code}]: {self.message}"


class NirxErrors(NirxError):
    """Several errors from one pass, rendered as a block.

    A subclass of `NirxError`, so ``except NirxError`` catches it; ``code``,
    ``message`` and ``span`` are those of the first failure.
    """

    def __init__(self, diagnostics: Sequence[Diagnostic]) -> None:
        if not diagnostics:
            raise ValueError("NirxErrors requires at least one diagnostic")
        self.diagnostics = tuple(diagnostics)
        first = self.diagnostics[0]
        # Not NirxError.__init__: every line already renders its own `error[...]`
        # header.
        Exception.__init__(self, "\n".join(d.render() for d in self.diagnostics))
        self.code = first.code
        self.message = first.message
        self.span = first.span


_sink: list[Diagnostic] | None = None


def emit(
    code: str,
    message: str,
    span: Span | None = None,
    severity: str = Severity.WARNING,
    *,
    error: type[NirxError] = NirxError,
    warning: type[NirxWarning] = NirxWarning,
    stacklevel: int = 2,
) -> None:
    """Report a diagnostic.

    Inside a :func:`collect` block the diagnostic is appended to the block's list.
    Otherwise an error raises ``error`` and a warning is issued as ``warning``.
    """
    diagnostic = Diagnostic(severity, code, message, span)
    if _sink is not None:
        _sink.append(diagnostic)
        return
    if severity == Severity.ERROR:
        raise error(code, message, span)
    warnings.warn(diagnostic.render(), warning, stacklevel=stacklevel)


def raise_if_errors(
    diagnostics: Sequence[Diagnostic],
    *,
    errors: type[NirxErrors] | None = None,
    warning: type[NirxWarning] = NirxWarning,
) -> None:
    """Re-emit the warnings, then raise the errors as one `NirxErrors`.

    Warnings go back through :func:`emit`, so an outer :func:`collect` still receives
    them, and they are re-emitted before raising so errors do not discard them.
    """
    failures = [d for d in diagnostics if d.severity == Severity.ERROR]
    for entry in diagnostics:
        if entry.severity != Severity.ERROR:
            emit(
                entry.code, entry.message, entry.span, entry.severity, warning=warning
            )
    if failures:
        raise (errors or NirxErrors)(failures)


@contextmanager
def collect() -> Iterator[list[Diagnostic]]:
    """Redirect :func:`emit` into a list for the duration of the block."""
    global _sink
    previous, _sink = _sink, []
    try:
        yield _sink
    finally:
        _sink = previous


@contextmanager
def batch() -> Iterator[None]:
    """Report every error in the block together, as one `NirxErrors`.

    Inside an outer :func:`collect` block this does nothing, so the caller's own batch
    receives the diagnostics instead.
    """
    if _sink is not None:
        yield
        return
    with collect() as found:
        yield
    raise_if_errors(found)
