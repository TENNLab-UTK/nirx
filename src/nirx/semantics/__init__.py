"""Semantics sets: the discrete-time meaning of the built-in NIR neuron types.

A consumer rewrites the eight elementwise NIR node types into primitive definitions, so
its back ends see one kind of neuron and cannot disagree about, say, whether leak comes
before or after the threshold check, which the NIR specification leaves open.

Sets are named for whose semantics they reproduce. ``nir`` is the reference reading and
the default; ``spyx`` reproduces Spyx (see `nirx.semantics.spyx`). Tools that consume
NIRX select a set graph-wide (``--semantics <name>``), with a per-node
``metadata["nirx.semantics"]`` override for graphs assembled from several sources.

    from nirx.semantics import resolve

    resolve("nir")["LIF"].primitive        # the PrimitiveDef for a default LIF

Of the NIR exporters listed at `neuroir.org <https://neuroir.org/docs/>`_ (snnTorch,
Rockpool, Sinabs, Lava, Norse, hxtorch, Spyx), all but Spyx write nodes whose meaning
the ``nir`` set matches, possibly with a different ``v_reset`` value, which the set
reads. Spyx uses subtractive reset and a different step order. Rockpool drops a live
`bias` at export, which no semantics set can recover.

Cross-platform differences that come from each platform's numerical integration,
quantization or determinism are outside what a set can address: every set uses forward
Euler with ``dt = 1``.

---

## The ``nir`` set

NIR describes its primitives as continuous-time systems and avoids assumptions about
discretization, so running one requires four decisions the specification does not make.

1. Forward Euler, as in equation 3 of the NIR paper (Pedersen et al., Nature
Communications 2024), which it identifies as what most simulators do:

    v(t+1) = v(t) + (dt/τ)·(v_leak - v(t) + R·i(t+1))

The membrane sees the input that arrived this timestep, ``i(t+1)``, so every stateful
node feeds its input straight through. The same holds one level down: the membrane of
`CubaLI` and `CubaLIF` reads this timestep's synaptic current. Equations 1 and 2 (the
Rockpool/Sinabs ordering, threshold before leak) would be a different set. The
exponential form ``v_leak + e^(-1/τ)(v - v_leak) + R·i`` is exact for the homogeneous
ODE, but the reference set implements the reference equation.

2. ``dt = 1``. Every update is one timestep, so ``τ`` is in timesteps. A network
exported from a simulator running at ``dt = 1e-3`` carries ``τ`` in seconds:
``tau_mem = 0.01`` gives ``1/τ = 100``, which is violently unstable. Forward Euler
requires ``dt/τ ≤ 1``; rescale time constants into timesteps before export.

3. Strictly greater-than at the threshold: ``fired = v > v_threshold``. The NIR
paper defines spiking as a continuous-time threshold crossing, where ``>`` and ``>=``
do not differ. The `nir` package's docstrings say ``1 if v > v_thr`` for `Threshold`,
`IF`, `LIF` and `CubaLIF` (v1.0.8), and this set follows them. The choice matters in the
integer and fixed-point domains, where a value exactly at threshold is common. The
primitives in `nirx.library` use ``>=``; a custom primitive is a different neuron.

4. Membrane state starts at zero. NIR files carry no initial state, and ``init=``
is a definition-level scalar, so it cannot be ``v_leak``. Zero matches snnTorch. Norse
initializes to ``v_leak``, so for ``v_leak ≠ 0`` expect a startup transient that Norse
does not show; a per-node ``init`` override avoids it.

Two further rules come from NIR itself: reset assigns ``v_reset`` (the `nir` package
supplies zero when a file omits it) rather than subtracting the threshold, and only the
membrane is reset; synaptic current carries across a spike.

## What a set is not for

A set resolves discretization choices for a specified ODE; it does not substitute a
different neuron. A shift-decay integer LIF is a different model, written as a custom
primitive (`nirx.library.IntegerLIF`). No built-in here is integer-only, because
``1/τ`` folds to a float literal.
"""

from __future__ import annotations

from nirx.diagnostics import NirxError
from nirx.primitives.dsl import Primitive
from nirx.semantics import spyx as _spyx_defs
from nirx.semantics.nir import (
    IF,
    LI,
    LIF,
    CubaLI,
    CubaLIF,
    I,
    Scale,
    Threshold,
)

__all__ = ["DEFAULT", "NODE_TYPES", "SEMANTICS", "SemanticsSet", "register", "resolve"]

#: One set: NIR node type name -> the primitive that implements it.
SemanticsSet = dict[str, type[Primitive]]

#: The eight elementwise node types every set must define. The other NIR node types are
#: structural (they mix values across neurons) and stay graph nodes.
NODE_TYPES = (
    "I",
    "IF",
    "LI",
    "LIF",
    "CubaLI",
    "CubaLIF",
    "Threshold",
    "Scale",
)

#: Keyed by node type string rather than `nir` class, so this package does not depend
#: on the `nir` library.
SEMANTICS: dict[str, SemanticsSet] = {
    "nir": {
        "I": I,
        "IF": IF,
        "LI": LI,
        "LIF": LIF,
        "CubaLI": CubaLI,
        "CubaLIF": CubaLIF,
        "Threshold": Threshold,
        "Scale": Scale,
    },
    # Subtractive reset and fire-before-integrate order, matching Spyx 1.0.0.
    "spyx": {
        "I": _spyx_defs.I,
        "IF": _spyx_defs.IF,
        "LI": _spyx_defs.LI,
        "LIF": _spyx_defs.LIF,
        "CubaLI": _spyx_defs.CubaLI,
        "CubaLIF": _spyx_defs.CubaLIF,
        "Threshold": _spyx_defs.Threshold,
        "Scale": _spyx_defs.Scale,
    },
}

#: The default semantics set.
DEFAULT = "nir"


def _check_complete(name: str, definitions: SemanticsSet) -> None:
    """Every set must define all eight built-in node types.

    Checked at import, so an incomplete set fails immediately rather than with a
    `KeyError` on the first graph that uses the missing node.
    """
    missing = set(NODE_TYPES) - definitions.keys()
    if missing:
        raise NirxError(
            "incomplete-semantics-set",
            f"semantics set {name!r} does not define {', '.join(sorted(missing))}; "
            f"every set must cover all of {', '.join(NODE_TYPES)}",
        )


for _name, _definitions in SEMANTICS.items():
    _check_complete(_name, _definitions)
del _name, _definitions


def resolve(name: str) -> SemanticsSet:
    """The set called ``name``, or an error naming the ones that exist."""
    try:
        return SEMANTICS[name]
    except KeyError:
        available = ", ".join(sorted(SEMANTICS))
        raise NirxError(
            "unknown-semantics",
            f"no semantics set named {name!r}; available sets: {available}",
        ) from None


def register(name: str, definitions: SemanticsSet) -> None:
    """Add a semantics set, usable afterwards wherever a set name is accepted.

    ``definitions`` must map all eight built-in node types to primitive classes. To
    change only some of them, start from an existing set:
    ``register("mine", {**SEMANTICS["nir"], "LIF": MyLIF})``.
    """
    if name in SEMANTICS:
        raise NirxError("duplicate-semantics", f"a semantics set named {name!r} exists")
    for node_type, primitive in definitions.items():
        if not (isinstance(primitive, type) and issubclass(primitive, Primitive)):
            raise NirxError(
                "type",
                f"semantics set {name!r} maps {node_type!r} to {primitive!r}, which is "
                f"not a primitive class",
            )
    _check_complete(name, definitions)
    SEMANTICS[name] = dict(definitions)
