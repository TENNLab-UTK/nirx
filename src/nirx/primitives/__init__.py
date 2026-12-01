"""Primitive machinery: the definition DAG, DSL lowering, canonical JSON, the op
registry, and the per-neuron reference interpreter.

Ready-made primitives live in `nirx.library`. `nirx.semantics` is not re-exported here:
its definitions ``import nirx``, so importing them from this module would be circular.
"""

from nirx.primitives.canonical import SCHEMA, decode, encode, to_object
from nirx.primitives.dsl import (
    InputPort,
    NonSpikingPrimitive,
    OutputPort,
    Param,
    Primitive,
    SpikingPrimitive,
    State,
)
from nirx.primitives.expr import Literal, PrimitiveDef, canonicalize, prune
from nirx.primitives.interp import StepResult, initial_state, step
from nirx.primitives.printer import print_primitive
from nirx.primitives.types import DType
from nirx.primitives.value import Value

__all__ = [
    "SCHEMA",
    "DType",
    "InputPort",
    "Literal",
    "NonSpikingPrimitive",
    "OutputPort",
    "Param",
    "Primitive",
    "PrimitiveDef",
    "SpikingPrimitive",
    "State",
    "StepResult",
    "Value",
    "canonicalize",
    "decode",
    "encode",
    "initial_state",
    "print_primitive",
    "prune",
    "step",
    "to_object",
]
