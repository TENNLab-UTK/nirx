"""NIRX (NIR eXtended): NIR with user-defined neuron models.

NIRX is a strict superset of the Neuromorphic Intermediate Representation (NIR). A
neuron model is data in the file: a *primitive definition*, written once in a small
Python DSL and stored as canonical JSON next to the graph. Every built-in NIR neuron
type has one written-down discrete-time meaning (`nirx.semantics`), so a NIRX file means
the same thing to every tool that reads it.

This module is the authoring surface: the DSL, the builtins a primitive body may use,
the graph-construction API, `read`/`write`, and `validate`/`elaborate`. The whole
vanilla NIR node set is re-exported, so ``import nirx as nir`` is a drop-in superset.
The builtins (``exp``, ``clamp``, ...) are recognized by name inside ``step()`` even
when not imported; the exports let a primitive body type-check and lint cleanly.

`elaborate` is semantic elaboration: it replaces each built-in NIR neuron node with
its definition from a semantics set, so every neuron becomes an explicit primitive.

Ready-made primitives live in `nirx.library`. The meaning of the built-in NIR neuron
types is in `nirx.semantics`; the primitive machinery (lowering, canonical JSON, the
operator set, the reference interpreter) is in `nirx.primitives`.
"""

from nirx.authoring import (
    IF,
    LI,
    LIF,
    Affine,
    AvgPool2d,
    Conv1d,
    Conv2d,
    CubaLI,
    CubaLIF,
    Delay,
    Flatten,
    I,
    Input,
    Linear,
    NIRGraph,
    Output,
    PrimitiveInstance,
    Scale,
    SumPool2d,
    Threshold,
)
from nirx.diagnostics import Diagnostic, NirxError, NirxWarning
from nirx.io import read_nirx
from nirx.io import write_nirx as write
from nirx.primitives import (
    DType,
    InputPort,
    NonSpikingPrimitive,
    OutputPort,
    Param,
    Primitive,
    PrimitiveDef,
    SpikingPrimitive,
    State,
    Value,
    decode,
    encode,
    print_primitive,
)
from nirx.primitives.functions import (
    abs,
    ceil,
    clamp,
    exp,
    floor,
    log,
    max,
    min,
    sigmoid,
    tanh,
    uniform,
)

# isort: split
# Imported last: the semantics sets these load do `import nirx` themselves.
from nirx.elaborate import elaborate
from nirx.validate import validate

__version__ = "0.1.0"


def read(path: str, *, semantics: str | None = None) -> NIRGraph:
    """Read a `.nirx` or `.nir` file.

    With ``semantics`` (a set name such as ``"nir"`` or ``"spyx"``), the graph is also
    validated and elaborated, so every built-in neuron node becomes an explicit NIRX
    primitive. Without it, the graph is returned as written.
    """
    graph = read_nirx(path)
    if semantics is None:
        return graph
    validate(graph)
    return elaborate(graph, semantics)

__all__ = [
    "IF",
    "LI",
    "LIF",
    "Affine",
    "AvgPool2d",
    "Conv1d",
    "Conv2d",
    "CubaLI",
    "CubaLIF",
    "DType",
    "Delay",
    "Diagnostic",
    "Flatten",
    "I",
    "Input",
    "InputPort",
    "Linear",
    "NIRGraph",
    "NirxError",
    "NirxWarning",
    "NonSpikingPrimitive",
    "Output",
    "OutputPort",
    "Param",
    "Primitive",
    "PrimitiveDef",
    "PrimitiveInstance",
    "Scale",
    "SpikingPrimitive",
    "State",
    "SumPool2d",
    "Threshold",
    "Value",
    "__version__",
    "abs",
    "ceil",
    "clamp",
    "decode",
    "elaborate",
    "encode",
    "exp",
    "floor",
    "log",
    "max",
    "min",
    "print_primitive",
    "read",
    "sigmoid",
    "tanh",
    "uniform",
    "validate",
    "write",
]
