# NIRX

NIRX ("NIR eXtended") is a strict superset of the
[Neuromorphic Intermediate Representation (NIR)](https://neuroir.org) in which a neuron
model is data in the file. A **primitive definition** is written once in a small Python
DSL, lowered to a typed dataflow graph, and stored as canonical JSON next to the network
in a `.nirx` file. Every built-in NIR neuron type (`LIF`, `CubaLIF`, `IF`, …) has one
written-down discrete-time meaning, so a NIRX file means the same thing to every tool
that reads it.

## Install

```bash
pip install "nirx @ git+https://github.com/TENNLab-UTK/nirx"
```

Requires Python 3.12 or newer.

## A custom neuron model

```python
import numpy as np
import nirx as nir  # a drop-in superset of the `nir` package


class LeakyThreshold(nir.SpikingPrimitive):
    tau = nir.Param()
    v_th = nir.Param()
    v = nir.State(init=0.0)
    i = nir.InputPort()

    def step(self) -> None:
        self.v = self.v + (1 / self.tau) * (self.i - self.v)
        self.fired = self.v > self.v_th
        if self.fired:
            self.v = 0.0


n = 4
graph = nir.NIRGraph(
    nodes={
        # dtype/range on a boundary let a compiler pick fixed-point word lengths.
        "input": nir.Input(
            input_type={"input": np.array([n])},
            metadata={"nirx.dtype": "real", "nirx.range": [0.0, 2.0]},
        ),
        "pop": LeakyThreshold(tau=8.0, v_th=np.ones(n)),
        "output": nir.Output(output_type={"output": np.array([n])}),
    },
    edges=[("input", "pop"), ("pop", "output")],
)
nir.write("network.nirx", graph)
assert nir.read("network.nirx")  # reads vanilla .nir files too
```

Ready-made models live in `nirx.library` (ALIF variants, Izhikevich, refractory LIF,
conductance-based LIF, integer LIF/CuBaLIF). The meaning NIRX gives each built-in NIR
node is in `nirx.semantics` (`nir` and `spyx` sets).

## Semantic elaboration

NIR leaves details such as the reset rule and the order of leak and threshold open.
NIRX pins them down with **semantics sets**: keyed collections of primitive
definitions for the eight built-in neuron types. Elaboration replaces every built-in
neuron node with its definition from the chosen set, so each neuron becomes an explicit
dataflow graph. Connectivity nodes (`Affine`, `Conv2d`, `Delay`, …) are left as they
are.

```python
graph = nir.read("snntorch_export.nir", semantics="nir")  # validate and elaborate

raw = nir.read("spyx_export.nir")       # as written
nir.validate(raw)                       # names, edges, ports, nirx.* metadata
graph = nir.elaborate(raw, "spyx")      # a node's metadata["nirx.semantics"] overrides
```

An elaborated graph can be written back with `nir.write`; every neuron in the file is
then a NIRX primitive.

Two sets ship today: `nir`, the reference reading of the NIR specification, and `spyx`,
which matches Spyx (subtractive reset, fire before integrate). More are planned, one
per simulator or hardware platform whose neurons differ. You can also write your own: a
set maps each built-in type to a primitive class whose parameters are that node's
fields, so it is usually an existing set with a few entries replaced.

```python
from nirx.semantics import SEMANTICS, register


class SubtractiveLIF(nir.SpikingPrimitive, primitive_name="mylab.lif"):
    tau = nir.Param()
    r = nir.Param()
    v_leak = nir.Param()
    v_threshold = nir.Param()
    v = nir.State(init=0.0)
    input = nir.InputPort()

    def step(self) -> None:
        self.v = self.v + (1 / self.tau) * (self.v_leak - self.v + self.r * self.input)
        self.fired = self.v > self.v_threshold
        if self.fired:
            self.v = self.v - self.v_threshold


register("mylab", {**SEMANTICS["nir"], "LIF": SubtractiveLIF})
graph = nir.read("export.nir", semantics="mylab")
```

A definition may leave out a field it does not use (here `v_reset`), but it cannot
declare a parameter the node type lacks.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests
uv run mypy
```

## License

BSD 3-Clause; see [LICENSE](LICENSE).

## AI assistance

This project was developed with AI assistance. All code is reviewed and tested by the
maintainers.
