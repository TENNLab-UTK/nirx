"""Graphs containing custom primitives, which only a `.nirx` file can hold.

- `custom_alif` mixes a scalar and an array parameter on one node and overrides a
  state's initial value, so both must survive a round trip.
- `latch_net` wires a two-port primitive, which a bare edge cannot address
  (`error[ambiguous-port]`); its edges name the port.
- `mixed_net` holds two nodes of one primitive, a second primitive and a vanilla `LIF`,
  so `/primitives` must deduplicate the pair, carry both definitions and leave the
  vanilla node alone.
- `noisy` holds the only primitive that draws random numbers.
- `narrowing_source` feeds a real-valued source into an `int`-declared port. It is not
  in `NETWORKS`, because the corpus-wide differential suite drives every boundary with
  integers when any population needs them, which would defeat the test.
"""

from __future__ import annotations

import numpy as np

import nirx
from nirx.library import ALIF, IntegerLIF
from tests.corpus.primitives.latch_lif import LatchLIF
from tests.corpus.primitives.noisy_lif import NoisyLIF

__all__ = [
    "custom_alif", "latch_net", "mixed_net", "narrowing_source", "noisy",
]


def custom_alif(*, n: int = 8, tau: float = 20.0, seed: int = 0) -> nirx.NIRGraph:
    """`Input → Affine → ALIF → Output`, per-neuron thresholds, and an init override.

    ``tau`` is one value for the population and ``v_th`` one per neuron.
    """
    rng = np.random.default_rng(seed)
    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "fc": nirx.Affine(
                weight=rng.normal(size=(n, n)) / np.sqrt(n), bias=np.zeros(n)
            ),
            "pop": ALIF(
                tau=tau,
                tau_a=10 * tau,
                v_th=np.linspace(0.8, 1.2, n),
                beta=0.1,
                init={"v": 0.25},
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "fc"), ("fc", "pop"), ("pop", "output")],
    )


def latch_net(*, n: int = 4, seed: int = 0) -> nirx.NIRGraph:
    """A `LatchLIF` whose two input ports are fed by two different sources.

    The edges name their ports (``"latch:gate"``). The gate path has no delay: ``gate``
    reaches only a state variable, so it does not feed through.
    """
    rng = np.random.default_rng(seed)
    return nirx.NIRGraph(
        nodes={
            "drive": nirx.Input(input_type={"input": np.array([n])}),
            "modulation": nirx.Input(input_type={"input": np.array([n])}),
            "weights": nirx.Linear(weight=rng.normal(size=(n, n)) / np.sqrt(n)),
            "latch": LatchLIF(tau=20.0, v_th=np.ones(n)),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("drive", "weights"),
            ("weights", "latch:input"),
            ("modulation", "latch:gate"),
            ("latch", "output"),
        ],
    )


def mixed_net(*, n: int = 4, seed: int = 0) -> nirx.NIRGraph:
    """Two `ALIF` populations, an `IntegerLIF`, and a vanilla `LIF`, side by side.

    Three custom nodes, two registry entries: the two `ALIF`s share one definition and
    so one `/primitives` entry. The vanilla `LIF` stays a `LIF`.
    """
    rng = np.random.default_rng(seed)

    def fan() -> nirx.Linear:
        return nirx.Linear(weight=rng.normal(size=(n, n)) / np.sqrt(n))

    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "w1": fan(),
            "w2": fan(),
            # Integer weights, because `integer`'s input port is declared `int`.
            "w3": nirx.Linear(weight=rng.integers(-8, 9, size=(n, n)).astype(float)),
            "adaptive_a": ALIF(
                tau=20.0, tau_a=200.0, v_th=np.ones(n), beta=0.1
            ),
            "adaptive_b": ALIF(
                tau=20.0, tau_a=200.0, v_th=np.full(n, 1.5), beta=0.2
            ),
            # All scalars but one, declared `int`: an int parameter must keep its type
            # through the file.
            "integer": IntegerLIF(leak_shift=3, v_th=np.full(n, 64), v_reset=0),
            "vanilla": nirx.LIF(
                tau=np.full(n, 20.0),
                r=np.ones(n),
                v_leak=np.zeros(n),
                v_threshold=np.ones(n),
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[
            ("input", "w1"),
            ("input", "w2"),
            ("input", "w3"),
            ("w1", "adaptive_a"),
            ("w2", "adaptive_b"),
            ("w3", "integer"),
            ("adaptive_a", "vanilla"),
            ("vanilla", "output"),
            # Three producers into one boundary are summed, and every population stays
            # reachable, so nothing warns.
            ("adaptive_b", "output"),
            ("integer", "output"),
        ],
    )


def narrowing_source(*, n: int = 1) -> nirx.NIRGraph:
    """`Input → Linear → IntegerLIF → Output` with a real-valued source.

    The identity weight is integral, but `input` is a real-valued boundary, so a
    fractional drive reaches `integer`'s `int`-declared port unchanged. `v_th` is out of
    reach, so the neuron never fires during a short run.
    """
    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "w": nirx.Linear(weight=np.eye(n)),
            "integer": IntegerLIF(
                leak_shift=0, v_th=np.full(n, 10_000), v_reset=0
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "w"), ("w", "integer"), ("integer", "output")],
    )


def noisy(*, n: int = 4, noise: float = 0.5, seed: int = 0) -> nirx.NIRGraph:
    """`Input → Linear → NoisyLIF → Output`: the only network that draws.

    `NoisyLIF` draws twice, in two phases, so this also exercises tap numbering. The
    weight is the identity, so any variation in the output is the noise. Compiling it
    raises `warning[stochastic-primitive]`, which any helper that compiles the whole
    corpus must expect (`pyproject.toml` turns unhandled `NirxWarning`s into failures).
    """
    del seed  # deterministic; kept for the common builder signature
    return nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "weights": nirx.Linear(weight=np.eye(n)),
            "pop": NoisyLIF(
                tau=20.0, v_th=np.ones(n), noise=noise, jitter=0.05
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "weights"), ("weights", "pop"), ("pop", "output")],
    )
