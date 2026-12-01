"""Primitive definitions that put pressure on the implementation.

Unlike `nirx.library`, these are not examples to copy.

``Threshold``, ``Scale`` and ``LI`` shadow built-in NIR node types: ``LI`` integrates
by exponential rather than forward Euler, ``Threshold`` fires on ``>=`` rather than
``>``, and ``Scale`` is identical, as the control. ``NoisyLIF`` covers ξ taps,
``GatedLIF`` compile-time ``if`` and deleted-branch domain errors, ``DualExpDecay``
partial-binding folding, ``BarrelLIF`` a runtime shift amount, ``LatchLIF`` a two-port
neuron that feeds through on one port only, and ``FiresFirstLIF`` an output that depends
on no input port. Parameter values for all of them are in `tests.corpus.BINDINGS`.
"""

from tests.corpus.primitives.barrel_lif import BarrelLIF
from tests.corpus.primitives.dual_exp_decay import DualExpDecay
from tests.corpus.primitives.fires_first_lif import FiresFirstLIF
from tests.corpus.primitives.gated_lif import GatedLIF
from tests.corpus.primitives.latch_lif import LatchLIF
from tests.corpus.primitives.li import LI
from tests.corpus.primitives.noisy_lif import NoisyLIF
from tests.corpus.primitives.scale import Scale
from tests.corpus.primitives.threshold import Threshold

__all__ = [
    "FIXTURES",
    "LI",
    "BarrelLIF",
    "DualExpDecay",
    "FiresFirstLIF",
    "GatedLIF",
    "LatchLIF",
    "NoisyLIF",
    "Scale",
    "Threshold",
]

FIXTURES = [
    BarrelLIF, DualExpDecay, FiresFirstLIF, GatedLIF, LatchLIF, LI, NoisyLIF, Scale,
    Threshold,
]
