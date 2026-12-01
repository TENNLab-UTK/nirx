"""Ready-made custom primitives: neuron models NIR cannot express, written in the DSL.

    from nirx.library import ALIF

These double as worked examples. Registry names are namespaced (``nirx.alif``). A
``.nirx`` file carries its own copy of each definition, so a later change to a library
primitive never changes what an existing file computes.
"""

from nirx.library.alif import ALIF
from nirx.library.coba_lif import CobaLIF
from nirx.library.integer_cuba_lif import IntegerCuBaLIF
from nirx.library.integer_lif import IntegerLIF
from nirx.library.izhikevich import Izhikevich
from nirx.library.norse_alif import NorseALIF
from nirx.library.refractory_lif import RefractoryLIF
from nirx.library.spyx_alif import SpyxALIF

__all__ = [
    "ALIF", "CobaLIF", "IntegerCuBaLIF", "IntegerLIF", "Izhikevich", "NorseALIF",
    "RefractoryLIF", "SpyxALIF",
]
