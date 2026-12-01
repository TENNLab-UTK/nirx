"""Stateless non-spiking primitive: elementwise multiply by a parameter.

Computes the same as `nirx.semantics.nir.Scale`; it is the control for ``li.py`` and
``threshold.py``. The only difference is the port name, ``i`` here against the
built-in's ``input``.
"""

from __future__ import annotations

import nirx


class Scale(nirx.NonSpikingPrimitive):
    scale = nirx.Param()

    i = nirx.InputPort()

    def step(self) -> None:
        self.output = self.scale * self.i
