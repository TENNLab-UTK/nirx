"""Graph builders: the second half of the test corpus.

Builders rather than committed files, because HDF5 output is not byte-reproducible;
tests write a file to a temp path when they need one.

The NIR paper's three example networks are reproduced as topologies: the right node
types wired the right way, with tiny channel counts and seeded weights. `hairball.py` is
generated instead: one seeded draw rendered as one node per neuron or as a population.

Every builder takes shape arguments and a seed, so a test can ask for a larger instance
of the same topology.
"""

from collections.abc import Callable

import nir

from tests.corpus.networks.custom import (
    custom_alif,
    latch_net,
    mixed_net,
    narrowing_source,
    noisy,
)
from tests.corpus.networks.hairball import hairball
from tests.corpus.networks.nir_paper import SRNN_DELAY, lif_chain, scnn, srnn
from tests.corpus.networks.shapes import (
    ambiguous_subgraph,
    biased_delay,
    delayed,
    input_less,
    nested,
    unreachable,
)
from tests.corpus.networks.trajectories import TRAJECTORY_NODES, trajectory_net

__all__ = [
    "EXPECTED_DIAGNOSTICS",
    "NETWORKS",
    "SRNN_DELAY",
    "TRAJECTORY_NODES",
    "ambiguous_subgraph",
    "biased_delay",
    "custom_alif",
    "delayed",
    "hairball",
    "input_less",
    "latch_net",
    "lif_chain",
    "mixed_net",
    "narrowing_source",
    "nested",
    "noisy",
    "scnn",
    "srnn",
    "trajectory_net",
    "unreachable",
]

#: The graphs that must import. The last four hold custom primitives and exist only as
#: `.nirx`. Fixtures built to fail are excluded. Builders take keyword-only shape and
#: seed arguments.
NETWORKS: dict[str, Callable[..., nir.NIRGraph]] = {
    "lif_chain": lif_chain,
    "scnn": scnn,
    "srnn": srnn,
    "nested": nested,
    "delayed": delayed,
    "hairball": hairball,
    "input_less": input_less,
    "biased_delay": biased_delay,
    "custom_alif": custom_alif,
    "latch_net": latch_net,
    "mixed_net": mixed_net,
    "noisy": noisy,
}

#: Diagnostics a network is expected to produce, by code. The SRNN's recurrent edge is a
#: combinational cycle, so importing it warns.
EXPECTED_DIAGNOSTICS: dict[str, tuple[str, ...]] = {"srnn": ("implicit-delay",)}
