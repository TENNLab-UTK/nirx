"""The `.nirx` file format.

A network with a custom primitive round-trips, `write(read(write(g)))` is stable, and
reading works in a subprocess where the authoring class was never imported.

HDF5 is not byte-reproducible, so "stable" means the logical image: every group,
dataset, dtype and value, compared directly.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import h5py
import nir
import nir.serialization as nir_serialization
import numpy as np
import pytest

import nirx
from nirx.authoring import PrimitiveInstance
from nirx.diagnostics import NirxError, collect
from nirx.io import (
    NIRX_VERSION,
    read_nir,
    read_nir_version,
    read_nirx,
    read_nirx_version,
    write_nirx,
)
from nirx.library import ALIF
from tests.corpus.networks import NETWORKS, custom_alif, lif_chain, mixed_net

# -- the logical file image ------------------------------------------------------------


def image(path: Path) -> dict[str, Any]:
    """Every group and dataset in the file, as plain comparable data.

    Numeric arrays become ``(dtype, shape, bytes)``, so the comparison is exact and a
    dtype change fails. The edge list is the exception: h5py stores strings as an object
    array, whose bytes are pointers.
    """

    def walk(group: h5py.Group) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for key, item in group.items():
            if isinstance(item, h5py.Group):
                found[key] = walk(item)
            else:
                found[key] = _scalar(item[()])
        return found

    def _scalar(value: Any) -> Any:
        if isinstance(value, np.ndarray) and value.dtype == object:
            return ("object", value.shape, np.vectorize(_text)(value).tolist())
        if isinstance(value, np.ndarray):
            return (str(value.dtype), value.shape, value.tobytes())
        return value

    def _text(raw: Any) -> str:
        return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)

    with h5py.File(str(path), "r") as handle:
        return walk(handle)


@pytest.fixture(params=sorted(NETWORKS))
def network_name(request: pytest.FixtureRequest) -> str:
    return str(request.param)


# -- the headline test ---------------------------------------------------------------


def test_writing_reading_and_writing_again_is_byte_stable(
    network_name: str, tmp_path: Path
) -> None:
    """`write(read(write(g)))`, over every corpus network."""
    first, second = tmp_path / "a.nirx", tmp_path / "b.nirx"
    write_nirx(first, NETWORKS[network_name]())
    write_nirx(second, read_nirx(first))
    assert image(first) == image(second)




def test_a_custom_primitive_round_trips(tmp_path: Path) -> None:
    """Values, shape, and the definition itself come back as they went in."""
    path = tmp_path / "alif.nirx"
    original = custom_alif()
    write_nirx(path, original)
    restored = read_nirx(path)

    before = original.nodes["pop"]
    after = restored.nodes["pop"]
    assert isinstance(before, PrimitiveInstance) and isinstance(
        after, PrimitiveInstance
    )
    assert after.primitive == before.primitive
    assert after.shape == before.shape
    assert after.init == before.init
    assert set(after.params) == set(before.params)
    for name, value in before.params.items():
        assert np.array_equal(after.params[name], value)
        assert type(after.params[name]) is type(value)


def test_a_node_level_range_round_trips(tmp_path: Path) -> None:
    """A node-level `range=` survives write/read, with a scalar `lo` and a per-neuron
    `hi`.
    """
    n = 8
    path = tmp_path / "ranged.nirx"
    original = nirx.NIRGraph(
        nodes={
            "input": nirx.Input(input_type={"input": np.array([n])}),
            "pop": ALIF(
                tau=20.0, tau_a=200.0, v_th=np.linspace(0.8, 1.2, n), beta=0.1,
                range={"v": (-1.0, np.linspace(1.0, 2.0, n))},
            ),
            "output": nirx.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "pop"), ("pop", "output")],
    )
    write_nirx(path, original)
    restored = read_nirx(path)

    before = original.nodes["pop"]
    after = restored.nodes["pop"]
    assert isinstance(before, PrimitiveInstance) and isinstance(
        after, PrimitiveInstance
    )
    assert set(after.range) == {"v"}
    lo, hi = after.range["v"]
    assert lo == -1.0
    assert np.array_equal(hi, np.linspace(1.0, 2.0, n))


def test_reading_works_without_the_authoring_class(tmp_path: Path) -> None:
    """A file reads without the class that defined its primitive.

    The subprocess also asserts `nirx.library` was never imported, so the test cannot
    pass because something imported it transitively.
    """
    path = tmp_path / "alif.nirx"
    write_nirx(path, custom_alif())

    script = textwrap.dedent(
        f"""
        import sys
        import nirx

        assert "nirx.library" not in sys.modules, "the class got imported"
        graph = nirx.read({str(path)!r})
        node = graph.nodes["pop"]
        assert type(node).__name__ == "PrimitiveInstance", type(node)
        assert node.primitive.name == "nirx.alif"
        assert node.primitive.kind == "spiking"
        assert sorted(node.params) == ["beta", "tau", "tau_a", "v_th"]
        assert node.init == {{"v": 0.25}}
        assert "nirx.library" not in sys.modules, "reading imported it"
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


# -- the registry ----------------------------------------------------------------------


def test_definitions_are_deduplicated(tmp_path: Path) -> None:
    """Three custom nodes, two definitions in /primitives."""
    path = tmp_path / "mixed.nirx"
    write_nirx(path, mixed_net())
    with h5py.File(str(path), "r") as handle:
        assert sorted(handle["primitives"]) == [
            "nirx.alif",
            "nirx.integer_lif",
        ]


def test_nodes_sharing_a_definition_share_one_object_on_read(tmp_path: Path) -> None:
    """Decoded once per key, so sharing survives reading."""
    path = tmp_path / "mixed.nirx"
    write_nirx(path, mixed_net())
    graph = read_nirx(path)
    first = graph.nodes["adaptive_a"]
    second = graph.nodes["adaptive_b"]
    assert isinstance(first, PrimitiveInstance)
    assert isinstance(second, PrimitiveInstance)
    assert first.primitive is second.primitive


def test_two_definitions_under_one_name_are_refused(tmp_path: Path) -> None:
    """Keeping one silently would compile the wrong neuron."""

    class First(nirx.SpikingPrimitive, primitive_name="collide"):
        v = nirx.State(init=0.0)
        v_th = nirx.Param()
        i = nirx.InputPort()

        def step(self) -> None:
            self.v = self.v + self.i
            self.fired = self.v > self.v_th

    class Second(nirx.SpikingPrimitive, primitive_name="collide"):
        v = nirx.State(init=0.0)
        v_th = nirx.Param()
        i = nirx.InputPort()

        def step(self) -> None:
            self.v = self.v + 2.0 * self.i  # a different neuron under the same name
            self.fired = self.v > self.v_th

    graph = nirx.NIRGraph(
        nodes={"a": First(v_th=np.ones(2)), "b": Second(v_th=np.ones(2))}, edges=[]
    )
    with pytest.raises(NirxError) as caught:
        write_nirx(tmp_path / "collide.nirx", graph)
    assert caught.value.code == "primitive-collision"




def test_a_node_referencing_a_missing_definition_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "alif.nirx"
    write_nirx(path, custom_alif())
    with h5py.File(str(path), "r+") as handle:
        del handle["primitives"]["nirx.alif"]
    with pytest.raises(NirxError) as caught:
        read_nirx(path)
    assert caught.value.code == "unknown-primitive"


def test_a_registry_key_must_match_the_definition_it_holds(tmp_path: Path) -> None:
    """A registry key that disagrees with its definition's name is malformed."""
    path = tmp_path / "alif.nirx"
    write_nirx(path, custom_alif())
    with h5py.File(str(path), "r+") as handle:
        blob = handle["primitives"]["nirx.alif"][()]
        del handle["primitives"]["nirx.alif"]
        handle["primitives"].create_dataset(
            "something.else", data=blob, dtype=h5py.string_dtype()
        )
    with pytest.raises(NirxError) as caught:
        read_nirx(path)
    assert caught.value.code == "invalid-nirx"


# -- vanilla interop -------------------------------------------------------------------


def test_a_graph_without_custom_nodes_writes_no_registry(tmp_path: Path) -> None:
    path = tmp_path / "vanilla.nirx"
    write_nirx(path, lif_chain())
    with h5py.File(str(path), "r") as handle:
        assert "primitives" not in handle
        assert handle["nirx"][()].decode() == NIRX_VERSION


def test_a_file_with_no_custom_nodes_stays_readable_by_vanilla_nir(
    tmp_path: Path,
) -> None:
    """A file with no custom nodes opens with `nir.read`."""
    path = tmp_path / "vanilla.nirx"
    write_nirx(path, lif_chain())
    restored = nir_serialization.read(str(path), type_check=False)
    assert isinstance(restored, nir.NIRGraph)
    assert set(restored.nodes) == {"input", "fc", "lif", "output"}


def test_our_reader_agrees_with_the_librarys_on_a_vanilla_file(tmp_path: Path) -> None:
    """On a vanilla file, our reader and `nir.serialization.read` agree.

    Nodes, types, edge order, values and the declared version are compared.
    """
    path = tmp_path / "written_by_nir.nir"
    nir_serialization.write(str(path), lif_chain())

    ours, theirs = read_nirx(path), read_nir(path)
    assert {name: type(node).__name__ for name, node in ours.nodes.items()} == {
        name: type(node).__name__ for name, node in theirs.nodes.items()
    }
    assert [tuple(edge) for edge in ours.edges] == [
        tuple(edge) for edge in theirs.edges
    ]
    mine, yours = ours.nodes["lif"], theirs.nodes["lif"]
    assert isinstance(mine, nir.LIF) and isinstance(yours, nir.LIF)
    assert np.array_equal(mine.tau, yours.tau)
    assert ours.nir_version == read_nir_version(path)


def test_a_vanilla_file_reads_with_no_version_and_no_complaint(tmp_path: Path) -> None:
    """A file without `/nirx` reads with no warning."""
    path = tmp_path / "written_by_nir.nir"
    nir_serialization.write(str(path), lif_chain())
    assert read_nirx_version(path) is None
    graph = read_nirx(path)
    assert graph.nirx_version is None
    assert graph.nir_version == str(nir.version)


# -- version policy --------------------------------------------------------------------


def test_an_unknown_major_version_is_rejected(tmp_path: Path) -> None:
    """An unknown major container version is rejected."""
    path = tmp_path / "future.nirx"
    write_nirx(path, lif_chain())
    _restamp(path, "9.0")
    with pytest.raises(NirxError) as caught:
        read_nirx(path)
    assert caught.value.code == "nirx-version"


def test_an_unknown_minor_version_warns_and_reads(tmp_path: Path) -> None:
    path = tmp_path / "newer.nirx"
    write_nirx(path, lif_chain())
    _restamp(path, f"{NIRX_VERSION.split('.')[0]}.99")
    with collect() as found:
        graph = read_nirx(path)
    assert [d.code for d in found] == ["nirx-version"]
    assert graph.nirx_version.endswith(".99")  # type: ignore[union-attr]


def test_an_older_minor_version_is_silent(tmp_path: Path) -> None:
    path = tmp_path / "older.nirx"
    write_nirx(path, lif_chain())
    _restamp(path, "0.0")
    with collect() as found:
        read_nirx(path)
    assert found == []




def _restamp(path: Path, version: str) -> None:
    with h5py.File(str(path), "r+") as handle:
        del handle["nirx"]
        handle.create_dataset("nirx", data=version, dtype=h5py.string_dtype())


# -- ports through the file ------------------------------------------------------------






# -- values ----------------------------------------------------------------------------




def test_scalar_and_array_parameters_stay_distinguishable(tmp_path: Path) -> None:
    """A scalar is "this value for every neuron"; an array is one value each."""
    path = tmp_path / "alif.nirx"
    write_nirx(path, custom_alif(n=8))
    node = read_nirx(path).nodes["pop"]
    assert isinstance(node, PrimitiveInstance)
    assert isinstance(node.params["tau"], float)
    assert isinstance(node.params["v_th"], np.ndarray)
    assert node.params["v_th"].shape == (8,)


def test_an_integer_parameter_survives_as_an_integer(tmp_path: Path) -> None:
    path = tmp_path / "mixed.nirx"
    write_nirx(path, mixed_net())
    node = read_nirx(path).nodes["integer"]
    assert isinstance(node, PrimitiveInstance)
    assert isinstance(node.params["leak_shift"], int)
    assert node.params["v_th"].dtype == np.int64  # type: ignore[union-attr]






# -- malformed files -------------------------------------------------------------------


def test_a_file_that_is_not_a_nir_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "junk.nirx"
    path.write_bytes(b"not hdf5 at all")
    with pytest.raises(NirxError) as caught:
        read_nirx(path)
    assert caught.value.code == "invalid-nirx"


def test_a_file_with_no_node_group_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "empty.nirx"
    with h5py.File(str(path), "w") as handle:
        handle.create_dataset("nirx", data=NIRX_VERSION, dtype=h5py.string_dtype())
    with pytest.raises(NirxError) as caught:
        read_nirx(path)
    assert caught.value.code == "invalid-nirx"


# -- the generated corpus --------------------------------------------------------------




class _nothing:
    """A context manager that does nothing."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None
