"""File reading and writing: vanilla `.nir` in `nir_file.py`, `.nirx` in `nirx.py`.

This package holds the file-format dependency on the `nir` library: its serializer, its
version dataset and its shape inference.
"""

from nirx.io.nir_file import (
    check_version,
    infer_shapes,
    multi_port_nodes,
    needs_inference,
    read_nir,
    read_nir_version,
)
from nirx.io.nirx import NIRX_VERSION, read_nirx, read_nirx_version, write_nirx

__all__ = [
    "NIRX_VERSION",
    "check_version",
    "infer_shapes",
    "multi_port_nodes",
    "needs_inference",
    "read_nir",
    "read_nir_version",
    "read_nirx",
    "read_nirx_version",
    "write_nirx",
]
