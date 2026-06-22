"""Pytest bootstrap.

On Windows with this pinned numpy/MKL build, PyTorch's native DLLs must load
before pandas's runtime DLLs, otherwise torch raises a "DLL initialization
routine failed" error. pytest imports conftest.py before collecting any test
module, so importing torch here guarantees it wins the load order even though
other test modules import pandas during collection.
"""

import contextlib

with contextlib.suppress(Exception):
    import torch  # noqa: F401
