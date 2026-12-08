"""Where datasets live on disk.

The data release (see the README, "Datasets") is downloaded once into a folder, one sub-folder per part and split:
``<data root>/<part>/<split>/``. Configs name datasets relative to that folder, e.g. ``path: search/train``.
The folder is taken from ``data.root`` in the config, else from the ``SPECTER3_DATA`` environment variable.
Absolute paths are used as they are.
"""
from __future__ import annotations

import os
from pathlib import Path

_DATA_ROOT: str | None = None


def set_data_root(root: str | None) -> None:
    """Set the data folder for this process (``data.root`` in the config); None leaves ``SPECTER3_DATA`` in charge."""
    global _DATA_ROOT
    _DATA_ROOT = root or None


def data_root() -> str | None:
    return _DATA_ROOT or os.environ.get("SPECTER3_DATA") or None


def resolve(path: str) -> str:
    """Absolute location of a dataset path from a config."""
    if os.path.isabs(path):
        return path
    root = data_root()
    if not root:
        raise ValueError(f"dataset path {path!r} is relative: set data.root in the config or the SPECTER3_DATA "
                         "environment variable to the folder the data release was downloaded to")
    return str(Path(root) / path)
