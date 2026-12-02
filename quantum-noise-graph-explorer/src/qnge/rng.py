"""Reproducible random streams.

Every random component draws from its own named stream, derived from one
master seed. A stream depends only on (master seed, name), so adding or
removing a noise component never changes the numbers drawn by another.
"""

from __future__ import annotations

import hashlib

import numpy as np


def _name_key(name: str) -> int:
    """Stable 64-bit integer for a stream name (independent of PYTHONHASHSEED)."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def stream(seed: int, name: str) -> np.random.Generator:
    """Return the generator for stream `name` under master `seed`."""
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(_name_key(name),))
    return np.random.default_rng(ss)
