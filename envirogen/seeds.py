"""Named random streams from one build seed.

Each part of a build draws from its own stream, named for what it makes. Adding a feature, or
drawing more numbers in one, does not change what any other part draws. Both forestgen (``seed +
101``, ``seed + 500``) and trenchgen (``seed * 977 + 3``) did this by hand with offsets.

    seeds = Seeds(7)
    rng = seeds.rng("gravel")             # numpy Generator, same for (7, "gravel") every run
    rng = seeds.rng("tufts", 3)           # a stream per item: name plus any number of keys
    seeds.int("noise")                    # a plain int seed, for code that wants one
"""

from __future__ import annotations

import hashlib

import numpy as np


class Seeds:
    def __init__(self, seed: int):
        self.seed = int(seed)

    def int(self, name: str, *keys) -> int:
        """A 63-bit seed for (build seed, name, keys)."""
        text = "/".join(map(str, (self.seed, name, *keys)))
        return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little") >> 1

    def rng(self, name: str, *keys) -> np.random.Generator:
        return np.random.default_rng(self.int(name, *keys))

    def child(self, name: str) -> Seeds:
        """Seeds for a sub-builder, whose own names will not collide with this one's."""
        return Seeds(self.int(name))

    def __repr__(self) -> str:
        return f"Seeds({self.seed})"
