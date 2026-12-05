"""Canonical keys: two initial states get the same key iff one is a symmetry image of the other.

Life (isotropic, torus): 8 rotations/reflections x 900 translations = 7200 images.
Rule 110 (ring): translations only (64). Rule 110 is NOT mirror-symmetric (its mirror is rule 124),
so reflecting a state can change the label and must not be treated as a duplicate.
Life keys are 64-bit hashes (min over all images of a fixed random linear hash).
"""
from __future__ import annotations

import numpy as np

from .engine import LIFE_W, RING_W, life_pack

_W = np.uint64(LIFE_W)
_WTS = np.random.default_rng(0xC0FFEE).integers(1, 2**62, size=LIFE_W, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
_SH = np.arange(LIFE_W, dtype=np.uint64)
_IDX = (np.arange(LIFE_W)[:, None] + np.arange(LIFE_W)[None, :]) % LIFE_W  # [row shift k, row]
_M = np.uint64((1 << LIFE_W) - 1)


def dihedral(x):
    return [np.rot90(v, k) for v in (x, x.T) for k in range(4)]


def life_canon(x):
    P = life_pack(np.stack(dihedral(np.asarray(x, dtype=np.uint8)))).astype(np.uint64)   # (8,30)
    Rs = ((P[:, None, :] << _SH[None, :, None]) | (P[:, None, :] >> (_W - _SH)[None, :, None])) & _M  # (8, colshift, row)
    A = Rs[:, :, _IDX]                                                                     # (8, colshift, rowshift, row)
    return int((A * _WTS).sum(axis=-1, dtype=np.uint64).min())


def ring_canon(x):
    v = 0
    for j, b in enumerate(np.asarray(x).tolist()):
        v |= int(b) << j
    mask = (1 << RING_W) - 1
    return min(((v << s) | (v >> (RING_W - s))) & mask for s in range(RING_W))
