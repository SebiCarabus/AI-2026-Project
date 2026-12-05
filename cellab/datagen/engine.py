"""Exact classifiers: fast bit-parallel batch engines (Life, rule 110) + a generic oracle.

Every classifier answers the same question for a deterministic automaton on a finite
world: what is the transient (steps before the first repeated state), the period of the
cycle that follows, and how many cells are alive in the first cycle state?  A state is
a repeat only if its bytes are identical to an earlier state (exact keys, no hashing).
A run is "resolved" iff transient + period <= cap.
"""
from __future__ import annotations

import numpy as np

EXTINCT, STILL, OSC, UNRESOLVED = 0, 1, 2, 3
OUTCOME_NAMES = {EXTINCT: "extinct", STILL: "still_life", OSC: "oscillator", UNRESOLVED: "unresolved"}


def _outcome(mu, per, alive):
    return np.where(mu < 0, UNRESOLVED, np.where(per >= 2, OSC, np.where(alive == 0, EXTINCT, STILL))).astype(np.uint8)


def classify_packed(state, step, popcount, cap):
    """Classify a batch. `state` has one row per sample; `step` maps a batch to the next batch."""
    n = len(state)
    mu = np.full(n, -1, dtype=np.int64)
    per = np.full(n, -1, dtype=np.int64)
    alive = np.zeros(n, dtype=np.int64)
    idx = np.arange(n)
    seen = [dict() for _ in range(n)]
    t = 0
    while len(idx):
        sz = state[0].nbytes
        blob = state.tobytes()
        keep = np.ones(len(idx), dtype=bool)
        for j, i in enumerate(idx.tolist()):
            key = blob[j * sz:(j + 1) * sz]
            d = seen[i]
            m = d.get(key)
            if m is None:
                d[key] = t
            else:
                mu[i], per[i], alive[i] = m, t - m, popcount(state[j])
                keep[j] = False
                seen[i] = None
        if not keep.all():
            state, idx = state[keep], idx[keep]
        if not len(idx):
            break
        if t >= cap:
            for j, i in enumerate(idx.tolist()):
                alive[i] = popcount(state[j])
            break
        state = step(state)
        t += 1
    return mu, per, alive, _outcome(mu, per, alive)


# ----------------------------------------------------------------------------- Game of Life (30x30 torus)
LIFE_W = 30
_M32 = np.uint32((1 << LIFE_W) - 1)
_ONE32, _TOP32 = np.uint32(1), np.uint32(LIFE_W - 1)


def life_pack(X):
    """(B,30,30) uint8 -> (B,30) uint32, one bit per cell (bit j = column j)."""
    p = np.ascontiguousarray(np.packbits(np.asarray(X, dtype=np.uint8), axis=2, bitorder="little"))
    return p.view("<u4").reshape(len(X), LIFE_W).copy()


def life_unpack(R):
    b = np.ascontiguousarray(R).view(np.uint8).reshape(len(R), LIFE_W, 4)
    return np.unpackbits(b, axis=2, bitorder="little")[:, :, :LIFE_W]


def life_step(R):
    """One B3/S23 step on the torus for a whole batch (bit-sliced adders)."""
    L = ((R << _ONE32) | (R >> _TOP32)) & _M32
    Rr = ((R >> _ONE32) | ((R & _ONE32) << _TOP32)) & _M32
    x = L ^ R
    h0 = x ^ Rr                     # horizontal 3-cell sum, bit 0
    h1 = (L & R) | (Rr & x)         # bit 1
    u0, d0 = np.roll(h0, 1, axis=1), np.roll(h0, -1, axis=1)
    u1, d1 = np.roll(h1, 1, axis=1), np.roll(h1, -1, axis=1)
    y = u0 ^ h0
    s0 = y ^ d0
    c0 = (u0 & h0) | (d0 & y)
    z = u1 ^ h1
    t1 = z ^ d1
    t2 = (u1 & h1) | (d1 & z)
    s1 = t1 ^ c0
    t3 = t1 & c0
    s2 = t2 ^ t3
    n3 = s0 & s1 & ~s2             # 3x3 total (centre included) == 3
    n4 = s2 & ~s0 & ~s1            # == 4
    return (n3 | (R & n4)) & _M32


def _life_pop(row):
    return int(np.unpackbits(row.view(np.uint8)).sum())


def classify_life(X, cap):
    return classify_packed(life_pack(X), life_step, _life_pop, cap)


# ----------------------------------------------------------------------------- Rule 110 (ring of 64 cells)
RING_W = 64
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_ONE64, _TOP64 = np.uint64(1), np.uint64(RING_W - 1)


def ring_pack(X):
    X = np.asarray(X, dtype=np.uint64)
    return (X << np.arange(RING_W, dtype=np.uint64)).sum(axis=1, dtype=np.uint64)


def ring_unpack(S):
    return ((S[:, None] >> np.arange(RING_W, dtype=np.uint64)) & _ONE64).astype(np.uint8)


def ring110_step(S):
    """Rule 110: new = (centre OR right) AND NOT (left AND centre AND right)."""
    L = (S << _ONE64) | (S >> _TOP64)
    R = (S >> _ONE64) | (S << _TOP64)
    return (S | R) & ~(L & S & R)


def _ring_pop(x):
    return bin(int(x)).count("1")


def classify_ring110(X, cap):
    return classify_packed(ring_pack(X), ring110_step, _ring_pop, cap)


# ----------------------------------------------------------------------------- generic oracle (uses domain.Automaton)
def classify_generic(automaton, cells, cap):
    """Reference implementation on top of Automaton.step(); slow but works for any deterministic automaton."""
    from domain import Grid
    g = Grid(cells)
    seen, t = {}, 0
    while True:
        key = g.cells.tobytes()
        if key in seen:
            mu, per = seen[key], t - seen[key]
            alive = int(np.count_nonzero(g.cells))
            return mu, per, alive, int(_outcome(np.array([mu]), np.array([per]), np.array([alive]))[0])
        if t >= cap:
            return -1, -1, int(np.count_nonzero(g.cells)), UNRESOLVED
        seen[key] = t
        g = automaton.step(g, check=False)
        t += 1
