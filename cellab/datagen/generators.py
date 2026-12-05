"""Initial-state generators. A *unit* is one seed -> one base state, plus (rarely) a family
of 1-3 perturbed copies (1-3 flipped cells each). Everything is reproducible from the seed alone."""
from __future__ import annotations

import numpy as np

H = W = 30
RING = 64
BASE_P = [0.588, 0.235, 0.177]   # uniform / sub-square(segment) / structures  ~ 50:20:15 of rows
FAMILY_P = 0.09                  # => perturbed rows are ~15% of all rows


def _pat(s):
    return np.array([[c == "#" for c in r] for r in s.split("/")], dtype=np.uint8)


PATTERNS = {
    "block": _pat("##/##"), "beehive": _pat(".##./#..#/.##."), "loaf": _pat(".##./#..#/.#.#/..#."),
    "boat": _pat("##./#.#/.#."), "tub": _pat(".#./#.#/.#."), "blinker": _pat("###"),
    "toad": _pat(".###/###."), "beacon": _pat("##../##../..##/..##"),
    "pulsar": _pat("..###...###../............./#....#.#....#/#....#.#....#/#....#.#....#/..###...###../"
                   "............./..###...###../#....#.#....#/#....#.#....#/#....#.#....#/............./..###...###.."),
    "pentadecathlon": _pat("##########"), "glider": _pat(".#./..#/###"),
    "lwss": _pat(".####/#...#/....#/#..#."), "r_pentomino": _pat(".##/##./.#."),
    "diehard": _pat("......#./##....../.#...###"), "acorn": _pat(".#...../...#.../##..###"),
}
PATTERN_NAMES = sorted(PATTERNS)


def _place(g, p, r0, c0):
    g[np.ix_((r0 + np.arange(p.shape[0])) % g.shape[0], (c0 + np.arange(p.shape[1])) % g.shape[1])] |= p


def _d4(p, rng):
    p = np.rot90(p, int(rng.integers(4)))
    return p.T if rng.random() < 0.5 else p


# ----------------------------------------------------------------------------- Life 30x30
def life_base(rng, t):
    g = np.zeros((H, W), dtype=np.uint8)
    if t == 0:                                   # uniform over the whole grid
        g[:] = rng.random((H, W)) < rng.uniform(0.05, 0.60)
    elif t == 1:                                 # random sub-square
        s = int(rng.integers(8, 21))
        r0, c0 = (int(v) for v in rng.integers(0, H - s + 1, 2))
        g[r0:r0 + s, c0:c0 + s] = rng.random((s, s)) < rng.uniform(0.15, 0.75)
    else:                                        # known structures, alone or with noise
        for _ in range(int(rng.integers(1, 5))):
            p = _d4(PATTERNS[PATTERN_NAMES[int(rng.integers(len(PATTERN_NAMES)))]], rng)
            _place(g, p, int(rng.integers(H)), int(rng.integers(W)))
        if rng.random() < 0.5:
            g |= (rng.random((H, W)) < rng.uniform(0.01, 0.10)).astype(np.uint8)
    return g


def flip_cells(g, rng):
    g = g.copy()
    idx = rng.choice(g.size, int(rng.integers(1, 4)), replace=False)
    g.flat[idx] ^= 1
    return g


def _unit(base_fn, seed):
    rng = np.random.default_rng(seed)
    t = int(rng.choice(3, p=BASE_P))
    base = base_fn(rng, t)
    rows, tips, fam = [base], [t], False
    if rng.random() < FAMILY_P:
        fam = True
        for _ in range(int(rng.integers(1, 4))):
            rows.append(flip_cells(base, rng))
            tips.append(3)
    return np.stack(rows).astype(np.uint8), np.array(tips, dtype=np.int8), fam


def life_unit(seed):
    return _unit(life_base, seed)


def life_ood_unit(seed):
    rng = np.random.default_rng(seed)
    g = np.zeros((H, W), dtype=np.uint8)
    if rng.random() < 0.5:                       # densities outside the training range
        d = rng.uniform(0.01, 0.05) if rng.random() < 0.5 else rng.uniform(0.60, 0.80)
        g[:] = rng.random((H, W)) < d
        t = 4
    else:                                        # sub-squares larger than anything in training
        s = int(rng.integers(22, 31))
        r0, c0 = (int(v) for v in rng.integers(0, H - s + 1, 2))
        g[r0:r0 + s, c0:c0 + s] = rng.random((s, s)) < rng.uniform(0.15, 0.75)
        t = 5
    return g[None], np.array([t], dtype=np.int8), False


# ----------------------------------------------------------------------------- Rule 110, ring of 64
ETHER = np.array([int(c) for c in "11111000100110"], dtype=np.uint8)


def ring_base(rng, t):
    g = np.zeros(RING, dtype=np.uint8)
    if t == 0:
        g[:] = rng.random(RING) < rng.uniform(0.02, 0.98)
    elif t == 1:                                 # random segment, rest empty
        n = int(rng.integers(4, 33))
        pos = (int(rng.integers(RING)) + np.arange(n)) % RING
        g[pos] = rng.random(n) < rng.uniform(0.2, 0.8)
    else:                                        # tiled motif (rule-110 "ether" or a random motif), maybe noisy
        m = ETHER if rng.random() < 0.5 else (rng.random(int(rng.integers(2, 9))) < 0.5).astype(np.uint8)
        g[:] = np.resize(np.roll(m, int(rng.integers(len(m)))), RING)
        if rng.random() < 0.5:
            g ^= (rng.random(RING) < rng.uniform(0.005, 0.08)).astype(np.uint8)
    return g


def ring_unit(seed):
    return _unit(ring_base, seed)


def ring_ood_unit(seed):
    """Structures never seen in training: long tiled motifs (9..24 cells, no ether) and 2-6 isolated cells."""
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        m = (rng.random(int(rng.integers(9, 25))) < 0.5).astype(np.uint8)
        g = np.resize(np.roll(m, int(rng.integers(len(m)))), RING).astype(np.uint8)
        t = 4
    else:
        g = np.zeros(RING, dtype=np.uint8)
        g[rng.choice(RING, int(rng.integers(2, 7)), replace=False)] = 1
        t = 5
    return g[None], np.array([t], dtype=np.int8), False
