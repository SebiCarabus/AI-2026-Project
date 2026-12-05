"""Tests for cellab/datagen. Run from cellab/:  python -m pytest tests/datagen"""
import os

import numpy as np
import pytest

from datagen import engine, generators, symmetry
from datagen.mine import mine, split_groups
from datagen.targets import TARGETS
from domain import Grid
from domain.boundary import Periodic
from domain.presets import elementary, game_of_life


def _place(name, shape=(30, 30), at=(5, 5)):
    g = np.zeros((1,) + shape, dtype=np.uint8)
    p = generators.PATTERNS[name]
    g[0, at[0]:at[0] + p.shape[0], at[1]:at[1] + p.shape[1]] = p
    return g


# ---- fast engines agree with the repo's own domain engine -----------------------------------------
def test_life_step_matches_domain():
    rng = np.random.default_rng(0)
    X = (rng.random((40, 30, 30)) < rng.uniform(0.05, 0.6, (40, 1, 1))).astype(np.uint8)
    a, R = game_of_life(), engine.life_pack(X)
    refs = [Grid(x) for x in X]
    for _ in range(25):
        R = engine.life_step(R)
        refs = [a.step(g) for g in refs]
        assert np.array_equal(engine.life_unpack(R), np.stack([g.cells for g in refs]))


def test_rule110_step_matches_domain():
    rng = np.random.default_rng(1)
    X = (rng.random((40, 64)) < rng.uniform(0.05, 0.95, (40, 1))).astype(np.uint8)
    a, S = elementary(110, Periodic()), engine.ring_pack(X)
    refs = [Grid(x) for x in X]
    for _ in range(60):
        S = engine.ring110_step(S)
        refs = [a.step(g) for g in refs]
        assert np.array_equal(engine.ring_unpack(S), np.stack([g.cells for g in refs]))


@pytest.mark.parametrize("target,auto", [("life", game_of_life()), ("rule110", elementary(110, Periodic()))])
def test_classifier_matches_generic_oracle(target, auto):
    T = TARGETS[target]
    X = np.concatenate([T.unit(s)[0] for s in range(25)])
    mu, per, alive, out = T.classify(X, 3000)
    for i, x in enumerate(X):
        m, p, al, o = engine.classify_generic(auto, x, 3000)
        assert (mu[i], per[i], alive[i], out[i]) == (m, p, al, o)


# ---- known behaviour ---------------------------------------------------------------------------------
@pytest.mark.parametrize("name,period", [("block", 1), ("beehive", 1), ("blinker", 2), ("toad", 2), ("beacon", 2),
                                         ("pulsar", 3), ("pentadecathlon", 15), ("glider", 120)])
def test_known_structures(name, period):
    mu, per, alive, out = engine.classify_life(_place(name), 5000)
    assert per[0] == period
    assert out[0] == (engine.OSC if period > 1 else engine.STILL)


def test_empty_grid_is_extinct():
    mu, per, alive, out = engine.classify_life(np.zeros((1, 30, 30), np.uint8), 10)
    assert (mu[0], per[0], alive[0], out[0]) == (0, 1, 0, engine.EXTINCT)


def test_cap_gives_unresolved():
    mu, per, alive, out = engine.classify_life(_place("glider"), 50)
    assert out[0] == engine.UNRESOLVED and mu[0] == -1


# ---- symmetry / dedup ----------------------------------------------------------------------------------
def test_life_canon_invariant_and_label_preserving():
    rng = np.random.default_rng(2)
    a = game_of_life()
    for _ in range(5):
        x = (rng.random((30, 30)) < 0.3).astype(np.uint8)
        y = np.roll(np.rot90(x.T, int(rng.integers(4))), (int(rng.integers(30)), int(rng.integers(30))), axis=(0, 1))
        assert symmetry.life_canon(x) == symmetry.life_canon(y)
        assert engine.classify_life(np.stack([x, y]), 3000)[1].tolist()[0] == engine.classify_life(np.stack([x, y]), 3000)[1].tolist()[1]
        z = x.copy(); z[3, 4] ^= 1
        assert symmetry.life_canon(x) != symmetry.life_canon(z)


def test_ring_canon_translation_only():
    rng = np.random.default_rng(3)
    x = (rng.random(64) < 0.4).astype(np.uint8)
    assert symmetry.ring_canon(x) == symmetry.ring_canon(np.roll(x, 17))
    assert symmetry.ring_canon(x) != symmetry.ring_canon(x[::-1])   # mirror image is a different problem for rule 110


# ---- generators / pipeline -----------------------------------------------------------------------------
@pytest.mark.parametrize("target", ["life", "rule110"])
def test_units_deterministic_and_binary(target):
    T = TARGETS[target]
    for s in range(30):
        a, b = T.unit(s), T.unit(s)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert a[0].dtype == np.uint8 and a[0].max() <= 1 and a[0].shape[1:] == T.shape


def test_perturbations_flip_1_to_3_cells():
    found = 0
    for s in range(400):
        X, tips, fam = generators.life_unit(s)
        if fam:
            found += 1
            for row in X[1:]:
                assert 1 <= int((row != X[0]).sum()) <= 3
    assert found > 0


def test_split_keeps_groups_together():
    g = np.repeat(np.arange(200, dtype=np.uint64), 3)
    sp = split_groups(g, 0)
    for k in range(200):
        assert len(set(sp[g == k])) == 1
    assert abs((sp == 0).mean() - 0.8) < 0.1


@pytest.mark.parametrize("target", ["life", "rule110"])
def test_end_to_end(tmp_path, target):
    st = mine(target, str(tmp_path), 300, 5, 1, None, 0.5, 40, log=lambda *_: None)
    T = TARGETS[target]
    seen_groups, keys = {}, set()
    for name in ("train", "val", "test"):
        z = np.load(tmp_path / f"{name}.npz")
        n = len(z["X"])
        assert z["X"].shape == (n,) + T.shape and z["X"].dtype == np.uint8
        for f in ("y", "tranzient", "lungime_ciclu", "celule_final", "densitate", "tip_generare", "seed", "outcome", "group_id"):
            assert len(z[f]) == n
        assert (z["outcome"] != engine.UNRESOLVED).all()
        for x, gid in zip(z["X"], z["group_id"]):
            k = T.canon(x)
            assert k not in keys                       # no duplicates anywhere
            keys.add(k)
            assert seen_groups.setdefault(int(gid), name) == name   # a group lives in one split only
    assert abs(sum(v["y0"] for v in st["splits"].values()) - 150) <= 2
    assert os.path.exists(tmp_path / "README.md") and (tmp_path / "ood.npz").exists()
