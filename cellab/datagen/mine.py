"""Mine a labelled dataset.

    python -m datagen.mine --target life --stage pilot --out C:\\datasets\\life_pilot

Pipeline: seeds -> generators -> exact classification -> canonical-form dedup (during mining)
-> rejection sampling to the requested class balance -> split by family group 80/10/10 -> .npz + README.md
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import numpy as np

from . import VERSION
from .engine import OUTCOME_NAMES, UNRESOLVED
from .readme import write_readme
from .targets import TARGETS

CHUNK = 512            # units per worker task
STAGES = {"pilot": 10_000, "full": 300_000}


def work(task):
    """Generate `count` units, classify and canonicalise every row. Pure function of its arguments."""
    name, master, start, count, cap, mode = task
    T = TARGETS[name]
    make = T.ood_unit if mode == "ood" else T.unit
    off = 5 * 10**8 if mode == "ood" else 0
    Xs, tips, seeds, starts, sizes = [], [], [], [], []
    pos = 0
    for u in range(start, start + count):
        s = master * 10**9 + off + u
        X, t, fam = make(s)
        Xs.append(X); tips.append(t); seeds.append(np.full(len(X), s, dtype=np.int64))
        starts.append(pos if fam else -1); sizes.append(len(X)); pos += len(X)
    X = np.concatenate(Xs)
    mu, per, alive, outc = T.classify(X, cap)
    keys = np.array([T.canon(x) for x in X], dtype=np.uint64)
    y = T.y_fn(outc, per)
    group = keys.copy()
    for st, k in zip(starts, sizes):
        if st >= 0:
            group[st:st + k] = keys[st]          # perturbed copies share the base state's group
    return dict(X=X, tip=np.concatenate(tips), seed=np.concatenate(seeds), mu=mu, per=per, alive=alive,
                outcome=outc, key=keys, group=group, y=y)


def collect(T, master, n, cap, mode, quotas, seen, pool, workers, log):
    """Run waves of tasks until `n` rows are accepted (per-class quotas if given). Deterministic."""
    rows = {k: [] for k in ("X", "tip", "seed", "mu", "per", "alive", "outcome", "group", "y")}
    cnt = Counter(); got = [0, 0]; unres = []
    unit = 0
    t0 = time.time()
    while sum(got) < n:
        wave = [(T.name, master, unit + i * CHUNK, CHUNK, cap, mode) for i in range(max(workers, 1) * 2)]
        unit += len(wave) * CHUNK
        for r in (pool.map(work, wave) if pool else map(work, wave)):
            cnt["generated"] += len(r["X"])
            for i in range(len(r["X"])):
                o = int(r["outcome"][i])
                if o == UNRESOLVED:
                    cnt["unresolved"] += 1
                    if len(unres) < 2000:
                        unres.append((r, i))
                    continue
                k = int(r["key"][i])
                if k in seen:
                    cnt["duplicates_removed"] += 1
                    continue
                y = int(r["y"][i])
                if quotas and got[y] >= quotas[y]:
                    cnt[f"rejected_class{y}_quota_full"] += 1
                    continue
                if not quotas and sum(got) >= n:
                    break
                seen.add(k); got[y] += 1
                for f in rows:
                    rows[f].append(r[f][i])
            if quotas and got[0] >= quotas[0] and got[1] >= quotas[1]:
                break
        log(f"[{mode}] accepted {sum(got)}/{n} (y0={got[0]}, y1={got[1]}) generated={cnt['generated']} "
            f"unresolved={cnt['unresolved']} dup={cnt['duplicates_removed']} {time.time() - t0:.0f}s")
        if cnt["generated"] > (200 * n + 10**6 if quotas else 50 * n + 10**5):
            if quotas:
                raise RuntimeError("quota unreachable: a class is far too rare for this generator mix")
            log(f"WARNING [{mode}]: ran out of new distinct states, stopping with {sum(got)}/{n} rows")
            break
    out = {k: np.array(v) for k, v in rows.items()}
    ux = np.array([r["X"][i] for r, i in unres]) if unres else np.zeros((0,) + T.shape, np.uint8)
    uo = {k: np.array([r[k][i] for r, i in unres]) for k in ("tip", "seed", "alive")} if unres else {}
    return out, cnt, (ux, uo)


def split_groups(group, seed, frac=(0.8, 0.1, 0.1)):
    """Assign whole groups to train/val/test so perturbation families never straddle splits."""
    uniq, inv, counts = np.unique(group, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    cum = np.cumsum(counts[order])
    total = cum[-1]
    part = np.where(cum <= frac[0] * total, 0, np.where(cum <= (frac[0] + frac[1]) * total, 1, 2))
    gsplit = np.empty(len(uniq), dtype=np.int8)
    gsplit[order] = part
    return gsplit[inv]


def pack(T, d):
    X = d["X"].astype(np.uint8)
    return dict(X=X, y=d["y"].astype(np.uint8), tranzient=d["mu"].astype(np.int32),
                lungime_ciclu=d["per"].astype(np.int32), celule_final=d["alive"].astype(np.int32),
                densitate=X.reshape(len(X), -1).mean(axis=1).astype(np.float32),
                tip_generare=d["tip"].astype(np.int8), seed=d["seed"].astype(np.int64),
                outcome=d["outcome"].astype(np.uint8), group_id=d["group"].astype(np.uint64))


def mine(target, out, n, seed, workers, cap, class0_frac, ood_n, log=print):
    T = TARGETS[target]
    cap = cap or T.cap
    os.makedirs(out, exist_ok=True)
    q0 = int(round(n * class0_frac))
    pool = mp.Pool(workers) if workers > 1 else None
    t0 = time.time()
    try:
        seen = set()
        data, cnt, (ux, uo) = collect(T, seed, n, cap, "main", (q0, n - q0), seen, pool, workers, log)
        ood = None
        if ood_n:
            ood, ocnt, _ = collect(T, seed, ood_n, cap, "ood", None, seen, pool, workers, log)
    finally:
        if pool:
            pool.close(); pool.join()
    sp = split_groups(data["group"], seed)
    rng = np.random.default_rng(seed + 1)
    stats = {"target": target, "version": VERSION, "master_seed": seed, "cap": cap, "n": int(len(data["X"])),
             "class0_frac_requested": class0_frac, "counts": dict(cnt), "minutes": round((time.time() - t0) / 60, 1),
             "splits": {}, "outcome_by_split": {}}
    for si, name in enumerate(("train", "val", "test")):
        sel = np.flatnonzero(sp == si)
        sel = sel[rng.permutation(len(sel))]
        arr = pack(T, {k: v[sel] for k, v in data.items()})
        np.savez_compressed(os.path.join(out, f"{name}.npz"), **arr)
        stats["splits"][name] = {"n": int(len(sel)), "y0": int((arr["y"] == 0).sum()), "y1": int((arr["y"] == 1).sum()),
                                 "tip_generare": {int(k): int(v) for k, v in Counter(arr["tip_generare"].tolist()).items()}}
        stats["outcome_by_split"][name] = {OUTCOME_NAMES[int(k)]: int(v) for k, v in Counter(arr["outcome"].tolist()).items()}
        stats["splits"][name]["transient_pctl_50_90_99_max"] = [int(v) for v in np.percentile(arr["tranzient"], [50, 90, 99]).tolist()] + [int(arr["tranzient"].max())]
        stats["splits"][name]["period_top"] = [[int(k), int(v)] for k, v in Counter(arr["lungime_ciclu"].tolist()).most_common(6)]
    if len(ux):
        np.savez_compressed(os.path.join(out, "unresolved.npz"), X=ux, **uo)
    if ood is not None:
        arr = pack(T, ood)
        np.savez_compressed(os.path.join(out, "ood.npz"), **arr)
        stats["ood"] = {"requested": ood_n, "n": int(len(arr["X"])), "y0": int((arr["y"] == 0).sum()), "y1": int((arr["y"] == 1).sum()),
                        "tip_generare": {int(k): int(v) for k, v in Counter(arr["tip_generare"].tolist()).items()}}
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    write_readme(T, stats, os.path.join(out, "README.md"))
    log(f"done in {stats['minutes']} min -> {out}")
    return stats


def main():
    ap = argparse.ArgumentParser(description="Mine a CelLab outcome dataset.")
    ap.add_argument("--target", choices=sorted(TARGETS), default="life")
    ap.add_argument("--stage", choices=sorted(STAGES), default="pilot", help="pilot=10k rows, full=300k rows")
    ap.add_argument("--n", type=int, help="override the number of rows")
    ap.add_argument("--out", required=True, help="output directory (put it outside OneDrive)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cap", type=int, help="max steps N (default: life 10000, rule110 50000)")
    ap.add_argument("--class0-frac", type=float, default=0.5, help="share of y=0 (period 1) rows, default 0.5")
    ap.add_argument("--ood-n", type=int, default=0, help="rows of the extra out-of-distribution test set")
    a = ap.parse_args()
    mine(a.target, a.out, a.n or STAGES[a.stage], a.seed, a.workers, a.cap, a.class0_frac, a.ood_n)


if __name__ == "__main__":
    main()
