# `datagen` - dataset mining

Mines labelled datasets (initial state -> what the evolution does) from CelLab automata for NN training.
Needs only numpy. Run everything from the `cellab/` directory.

```
python -m pytest tests/datagen                                   # sanity checks (compares against domain/)
python -m datagen.mine --target life --stage pilot --out C:\datasets\life_pilot
python -m datagen.report C:\datasets\life_pilot
python -m datagen.mine --target life --stage full  --out C:\datasets\life_full --ood-n 10000
python -m datagen.mine --target rule110 --stage pilot --out C:\datasets\rule110_pilot
```

Options: `--n` rows, `--seed`, `--workers`, `--cap` (max steps N), `--class0-frac` (default 0.5), `--ood-n`.
Output: `train/val/test.npz`, optional `ood.npz`, `unresolved.npz`, `stats.json` and a generated `README.md`
that documents the exact label definition, N, legend and class distribution for that dataset.
Same `--seed` => identical dataset, regardless of `--workers`.

Modules: `engine` (exact bit-parallel classifiers + generic oracle on `domain.Automaton`), `generators`,
`symmetry` (canonical forms for dedup), `targets` (registry: add an automaton here), `mine`, `readme`, `report`.
