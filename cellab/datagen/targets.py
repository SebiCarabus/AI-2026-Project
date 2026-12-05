"""Registry of datasets that can be mined. Adding an automaton = adding one Target."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import engine, generators, symmetry


@dataclass(frozen=True)
class Target:
    name: str
    title: str
    shape: tuple
    cap: int
    unit: Callable
    ood_unit: Callable
    classify: Callable
    canon: Callable
    legend: dict
    ood_legend: dict
    grid_text: str
    rule_text: str
    symmetry_text: str
    y_fn: Callable
    label_text: str


TARGETS = {
    "life": Target(
        name="life", title="Game of Life 30x30", shape=(30, 30), cap=10000,
        unit=generators.life_unit, ood_unit=generators.life_ood_unit,
        classify=engine.classify_life, canon=symmetry.life_canon,
        legend={0: "uniform random on the whole grid (density 5-60%)", 1: "random sub-square 8x8..20x20, rest empty",
                2: "known structures (1-4, random rotation/position), half of them with 1-10% noise",
                3: "perturbation: base state with 1-3 cells flipped"},
        ood_legend={4: "uniform random, density 1-5% or 60-80% (outside training range)",
                    5: "random sub-square 22x22..30x30 (larger than in training)"},
        grid_text="toroidal (edges wrap around), 30x30, built with domain.Periodic()",
        rule_text="Conway's Life, B3/S23 (domain.presets.game_of_life)",
        symmetry_text="rotations by 90 deg, reflections and torus translations (7200 images per state)",
        y_fn=lambda outcome, per: (outcome == engine.OSC).astype("uint8"),
        label_text="`y = 1` if the evolution ends in an oscillator (period >= 2); `y = 0` if it stops (extinct or still life)."),
    "rule110": Target(
        name="rule110", title="Rule 110 on a ring of 64 cells", shape=(64,), cap=50000,
        unit=generators.ring_unit, ood_unit=generators.ring_ood_unit,
        classify=engine.classify_ring110, canon=symmetry.ring_canon,
        legend={0: "uniform random on the whole ring (density 2-98%)", 1: "random segment of 4..32 cells, rest empty",
                2: "tiled motif (rule-110 ether or a random 2..8 cell motif), half of them noisy",
                3: "perturbation: base state with 1-3 cells flipped"},
        ood_legend={4: "long tiled motif, 9..24 cells (training motifs are 2..8 cells or the ether)",
                    5: "2-6 isolated live cells at random positions"},
        grid_text="ring of 64 cells (edges wrap around), built with domain.Periodic()",
        rule_text="Wolfram rule 110 (domain.presets.elementary(110))",
        symmetry_text="ring translations only (64 images per state); reflections are NOT used because rule 110 is not mirror-symmetric",
        y_fn=lambda outcome, per: (per > 128).astype("uint8"),
        label_text=("`y = 1` if the cycle is long (`lungime_ciclu` > 128); `y = 0` otherwise. **Why not period 1 vs >= 2:** on a 64-cell ring "
                    "rule 110 almost never stops (in a 3,480-state probe: 2% extinct, 0 still lives, everything else oscillates), so that label "
                    "would be >98% one class. The threshold 128 is the most common period and splits the data roughly 70/30 before "
                    "rebalancing; it is a provisional choice, and `outcome`, `tranzient` and `lungime_ciclu` allow any other cut."))
}
