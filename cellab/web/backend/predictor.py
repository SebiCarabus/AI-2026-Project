"""Neural-network cycle prediction for the presets that have a trained model.

Only the presets registered in ``PREDICTORS`` can be predicted. The weights
were trained in the ``RN/`` experiments (nn_life.py, nn_rule110.py) and are
shipped as torch checkpoints in ``nn_weights/``; ``predictor_models.py`` holds
the matching architectures.

Each model first simulates the world with its learned (and exhaustively
verified) copy of the automaton's rule for a burn-in period, then a small
classification head decides from the return distances whether the world
settles into a cycle. The two games label their classes differently
(Life: class 1 = oscillator; Rule 110: class 1 = period > 128), so the
registry normalises them into one ``enters_cycle`` flag.

PyTorch is imported lazily: the API keeps working without it, and prediction
reports a clear error instead (``PredictorUnavailableError`` -> HTTP 503).
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class PredictorUnavailableError(RuntimeError):
    """The prediction model or its weights cannot be used right now."""


@dataclass(frozen=True)
class CycleClass:
    index: int
    enters_cycle: bool
    description: str


@dataclass(frozen=True)
class CyclePredictorSpec:
    preset: str
    width: int
    height: int
    burn_in: int
    weights_file: str
    classes: tuple[CycleClass, CycleClass]

    @property
    def one_dimensional(self) -> bool:
        return self.height == 1

    def metadata(self) -> dict[str, Any]:
        return {
            "kind": "cycle",
            "world": {"width": self.width, "height": self.height},
            "burn_in": self.burn_in,
            "classes": [
                {"index": cycle_class.index, "enters_cycle": cycle_class.enters_cycle, "description": cycle_class.description}
                for cycle_class in self.classes
            ],
        }


PREDICTORS: dict[str, CyclePredictorSpec] = {
    "game_of_life": CyclePredictorSpec(
        preset="game_of_life",
        width=30,
        height=30,
        burn_in=3000,
        weights_file="life_cycle.pt",
        classes=(
            CycleClass(
                0,
                False,
                "The board settles into a stable still life, or keeps evolving without "
                "ever settling into a repeating cycle.",
            ),
            CycleClass(
                1,
                True,
                "The board settles into an oscillator: the world repeats itself in a cycle.",
            ),
        ),
    ),
    "rule110": CyclePredictorSpec(
        preset="rule110",
        width=64,
        height=1,
        burn_in=2200,
        weights_file="rule110_cycle.pt",
        classes=(
            CycleClass(
                0,
                True,
                "The line settles into a repeating cycle with period of at most 128 generations.",
            ),
            CycleClass(
                1,
                False,
                "The line never settles into a short cycle: its period is longer than 128 "
                "generations, so it keeps evolving unpredictably.",
            ),
        ),
    ),
}


def predictor_metadata() -> dict[str, dict[str, Any]]:
    """Preset id -> predictor metadata, for the presets endpoint."""
    return {spec.preset: spec.metadata() for spec in PREDICTORS.values()}


def _weights_dir() -> Path:
    configured = os.environ.get("CELLAB_PREDICTOR_WEIGHTS_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parent / "nn_weights"


_model_cache: dict[str, Any] = {}
_model_lock = threading.Lock()


def _load_model(spec: CyclePredictorSpec) -> Any:
    try:
        import torch

        from . import predictor_models
    except ImportError as exc:  # pragma: no cover - environment without torch
        raise PredictorUnavailableError(
            "PyTorch is not installed; cycle prediction needs it (pip install -r requirements.txt)"
        ) from exc

    weights_path = _weights_dir() / spec.weights_file
    if not weights_path.is_file():
        raise PredictorUnavailableError(f"cycle-prediction weights not found at {weights_path}")
    try:
        model = predictor_models.build_cycle_model(spec.preset)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except (OSError, ValueError, RuntimeError) as exc:
        raise PredictorUnavailableError(f"could not load cycle-prediction weights {weights_path}: {exc}") from exc
    if not model.rule_is_exact():
        raise PredictorUnavailableError(
            f"the {spec.preset} model does not reproduce its rule exactly; refusing to predict"
        )
    return model


def _get_model(spec: CyclePredictorSpec) -> Any:
    with _model_lock:
        model = _model_cache.get(spec.preset)
        if model is None:
            model = _load_model(spec)
            _model_cache[spec.preset] = model
        return model


def predict_cycle(preset: str, cells: np.ndarray, generation: int) -> dict[str, Any]:
    """Classify whether the world currently in `cells` settles into a cycle.

    `cells` is the full world state: a (height, width) array for Life or a
    (length,) array for Rule 110, with integer state IDs (0 = background).
    """
    import torch

    spec = PREDICTORS[preset]
    model = _get_model(spec)
    world = torch.as_tensor(np.array(cells), dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():
        logits = model(world)
        probabilities = torch.softmax(logits, dim=1)[0]
        class_index = int(logits[0].argmax())
    cycle_class = spec.classes[class_index]
    return {
        "preset": preset,
        "generation": int(generation),
        "class_index": class_index,
        "enters_cycle": cycle_class.enters_cycle,
        "confidence": round(float(probabilities[class_index]), 4),
        "probabilities": [round(float(value), 4) for value in probabilities],
        "description": cycle_class.description,
    }
