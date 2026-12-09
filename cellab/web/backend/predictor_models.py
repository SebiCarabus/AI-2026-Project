"""PyTorch architectures for the cycle-prediction models.

These mirror the trained networks from the RN/ experiments (nn_life.py and
nn_rule110.py) so the checkpoint files load directly. Each model has:

- `rule`: a small convolutional network that has learned the exact local
  transition rule of its automaton (verified exhaustively at load time), and
- `head`: an MLP that reads how quickly the simulated world returns to its
  post-burn-in reference state and classifies whether it settles into a cycle.

Submodule names (`rule`, `head`, and their `.network` Sequential) must stay
exactly as they are: the checkpoints store parameters under those paths.

The class-1 logit means "enters a cycle" for the Game of Life model and
"period longer than 128" for the Rule 110 model; predictor.py normalises the
two into a common `enters_cycle` flag.

Importing this module requires PyTorch. The rest of the backend keeps working
without it (predictor.py imports this module lazily).
"""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn

LIFE_SIZE = 30
LIFE_BURN_IN = 3000
LIFE_FEATURE_STEPS = 8

RULE110_LENGTH = 64
RULE110_BURN_IN = 2200
RULE110_FEATURE_STEPS = 128


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels, computed separately for every cell.

    Works for any input rank: feature maps of 1D or 2D worlds.
    """

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        shape = (1, -1) + (1,) * (x.dim() - 2)
        return x * self.weight.view(shape) + self.bias.view(shape)


class CycleModel(nn.Module):
    """Shared pipeline: initial state (B, ...) -> logits (B, 2).

    The learned rule is simulated for `burn_in` steps, the reference state is
    compared with the following `feature_steps` states, and the log-scaled
    return distances feed the classification head.
    """

    burn_in: int
    feature_steps: int
    world_cells: int

    def __init__(self, rule: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.rule = rule
        self.head = head

    @torch.no_grad()
    def step(self, x: torch.Tensor) -> torch.Tensor:
        """One generation through the learned rule."""
        return self.rule(x).argmax(dim=1).float()

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.burn_in):
            x = self.step(x)
        reference = x
        distances = []
        for _ in range(self.feature_steps):
            x = self.step(x)
            distances.append((x != reference).flatten(1).sum(1).float())
        return torch.log1p(torch.stack(distances, dim=1)) / math.log1p(self.world_cells)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def rule_is_exact(self) -> bool:
        """True if the learned rule reproduces every local neighbourhood."""
        raise NotImplementedError


class _LifeRuleNet(nn.Module):
    """3x3 Moore neighbourhood on a torus -> per-cell next state (2 classes)."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, padding_mode="circular"),
            ChannelLayerNorm(16),
            nn.SiLU(),
            nn.Conv2d(16, 16, 1),
            ChannelLayerNorm(16),
            nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x[:, None])


class _LifeHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(LIFE_FEATURE_STEPS, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class LifeCycleModel(CycleModel):
    """Game of Life on a 30x30 torus -> 2 classes (class 1 = settles into an oscillator)."""

    burn_in = LIFE_BURN_IN
    feature_steps = LIFE_FEATURE_STEPS
    world_cells = LIFE_SIZE * LIFE_SIZE

    def __init__(self) -> None:
        super().__init__(rule=_LifeRuleNet(), head=_LifeHead())

    def rule_is_exact(self) -> bool:
        idx = torch.arange(512)
        patches = ((idx[:, None] >> torch.arange(9)) & 1).float().view(512, 3, 3)
        logits = self.rule(patches)[:, :, 1, 1]
        center = patches[:, 1, 1]
        neighbours = patches.sum(dim=(1, 2)) - center
        target = ((neighbours == 3) | ((center == 1) & (neighbours == 2))).long()
        return bool((logits.argmax(dim=1) == target).all())


class _Rule110RuleNet(nn.Module):
    """(left, centre, right) neighbourhood on a ring -> per-cell next state (2 classes)."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1, padding_mode="circular"),
            ChannelLayerNorm(16),
            nn.SiLU(),
            nn.Conv1d(16, 16, 1),
            ChannelLayerNorm(16),
            nn.SiLU(),
            nn.Conv1d(16, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x[:, None])


class _Rule110Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(RULE110_FEATURE_STEPS, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class Rule110CycleModel(CycleModel):
    """Rule 110 on a 64-cell ring -> 2 classes (class 1 = period longer than 128)."""

    burn_in = RULE110_BURN_IN
    feature_steps = RULE110_FEATURE_STEPS
    world_cells = RULE110_LENGTH

    def __init__(self) -> None:
        super().__init__(rule=_Rule110RuleNet(), head=_Rule110Head())

    def rule_is_exact(self) -> bool:
        idx = torch.arange(8)
        patches = torch.stack([(idx >> 2) & 1, (idx >> 1) & 1, idx & 1], dim=1).float()
        logits = self.rule(patches)[:, :, 1]
        target = ((110 >> idx) & 1).long()
        return bool((logits.argmax(dim=1) == target).all())


def build_cycle_model(preset: str) -> CycleModel:
    builders: dict[str, Callable[[], CycleModel]] = {
        "game_of_life": LifeCycleModel,
        "rule110": Rule110CycleModel,
    }
    try:
        builder = builders[preset]
    except KeyError as exc:
        raise ValueError(f"no cycle-prediction model architecture for preset {preset!r}") from exc
    model = builder()
    model.eval()
    return model
