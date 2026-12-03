"""Versioned GraphMatch configurations and validated experiment presets."""
from __future__ import annotations

from dataclasses import asdict, dataclass


PRESETS = {
    "graphmatch-bce": {"residual_attention": False, "loss": "bce"},
    "graphmatch-robust": {"residual_attention": False, "loss": "asymmetric-robust"},
    "graphmatch-residual-bce": {"residual_attention": True, "loss": "bce"},
    "graphmatch-residual-rank": {"residual_attention": True, "loss": "bce-ranking"},
}
LEGACY_PRESETS = {name.replace("-", "_"): name for name in PRESETS}


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 128
    depth: int = 3
    dropout: float = 0.10
    head_hidden_dim: int = 128
    residual_attention: bool = True

    def __post_init__(self):
        if self.hidden_dim < 1 or self.depth < 1 or self.head_hidden_dim < 1:
            raise ValueError("Model dimensions and depth must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainingConfig:
    preset: str = "graphmatch-residual-rank"
    seed: int = 10
    device: str = "auto"
    epochs: int = 20
    patience: int = 5
    min_delta: float = 1e-4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    num_workers: int = 0
    amp: bool = False
    early_metric: str = "macro_pr_auc"
    sampling: str = "protein-class-balanced"
    gce_q: float = 0.7
    ranking_weight: float = 0.25
    ranking_margin: float = 0.20

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown preset {self.preset!r}; choose from {sorted(PRESETS)}")
        if min(self.epochs, self.patience, self.batch_size) < 1:
            raise ValueError("epochs, patience and batch_size must be positive")
        if self.sampling not in {"protein-class-balanced", "class-balanced", "as-provided"}:
            raise ValueError("Unknown sampling policy")
        if not 0 < self.gce_q <= 1 or min(self.ranking_weight, self.ranking_margin) < 0:
            raise ValueError("Invalid loss hyperparameters")

    def to_dict(self):
        return asdict(self)


def model_config_for_preset(preset: str, **overrides) -> ModelConfig:
    normalized = LEGACY_PRESETS.get(preset, preset)
    if normalized not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}")
    return ModelConfig(residual_attention=PRESETS[normalized]["residual_attention"], **overrides)


def normalize_preset(value: str) -> str:
    normalized = LEGACY_PRESETS.get(str(value), str(value))
    if normalized not in PRESETS:
        raise ValueError(f"Unknown GraphMatch preset: {value}")
    return normalized

