"""Versioned and legacy-compatible GraphMatch checkpoint loading."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch

from .config import ModelConfig, model_config_for_preset, normalize_preset
from .model import GraphMatchDMPNN
from .io import file_sha256


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class LoadedModel:
    model: GraphMatchDMPNN
    checkpoint_path: Path
    preset: str
    seed: int
    threshold: float | None
    metadata: dict

    @cached_property
    def checkpoint_sha256(self):
        return file_sha256(self.checkpoint_path)


def resolve_device(value):
    if str(value).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable (torch={torch.__version__}, build={torch.version.cuda})")
    return device


def build_model(config: ModelConfig):
    return GraphMatchDMPNN(hidden_dim=config.hidden_dim, depth=config.depth,
                           dropout=config.dropout, head_hidden_dim=config.head_hidden_dim,
                           residual_attention=config.residual_attention)


def _legacy_config(payload):
    run = payload.get("run_config", {})
    preset = normalize_preset(payload.get("model_name", "graphmatch_residual_rank"))
    config = model_config_for_preset(
        preset,
        hidden_dim=int(run.get("graph_hidden_dim", 128)),
        depth=int(run.get("graph_depth", 3)),
        dropout=float(run.get("graph_dropout", .10)),
        head_hidden_dim=int(run.get("graph_head_hidden_dim", 128)),
    )
    return preset, config, int(run.get("seed", 0)), None


def load_checkpoint(path, device="auto") -> LoadedModel:
    path = Path(path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if int(payload.get("schema_version", 0)) == SCHEMA_VERSION:
        preset = normalize_preset(payload["preset"])
        config = ModelConfig(**payload["model_config"])
        seed = int(payload["training_config"]["seed"])
        threshold = payload.get("threshold")
    else:
        preset, config, seed, threshold = _legacy_config(payload)
    model = build_model(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    target = resolve_device(device)
    model.to(target).eval()
    return LoadedModel(model=model, checkpoint_path=path, preset=preset, seed=seed,
                       threshold=None if threshold is None else float(threshold), metadata=payload)


def checkpoint_paths(path):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return [path]
    direct = path / "checkpoint.pt"
    if direct.is_file():
        return [direct]
    active = path / "active_seeds.json"
    if active.is_file():
        import json
        seeds = json.loads(active.read_text())
        paths = [path / f"seed_{seed}" / "checkpoint.pt" for seed in seeds]
    else:
        paths = sorted(path.glob("seed_*/checkpoint.pt")) or sorted(path.glob("*.pt"))
    missing = [candidate for candidate in paths if not candidate.is_file()]
    if not paths or missing:
        raise FileNotFoundError(f"No complete checkpoint ensemble under {path}")
    return paths


def load_models(path, device="auto"):
    models = [load_checkpoint(candidate, device) for candidate in checkpoint_paths(path)]
    if len({model.preset for model in models}) != 1:
        raise ValueError("All ensemble checkpoints must use the same preset")
    return models

