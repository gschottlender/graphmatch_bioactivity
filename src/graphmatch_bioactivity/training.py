"""Reusable GraphMatch training with protein-aware validation and provenance."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from .checkpoint import SCHEMA_VERSION, build_model, resolve_device
from .config import TrainingConfig, model_config_for_preset
from .data import (GraphPairDataset, audit_splits, balance_pairs, set_global_seed,
                   shared_graph_store)
from .io import file_sha256, normalize_pairs, write_json, write_table
from .losses import build_loss
from .metrics import choose_mcc_threshold, evaluate_frame
from . import __version__
from .percentiles import make_reference, VALIDATION_REFERENCE


def _frame_digest(frame):
    values = pd.util.hash_pandas_object(frame.sort_index(axis=1), index=True).values
    return hashlib.sha256(values.tobytes()).hexdigest()


def _loader(dataset, config, shuffle, pin_memory=False):
    generator = torch.Generator().manual_seed(config.seed)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle,
                      num_workers=config.num_workers, pin_memory=pin_memory,
                      persistent_workers=config.num_workers > 0, generator=generator)


def _epoch(model, loader, device, loss_function, optimizer=None, amp=False):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    records = []
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for graph_a, graph_b, labels, indices in loader:
            graph_a, graph_b, labels = graph_a.to(device), graph_b.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(graph_a, graph_b)
                loss = loss_function(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total += float(loss.item()) * len(labels)
            count += len(labels)
            records.append(pd.DataFrame({"row_index": indices.numpy(),
                                         "label": labels.detach().cpu().numpy().astype(int),
                                         "score": torch.sigmoid(logits).detach().float().cpu().numpy()}))
    predictions = pd.concat(records, ignore_index=True).sort_values("row_index") if records else pd.DataFrame()
    return total / max(1, count), predictions


def _prediction_frame(source, raw):
    result = source.iloc[raw.row_index.to_numpy(dtype=int)].copy().reset_index(drop=True)
    if not np.array_equal(result.label.to_numpy(dtype=int), raw.label.to_numpy(dtype=int)):
        raise RuntimeError("Prediction rows are misaligned")
    result["score"] = raw.score.to_numpy(dtype=np.float32)
    return result


def _metric_value(metrics, name):
    if name not in metrics:
        raise ValueError(f"Unknown early metric {name!r}; available: {sorted(metrics)}")
    return float(metrics[name])


def _artifacts_valid(output, manifest):
    artifacts = manifest.get("artifacts", {})
    return bool(artifacts) and all(
        (output / name).is_file() and file_sha256(output / name) == digest
        for name, digest in artifacts.items()
    )


def train_model(train: pd.DataFrame, validation: pd.DataFrame, output_dir,
                *, test: pd.DataFrame | None = None,
                config: TrainingConfig | None = None,
                allow_protein_overlap=False, allow_ligand_overlap=False,
                overwrite=False):
    """Train one GraphMatch model and write a self-contained versioned run."""
    config = config or TrainingConfig()
    train = normalize_pairs(train, labeled=True)
    validation = normalize_pairs(validation, labeled=True)
    test = normalize_pairs(test, labeled=True) if test is not None else None
    audit = audit_splits(train, validation, test, allow_protein_overlap, allow_ligand_overlap)
    signature_payload = {
        "train": _frame_digest(train), "validation": _frame_digest(validation),
        "test": _frame_digest(test) if test is not None else None,
        "config": asdict(config), "audit": audit,
    }
    run_signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    output = Path(output_dir).expanduser().resolve()
    manifest_path = output / "run_manifest.json"
    if manifest_path.is_file() and not overwrite:
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("status") == "complete"
                and manifest.get("signature") == run_signature
                and _artifacts_valid(output, manifest)):
            return json.loads((output / "metrics.json").read_text())
        raise FileExistsError(f"Run exists with different/incomplete inputs: {output}; use overwrite=True")

    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    set_global_seed(config.seed)
    device = resolve_device(config.device)
    model_config = model_config_for_preset(config.preset)
    model = build_model(model_config).to(device)
    loss_function = build_loss(config.preset, config.gce_q,
                               config.ranking_weight, config.ranking_margin).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    sampled_train = balance_pairs(train, config.sampling, config.seed)
    sampled_validation = balance_pairs(validation, config.sampling, config.seed + 1)
    store = shared_graph_store(sampled_train, sampled_validation, test)
    train_loader = _loader(GraphPairDataset(sampled_train, store), config, True, device.type == "cuda")
    validation_loader = _loader(GraphPairDataset(sampled_validation, store), config, False, device.type == "cuda")
    best_value, best_epoch, best_state, stale = -np.inf, 0, None, 0
    history = []
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        train_loss, _ = _epoch(model, train_loader, device, loss_function, optimizer, config.amp)
        validation_loss, raw = _epoch(model, validation_loader, device, loss_function, None, config.amp)
        predictions = _prediction_frame(sampled_validation, raw)
        threshold, _ = choose_mcc_threshold(predictions.label, predictions.score)
        validation_metrics, _ = evaluate_frame(predictions, threshold)
        value = _metric_value(validation_metrics, config.early_metric)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_loss": validation_loss,
                        "validation_threshold": threshold,
                        "early_metric": config.early_metric,
                        "early_metric_value": value,
                        "seconds": time.perf_counter() - epoch_started})
        print(f"[TRAIN] preset={config.preset} epoch={epoch} loss={train_loss:.5f} val_{config.early_metric}={value:.5f}", flush=True)
        if np.isfinite(value) and value > best_value + config.min_delta:
            best_value, best_epoch, stale = value, epoch, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("Training never produced a finite validation metric")
    model.load_state_dict(best_state)
    validation_loss, raw = _epoch(model, validation_loader, device, loss_function, None, config.amp)
    validation_predictions = _prediction_frame(sampled_validation, raw)
    threshold, _ = choose_mcc_threshold(validation_predictions.label, validation_predictions.score)
    validation_metrics, validation_by_protein = evaluate_frame(validation_predictions, threshold)
    metrics = {"preset": config.preset, "best_epoch": best_epoch,
               "best_early_metric_value": best_value, "threshold": threshold,
               "validation_loss": validation_loss, "validation": validation_metrics,
               "runtime_seconds": time.perf_counter() - started,
               "training_config": asdict(config), "model_config": asdict(model_config),
               "split_audit": audit}
    write_table(pd.DataFrame(history), output / "history.tsv")
    write_table(validation_predictions, output / "validation_predictions.parquet")
    write_table(validation_by_protein, output / "validation_metrics_by_protein.tsv")
    if test is not None:
        test_loader = _loader(GraphPairDataset(test, store), config, False, device.type == "cuda")
        test_loss, raw = _epoch(model, test_loader, device, loss_function, None, config.amp)
        test_predictions = _prediction_frame(test, raw)
        test_metrics, test_by_protein = evaluate_frame(test_predictions, threshold)
        metrics.update({"test_loss": test_loss, "test": test_metrics})
        write_table(test_predictions, output / "test_predictions.parquet")
        write_table(test_by_protein, output / "test_metrics_by_protein.tsv")
    checkpoint = {"schema_version": SCHEMA_VERSION, "package_version": __version__,
                  "preset": config.preset, "state_dict": best_state,
                  "model_config": asdict(model_config), "training_config": asdict(config),
                  "threshold": threshold, "split_audit": audit}
    checkpoint_path = output / "checkpoint.pt"
    temporary = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, checkpoint_path)
    write_json(metrics, output / "metrics.json")
    artifact_names = ["checkpoint.pt", "metrics.json", "history.tsv",
                      "validation_predictions.parquet", "validation_metrics_by_protein.tsv"]
    negatives = validation_predictions.loc[validation_predictions.label.eq(0), "score"]
    if not negatives.empty:
        reference = make_reference(negatives, [file_sha256(checkpoint_path)], "validation")
        reference.save(output / VALIDATION_REFERENCE)
        artifact_names.append(VALIDATION_REFERENCE)
    if test is not None:
        artifact_names += ["test_predictions.parquet", "test_metrics_by_protein.tsv"]
    write_json({"status": "complete", "signature": run_signature,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "preset": config.preset,
                "artifacts": {name: file_sha256(output / name) for name in artifact_names}},
               manifest_path)
    return metrics


def train_final_model(train: pd.DataFrame, output_dir, *, config: TrainingConfig,
                      overwrite=False, collapse_score_std=0.01):
    """Fit a deployment model for a fixed epoch count using every supplied row.

    Epoch selection must have been completed externally (for example from LOPO
    best epochs). No classification threshold is invented for this model.
    """
    train = normalize_pairs(train, labeled=True)
    signature_payload = {"train": _frame_digest(train), "config": asdict(config),
                         "mode": "fixed_epoch_final"}
    run_signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    output = Path(output_dir).expanduser().resolve()
    manifest_path = output / "run_manifest.json"
    if manifest_path.is_file() and not overwrite:
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("status") == "complete"
                and manifest.get("signature") == run_signature
                and _artifacts_valid(output, manifest)):
            return json.loads((output / "metrics.json").read_text())
        raise FileExistsError(f"Final run exists with different/incomplete inputs: {output}")
    output.mkdir(parents=True, exist_ok=True)
    set_global_seed(config.seed)
    device = resolve_device(config.device)
    model_config = model_config_for_preset(config.preset)
    model = build_model(model_config).to(device)
    loss_function = build_loss(config.preset, config.gce_q,
                               config.ranking_weight, config.ranking_margin).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    sampled = balance_pairs(train, config.sampling, config.seed)
    store = shared_graph_store(sampled)
    loader = _loader(GraphPairDataset(sampled, store), config, True, device.type == "cuda")
    evaluation_loader = _loader(GraphPairDataset(sampled, store), config, False, device.type == "cuda")
    history = []
    for epoch in range(1, config.epochs + 1):
        loss, _ = _epoch(model, loader, device, loss_function, optimizer, config.amp)
        history.append({"epoch": epoch, "train_loss": loss})
        print(f"[FINAL TRAIN] preset={config.preset} epoch={epoch} loss={loss:.5f}", flush=True)
    state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    train_loss, raw = _epoch(model, evaluation_loader, device, loss_function, None, config.amp)
    predictions = _prediction_frame(sampled, raw)
    score_std = float(predictions.score.std(ddof=0))
    if not np.isfinite(score_std) or score_std < collapse_score_std:
        raise RuntimeError(f"Final model collapsed: training score SD={score_std:.6f}")
    metrics = {"preset": config.preset, "mode": "fixed_epoch_final",
               "epochs": config.epochs, "train_loss": train_loss,
               "training_score_std": score_std, "threshold": None,
               "training_config": asdict(config), "model_config": asdict(model_config)}
    write_table(pd.DataFrame(history), output / "history.tsv")
    checkpoint = {"schema_version": SCHEMA_VERSION, "package_version": __version__,
                  "preset": config.preset, "state_dict": state,
                  "model_config": asdict(model_config), "training_config": asdict(config),
                  "threshold": None, "deployment_model": True}
    temporary = output / "checkpoint.pt.tmp"
    torch.save(checkpoint, temporary); os.replace(temporary, output / "checkpoint.pt")
    write_json(metrics, output / "metrics.json")
    artifact_names = ["checkpoint.pt", "metrics.json", "history.tsv"]
    write_json({"status": "complete", "signature": run_signature,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "preset": config.preset, "mode": "fixed_epoch_final",
                "artifacts": {name: file_sha256(output / name) for name in artifact_names}},
               manifest_path)
    return metrics
