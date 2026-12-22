"""Batched prediction for labeled or unlabeled molecular pairs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from .checkpoint import LoadedModel, load_models, resolve_device
from .chemistry import smiles_to_graph
from .data import GraphPairDataset
from .io import normalize_pairs
from .percentiles import resolve_reference


def prepare_graph_inputs(frame, skip_invalid=False, graph_store=None):
    graph_store = {} if graph_store is None else graph_store
    invalid = []
    values = sorted(set(frame.smiles_1) | set(frame.smiles_2))
    for smiles in values:
        if smiles in graph_store:
            continue
        try:
            graph_store[smiles] = smiles_to_graph(smiles)
        except ValueError:
            invalid.append(smiles)
    invalid_set = set(invalid)
    mask = frame.smiles_1.isin(invalid_set) | frame.smiles_2.isin(invalid_set)
    if mask.any() and not skip_invalid:
        identifiers = frame.loc[mask, "pair_id"].astype(str).head(10).tolist()
        raise ValueError(f"{int(mask.sum())} pairs contain invalid SMILES; pair IDs: {identifiers}")
    invalid_rows = frame.loc[mask].copy()
    if not invalid_rows.empty:
        invalid_rows["status"] = "invalid_smiles"
        invalid_rows["error"] = "one or both SMILES could not be parsed by RDKit"
    return frame.loc[~mask].reset_index(drop=True), invalid_rows.reset_index(drop=True), graph_store


def predict_pairs(frame: pd.DataFrame, models, *, device="auto", batch_size=128,
                  num_workers=0, amp=False, threshold=None, skip_invalid=False,
                  graph_store=None, scoring="raw", reference=None):
    """Return predictions, invalid rows and the effective raw decision threshold.

    Percentile scoring reports the fraction of negative controls scoring lower (0–1).
    Pass a reference path, a resolved reference, or
    leave it unset to use validation negatives from the local training run.
    """
    pairs = normalize_pairs(frame, labeled="label" in frame.columns)
    loaded = load_models(models, device) if not isinstance(models, (list, tuple)) else list(models)
    if not loaded or not isinstance(loaded[0], LoadedModel):
        raise TypeError("models must be a checkpoint path or LoadedModel sequence")
    if scoring not in {"raw", "percentile"}:
        raise ValueError("scoring must be raw or percentile")
    if scoring == "raw" and reference is not None:
        raise ValueError("--reference requires --scoring percentile")
    if scoring == "percentile":
        reference = resolve_reference(loaded, reference)
    pairs = pairs.drop(columns=["reference_percentile", "reference_top_pct", "raw_score",
                                "reference_n"], errors="ignore")
    target = resolve_device(device)
    valid, invalid, graph_store = prepare_graph_inputs(pairs, skip_invalid, graph_store)
    if valid.empty:
        empty = valid.assign(logit=np.nan, score=np.nan, score_std=np.nan)
        if reference is not None:
            reference.apply(empty)
        return empty, invalid, threshold
    loader = DataLoader(GraphPairDataset(valid, graph_store), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers,
                        pin_memory=target.type == "cuda")
    logits_by_model = np.empty((len(valid), len(loaded)), dtype=np.float32)
    with torch.inference_mode():
        for graph_a, graph_b, _, indices in loader:
            graph_a, graph_b = graph_a.to(target), graph_b.to(target)
            position = indices.numpy()
            for model_index, item in enumerate(loaded):
                with torch.amp.autocast(device_type=target.type,
                                        enabled=amp and target.type == "cuda"):
                    values = item.model(graph_a, graph_b)
                logits_by_model[position, model_index] = values.detach().float().cpu().numpy()
    probabilities = 1 / (1 + np.exp(-logits_by_model))
    output = valid.copy()
    for index, item in enumerate(loaded):
        suffix = item.seed if sum(model.seed == item.seed for model in loaded) == 1 else index
        output[f"score_seed_{suffix}"] = probabilities[:, index]
    output["logit"] = logits_by_model.mean(axis=1)
    output["score"] = probabilities.mean(axis=1)
    output["score_std"] = probabilities.std(axis=1)
    if threshold is None:
        candidates = {item.threshold for item in loaded if item.threshold is not None}
        threshold = candidates.pop() if len(candidates) == 1 else None
    if threshold is not None:
        output["prediction"] = output.score.ge(float(threshold)).astype(int)
        output["decision_threshold"] = float(threshold)
    output["status"] = "ok"
    # Stored thresholds and ensemble dispersion always use the original sigmoid scale.
    if reference is not None:
        reference.apply(output)
    return output, invalid, threshold

