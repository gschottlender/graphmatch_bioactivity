from __future__ import annotations

from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from graphmatch_bioactivity.checkpoint import SCHEMA_VERSION, build_model, load_models
from graphmatch_bioactivity.chemistry import smiles_to_graph
from graphmatch_bioactivity.config import ModelConfig, TrainingConfig
from graphmatch_bioactivity.data import audit_splits
from graphmatch_bioactivity.inference import predict_pairs
from graphmatch_bioactivity.interpretation import (
    _classify_fragment_groups, explain_pairs, select_stratified_fragment_matches)
from graphmatch_bioactivity.io import normalize_pairs
from graphmatch_bioactivity.losses import (AsymmetricRobustLoss,
    BCEWithPairwiseRankingLoss, build_loss)
from graphmatch_bioactivity.metrics import binary_metrics
from graphmatch_bioactivity.training import train_final_model, train_model


def pair_frame(prefix, protein, offset=0):
    smiles = [("CCO", "CCN"), ("CCO", "c1ccccc1"),
              ("CCCl", "CCBr"), ("CCCl", "C1CCCCC1")]
    rows = []
    for index, (left, right) in enumerate(smiles):
        number = offset + index
        rows.append({"pair_id": f"{prefix}{index}", "protein_id": protein,
                     "molecule_1_id": f"{prefix}L{number}",
                     "molecule_2_id": f"{prefix}R{number}",
                     "smiles_1": left, "smiles_2": right,
                     "label": int(index % 2 == 0)})
    return pd.DataFrame(rows)


def test_graphmatch_is_swap_invariant():
    torch.manual_seed(10)
    model = build_model(ModelConfig(hidden_dim=16, head_hidden_dim=16, dropout=0))
    model.eval()
    left = Batch.from_data_list([smiles_to_graph("CCOc1ccccc1")])
    right = Batch.from_data_list([smiles_to_graph("CCNc1ccccc1")])
    with torch.inference_mode():
        assert torch.allclose(model(left, right), model(right, left), atol=1e-6)


def test_losses_are_finite_and_ranking_separates_ties():
    logits = torch.zeros(4, requires_grad=True)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss = BCEWithPairwiseRankingLoss()(logits, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad[labels.bool()].mean() < logits.grad[~labels.bool()].mean()
    assert torch.isfinite(AsymmetricRobustLoss()(logits.detach(), labels))
    assert build_loss("graphmatch-bce").__class__.__name__ == "BCEWithLogitsLoss"


def test_aliases_and_leakage_audit():
    original = pair_frame("A", "P1").rename(columns={
        "protein_id": "uniprot_id", "smiles_1": "canonical_smiles_1",
        "smiles_2": "canonical_smiles_2"})
    normalized = normalize_pairs(original, labeled=True)
    assert {"protein_id", "smiles_1", "smiles_2"}.issubset(normalized)
    validation = pair_frame("B", "P2", 10)
    audit = audit_splits(normalized, validation)
    assert audit["train_vs_validation"]["protein_overlap"] == 0
    with pytest.raises(ValueError, match="overlapping proteins"):
        audit_splits(normalized, pair_frame("C", "P1", 20))


def test_checkpoint_prediction_and_invalid_policy(tmp_path):
    config = ModelConfig(hidden_dim=16, head_hidden_dim=16, dropout=0)
    model = build_model(config)
    checkpoint = {"schema_version": SCHEMA_VERSION, "preset": "graphmatch-residual-rank",
                  "state_dict": model.state_dict(), "model_config": asdict(config),
                  "training_config": {"seed": 10}, "threshold": 0.5}
    path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, path)
    frame = pd.DataFrame([
        {"pair_id": "ok", "smiles_1": "CCO", "smiles_2": "CCN"},
        {"pair_id": "bad", "smiles_1": "not-a-smiles", "smiles_2": "CCN"},
    ])
    predictions, invalid, threshold = predict_pairs(
        frame, path, device="cpu", skip_invalid=True)
    assert predictions.pair_id.tolist() == ["ok"]
    assert invalid.pair_id.tolist() == ["bad"]
    assert threshold == 0.5 and "prediction" in predictions


def test_train_predict_evaluate_and_explain(tmp_path):
    train, validation, test = pair_frame("TR", "P1"), pair_frame("VA", "P2", 10), pair_frame("TE", "P3", 20)
    output = tmp_path / "run"
    config = TrainingConfig(preset="graphmatch-residual-rank", device="cpu",
                            epochs=1, patience=1, batch_size=4, early_metric="macro_pr_auc")
    metrics = train_model(train, validation, output, test=test, config=config)
    assert metrics["best_epoch"] == 1
    assert (output / "checkpoint.pt").is_file()
    predictions, _, threshold = predict_pairs(test, output / "checkpoint.pt", device="cpu")
    assert len(predictions) == len(test) and threshold is not None
    with pytest.warns(UserWarning, match="Only 2 negative"):
        ranked, _, cutoff = predict_pairs(test, output, device="cpu", scoring="percentile")
    validation_scores = pd.read_parquet(output / "validation_predictions.parquet")
    negatives = validation_scores.loc[validation_scores.label.eq(0), "score"].to_numpy()
    with np.load(output / "negative_reference.npz") as ref:
        np.testing.assert_array_equal(ref["scores"], np.sort(negatives))
    np.testing.assert_array_equal(ranked.raw_score, predictions.score)
    np.testing.assert_array_equal(ranked.prediction, predictions.prediction)
    assert cutoff == threshold
    from graphmatch_bioactivity.cli import main
    ranked.to_parquet(tmp_path / "ranked.parquet")
    evaluation = tmp_path / "evaluation"
    assert main(["evaluate", "--predictions", str(tmp_path / "ranked.parquet"),
                 "--output", str(evaluation)]) == 0
    measured = binary_metrics(predictions.label, predictions.score, threshold)
    evaluated = json.loads((evaluation / "metrics.json").read_text())
    for key in ("pr_auc", "ef_2pct", "mcc", "brier"):
        assert evaluated[key] == measured[key]
    explanation = tmp_path / "explanation"
    pair_out, atoms, fragments, invalid = explain_pairs(
        test.head(1), output / "checkpoint.pt", explanation,
        device="cpu", radius=1, top_fragments=2, save_full_attention=True)
    assert len(pair_out) == 1 and len(atoms) > 0 and len(fragments) > 0 and invalid.empty
    assert {"smiles_1", "smiles_2", "atoms_a_json", "atoms_b_json"}.issubset(fragments)
    assert (explanation / "fragments.sdf").is_file()
    assert (explanation / "four_group_fragments.parquet").is_file()
    assert (explanation / "positive_relevant_fragments.parquet").is_file()
    assert (explanation / "negative_relevant_fragments.parquet").is_file()
    assert (explanation / "fragment_group_summary.tsv").is_file()
    assert list((explanation / "attention").glob("*.npz"))


def test_stratified_fragment_selection_covers_high_and_low_attention():
    molecule_a = Chem.MolFromSmiles("CCCCCC")
    molecule_b = Chem.MolFromSmiles("CCCCCC")
    matrix = np.arange(1, 37, dtype=float).reshape(6, 6)
    explanation = {
        "attention_ab": matrix[None, :, :],
        "attention_ba": matrix.T[None, :, :],
        "mutual_attention": matrix[None, :, :],
    }
    fragments = select_stratified_fragment_matches(
        molecule_a, molecule_b, explanation, radius=0, maximum_per_stratum=2)
    assert {item.attention_group for item in fragments} == {"high", "low"}
    assert sum(item.attention_group == "high" for item in fragments) == 2
    assert sum(item.attention_group == "low" for item in fragments) == 2


def test_four_attention_occlusion_groups_and_relevance_labels():
    frame = pd.DataFrame([
        {"pair_id": "P", "fragment_rank": 1, "attention_group": "high",
         "atoms_a_json": "[0]", "atoms_b_json": "[0]", "size_match_id": 1,
         "boundary_bonds_a": 1, "boundary_bonds_b": 1, "delta_both_logit_mean": 8.0},
        {"pair_id": "P", "fragment_rank": 2, "attention_group": "high",
         "atoms_a_json": "[1]", "atoms_b_json": "[1]", "size_match_id": 2,
         "boundary_bonds_a": 1, "boundary_bonds_b": 1, "delta_both_logit_mean": .01},
        {"pair_id": "P", "fragment_rank": 3, "attention_group": "low",
         "atoms_a_json": "[2]", "atoms_b_json": "[2]", "size_match_id": 1,
         "boundary_bonds_a": 1, "boundary_bonds_b": 1, "delta_both_logit_mean": 6.0},
        {"pair_id": "P", "fragment_rank": 4, "attention_group": "low",
         "atoms_a_json": "[3]", "atoms_b_json": "[3]", "size_match_id": 2,
         "boundary_bonds_a": 1, "boundary_bonds_b": 1, "delta_both_logit_mean": .02},
    ])
    classified, _ = _classify_fragment_groups(frame, .49, .51)
    assert set(classified["attention_occlusion_group"]) == {
        "high_attention_high_occlusion", "high_attention_low_occlusion",
        "low_attention_high_occlusion", "low_attention_low_occlusion"}
    assert "positive_relevant" in set(classified["relevance_label"])
    assert "negative_relevant" in set(classified["relevance_label"])


def test_reuse_and_signature_conflict(tmp_path):
    train, validation = pair_frame("TR", "P1"), pair_frame("VA", "P2", 10)
    config = TrainingConfig(device="cpu", epochs=1, patience=1, batch_size=4)
    output = tmp_path / "run"
    first = train_model(train, validation, output, config=config)
    second = train_model(train, validation, output, config=config)
    assert first == second
    changed = train.copy(); changed.loc[0, "label"] = 0
    with pytest.raises(FileExistsError):
        train_model(changed, validation, output, config=config)


def test_fixed_epoch_final_model_has_no_invented_threshold(tmp_path):
    config = TrainingConfig(device="cpu", epochs=1, patience=1, batch_size=4,
                            sampling="class-balanced")
    output = tmp_path / "final"
    metrics = train_final_model(pair_frame("F", "P1"), output, config=config,
                                collapse_score_std=0.0)
    assert metrics["threshold"] is None
    assert load_models(output / "checkpoint.pt", "cpu")[0].threshold is None
