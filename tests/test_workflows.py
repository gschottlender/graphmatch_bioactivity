from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem

from graphmatch_bioactivity.checkpoint import SCHEMA_VERSION, build_model, load_models
from graphmatch_bioactivity.config import ModelConfig
from graphmatch_bioactivity.data import audit_splits
from graphmatch_bioactivity.fragment_ranking import explain_ranked_neighborhoods
from graphmatch_bioactivity.inference import predict_pairs
from graphmatch_bioactivity.interpretation import explain_pairs
from graphmatch_bioactivity.models import load_model_reference
from graphmatch_bioactivity.smi import pair_rows, predict_smi, prepare_smi_training, read_smi

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def checkpoints(tmp_path):
    rows = []
    for fold, seed in (("P14416", 10), ("P21554", 10), ("P35372", 20)):
        torch.manual_seed(seed)
        preset = "graphmatch-bce"
        config = ModelConfig(hidden_dim=16, head_hidden_dim=16, residual_attention=False)
        path = tmp_path / f"{fold}.pt"
        torch.save({"schema_version": SCHEMA_VERSION, "preset": preset,
                    "state_dict": build_model(config).state_dict(),
                    "model_config": asdict(config), "training_config": {"seed": seed},
                    "threshold": 0.5}, path)
        rows.append({"kind": "lopo", "family": "PF00001", "fold": fold, "preset": preset,
                     "id": f"PF00001/{fold}/{preset}", "path": path.name})
    (tmp_path / "manifest.json").write_text(json.dumps({"bundle_version": 1, "models": rows}))
    return tmp_path


def test_smi_pairs_deduplicate_and_use_strict_cutoff(tmp_path):
    p = tmp_path / "test.smi"
    p.write_text("# comment\nCCO ethanol\nOCC repeated\nCCN name with spaces\nc1ccccc1\n")
    ligands, audit = read_smi(p)
    assert [ligand.identifier for ligand in ligands] == ["ethanol", "name with spaces", "line_5"]
    assert audit.reason.tolist() == ["duplicate_structure"]
    rows = list(pair_rows(combinations(ligands, 2), None))
    assert len(rows) == 3
    assert not list(pair_rows([(ligands[0], ligands[1])], rows[0][-1]))


def test_smi_training_has_disjoint_balanced_partitions(tmp_path):
    train, validation = prepare_smi_training(EXAMPLES / "actives.smi", EXAMPLES / "controls.smi", tmp_path)
    audit = audit_splits(train, validation, allow_protein_overlap=True)
    assert audit["train_vs_validation"]["ligand_overlap"] == 0
    assert train.label.mean() == validation.label.mean() == .5
    assert train.tanimoto.lt(.40).all() and validation.tanimoto.lt(.40).all()
    with pytest.raises(ValueError, match="occur in both training classes"):
        prepare_smi_training(EXAMPLES / "actives.smi", EXAMPLES / "actives.smi", tmp_path)


def test_ensemble_smi_scoring_and_fragment_export(checkpoints):
    models, provenance = load_model_reference(
        "PF00001/ensemble/graphmatch-bce", checkpoints, offline=True, device="cpu")
    assert len(models) == 2 and all(item.threshold is None for item in models)
    assert "PF00001/P21554/graphmatch-bce" in provenance["excluded"]
    output = checkpoints / "scores.parquet"
    assert predict_smi(EXAMPLES / "compounds.smi", output, models, device="cpu", batch_size=1) == 6
    frame = pd.read_parquet(output)
    assert "prediction" not in frame and frame.pair_id.is_unique
    separate = [predict_pairs(frame, load_models(item.checkpoint_path, "cpu"), device="cpu")[0].score
                for item in models]
    np.testing.assert_allclose(frame.score, np.mean(separate, axis=0), atol=1e-6)
    explain_pairs(frame.iloc[:1], models, checkpoints / "attention", device="cpu", draw=True)
    for mode in ("occlusion", "combined"):
        output = checkpoints / mode
        fragments = explain_ranked_neighborhoods(frame.iloc[:1], models, output,
                                                  device="cpu", limit=2, rank_by=mode, draw=True)
        assert len(fragments) == 4
        assert np.isfinite(fragments.delta_logit).all()
        assert len([mol for mol in Chem.SDMolSupplier(str(output / "ranked_fragments.sdf"),
                                                      sanitize=False) if mol]) == 4
    for mode in ("attention", "occlusion", "combined"):
        svg, = (checkpoints / mode / "figures").glob("*.svg")
        root = ElementTree.parse(svg).getroot()
        assert root.get("viewBox") == "0 0 1000 400"
        background, = root.findall(".//{*}rect")
        assert root[0] is background
        assert background.get("fill") == "#FFFFFF"
        assert background.get("width") == background.get("height") == "100%"
        assert root.findall(".//{*}path")
