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


def test_percentile_ties_and_reference_validation(checkpoints):
    from graphmatch_bioactivity.percentiles import make_reference, resolve_reference
    loaded = load_models(checkpoints / "P14416.pt", "cpu")
    ref = make_reference([1, .5, .5, .4], [loaded[0].checkpoint_sha256], "custom")
    frame = ref.apply(pd.DataFrame({"score": [0., .5, .7, 1.]}))
    assert frame.score.tolist() == [0, .25, .75, .75]
    assert frame.reference_percentile.tolist() == [0, 25, 75, 75]
    assert frame.reference_top_pct.tolist() == [100, 75, 25, 25]
    assert frame.raw_score.tolist() == [0., .5, .7, 1.]
    other = load_models(checkpoints / "P35372.pt", "cpu")
    with pytest.raises(ValueError, match="does not match"):
        resolve_reference(other, ref)
    with pytest.raises(ValueError, match="build-reference"):
        resolve_reference(loaded)
    with pytest.raises(ValueError, match="finite"):
        make_reference([np.nan], [], "custom")


def test_custom_percentile_both_commands(checkpoints):
    from graphmatch_bioactivity.cli import main
    data = checkpoints / "pairs.tsv"
    data.write_text("pair_id\tsmiles_1\tsmiles_2\n1\tCCO\tCCN\n2\tCCC\tCCF\n3\tCCC\tCNC\n")
    neg = checkpoints / "controls.tsv"
    pd.read_table(data).assign(label=[0, 1, 0]).to_csv(neg, sep="\t", index=False)
    model = ["--model", str(checkpoints / "P14416.pt"), "--device", "cpu"]
    ref = checkpoints / "ref.npz"
    assert main(["build-reference", *model, "--input", str(neg), "--output", str(ref)]) == 0
    with np.load(ref) as bundle:
        assert len(bundle["scores"]) == 2
    for cmd, source in [("predict", data), ("predict-smi", EXAMPLES / "compounds.smi")]:
        args = [cmd, *model, "--input", str(source), "--batch-size", "1"]
        raw, ranked = checkpoints / "raw.parquet", checkpoints / "ranked.parquet"
        assert main([*args, "--output", str(raw)]) == 0
        with pytest.warns(UserWarning, match="Only 2 negative") as warnings:
            assert main([*args, "--output", str(ranked), "--scoring", "percentile",
                         "--reference", str(ref)]) == 0
        assert len(warnings) == 1
        original, new = pd.read_parquet(raw), pd.read_parquet(ranked)
        assert "raw_score" not in original
        assert new.raw_score.equals(original.score)
        assert new.score.between(0, 1).all()
        np.testing.assert_allclose(100 * new.score, new.reference_percentile)
        np.testing.assert_allclose(new.reference_percentile + new.reference_top_pct, 100)
        assert new.sort_values("raw_score").score.is_monotonic_increasing
        assert new.prediction.equals(original.prediction)
        assert new.reference_n.eq(2).all()
        assert json.loads(Path(str(ranked) + ".run.json").read_text())["reference"]["source"] == "custom"


def test_ensemble_reference_uses_same_negative_pairs(checkpoints):
    from graphmatch_bioactivity.percentiles import resolve_reference
    from graphmatch_bioactivity.io import file_sha256
    loaded = []
    for i, (checkpoint, scores) in enumerate([("P14416", [.2, .4, .8]), ("P35372", [.8, .4, .7])]):
        folder = checkpoints / f"seed_{i}"
        folder.mkdir()
        pt = folder / "checkpoint.pt"
        pt.write_bytes((checkpoints / (checkpoint + ".pt")).read_bytes())
        pred = folder / "validation_predictions.parquet"
        frame = pd.DataFrame(dict(pair_id=["a", "b", str(i)], smiles_1="CCC",
                                  smiles_2=["CCO", "CNO", "CCF"], label=0, score=scores))
        frame.iloc[::1 if i else -1].to_parquet(pred)
        (folder / "run_manifest.json").write_text(json.dumps(
            {"artifacts": {file.name: file_sha256(file) for file in (pt, pred)}}))
        loaded.extend(load_models(pt, "cpu"))
    with pytest.warns(UserWarning):
        ref = resolve_reference(loaded)
    np.testing.assert_allclose(ref.scores, [.4, .5])


def test_percentile_download_cache_and_integrity(checkpoints, monkeypatch):
    from graphmatch_bioactivity import percentiles as p
    from graphmatch_bioactivity.io import file_sha256
    loaded = load_models(checkpoints / "P14416.pt", "cpu")
    ident = "PF00001/P14416/graphmatch-bce"
    release = checkpoints / "upstream" / p.PREFIX
    data = release / (ident + ".npz")
    p.make_reference(np.linspace(0, 1, 1000), [loaded[0].checkpoint_sha256], "lopo").save(data)
    manifest = release / "manifest.json"
    manifest.write_text(json.dumps({"references": {ident: {"sha256": file_sha256(data)}}}))
    monkeypatch.setattr(p, "MANIFEST_SHA256", file_sha256(manifest))
    monkeypatch.setattr(p, "_hub_download", lambda repo, name, revision: checkpoints / "upstream" / name)
    args = dict(identifier=ident, model_home=checkpoints)
    with pytest.raises(FileNotFoundError):
        p.resolve_reference(loaded, offline=True, **args)
    p.resolve_reference(loaded, **args)
    assert p.resolve_reference(loaded, offline=True, **args).metadata["n"] == 1000
    (checkpoints / p.PREFIX / (ident + ".npz")).write_bytes(b"bad")
    with pytest.raises(FileNotFoundError):
        p.resolve_reference(loaded, offline=True, **args)
