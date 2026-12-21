"""Exercise the expanded benchmark without a Hub connection."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("huggingface_hub")
pytestmark = pytest.mark.skipif(not hasattr(hashlib, "file_digest"),
                              reason="The paper workflow requires Python 3.11")


def test_paper_overlay_and_test_ratio(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "reproducibility"))
    from artifacts import Artifacts, digest
    from methods.performance import frozen_frame

    fold = "PF00069/P28482"
    inherited = tmp_path / "paper/v1/example.tsv"
    inherited.parent.mkdir(parents=True)
    inherited.write_text("inherited")
    new = tmp_path / "paper/v2/scores.tsv"
    new.parent.mkdir(parents=True)
    new.write_text("updated")
    test = tmp_path / "evaluation/v2" / fold / "test_imbalanced_1to100.parquet"
    test.parent.mkdir(parents=True)
    pd.DataFrame({"uniprot_id": "P28482", "label": [1] + [0] * 100}).to_parquet(test)
    manifest = tmp_path / "evaluation/v2/manifest.json"
    metadata = {"path": test.relative_to(tmp_path).as_posix(), "sha256": digest(test)}
    manifest.write_text(json.dumps({"datasets": [{
        "family": "PF00069", "protein": "P28482",
        "files": {"imbalanced": metadata, "balanced": metadata},
    }]}))
    (new.parent / "manifest.json").write_text(json.dumps({
        "version": "paper-v2", "schema": 1, "evaluation_manifest_sha256": digest(manifest),
        "files": {"example.tsv": {"sha256": digest(inherited), "from_v1": True},
                  "scores.tsv": {"sha256": digest(new)}},
    }))
    artifacts = Artifacts.open(tmp_path, revision="fixture", offline=True)
    assert artifacts.file("example.tsv") == inherited
    assert artifacts.file("scores.tsv") == new
    assert len(frozen_frame(artifacts, "PF00069", "P28482", "imbalanced")) == 101
    with pytest.raises(ValueError, match="Expected 1:1 pairs"):
        frozen_frame(artifacts, "PF00069", "P28482", "balanced")
    manifest.write_text("{}")
    with pytest.raises(FileNotFoundError, match="checksum mismatch"):
        artifacts.evaluation("PF00069", "P28482", "imbalanced")


def test_case_top_percentage_counts_entire_tie(monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "reproducibility"))
    from methods.analyses import retrieval_ranks

    scores = pd.Series([0.6, 0.9, 0.1, 0.6, 0.5])
    assert retrieval_ranks(scores, 0.9) == (1, 1, 20.0)
    assert retrieval_ranks(scores, 0.6) == (2, 3, 60.0)
    assert retrieval_ranks(scores, 0.1) == (5, 5, 100.0)
    with pytest.raises(ValueError, match="illustrated score"):
        retrieval_ranks(scores, 0.7)
