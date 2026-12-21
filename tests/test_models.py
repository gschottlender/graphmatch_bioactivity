from __future__ import annotations

import io
import json
import sys
import tarfile
from types import SimpleNamespace

import pytest

from graphmatch_bioactivity.evaluation_data import (
    list_evaluation_sets, resolve_evaluation_set)
from graphmatch_bioactivity.models import (
    DEFAULT_ARCHIVE, DEFAULT_REPO_ID, default_model_home, install_bundle, list_models,
    resolve_model,
)


def test_install_and_resolve_local_bundle(tmp_path):
    source = tmp_path / "source"
    checkpoint = source / "models" / "example" / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    import hashlib
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (source / "manifest.json").write_text(json.dumps({"models": [{
        "id": "example", "path": "models/example/checkpoint.pt", "sha256": digest
    }]}))
    archive = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        for path in source.rglob("*"):
            handle.add(path, arcname=path.relative_to(source))
    installed = tmp_path / "installed"
    install_bundle(archive, installed)
    assert resolve_model("example", installed, offline=True).read_bytes() == b"weights"
    assert list_models(installed)[0]["installed"]


def test_rejects_tar_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        info = tarfile.TarInfo("../escape")
        payload = b"bad"
        info.size = len(payload)
        handle.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="Unsafe path"):
        install_bundle(archive, tmp_path / "installed")


def test_checkout_download_is_reused_from_subdirectories(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    model_home = root / "models"
    model_home.mkdir(parents=True)
    (model_home / ".gitignore").touch()
    package = root / "src" / "graphmatch_bioactivity"
    package.mkdir(parents=True)
    (package / "models.py").touch()
    subdirectory = root / "experiments"
    subdirectory.mkdir()
    monkeypatch.delenv("GRAPHMATCH_BIOACTIVITY_HOME", raising=False)
    monkeypatch.chdir(subdirectory)
    assert default_model_home() == model_home

    archive = tmp_path / "bundle.tar.gz"
    files = {"bundle/checkpoint.pt": b"weights",
             "bundle/manifest.json": json.dumps({"models": [
                 {"id": "PF00069/example/graphmatch-residual-rank", "path": "checkpoint.pt"},
             ]}).encode()}
    with tarfile.open(archive, "w:gz") as handle:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            handle.addfile(info, io.BytesIO(data))
    downloads = []

    def download(**kwargs):
        downloads.append(kwargs)
        return archive

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    model_id = "PF00069/example/graphmatch-residual-rank"
    with pytest.raises(FileNotFoundError):
        resolve_model(model_id, offline=True)
    checkpoint = resolve_model(model_id)
    assert checkpoint == model_home / "bundle" / "checkpoint.pt"
    monkeypatch.chdir(root)
    assert resolve_model(model_id, offline=True) == checkpoint
    assert resolve_model(model_id) == checkpoint
    assert downloads == [{"repo_id": DEFAULT_REPO_ID, "filename": DEFAULT_ARCHIVE, "revision": "main"}]

    explicit = tmp_path / "explicit"
    monkeypatch.setenv("GRAPHMATCH_BIOACTIVITY_HOME", str(explicit))
    assert default_model_home() == explicit


def test_list_and_resolve_installed_evaluation_data(tmp_path):
    import hashlib
    data = tmp_path / "PF00069" / "P28482" / "test_imbalanced_1to100.parquet"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"frozen-evaluation")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    manifest = {"datasets": [{
        "id": "PF00069/P28482", "family": "PF00069", "protein": "P28482",
        "compatible_models": ["PF00069/P28482/graphmatch-residual-rank"],
        "files": {"imbalanced": {
            "path": "evaluation/v2/PF00069/P28482/test_imbalanced_1to100.parquet",
            "sha256": digest, "rows": 101, "positives": 1, "negatives": 100,
        }},
    }]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    records = list_evaluation_sets(tmp_path, offline=True)
    assert records[0]["files"]["imbalanced"]["installed"] is True
    assert resolve_evaluation_set(
        "PF00069", "P28482", "imbalanced", tmp_path, offline=True) == data


def test_evaluation_checksum_is_enforced(tmp_path):
    data = tmp_path / "PF00069" / "P28482" / "test_balanced.parquet"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"changed")
    manifest = {"datasets": [{
        "id": "PF00069/P28482", "family": "PF00069", "protein": "P28482",
        "files": {"balanced": {
            "path": "evaluation/v2/PF00069/P28482/test_balanced.parquet",
            "sha256": "0" * 64,
        }},
    }]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert list_evaluation_sets(tmp_path, offline=True)[0]["files"]["balanced"]["installed"] is False
    with pytest.raises(ValueError, match="checksum mismatch"):
        resolve_evaluation_set("PF00069", "P28482", "balanced", tmp_path, offline=True)


def test_rejects_evaluation_manifest_path_traversal(tmp_path):
    manifest = {"datasets": [{
        "id": "PF00069/P28482", "family": "PF00069", "protein": "P28482",
        "files": {"balanced": {
            "path": "evaluation/v2/../../outside.parquet", "sha256": "0" * 64,
        }},
    }]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsafe evaluation path"):
        list_evaluation_sets(tmp_path, offline=True)


def test_v2_evaluation_uses_common_cache_and_preserves_v1(tmp_path, monkeypatch):
    import hashlib
    from graphmatch_bioactivity import evaluation_data as data

    monkeypatch.setenv("GRAPHMATCH_BIOACTIVITY_HOME", str(tmp_path))
    monkeypatch.delenv("GRAPHMATCH_BIOACTIVITY_DATA_HOME", raising=False)
    legacy = tmp_path / "evaluation/v1/manifest.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("previous release")
    src = tmp_path / "download"
    src.write_bytes(b"1:100")
    remote = "evaluation/v2/PF00069/P28482/test_imbalanced_1to100.parquet"
    manifest = tmp_path / "remote.json"
    manifest.write_text(json.dumps({"datasets": [{
        "family": "PF00069", "protein": "P28482", "files": {"imbalanced": {
            "path": remote, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        }},
    }]}))
    files = {"evaluation/v2/manifest.json": manifest, remote: src}
    monkeypatch.setattr(data, "_hub_download", lambda repo, name, rev: files[name])
    assert resolve_evaluation_set("PF00069", "P28482") == tmp_path / remote
    assert legacy.read_text() == "previous release"
    assert resolve_evaluation_set("PF00069", "P28482", offline=True).read_bytes() == b"1:100"
