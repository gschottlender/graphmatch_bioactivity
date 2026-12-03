"""Versioned LOPO evaluation datasets stored beside pretrained models."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

from .models import DEFAULT_REPO_ID


DEFAULT_EVALUATION_VERSION = "v1"
DEFAULT_EVALUATION_PREFIX = f"evaluation/{DEFAULT_EVALUATION_VERSION}"


def default_evaluation_home():
    explicit = os.environ.get("GRAPHMATCH_BIOACTIVITY_DATA_HOME")
    if explicit:
        return Path(explicit).expanduser().resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "graphmatch-bioactivity" / "evaluation" / DEFAULT_EVALUATION_VERSION


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_atomic(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _hub_download(repo_id, filename, revision):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Install graphmatch-bioactivity[models] to download evaluation data"
        ) from exc
    return Path(hf_hub_download(
        repo_id=repo_id, filename=filename, revision=revision, repo_type="model"))


def download_evaluation_manifest(repo_id=DEFAULT_REPO_ID, revision="main",
                                 destination=None):
    destination = Path(destination or default_evaluation_home()).expanduser().resolve()
    source = _hub_download(repo_id, f"{DEFAULT_EVALUATION_PREFIX}/manifest.json", revision)
    target = destination / "manifest.json"
    _copy_atomic(source, target)
    return target


def find_evaluation_manifest(data_home=None):
    root = Path(data_home or default_evaluation_home()).expanduser().resolve()
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {manifest}")
    return manifest


def _load_manifest(data_home=None, *, repo_id=DEFAULT_REPO_ID, revision="main",
                   offline=False):
    try:
        path = find_evaluation_manifest(data_home)
    except FileNotFoundError:
        if offline:
            raise
        path = download_evaluation_manifest(repo_id, revision, data_home)
    return path, json.loads(path.read_text())


def _selected_records(payload, family=None, protein=None):
    if protein and not family:
        raise ValueError("--protein requires --family")
    records = payload.get("datasets", [])
    if family:
        records = [item for item in records if item.get("family") == family]
    if protein:
        records = [item for item in records if item.get("protein") == protein]
    if not records:
        target = "/".join(value for value in (family, protein) if value) or "all"
        raise ValueError(f"No evaluation datasets match {target}")
    return records


def _local_relative_path(remote_path):
    remote = Path(remote_path)
    prefix = Path(DEFAULT_EVALUATION_PREFIX)
    try:
        relative = remote.relative_to(prefix)
    except ValueError as exc:
        raise ValueError(f"Unsafe evaluation path outside {prefix}: {remote}") from exc
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe evaluation path outside {prefix}: {remote}")
    return relative


def download_evaluation_sets(*, family=None, protein=None, variant="both",
                             all_sets=False, repo_id=DEFAULT_REPO_ID,
                             revision="main", destination=None):
    if not all_sets and not family:
        raise ValueError("Choose --all or provide --family")
    if variant not in {"balanced", "imbalanced", "both"}:
        raise ValueError("variant must be balanced, imbalanced or both")
    root = Path(destination or default_evaluation_home()).expanduser().resolve()
    manifest_path = download_evaluation_manifest(repo_id, revision, root)
    payload = json.loads(manifest_path.read_text())
    records = _selected_records(payload, family, protein)
    variants = ("balanced", "imbalanced") if variant == "both" else (variant,)
    installed = []
    for record in records:
        for name in variants:
            metadata = record["files"][name]
            remote_path = metadata["path"]
            source = _hub_download(repo_id, remote_path, revision)
            target = root / _local_relative_path(remote_path)
            if _sha256(source) != metadata["sha256"]:
                raise ValueError(f"Downloaded evaluation checksum mismatch: {remote_path}")
            _copy_atomic(source, target)
            if _sha256(target) != metadata["sha256"]:
                raise ValueError(f"Installed evaluation checksum mismatch: {target}")
            installed.append(target)
    return manifest_path, installed


def list_evaluation_sets(data_home=None, *, repo_id=DEFAULT_REPO_ID,
                         revision="main", offline=False):
    manifest, payload = _load_manifest(
        data_home, repo_id=repo_id, revision=revision, offline=offline)
    root = manifest.parent
    output = []
    for record in payload.get("datasets", []):
        item = {key: value for key, value in record.items() if key != "files"}
        item["files"] = {}
        for variant, metadata in record.get("files", {}).items():
            local = root / _local_relative_path(metadata["path"])
            installed = local.is_file() and _sha256(local) == metadata["sha256"]
            item["files"][variant] = {
                **metadata, "installed": installed,
                "local_path": str(local) if installed else None,
            }
        output.append(item)
    return output


def resolve_evaluation_set(family, protein, variant="imbalanced", data_home=None,
                           *, repo_id=DEFAULT_REPO_ID, revision="main", offline=False):
    if variant not in {"balanced", "imbalanced"}:
        raise ValueError("variant must be balanced or imbalanced")
    manifest, payload = _load_manifest(
        data_home, repo_id=repo_id, revision=revision, offline=offline)
    record = _selected_records(payload, family, protein)
    if len(record) != 1:
        raise ValueError(f"Expected one evaluation fold for {family}/{protein}")
    metadata = record[0]["files"][variant]
    target = manifest.parent / _local_relative_path(metadata["path"])
    if not target.is_file():
        if offline:
            raise FileNotFoundError(target)
        _, installed = download_evaluation_sets(
            family=family, protein=protein, variant=variant,
            repo_id=repo_id, revision=revision, destination=manifest.parent)
        target = installed[0]
    if _sha256(target) != metadata["sha256"]:
        raise ValueError(f"Evaluation checksum mismatch: {target}")
    return target
