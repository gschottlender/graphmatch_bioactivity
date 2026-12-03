"""Local model registry and optional Hugging Face bundle installation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tarfile


DEFAULT_REPO_ID = "gschottlender/graphmatch-bioactivity-models"
DEFAULT_ARCHIVE = "graphmatch-bioactivity-models-v1.tar.gz"


def default_cache_home():
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "graphmatch-bioactivity"


def default_model_home():
    explicit = os.environ.get("GRAPHMATCH_BIOACTIVITY_HOME")
    if explicit:
        return Path(explicit).expanduser().resolve()
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for root in (start, *start.parents):
            if ((root / "models" / ".gitignore").is_file()
                    and (root / "src" / "graphmatch_bioactivity" / "models.py").is_file()):
                return root / "models"
    return default_cache_home()


def _safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            target = (destination / member.name).resolve()
            if destination != target and destination not in target.parents:
                raise ValueError(f"Unsafe path in model archive: {member.name}")
        handle.extractall(destination)


def install_bundle(archive, destination=None, expected_sha256=None):
    archive = Path(archive).expanduser().resolve()
    destination = Path(destination or default_model_home()).expanduser().resolve()
    if expected_sha256:
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Model archive SHA256 mismatch: {digest}")
    destination.mkdir(parents=True, exist_ok=True)
    _safe_extract(archive, destination)
    manifest = destination / "manifest.json"
    if not manifest.is_file():
        candidates = list(destination.glob("*/manifest.json"))
        if len(candidates) != 1:
            raise ValueError("Installed model bundle does not contain one manifest.json")
        manifest = candidates[0]
    return manifest


def download_bundle(repo_id=DEFAULT_REPO_ID, filename=DEFAULT_ARCHIVE,
                    revision="main", destination=None):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install graphmatch-bioactivity[models] to download weights") from exc
    archive = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    return install_bundle(archive, destination)


def find_manifest(model_home=None):
    root = Path(model_home or default_model_home()).expanduser().resolve()
    direct = root / "manifest.json"
    if direct.is_file():
        return direct
    candidates = list(root.glob("*/manifest.json")) if root.is_dir() else []
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Model registry manifest not found under {root}")


def list_models(model_home=None):
    path = find_manifest(model_home)
    payload = json.loads(path.read_text())
    records = payload.get("models", [])
    for record in records:
        record["installed"] = (path.parent / record["path"]).exists()
    excluded = _collapsed_folds(payload)
    groups = {}
    for record in records:
        if record.get("kind") == "lopo":
            family, fold, preset = (record[key] for key in ("family", "fold", "preset"))
            if (family, fold, preset) not in excluded and not record.get("collapsed", False):
                groups.setdefault((family, preset), []).append(record)
    ensembles = [{"id": f"{family}/ensemble/{preset}", "kind": "ensemble",
                  "family": family, "preset": preset,
                  "members": [member["id"] for member in members],
                  "installed": all(member["installed"] for member in members),
                  "threshold_calibrated": False}
                 for (family, preset), members in sorted(groups.items())]
    return records + ensembles


def resolve_model(identifier, model_home=None, *, offline=False):
    candidate = Path(identifier).expanduser()
    if candidate.exists():
        return candidate.resolve()
    try:
        manifest = find_manifest(model_home)
    except FileNotFoundError:
        if offline:
            raise
        manifest = download_bundle(destination=model_home)
    payload = json.loads(manifest.read_text())
    matches = [item for item in payload.get("models", []) if item.get("id") == identifier]
    if len(matches) != 1:
        available = [item.get("id") for item in payload.get("models", [])]
        raise ValueError(f"Unknown model identifier {identifier!r}; available: {available}")
    path = (manifest.parent / matches[0]["path"]).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    expected = matches[0].get("sha256")
    if expected and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    for checkpoint in matches[0].get("checkpoints", []):
        checkpoint_path = (manifest.parent / checkpoint["path"]).resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != checkpoint["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {checkpoint_path}")
    return path


# Derived from seed-10 training histories and validation-score dispersion.
# The v1 bundle already omits P11511 residual rank. It retains the original
# BCE folds for benchmark compatibility, including collapsed classifiers.
V1_COLLAPSED_FOLDS = {
    ("PF00001", "P21554", "graphmatch-bce"),
    ("PF00001", "P28223", "graphmatch-bce"),
    ("PF00001", "P29274", "graphmatch-bce"),
    ("PF00067", "P11511", "graphmatch-bce"),
    ("PF00067", "P11712", "graphmatch-bce"),
    ("PF00067", "P11511", "graphmatch-residual-rank"),
}


def _collapsed_folds(bundle):
    excluded = {(row["family"], row["fold"], row["preset"])
                for row in bundle.get("excluded", []) if row.get("reason") == "collapsed"}
    if str(bundle.get("bundle_version")) == "1":
        excluded.update(V1_COLLAPSED_FOLDS)
    return excluded


def load_model_reference(identifier, model_home=None, *, device="auto", offline=False):
    """Resolve a single run or a family ensemble with one vote per fold."""
    from dataclasses import replace

    from .checkpoint import load_models

    parts = str(identifier).split("/")
    if Path(identifier).exists() or len(parts) != 3 or parts[1] != "ensemble":
        path = resolve_model(identifier, model_home, offline=offline)
        return load_models(path, device), None
    family, _, preset = parts
    try:
        manifest = find_manifest(model_home)
    except FileNotFoundError:
        if offline:
            raise
        manifest = download_bundle(destination=model_home)
    bundle = json.loads(manifest.read_text())
    candidates = [row for row in bundle["models"] if row.get("kind") == "lopo"
                  and row.get("family") == family and row.get("preset") == preset]
    excluded = _collapsed_folds(bundle)
    members, models = [], []
    skipped = {f"{f}/{fold}/{p}" for f, fold, p in excluded if f == family and p == preset}
    if len({row["fold"] for row in candidates}) != len(candidates):
        raise ValueError(f"Duplicate LOPO fold in registry for {identifier}")
    for row in sorted(candidates, key=lambda item: item["id"]):
        if (family, row["fold"], preset) in excluded or row.get("collapsed", False):
            skipped.add(row["id"])
            continue
        path = resolve_model(row["id"], manifest.parent, offline=True)
        checkpoints = load_models(path, device)
        if len(checkpoints) != 1 or checkpoints[0].preset != preset:
            raise ValueError(f"Expected one compatible checkpoint for {row['id']}")
        models.append(replace(checkpoints[0], threshold=None))
        members.append({"id": row["id"], "seed": checkpoints[0].seed,
                        "checkpoints": row.get("checkpoints", [])})
    if not members:
        raise ValueError(f"No eligible fold checkpoints for {identifier}")
    return models, {"model": identifier, "members": members, "excluded": sorted(skipped),
                    "aggregation": "equal-weight mean of member sigmoid scores"}
