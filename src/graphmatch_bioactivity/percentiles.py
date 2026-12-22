"""Empirical rank against negatives scored by the same checkpoint or ensemble."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
import pandas as pd

from .evaluation_data import _copy_atomic, _hub_download
from .io import file_sha256
from .models import DEFAULT_REPO_ID, default_model_home

PREFIX = "percentiles/v1"
REVISION = "35add2c98e1cdb5defea5f040109f0d075c4bcd1"
MANIFEST_SHA256 = "0e83c661292273ef11ca03f1d925c5bb9ad97936e64266f892762ff205c79602"
VALIDATION_REFERENCE = "negative_reference.npz"


@dataclass(frozen=True)
class NegativeReference:
    scores: np.ndarray
    metadata: dict

    def __post_init__(self):
        values = self.scores
        if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
                or values[0] < 0 or values[-1] > 1 or np.any(values[1:] < values[:-1])):
            raise ValueError("Expected sorted, finite negative scores in [0, 1]")
        if self.metadata.get("schema") != 1 or self.metadata.get("n") != len(values):
            raise ValueError("Invalid reference metadata")

    def apply(self, predictions):
        """Count strictly lower controls. Ties remain in the upper tail."""
        raw = predictions["score"].to_numpy()
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite raw scores cannot be ranked")
        below = np.searchsorted(self.scores, raw, side="left")
        n = len(self.scores)
        predictions["raw_score"] = raw
        predictions["reference_percentile"] = 100.0 * below / n
        predictions["reference_top_pct"] = 100.0 * (n - below) / n
        predictions["reference_n"] = n
        predictions["score"] = predictions["reference_percentile"]
        return predictions

    def save(self, path):
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("A percentile reference must use the .npz extension")
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                np.savez_compressed(handle, scores=self.scores,
                                    metadata=json.dumps(self.metadata, sort_keys=True))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def make_reference(values, hashes, source, **details):
    scores = np.sort(np.asarray(values, dtype=np.float32))
    return NegativeReference(scores, dict(schema=1, source=source, checkpoint_sha256=hashes,
                                          n=len(scores), **details))


def _load(path, hashes):
    if Path(path).suffix != ".npz":
        raise ValueError("Expected a .npz file from build-reference")
    with np.load(path, allow_pickle=False) as data:
        if not {"metadata", "scores"}.issubset(data.files):
            raise ValueError("Reference must contain scores and metadata")
        metadata = json.loads(data["metadata"].item())
        if metadata.get("checkpoint_sha256") != hashes:
            raise ValueError("Reference does not match the selected checkpoint(s) and their order")
        return NegativeReference(data["scores"], metadata)


def _verified(home, name, expected, offline):
    target = home / PREFIX / name
    if not target.is_file() or file_sha256(target) != expected:
        if offline:
            raise FileNotFoundError(f"Missing or mismatched percentile reference: {target}. "
                                    "Run once online or supply --reference.")
        source = _hub_download(DEFAULT_REPO_ID, f"{PREFIX}/{name}", REVISION)
        if file_sha256(source) != expected:
            raise ValueError(f"Checksum mismatch for percentile data: {name}")
        _copy_atomic(source, target)
    return target


def _pretrained(identifier, model_home, offline, hashes):
    home = Path(model_home or default_model_home()).expanduser().resolve()
    manifest = _verified(home, "manifest.json", MANIFEST_SHA256, offline)
    entries = json.loads(manifest.read_text())["references"]
    if identifier not in entries:
        raise ValueError(f"No published reference for {identifier}. Supply a suitable --reference.")
    name = identifier + ".npz"
    path = _verified(home, name, entries[identifier]["sha256"], offline)
    return _load(path, hashes)


def _validation_reference(loaded, hashes):
    """Align common negatives by pair identity and structures before averaging scores."""
    if len(loaded) == 1:
        path = loaded[0].checkpoint_path.with_name(VALIDATION_REFERENCE)
        if path.is_file():
            manifest = path.with_name("run_manifest.json")
            if manifest.is_file():
                expected = json.loads(manifest.read_text())["artifacts"].get(path.name)
                if expected and expected != file_sha256(path):
                    raise ValueError("Negative reference does not match the training manifest")
            return _load(path, hashes)
    columns = ["pair_id", "smiles_1", "smiles_2"]
    members = []
    for item, digest in zip(loaded, hashes):
        directory = item.checkpoint_path.parent
        manifest = directory / "run_manifest.json"
        path = directory / "validation_predictions.parquet"
        if not manifest.is_file() or not path.is_file():
            raise ValueError("No matching negative validation data. Use build-reference and --reference.")
        files = json.loads(manifest.read_text())["artifacts"]
        if files.get(item.checkpoint_path.name) != digest or files.get(path.name) != file_sha256(path):
            raise ValueError("Checkpoint or validation predictions do not match the training manifest")
        frame = pd.read_parquet(path, columns=columns + ["label", "score"])
        negative = frame.loc[frame.label.eq(0)].set_index(columns)
        if not negative.index.is_unique:
            raise ValueError("Duplicate validation pair keys")
        members.append(negative.score)
    common = pd.concat(members, axis=1, join="inner")
    if common.empty:
        raise ValueError("No common validation negatives. Use build-reference and --reference.")
    return make_reference(common.to_numpy(dtype=np.float32).mean(axis=1), hashes,
                          "validation" if len(members) == 1 else "common_validation")


def resolve_reference(loaded, reference=None, *, identifier=None, model_home=None, offline=False):
    """Resolve a custom, published or validation reference once for a loaded model list."""
    hashes = [item.checkpoint_sha256 for item in loaded]
    if isinstance(reference, NegativeReference):
        if reference.metadata.get("checkpoint_sha256") != hashes:
            raise ValueError("Reference does not match the selected checkpoint(s) and their order")
        return reference
    if reference is not None:
        result = _load(reference, hashes)
    elif identifier is not None and not Path(identifier).exists():
        result = _pretrained(identifier, model_home, offline, hashes)
    else:
        result = _validation_reference(loaded, hashes)
    if len(result.scores) < 1000:
        warnings.warn(f"Only {len(result.scores)} negative reference pairs. Percentile resolution "
                      f"is {100 / len(result.scores):.4g} percentage points or coarser with ties.",
                      UserWarning, stacklevel=2)
    return result
