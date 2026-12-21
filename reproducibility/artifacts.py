"""Resolve immutable paper inputs in the shared GraphMatch cache."""
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from graphmatch_bioactivity.evaluation_data import (
    DEFAULT_EVALUATION_PREFIX, _copy_atomic, resolve_evaluation_set,
)
from graphmatch_bioactivity.models import DEFAULT_REPO_ID, default_model_home

BASE_REVISION = "8af974b0a89be19f400fcb50ffc9fe6545b4971e"
PAPER_REVISION = "0f428dd92b8807916843e395ce2c5f271bde16a4"
PAPER_MANIFEST_SHA256 = "3c505eb6f58f20e21ef0b51e471b4875fa69eda370efb54aa937f79cfbab18f7"
PREFIX = "paper/v2"
SHAP_PREFIX = "shap_analysis/v1"
SHAP_REVISION = "184ea6afe0c2ffa8cadf226ff25e7a02183734c4"
SHAP_MANIFEST_SHA256 = "7fe5643f0db9a6e31bb954a39afeea4338e7e0eba26247e7cd7897070d40d346"
SHAP_INPUTS = ("auroc.parquet", "importance.parquet", "descriptor_map.tsv")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def table(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, sep="\t", index=False)
    tmp.replace(path)


@dataclass
class Artifacts:
    home: Path
    revision: str = PAPER_REVISION
    offline: bool = False

    @classmethod
    def open(cls, home=None, revision=PAPER_REVISION, offline=False):
        return cls(Path(home or default_model_home()).expanduser().resolve(), revision, offline)

    @property
    def root(self):
        return self.home / PREFIX

    @cached_property
    def _manifest(self):
        path = self.root / "manifest.json"
        default_revision = self.revision == PAPER_REVISION
        cache_valid = path.is_file() and (not default_revision or digest(path) == PAPER_MANIFEST_SHA256)
        if not cache_valid or (not self.offline and not default_revision):
            if self.offline:
                raise FileNotFoundError(f"Missing or mismatched paper manifest at {path}. Run download online.")
            source = hf_hub_download(DEFAULT_REPO_ID, f"{PREFIX}/manifest.json", revision=self.revision)
            if default_revision and digest(source) != PAPER_MANIFEST_SHA256:
                raise ValueError("Checksum mismatch for the paper manifest")
            _copy_atomic(source, path)
        data = json.loads(path.read_text())
        if data["schema"] != 1 or data["version"] != "paper-v2":
            raise ValueError(f"Unsupported paper manifest at {path}")
        return data

    def manifest(self):
        return self._manifest

    def file(self, name):
        entry = self._manifest["files"].get(name, {})
        prefix = "paper/v1" if entry.get("from_v1") else PREFIX
        return self._verified_file(prefix, self.revision, self._manifest, name)

    @cached_property
    def _shap_manifest(self):
        path = self.home / SHAP_PREFIX / "manifest.json"
        if not path.is_file() or digest(path) != SHAP_MANIFEST_SHA256:
            if self.offline:
                raise FileNotFoundError(f"Missing or mismatched SHAP manifest at {path}")
            source = hf_hub_download(DEFAULT_REPO_ID, f"{SHAP_PREFIX}/manifest.json", revision=SHAP_REVISION)
            if digest(source) != SHAP_MANIFEST_SHA256:
                raise ValueError("Checksum mismatch for the SHAP manifest")
            _copy_atomic(source, path)
        data = json.loads(path.read_text())
        if data["schema"] != 1 or data["version"] != "shap-analysis-v1":
            raise ValueError(f"Unsupported SHAP manifest at {path}")
        return data

    def shap_file(self, name):
        return self._verified_file(SHAP_PREFIX, SHAP_REVISION, self._shap_manifest, name)

    def shap_inputs(self):
        for name in (*SHAP_INPUTS, "descriptor_groups.md", "provenance.json"):
            self.shap_file(name)
        return self.home / SHAP_PREFIX

    def _verified_file(self, prefix, revision, manifest, name):
        if name not in manifest["files"]:
            raise FileNotFoundError(f"{name} is missing from the {prefix} manifest")
        target = self.home / prefix / name
        expected = manifest["files"][name]["sha256"]
        if target.is_file() and digest(target) == expected:
            return target
        if self.offline:
            raise FileNotFoundError(f"Missing file or checksum mismatch at {target}")
        source = hf_hub_download(DEFAULT_REPO_ID, f"{prefix}/{name}", revision=revision)
        if digest(source) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
        _copy_atomic(source, target)
        return target

    def evaluation(self, family, target, condition):
        # The paper manifest pins the exact evaluation manifest, even offline.
        manifest = {"files": {"manifest.json": {"sha256": self._manifest["evaluation_manifest_sha256"]}}}
        path = self._verified_file(DEFAULT_EVALUATION_PREFIX, self.revision, manifest, "manifest.json")
        return resolve_evaluation_set(
            family, target, condition, path.parent,
            repo_id=DEFAULT_REPO_ID, revision=self.revision, offline=self.offline,
        )
