"""Package the frozen SHAP replay outputs for the paper's artifact repository."""
import argparse
import json
from pathlib import Path
from shutil import copy2

from artifacts import digest, table, write_json
from methods.shap_analysis import KEYS, upstream_outputs


def export(replay, destination, descriptor_guide):
    source = replay / "family"
    auc, importance, mapping = upstream_outputs(source)
    counts = importance.groupby(KEYS).size().reset_index(name="features")
    expected_features = counts.representation.map({"absdiff": 217, "mean": 217, "both": 434})
    if (len(auc) != 348 or len(counts) != 348 or len(mapping) != 434
            or not counts.features.eq(expected_features).all() or auc.duplicated(KEYS).any()):
        raise ValueError("Expected the completed 348-evaluation replay with full SHAP feature coverage")

    provenance = {family: json.loads((source / family / "replay_manifest.json").read_text())
                  for family in sorted(auc.family.unique())}
    table(destination / "auroc.parquet", auc)
    table(destination / "importance.parquet", importance.sort_values([*KEYS, "feature"]))
    table(destination / "descriptor_map.tsv", mapping.sort_values("feature"))
    copy2(descriptor_guide, destination / "descriptor_groups.md")
    write_json(destination / "provenance.json", provenance)
    write_json(destination / "manifest.json", {
        "schema": 1,
        "version": "shap-analysis-v1",
        "evaluations": len(auc),
        "feature_attributions": len(importance),
        "files": {name: {"sha256": digest(destination / name)} for name in
                  ("auroc.parquet", "importance.parquet", "descriptor_map.tsv",
                   "descriptor_groups.md", "provenance.json")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--descriptor-guide", type=Path, required=True)
    args = parser.parse_args()
    export(args.replay, args.output, args.descriptor_guide)
