"""Aggregate original held-out descriptor predictions and SHAP attributions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from artifacts import table
from .contact_statistics import holm

KEYS = ["family", "representation", "trained_protein", "test_protein"]
ESTATE_VSA = "EState (VSA only; EStateIndex in physicochemical)"
PHYSICOCHEMICAL = "Physicochemical"
FAMILIES = {"PF00001", "PF00067", "PF00069", "PF00089", "PF00104"}
MODES = {"absdiff", "mean", "both"}
FINE_PREFIX = {"PEOE_VSA": "PEOE-VSA", "BCUT2D": "BCUT2D", "SMR_VSA": "SMR-VSA",
               "SlogP_VSA": "SlogP-VSA"}
SCALAR_ESTATE = {"MaxEStateIndex", "MinEStateIndex", "MaxAbsEStateIndex", "MinAbsEStateIndex"}
GENERAL = {"MolWt", "HeavyAtomMolWt", "ExactMolWt", "HeavyAtomCount", "LabuteASA",
           "MolLogP", "MolMR", "SPS", "FractionCSP3", "TPSA", "qed",
           "BertzCT", "Ipc", "AvgIpc", "BalabanJ", "Phi"}
TESTED = [ESTATE_VSA, PHYSICOCHEMICAL, *FINE_PREFIX.values()]


def read(root, name, columns):
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen SHAP input: {path}")
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep="\t")
    if not set(columns).issubset(frame.columns) or frame.empty:
        raise ValueError(f"Invalid frozen SHAP input: {path}; expected {columns}")
    return frame


def descriptor_labels(feature):
    descriptor = feature.removeprefix("mean_").removeprefix("absdiff_").split("__")[0]
    if descriptor.startswith(("EState_VSA", "VSA_EState")):
        return "EState", ESTATE_VSA
    if descriptor in SCALAR_ESTATE:
        return "EState", PHYSICOCHEMICAL
    if descriptor in GENERAL:
        return "Other", PHYSICOCHEMICAL
    for prefix, name in FINE_PREFIX.items():
        if descriptor.startswith(prefix):
            return name, name
    return "Other", "Other"


def upstream_outputs(directory):
    # Accept either the upstream project root or its outputs/family directory.
    family_dir = directory / "outputs" / "family"
    if not family_dir.is_dir():
        family_dir = directory
    auc, frames = [], []
    for path in sorted(family_dir.glob("PF*/cross_protein/*/train_*/test_*/shap_importance.csv")):
        family, _, mode, train, test, _ = path.relative_to(family_dir).parts
        key = dict(zip(KEYS, (family, mode, train.removeprefix("train_"), test.removeprefix("test_"))))
        metrics = json.loads(path.with_name("metrics.json").read_text())
        auc.append(dict(key, n_pairs=metrics["n"], auroc=metrics["auroc"]))
        frames.append(pd.read_csv(path).assign(**key))
    if not frames:
        raise FileNotFoundError(f"No original cross-protein SHAP outputs under {family_dir}")
    importance = pd.concat(frames, ignore_index=True)
    mapping = pd.DataFrame([dict(feature=feature, group=labels[0], super_category=labels[1])
                            for feature in importance.feature.unique()
                            for labels in [descriptor_labels(feature)]])
    return pd.DataFrame(auc), importance, mapping


def tidy_outputs(inputs):
    importance = read(inputs, "importance.parquet", [*KEYS, "feature", "mean_abs_shap"])
    mapping = read(inputs, "descriptor_map.tsv", ["feature", "group", "super_category"])
    if not (inputs / "predictions.parquet").is_file():
        auc = read(inputs, "auroc.parquet", [*KEYS, "n_pairs", "auroc"])
        return auc, importance, mapping
    predictions = read(inputs, "predictions.parquet", [*KEYS, "pair_id", "label", "score"])
    if predictions.duplicated([*KEYS, "pair_id"]).any():
        raise ValueError("Duplicate held-out predictions for a descriptor run")
    auc = [dict(zip(KEYS, key), n_pairs=len(fit), auroc=roc_auc_score(fit.label, fit.score))
           for key, fit in predictions.groupby(KEYS, sort=True)]
    return pd.DataFrame(auc), importance, mapping


def summarize_attributions(importance, mapping):
    if (importance.duplicated([*KEYS, "feature"]).any() or
            (importance.mean_abs_shap < 0).any() or not np.isfinite(importance.mean_abs_shap).all()):
        raise ValueError("Invalid SHAP observations")
    groups = importance.merge(mapping, on="feature", how="left", validate="many_to_one")
    if groups[["group", "super_category"]].isna().any().any():
        raise ValueError("Descriptor groups are missing for one or more features")
    totals = groups.groupby(KEYS).mean_abs_shap.transform("sum")
    if (totals <= 0).any():
        raise ValueError("A SHAP run has no total absolute attribution")
    groups["percent"] = 100 * groups.mean_abs_shap / totals
    grouped = groups.groupby([*KEYS, "group"], as_index=False).percent.sum()
    shares = (grouped.loc[grouped.representation.eq("both")].groupby(["family", "group"], as_index=False)
              .percent.mean().rename(columns={"percent": "share_percent"}))
    super_groups = groups.groupby([*KEYS, "super_category"]).percent.sum().unstack(fill_value=0)
    tests = []
    for (family, mode), run in super_groups.groupby(level=["family", "representation"]):
        categories = [name for name in TESTED if name in run]
        dominant = run[categories].mean().idxmax()
        records = []
        for comparator in categories:
            if comparator == dominant:
                continue
            difference = run[dominant] - run[comparator]
            p_value = wilcoxon(difference, alternative="greater").pvalue if difference.ne(0).any() else 1.0
            records.append(dict(family=family, representation=mode, dominant=dominant,
                                comparator=comparator, median_gap_pp=difference.median(), p_value=p_value))
        p_values = holm([record["p_value"] for record in records])
        tests.extend(dict(record, p_holm_reported=p) for record, p in zip(records, p_values))
    validation = pd.DataFrame(tests)
    return shares, validation


def run(inputs, output):
    if inputs is None:
        raise FileNotFoundError("Missing original descriptor results. Pass --shap-inputs DIRECTORY (see README).")
    inputs = Path(inputs)
    if (inputs / "predictions.parquet").is_file() or (inputs / "auroc.parquet").is_file():
        auc, importance, mapping = tidy_outputs(inputs)
        source = ("held-out predictions and feature-level attributions"
                  if (inputs / "predictions.parquet").is_file()
                  else "frozen held-out AUROC and feature-level attributions")
    else:
        auc, importance, mapping = upstream_outputs(inputs)
        source = "original per-protein-pair AUROC and feature-level attributions"
    if set(auc.family) != FAMILIES or not auc.groupby("family").representation.agg(set).map(lambda x: x == MODES).all():
        raise ValueError("Original descriptor inputs must cover all five families and all three representations")
    pd.testing.assert_index_equal(
        pd.MultiIndex.from_frame(auc[KEYS]).sort_values(),
        pd.MultiIndex.from_frame(importance[KEYS].drop_duplicates()).sort_values(),
    )
    table(output / "auroc_by_protein_pair.tsv", auc.assign(source=source))
    table(output / "auroc_by_family.tsv", auc.groupby(["family", "representation"], as_index=False).auroc.mean())
    shares, all_contrasts = summarize_attributions(importance, mapping)
    validation = all_contrasts.loc[all_contrasts.dominant.eq(ESTATE_VSA)
                                  & all_contrasts.comparator.eq(PHYSICOCHEMICAL)]
    table(output / "descriptor_heatmap_shap_shares.tsv", shares)
    table(output / "super_category_contrasts.tsv", all_contrasts)
    table(output / "descriptor_heatmap_estate_validation.tsv", validation)
    return shares, validation
