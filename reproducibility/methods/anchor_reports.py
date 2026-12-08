"""Published analysis functions adapted from anchor_reports.py."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "familia",
    "uniprot",
    "anchor_id",
    "n_tp_partners",
    "joint_mean_pairwise_jaccard",
    "joint_cross_scaffold_mean_jaccard",
    "joint_consensus_support_fraction",
    "joint_selection_score_mean",
    "joint_null_mean",
    "joint_excess_over_null",
    "joint_empirical_p_upper",
}


def benjamini_hochberg(values) -> np.ndarray:
    """Return BH-adjusted p-values, preserving missing positions."""
    pvalues = np.asarray(values, dtype=float)
    result = np.full(len(pvalues), np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(pvalues))
    if not len(valid):
        return result
    clipped = np.clip(pvalues[valid], 0.0, 1.0)
    order = np.argsort(clipped, kind="mergesort")
    ranked = clipped[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty(len(ranked), dtype=float)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    result[valid] = restored
    return result


def prepare_anchor_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the consolidated table and add inferential/display flags."""
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Anchor consensus table lacks columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Anchor consensus table is empty")
    prepared = frame.drop_duplicates().copy()
    numeric = sorted(REQUIRED_COLUMNS - {"familia", "uniprot", "anchor_id"})
    for column in numeric:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    if prepared.duplicated(["familia", "uniprot", "anchor_id"]).any():
        raise ValueError(
            "Anchor consensus table contains conflicting duplicated family/protein/anchor rows"
        )
    prepared["joint_empirical_q_bh"] = benjamini_hochberg(
        prepared["joint_empirical_p_upper"]
    )
    prepared["fdr_significant"] = prepared["joint_empirical_q_bh"].le(0.05)
    prepared["robust_consensus"] = (
        prepared["fdr_significant"]
        & prepared["joint_excess_over_null"].gt(0)
        & prepared["joint_consensus_support_fraction"].ge(0.5)
        & prepared["joint_cross_scaffold_mean_jaccard"].ge(0.5)
    )
    return prepared.sort_values(
        ["familia", "uniprot", "anchor_id"], kind="mergesort"
    ).reset_index(drop=True)


def _summarize(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    records = []
    grouped = frame.groupby(keys, sort=True, dropna=False) if keys else [((), frame)]
    for identity, group in grouped:
        identity = identity if isinstance(identity, tuple) else (identity,)
        record = dict(zip(keys, identity))
        record.update(
            {
                "n_anchors": int(len(group)),
                "median_tp_partners": float(group["n_tp_partners"].median()),
                "median_joint_selection_score": float(group["joint_selection_score_mean"].median()),
                "median_pairwise_jaccard": float(group["joint_mean_pairwise_jaccard"].median()),
                "median_cross_scaffold_jaccard": float(group["joint_cross_scaffold_mean_jaccard"].median()),
                "median_excess_over_null": float(group["joint_excess_over_null"].median()),
                "fdr_significant_fraction": float(group["fdr_significant"].mean()),
                "robust_consensus_fraction": float(group["robust_consensus"].mean()),
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def summarize_anchor_report(frame: pd.DataFrame):
    proteins = _summarize(frame, ["familia", "uniprot"])
    families = _summarize(frame, ["familia"])
    global_summary = _summarize(frame, [])
    global_summary.insert(0, "n_proteins", frame[["familia", "uniprot"]].drop_duplicates().shape[0])
    global_summary.insert(0, "n_families", frame["familia"].nunique())
    return proteins, families, global_summary
