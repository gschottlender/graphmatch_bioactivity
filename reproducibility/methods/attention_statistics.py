"""Original molecule-pair bootstrap for each protein."""
import hashlib
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def clustered_spearman_interval(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    cluster_column: str = "pair_id",
    replicates: int = 2000,
    seed: int = 10,
) -> dict[str, float | int]:
    """Spearman effect size with a molecular-pair cluster bootstrap interval."""

    if replicates < 0:
        raise ValueError("replicates cannot be negative")
    data = frame[[x_column, y_column, cluster_column]].copy()
    data[x_column] = pd.to_numeric(data[x_column], errors="coerce")
    data[y_column] = pd.to_numeric(data[y_column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    clusters = data[cluster_column].drop_duplicates().to_numpy()
    rho = (
        float(spearmanr(data[x_column], data[y_column]).statistic)
        if len(data) >= 3
        and data[x_column].nunique() >= 2
        and data[y_column].nunique() >= 2
        else math.nan
    )
    bootstrapped: list[float] = []
    if replicates and len(clusters) >= 2:
        grouped = {
            cluster: values[[x_column, y_column]].to_numpy(dtype=float)
            for cluster, values in data.groupby(cluster_column, sort=False)
        }
        rng = np.random.default_rng(seed)
        for _ in range(replicates):
            sampled = rng.choice(clusters, size=len(clusters), replace=True)
            values = np.concatenate([grouped[cluster] for cluster in sampled], axis=0)
            if (
                len(values) < 3
                or np.unique(values[:, 0]).size < 2
                or np.unique(values[:, 1]).size < 2
            ):
                continue
            sampled_rho = float(spearmanr(values[:, 0], values[:, 1]).statistic)
            if np.isfinite(sampled_rho):
                bootstrapped.append(sampled_rho)
    if len(bootstrapped) >= max(20, int(0.1 * replicates)):
        ci_low, ci_high = np.quantile(bootstrapped, [0.025, 0.975])
    else:
        ci_low, ci_high = math.nan, math.nan
    return {
        "n_fragment_relations": int(len(data)),
        "n_molecular_pairs": int(len(clusters)),
        "spearman_rho": rho,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "bootstrap_replicates_requested": int(replicates),
        "bootstrap_replicates_valid": int(len(bootstrapped)),
    }

def per_target(relations):
    rows = []
    for (family, target), frame in relations.groupby(["familia", "uniprot"], sort=True):
        text = f"{target}|normalized|matched_null_excess"
        seed = (int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little") + 10) % (2**32)
        summary = clustered_spearman_interval(frame, "attention_enrichment", "occlusion_excess_vs_matched", seed=seed)
        rows.append(dict(familia=family, uniprot=target, attention_scale="normalized",
                         outcome="matched_null_excess", **summary))
    return pd.DataFrame(rows)
