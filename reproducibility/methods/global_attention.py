"""Hierarchical global statistics for TP attention and matched occlusion."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from artifacts import table, write_json


PRIMARY_X = "attention_enrichment"
PRIMARY_Y = "occlusion_excess_vs_matched"
COLORS = ("#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2")


def _rho(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return np.nan
    ranked_x = rankdata(x[valid], method="average")
    ranked_y = rankdata(y[valid], method="average")
    if np.std(ranked_x) == 0 or np.std(ranked_y) == 0:
        return np.nan
    return float(np.corrcoef(ranked_x, ranked_y)[0, 1])


def _z_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    return float(np.tanh(np.mean(np.arctanh(np.clip(values, -0.999999, 0.999999)))))


def _family_balanced_rho(frame):
    protein_values = []
    for (family, protein), group in frame.groupby(["familia", "uniprot"], sort=True):
        value = _rho(group[PRIMARY_X], group[PRIMARY_Y])
        if np.isfinite(value):
            protein_values.append((family, protein, value))
    values = pd.DataFrame(protein_values, columns=["familia", "uniprot", "rho"])
    if values.empty:
        return np.nan
    family_values = values.groupby("familia")["rho"].apply(_z_mean)
    return _z_mean(family_values.to_numpy())


def _pair_groups(frame):
    return {
        (str(family), str(protein)): [
            group[[PRIMARY_X, PRIMARY_Y]].to_numpy(dtype=float)
            for _, group in subset.groupby("pair_id", sort=False)
        ]
        for (family, protein), subset in frame.groupby(
            ["familia", "uniprot"], sort=True
        )
    }


def _hierarchical_rho_bootstrap(frame, replicates, rng):
    groups = _pair_groups(frame)
    families = sorted({key[0] for key in groups})
    proteins = {
        family: sorted(key[1] for key in groups if key[0] == family)
        for family in families
    }
    values = []
    for _ in range(replicates):
        sampled_families = rng.choice(families, size=len(families), replace=True)
        family_rhos = []
        for family in sampled_families:
            members = proteins[str(family)]
            sampled_proteins = rng.choice(members, size=len(members), replace=True)
            protein_rhos = []
            for protein in sampled_proteins:
                pairs = groups[(str(family), str(protein))]
                indices = rng.integers(0, len(pairs), size=len(pairs))
                sampled = np.concatenate([pairs[index] for index in indices], axis=0)
                value = _rho(sampled[:, 0], sampled[:, 1])
                if np.isfinite(value):
                    protein_rhos.append(value)
            if protein_rhos:
                family_rhos.append(_z_mean(protein_rhos))
        if family_rhos:
            values.append(_z_mean(family_rhos))
    return np.asarray(values, dtype=float)


def _within_pair_permutation(frame, replicates, rng):
    base = frame[["familia", "uniprot", "pair_id", PRIMARY_X, PRIMARY_Y]].copy()
    base = base.reset_index(drop=True)
    pair_indices = [group.index.to_numpy() for _, group in base.groupby(
        ["familia", "uniprot", "pair_id"], sort=False
    )]
    original_y = base[PRIMARY_Y].to_numpy(dtype=float)
    values = []
    for _ in range(replicates):
        permuted = original_y.copy()
        for indices in pair_indices:
            permuted[indices] = rng.permutation(permuted[indices])
        base[PRIMARY_Y] = permuted
        values.append(_family_balanced_rho(base))
    base[PRIMARY_Y] = original_y
    return np.asarray(values, dtype=float)


def _rank1_contrasts(frame):
    records = []
    for (family, protein, pair_id), group in frame.groupby(
        ["familia", "uniprot", "pair_id"], sort=True
    ):
        first = group.loc[group["fragment_rank"].astype(int).eq(1), PRIMARY_Y]
        lower = group.loc[group["fragment_rank"].astype(int).gt(1), PRIMARY_Y]
        if len(first) != 1 or lower.empty:
            continue
        records.append({
            "familia": family,
            "uniprot": protein,
            "pair_id": pair_id,
            "rank1_occlusion_excess": float(first.iloc[0]),
            "lower_rank_mean_occlusion_excess": float(lower.mean()),
            "rank1_minus_lower": float(first.iloc[0] - lower.mean()),
            "rank1_greater": bool(first.iloc[0] > lower.mean()),
            "lower_fragment_count": int(len(lower)),
        })
    return pd.DataFrame(records)


def _family_balanced_contrast(contrasts, column, reducer="median"):
    protein_values = []
    for (family, protein), group in contrasts.groupby(["familia", "uniprot"], sort=True):
        values = group[column].to_numpy(dtype=float)
        value = float(np.median(values)) if reducer == "median" else float(np.mean(values))
        protein_values.append((family, protein, value))
    frame = pd.DataFrame(protein_values, columns=["familia", "uniprot", "value"])
    return float(frame.groupby("familia").value.mean().mean())


def _hierarchical_contrast_bootstrap(contrasts, replicates, rng):
    grouped = {
        (str(family), str(protein)): group
        for (family, protein), group in contrasts.groupby(["familia", "uniprot"], sort=True)
    }
    families = sorted({key[0] for key in grouped})
    proteins = {
        family: sorted(key[1] for key in grouped if key[0] == family)
        for family in families
    }
    median_values, fraction_values = [], []
    for _ in range(replicates):
        family_medians, family_fractions = [], []
        for family in rng.choice(families, size=len(families), replace=True):
            protein_medians, protein_fractions = [], []
            members = proteins[str(family)]
            for protein in rng.choice(members, size=len(members), replace=True):
                group = grouped[(str(family), str(protein))]
                sampled = group.iloc[rng.integers(0, len(group), size=len(group))]
                protein_medians.append(float(sampled.rank1_minus_lower.median()))
                protein_fractions.append(float(sampled.rank1_greater.mean()))
            family_medians.append(float(np.mean(protein_medians)))
            family_fractions.append(float(np.mean(protein_fractions)))
        median_values.append(float(np.mean(family_medians)))
        fraction_values.append(float(np.mean(family_fractions)))
    return np.asarray(median_values), np.asarray(fraction_values)


def _rank1_permutation(frame, replicates, rng):
    pair_arrays = []
    for (family, protein, pair_id), group in frame.groupby(
        ["familia", "uniprot", "pair_id"], sort=True
    ):
        values = group[PRIMARY_Y].to_numpy(dtype=float)
        if len(values) >= 2:
            pair_arrays.append((family, protein, pair_id, values))
    null_values = []
    for _ in range(replicates):
        records = []
        for family, protein, pair_id, values in pair_arrays:
            selected = int(rng.integers(0, len(values)))
            lower = np.delete(values, selected)
            records.append({
                "familia": family,
                "uniprot": protein,
                "pair_id": pair_id,
                "rank1_minus_lower": float(values[selected] - lower.mean()),
                "rank1_greater": bool(values[selected] > lower.mean()),
            })
        null_values.append(
            _family_balanced_contrast(pd.DataFrame(records), "rank1_minus_lower")
        )
    return np.asarray(null_values)


def _random_effects_meta(proteins):
    frame = proteins.dropna(subset=["spearman_rho", "ci95_low", "ci95_high"]).copy()
    z = np.arctanh(np.clip(frame.spearman_rho.to_numpy(dtype=float), -0.999999, 0.999999))
    low = np.arctanh(np.clip(frame.ci95_low.to_numpy(dtype=float), -0.999999, 0.999999))
    high = np.arctanh(np.clip(frame.ci95_high.to_numpy(dtype=float), -0.999999, 0.999999))
    se = np.maximum((high - low) / (2 * 1.96), 1e-6)
    fixed_weight = 1 / se**2
    fixed_mean = float(np.sum(fixed_weight * z) / np.sum(fixed_weight))
    q = float(np.sum(fixed_weight * (z - fixed_mean) ** 2))
    df = max(0, len(z) - 1)
    denominator = float(np.sum(fixed_weight) - np.sum(fixed_weight**2) / np.sum(fixed_weight))
    tau2 = max(0.0, (q - df) / denominator) if denominator > 0 else 0.0
    weight = 1 / (se**2 + tau2)
    mean = float(np.sum(weight * z) / np.sum(weight))
    mean_se = math.sqrt(1 / float(np.sum(weight)))
    return {
        "estimate": float(np.tanh(mean)),
        "ci95_low": float(np.tanh(mean - 1.96 * mean_se)),
        "ci95_high": float(np.tanh(mean + 1.96 * mean_se)),
        "tau_squared_fisher_z": tau2,
        "i_squared_pct": max(0.0, (q - df) / q * 100) if q > 0 else 0.0,
        "q": q,
        "degrees_of_freedom": df,
    }


def _percentile_interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    return tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))


def _atomic_figure(fig, destination, dpi):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    fig.savefig(temporary, format=destination.suffix.lstrip("."), dpi=dpi,
                bbox_inches="tight", facecolor="white")
    os.replace(temporary, destination)


def _save_figure(fig, root, stem, dpi):
    for suffix in ("png", "svg", "pdf"):
        _atomic_figure(fig, root / f"{stem}.{suffix}", dpi)
    fig.clear()
    plt.close(fig)


def _forest_plot(proteins, families, global_rho, global_ci, output, dpi):
    ordered = proteins.sort_values(["familia", "uniprot"]).reset_index(drop=True)
    height = max(9, 0.36 * len(ordered) + 2.5)
    fig, axis = plt.subplots(figsize=(9.5, height))
    family_colors = {family: COLORS[i % len(COLORS)] for i, family in enumerate(sorted(ordered.familia.unique()))}
    y = np.arange(len(ordered))
    for index, row in ordered.iterrows():
        axis.errorbar(
            row.spearman_rho,
            y[index],
            xerr=[[row.spearman_rho - row.ci95_low], [row.ci95_high - row.spearman_rho]],
            fmt="o", color=family_colors[row.familia], capsize=2.5, markersize=5,
        )
    axis.axvline(0, color="#555555", linewidth=1)
    axis.axvline(global_rho, color="#111111", linestyle="--", linewidth=1.4,
                 label=f"Global jerárquico ρ={global_rho:.3f} [{global_ci[0]:.3f}, {global_ci[1]:.3f}]")
    axis.set_yticks(y, [f"{row.familia} · {row.uniprot}" for row in ordered.itertuples()])
    axis.invert_yaxis()
    axis.set_xlabel("Spearman ρ: atención normalizada vs oclusión sobre nulo emparejado")
    axis.set_title("Consistencia de atención–oclusión en verdaderos positivos", fontweight="bold")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(frameon=False, loc="lower right")
    _save_figure(fig, output, "forest_attention_occlusion", dpi)


def _scatter_plot(frame, global_rho, global_ci, output, dpi):
    display = frame.copy()
    display["attention_percentile_within_protein"] = display.groupby("uniprot")[PRIMARY_X].rank(pct=True)
    display["occlusion_percentile_within_protein"] = display.groupby("uniprot")[PRIMARY_Y].rank(pct=True)
    families = sorted(display.familia.unique())
    fig, axis = plt.subplots(figsize=(9, 7))
    for index, family in enumerate(families):
        subset = display.loc[display.familia.eq(family)]
        axis.scatter(
            subset.attention_percentile_within_protein,
            subset.occlusion_percentile_within_protein,
            s=12, alpha=0.22, color=COLORS[index % len(COLORS)], label=family,
        )
    bins = pd.qcut(display.attention_percentile_within_protein, q=10, duplicates="drop")
    trend = display.groupby(bins, observed=True).agg(
        x=("attention_percentile_within_protein", "median"),
        y=("occlusion_percentile_within_protein", "median"),
    )
    axis.plot(trend.x, trend.y, color="#111111", marker="o", linewidth=2.2,
              label="Medianas por decil")
    axis.set(xlabel="Percentil de atención dentro de cada proteína",
             ylabel="Percentil de oclusión ajustada dentro de cada proteína",
             xlim=(0, 1.02), ylim=(0, 1.02))
    axis.set_title(
        f"Relación global en TP · ρ={global_rho:.3f} "
        f"(IC95% {global_ci[0]:.3f}–{global_ci[1]:.3f})",
        fontweight="bold",
    )
    axis.grid(alpha=0.18)
    axis.legend(frameon=False, ncol=2)
    _save_figure(fig, output, "scatter_attention_occlusion_global", dpi)


def _contrast_plot(contrasts, estimate, interval, fraction, fraction_interval, output, dpi):
    families = sorted(contrasts.familia.unique())
    distributions = [contrasts.loc[contrasts.familia.eq(family), "rank1_minus_lower"] for family in families]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].boxplot(distributions, tick_labels=families, showfliers=False)
    axes[0].axhline(0, color="#555555", linestyle="--")
    axes[0].set_ylabel("Exceso de oclusión: rango 1 − media rangos 2/3")
    axes[0].set_title("Contraste dentro de cada par", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=30)
    family_fraction = (
        contrasts.groupby(["familia", "uniprot"]).rank1_greater.mean()
        .groupby("familia").mean().reindex(families)
    )
    axes[1].bar(families, family_fraction, color=[COLORS[i % len(COLORS)] for i in range(len(families))])
    axes[1].axhline(0.5, color="#555555", linestyle="--", label="Azar: 0,5")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Fracción de pares con rango 1 más oclusivo")
    axes[1].set_title("Consistencia por familia", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(frameon=False)
    fig.suptitle(
        f"Rango 1: Δ global={estimate:.3f} [{interval[0]:.3f}, {interval[1]:.3f}] · "
        f"fracción={fraction:.3f} [{fraction_interval[0]:.3f}, {fraction_interval[1]:.3f}]",
        fontweight="bold",
    )
    fig.tight_layout()
    _save_figure(fig, output, "rank1_vs_lower_attention_fragments", dpi)


def build_global_attention_analysis(
    relations,
    protein_correlations,
    output_dir,
    bootstrap_replicates=2000,
    permutation_replicates=2000,
    seed=10,
    dpi=180,
    exclusions=None,
    render_figures=True,
):
    """Create family-balanced statistics without treating fragments as independent."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    required = {"familia", "uniprot", "pair_id", "fragment_rank", PRIMARY_X, PRIMARY_Y}
    missing = sorted(required.difference(relations.columns))
    if missing:
        raise ValueError(f"Global attention input lacks columns: {missing}")
    frame = relations.copy()
    for column in (PRIMARY_X, PRIMARY_Y):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.loc[np.isfinite(frame[PRIMARY_X]) & np.isfinite(frame[PRIMARY_Y])].copy()
    if frame.empty or frame.uniprot.nunique() < 2 or frame.familia.nunique() < 2:
        raise ValueError("Global analysis requires finite data from at least two proteins and families")
    if frame.duplicated(["familia", "uniprot", "pair_id", "fragment_rank"]).any():
        raise ValueError("Duplicate protein/pair/fragment relations in global input")

    proteins = protein_correlations.copy()
    proteins = proteins.loc[
        proteins.attention_scale.eq("normalized")
        & proteins.outcome.eq("matched_null_excess")
    ].copy()
    proteins = proteins.drop_duplicates(["familia", "uniprot"])
    expected = set(zip(frame.familia.astype(str), frame.uniprot.astype(str)))
    observed = set(zip(proteins.familia.astype(str), proteins.uniprot.astype(str)))
    if expected != observed:
        raise ValueError("Per-protein correlation inputs do not match relation files")

    rng = np.random.default_rng(seed)
    global_rho = _family_balanced_rho(frame)
    boot = _hierarchical_rho_bootstrap(frame, bootstrap_replicates, rng)
    global_ci = _percentile_interval(boot)
    null = _within_pair_permutation(frame, permutation_replicates, rng)
    correlation_p = float((1 + np.sum(np.abs(null) >= abs(global_rho))) / (1 + len(null)))

    family_rows = []
    for family, group in frame.groupby("familia", sort=True):
        family_proteins = []
        for protein, subset in group.groupby("uniprot", sort=True):
            family_proteins.append(_rho(subset[PRIMARY_X], subset[PRIMARY_Y]))
        family_rows.append({
            "familia": family,
            "n_proteins": int(group.uniprot.nunique()),
            "n_pairs": int(group.pair_id.nunique()),
            "n_fragment_relations": int(len(group)),
            "spearman_rho_equal_protein_fisher": _z_mean(family_proteins),
            "fraction_proteins_positive": float(np.mean(np.asarray(family_proteins) > 0)),
        })
    families = pd.DataFrame(family_rows)

    contrasts = _rank1_contrasts(frame)
    contrast_estimate = _family_balanced_contrast(contrasts, "rank1_minus_lower")
    fraction_estimate = _family_balanced_contrast(contrasts, "rank1_greater", reducer="mean")
    contrast_boot, fraction_boot = _hierarchical_contrast_bootstrap(
        contrasts, bootstrap_replicates, rng
    )
    contrast_ci = _percentile_interval(contrast_boot)
    fraction_ci = _percentile_interval(fraction_boot)
    contrast_null = _rank1_permutation(frame, permutation_replicates, rng)
    contrast_p = float(
        (1 + np.sum(np.abs(contrast_null) >= abs(contrast_estimate)))
        / (1 + len(contrast_null))
    )

    meta = _random_effects_meta(proteins)
    leave_out = []
    for family in sorted(frame.familia.unique()):
        subset = frame.loc[~frame.familia.eq(family)]
        leave_out.append({
            "excluded_family": family,
            "remaining_families": int(subset.familia.nunique()),
            "remaining_proteins": int(subset.uniprot.nunique()),
            "spearman_rho_family_balanced": _family_balanced_rho(subset),
        })

    summary = pd.DataFrame([
        {
            "analysis": "primary_family_balanced_hierarchical_spearman",
            "estimate": global_rho,
            "ci95_low": global_ci[0],
            "ci95_high": global_ci[1],
            "permutation_p_two_sided": correlation_p,
            "n_families": int(frame.familia.nunique()),
            "n_proteins": int(frame.uniprot.nunique()),
            "n_molecular_pairs": int(frame.groupby(["familia", "uniprot", "pair_id"]).ngroups),
            "n_fragment_relations": int(len(frame)),
        },
        {
            "analysis": "protein_random_effects_meta_spearman",
            "estimate": meta["estimate"],
            "ci95_low": meta["ci95_low"],
            "ci95_high": meta["ci95_high"],
            "permutation_p_two_sided": np.nan,
            "n_families": int(frame.familia.nunique()),
            "n_proteins": int(frame.uniprot.nunique()),
            "n_molecular_pairs": int(frame.groupby(["familia", "uniprot", "pair_id"]).ngroups),
            "n_fragment_relations": int(len(frame)),
        },
        {
            "analysis": "rank1_minus_lower_occlusion_excess",
            "estimate": contrast_estimate,
            "ci95_low": contrast_ci[0],
            "ci95_high": contrast_ci[1],
            "permutation_p_two_sided": contrast_p,
            "n_families": int(contrasts.familia.nunique()),
            "n_proteins": int(contrasts.uniprot.nunique()),
            "n_molecular_pairs": int(len(contrasts)),
            "n_fragment_relations": np.nan,
        },
        {
            "analysis": "fraction_pairs_rank1_more_occlusive",
            "estimate": fraction_estimate,
            "ci95_low": fraction_ci[0],
            "ci95_high": fraction_ci[1],
            "permutation_p_two_sided": np.nan,
            "n_families": int(contrasts.familia.nunique()),
            "n_proteins": int(contrasts.uniprot.nunique()),
            "n_molecular_pairs": int(len(contrasts)),
            "n_fragment_relations": np.nan,
        },
    ])
    summary["attention_measure"] = PRIMARY_X
    summary["occlusion_measure"] = PRIMARY_Y
    summary["bootstrap_unit"] = "family/protein/molecular_pair"

    table(output_dir / "global_summary.tsv", summary)
    table(output_dir / "protein_correlations.tsv", proteins)
    table(output_dir / "family_summary.tsv", families)
    table(output_dir / "rank1_pair_contrasts.parquet", contrasts)
    table(output_dir / "rank1_pair_contrasts.tsv", contrasts)
    table(output_dir / "leave_one_family_out.tsv", pd.DataFrame(leave_out))
    table(output_dir / "excluded_inputs.tsv", pd.DataFrame(exclusions or []))
    write_json(output_dir / "heterogeneity.json", meta)
    if render_figures:
        _forest_plot(proteins, families, global_rho, global_ci, output_dir, dpi)
        _scatter_plot(frame, global_rho, global_ci, output_dir, dpi)
        _contrast_plot(contrasts, contrast_estimate, contrast_ci, fraction_estimate,
                       fraction_ci, output_dir, dpi)
    manifest = {
        "scope": "Correctly classified true-positive molecular pairs only",
        "primary_analysis": f"{PRIMARY_X} vs {PRIMARY_Y}",
        "family_balanced": True,
        "bootstrap_hierarchy": ["family", "protein", "molecular_pair"],
        "permutation": "Occlusion values permuted only within each molecular pair",
        "bootstrap_replicates": bootstrap_replicates,
        "permutation_replicates": permutation_replicates,
        "seed": seed,
        "n_families": int(frame.familia.nunique()),
        "n_proteins": int(frame.uniprot.nunique()),
        "n_molecular_pairs": int(frame.groupby(["familia", "uniprot", "pair_id"]).ngroups),
        "n_fragment_relations": int(len(frame)),
        "limitations": [
            "The analysis is conditioned on correctly classified true positives.",
            "Attention plus occlusion supports model relevance, not a physical binding mode.",
            "Only five protein families are available for the top hierarchical level.",
        ],
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return summary, manifest
