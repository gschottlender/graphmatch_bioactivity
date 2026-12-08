"""Draw the target-level forest plot from archived attention–occlusion estimates."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paper_graphmatch_mpl")

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "attention_occlusion"
OUTPUT = ROOT / "figures" / "supplement" / "Attention_occlusion_by_target"
INK, MUTED, BLUE, GRID = "#172938", "#536472", "#205D91", "#E2E9ED"
FAMILIES = {
    "PF00001": "Rhodopsin-like GPCRs",
    "PF00067": "Cytochrome P450s",
    "PF00069": "Protein kinases",
    "PF00089": "Trypsin-like proteases",
    "PF00104": "Nuclear receptors",
}


def draw(panel, source, output):
    panel = panel.copy()
    panel["target"] = panel.proteina.str.split("/").str[0]
    estimates = pd.read_csv(source / "protein_correlations.tsv", sep="\t")
    targets = panel.merge(estimates, on=["familia", "uniprot"], validate="one_to_one")
    if len(targets) != len(estimates):
        raise ValueError("Some target-level correlation estimates have no panel entry")
    summary = pd.read_csv(source / "global_summary.tsv", sep="\t")
    global_estimate = summary.set_index("analysis").loc["primary_family_balanced_hierarchical_spearman"]

    plt.rcParams["pdf.fonttype"] = 42
    fig = plt.figure(figsize=(7.18, 8.6))
    forest = fig.add_axes((.35, .095, .37, .805))
    labels = fig.add_axes((.038, .095, .30, .805), sharey=forest)
    values = fig.add_axes((.74, .095, .225, .805), sharey=forest)
    for axis in (labels, values):
        axis.set_axis_off()
    forest.set(xlim=(-.115, .72), ylim=(32, -.6), yticks=[], xlabel="Spearman ρ")
    forest.set_xticks([-.1, 0, .1, .2, .3, .4, .5, .6, .7])
    forest.tick_params(axis="x", labelsize=8, length=3, color=MUTED)
    forest.xaxis.label.set_color(INK)
    forest.spines[["left", "top", "right"]].set_visible(False)
    forest.spines["bottom"].set_color("#A4B1BA")
    forest.set_axisbelow(True)
    forest.grid(axis="x", color=GRID, linewidth=.55)
    forest.axvline(0, color=MUTED, linewidth=.9, linestyle=(0, (3, 3)))

    fig.text(.038, .956, "Attention and occlusion by target", color=INK,
             fontsize=14, fontweight="bold")
    fig.text(.038, .927, "Relative attention and occlusion excess over matched controls",
             color=MUTED, fontsize=9.1)
    values.text(0, 0, "ρ [95% CI]", color=MUTED, fontsize=8.6, weight="semibold",
                va="center", transform=values.get_yaxis_transform())
    values.text(1, 0, "Pairs", color=MUTED, fontsize=8.6, weight="semibold", ha="right",
                va="center", transform=values.get_yaxis_transform())

    def estimate_row(y, rho, low, high, pairs, *, pooled=False):
        forest.plot([low, high], [y, y], color=BLUE, lw=1.15)
        forest.plot(rho, y, marker="D" if pooled else "o", ms=5 if pooled else 3.6,
                    color=BLUE)
        values.text(0, y, f"{rho:.2f} [{low:.2f}, {high:.2f}]".replace("-", "−"),
                    color=INK, fontsize=8.4, va="center", weight="bold" if pooled else "normal",
                    transform=values.get_yaxis_transform())
        values.text(1, y, f"{pairs:,}", color=MUTED, fontsize=8.3, va="center",
                    ha="right", transform=values.get_yaxis_transform())

    y = 1
    for pfam, family in FAMILIES.items():
        group = targets[targets.familia.eq(pfam)]
        labels.text(0, y, f"{pfam} · {family}", color=INK, fontsize=8.5, weight="bold",
                    va="center", transform=labels.get_yaxis_transform())
        for row in group.itertuples(index=False):
            y += 1
            labels.text(.07, y, row.target, color=INK, fontsize=8.6, va="center",
                        transform=labels.get_yaxis_transform())
            estimate_row(y, row.spearman_rho, row.ci95_low, row.ci95_high, row.n_molecular_pairs)
        y += 1

    y += .65
    labels.text(0, y, "Global · family-balanced", color=INK, fontsize=8.7, weight="bold",
                va="center", transform=labels.get_yaxis_transform())
    estimate_row(y, global_estimate.estimate, global_estimate.ci95_low,
                 global_estimate.ci95_high, int(global_estimate.n_molecular_pairs), pooled=True)
    fig.text(.038, .025, "Pairs are correctly predicted positives. Intervals are bootstrap 95% CIs.",
             color=MUTED, fontsize=8.1)

    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=600, facecolor="white")
    plt.close(fig)
    print(output)
