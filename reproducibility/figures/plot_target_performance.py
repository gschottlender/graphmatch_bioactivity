"""Render the per-target results for the supplementary material."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paper_graphmatch_mpl")

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "performance"
OUTPUT = ROOT / "figures" / "supplement" / "Target_level_performance.png"
MODELS = {"historical_bsi": "BSI", "graphmatch_residual_rank": "GraphMatch-CA"}
CONDITIONS = {"balanced": "Balanced (1:1)", "imbalanced": "Imbalanced (1:100)"}
METRICS = {"pr_auc": "AP", "ef_2pct": "EF₂%"}
TARGET_LABELS = {
    "P28482": "ERK2", "Q16539": "p38α", "P28223": "HTR2A", "P21554": "CNR1",
    "P04150": "NR3C1", "P51449": "RORγ", "P00742": "F10", "P00734": "F2",
    "P03952": "KLKB1", "P00746": "CFD", "P11511": "CYP19A1", "P49841": "GSK3β",
    "P37231": "PPARγ",
}
INK, MUTED, GRID = "#172938", "#536472", "#DCE5EA"
FLAG_INK, FLAG_FILL = "#873E2C", "#FAF0EB"


def main(panel, scores, output):
    panel = panel.sort_values("familia", kind="stable")
    scores = scores[scores.model_name.isin(MODELS)].set_index(
        ["familia", "uniprot", "condition", "model_name"], verify_integrity=True
    ).sort_index()

    width, left, numeric_left, cell_width = 581, 19, 173, 48.5
    target_x, accession_x = 77, 143
    right = numeric_left + 8 * cell_width
    table_top, row_height = 93, 15.7
    table_bottom = table_top + len(panel) * row_height
    height = table_bottom + 50
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    ax.text(left, 24, "Performance by target", color=INK, fontsize=14,
            fontweight="bold", va="center")
    ax.add_patch(Rectangle((left, 40), right - left, table_top - 40,
                           fc="#EBF1F6", ec="none"))
    for x, label in [(left + 7, "Pfam"), (target_x, "Target"), (accession_x, "UniProt")]:
        ax.text(x, 81, label, ha="center" if x == accession_x else "left", va="center",
                color=INK, fontsize=9.1, fontweight="bold")
    for condition_index, condition_label in enumerate(CONDITIONS.values()):
        x = numeric_left + condition_index * 4 * cell_width
        ax.text(x + 2 * cell_width, 50, condition_label, ha="center", va="center",
                color=INK, fontsize=10, fontweight="bold")
        for model_index, model_label in enumerate(MODELS.values()):
            model_x = x + model_index * 2 * cell_width
            ax.text(model_x + cell_width, 66, model_label, ha="center", va="center",
                    color=INK, fontsize=8.8, fontweight="semibold")
            for metric_index, metric_label in enumerate(METRICS.values()):
                ax.text(model_x + (metric_index + .5) * cell_width, 81, metric_label,
                        ha="center", va="center", color=INK, fontsize=8.7)

    top = table_top
    for family_index, (family, targets) in enumerate(panel.groupby("familia", sort=False)):
        block_height = len(targets) * row_height
        if family_index % 2 == 0:
            ax.add_patch(Rectangle((left, top), right - left, block_height,
                                   fc="#F6F9FB", ec="none"))
        ax.hlines(top, left, right, colors=GRID, linewidth=.75)
        ax.text(left + 7, top + block_height / 2, family, color=INK, fontsize=8.9,
                fontweight="semibold", va="center")
        for row_index, row in enumerate(targets.itertuples(index=False)):
            row_top = top + row_index * row_height
            y = row_top + row_height / 2
            fold = scores.loc[(family, row.uniprot)].reindex(
                pd.MultiIndex.from_product([CONDITIONS, MODELS], names=["condition", "model_name"])
            )
            if fold[list(METRICS)].isna().any().any():
                raise ValueError(f"Incomplete performance results for {family}/{row.uniprot}")
            collapsed = fold.all_seeds_collapsed.eq(True).any()
            if collapsed:
                ax.add_patch(Rectangle((target_x - 5, row_top), right - target_x + 5, row_height,
                                       fc=FLAG_FILL, ec="none"))
            color = FLAG_INK if collapsed else INK
            label = TARGET_LABELS.get(row.uniprot, row.proteina) + ("†" if collapsed else "")
            ax.text(target_x, y, label, color=color, fontsize=8.8, va="center")
            ax.text(accession_x, y, row.uniprot, color=color, fontsize=8.6,
                    ha="center", va="center")
            values = fold[list(METRICS)].to_numpy().ravel()
            for column, value in enumerate(values):
                x = numeric_left + (column + .5) * cell_width
                precision = 3 if column % 2 == 0 else 2
                ax.text(x, y, f"{value:.{precision}f}", color=color, fontsize=9.0,
                        ha="center", va="center")
        top += block_height

    ax.vlines(numeric_left + 4 * cell_width, 40, table_bottom, colors=GRID, linewidth=.8)
    ax.hlines(table_bottom, left, right, colors=GRID, linewidth=.75)
    ax.text(left, table_bottom + 14, "AP, average precision. EF₂%, enrichment factor at the top 2%.",
            color=MUTED, fontsize=8.6, va="center")
    ax.text(left, table_bottom + 29,
            "† GraphMatch-CA training collapsed for CYP19A1 (P11511). Observed scores are shown.",
            color=FLAG_INK, fontsize=8.6, va="center")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, facecolor="white")
    plt.close(fig)
    print(output)
