"""Plot paired GraphMatch-CA and GNN-MA performance on the imbalanced test."""

import json
from pathlib import Path

from .plot_target_performance import GRID, INK, MUTED, TARGET_LABELS

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "evaluaciones_ampliadas_GNN" / "outputs" / "gnn_ma_supplement"
OUTPUT = ROOT / "figures" / "supplement" / "GNN_MA_LOPO_comparison"
MODELS = [
    ("graphmatch_residual_rank", "GraphMatch-CA", "#205D91", "o", -.13),
    ("gnn_ma", "GNN-MA", "#AD522A", "s", .13),
]
PANELS = [
    ("A", "ap", "Average precision (AP)", (.10, .78), [.10, .25, .40, .55, .70], "%.2f"),
    ("B", "ef2pct", "Enrichment factor (EF₂%)", (2, 11.05), [2, 4, 6, 8, 10], "%.0f"),
]
WIDTH, HEIGHT = 548, 310
PLOT_TOP = 94
PLOT_HEIGHT = 188


def plot(panel, scores, output):
    if (len(panel) != 10 or not panel.groupby("familia").size().eq(2).all()
            or len(scores) != 60):
        raise ValueError("The complete verified ten-target panel is required")
    models = [item[0] for item in MODELS]
    scores = scores[scores.test.eq("imbalanced") & scores.model.isin(models)].set_index(
        ["pfam", "uniprot", "model"], verify_integrity=True
    ).sort_index()
    order = pd.MultiIndex.from_frame(panel[["familia", "uniprot"]])
    aggregate = scores.groupby(["model", "pfam"])[["ap", "ef2pct"]].mean()
    aggregate = aggregate.groupby(level="model").mean()
    targets = ["Thrombin" if row.uniprot == "P00734" else TARGET_LABELS.get(row.uniprot, row.proteina)
               for row in panel.itertuples(index=False)]

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    positions = np.arange(len(targets))
    mean_row = len(targets) + .35
    limits = (mean_row + .63, -.66)
    families = panel.familia.drop_duplicates().tolist()

    def label(x, y, text, **kwargs):
        fig.text(x / WIDTH, 1 - y / HEIGHT, text, va="center", **kwargs)

    def axes(x, width):
        return fig.add_axes([x / WIDTH, 1 - (PLOT_TOP + PLOT_HEIGHT) / HEIGHT,
                             width / WIDTH, PLOT_HEIGHT / HEIGHT], ylim=limits)

    label(19, 18, "GraphMatch-CA and GNN-MA", fontsize=15, fontweight="bold")
    label(19, 38, "Imbalanced test (1:10)", fontsize=9.4, color=MUTED)
    legend = [Line2D([0], [0], marker=marker, linestyle="none", color=color,
                     markeredgecolor="white", markeredgewidth=.5, markersize=6, label=name)
              for _, name, color, marker, _ in MODELS]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(15 / WIDTH, 1 - 57 / HEIGHT),
               ncol=2, frameon=False, fontsize=9, columnspacing=1.5, handletextpad=.35)

    gutter = axes(19, 110)
    gutter.set(xlim=(0, 110))
    gutter.set_axis_off()
    for row, target in enumerate(targets):
        gutter.text(46, row, target, va="center", color=INK, fontsize=8.8)
    for index, family in enumerate(families):
        gutter.text(0, 2 * index + .5, family, va="center", color=MUTED, fontsize=8.5)
    gutter.text(0, mean_row, "Family-balanced mean", va="center", color=INK,
                fontsize=8.5, fontweight="semibold")

    for index, (letter, metric, title, bounds, ticks, precision) in enumerate(PANELS):
        left = 132 + index * 206
        ax = axes(left, 192)
        label(left, PLOT_TOP - 14, letter, fontsize=10, fontweight="bold")
        label(left + 15, PLOT_TOP - 14, title, fontsize=9.6, fontweight="semibold")
        ax.set(xlim=bounds, xticks=ticks, yticks=[])
        ax.xaxis.set_major_formatter(FormatStrFormatter(precision))
        ax.tick_params(axis="x", colors=MUTED, length=3, labelsize=8)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#A4B1BA")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.55)
        for family in range(0, len(families), 2):
            ax.axhspan(2 * family - .5, 2 * family + 1.5, color="#F5F8FA", linewidth=0)
        ax.axhspan(mean_row - .52, mean_row + .50, color="#E8EFF5", linewidth=0)

        cells = scores[metric].unstack("model").reindex(order)
        cells = cells[models]
        if cells.isna().any().any():
            raise ValueError(f"Missing pairwise results for {metric}")
        mean_values = aggregate.loc[models, metric].to_numpy()
        data = np.vstack((cells.to_numpy(), mean_values))
        y = np.append(positions, mean_row)
        point_rows = y[:, None] + np.array([model[4] for model in MODELS])
        ax.plot(data.T, point_rows.T, color="#A3AFB8", linewidth=1.05, zorder=3)
        for col, (_, _, color, marker, offset) in enumerate(MODELS):
            ax.scatter(data[:, col], y + offset, marker=marker, s=27, facecolor=color,
                       edgecolor="white", linewidth=.55, zorder=4)

    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=600, facecolor="white")
    plt.close(fig)
    print(output)
