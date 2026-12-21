"""Plot the verified full-panel GNN-MA comparison on the imbalanced test."""

from .plot_target_performance import GRID, INK, MUTED, TARGET_LABELS

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


MODELS = [
    ("graphmatch_residual_rank", "GraphMatch-CA", "#205D91", "o", -.13),
    ("gnn_ma", "GNN-MA", "#AD522A", "s", .13),
]
PANELS = [
    ("A", "ap", "Average precision (AP)", (-.008, .36), np.arange(0, .36, .05), "%.2f"),
    ("B", "ef2pct", "Enrichment factor (EF₂%)", (-.75, 30.6), np.arange(0, 31, 5), "%.0f"),
]
WIDTH = 548
PLOT_TOP = 94
ROW_HEIGHT = 15


def plot(panel, scores, output):
    panel = panel.sort_values(["familia", "uniprot"])
    families = ("PF00001", "PF00067", "PF00069", "PF00089", "PF00104")
    full_sizes = dict.fromkeys(families, 5) | {"PF00067": 4}
    archived_sizes = dict.fromkeys(families, 2)
    family_sizes = panel.groupby("familia").size().to_dict()
    if (family_sizes not in (full_sizes, archived_sizes)
            or panel.uniprot.duplicated().any() or panel.uniprot.eq("P11511").any()
            or len(scores) != 6 * len(panel)):
        raise ValueError("Expected a complete GNN-MA target panel")
    models = [item[0] for item in MODELS]
    scores = scores[scores.test.eq("imbalanced") & scores.model.isin(models)].set_index(
        ["pfam", "uniprot", "model"]
    ).sort_index()
    order = pd.MultiIndex.from_frame(panel[["familia", "uniprot"]], names=["pfam", "uniprot"])
    expected_scores = {(family, target, model) for family, target in order for model in models}
    if not scores.index.is_unique or set(scores.index) != expected_scores:
        raise ValueError("The scores do not match the GNN-MA target panel")
    aggregate = scores.groupby(["model", "pfam"])[["ap", "ef2pct"]].mean()
    aggregate = aggregate.groupby(level="model").mean()
    targets = ["Thrombin" if row.uniprot == "P00734" else TARGET_LABELS.get(row.uniprot, row.proteina)
               for row in panel.itertuples(index=False)]

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
    positions = np.arange(len(targets))
    mean_row = len(targets) + .38
    limits = (mean_row + .63, -.66)
    plot_height = ROW_HEIGHT * (limits[0] - limits[1])
    height = PLOT_TOP + plot_height + 26
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), facecolor="white")
    family_groups = panel.groupby("familia", sort=False).indices

    def label(x, y, text, **kwargs):
        fig.text(x / WIDTH, 1 - y / height, text, va="center", **kwargs)

    def axes(x, width):
        return fig.add_axes([x / WIDTH, 1 - (PLOT_TOP + plot_height) / height,
                             width / WIDTH, plot_height / height], ylim=limits)

    def bands(ax):
        for index, rows in enumerate(family_groups.values()):
            if index % 2 == 0:
                ax.axhspan(rows[0] - .5, rows[-1] + .5, color="#F5F8FA", linewidth=0, zorder=0)
        ax.axhspan(mean_row - .52, mean_row + .50, color="#E8EFF5", linewidth=0, zorder=0)

    label(19, 18, "GraphMatch-CA and GNN-MA", fontsize=15, fontweight="bold")
    label(19, 38, f"Imbalanced test (1:100) · {len(targets)} held-out targets", fontsize=9.4, color=MUTED)
    legend = [Line2D([0], [0], marker=marker, linestyle="none", color=color,
                     markeredgecolor="white", markeredgewidth=.5, markersize=6, label=name)
              for _, name, color, marker, _ in MODELS]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(15 / WIDTH, 1 - 57 / height),
               ncol=2, frameon=False, fontsize=9, columnspacing=1.5, handletextpad=.35)

    gutter = axes(19, 110)
    gutter.set(xlim=(0, 110))
    gutter.set_axis_off()
    bands(gutter)
    label(19, PLOT_TOP - 14, "Pfam", fontsize=9, fontweight="bold")
    label(65, PLOT_TOP - 14, "Target", fontsize=9, fontweight="bold")
    for row, target in enumerate(targets):
        gutter.text(46, row, target, va="center", color=INK, fontsize=8.8)
    for family, rows in family_groups.items():
        gutter.text(0, rows.mean(), family, va="center", color=MUTED, fontsize=8.5)
    gutter.text(0, mean_row, "Family-balanced mean", va="center", color=INK,
                fontsize=8.5, fontweight="bold")

    for index, (letter, metric, title, bounds, ticks, precision) in enumerate(PANELS):
        left = 132 + index * 206
        ax = axes(left, 192)
        label(left, PLOT_TOP - 14, letter, fontsize=10, fontweight="bold")
        label(left + 15, PLOT_TOP - 14, title, fontsize=9.6, fontweight="bold")
        ax.set(xlim=bounds, xticks=ticks, yticks=[])
        ax.xaxis.set_major_formatter(FormatStrFormatter(precision))
        ax.tick_params(axis="x", colors=MUTED, length=3, labelsize=8)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#A4B1BA")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.55)
        bands(ax)

        cells = scores[metric].unstack("model").reindex(order)
        cells = cells[models]
        if cells.isna().any().any():
            raise ValueError(f"Missing pairwise results for {metric}")
        mean_values = aggregate.loc[models, metric].to_numpy()
        data = np.vstack((cells.to_numpy(), mean_values))
        if np.any((data < bounds[0]) | (data > bounds[1])):
            raise ValueError(f"Panel limits clip results for {metric}")
        y = np.append(positions, mean_row)
        point_rows = y[:, None] + np.array([model[4] for model in MODELS])
        ax.plot(data.T, point_rows.T, color="#A3AFB8", linewidth=1.05, zorder=3)
        for col, (_, _, color, marker, offset) in enumerate(MODELS):
            ax.scatter(data[:, col], y + offset, marker=marker, s=27, facecolor=color,
                       edgecolor="white", linewidth=.55, zorder=4)

    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(output.with_suffix(suffix), dpi=600, facecolor="white")
    plt.close(fig)
    print(output)
