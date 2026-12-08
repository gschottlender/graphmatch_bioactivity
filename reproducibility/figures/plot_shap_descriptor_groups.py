"""Export the supplementary SHAP descriptor composition table as a figure."""

import os
from itertools import groupby
from pathlib import Path
from textwrap import wrap

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paper_graphmatch_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tables" / "shap_descriptor_group_composition.md"
OUTPUT = ROOT / "figures" / "supplement" / "SHAP_descriptor_groups.png"
INK, MUTED, GRID = "#172938", "#536472", "#DCE5EA"


def draw(source, output):
    rows = [
        [cell.strip().replace("`", "") for cell in line.strip("|").split("|")]
        for line in source.read_text().splitlines()
        if line.startswith("| Fig.")
    ]
    left, right = 18, 542
    group_x, names_x, unique_x, combined_x = 26, 151, 453, 510
    width, header_y = 560, 39
    blocks = []
    y = header_y + 28
    for panel, entries in groupby(rows, key=lambda row: row[0]):
        blocks.append((y, 19, panel))
        y += 19
        for _, group, names, unique, combined in entries:
            labels = wrap(group, width=23, break_long_words=False, break_on_hyphens=False)
            descriptors = wrap(names, width=59, break_long_words=False, break_on_hyphens=False)
            row_height = 12 + 12 * max(len(labels), len(descriptors))
            blocks.append((y, row_height, (labels, descriptors, unique, combined)))
            y += row_height

    height = y + 53
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    ax.text(left, 21, "SHAP descriptor groups", color=INK, fontsize=14,
            weight="bold", va="center")
    ax.add_patch(Rectangle((left, header_y), right - left, 28, fc="#EBF1F6", ec="none"))
    for x, label, align in [
        (group_x, "Descriptor group", "left"), (names_x, "RDKit descriptors", "left"),
        (unique_x, "Unique\ndescriptors", "center"), (combined_x, "Combined\nfeatures", "center"),
    ]:
        ax.text(x, header_y + 14, label, ha=align, va="center", fontsize=8.6,
                color=INK, weight="semibold", linespacing=1.15)

    for top, row_height, entry in blocks:
        if isinstance(entry, str):
            ax.add_patch(Rectangle((left, top), right - left, row_height, fc="#F0F6FA", ec="none"))
            ax.text(group_x, top + row_height / 2, entry, color="#205D91", fontsize=8.8,
                    weight="bold", va="center")
            continue
        labels, descriptors, unique, combined = entry
        for x, lines, family, size in [
            (group_x, labels, "DejaVu Sans", 8.6), (names_x, descriptors, "DejaVu Sans Mono", 8.1),
        ]:
            for index, line in enumerate(lines):
                ax.text(x, top + 12 + 12 * index, line, color=INK,
                        fontfamily=family, fontsize=size, va="center")
        for x, count in [(unique_x, unique), (combined_x, combined)]:
            ax.text(x, top + 12, count, ha="center", va="center", color=INK, fontsize=8.9)
        ax.hlines(top + row_height, left, right, color=GRID, linewidth=.55)

    ax.text(left, y + 13,
            "In the combined representation, the mean and absolute difference of each descriptor",
            color=MUTED, fontsize=8.8, va="center")
    ax.text(left, y + 26,
            "were assigned to the same group. Each unique descriptor contributed two features.",
            color=MUTED, fontsize=8.8, va="center")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, facecolor="white")
    plt.close(fig)
    print(output)
