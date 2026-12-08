"""Render Supplementary Table S1 as a publication figure."""

import os
from itertools import groupby
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paper_graphmatch_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "manuscript" / "supplement.md"
OUTPUT = ROOT / "figures" / "supplement" / "Table_S1_evaluation_panel.png"
INK, MUTED, GRID = "#172938", "#536472", "#DCE5EA"
FLAG_INK, FLAG_FILL = "#873E2C", "#FAF0EB"


def main(source, output):
    section = source.read_text().split("## 1.1. Evaluation panel", 1)[1].split("\n## ", 1)[0]
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("|")
    ][2:]
    groups = [
        (family, list(targets))
        for family, targets in groupby(rows, key=lambda row: tuple(row[:2]))
    ]

    width = 510
    row_height = 17
    table_top = 67
    table_bottom = table_top + len(rows) * row_height
    height = table_bottom + 31
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    left, target_x, accession_x, right = 20, 184, 424, 490
    ax.text(left, 21, "Evaluation panel", color=INK, fontsize=14,
            fontweight="bold", va="center")
    ax.text(left, 39, f"{len(rows)} targets across {len(groups)} Pfam families",
            color=MUTED, fontsize=9.8, va="center")
    ax.add_patch(Rectangle((left, 49), right - left, 18, fc="#EBF1F6", ec="none"))
    for x, label in [(left + 8, "Pfam family"), (target_x, "Protein target"),
                     (accession_x, "UniProt")]:
        ax.text(x, 58, label, color=INK, fontsize=9.6, fontweight="bold", va="center")

    top = table_top
    for index, ((pfam, family), targets) in enumerate(groups):
        bottom = top + len(targets) * row_height
        if index % 2 == 0:
            ax.add_patch(Rectangle((left, top), right - left, bottom - top,
                                   fc="#F6F9FB", ec="none"))
        ax.hlines(top, left, right, colors=GRID, linewidth=.7)
        center = (top + bottom) / 2
        ax.text(left + 8, center - 6, family, color=INK, fontsize=9.7,
                fontweight="semibold", va="center")
        ax.text(left + 8, center + 7, pfam, color=MUTED, fontsize=9.2, va="center")
        for row_index, (_, _, target, accession) in enumerate(targets):
            row_top = top + row_index * row_height
            flagged = target.endswith("†")
            if flagged:
                ax.add_patch(Rectangle((target_x - 8, row_top), right - target_x + 8,
                                       row_height, fc=FLAG_FILL, ec="none"))
            color = FLAG_INK if flagged else INK
            y = row_top + row_height / 2
            ax.text(target_x, y, target, color=color, fontsize=9.5, va="center")
            ax.text(accession_x, y, accession, color=color, fontsize=9.5, va="center")
        top = bottom

    ax.hlines(table_bottom, left, right, colors=GRID, linewidth=.7)
    ax.text(left, table_bottom + 14, "† GraphMatch-CA training collapsed for CYP19A1 (P11511).",
            color=FLAG_INK, fontsize=9.2, va="center")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, facecolor="white")
    plt.close(fig)
    print(output)
