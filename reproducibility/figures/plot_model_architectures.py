"""Draw the historical BSI and GraphMatch-CA architectures."""

import io
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/tmp/paper_graphmatch_mpl")

import cairosvg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as PlotPath
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures"
EXAMPLE = ROOT.parent / (
    "complete examples/double_crystal_pairs/low_similarity/P03372_7NEL_7NFB/example.json"
)
WIDTH, HEIGHT = 518, 700
INK, MUTED, RULE = "#172938", "#465B6A", "#D7E3EA"
BLUE, TEAL = "#205D91", "#11685F"
BLUE_FILL, TEAL_FILL = "#F0F6FA", "#EEF7F4"
BLUE_EDGE, TEAL_EDGE = "#C5DCEA", "#C4DFD6"
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def draw_ligand(smiles, extent, *, fragment=(), facing=0):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("The example pair contains an invalid ligand SMILES")
    rdDepictor.Compute2DCoords(molecule, canonOrient=True)
    anchor = None
    if fragment:
        # Orient the archived radius-two neighborhoods toward one another.
        distances = Chem.GetDistanceMatrix(molecule)
        anchor, = (
            atom for atom, row in enumerate(distances)
            if set(fragment) == {index for index, distance in enumerate(row) if distance <= 2}
        )
        conformer = molecule.GetConformer()
        positions = conformer.GetPositions()
        center = positions.mean(axis=0)
        dx, dy = positions[anchor, :2] - center[:2]
        angle = facing - math.atan2(dy, dx)
        cos_angle, sin_angle = math.cos(angle), math.sin(angle)
        for atom, (x, y, z) in enumerate(positions - center):
            conformer.SetAtomPosition(atom, (cos_angle * x - sin_angle * y,
                                            sin_angle * x + cos_angle * y, z))

    left, top, width, height = extent
    scale = 6
    drawer = rdMolDraw2D.MolDraw2DSVG(width * scale, height * scale)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.padding = .045
    options.bondLineWidth = 4.7 if fragment else 5.7
    options.maxFontSize = 43 if fragment else 54
    options.setAtomPalette({6: (.09, .16, .22), 8: (.64, .15, .18)})
    highlight = (.64, .83, .77)
    bonds = [bond.GetIdx() for bond in molecule.GetBonds()
             if bond.GetBeginAtomIdx() in fragment and bond.GetEndAtomIdx() in fragment]
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, molecule, highlightAtoms=list(fragment), highlightBonds=bonds,
        highlightAtomColors={atom: highlight for atom in fragment},
        highlightBondColors={bond: highlight for bond in bonds},
    )
    position = None
    if anchor is not None:
        point = drawer.GetDrawCoords(anchor)
        position = (left + point.x / scale, top + point.y / scale)
    drawer.FinishDrawing()
    drawing = ET.fromstring(drawer.GetDrawingText())
    drawing.attrib.update(x=str(left), y=str(top), width=str(width), height=str(height))
    drawing.set("viewBox", f"0 0 {width * scale} {height * scale}")
    return drawing, position


def export(figure, drawings, output):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="svg", facecolor="white")
    plt.close(figure)
    document = ET.fromstring(buffer.getvalue())
    document.extend(drawings)
    source = ET.tostring(document, encoding="utf-8", xml_declaration=True)
    stem = output / "Figure_S_model_architectures"
    stem.with_suffix(".svg").write_bytes(source)
    cairosvg.svg2pdf(bytestring=source, write_to=str(stem.with_suffix(".pdf")))
    with Image.open(io.BytesIO(cairosvg.svg2png(bytestring=source, dpi=600))) as raster:
        raster.save(stem.with_suffix(".png"), dpi=(600, 600))


def draw(example, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "svg.fonttype": "none",
    })
    figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = figure.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    def label(x, y, value, *, size=9, color=INK, weight="normal", ha="center"):
        ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
                ha=ha, va="center", zorder=4)

    def card(left, top, width, height, fill="#F6F8FA", edge=RULE):
        ax.add_patch(FancyBboxPatch(
            (left, top), width, height, boxstyle="round,pad=0,rounding_size=4.5",
            facecolor=fill, edgecolor=edge, linewidth=.8, zorder=2,
        ))

    def line(xs, ys, color=MUTED):
        ax.plot(xs, ys, color=color, lw=1, zorder=1, solid_capstyle="round")

    def arrow(start, end, color=MUTED, scale=10):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=scale, linewidth=1,
            color=color, shrinkA=0, shrinkB=0, zorder=3,
        ))

    def panel(y, letter, title):
        label(18, y, letter, size=13, weight="bold", ha="left")
        label(41, y, title, size=11.5, weight="bold", ha="left")
        ax.hlines(y + 15, 18, 500, colors=RULE, lw=.8)

    panel(20, "A", "Historical BSI")
    steps = [
        ("Morgan fingerprints", "1,024 bits · radius 2"),
        ("Sum fingerprints", r"$f_A + f_B$"),
        ("Prediction MLP", "512 → 256 → 128 → 64 → 1"),
        ("Pair score", r"$p = \mathrm{sigmoid}(z)$"),
    ]
    for x, (title, detail) in zip((18, 142, 266, 390), steps):
        card(x, 48, 110, 51)
        label(x + 55, 66, title, size=8.8, weight="semibold")
        label(x + 55, 83, detail, size=7.5, color=MUTED)
    for x in (128, 252, 376):
        arrow((x + 2, 73.5), (x + 12, 73.5), scale=8)

    panel(127, "B", "GraphMatch-CA")
    example = json.loads(example.read_text())
    ligands = example["pair"]
    drawings = []
    for center_x, name, side in [(141, "Ligand A", "query"), (377, "Ligand B", "candidate")]:
        label(center_x, 162, name, size=9.7, weight="semibold")
        drawing, _ = draw_ligand(ligands[f"{side}_smiles"], (center_x - 74, 176, 148, 58))
        drawings.append(drawing)
        arrow((center_x, 236), (center_x, 252))

    card(72, 255, 374, 44)
    label(259, 270, "Shared molecular encoder", size=10.3, weight="bold")
    label(259, 285, "Directed message passing · depth 3 · 128 features per atom",
          size=8.1, color=MUTED)
    arrow((259, 301), (259, 315))
    label(259, 325, r"Atom embeddings $H_A$ and $H_B$", size=9.7, weight="semibold")

    global_x, local_x = 134, 384
    line([global_x, local_x], [345, 345])
    line([259, 259], [334, 345])
    arrow((global_x, 345), (global_x, 359), BLUE)
    arrow((local_x, 345), (local_x, 359), TEAL)
    card(18, 362, 232, 239, BLUE_FILL, BLUE_EDGE)
    card(268, 362, 232, 239, TEAL_FILL, TEAL_EDGE)

    label(global_x, 378, "Whole-molecule comparison", size=10, color=BLUE, weight="bold")
    label(global_x, 429, "Pool atom embeddings", size=8.9, weight="semibold")
    label(global_x, 443, "Mean pool within each ligand", size=8, color=MUTED)
    arrow((global_x, 457), (global_x, 492), BLUE, scale=9)
    label(global_x, 507, "Compare pooled embeddings", size=8.9, weight="semibold")
    label(global_x, 521, "Sum · absolute difference · elementwise product",
          size=7.8, color=MUTED)

    label(local_x, 378, "Local comparison", size=10, color=TEAL, weight="bold")
    label(local_x, 401, "Residual cross-attention", size=8.9, weight="semibold")
    label(local_x, 414, r"$q=h+Wh$  ·  masked softmax in both directions",
          size=7.8, color=MUTED)

    card(274, 426, 220, 77, "#FFFFFF", TEAL_EDGE)
    anchors = []
    for side, left, facing in [("query", 280, 0), ("candidate", 396, math.pi)]:
        drawing, anchor = draw_ligand(
            ligands[f"{side}_smiles"], (left, 429, 92, 53),
            fragment=example["selected"]["atoms"][side], facing=facing,
        )
        drawings.append(drawing)
        anchors.append(anchor)
    (x_a, y_a), (x_b, y_b) = anchors
    connection = PlotPath(
        [(x_a, y_a), (x_a + 3, y_a - 27), (x_b - 3, y_b - 27), (x_b, y_b)],
        [PlotPath.MOVETO, PlotPath.CURVE4, PlotPath.CURVE4, PlotPath.CURVE4],
    )
    ax.add_patch(PathPatch(connection, fc="none", ec=TEAL, lw=1,
                           linestyle=(0, (2, 2)), capstyle="round", zorder=3))
    for x, y in anchors:
        drawings.append(ET.Element(f"{{{SVG}}}circle", {
            "cx": str(x), "cy": str(y), "r": "1.6", "fill": "white",
            "stroke": TEAL, "stroke-width": "0.7",
        }))
    label(local_x, 491, "Attention-linked subgraphs (example)", size=7.8, color=TEAL)

    arrow((local_x, 506), (local_x, 516), TEAL, scale=8)
    label(local_x, 527, "Compare atoms with partner context", size=8.9, weight="semibold")
    label(local_x, 540, r"$[h,\,c,\,|h-c|,\,h\odot c]$  →  128 features", size=8, color=MUTED)
    arrow((local_x, 550), (local_x, 562), TEAL, scale=8)
    label(local_x, 574, "Pool and compare local matches", size=8.9, weight="semibold")
    label(local_x, 587, "Mean pool by ligand, then compare symmetrically", size=7.8, color=MUTED)

    line([global_x, global_x, 259], [601, 616, 616], BLUE)
    line([local_x, local_x, 259], [601, 616, 616], TEAL)
    arrow((259, 616), (259, 630))
    card(87, 633, 344, 49)
    label(259, 650, "Combine both comparisons to score the pair", size=10, weight="bold")
    label(259, 667, r"MLP 768 → 128 → 64 → 1  ·  $p = \mathrm{sigmoid}(z)$",
          size=8.4, color=MUTED)
    export(figure, drawings, output)
