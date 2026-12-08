"""Draw the supplementary figure from the archived joint anchor analysis."""

from collections import Counter
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cairosvg
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from .plot_attention_occlusion_example import INK, MUTED, SVG, element, label, rgb


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
STEM = 'Supplementary_figure_anchor_recurrence'
EXAMPLE_TARGET = ('PF00069', 'P24941', 'CDK2')
WIDTH, HEIGHT, WIDTH_IN = 1000, 1140, 7.18
GRID = '#DCE5EA'
RECURRENT = '#7FCFC6'
VARIANT = '#F2B767'
FAMILIES = {
    'PF00001': ('Rhodopsin-like GPCRs', '#0072B2'),
    'PF00067': ('Cytochrome P450s', '#A86100'),
    'PF00069': ('Protein kinases', '#007D61'),
    'PF00089': ('Trypsin-like proteases', '#9A537D'),
    'PF00104': ('Nuclear receptors', '#B14A22'),
}
TARGET_NAMES = {
    'P49841': 'GSK3β', 'P28482': 'ERK2', 'Q16539': 'p38α', 'P51449': 'RORγ',
    'P04150': 'NR3C1', 'P28223': 'HTR2A', 'P21554': 'CNR1', 'P00742': 'F10',
    'P00734': 'F2', 'P03952': 'KLKB1', 'P00746': 'CFD',
}


def atoms(value):
    return frozenset(json.loads(value))


def jaccard(a, b):
    return len(a & b) / len(a | b)


def load_example(anchors, pairs, target, relations):
    candidates = anchors.loc[
        anchors.uniprot.eq(target) & anchors.robust_consensus
        & anchors.n_tp_partners.eq(4) & anchors.n_partner_scaffolds.eq(4)
    ].set_index('anchor_id')
    examples = []
    for anchor_id, group in pairs.loc[pairs.anchor_id.isin(candidates.index)].groupby('anchor_id'):
        masks = Counter(group.joint_anchor_atoms_json.map(atoms))
        if sorted(masks.values()) == [1, 3]:
            (reference, _), (variant, _) = masks.most_common()
            examples.append((len(reference ^ variant), anchor_id, reference, group.copy()))
    _, anchor_id, reference, example = min(examples, key=lambda option: option[:2])
    anchor = candidates.loc[anchor_id]
    assert atoms(anchor.joint_consensus_atoms_json) == reference

    relation = pd.read_parquet(relations,
                               filters=[('uniprot', '==', target)])
    example = example.merge(relation, left_on=['pair_id', 'joint_fragment_rank'],
                            right_on=['pair_id', 'fragment_rank'], validate='one_to_one',
                            suffixes=('', '_source'))
    assert len(example) == 4 and example.partner_id.nunique() == 4
    assert example.label.eq(1).all() and example.label_prediction.eq(1).all()
    assert example.score.ge(example.selection_threshold).all()
    assert example.whole_molecule_tanimoto.lt(.4).all()
    np.testing.assert_allclose(example.score, example.score_source)
    np.testing.assert_allclose(example.joint_attention_enrichment, example.attention_enrichment)
    np.testing.assert_allclose(example.joint_occlusion_excess_vs_matched, example.occlusion_excess_vs_matched)
    for row in example.itertuples():
        if row.molecule_1_id == anchor_id:
            i, j, a, b = 1, 2, row.atoms_a_json, row.atoms_b_json
        else:
            i, j, a, b = 2, 1, row.atoms_b_json, row.atoms_a_json
        assert getattr(row, f'molecule_{i}_id') == anchor_id
        assert getattr(row, f'molecule_{j}_id') == row.partner_id
        assert atoms(a) == atoms(row.joint_anchor_atoms_json)
        assert atoms(b) == atoms(row.joint_partner_atoms_json)
        example.loc[row.Index, 'anchor_smiles'] = getattr(row, f'canonical_smiles_{i}')
        example.loc[row.Index, 'partner_smiles'] = getattr(row, f'canonical_smiles_{j}')
    assert example.anchor_smiles.nunique() == 1
    example['jaccard_vs_consensus'] = example.joint_anchor_atoms_json.map(lambda s: jaccard(atoms(s), reference))
    overlaps = [jaccard(a, b) for a, b in combinations(example.joint_anchor_atoms_json.map(atoms), 2)]
    np.testing.assert_allclose(np.mean(overlaps), anchor.joint_mean_pairwise_jaccard)
    np.testing.assert_allclose(np.mean(overlaps), anchor.joint_cross_scaffold_mean_jaccard)
    return example.sort_values(['jaccard_vs_consensus', 'score', 'pair_id'], ascending=[False, False, True])


def load_targets(anchors, panel):
    keys = ['familia', 'uniprot']
    targets = anchors.groupby(keys, as_index=False).agg(
        n_anchors=('anchor_id', 'size'),
        median_pairwise_jaccard=('joint_mean_pairwise_jaccard', 'median'),
    )
    panel = panel[[*keys, 'proteina']]
    targets = targets.merge(panel, on=keys, validate='one_to_one').sort_values(keys)
    targets['target'] = [TARGET_NAMES.get(r.uniprot, r.proteina) for r in targets.itertuples()]
    assert len(anchors) == 345 and anchors.robust_consensus.sum() == 260
    assert len(targets) == 24 and targets.familia.nunique() == 5
    return targets.drop(columns='proteina')


def molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError('Cannot parse an original figure ligand')
    rdDepictor.Compute2DCoords(mol)
    return mol


def draw_molecule(parent, mol, selected, x, y, color):
    assert selected and 0 <= min(selected) <= max(selected) < mol.GetNumAtoms()
    color = rgb(color)
    bonds = [bond.GetIdx() for bond in mol.GetBonds()
             if bond.GetBeginAtomIdx() in selected and bond.GetEndAtomIdx() in selected]
    drawer = rdMolDraw2D.MolDraw2DSVG(252, 80)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.padding = .075
    options.bondLineWidth = 1.65
    options.minFontSize = 10
    options.maxFontSize = 15
    options.continuousHighlight = True
    options.highlightBondWidthMultiplier = 18
    options.useBWAtomPalette()
    drawer.DrawMolecule(mol, highlightAtoms=sorted(selected), highlightAtomColors=dict.fromkeys(selected, color),
                        highlightBonds=bonds, highlightBondColors=dict.fromkeys(bonds, color),
                        highlightAtomRadii=dict.fromkeys(selected, .38))
    drawer.FinishDrawing()
    drawing = ET.fromstring(drawer.GetDrawingText())
    drawing.set('x', str(x))
    drawing.set('y', str(y))
    parent.append(drawing)


def panel_a(root, example, target_name):
    label(root, 31, 32, 'A', size=24, weight='bold')
    label(root, 65, 32, f'Fragment recurrence across {target_name} ligands', size=22, weight='bold')
    label(root, 65, 56, 'One fixed anchor, four correctly predicted positive pairs with distinct partner scaffolds',
          size=15, fill=MUTED)
    for x, title in [(66, 'Pair'), (237, 'Anchor ligand'), (502, 'Partner ligand'),
                     (689, 'Attention'), (808, 'Occlusion excess'), (926, 'Jaccard¹')]:
        label(root, x, 86, title, size=14, weight='bold', anchor='middle')
    anchor = molecule(example.anchor_smiles.iat[0])
    for number, row in enumerate(example.itertuples(), 1):
        y = 94 + (number - 1) * 82
        changed = row.jaccard_vs_consensus < 1
        element(root, 'rect', x=31, y=y, width=938, height=80, rx=5,
                fill='#FCF6EB' if changed else '#F3F7F8')
        label(root, 66, y + 46, number, size=17, anchor='middle', weight='bold')
        color = VARIANT if changed else RECURRENT
        draw_molecule(root, anchor, atoms(row.joint_anchor_atoms_json), 111, y, color)
        draw_molecule(root, molecule(row.partner_smiles), atoms(row.joint_partner_atoms_json), 376, y, color)
        label(root, 689, y + 46, f'{row.joint_attention_enrichment:.1f}×', size=16, anchor='middle')
        label(root, 808, y + 46, f'{row.joint_occlusion_excess_vs_matched:+.2f}', size=16, anchor='middle')
        label(root, 926, y + 46, f'{row.jaccard_vs_consensus:.2f}', size=16, anchor='middle',
              weight='bold', fill='#884809' if changed else INK)
    for x, color, text in [(32, RECURRENT, 'Pairs 1–3 · Recurrent anchor fragment'),
                           (329, VARIANT, 'Pair 4 · Variant anchor fragment')]:
        element(root, 'rect', x=x, y=437, width=14, height=14, rx=3, fill=color)
        label(root, x + 20, 449, text, size=14, fill=MUTED)
    label(root, 603, 449, '¹ Overlap with the recurrent anchor fragment', size=14, fill=MUTED)


def panel_b(root, targets):
    element(root, 'line', x1=31, x2=969, y1=469, y2=469, stroke=GRID, stroke_width=1.3)
    label(root, 31, 501, 'B', size=24, weight='bold')
    label(root, 65, 501, 'Median anchor-fragment overlap by target', size=22, weight='bold')
    label(root, 65, 525, '345 eligible anchors across 24 targets and five Pfam families', size=15, fill=MUTED)
    for x, text in [(31, 'Pfam family'), (235, 'Target'), (852, 'Median'), (932, 'Anchors')]:
        label(root, x, 554, text, size=14, weight='bold', anchor='middle' if x > 800 else 'start')
    x0, x1 = 348, 803
    y = 563
    blocks = []
    for pfam, group in targets.groupby('familia'):
        family_name, color = FAMILIES[pfam]
        rows = list(group.itertuples())
        blocks.append((y, family_name, pfam, color, rows))
        element(root, 'rect', x=31, y=y, width=938, height=20 * len(rows), rx=4, fill='#F4F7F8')
        y += 20 * len(rows) + 6
    axis_bottom = y - 6
    for tick in (0, .25, .50, .75, 1):
        x = x0 + (x1 - x0) * tick
        element(root, 'line', x1=x, x2=x, y1=563, y2=axis_bottom, stroke='#D7E0E5', stroke_width=1)
        label(root, x, axis_bottom + 21, f'{tick:g}', size=14, anchor='middle', fill=MUTED)
    for top, family_name, pfam, color, rows in blocks:
        middle = top + 10 * len(rows)
        label(root, 42, middle - 3, family_name, size=14, weight='bold', fill=color)
        label(root, 42, middle + 16, pfam, size=13, fill=MUTED)
        for index, row in enumerate(rows):
            y = top + 10 + 20 * index
            x = x0 + (x1 - x0) * row.median_pairwise_jaccard
            label(root, 235, y + 5, row.target, size=15)
            element(root, 'line', x1=x0, x2=x, y1=y, y2=y, stroke=color, stroke_width=1.9, opacity=.5)
            element(root, 'circle', cx=x, cy=y, r=4.6, fill=color, stroke='white', stroke_width=.8)
            label(root, 852, y + 5, f'{row.median_pairwise_jaccard:.2f}', size=15, anchor='middle')
            label(root, 932, y + 5, row.n_anchors, size=15, fill=MUTED, anchor='middle')
    label(root, (x0 + x1) / 2, axis_bottom + 47, 'Median Jaccard overlap across anchors', size=16, anchor='middle')


def main(anchors, pairs, panel, output, relations):
    _, target, target_name = EXAMPLE_TARGET
    example = load_example(anchors, pairs, target, relations)
    targets = load_targets(anchors, panel)
    root = ET.Element(f'{{{SVG}}}svg', width=f'{WIDTH_IN}in', height=f'{WIDTH_IN * HEIGHT / WIDTH}in',
                      viewBox=f'0 0 {WIDTH} {HEIGHT}', attrib={'font-family': 'DejaVu Sans, sans-serif'})
    element(root, 'rect', x=0, y=0, width=WIDTH, height=HEIGHT, fill='white')
    panel_a(root, example, target_name)
    panel_b(root, targets)
    svg = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{STEM}.svg').write_bytes(svg)
    cairosvg.svg2pdf(bytestring=svg, write_to=str(output / f'{STEM}.pdf'))
    with Image.open(BytesIO(cairosvg.svg2png(bytestring=svg, dpi=600))) as image:
        image.save(output / f'{STEM}.png', dpi=(600, 600))
    targets.to_csv(output / 'figure_s_anchor_jaccard_by_target.tsv', sep='\t', index=False)
    columns = ['pair_id', 'anchor_id', 'partner_id', 'joint_fragment_rank', 'joint_anchor_atoms_json',
               'joint_partner_atoms_json', 'joint_attention_enrichment', 'joint_occlusion_excess_vs_matched',
               'joint_selection_score', 'jaccard_vs_consensus']
    example[columns].rename_axis(None).to_csv(output / 'figure_s_anchor_example.tsv', sep='\t', index=False)
