"""Draw the DRD2 example with the original fragment atom sets and both rankings."""

import argparse
from io import BytesIO
import itertools
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cairosvg
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


ROOT = Path(__file__).resolve().parents[1]
PAIR = 'test:P14416:S:004291'
STEM = 'Figure_2_attention_occlusion_example_DRD2'
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
WIDTH, HEIGHT = 1000, 630
WIDTH_IN = 7.18
INK = '#172938'
MUTED = '#526470'
COLORS = {1: '#0D737D', 2: '#A34D21', 3: '#674597'}
HIGHLIGHTS = {1: '#8BD3D4', 2: '#F2B682', 3: '#C5ACE8'}


def element(parent, tag, **attributes):
    return ET.SubElement(parent, f'{{{SVG}}}{tag}', {
        key.replace('_', '-'): str(value) for key, value in attributes.items()})


def label(parent, x, y, value, *, size=17, fill=INK, weight='normal', anchor='start'):
    element(parent, 'text', x=x, y=y, font_size=size, fill=fill,
            font_weight=weight, text_anchor=anchor).text = str(value)


def badge(parent, x, y, fragment, radius=13):
    element(parent, 'circle', cx=x, cy=y, r=radius, fill=COLORS[fragment], stroke='white', stroke_width=1.8)
    label(parent, x, y + 5, fragment, size=14, fill='white', weight='bold', anchor='middle')


def rgb(color):
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def load_pair(relations):
    columns = ['familia', 'uniprot', 'pair_id', 'label', 'label_prediction', 'score', 'selection_threshold',
               'whole_molecule_tanimoto', 'canonical_smiles_1', 'canonical_smiles_2', 'molecule_atom_count_a',
               'molecule_atom_count_b', 'molecule_1_id', 'molecule_2_id', 'fragment_rank', 'atoms_a_json',
               'atoms_b_json', 'attention_enrichment', 'delta_both_logit_recomputed', 'null_delta_median',
               'occlusion_excess_vs_matched', 'controls_valid']
    relation = pd.read_parquet(relations, columns=columns,
                               filters=[('pair_id', '==', PAIR)])
    relation = relation.sort_values('fragment_rank').reset_index(drop=True)
    assert relation.uniprot.eq('P14416').all() and relation.fragment_rank.tolist() == [1, 2, 3]
    assert relation.label.eq(1).all() and relation.label_prediction.eq(1).all()
    assert relation.score.ge(relation.selection_threshold).all() and relation.controls_valid.eq(100).all()
    assert relation.attention_enrichment.is_monotonic_decreasing
    relation['occlusion_rank'] = relation.occlusion_excess_vs_matched.rank(ascending=False).astype(int)
    assert relation.occlusion_rank.tolist() == [1, 3, 2]
    for row in relation.itertuples():
        assert abs(row.delta_both_logit_recomputed - row.null_delta_median - row.occlusion_excess_vs_matched) < 1e-5
    return relation


def draw_ligand(parent, relation, ligand_index, x, y, offsets):
    side = ('a', 'b')[ligand_index - 1]
    molecule = Chem.MolFromSmiles(relation[f'canonical_smiles_{ligand_index}'].iat[0])
    assert molecule is not None and molecule.GetNumAtoms() == relation[f'molecule_atom_count_{side}'].iat[0]
    rdDepictor.Compute2DCoords(molecule)
    fragment_atoms = {row.fragment_rank: set(json.loads(getattr(row, f'atoms_{side}_json')))
                      for row in relation.itertuples()}
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(fragment_atoms.values(), 2))
    colors, bonds = {}, {}
    for rank, atoms in fragment_atoms.items():
        assert 0 <= min(atoms) <= max(atoms) < molecule.GetNumAtoms()
        color = rgb(HIGHLIGHTS[rank])
        colors.update(dict.fromkeys(atoms, color))
        bonds.update({b.GetIdx(): color for b in molecule.GetBonds()
                      if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms})

    drawer = rdMolDraw2D.MolDraw2DSVG(450, 194)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.bondLineWidth = 1.8
    options.minFontSize = 13
    options.maxFontSize = 18
    options.padding = .095
    options.continuousHighlight = True
    options.highlightBondWidthMultiplier = 10
    drawer.DrawMolecule(molecule, highlightAtoms=list(colors), highlightAtomColors=colors,
                        highlightBonds=list(bonds), highlightBondColors=bonds,
                        highlightAtomRadii=dict.fromkeys(colors, .25))
    positions = {i: drawer.GetDrawCoords(i) for i in colors}
    drawer.FinishDrawing()
    drawing = ET.fromstring(drawer.GetDrawingText())
    drawing.set('x', str(x))
    drawing.set('y', str(y))
    drawing.set('overflow', 'visible')
    parent.append(drawing)

    for rank, atoms in fragment_atoms.items():
        center_x = sum(positions[i].x for i in atoms) / len(atoms)
        center_y = sum(positions[i].y for i in atoms) / len(atoms)
        dx, dy = offsets[rank]
        tag_x, tag_y = center_x + dx, center_y + dy
        nearest = min(atoms, key=lambda i: (positions[i].x - tag_x)**2 + (positions[i].y - tag_y)**2)
        endpoint = positions[nearest]
        element(parent, 'line', x1=x + tag_x, y1=y + tag_y, x2=x + endpoint.x, y2=y + endpoint.y,
                stroke=COLORS[rank], stroke_width=1.2, stroke_linecap='round')
        badge(parent, x + tag_x, y + tag_y, rank)


def figure(relation):
    root = ET.Element(f'{{{SVG}}}svg', width=f'{WIDTH_IN}in', height=f'{WIDTH_IN * HEIGHT/WIDTH}in',
                      viewBox=f'0 0 {WIDTH} {HEIGHT}', attrib={'font-family': 'DejaVu Sans, sans-serif'})
    element(root, 'rect', x=0, y=0, width=WIDTH, height=HEIGHT, fill='white')
    row = relation.iloc[0]
    label(root, 36, 43, 'A', weight='bold', size=22)
    label(root, 66, 43, 'Corresponding fragments in a DRD2 ligand pair', weight='bold', size=22)
    label(root, 66, 72, f'Held-out positive pair  ·  Tanimoto {row.whole_molecule_tanimoto:.3f}  ·  GraphMatch-CA {row.score:.3f}',
          fill=MUTED, size=16)
    for i, x, name, offsets in [
        (1, 34, 'Ligand A', {1: (6, -44), 2: (-24, 39), 3: (-11, -51)}),
        (2, 516, 'Ligand B', {1: (5, -44), 2: (-25, 40), 3: (12, -37)}),
    ]:
        label(root, x + 225, 115, name, size=18, anchor='middle', weight='bold')
        draw_ligand(root, relation, i, x, 122, offsets)

    element(root, 'line', x1=36, y1=325, x2=964, y2=325, stroke='#DCE5EA', stroke_width=1.3)
    label(root, 36, 363, 'B', weight='bold', size=22)
    label(root, 66, 363, 'Ranking of the three correspondences', weight='bold', size=22)

    rank_rows = [464, 512, 560]
    label(root, 66, 423, 'Rank', size=15, fill=MUTED, anchor='middle')
    for rank, y in enumerate(rank_rows, 1):
        label(root, 66, y + 6, rank, size=18, weight='bold', anchor='middle')

    for sort_key, x, title, units in [
        ('attention_enrichment', 112, 'Cross-attention', 'Relative to uniform attention'),
        ('occlusion_excess_vs_matched', 548, 'Adjusted occlusion', 'Logit drop beyond matched controls'),
    ]:
        label(root, x + 16, 405, title, size=18, weight='bold')
        label(root, x + 16, 428, units, size=15, fill=MUTED)
        order = relation.sort_values(sort_key, ascending=False)
        for rank, (y, match) in enumerate(zip(rank_rows, order.itertuples()), 1):
            fragment = match.fragment_rank
            value = getattr(match, sort_key)
            element(root, 'rect', x=x, y=y - 20, width=416, height=40, rx=6,
                    fill='#E9F4F4' if rank == 1 else '#F3F6F8')
            badge(root, x + 27, y, fragment, radius=12)
            label(root, x + 51, y + 6, f'Correspondence {fragment}', size=17,
                  weight='bold' if rank == 1 else 'normal')
            text = f'{value:.2f}×' if sort_key == 'attention_enrichment' else f'{value:+.2f}'
            label(root, x + 395, y + 6, text, size=18,
                  weight='bold' if rank == 1 else 'normal', anchor='end')

    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def main(output, relations):
    relation = load_pair(relations)
    result = figure(relation)
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{STEM}.svg').write_bytes(result)
    cairosvg.svg2pdf(bytestring=result, write_to=str(output / f'{STEM}.pdf'))
    png = cairosvg.svg2png(bytestring=result, dpi=600)
    with Image.open(BytesIO(png)) as image:
        image.save(output / f'{STEM}.png', dpi=(600, 600))
