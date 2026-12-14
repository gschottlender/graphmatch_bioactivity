"""Render Figure 4 and Figures S8–S9 from recomputed contact statistics."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle


INK = '#172938'
MUTED = '#526470'
SPARSE = '#EDF0F3'
LOW = '#A74921'
HIGH = '#17588C'
PALETTE = LinearSegmentedColormap.from_list('contact_enrichment', [
    LOW, '#E7A47D', '#FFFDFC', '#8DBBDC', HIGH,
])
TARGETS = {
    'P29274': 'ADORA2A', 'P24941': 'CDK2', 'P28482': 'ERK2', 'P49841': 'GSK3β',
    'Q16539': 'p38α', 'P00734': 'Thrombin', 'P00742': 'F10', 'P03372': 'ESR1',
    'P37231': 'PPARγ', 'P51449': 'RORγ',
}
CONTACTS = {'hbond': 'H-bond', 'pi_stacking': 'π stacking', 'hydrophobic': 'Hydrophobic', 'ionic': 'Ionic'}


def plot(results, ranking):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(7.18, 4.05))
    fig.text(.039, .947, 'Protein–ligand contacts per fragment', fontsize=13, weight='bold')
    ranking_label = ('Mean attention–occlusion rank (50/50)' if ranking == 'mean_rank'
                     else f'{ranking.capitalize()}-only fragment ranking')
    subtitle = f'HRF / LRF mean contact counts · {ranking_label}'
    fig.text(.039, .895, subtitle, fontsize=8.5, color=MUTED)
    ax = fig.add_axes([.039, .24, .922, .60])
    ax.set(xlim=(-2.42, 4), ylim=(len(TARGETS), -.78))
    ax.set_axis_off()
    ax.text(-2.34, -.38, 'Pfam', fontsize=8, weight='bold', va='center')
    ax.text(-1.37, -.38, 'Target', fontsize=8, weight='bold', va='center')
    ax.text(-.23, -.38, 'n', fontsize=8, weight='bold', va='center', ha='center')
    for j, label in enumerate(CONTACTS.values()):
        ax.text(j + .5, -.38, label, fontsize=8.2, weight='bold', va='center', ha='center')

    families = results.groupby('protein').family.first().reindex(TARGETS).tolist()
    edges = [0, *(i for i in range(1, len(families)) if families[i] != families[i - 1]), len(families)]
    for start, end in zip(edges, edges[1:]):
        ax.add_patch(Rectangle((-2.42, start), .93, end - start, linewidth=0, facecolor='#F2F5F7'))
        ax.text(-2.34, (start + end) / 2, families[start], va='center', fontsize=7.8, color=MUTED, weight='semibold')

    norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
    counts = results.groupby('protein').n_ligands.first()
    for i, (protein, target) in enumerate(TARGETS.items()):
        ax.text(-1.37, i + .5, target, va='center', fontsize=8.4)
        ax.text(-.23, i + .5, counts.loc[protein], va='center', ha='center', fontsize=8, color=MUTED)
        for j, kind in enumerate(CONTACTS):
            row = results.loc[(protein, kind)]
            ratio = row.hh_over_ll
            significant = row.p_holm <= .05
            if np.isfinite(ratio):
                score = np.log2(ratio) if ratio > 0 else -np.inf
                fill = PALETTE(norm(np.clip(score, -2, 2)))
                label = f'{ratio:.2f}×'
                dark = np.dot(fill[:3], [.2126, .7152, .0722]) < .48
            else:
                fill, dark = SPARSE, False
                label = 'LRF = 0' if np.isposinf(ratio) else '—'
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=fill, edgecolor='white', linewidth=.65))
            ax.text(j + .5, i + .5, label + ('*' if significant else ''), va='center', ha='center',
                    fontsize=8.9, weight='bold' if significant else 'normal', color='white' if dark else INK)
    ax.hlines(edges, -2.42, 4, color='#B7C5CE', linewidth=.62, zorder=4)

    color_ax = fig.add_axes([.25, .168, .50, .022])
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=PALETTE), cax=color_ax,
                            orientation='horizontal', ticks=[-2, -1, 0, 1, 2])
    colorbar.set_ticklabels(['≤0.25×', '0.5×', '1×', '2×', '≥4×'])
    colorbar.outline.set_visible(False)
    colorbar.solids.set_edgecolor('face')
    colorbar.ax.tick_params(labelsize=7.2, length=2, pad=2)
    fig.text(.227, .179, 'More contacts in LRF', fontsize=7.5, color=LOW, weight='semibold',
             ha='right', va='center')
    fig.text(.773, .179, 'More contacts in HRF', fontsize=7.5, color=HIGH, weight='semibold',
             ha='left', va='center')
    fig.text(.04, .079, '* Significant difference between HRF and LRF (Holm-adjusted P ≤ 0.05).',
             fontsize=7.3, color=MUTED)
    fig.text(.04, .039, 'n = number of ligands with at least one matched HRF–LRF fragment pair.',
             fontsize=7.3, color=MUTED)
    return fig


def draw(source, destination):
    figures = {
        'mean_rank': destination / 'Figure_4',
        'attention': destination / 'supplement' / 'Figure_S8',
        'occlusion': destination / 'supplement' / 'Figure_S9',
    }
    expected = {(protein, kind) for protein in TARGETS for kind in CONTACTS}
    for ranking, stem in figures.items():
        results = pd.read_csv(source / ranking / 'statistics.tsv', sep='\t').set_index(['protein', 'kind'])
        if not results.index.is_unique or set(results.index) != expected:
            raise ValueError(f'Unexpected target/contact combinations for {ranking}')
        if not results.groupby('protein').n_ligands.nunique(dropna=False).eq(1).all():
            raise ValueError(f'Inconsistent ligand counts across contact types for {ranking}')
        stem.parent.mkdir(parents=True, exist_ok=True)
        with plt.rc_context():
            figure = plot(results, ranking)
            try:
                for extension in ('.pdf', '.svg', '.png'):
                    figure.savefig(stem.with_suffix(extension), dpi=600, facecolor='white')
            finally:
                plt.close(figure)
