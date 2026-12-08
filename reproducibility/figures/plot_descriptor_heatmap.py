"""Plot the reported SHAP group shares and the VSA-only EState validation."""

import os

import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/paper_graphmatch_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


FAMILIES = {
    'PF00001': 'Rhodopsin-like GPCRs',
    'PF00067': 'Cytochrome P450s',
    'PF00069': 'Protein kinases',
    'PF00089': 'Trypsin-like proteases',
    'PF00104': 'Nuclear receptors',
}
GROUPS = ['EState', 'PEOE-VSA', 'BCUT2D', 'SMR-VSA', 'SlogP-VSA']
MODES = ['absdiff', 'mean', 'both']
INK = '#172938'
MUTED = '#526470'


def draw_cells(ax, values, columns, cmap_name, vmax, decimals):
    masked = np.ma.masked_invalid(values)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad('#F0F2F4')
    row_edges = np.arange(values.shape[0] + 1) - .5
    column_edges = np.arange(values.shape[1] + 1) - .5
    ax.set_facecolor('#F0F2F4')
    image = ax.pcolormesh(column_edges, row_edges, masked, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_ylim(row_edges[-1], row_edges[0])
    ax.set_xticks(range(len(columns)), labels=columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(FAMILIES)), labels=[])
    ax.tick_params(axis='both', length=0, labelsize=7.25, pad=6)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isfinite(value):
                rgba = cmap(value / vmax)
                brightness = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                ax.text(j, i, f'{value:.{decimals}f}', ha='center', va='center',
                        fontsize=8.7, weight='semibold' if j == 0 and vmax == 30 else 'normal',
                        color='white' if brightness < .50 else INK)
            else:
                ax.text(j, i, '—', ha='center', va='center', color=MUTED, fontsize=9)
    ax.vlines(column_edges, row_edges[0], row_edges[-1], color='white', lw=1.5)
    ax.hlines(row_edges, column_edges[0], column_edges[-1], color='white', lw=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def plot(shares, validation):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(7.18, 3.20))
    left, right, bottom, height = .224, .704, .30, .415
    ax_a = fig.add_axes([left, bottom, .438, height])
    ax_b = fig.add_axes([right, bottom, .267, height])
    profile = shares.pivot(index='family', columns='group', values='share_percent').reindex(index=list(FAMILIES), columns=GROUPS)
    gap = validation.pivot(index='family', columns='representation', values='median_gap_pp').reindex(index=list(FAMILIES), columns=MODES)
    img_a = draw_cells(ax_a, profile.to_numpy(), ['EState', 'PEOE-\nVSA', 'BCUT2D', 'SMR-\nVSA', 'SlogP-\nVSA'],
                       'Blues', 30, 1)
    img_b = draw_cells(ax_b, gap.to_numpy(), ['Absolute\ndifference', 'Mean', 'Both'], 'PuRd', 12, 1)
    ax_a.set_yticks(range(len(FAMILIES)), labels=list(FAMILIES.values()))
    ax_a.tick_params(axis='y', labelsize=8, pad=8)
    for x, letter, title in [(left, 'A', 'SHAP importance by descriptor group'),
                             (right, 'B', 'EState lead by input')]:
        fig.text(x, .925, letter, fontsize=10.5, weight='bold')
        fig.text(x + .026, .925, title, fontsize=8.6, weight='bold')
    fig.text(left, .853, 'Fine-grained groups in the family profiles', fontsize=7.2, color=MUTED)
    fig.text(right, .853, 'VSA-only EState vs physicochemical', fontsize=6.9, color=MUTED)

    for x, width, label, ticks, image in [
        (left, .438, 'Share of total absolute SHAP (%)', [0, 10, 20, 30], img_a),
        (right, .267, 'Median gap (percentage points)', [0, 4, 8, 12], img_b),
    ]:
        cb_ax = fig.add_axes([x + .005, .177, width - .010, .029])
        bar = fig.colorbar(image, cax=cb_ax, orientation='horizontal', ticks=ticks)
        bar.solids.set_rasterized(False)
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=6.8, length=2, pad=1)
        bar.set_label(label, fontsize=7.3, labelpad=2)
    note = 'Selected groups shown.'
    if profile.isna().any().any() or gap.isna().any().any():
        note += ' Dash indicates a value not reported.'
    fig.text(left, .041, note, fontsize=6.9, color=MUTED)
    return fig
