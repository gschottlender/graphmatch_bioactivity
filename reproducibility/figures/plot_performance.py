"""Draw the global and by-family GraphMatch versus historical BSI figures."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault('MPLCONFIGDIR', '/tmp/paper_graphmatch_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
INK = '#172938'
MUTED = '#536472'
GRID = '#E2E9ED'
COLORS = {'balanced': '#205D91', 'imbalanced': '#9B4926'}
SHADES = {'balanced': '#F1F6FA', 'imbalanced': '#FBF4EF'}
TESTS = [('balanced', 'Balanced (1:1)'), ('imbalanced', 'Imbalanced (1:10)')]
METRICS = [('ef_2pct', 'EF₂%'), ('pr_auc', 'Average precision')]
SCOPES = [('25_all', 'All 25 targets'), ('24_noncollapsed', '24 without collapse')]
FAMILIES = [
    ('PF00001', 'Rhodopsin-like GPCRs'),
    ('PF00067', 'Cytochrome P450s'),
    ('PF00069', 'Protein kinases'),
    ('PF00089', 'Trypsin-like proteases'),
    ('PF00104', 'Nuclear receptors'),
]
MODEL = 'graphmatch_residual_rank'
BOOTSTRAPS = 19_999


def format_delta(value, decimals):
    return f'{value:+.{decimals}f}'.replace('-', '−')


def save(figure, output, name):
    for extension in ('pdf', 'svg', 'png'):
        figure.savefig(output / f'{name}.{extension}', dpi=600, facecolor='white')
    plt.close(figure)


def configure_axis(ax, limits):
    ax.set_xlim(*limits)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, linewidth=.55)
    ax.axvline(0, color=MUTED, linestyle=(0, (2.5, 2.5)), linewidth=.85, zorder=2)
    for side in ('top', 'left', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#A4B1BA')
    ax.tick_params(axis='x', labelsize=7, color='#A4B1BA', labelcolor=INK, length=2, pad=2)


def point(ax, row, y, color, *, filled, marker='o'):
    ax.plot([row.ci95_low, row.ci95_high], [y, y], color=color, lw=1.15, zorder=3)
    ax.plot([row.ci95_low, row.ci95_high], [y, y], '|', color=color,
            markersize=4.2, markeredgewidth=.85, zorder=3)
    ax.plot(row.estimate, y, marker=marker, linestyle='none', markersize=5,
            markeredgecolor=color, markeredgewidth=1.1,
            markerfacecolor=color if filled else 'white', zorder=4)


def draw_global(stats, output):
    fig = plt.figure(figsize=(7.18, 2.76))
    y_limits = (-.55, 3.75)
    rows = [3.05, 2.35, 1.15, .45]
    blocks = [(2.0, 3.7), (.10, 1.80)]
    table = fig.add_axes([.035, .245, .196, .52])
    table.set_ylim(*y_limits)
    table.set_axis_off()
    table.set_title('Test and target set', loc='left', fontsize=8, pad=7, fontweight='semibold')

    for condition_index, (condition, label) in enumerate(TESTS):
        y_high, y_low = rows[2 * condition_index:2 * (condition_index + 1)]
        table.text(.0, y_high + .43, label, fontsize=8, color=COLORS[condition],
                   fontweight='bold', va='center')
        table.text(.06, y_high - .1, SCOPES[0][1], fontsize=7.4, va='center')
        table.text(.06, y_low - .1, SCOPES[1][1], fontsize=7.4, va='center', color=MUTED)

    for idx, (metric, title) in enumerate(METRICS):
        left = (.232, .602)[idx]
        plot = fig.add_axes([left, .245, .193, .52])
        numbers = fig.add_axes([left + .205, .245, .16, .52])
        numbers.set_ylim(*y_limits)
        numbers.set_axis_off()
        x_limits, ticks, decimals = ((-.22, 1.65), [0, .5, 1, 1.5], 2) if idx == 0 else (
            (-.025, .142), [0, .04, .08, .12], 3)
        configure_axis(plot, x_limits)
        plot.set_ylim(*y_limits)
        plot.set_xticks(ticks)
        fig.text(left, .897, 'AB'[idx], fontsize=12, weight='bold', va='baseline')
        fig.text(left + .026, .897, title, fontsize=10.5, weight='bold', va='baseline')
        numbers.set_title('Δ [95% CI]', loc='left', fontsize=7.2, pad=7, color=MUTED)
        for i, (condition, _) in enumerate(TESTS):
            plot.axhspan(*blocks[i], color=SHADES[condition], lw=0, zorder=0)
            for j, (scope, _) in enumerate(SCOPES):
                row = stats.loc[(scope, condition, metric)]
                y = rows[2*i + j] - .1
                point(plot, row, y, COLORS[condition], filled=j == 0)
                label = (f'{format_delta(row.estimate, decimals)} '
                         f'[{format_delta(row.ci95_low, decimals)}, {format_delta(row.ci95_high, decimals)}]')
                numbers.text(0, y, label, fontsize=6.3, va='center', color=INK if j == 0 else MUTED)
    fig.text(.51, .115, 'GraphMatch-CA − historical BSI', fontsize=8.5, ha='center', weight='semibold')
    fig.text(.51, .06, 'Equal weight per family  ·  Pointwise 95% bootstrap intervals  ·  Positive values favor GraphMatch-CA',
             fontsize=7, ha='center', color=MUTED)
    save(fig, output, 'Performance_global_summary')


def family_estimates(deltas, stats):
    records = []
    for (scope, condition, metric, family), group in deltas.groupby(['scope', 'condition', 'metric', 'familia']):
        values = group.delta.to_numpy()
        if not group.uniprot.is_unique or not np.isfinite(values).all():
            raise ValueError(f'Invalid target-level deltas for {scope}, {condition}, {metric}, {family}')
        rng = np.random.default_rng(20261113)
        draws = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        records.append(dict(scope=scope, condition=condition, metric=metric, familia=family,
                            estimate=values.mean(), ci95_low=low, ci95_high=high, proteins=len(values)))
    frame = pd.DataFrame(records)
    means = frame.groupby(['scope', 'condition', 'metric']).estimate.mean()
    np.testing.assert_allclose(means, stats.estimate.reindex(means.index), atol=1e-12)
    global_rows = stats.reset_index().assign(familia='GLOBAL')
    return pd.concat([frame, global_rows[frame.columns]], ignore_index=True)


def draw_families(estimates, output, stem):
    fig = plt.figure(figsize=(7.18, 5.28))
    names = [name for _, name in FAMILIES] + ['Global']
    ids = [family for family, _ in FAMILIES] + ['GLOBAL']
    target_counts = estimates.groupby('familia').proteins.unique()
    if any(len(counts) != 1 for counts in target_counts):
        raise ValueError('Expected the same target count across metrics and tests')
    y_positions = [5.55, 4.47, 3.39, 2.31, 1.23, -.03]
    y_limits = (-.55, 6.06)
    for i, (condition, title) in enumerate(TESTS):
        bottom = (.58, .188)[i]
        fig.text(.027, bottom + .313, title, fontsize=10, weight='bold', color=COLORS[condition])
        labels = fig.add_axes([.027, bottom, .204, .272])
        labels.set_axis_off()
        labels.set_ylim(*y_limits)
        for family, label, y in zip(ids, names, y_positions):
            n_targets = target_counts[family][0]
            labels.text(0, y, f'{label} ({n_targets})', va='center', fontsize=7.75,
                        weight='bold' if family == 'GLOBAL' else 'normal')
        for j, (metric, metric_label) in enumerate(METRICS):
            subset = estimates.loc[estimates.condition.eq(condition) & estimates.metric.eq(metric)]
            selected = subset.set_index('familia', verify_integrity=True)
            ax = fig.add_axes([(.245, .636)[j], bottom, .33, .272])
            low, high = min(0, subset.ci95_low.min()), max(0, subset.ci95_high.max())
            margin = .10 * (high - low)
            configure_axis(ax, (low - margin, high + margin))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_ylim(*y_limits)
            ax.axhspan(-.55, .51, color=SHADES[condition], lw=0, zorder=0)
            for y in [5.01, 3.93, 2.85, 1.77]:
                ax.axhline(y, color=GRID, lw=.55, zorder=0)
            ax.set_title(f'{"ABCD"[2*i+j]}   Δ{metric_label if j == 0 else "AP"}', loc='left',
                         fontsize=9, weight='bold', pad=5)
            for family, y in zip(ids, y_positions):
                marker = 'D' if family == 'GLOBAL' else 'o'
                point(ax, selected.loc[family], y, COLORS[condition], filled=True, marker=marker)
    fig.text(.5, .095, 'GraphMatch-CA − historical BSI  ·  Pointwise 95% bootstrap intervals',
             fontsize=7.9, ha='center')
    fig.text(.5, .057, 'Target counts in parentheses  ·  Diamonds show the global mean with equal weight per family',
             fontsize=7.1, ha='center', color=MUTED)
    save(fig, output, stem)


def render_performance_figures(output, tables=ROOT / 'tables', *, family_only=False):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'text.color': INK})
    stats = pd.read_csv(tables / 'performance_statistics.tsv', sep='\t').query('model == @MODEL')
    stats = stats.set_index(['scope', 'condition', 'metric'], verify_integrity=True)
    deltas = pd.read_csv(tables / 'performance_deltas_all.tsv', sep='\t').query('model == @MODEL')
    scope = '24_noncollapsed'
    estimates = family_estimates(deltas.loc[deltas.scope.eq(scope)], stats.loc[[scope]])
    if not family_only:
        draw_global(stats, output)
    draw_families(estimates, output, 'Figure_S_performance_by_family')
    estimates.to_csv(output / 'performance_by_family_values.tsv', sep='\t', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'figures')
    parser.add_argument('--family-only', action='store_true')
    args = parser.parse_args()
    render_performance_figures(args.output_dir, family_only=args.family_only)
