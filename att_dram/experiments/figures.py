"""All plotted values are read back from the saved experiment tables."""
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


LABELS = {
    "functional_validation": "Full decode",
    "numerical_error": "Head × reference",
    "pu_operation_count": "PU counts",
    "kv_layout_validation": "KV layout",
    "smu_validation": "SMU",
    "hierarchical_reduction": "Reduction",
    "dynamic_kv_validation": "KV append",
}
INK, TEAL, ORANGE = '#172f48', '#007774', '#bc521c'


def read_tables(path):
    data = {}
    for key in LABELS:
        with (path / (key + '.csv')).open() as f:
            data[key] = list(csv.DictReader(f))
    return data


def select(rows, **conditions):
    return [r for r in rows if all(r[k] == str(v) for k, v in conditions.items())]


def avg(rows, key='rmse'):
    return mean(float(r[key]) for r in rows)


def passed(rows):
    return len(select(rows, passed=True))


def chart(number, title, subtitle, ylabel):
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    fig.subplots_adjust(left=.13, right=.96, top=.76, bottom=.16)
    fig.text(.055, .91, f'{number:02d}   /   {title}', fontsize=16, weight='bold', color=INK)
    fig.text(.055, .835, subtitle, fontsize=10.1, color='#475c71')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#b4c1cd')
    ax.tick_params(axis='both', length=0, pad=8, colors=INK, labelsize=9.5)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dbe4eb', linewidth=.7)
    ax.set_ylabel(ylabel, color=INK, labelpad=8)
    return fig, ax


def save(fig, path, stem):
    for ext in ('png', 'svg'):
        fig.savefig(path / f'{stem}.{ext}', dpi=180, facecolor='white', metadata={'Date': None}
                    if ext == 'svg' else {})
    plt.close(fig)


def plot(data, root):
    path = root / 'figures'
    path.mkdir()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.hashsalt': 'att-exp-00'})
    all_rows = data['functional_validation']
    base = select(all_rows, suite='baseline')
    for i, key, groups, title, stem in [
            (1, 'attention', ['MHA', 'GQA', 'MQA'], 'Error by attention type', 'fig1_attention'),
            (2, 'pu', ['fixed', 'temporal', 'spatial'], 'Error by processing unit', 'fig2_pu')]:
        fig, ax = chart(i, title, 'Baseline cases  /  Mean case RMSE against FP64  /  Log scale',
                        'Mean RMSE')
        x = np.arange(len(groups))
        for shift, w, color in [(-.11, 'fp32', TEAL), (.11, 'fp16', ORANGE)]:
            y = [avg(select(base, weight=w, **{key: g})) for g in groups]
            ax.scatter(x+shift, y, color=color, label=w.upper()+' weights', s=65)
            for j, val in enumerate(y):
                ax.annotate(f'{val:.2e}', (j+shift, val), xytext=(0, 10), textcoords='offset points',
                            color=color, ha='center', size=9)
        ax.set_xticks(x, [g.capitalize() if i == 2 else g for g in groups])
        ax.set_yscale('log')
        ax.margins(y=.30, x=.16)
        ax.legend(loc='center', frameon=False, ncol=2, fontsize=9)
        save(fig, path, stem)

    fig, ax = chart(3, 'Error across sequence lengths',
                    'MQA  /  One paired input per length  /  Equally spaced test points  /  Log error axis',
                    'RMSE vs FP64')
    lengths = sorted({int(r['length']) for r in select(all_rows, suite='length')})
    for w, color in [('fp32', TEAL), ('fp16', ORANGE)]:
        y = [avg(select(all_rows, suite='length', weight=w, length=n)) for n in lengths]
        ax.plot([a if a > 0 else np.nan for a in y], marker='o', ms=5, color=color, label=w.upper())
    ax.set_yscale('log')
    ax.set_xticks(range(len(lengths)), lengths, rotation=28)
    ax.set_xlabel('Sequence length (tokens)', color=INK)
    ax.legend(loc='center right', frameon=False, ncol=2)
    if all(float(r['rmse']) == 0 for r in select(all_rows, suite='length', length=lengths[0])):
        ax.text(0, .48, 'exact\nzero', transform=ax.get_xaxis_transform(), ha='center', color=INK, size=9)
    fig.subplots_adjust(bottom=.22)
    save(fig, path, 'fig3_length')

    fig, ax = chart(4, 'Weight precision and denominator rounding',
                    'Paired baseline cases  /  Each dot is one attention type and PU mode  /  Log scale',
                    'RMSE vs FP64')
    for j, rows in enumerate([select(base, weight='fp32'), select(base, weight='fp16'),
                              select(all_rows, suite='rounding')]):
        vals = sorted(float(r['rmse']) for r in rows)
        ax.scatter(j+np.linspace(-.16,.16,len(vals)), vals, color=[TEAL, ORANGE, '#76539a'][j], s=27)
        ax.annotate(f'mean {mean(vals):.3e}', (j, max(vals)), xytext=(0, 11),
                    textcoords='offset points', ha='center', color=INK, size=9)
    ax.set_yscale('log')
    ax.margins(y=.22, x=.14)
    ax.set_xticks(range(3), ['FP32', 'FP16 / rounded sum', 'FP16 / FP32 sum'])
    save(fig, path, 'fig4_weight')

    cuts = data['hierarchical_reduction']
    ids = {r['case'] for r in cuts if r['order'] == 'forward'}
    cuts = [r for r in cuts if r['case'] in ids and r['weight'] == 'fp32']
    order = ['forward', 'reverse', 'tree', 'bank', 'bg', 'pch', 'ordinary']
    fig, ax = chart(5, 'Merge order and reduction hierarchy',
                    f'{len(select(cuts, order="pch"))} matched FP32 cases per route  /  Intermediate cuts finished by a flat fold',
                    'Mean RMSE vs FP64')
    y = [avg(select(cuts, order=k)) for k in order]
    ax.bar(range(len(y)), y, color=[INK]*3+[TEAL]*3+[ORANGE], width=.65)
    ax.set_xticks(range(7), ['Forward', 'Reverse', 'Tree', 'Bank', 'BG', 'PCH / final', 'Ordinary'])
    ax.set_ylim(0, max(y)*1.23)
    for j, v in enumerate(y):
        ax.text(j, v*1.035, f'{v:.3e}', ha='center', color=INK, size=8)
    save(fig, path, 'fig5_merge')

    fig, ax = chart(6, 'Validation pass rates',
                    'Each row uses its own acceptance check  /  Labels show passing and total rows', '')
    fig.subplots_adjust(left=.24)
    ax.grid(False)
    for j, key in enumerate(LABELS):
        rows = data[key]
        rate = passed(rows)/len(rows)
        ax.barh(j, rate, color=TEAL if rate == 1 else ORANGE, height=.62)
        ax.text(.985, j, f'{passed(rows):,} / {len(rows):,}', ha='right', va='center',
                color='white' if rate > .8 else INK, size=9)
    ax.set_yticks(range(len(LABELS)), LABELS.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, path, 'fig6_pass')
