"""Plot the fixed-endpoint Gate 25 interactions from the published numeric archive."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent
    with gzip.open(root / 'comparison.json.gz', 'rt', encoding='utf-8') as stream:
        outcome = json.load(stream)

    styles = (
        ('Original appearance', ('Gate22', '25-A'), '#137f83', 'o'),
        ('Tensor-aware appearance', ('Gate24', '25-B'), '#b44a39', 's'),
    )
    held = {arm: values['300000']['splits']['held_view_nvs'] for arm, values in outcome['evolution'].items()}
    full = outcome['full_support']
    matched = outcome['scores']['all_four']
    measures = (
        ('Held silhouette IoU', {arm: 100 * row['iou'] for arm, row in held.items()}, '%'),
        ('Held excess hits', {arm: row['excess'] for arm, row in full.items()}, 'Pixels'),
        ('Matched displacement p99', {
            arm: 1000 * row['errors']['displacement']['p99'] for arm, row in matched.items()
        }, 'Scene units × 1,000'),
        ('Matched fixed-material RGB RMSE', {
            arm: 1000 * row['rendering']['RGB']['RMSE'] for arm, row in matched.items()
        }, 'Linear RGB × 1,000'),
    )
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.2))
    for axis, (title, values, ylabel) in zip(axes.ravel(), measures):
        for label, arms, color, marker in styles:
            points = [values[arm] for arm in arms]
            axis.plot((0, 1), points, color=color, marker=marker, lw=1.6, ms=6, label=label)
        axis.set(title=title, ylabel=ylabel, xlim=(-.15, 1.15),
                 xticks=(0, 1), xticklabels=('Explicit mask', 'RGB only'))
        axis.grid(axis='y', alpha=.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='lower center', bbox_to_anchor=(.5, .045), ncol=2)
    fig.text(.5, .018, 'Fixed 300k endpoint. Shared support has 19,817 geometry hits and 19,667 valid RGB observations.',
             fontsize=8, ha='center')
    fig.tight_layout(rect=(0, .11, 1, .99))
    fig.savefig(root / 'factorial-endpoint.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    main()
