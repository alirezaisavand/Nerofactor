"""Gate 29 held geometry and matched rendering from verified captures."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from benchmarks import bell_nero_gate29 as g
from experiments.report_bell_geometry_gate25 import deviations, raster

METHODS = ('NeRO', 'Gate22', '25-A', 'Gate24', '25-B')
LABELS = ('Official NeRO', 'Gate 22', 'Gate 25-A', 'Gate 24', 'Gate 25-B')
COLORS = ('#33374a', '#207a77', '#b25839', '#4a9e9a', '#d78655')
UNIT = {'normal_degrees':('Signed-normal error (°)', 60),
        'displacement':('Position error (scene units)', .03)}
META = {'CreationDate': None}


def endpoint_chart(result, output):
    supports = result['full_support']
    costs = result['scores']['all_methods']
    packed = result['raster_by_split']
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.3), constrained_layout=True)
    held = [packed[arm]['held_view_nvs'] for arm in METHODS]
    quantities = [
        ('Held silhouette IoU (%)', [100 * row['iou'] for row in held]),
        ('Held excess hits (pixels)', [supports[arm]['excess'] for arm in METHODS]),
        ('Shared-foreground normal p99 (°)', [costs[arm]['errors']['normal_degrees'].get('p99') for arm in METHODS]),
        ('Shared-valid RGB RMSE (linear × 1,000)', [
            None if costs[arm]['rendering']['RGB']['RMSE'] is None else
            1000 * costs[arm]['rendering']['RGB']['RMSE'] for arm in METHODS]),
    ]
    for ax, (title, values) in zip(axes.flat, quantities):
        for row, (x, color) in enumerate(zip(values, COLORS)):
            if x is None:
                ax.text(0.25, row, 'Undefined support', ha='center', va='center',
                        transform=ax.get_yaxis_transform(), color='#666666', fontsize=8)
            else:
                ax.scatter(x, row, marker='o', color=color, zorder=3, s=26)
        ax.set(yticks=range(len(METHODS)), yticklabels=LABELS, xlabel=title)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.18)
    fig.savefig(output/'endpoint.pdf', metadata=META)
    plt.close(fig)


def primary_pairs(result, output):
    scores = result['scores']
    paired = (('NeRO+Gate22', 'Gate22', 'Complete recipes'),
              ('NeRO+25-A', '25-A', 'RGB-only recipes'))
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.5), constrained_layout=True)
    for column, (scope, control, title) in enumerate(paired):
        records = scores[scope]
        colors = [COLORS[METHODS.index(k)] for k in ('NeRO', control)]
        labels = ['Official NeRO', LABELS[METHODS.index(control)]]
        shapes = ([records[k]['errors']['normal_degrees'].get('p99') for k in ('NeRO', control)],
                  [records[k]['rendering']['RGB']['RMSE'] for k in ('NeRO', control)])
        support = records['NeRO']['support']
        for row, (values, scale, label, count) in enumerate(zip(
                shapes, (1, 1000), ('Signed-normal p99 (°)', 'Fixed-material RGB RMSE (linear × 1,000)'),
                (support['common_hits'], support['valid_render']))):
            ax = axes[row, column]
            for i, (value, color) in enumerate(zip(values, colors)):
                if value is not None:
                    ax.scatter(value * scale, i, color=color, s=36)
            if count == 0:
                ax.text(.5, .5, 'No shared observations', transform=ax.transAxes, ha='center')
            ax.set(yticks=(0,1), yticklabels=labels, xlabel=label, title=f'{title} · n = {count:,}')
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=.18)
    fig.savefig(output/'primary-pairs.pdf', metadata=META)
    plt.close(fig)


def held_maps(freeze, paths, output):
    held = freeze['splits']['held_view_nvs']
    for key in ('silhouette', *UNIT):
        fig, axes = plt.subplots(len(paths), len(held), figsize=(9.5, 9), constrained_layout=True)
        for i, (arm, path) in enumerate(paths.items()):
            for j, c in enumerate(held):
                ax = axes[i, j]
                z = raster(freeze, path, 300000, c)
                hit, ref = z['reconstructed_hit'], z['oracle_hit']
                if key == 'silhouette':
                    pixels = np.broadcast_to([.96, .96, .96], (len(hit), 3)).copy()
                    pixels[hit & ref] = (.24, .24, .27)
                    pixels[ref & ~hit] = (.17, .44, .76)
                    pixels[hit & ~ref] = (.84, .36, .15)
                    ax.imshow(pixels.reshape(128,128,3), interpolation='nearest')
                else:
                    mask = z['common']
                    pixels = np.full(len(hit), np.nan)
                    pixels[mask] = deviations(z, mask)[key]
                    image = ax.imshow(pixels.reshape(128,128), vmin=0, vmax=UNIT[key][1],
                                      cmap='magma', interpolation='nearest')
                ax.set(xticks=[], yticks=[])
                if i == 0:
                    ax.set_title('Camera '+c)
                if j == 0:
                    ax.set_ylabel(LABELS[i])
        if key == 'silhouette':
            labels = [('Shared foreground', (.24, .24, .27)), ('Missing', (.17, .44, .76)),
                      ('Excess', (.84, .36, .15))]
            fig.legend(handles=[Patch(color=c, label=l) for l,c in labels], loc='lower center',
                       frameon=False, ncol=3)
        else:
            fig.colorbar(image, ax=axes, label=UNIT[key][0], extend='max', shrink=.52)
        fig.savefig(output/f'held-{key}.pdf', metadata=META)
        plt.close(fig)


def extraction_sections(root, freeze, output):
    folder = root/'evaluate/300000'
    raw = np.load(folder/'raw-SDF-grid.npy', allow_pickle=False, mmap_mode='r')
    sentinel = np.load(folder/'official-sentinel-field.npy', allow_pickle=False, mmap_mode='r')
    outside = np.load(freeze['outside_mask_path'], allow_pickle=False, mmap_mode='r')
    coords = np.linspace(-1, 1, 512)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.3))
    for axis, a, h, title in zip(axes, (2, 0), ('x','y'), ('Central z section','Central x section')):
        plane = [slice(None)] * 3
        plane[a] = 256
        sl = tuple(plane)
        labels = ('y','z')
        axis.contour(coords, coords, outside[sl].T, levels=[.5], colors=['#a6a6a6'], linewidths=.9)
        axis.contour(coords, coords, sentinel[sl].T, levels=[0], colors=['#b25839'], linewidths=2)
        axis.contour(coords, coords, np.ma.masked_where(outside[sl],raw[sl]).T,
                     levels=[0], colors=['#207a77'], linewidths=1.25)
        axis.set(aspect='equal', title=title, xlabel=h, ylabel=labels[0 if a==2 else 1],
                 xlim=(-1.03,1.03),ylim=(-1.03,1.03))
    handles=[plt.Line2D([],[],color=color,label=label) for color,label in
             (('#a6a6a6','Supported sphere boundary'),('#b25839','Official sentinel zero level'),
              ('#207a77','Supported raw zero level'))]
    fig.legend(handles=handles,loc='lower center',frameon=False,ncol=3)
    fig.tight_layout(rect=(0,.09,1,.99))
    fig.savefig(output/'extraction-sections.pdf',metadata=META)
    plt.close(fig)


def main():
    root, output = map(Path, sys.argv[1:3])
    frozen = g.read(root/'freeze.json')
    verification = g.read(root/'analysis/verification.json')
    assert verification['status'] == 'verified_official_nero_endpoint'
    assert (root/'host-exit-code.txt').read_text().strip() == '0'
    report = g.read(g.check(root/'analysis/comparison.json', verification['comparison']))
    paths = {'NeRO': root, **{arm: Path(frozen['comparators'][arm]['root']) for arm in METHODS[1:]}}
    output.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    endpoint_chart(report, output)
    primary_pairs(report, output)
    held_maps(frozen, paths, output)
    extraction_sections(root, frozen, output)


if __name__ == '__main__':
    main()
