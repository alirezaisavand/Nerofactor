"""File-only diagnostics for a complete frozen Gate 31 segmentation run."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.gate31_segmentation_batch import FREEZE, ROOT, checked, kpath, plan, record
from tools.multiview_segmentation import boundary, dump, load, read_mask, require

METHODS = dict(explicit='Historical explicit', historical_SAM_alpha='Historical SAM alpha',
               independent='Independent SAM 2.1', propagated='Bidirectional', consensus='Consensus')
SEGMENTED = ('independent', 'propagated', 'consensus')
TOLERANCES = (1., 2., 3.84, 5., 8., 10.)


def distances(pred, target):
    a, b = boundary(pred), boundary(target)
    require(a.any() and b.any(), 'Boundary distance requires two nonempty contours')
    p_to_t = distance_transform_edt(~b)
    t_to_p = distance_transform_edt(~a)
    return a, b, p_to_t, t_to_p


def summary(dist):
    return dict(count=int(dist.size), mean=float(dist.mean()), median=float(np.median(dist)),
                p95=float(np.percentile(dist, 95)), maximum=float(dist.max()))


def squared_distance_counts(values):
    # Both contours are raster-pixel centers. Integer squared distances
    # preserve the exact discrete distribution, with no histogram binning.
    squares = np.rint(values**2).astype(np.int64)
    require(np.allclose(values**2, squares, rtol=0, atol=1e-7), 'Unexpected EDT support')
    xy, n = np.unique(squares, return_counts=True)
    return np.column_stack((xy, n)).tolist()


def boundary_metrics(pred, target):
    a, b, p_to_t, t_to_p = distances(pred, target)
    p, r = p_to_t[a], t_to_p[b]
    rates = {}
    for tolerance in TOLERANCES:
        precision, recall = float((p <= tolerance).mean()), float((r <= tolerance).mean())
        rates[str(tolerance)] = dict(precision=precision, recall=recall,
            F=2*precision*recall/(precision+recall) if precision+recall else 0.)
    return dict(tolerance=rates, pred_to_ref=summary(p), ref_to_pred=summary(r),
        symmetric=summary(np.concatenate((p, r))),
        squared_distance_counts=dict(pred_to_ref=squared_distance_counts(p),
                                     ref_to_pred=squared_distance_counts(r)),
        far_boundary=dict(pred_more_than_10px=int((p > 10).sum()),
            pred_more_than_10px_inside_reference=int((a & (p_to_t > 10) & target).sum()),
            ref_more_than_10px=int((r > 10).sum()),
            ref_more_than_10px_outside_prediction=int((b & (t_to_p > 10) & ~pred).sum())))


def fraction(n, d):
    return n/d if d else None


def trimap_metrics(trimask, truth, binaries):
    size = truth.size
    fg, bg, uncertain = trimask == 255, trimask == 0, trimask == 128
    nfg, nbg, nu = map(lambda x: int(x.sum()), (fg, bg, uncertain))
    good_fg, good_bg = int((fg & truth).sum()), int((bg & ~truth).sum())
    return dict(pixels=size, foreground=int(truth.sum()), background=int((~truth).sum()),
        fg_labelled=nfg, bg_labelled=nbg, uncertain_pixels=nu, uncertain_fraction=nu/size,
        fg_precision=fraction(good_fg, nfg), bg_precision=fraction(good_bg, nbg),
        fg_reference_coverage=fraction(good_fg, int(truth.sum())),
        bg_reference_coverage=fraction(good_bg, int((~truth).sum())),
        false_foreground=nfg-good_fg, false_background=nbg-good_bg,
        binary={key: suppression(binary, truth, uncertain) for key, binary in binaries.items()})


def suppression(binary, truth, uncertain):
    extra, missing = binary & ~truth, truth & ~binary
    n_extra, n_missing = int(extra.sum()), int(missing.sum())
    x_extra, x_missing = int((extra & uncertain).sum()), int((missing & uncertain).sum())
    return dict(false_foreground=n_extra, false_background=n_missing,
        false_foreground_excluded=x_extra, false_background_excluded=x_missing,
        error_exclusion=fraction(x_extra+x_missing, n_extra+n_missing))


def pool_trimaps(rows):
    sums = {k: sum(row[k] for row in rows) for k in (
        'pixels', 'foreground', 'background', 'fg_labelled', 'bg_labelled', 'uncertain_pixels',
        'false_foreground', 'false_background')}
    fg = sums['fg_labelled']-sums['false_foreground']
    bg = sums['bg_labelled']-sums['false_background']
    sums.update(uncertain_fraction=sums['uncertain_pixels']/sums['pixels'],
        fg_precision=fraction(fg, sums['fg_labelled']), bg_precision=fraction(bg, sums['bg_labelled']),
        fg_reference_coverage=fraction(fg, sums['foreground']),
        bg_reference_coverage=fraction(bg, sums['background']))
    sums['binary'] = {}
    for key in SEGMENTED:
        v = {k: sum(item['binary'][key][k] for item in rows) for k in (
            'false_foreground', 'false_background', 'false_foreground_excluded', 'false_background_excluded')}
        v['error_exclusion'] = fraction(v['false_foreground_excluded']+v['false_background_excluded'],
                                       v['false_foreground']+v['false_background'])
        sums['binary'][key] = v
    return sums


def collect(f, batch, manifest, scored):
    ref_path = checked(Path(f['scoring_inventory_path']), f['scoring_inventory'])
    refs = load(ref_path)
    panel = load(checked(ROOT/f['annotation_panel']['path'], f['annotation_panel']['file']))
    require(manifest['panel_identity'] == f['annotation_panel']['file'], 'Manual panel identity differs')
    mask_directory = Path(manifest['masks_directory'])
    manual = {i: read_mask(checked(mask_directory/r['mask_file'], r['mask'])) for i, r in manifest['rows'].items()}
    border, trimaps = {}, {}
    for case in f['cases']:
        row = refs[case]
        truth = manual if case == 'Bear' else {
            i: read_mask(checked(ref_path.parent/kpath(case, 'truth', i), digest)) for i, digest in row['truth'].items()}
        results = {}
        for i, target in truth.items():
            folder = batch/case/i
            trimask = np.asarray(Image.open(folder/'trimap.png'))
            require(trimask.shape == target.shape and np.isin(trimask, [0, 128, 255]).all(), 'Invalid frozen trimap')
            binaries = {m: read_mask(folder/(m+'.png')) for m in SEGMENTED}
            results[i] = trimap_metrics(trimask, target, binaries)
            if case != 'Bear':
                continue
            history = {m: read_mask(checked(ref_path.parent/kpath(case, m, i), files[i]))
                       for m, files in row['historical'].items()}
            border[i] = {m: boundary_metrics(pred, target) for m, pred in (binaries | history).items()}
            for m, v in border[i].items():
                actual = v['tolerance']['3.84']['F']
                original = scored['cases'][case]['methods'][m]['per_view'][i]['boundary_F']
                require(abs(actual-original) < 1e-14, '3.84 px replay differs from frozen boundary metric')
        trimaps[case] = dict(scored_views=len(results), per_view=results, pooled=pool_trimaps(list(results.values())),
                            reference=scored['cases'][case]['scoring_reference'])
    return panel, border, trimaps, refs


def pooled_boundaries(border):
    out = {}
    for method in METHODS:
        cases = [row[method] for row in border.values()]
        directions = {}
        for direction in ('pred_to_ref', 'ref_to_pred'):
            counts = Counter()
            for row in cases:
                counts.update(dict(row['squared_distance_counts'][direction]))
            squares, repetitions = np.asarray(sorted(counts.items()), dtype=np.int64).T
            directions[direction] = np.repeat(np.sqrt(squares), repetitions)
        out[method] = dict(
            mean_tolerance={str(t): {k: float(np.mean([row['tolerance'][str(t)][k] for row in cases]))
                            for k in ('F', 'precision', 'recall')} for t in TOLERANCES},
            pred_to_ref=summary(directions['pred_to_ref']), ref_to_pred=summary(directions['ref_to_pred']),
            symmetric=summary(np.concatenate(tuple(directions.values()))),
            far_boundary={k: sum(row['far_boundary'][k] for row in cases)
                          for k in cases[0]['far_boundary']})
    return out


def plot_tolerances(pooled, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.1, 4.5), layout='constrained')
    for key, label in METHODS.items():
        ax.plot(TOLERANCES, [pooled[key]['mean_tolerance'][str(t)]['F'] for t in TOLERANCES],
                marker='o', ms=4, label=label)
    ax.axvline(3.84, color='.35', ls='--', lw=1, label='Frozen tolerance (3.84 px)')
    ax.axhline(.90, color='.55', ls=':', lw=1)
    ax.set(xlabel='Boundary tolerance (pixels at 768 × 1024)', ylabel='Mean boundary F-score (12 Bear views)',
           xticks=TOLERANCES, ylim=(0, 1.02))
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=.18)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def tile(image, width, height):
    return ImageOps.contain(image, (width, height))


def contact_sheets(f, batch, refs, scored, path):
    ref_root = Path(f['scoring_inventory_path']).parent
    spec = load(Path(f['input_root'])/'Bear'/'case.json')
    titles = ('Photo', *METHODS.values(), 'Trimap')
    w, h, rows = 136, 127, 9
    pages = []
    for index, frame in enumerate(spec['frames']):
        y = index % rows
        i = frame['id']
        if y == 0:
            page = Image.new('RGB', (len(titles)*w, rows*h+27), 'white')
            paint = ImageDraw.Draw(page)
            for k, name in enumerate(titles):
                paint.text((k*w+5, 7), name, fill='#222222')
            pages.append(page)
        top = 27+y*h
        path_rgb = Path(f['input_root'])/'Bear'/'rgb'/frame['file']
        with Image.open(path_rgb) as im:
            photo = np.array(tile(im.convert('RGB'), w-8, h-20))
        paint.text((5, top+2), f'{frame["file"]} / {i}', fill='#222222')
        page.paste(Image.fromarray(photo), (5, top+15))
        for col, method in enumerate(METHODS, start=1):
            segment = batch/'Bear'/i/(method+'.png') if method in SEGMENTED else checked(
                ref_root/kpath('Bear', method, i), refs['Bear']['historical'][method][i])
            with Image.open(segment) as im:
                mask = np.array(im.resize(photo.shape[1::-1], getattr(Image, 'Resampling', Image).NEAREST)) > 0
            overlay = photo.copy()
            overlay[mask] = (overlay[mask]*.76+np.array((28, 213, 226))*.24).astype(np.uint8)
            overlay[boundary(mask)] = (15, 245, 239)
            page.paste(Image.fromarray(overlay), (col*w+5, top+15))
        with Image.open(batch/'Bear'/i/'trimap.png') as im:
            im = im.resize(photo.shape[1::-1], getattr(Image, 'Resampling', Image).NEAREST)
            a = np.asarray(im)
            text = scored['cases']['Bear']['raw_drift_witnesses'][i]
            paint.text((6*w+5, top+2), 'anchor' if text['prompted'] else '', fill='#222222')
            rgb = np.zeros((*a.shape, 3), np.uint8)
            rgb[a == 255] = (242, 242, 242)
            rgb[a == 128] = (237, 152, 43)
            page.paste(Image.fromarray(rgb), (6*w+5, top+15))
    pages[0].save(path, resolution=120, save_all=True, append_images=pages[1:], quality=79)


def failure_figure(panel, f, batch, manifest, refs, border, scored, out):
    chosen = []
    for m in SEGMENTED:
        for camera in sorted(border, key=lambda i: -border[i][m]['far_boundary']['ref_more_than_10px']):
            if camera not in chosen:
                chosen.append(camera)
                break
    chosen.append(min(border, key=lambda i: border[i]['historical_SAM_alpha']['tolerance']['3.84']['F']))
    chosen = list(dict.fromkeys(chosen))
    lookup = {str(r['id']): r for r in panel['rows']}
    w, h = 254, 280
    figure = Image.new('RGB', (6*w, h*len(chosen)+40), 'white')
    draw = ImageDraw.Draw(figure)
    draw.text((6, 8), 'Bear audited views. Blue = missing foreground, orange = excess foreground.', fill='#242424')
    draw.text((6, 23), 'Solid contours highlight nearest-boundary distances beyond 10 px. Cyan = manual boundary in photo column.', fill='#242424')
    for row, i in enumerate(chosen):
        r = lookup[i]
        with Image.open(checked(Path(r['file']), r['image'])) as im:
            photo = np.array(im.convert('RGB'))
        data = manifest['rows'][i]
        truth = read_mask(checked(Path(manifest['masks_directory'])/data['mask_file'], data['mask']))
        y, x = np.nonzero(truth)
        padding = 48
        box = (max(0, x.min()-padding), max(0, y.min()-padding),
               min(truth.shape[1], x.max()+padding+1), min(truth.shape[0], y.max()+padding+1))
        photo_ref = photo.copy()
        photo_ref[boundary(truth)] = (0, 255, 235)
        values = [(Path(r['file']).name, photo_ref)]
        for method, label in METHODS.items():
            if method in SEGMENTED:
                p = batch/'Bear'/i/(method+'.png')
            else:
                p = checked(Path(f['scoring_inventory_path']).parent/kpath('Bear', method, i),
                            refs['Bear']['historical'][method][i])
            p = read_mask(p)
            a, b, d, e = distances(p, truth)
            overlay = photo.copy()
            for mask, rgb in ((truth & ~p, (52, 113, 255)), (p & ~truth, (255, 128, 48))):
                overlay[mask] = np.rint(photo[mask]*.35+np.array(rgb)*.65).astype(np.uint8)
            overlay[a & (d > 10)] = (255, 100, 22)
            overlay[b & (e > 10)] = (50, 95, 255)
            values.append((f'{label}  BF={scored["cases"]["Bear"]["methods"][method]["per_view"][i]["boundary_F"]:.3f}',
                           overlay))
        for col, (label, pixels) in enumerate(values):
            x0, y0 = col*w+6, row*h+40
            draw.text((x0, y0+5), label, fill='#252525')
            figure.paste(tile(Image.fromarray(pixels).crop(box), w-12, h-26), (x0, y0+22))
    figure.save(out, quality=91)
    return chosen


def full_bear_audit(f, batch, refs, scored, output):
    """Use historical alpha only to prioritize unannotated RGB review."""
    ref_root = Path(f['scoring_inventory_path']).parent
    inputs = Path(f['input_root'])/'Bear'
    spec = load(inputs/'case.json')
    history = refs['Bear']['historical']['historical_SAM_alpha']
    methods = scored['cases']['Bear']['methods']
    results = {}
    for frame in spec['frames']:
        view = frame['id']
        scores = {key: read_mask(batch/'Bear'/view/(key+'.png')) for key in SEGMENTED}
        alpha = read_mask(checked(ref_root/kpath('Bear', 'historical_SAM_alpha', view), history[view]))
        results[view] = dict(file=frame['file'],
            propagated_vs_alpha_IoU=fraction(int((scores['propagated'] & alpha).sum()),
                                           int((scores['propagated'] | alpha).sum())),
            alpha_only=int((alpha & ~scores['propagated']).sum()),
            propagated_only=int((scores['propagated'] & ~alpha).sum()),
            propagated_components=methods['propagated']['per_view'][view]['components'],
            consensus_identical=bool(np.array_equal(scores['propagated'], scores['consensus'])))
    key = min(results, key=lambda k: results[k]['propagated_vs_alpha_IoU'])
    with Image.open(inputs/'rgb'/results[key]['file']) as im:
        photo = np.array(im.convert('RGB'))
    alpha = read_mask(checked(ref_root/kpath('Bear', 'historical_SAM_alpha', key), history[key]))
    propagated = read_mask(batch/'Bear'/key/'propagated.png')
    with Image.open(batch/'Bear'/key/'trimap.png') as im:
        trimap = np.asarray(im)
    ys, xs = np.where(alpha | propagated)
    box = (max(0, int(xs.min())-25), max(0, int(ys.min())-25),
           min(photo.shape[1], int(xs.max())+26), min(photo.shape[0], int(ys.max())+26))
    rgb = np.zeros(photo.shape, dtype=np.uint8)
    rgb[trimap == 255] = (255, 255, 255)
    rgb[trimap == 128] = (235, 152, 42)
    panels = [('Fitting RGB', photo)]
    for name, mask in [('Historical alpha (comparison only)', alpha), ('Bidirectional (equals consensus here)', propagated)]:
        overlay = photo.copy()
        overlay[mask] = np.round(overlay[mask]*.78+np.array([8, 226, 248])*.22).astype(np.uint8)
        overlay[boundary(mask)] = (8, 226, 248)
        panels.append((name, overlay))
    panels.append(('Frozen trimap (orange = unknown)', rgb))
    w, h = 310, 348
    figure = Image.new('RGB', (4*w, h), 'white')
    draw = ImageDraw.Draw(figure)
    draw.text((7, 5), f"Camera {key} / {results[key]['file']} - largest bidirectional versus historical-alpha disagreement",
              fill='#202020')
    for col, (label, pix) in enumerate(panels):
        x = col*w+7
        draw.text((x, 27), label, fill='#242424')
        figure.paste(tile(Image.fromarray(pix).crop(box), w-14, h-52), (x, 46))
    figure.save(output, quality=89)
    return dict(per_view=results, largest_alpha_disagreement=key,
                note='Historical alpha and SfM witnesses are diagnostics, independent accuracy is available only on the panel.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scores', 'annotation_manifest', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    f = plan()
    batch = Path(f['output'])
    scored = load(args.scores)
    manifest = load(args.annotation_manifest)
    require(scored['bear_independent_annotations'] ==
            {r['mask_file']: r['mask'] for r in manifest['rows'].values()}, 'Frozen scorer used different manual masks')
    panel, per_view, trimaps, refs = collect(f, batch, manifest, scored)
    pooled = pooled_boundaries(per_view)
    output = args.output
    output.mkdir(exist_ok=False)
    plot_tolerances(pooled, output/'boundary-tolerance.pdf')
    contact_sheets(f, batch, refs, scored, output/'bear-contact-sheets.pdf')
    chosen = failure_figure(panel, f, batch, manifest, refs, per_view, scored, output/'bear-failure-overlays.jpg')
    inventory = full_bear_audit(f, batch, refs, scored, output/'camera36-rgb-review.jpg')
    dump(output/'boundary-and-trimap.json', dict(
        notation='Pred→ref and ref→pred are Euclidean nearest edge-pixel distances. Symmetric concatenates both sets, weighting each edge pixel equally.',
        scope='Manual Bear polygons, supplemental thresholds only. Original per-view admission remains unchanged.',
        distributions='Per-view squared-distance frequencies are exact; square root gives distance in pixels.',
        boundary=dict(pooled=pooled, per_view=per_view), trimaps=trimaps, overlay_camera_ids=chosen, fitting_inventory=inventory,
        source_scores=record(args.scores), source_annotation_manifest=record(args.annotation_manifest)))


if __name__ == '__main__':
    main()
