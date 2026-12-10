"""Score the two archived Bear mask inventories when the frozen GPU run is unavailable."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.gate31_segmentation_batch import FREEZE, ROOT, checked, kpath, plan, record
from tools.multiview_segmentation import boundary, dump, load, read_mask, require, score

FLOORS = dict(IoU=.90, precision=.95, recall=.95, boundary_F=.90)


def mean_metrics(rows):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in FLOORS} if rows else None


def compare(manifest, result_path, figure_path):
    freeze = plan()
    batch = Path(freeze['output'])
    require(not (batch/'run.json').is_file(), 'Check the sealed receipt and use the frozen scorer if complete')
    panel_file = checked(ROOT/freeze['annotation_panel']['path'], freeze['annotation_panel']['file'])
    rows = load(panel_file)['rows']
    manual = load(manifest)
    require(manual['panel_identity'] == record(panel_file), 'Annotation manifest belongs to a different panel')
    mask_root = Path(manual['masks_directory'])
    require({str(row['id']) for row in rows} == set(manual['rows']) == {p.stem for p in mask_root.glob('*.png')},
            'Manual masks differ from the frozen camera panel')
    inventory_path = checked(Path(freeze['scoring_inventory_path']), freeze['scoring_inventory'])
    historical = load(inventory_path)['Bear']['historical']
    cases = {key: {} for key in historical}
    prompts = freeze['cases']['Bear']
    anchors = load(checked(ROOT/prompts['path'], prompts['file']))
    vis = {}
    for row in rows:
        camera = str(row['id'])
        reference = manual['rows'][camera]
        truth = read_mask(checked(mask_root/reference['mask_file'], reference['mask']))
        with Image.open(checked(Path(row['file']), row['image'])) as image:
            photo = np.array(image)
        edge = boundary(truth)
        predictions = {}
        for method, inventory in historical.items():
            path = inventory_path.parent/kpath('Bear', method, camera)
            predicted = read_mask(checked(path, inventory[camera]))
            metrics = score(predicted, truth)
            cases[method][camera] = dict(metrics, filename=Path(row['file']).name,
                sam21_anchor=camera in anchors, fails=[k for k, v in FLOORS.items() if metrics[k] < v])
            predictions[method] = predicted
        vis[camera] = (photo, truth, edge, predictions)

    comparison = {}
    for method, scores in cases.items():
        metrics = list(scores.values())
        comparison[method] = dict(per_view=scores, mean=mean_metrics(metrics),
            views_passing_all=sum(not row['fails'] for row in metrics),
            worst_by_metric={k: min(scores, key=lambda i: scores[i][k]) for k in FLOORS},
            sum_false_foreground=sum(row['false_foreground'] for row in metrics),
            sum_missing_foreground=sum(row['missing_foreground'] for row in metrics),
            strata={name: dict(views=len(subset), mean=mean_metrics(subset))
                    for name, subset in [
                ('planned_SAM21_anchors', [row for row in metrics if row['sam21_anchor']]),
                ('other_panel_views', [row for row in metrics if not row['sam21_anchor']])]})
    summary = dict(freeze=record(FREEZE), manual_manifest=record(manifest), scoring_inventory=record(inventory_path),
        reference='Independent manual polygons evaluated by the frozen per-view metrics',
        projected_prompt_strata='Frozen SAM 2.1 allocation only, not the prompt history of historical masks',
        floors=FLOORS, methods=comparison, missing_methods=['independent', 'propagated', 'consensus'],
        run_status_observed='Frozen run.json absent', frozen_output=str(batch))
    figure(vis, cases, figure_path)
    summary['comparison_figure'] = record(figure_path)
    dump(result_path, summary)


def figure(views, cases, destination):
    alpha = cases['historical_SAM_alpha']
    explicit = cases['explicit']
    choices = list(dict.fromkeys([
        min(explicit, key=lambda i: explicit[i]['IoU']),
        min(alpha, key=lambda i: alpha[i]['IoU']),
        max(alpha, key=lambda i: alpha[i]['false_foreground']),
        max(alpha, key=lambda i: alpha[i]['IoU'])]))
    width, height = 232, 252
    sheet = Image.new('RGB', (4*width, 40+height*len(choices)), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 7), 'Bear mask errors against independent manual polygons', fill='#161616')
    draw.text((8, 22), 'Missing foreground: blue     Excess foreground: orange     Manual boundary: cyan', fill='#222222')
    for index, camera in enumerate(choices):
        photo, truth, edge, predictions = views[camera]
        outline = photo.copy()
        outline[edge] = (0, 255, 235)
        columns = [(alpha[camera]['filename']+f'  |  camera {camera}', photo), ('Manual reference', outline)]
        for label, method in [('Historical explicit', 'explicit'), ('Historical SAM alpha', 'historical_SAM_alpha')]:
            pred = predictions[method]
            marked = photo.copy()
            for domain, rgb in ((truth & ~pred, (38, 100, 255)), (pred & ~truth, (255, 126, 23))):
                marked[domain] = (marked[domain].astype(float)*.30+np.array(rgb)*.70).astype(np.uint8)
            columns.append((f'{label}   IoU {cases[method][camera]["IoU"]:.3f}', marked))
        for col, (title, data) in enumerate(columns):
            x, y = col*width+8, index*height+40
            draw.text((x, y+5), title, fill='#252525')
            sheet.paste(ImageOps.contain(Image.fromarray(data), (width-16, height-25)), (x, y+20))
    with destination.open('xb') as stream:
        sheet.save(stream, format='JPEG', quality=91)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'scores', 'figure'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.manifest, args.scores, args.figure)
