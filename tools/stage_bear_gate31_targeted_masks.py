"""Build a split-safe RGB and binary-mask inventory after both targets pass review."""
import argparse
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.prepare_bear_gate31 import TRAIN_ROLES, staged_members
from tools.bear_gate31_targeted_masks import FRAMES, FREEZE, SIZE, authorization, decision, plan
from tools.gate31_segmentation_batch import checked, record
from tools.multiview_segmentation import dump, load, overlay, require

MASK_POLICY = 'bidirectional-SAM-2.1-with-reviewed-sparse-point-box-corrections-v1'
REGION_FLOORS = dict(IoU=.90, precision=.95, recall=.95)


def binary(path):
    with Image.open(path) as im:
        require(im.format == 'PNG' and im.mode == 'L' and im.size == SIZE,
                f'Expected single-channel PNG on the original raster: {path}')
        mask = np.asarray(im)
        require(mask.dtype == np.uint8 and np.array_equal(np.unique(mask), [0, 255]),
                f'Expected uint8 mask with both binary labels: {path}')
        return int((mask == 255).sum())


def corrected_masks(f, run):
    r = load(run/'run.json')
    require(r['status'] == 'complete' and set(r['selected']) == set(FRAMES)
            and record(FREEZE)['sha256'] == r['freeze_sha256']
            and load(run/'authorization.json') == authorization(f, r['commit'], r['freeze_sha256']),
            'Targeted run has no complete approved two-camera selection')
    require(Path(str(run)+'-exit-code.txt').read_text().strip() == '0', 'Targeted launcher failed')
    for name, item in r['files'].items():
        checked(run/name, item)
    require(r['work']['model_loads'] == 1 and 2 <= r['work']['image_predictions'] <= 4
            and r['work']['image_predictions'] == sum(x['attempt'] for x in r['selected'].values()),
            'Targeted run exceeded permitted work or inventory differs')
    result = {}
    for i, selected in r['selected'].items():
        attempt = selected['attempt']
        parent = run/i/f'attempt-{attempt}'
        review = load(checked(parent/'review.json', selected['review']))
        candidate = decision(f, run, i, attempt, review)
        require(review['action'] == selected['action'] == 'accept'
                and candidate['mask'] == selected['candidate'] and candidate['rgb'] == f['frames'][i]['image'],
                'No RGB-only acceptance for exact targeted mask')
        if attempt == 2:
            first = load(run/i/'attempt-1'/'review.json')
            decision(f, run, i, 1, first)
            require(first['action'] == 'retry' and load(parent/'prompt.json') == first['prompt'],
                    'Second prediction is missing its original review or prompt')
        result[i] = checked(parent/'mask.png', selected['candidate'])
    return r, result



def review_figures(root, masks, sealed, parent, figures):
    """Fit RGB only, preserving the old tray candidate next to the new one."""
    captures = (('neighbor-34', '34', True), ('before-36', '36', True),
                ('after-36', '36', False), ('neighbor-37', '37', True),
                ('validation-49', '49', False))
    panels = {}
    for label, camera, previous in captures:
        row = masks[camera]
        rgb = root/row['file'].replace('/mask/', '/rgb/').replace('.png', '.jpg')
        if previous:
            path = f'Bear/{camera}/propagated.png'
            mask = checked(parent/path, sealed['files'][path])
        else:
            mask = checked(root/row['file'], row['prediction'])
        with Image.open(rgb) as photo, Image.open(mask) as m:
            current = overlay(np.asarray(photo), np.asarray(m) == 255)
        current.save(figures/(label+'.png'))
        panels[label] = current
    sheet = Image.new('RGB', (2*SIZE[0], 2*(SIZE[1]+24)), 'white')
    draw = ImageDraw.Draw(sheet)
    for j, key in enumerate(('neighbor-34', 'before-36', 'after-36', 'neighbor-37')):
        x, y = j % 2 * SIZE[0], j // 2 * (SIZE[1]+24)
        draw.text((x+8, y+5), key, fill='black')
        sheet.paste(panels[key], (x, y+24))
    sheet.save(figures/'camera36-neighborhood.png')
    return {p.name: record(p) for p in sorted(figures.glob('*.png'))}

def stage(f, root, manifest, figures):
    run = Path(f['output'])
    receipt, revised = corrected_masks(f, run)
    prior = f['prior']
    parent = Path(prior['root'])
    sealed = load(checked(parent/'run.json', prior['seal']))
    base = load(checked(Path(f['reconstruction_base']['manifest']), f['reconstruction_base']['identity']))
    split = base['split']
    require([len(split[k]) for k in ('train', 'validation', 'held_view_nvs')] == [86, 1, 10],
            'Original role inventory differs')
    require(split['validation'] == [['1484.jpg', 49]], 'Wrong validation camera')
    scores = load(checked(Path(prior['scoring']), prior['scoring_identity']))
    require(set(scores['bear_independent_annotations']) == set(f['scoring_only_names'])
            and not set(revised) & {Path(x).stem for x in f['scoring_only_names']},
            'Targeted frames must lie outside the independent annotation panel')
    original_results = scores['cases']['Bear']['methods']['propagated']
    require(original_results['scored'] == 12, 'Independent region-score panel is incomplete')
    for name in f['scoring_only_names']:
        row = original_results['per_view'][Path(name).stem]
        require(all(row[k] >= v for k, v in REGION_FLOORS.items()), 'An unchanged region failed the frozen floors')
    artifacts = {}
    mask_origins = {}
    sources = Path(base['root'])
    for role in TRAIN_ROLES:
        key = f'{role}/calibration.npz'
        artifacts[key] = checked(sources/key, base['files'][key])
        for name, camera in split[role]:
            i = str(camera)
            rgb_key = f'{role}/rgb/{name}'
            rgb = checked(sources/rgb_key, base['files'][rgb_key])
            with Image.open(rgb) as color:
                require(color.mode == 'RGB' and color.size == SIZE, 'Staged RGB raster differs')
            if i in revised:
                require(f['frames'][i]['image'] == base['files'][rgb_key] and f['frames'][i]['role'] == role,
                        'New prediction does not bind exact staged RGB and role')
                mask = revised[i]
                kind = 'accepted targeted RGB-only SAM 2.1 prediction'
            else:
                require(role == 'train', 'Validation must have newly reviewed mask')
                old = f'Bear/{i}/propagated.png'
                mask = checked(parent/old, sealed['files'][old])
                staged_rgb = f'Bear/rgb/{name}'
                identity = f['prior']['fitting_rgb'][staged_rgb]
                require(identity == base['files'][rgb_key], 'Bidirectional fitting mask and RGB registration differ')
                kind = 'byte-identical sealed bidirectional SAM 2.1 prediction'
            key = f'{role}/mask/{Path(name).stem}.png'
            artifacts[rgb_key], artifacts[key] = rgb, mask
            mask_origins[i] = dict(file=key, source=str(mask), prediction=record(mask), rgb=record(rgb),
                                   role=role, foreground_pixels=binary(mask), provenance=kind)
    require(len(mask_origins) == 87 and sum(x['source'].startswith(str(run)+'/') for x in mask_origins.values()) == 2,
            'Expected 85 preserved fitting masks, one correction and one validation prediction')

    require(not any(p.exists() or p.is_symlink() for p in (root, manifest, figures)), 'Fresh staging paths required')
    root.mkdir()
    for key, source in artifacts.items():
        path = root/key
        path.parent.mkdir(exist_ok=True, parents=True)
        copyfile(source, path)
        require(record(path) == record(source), 'Staging changed input bytes')
    files = {key: record(root/key) for key in sorted(artifacts)}
    staged_members(root, files, TRAIN_ROLES, split)
    figures.mkdir()
    figure_records = review_figures(root, mask_origins, sealed, parent, figures)
    dump(manifest, dict(root=str(root), files=files, split=split, mask_policy=MASK_POLICY,
        review_figures=dict(root=str(figures), files=figure_records),
        masks=mask_origins, targeted_run=record(run/'run.json'), original_seal=prior['seal'],
        original_mask_gate='failed; no retrospective admission',
        unchanged_independent_region_views=12, region_floors=REGION_FLOORS,
        unchanged_boundary_failure_ids=original_results['prospective_mask_floor_failures'],
        revised_policy='Use binary supervision after complete RGB review and separate reconstruction approval. '
                       'Boundary F is retained as evidence without a new optimized cutoff.',
        observations=receipt['work']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('figures', type=Path)
    args = parser.parse_args()
    stage(plan(), args.output, args.manifest, args.figures)
