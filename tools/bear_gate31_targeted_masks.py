"""Bounded point/box-only still-image correction for Bear cameras 36 and 49."""
import argparse
import importlib
import os
import resource
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.gate31_segmentation_batch import ROOT, checked, git, record
from tools.multiview_segmentation import Budget, SAM21, dump, load, overlay, prompt_pixels, require

FREEZE = ROOT/'docs/protocols/BEAR_GATE31_TARGETED_MASKS_V1.freeze.json'
FRAMES = {'36': ('train', '1471.jpg'), '49': ('validation', '1484.jpg')}
SIZE = (768, 1024)
DEFECTS = ('part-omission', 'spurious-background', 'broken-structure')
POLICY = {'fg': 'foreground assembly includes bear, reflective tray and visible rim',
          'input': 'RGB-only point and box prompts',
          'review': 'Inspect RGB, mask and overlay. Accept, reject, or record a substantive defect and revised prompts.',
          'max_predictions_per_frame': 2,
          'allowed_retry_defects': DEFECTS,
          'initial_round': 'one prediction for each camera, in camera order',
          'selection': 'Approve a saved prediction only with an explicit RGB review; final review may also reject.',
          'second_attempt_requires_changed_prompts': True}


def plan():
    f = load(FREEZE)
    require(f['protocol'] == 'bear-targeted-masks-gate31-v1'
            and list(f['frames']) == list(FRAMES)
            and f['policy'] == {**POLICY, 'allowed_retry_defects': list(DEFECTS)}, 'Foreign targeted mask freeze')
    for file, identity in f['source_files'].items():
        checked(ROOT/file, identity)
    return f


def authorization(f, commit, sha):
    return dict(approved=True, protocol=f['protocol'], commit=commit, freeze_sha256=sha,
                output=f['output'], model=f['model']['weights'], model_source=f['model']['commit'],
                cameras=list(FRAMES), images={i: v['image'] for i, v in f['frames'].items()},
                resources=f['resources'], work=f['work'], runs=1, retries=0, reconstruction_updates=0)


def validate_prompt(prompt, provenance):
    require(set(prompt) == {'provenance', 'box', 'points', 'labels'}
            and prompt['provenance'] == provenance, 'Expected point/box-only RGB prompt')
    require(type(prompt['labels']) is list and all(type(k) is int and k in (0, 1) for k in prompt['labels'])
            and 1 in prompt['labels'], 'Prompt requires at least one positive point')
    prompt_pixels(prompt, SIZE[::-1])


def preflight(f, args):
    require(git('rev-parse', 'HEAD') == args.commit and not git('status', '--porcelain'),
            'Clean exact approved commit required')
    require(args.freeze_sha256 == record(FREEZE)['sha256']
            and load(args.authorization) == authorization(f, args.commit, args.freeze_sha256),
            'Separate exact freeze authorization required')
    out = Path(f['output'])
    external_records = ('-console.txt', '-exit-code.txt') if args.phase == 'preflight' else ('-exit-code.txt',)
    require(not out.exists() and not out.is_symlink()
            and all(not os.path.lexists(str(out)+suffix) for suffix in external_records),
            'Targeted output identity already used')
    require(shutil.disk_usage(out.parent).free >= f['resources']['output_bytes'], 'Insufficient output space')
    require(Path(sys.executable).resolve() == Path(f['runtime']['python']).resolve()
            and all(importlib.metadata.version(k) == v for k, v in f['runtime']['packages'].items()),
            'Unexpected runtime')
    model = Path(f['model']['root'])
    for name, identity in f['model']['files'].items():
        checked(model/name, identity)
    import subprocess
    require(subprocess.check_output(['git', '-C', str(model), 'rev-parse', 'HEAD'], text=True).strip()
            == f['model']['commit'], 'Unexpected model source')
    prior = f['prior']
    seal = load(checked(Path(prior['root'])/'run.json', prior['seal']))
    require(seal['status'] == 'complete'
            and seal['files']['Bear/36/propagated.png'] == prior['camera36_mask'], 'Old prediction identity differs')
    for i, row in f['frames'].items():
        role, file = FRAMES[i]
        src = checked(Path(row['rgb']), row['image'])
        require(src.name == file and row['role'] == role and row['size'] == list(SIZE), 'Wrong RGB role or raster')
        with Image.open(src) as photo:
            require(photo.mode == 'RGB' and photo.size == SIZE, 'Expected original RGB raster')
        validate_prompt(row['prompt'], 'image-only')
    return out


def atomic_dump(path, payload):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        src = Path(tmp)/'decision.json'
        dump(src, payload)
        os.link(src, path)


def decision(f, out, view, attempt, proposal):
    require(view in f['frames'] and attempt in (1, 2), 'Foreign review target')
    require(set(proposal) <= {'action', 'reason', 'defect', 'prompt', 'candidate_sha256'}
            and proposal.get('action') in ('accept', 'retry', 'reject')
            and isinstance(proposal.get('reason'), str) and bool(proposal['reason'].strip()),
            'RGB review needs a decision and a reason')
    path = out/view/f'attempt-{attempt}'/'candidate.json'
    attempt_record = load(path)
    candidate = checked(path.parent/'mask.png', attempt_record['mask'])
    require(record(candidate)['sha256'] == proposal.get('candidate_sha256'),
            'Review must bind the exact candidate mask SHA-256')
    if proposal['action'] == 'retry':
        require(attempt == 1 and proposal.get('defect') in DEFECTS,
                'Only a documented substantive defect can justify one second prediction')
        revised = proposal.get('prompt', {})
        validate_prompt(revised, 'targeted-image-correction')
        require(any(revised[k] != f['frames'][view]['prompt'][k] for k in ('box', 'points', 'labels')),
                'The second prediction needs a different point or box prompt')
    else:
        require('prompt' not in proposal and 'defect' not in proposal, 'Extra prompts require a retry decision')
    return attempt_record


def submit(f, view, attempt, review):
    out = Path(f['output'])
    require((out/'inputs.json').is_file() and not (out/'run.json').exists(), 'No active targeted run')
    payload = load(review)
    decision(f, out, view, attempt, payload)
    atomic_dump(out/view/f'attempt-{attempt}'/'review.json', payload)


def render_candidate(model, counter, row, out, prompt):
    path = checked(Path(row['rgb']), row['image'])
    with Image.open(path) as photo:
        require(photo.mode == 'RGB' and photo.size == SIZE, 'Original raster differs')
        rgb = np.asarray(photo)
    out.mkdir()
    dump(out/'prompt.json', prompt)
    began = time.monotonic()
    logits = model.image(rgb, prompt, counter)
    require(logits.shape == SIZE[::-1] and np.isfinite(logits).all(), 'Invalid SAM logits')
    mask = logits > 0
    Image.fromarray(mask.astype(np.uint8)*255).save(out/'mask.png')
    np.save(out/'logits.npy', logits.astype(np.float32), allow_pickle=False)
    overlay(rgb, mask).save(out/'overlay.png')
    rgb_prompt = Image.fromarray(rgb)
    draw = ImageDraw.Draw(rgb_prompt)
    pixels = prompt_pixels(prompt, SIZE[::-1])
    draw.rectangle(tuple(pixels['box']), outline='#ffb347', width=3)
    for (x,y), label in zip(pixels['points'], pixels['labels']):
        draw.ellipse((x-6,y-6,x+6,y+6), fill='#65ff00' if label else '#ff3030', outline='black', width=2)
    rgb_prompt.save(out/'prompts-on-rgb.png')
    # Put the candidate receipt last so an operator can see a complete prediction.
    dump(out/'candidate.json', dict(rgb=row['image'], mask=record(out/'mask.png'),
         shape=list(SIZE[::-1]), foreground_pixels=int(mask.sum()), seconds=time.monotonic()-began))


def coordinate_reviews(f, out, model, counter, deadline):
    pending = {i: 1 for i in f['frames']}
    selected = {}
    for i, row in f['frames'].items():
        (out/i).mkdir()
        render_candidate(model, counter, row, out/i/'attempt-1', row['prompt'])
    while pending:
        require(time.monotonic() < deadline, 'RGB review window expired')
        for i, attempt in list(pending.items()):
            path = out/i/f'attempt-{attempt}'/'review.json'
            if not path.is_file():
                continue
            payload = load(path)
            candidate = decision(f, out, i, attempt, payload)
            action = payload['action']
            if action == 'retry':
                require(time.monotonic() < deadline and counter.counts['image_predictions'] < f['work']['max_image_predictions'],
                        'No remaining budget for a revised prompt')
                render_candidate(model, counter, f['frames'][i], out/i/'attempt-2', payload['prompt'])
                pending[i] = 2
                continue
            if action == 'accept':
                require(0 < candidate['foreground_pixels'] < SIZE[0]*SIZE[1], 'Cannot accept a trivial binary mask')
            selected[i] = dict(action=action, attempt=attempt, reason=payload['reason'], candidate=candidate['mask'],
                               review=record(path))
            del pending[i]
        if pending:
            time.sleep(.5)
    return selected


def infer(f, args):
    out = preflight(f, args)
    import torch
    limit = f['resources']
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and torch.cuda.device_count() == 1
            and 'A100' in torch.cuda.get_device_name(0), 'Expected a single visible A100 GPU 0')
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) >= limit['cpu_threads'], 'Insufficient CPU affinity')
    os.sched_setaffinity(0, cpus[:limit['cpu_threads']])
    torch.set_num_threads(limit['cpu_threads'])
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(limit['cuda_allocator_fraction'])
    torch.manual_seed(f['seed'])
    torch.cuda.manual_seed_all(f['seed'])
    model_path = Path(f['model']['root'])
    sys.path.insert(0, str(model_path))
    sam = importlib.import_module('sam2')
    require(Path(sam.__file__).resolve().parent == model_path/'sam2', 'Unexpected loaded SAM package')

    def stop(signum, _):
        raise TimeoutError(f'Targeted mask worker stopped by signal {signum}')

    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    status = 'partial'
    error = None
    selected = {}
    counter = Budget({'model_loads': f['work']['model_loads'], 'image_predictions': f['work']['max_image_predictions']})
    out.mkdir()
    shutil.copyfile(FREEZE, out/'freeze.json')
    shutil.copyfile(args.authorization, out/'authorization.json')
    dump(out/'inputs.json', f['frames'])
    try:
        model = SAM21(model_path/f['model']['checkpoint'], 'cuda:0', counter, video=False)
        selected = coordinate_reviews(f, out, model, counter, started+limit['review_deadline_seconds'])
        torch.cuda.synchronize()
        require(sum(x.stat().st_size for x in out.rglob('*') if x.is_file()) <= limit['output_bytes'],
                'Targeted output bounds exceeded')
        status = 'complete' if all(x['action'] == 'accept' for x in selected.values()) else 'inadequate'
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        dump(out/'run.json', dict(status=status, error=error, commit=args.commit, freeze_sha256=args.freeze_sha256,
            selected=selected, work=dict(counter.counts), elapsed_seconds=time.monotonic()-started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(), peak_host_RSS_bytes=1024*resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss,
            files={p.relative_to(out).as_posix():record(p) for p in sorted(out.rglob('*')) if p.is_file()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest='phase', required=True)
    for phase in ('preflight', 'infer'):
        command = phases.add_parser(phase)
        command.add_argument('--commit', required=True)
        command.add_argument('--freeze-sha256', required=True)
        command.add_argument('--authorization', type=Path, required=True)
    review = phases.add_parser('review')
    review.add_argument('camera', choices=FRAMES)
    review.add_argument('attempt', type=int, choices=(1, 2))
    review.add_argument('review_file', type=Path)
    args = parser.parse_args()
    f = plan()
    if args.phase == 'infer':
        infer(f, args)
    elif args.phase == 'preflight':
        print(preflight(f, args))
    else:
        submit(f, args.camera, args.attempt, args.review_file)


if __name__ == '__main__':
    main()
