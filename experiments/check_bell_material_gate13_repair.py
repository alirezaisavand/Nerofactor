"""Benchmark the output guard and replay saved metrics without native execution."""
import argparse
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_material_geometry_gate13_v2 as prior
from experiments.analyze_bell_material_geometry_gate13_v3 import endpoint_reader
from infrastructure.bell_material_storage_gate13 import OutputBytes
from infrastructure.bell_orientation_replay_gate13 import OrientationReplay

PRIOR_SHA = '3a91ed2ef74e013dc579789a54d95a44f45623d0912868ee353f484d9627e64e'
SAVED = (0, 2000, 4000, 6000)


def storage_benchmark(root, limit):
    ledger = OutputBytes(root, limit)
    for name in ('initial.json', 'initialization-witness.json', 'native-reference-gate.npz',
                 'progress.json', 'photometric-indices.u32le', 'sampling-tapes.jsonl',
                 'training.jsonl', 'recovery.json'):
        ledger.file(root/name)
    views = []
    for step in SAVED:
        destination = root/f'step-{step:05d}'
        if step:
            ledger.file(root/f'checkpoint-{step:05d}.pth')
        for camera in prior.panel():
            directory = destination/f'camera-{camera}'
            views.append(directory)
            ledger.view(directory)
            ledger.file(destination/f'camera-{camera}-errors.npz')
            ledger.file(root/'native-draws'/f'step-{step:05d}-camera-{camera}.npz')
        for name in ('metrics.json', 'illumination.npz', 'illumination-preview.png'):
            ledger.file(destination/name)
    ledger.reconcile()
    sample_paths = (root/'photometric-indices.u32le', root/'sampling-tapes.jsonl')
    scans, cache_checks, append_stats, view_stats = [], [], [], []
    for _ in range(5):
        started = time.perf_counter()
        original_bytes = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        scans.append(time.perf_counter() - started)
        started = time.perf_counter()
        for _ in range(100_000):
            ledger.check()
        cache_checks.append((time.perf_counter() - started) / 100_000)
        started = time.perf_counter()
        for _ in range(5000):
            for path in sample_paths:
                ledger.file(path)
        append_stats.append((time.perf_counter() - started) / 10_000)
        started = time.perf_counter()
        for directory in views:
            ledger.view(directory)
        view_stats.append((time.perf_counter() - started) / len(views))
        ledger.reconcile()
        assert original_bytes == ledger.total
    return dict(archive_files=len(ledger.sizes), logical_bytes=ledger.total, view_directories=len(views),
                known_write_boundaries_reconcile_exactly=True,
                medians_seconds=dict(original_full_tree_check=statistics.median(scans),
                    cached_check=statistics.median(cache_checks), append_stat=statistics.median(append_stats),
                    flat_view_accounting=statistics.median(view_stats)),
                original_full_tree_check_seconds=scans,
                scope='Read-only host artifact accounting. CPU timings exclude serialization and GPU work.')


def check(angular_only):
    f = prior.freeze(prior.ROOT/prior.FREEZE, PRIOR_SHA)
    batch = Path(f['host_output'])
    root = batch/'K1-Oracle'
    _, data = prior.dataset(f, prior.paths(), 'oracle')
    replay = OrientationReplay()
    read_endpoint = endpoint_reader(replay)
    for step in SAVED:
        for camera, view in data.items():
            read_endpoint(root, step, camera, view)
    assert replay.observations == len(SAVED)*f['support']['evaluation_observations']
    return dict(runtime=dict(python=sys.version.split()[0], numpy=np.__version__),
                native_runtime=prior.read(root/'recovery.json')['runtime'],
                prior_freeze_sha256=PRIOR_SHA, archived_steps=list(SAVED),
                replay=replay.report(), other_endpoint_checks='passed at inherited bounds',
                archived_v2_batch_complete=False,
                storage=None if angular_only else storage_benchmark(root, f['resources']['output_bytes_per_arm']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--angular-only', action='store_true')
    args = parser.parse_args()
    prior.write(args.output, check(args.angular_only))
