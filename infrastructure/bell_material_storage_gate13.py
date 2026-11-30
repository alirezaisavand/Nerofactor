"""Cooperative logical-byte accounting for the single Gate 13 arm writer."""
from contextlib import contextmanager
import json
from pathlib import Path

from infrastructure.signatures import require


def inventory(root):
    return {p.relative_to(root): p.stat().st_size for p in root.rglob('*') if p.is_file()}


def scientific_files(sizes):
    return {p: size for p, size in sizes.items() if p.parts[0] != 'runtime'}


class OutputBytes:
    def __init__(self, root, limit):
        self.root = Path(root)
        self.limit = limit
        self.sizes = {}
        self.total = 0
        self.peak = 0
        self.reconciliations = 0

    def check(self, extra=0):
        require(self.total + extra < self.limit, 'Owned output cap reached')

    def _set(self, path, size):
        key = Path(path).relative_to(self.root)
        self.total += size - self.sizes.get(key, 0)
        self.sizes[key] = size
        self.peak = max(self.peak, self.total)
        self.check()

    def file(self, path):
        path = Path(path)
        self._set(path, path.stat().st_size)

    def view(self, path):
        # A fresh, flat directory created by the existing visualization writer.
        for child in path.iterdir():
            require(child.is_file(), 'Unexpected nested visualization output')
            self.file(child)

    def text(self, path, text):
        self.check(len(text.encode('utf-8')))
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
        self.file(path)

    def json(self, path, value):
        self.text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')

    def progress(self, report):
        pending = self.root / 'progress.next'
        current = self.root / 'progress.json'
        self.text(pending, json.dumps(report, indent=2, allow_nan=False) + '\n')
        pending.replace(current)
        size = self.sizes.pop(pending.relative_to(self.root))
        self.total -= size
        self._set(current, size)

    @contextmanager
    def training_log(self, path):
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            self._set(path, 0)
            yield TrainingLog(self, path, stream)

    def reconcile(self, *, failure=False):
        actual = inventory(self.root)
        # Native library cache files do not pass through an application writer.
        if not failure:
            require(scientific_files(actual) == scientific_files(self.sizes), 'Owned output ledger differs from disk inventory')
        self.sizes = actual
        self.total = sum(actual.values())
        self.peak = max(self.peak, self.total)
        self.reconciliations += 1
        if not failure:
            self.check()

    def receipt(self, report):
        failed = report['status'] != 'complete'
        if failed:
            self.reconcile(failure=True)
        report['storage_accounting'] = dict(bytes_before_receipt=self.total, peak_observed_bytes=self.peak,
                                            full_reconciliations=self.reconciliations)
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n'
        if failed and self.total + len(payload.encode('utf-8')) >= self.limit:
            # Preserve the original failure and existing outputs if no receipt fits.
            print('Failure receipt did not fit within the owned output cap', flush=True)
            return
        self.text(self.root / 'recovery.json', payload)


class TrainingLog:
    def __init__(self, ledger, path, stream):
        self.ledger, self.path, self.stream = ledger, path, stream
        self.size = 0

    def write(self, text):
        count = len(text.encode('utf-8'))
        self.ledger.check(count)
        self.stream.write(text)
        self.size += count
        self.ledger._set(self.path, self.size)

    def flush(self):
        self.stream.flush()
        require(self.path.stat().st_size == self.size, 'Training log size differs after flush')
