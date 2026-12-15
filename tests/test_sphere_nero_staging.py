"""CPU-only integration at the real Python stage and bounded shell boundary."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from benchmarks import bell_nero_gate29 as gate
from benchmarks import sphere_nero_baseline as b

ENTRY = 'experiments/run_sphere_nero_baseline.py'
LAUNCHER = 'experiments/run_sphere_nero_baseline.sh'


def run(command, env, cwd, *, check=True):
    return subprocess.run(command, cwd=cwd, env=env, check=check, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)


def test_bounded_staging():
    with tempfile.TemporaryDirectory(prefix='sphere-stage-') as workspace:
        root = Path(workspace)
        source, out, bin_dir = (root/name for name in ('source', 'output', 'bin'))
        for directory in (source, out, bin_dir):
            directory.mkdir()
        f = b.proposal()
        f['output'] = str(out)
        for name in f['project_files']:
            destination = source/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(b.ROOT/name, destination)
        (source/b.FREEZE).parent.mkdir(parents=True, exist_ok=True)
        gate.write(source/b.FREEZE, f)
        shutil.copyfile(source/b.FREEZE, out/'freeze.json')
        freeze_sha = gate.digest(source/b.FREEZE)

        # Intercept the first Docker call and make every possible GPU tool a stub.
        # The real launcher and staging CLI run up to this boundary.
        marker = root/'docker-called'
        for name in ('docker', 'nvidia-smi'):
            tool = bin_dir/name
            tool.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$SPHERE_TEST_MARKER"\nexit 43\n')
            tool.chmod(0o755)
        env = dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}', CUDA_VISIBLE_DEVICES='',
                   SPHERE_TEST_MARKER=str(marker), PYTHONDONTWRITEBYTECODE='1',
                   TMUX='/tmp/sphere-cpu-fixture,4242,0')
        run(['git', 'init', '-q'], env, source)
        run(['git', 'add', '.'], env, source)
        run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
             'commit', '-qm', 'Isolated staging fixture'], env, source)
        commit = run(['git', 'rev-parse', 'HEAD'], env, source).stdout.strip()
        gate.write(out/'authorization.json', b.authorization(f, commit, freeze_sha))
        args = ['bash', LAUNCHER, '--bounded', str(source), str(out), '4242',
                commit, freeze_sha, gate.digest(out/'authorization.json')]

        result = run(args, env, source, check=False)
        assert result.returncode == 1, (result.stderr, (out/'host-console.txt').read_text())
        assert marker.read_text().splitlines() == [f"image inspect --format {{{{.Id}}}} {f['image']}"]
        assert (out/'host-exit-code.txt').read_text().strip() == '1'
        staged = {p.relative_to(out/'worker').as_posix() for p in (out/'worker').rglob('*') if p.is_file()}
        assert staged == set(f['training_code']) | {b.FREEZE, 'training-worker'}
        assert gate.digest(out/'worker'/b.FREEZE) == freeze_sha
        assert not (out/'image-id.txt').exists()

        # Replace only the sandbox fixture's CLI with a producer of broken stdout.
        # The actual shell consumer must reject each message before invoking Docker.
        valid = [str(out), f['image'], f['arms']['N-I']['rgb_root'],
                 f['arms']['N-A']['rgb_root'], f['outside_mask_path'], f['jit_cache_root']]
        examples = {
            'empty': [],
            'short': valid[:5],
            'extra': valid + ['unexpected diagnostic'],
            'path': valid[:2] + ['relative/path'] + valid[3:],
            'digest': valid[:1] + ['image:latest'] + valid[2:],
            'output': ['/tmp/other-output'] + valid[1:],
        }
        for label, lines in examples.items():
            marker.unlink(missing_ok=True)
            (out/'host-console.txt').write_text('')
            (source/ENTRY).write_text('for line in '+repr(lines)+':\n    print(line)\n')
            result = run(args, env, source, check=False)
            log = (out/'host-console.txt').read_text()
            assert result.returncode == 1 and (out/'host-exit-code.txt').read_text().strip() == '1', label
            assert 'Sphere baseline stage settings:' in log and 'unbound variable' not in log, (label, log)
            assert not marker.exists() and not (out/'image-id.txt').exists(), label

        result = run(['bash', LAUNCHER, '--bounded'], env, source, check=False)
        assert result.returncode == 2 and 'invalid bounded invocation' in result.stderr


if __name__ == '__main__':
    test_bounded_staging()
    print('PASS: real stage CLI accepted, six invalid records rejected, invalid launcher arguments rejected.')
