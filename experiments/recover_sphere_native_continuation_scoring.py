"""One separately approved CPU scoring pass over the completed Sphere continuation."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import sphere_native_continuation as native
from experiments import sphere_native_continuation_score as score
from infrastructure.signatures import require

g = native.g
FREEZE = 'docs/protocols/SPHERE_V2_NATIVE_CONTINUATION_CPU_SCORING_V1.freeze.json'
PROTOCOL = 'sphere-v2-native-continuation-cpu-scoring-v1'
OUTPUT = Path('/home/isavand/paper/evidence/sphere-v2-native-continuation-cpu-scoring-v1-415baf29bc864587aaa5c12dfd7879da')
ORIGINAL = dict(commit='14dddc05ed1cf32922fb08ca23f6f8c6dae28669',
                freeze_sha256='fc91b6f9f0937e37db2e2f39d826b50eee0a5e931a5082bee6990c43ceda9634',
                authorization_sha256='140ea6e6041b3cc03694310f77b5c6014abf817af92adbc9838a8ce458949d78')
FAILURE = 'UnboundLocalError: cannot access local variable'
CORRECTED = ('experiments/sphere_native_continuation_score.py', 'tests/test_sphere_native_continuation.py')


def parent_plan():
    root = Path(native.OUTPUT)
    g.check(root/'freeze.json', g.item(native.ROOT/native.FREEZE))
    f = g.read(root/'freeze.json')
    require(g.digest(root/'freeze.json') == ORIGINAL['freeze_sha256'], 'Different native freeze')
    args = SimpleNamespace(**ORIGINAL)
    native.approval(f,args,root/'authorization.json')
    return f,args,root


def proposal():
    f,_,root = parent_plan()
    files = {name:g.item(native.ROOT/name) for name in (*CORRECTED, 'experiments/recover_sphere_native_continuation_scoring.py')}
    artifacts = ['freeze.json','authorization.json','successor.json','successor-admission.json',
                 'training-comparison.json','verify-console.txt','host-console.txt','host-exit-code.txt']
    for phase in native.PHASES:
        status = '1' if phase == 'verify' else '0'
        name = phase+'-exit-code.txt'
        require((root/name).read_text().strip() == status, 'Unexpected archived phase status')
        artifacts.append(name)
        if '/' in phase:
            artifacts.append(phase+'-container-absent.txt')
            arm,mode = phase.split('/')
            artifacts.append(phase+('/training.json' if mode=='train' else '/evaluation.json'))
    require((root/'host-exit-code.txt').read_text().strip() == '1'
            and FAILURE in (root/'verify-console.txt').read_text()
            and not any((root/'analysis').iterdir()), 'Expected the archived pre-scoring failure')
    return dict(protocol=PROTOCOL, output=str(OUTPUT), original=ORIGINAL, sources=files,
                input_root=str(root), input_receipts={name:g.item(root/name) for name in artifacts},
                scoring=f['scoring'], watchdog_seconds=f['resources']['verify_watchdog_seconds'],
                kill_grace_seconds=30, virtual_memory_kib=67108864, gpu_calls=0,
                checkpoint_deserializations=0, optimizer_updates=0, extraction_calls=0, retries=0)


def authorization(plan,commit,digest):
    return dict(approved=True, launches=1, commit=commit, freeze_sha256=digest, plan=plan)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorization',required=True,type=Path)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--freeze-sha256',required=True)
    args=parser.parse_args()
    native.pilot.baseline.clean(args.commit)
    f,parent_args,root=parent_plan()
    freeze=native.ROOT/FREEZE
    plan=g.read(freeze)
    require(g.digest(freeze)==args.freeze_sha256 and plan==proposal(), 'Scoring recovery freeze differs')
    require(g.read(args.authorization)==authorization(plan,args.commit,args.freeze_sha256),
            'Exact CPU scoring authorization required')
    for name,item in f['project_files'].items():
        if name not in CORRECTED:
            g.check(native.ROOT/name,item)
    OUTPUT.mkdir()
    (OUTPUT/'freeze.json').write_bytes(freeze.read_bytes())
    (OUTPUT/'authorization.json').write_bytes(args.authorization.read_bytes())
    score.verify(f,parent_args,root,destination=OUTPUT)


if __name__=='__main__':
    main()
