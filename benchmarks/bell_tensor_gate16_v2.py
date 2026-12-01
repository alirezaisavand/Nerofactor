"""Bind the original matched tensor experiment to the FP64 map audit."""
from hashlib import sha256
from pathlib import Path

from benchmarks import bell_tensor_gate16 as original

ROOT, read, write, check, item, digest, require = (
    original.ROOT, original.read, original.write, original.check, original.item, original.digest, original.require
)
PROTOCOL = 'bell-directional-final-tensor-pair-gate16-v2'
FREEZE = 'docs/protocols/BELL_TENSOR_DIRECTIONAL_GATE16_V2.freeze.json'
V1_SHA = 'e1298df52d07e0cd7519ca6a29381f5cc29f818b68a892f29cf7f73f20d1c386'
FAILURE = 'docs/results/publication_gate16/failure-v1/publication-manifest.json'
REPLAY = 'docs/results/publication_gate16/preparation-v2/illumination-audit-replay.json'
SOURCES = (*original.SOURCES, original.FREEZE, FAILURE, REPLAY,
           'benchmarks/bell_tensor_gate16_v2.py', 'experiments/bell_tensor_gate16_v2.py',
           'experiments/run_bell_tensor_gate16_v2.sh',
           'docs/protocols/BELL_TENSOR_DIRECTIONAL_GATE16_V2.md',
           'tests/scientific/test_bell_tensor_gate16_v2.py')


def __getattr__(name):
    return getattr(original, name)


def definition(out):
    from experiments.bell_tensor_gate16_v2 import PRECISIONS, trainer_source
    from benchmarks.bell_known_l2_v1 import LIGHT_POLICY

    v1 = original.freeze(ROOT/original.FREEZE, V1_SHA)
    failure = read(ROOT/FAILURE)
    replay = read(ROOT/REPLAY)
    require(failure['freeze_sha256']==V1_SHA and failure['evidence_output']==v1['host_output']
            and failure['phases']['Final-Chart']['optimizer_updates']==0
            and replay['original_failure_manifest']==item(ROOT/FAILURE)
            and replay['intended_L1']['passed'] and not any(control['passed'] for control in replay['wrong_lights'].values()),
            'Original stop or FP64 replay evidence differs')
    trainer_sha = sha256(trainer_source().encode()).hexdigest()
    return dict(v1, protocol=PROTOCOL, host_output=str(out), prior_freeze_sha256=V1_SHA,
                prior_failure=item(ROOT/FAILURE), saved_map_replay=item(ROOT/REPLAY),
                illumination_audit=dict(precisions=PRECISIONS, maximum_absolute=LIGHT_POLICY['map_max_abs'],
                                        relative_L2=LIGHT_POLICY['map_relative_L2']),
                arms={arm:dict(recipe,protocol=PROTOCOL,trainer_sha256=trainer_sha)
                      for arm,recipe in v1['arms'].items()},
                sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(path, sha):
    require(path==ROOT/FREEZE and digest(path)==sha, 'Foreign Gate 16 v2 freeze path or digest')
    f=read(path)
    out=Path(f['host_output'])
    require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-tensor-gate16-v2-') and f==definition(out), 'Gate 16 v2 definition differs')
    return f


def authorization(f, commit, sha):
    return dict(original.authorization(f,commit,sha), protocol=PROTOCOL,
                illumination_audit=f['illumination_audit'],prior_failure=f['prior_failure'],
                prior_freeze_sha256=f['prior_freeze_sha256'],saved_map_replay=f['saved_map_replay'])
