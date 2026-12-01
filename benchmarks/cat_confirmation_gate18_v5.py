"""Freeze the unchanged Cat training recipes with the verified diffuse audit."""
from hashlib import sha256
from pathlib import Path
from textwrap import indent

from benchmarks import cat_confirmation_gate18_v4 as v4
from experiments import cat_diffuse_compatibility_gate18 as diagnostic

ROOT = v4.ROOT
PROTOCOL = 'cat-independent-material-confirmation-gate18-v5'
FREEZE = 'docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V5.freeze.json'
MANIFEST = 'docs/results/publication_gate18/diffuse-diagnostic-v1/manifest.json'
DIAGNOSTIC_SHA = '506e1239e7529941607356032c3e2e2a43b135351a1b0739a2dbb6f87663054a'
SOURCES = (v4.FREEZE, diagnostic.FREEZE, MANIFEST,
           'docs/results/publication_gate18/diffuse-diagnostic-v1/RESULTS.md',
           'benchmarks/cat_confirmation_gate18_v5.py', 'experiments/cat_confirmation_gate18_v5.py',
           'experiments/run_cat_confirmation_gate18_v5.sh', 'tests/scientific/test_cat_confirmation_gate18_v5.py',
           'docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V5.md')


def __getattr__(name):
    return getattr(v4, name)


def trainer_source(arm):
    from experiments.bell_tensor_gate16_v2 import replace
    from experiments.train_cat_confirmation_gate18 import trainer_source as previous

    # Both the tensor renderer and K1 draw specular samples before invoking
    # the shared diffuse sampler. The hook only wraps the admission forward.
    forward = """                if tensor_plan:
                    u=tensor_math.frame(n)
                    q=tensor_math.chart_q(mx,my,axis,u)
                    o=shader.shade_tensor(p,n,wo,q,u,kd,metallic,900000+draw,False)
                else:
                    _,o=shader.shade_anisotropic_mixed(p,n,wo,mx,my,metallic,kd,rotation,(rotation+1)/2,None,False)
"""
    return replace(previous(arm), (
        ("with evaluation_scope(shader,torch,np),torch.no_grad(),native_tensor_default(torch),light_path('compatibility',32):",
         "with evaluation_scope(shader,torch,np) as admission_scope,torch.no_grad(),native_tensor_default(torch),light_path('compatibility',32):"),
        (forward, '                with acquisition.compatibility_diffuse(shader,draw,torch):\n' + indent(forward, '    ')),
        ('        coarse,reference=acquisition.compatibility_rgb(58,ix)',
         "        report['compatibility_diffuse']=acquisition.compatibility_witness(admission_scope,first['pixel_indices'][ix])\n"
         '        coarse,reference=acquisition.compatibility_rgb(58,ix)'),
    ))


def definition(out):
    from experiments.train_cat_confirmation_gate18 import trainer_source as previous

    old = diagnostic.original()
    completed = diagnostic.freeze(DIAGNOSTIC_SHA, old)
    proof = v4.read(ROOT / MANIFEST)
    v4.require(proof['freeze_sha256'] == DIAGNOSTIC_SHA and proof['source_output'] == completed['host_output']
               and proof['reference'] == completed['reference']
               and proof['reference_freeze_sha256'] == old['reference_freeze_sha256']
               and proof['camera'] == completed['camera'] and proof['pixels'] == completed['pixels']
               and proof['optimizer_returns'] == 0 and proof['work'] == completed['work']
               and proof['fixed_diffuse_explains_failed_channels']
               and proof['evidence_supports_prospective_azimuth_audit'] and all(proof['checks'].values())
               and not proof['training_admitted'], 'Cat diffuse diagnostic does not support this continuation')
    witness = dict(policy='rotated_azimuth_v1', camera=completed['camera'], pixels=completed['pixels'],
                   seed_diffuse=completed['seed_rotated_diffuse'], seed_specular=completed['seed_specular'],
                   diffuse_samples=diagnostic.DIFFUSE, radial_strata_randomized=False)
    arms = {}
    for arm, recipe in old['arms'].items():
        v4.require(sha256(previous(arm).encode()).hexdigest() == recipe['trainer_sha256'],
                   'Cat v4 trainer differs')
        arms[arm] = dict(recipe, protocol=PROTOCOL, trainer_sha256=sha256(trainer_source(arm).encode()).hexdigest())
    return dict(old, protocol=PROTOCOL, host_output=str(out), arms=arms, compatibility_diffuse=witness,
                completed_diagnostic=completed['host_output'], diagnostic_manifest=v4.item(ROOT / MANIFEST),
                sources={name: v4.digest(ROOT / name) for name in SOURCES})


def freeze(path, sha):
    v4.require(path == ROOT / FREEZE and v4.digest(path) == sha, 'Foreign Cat Gate 18 v5 freeze')
    f = v4.read(path)
    out = Path(f['host_output'])
    v4.require(out.resolve() == out and out.parent == Path('/home/isavand/paper/evidence')
               and out.name.startswith('cat-confirmation-gate18-v5-') and f == definition(out),
               'Cat v5 freeze differs')
    return f


def authorization(f, commit, sha):
    return dict(v4.authorization(f, commit, sha), protocol=PROTOCOL,
                diagnostic_manifest=f['diagnostic_manifest'], compatibility_diffuse=f['compatibility_diffuse'])


def paths(f, native=False):
    return dict(v4.paths(f, native), completed_diagnostic=(
                Path('/inputs/completed_diagnostic') if native else Path(f['completed_diagnostic'])))


def ensure_inputs(f, p):
    inv = v4.ensure_inputs(f, p)
    proof = v4.read(v4.check(ROOT / MANIFEST, f['diagnostic_manifest']))
    for name, identity in proof['artifacts'].items():
        v4.check(p['completed_diagnostic'] / name, identity)
    return inv
