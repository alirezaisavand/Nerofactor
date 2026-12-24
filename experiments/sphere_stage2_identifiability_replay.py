"""Reuse V2's verified targets and verify the bounded B-K derivative witness."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from benchmarks import bell_practical_joint_gate23 as m
from experiments import sphere_stage2_identifiability as plan
from experiments.run_sphere_stage2_identifiability import context
from infrastructure.signatures import require

g = plan.g
V2_MANIFEST = 'docs/results/anisotropic_geometry/stage2-identifiability-v2/execution-manifest.json'
V2_FREEZE = 'docs/protocols/SPHERE_STAGE2_IDENTIFIABILITY_V2.freeze.json'
V2_PROTOCOL = 'sphere-stage2-identifiability-v2'


def source_binding():
    manifest = g.read(plan.ROOT/V2_MANIFEST)
    root = Path(manifest['source_output'])
    prior = {k:manifest[k] for k in ('protocol','commit','freeze_sha256','authorization_sha256')}
    require(prior['protocol']==V2_PROTOCOL and manifest['host_exit']==1
            and manifest['stages']['reference']['native_exit']==manifest['stages']['reference']['verifier_exit']==0
            and manifest['stages']['B-K']['optimizer_updates']==plan.FAIL_STEP
            and manifest['stages']['B-K']['error']=='SignatureError: '+plan.REPLAY_ERROR,
            'Detached V2 scientific or failure admission')
    require(g.digest(plan.ROOT/V2_FREEZE)==prior['freeze_sha256']
            and g.digest(root/'authorization.json')==prior['authorization_sha256']
            and g.digest(root/'freeze.json')==prior['freeze_sha256'], 'Archived V2 authorization differs')
    evidence = {k:manifest['root_files'][k] for k in ('authored-compatibility.json',
                 'reference-exit-code.txt','reference-verify-reference-exit-code.txt')}
    evidence['reference/receipt.json'] = manifest['stages']['reference']['receipt']
    for file,identity in evidence.items():
        g.check(root/file,identity)
    prior_partial = manifest['partial_B_K']['files']
    replay_files = {k:prior_partial[k] for k in ('initial.json','training.jsonl','photometric-indices.u32le',
                            'gaussian-tapes.jsonl','sampling-tapes.jsonl')}
    for name,identity in replay_files.items():
        g.check(root/'B-K'/m.ARM/name,identity)
    datasets = {source:g.item(root/'data'/source/'admission.json') for source in ('beckmann','cycles')}
    return dict(root=str(root),manifest=g.item(plan.ROOT/V2_MANIFEST),prior=prior,
                evidence=evidence,dataset_admissions=datasets,prefix_files=replay_files)


def reuse_reference(f,args,destination):
    bound = f['v2_reference']
    require(bound==source_binding(),'Archived reference or replay binding differs')
    prior = Path(bound['root'])
    evidence = bound['evidence']
    authored = g.read(g.check(prior/'authored-compatibility.json',evidence['authored-compatibility.json']))
    receipt_file = g.check(prior/'reference/receipt.json',evidence['reference/receipt.json'])
    receipt = g.read(receipt_file)
    require(all(authored.get(k)==receipt.get(k)==v for k,v in bound['prior'].items())
            and authored['admission_draws']==512 and authored['admitted']
            and authored['reference_receipt']==evidence['reference/receipt.json']
            and authored['cumulative']==receipt['validation']['native_cumulative']
            and receipt['validation']['sensitivity']['passed'], 'Unadmitted reused authored reference')
    for source,identity in bound['dataset_admissions'].items():
        old_root = prior/'data'/source
        a = g.read(g.check(old_root/'admission.json',identity))
        require(all(a.get(k)==v for k,v in bound['prior'].items()) and a['source']==source
                and a['reference_receipt']==evidence['reference/receipt.json'], 'Wrong prior RGB dataset')
        m.verify_files(old_root,dict(a['files'],**{'admission.json':identity}))
        new_root = destination/'data'/source
        new_root.mkdir(parents=True)
        for name,item in a['files'].items():
            target = new_root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            copyfile(old_root/name,target)
            g.check(target,item)
        g.write(new_root/'admission.json',dict(a,**context(args),archived_admission=identity))
    (destination/'reference').mkdir()
    copyfile(receipt_file,destination/'reference/receipt.json')
    copyfile(prior/'authored-compatibility.json',destination/'authored-compatibility.json')
    public = destination/'compatibility'
    public.mkdir()
    g.write(public/'public-admission.json',dict(context(args),reference_receipt=evidence['reference/receipt.json'],
        gate=authored['cumulative']['512']['RGB'],sensitivity_passed=True,aligned_passed=True,
        archived_execution=bound['prior']))
    g.write(public/'public-identity.json',g.item(public/'public-admission.json'))
    g.write(destination/'reference-reuse.json',dict(context(args),v2=bound,generated_directions=0))


def prefix_check(f,folder,corrected):
    bound = f['v2_reference']
    old = Path(bound['root'])/'B-K'/m.ARM

    def read(name):
        return g.check(old/name,bound['prefix_files'][name]).read_bytes()

    require((folder/'initial.json').read_bytes()==read('initial.json'),'B-K initializer differs from V2')
    for name in ('photometric-indices.u32le','gaussian-tapes.jsonl','sampling-tapes.jsonl'):
        archive = read(name)
        current = (folder/name).read_bytes()
        require((current.startswith(archive) if corrected else current==archive),
                'B-K prefix random input differs: '+name)
    rows = [json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines()]
    expected = [json.loads(line) for line in read('training.jsonl').splitlines()]
    require(len(expected)==plan.FAIL_STEP, 'Unexpected V2 prefix length')
    if corrected:
        require(len(rows)>plan.FAIL_STEP and rows[plan.FAIL_STEP]['completed_updates']==plan.FAIL_STEP+1,
                'Corrected B-K did not complete the V2 failure update')
    else:
        require(len(rows)==len(expected) and [r['completed_updates'] for r in rows]==list(range(1,plan.FAIL_STEP+1)),
                'Original B-K replay update count differs')
        keys = ['RGB_loss','material_prior','diffuse_white_prior','preclip_gradient_l2']
        np.testing.assert_allclose([[r[k] for k in keys] for r in rows],
                                   [[r[k] for k in keys] for r in expected],atol=2e-7,rtol=2e-5)
    z = m.numeric(folder/'hdr-gradient-witness.npz')
    count,invalid,upstream_bad,pole_invalid = map(int,z['counts'])
    require(int(z['step'])==plan.FAIL_STEP and 0<len(z['rows'])<=64
            and 0<count<=512*1536 and not upstream_bad, 'Detached HDR backward witness')
    if corrected:
        require(invalid==pole_invalid==0 and z['input_adjoint_finite'].all()
                and z['output_adjoint_finite'].all(), 'Corrected fixed HDR produced a nonfinite direction gradient')
    else:
        require(invalid>=pole_invalid>0 and (~z['input_adjoint_finite']).any()
                and z['output_adjoint_finite'].all(), 'Original HDR pole gradient failure was not localized')
    return dict(lookup_rays=count,nonfinite_direction_adjoints=invalid,nonfinite_RGB_adjoints=upstream_bad,
                rounded_pole_nonfinite_direction_adjoints=pole_invalid,step=int(z['step']),
                witness=g.item(folder/'hdr-gradient-witness.npz'))


def verify_replay(f,args,root):
    from experiments.analyze_sphere_stage2_identifiability import completed

    completed(root,'B-K-replay')
    folder = root/'B-K-replay'/m.ARM
    r = g.read(folder/'recovery.json')
    require(all(r.get(k)==v for k,v in context(args).items()) and r['status']=='failed'
            and r['error']=='SignatureError: '+plan.REPLAY_ERROR and r['optimizer_returns']==plan.FAIL_STEP
            and r['benchmark_sha256']==g.digest(root/'data/beckmann/admission.json')
            and r['initial']==f['ambient_initial'] and r['geometry']=='B-K'
            and r['counters']==f['replay_work'] and r['paired_initial_gate']['passed']
            and r['physical_tensor_admission']['passed'] and not list(folder.glob('checkpoint-*.pth')),
            'Original B-K replay did not reproduce the expected stop')
    result = prefix_check(f,folder,corrected=False)
    g.write(root/'replay-verification.json',dict(context(args),admitted=True,checkpoint_reads=0,
                                                receipt=g.item(folder/'recovery.json'),**result))
