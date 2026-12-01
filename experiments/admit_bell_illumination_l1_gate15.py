"""Make a separate file-only L1 admission. No checkpoint loading, training or ray tracing."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_illumination_gate15_v2 as m
from experiments.prepare_bell_gate13_relighting import endpoint_material


def review():
    old = m.original
    published = m.read(m.ROOT/m.FAILURE)
    f = old.freeze(m.V1_SHA,verify_archives=True)
    batch = Path(f['host_output'])
    m.require(published['evidence_output']==str(batch) and published['freeze_sha256']==m.V1_SHA,
              'Original Gate 15 execution differs')
    for name in ('saved-analysis.json','reference-receipt.json','L1-console.txt'):
        m.check(m.ROOT/m.RESULTS/'failure-v1'/name,published['files'][name])
    replay = m.read(m.ROOT/m.RESULTS/'failure-v1/saved-analysis.json')
    authorization = batch/'authorization.json'
    commit = published['execution_commit']
    m.require(m.read(authorization)==old.authorization(f,commit,m.V1_SHA)
              and m.digest(authorization)==published['authorization_sha256']
              and m.digest(batch/'freeze.json')==m.V1_SHA
              and (batch/'image-id.txt').read_text().strip()==f['image'],
              'Wrong original authorization or image')
    manifest = m.manifest_path(published)
    m.check(manifest,published['offline_evidence'][str(manifest)])
    snapshot = m.read(manifest)
    files = snapshot['files']
    m.require(snapshot['batch']==str(batch) and snapshot['identities_recorded_after_failed_native_finalization']
              and len(files)==published['raw_file_count']
              and not any((batch/name).exists() for name in ('L01','held','analysis')),
              'Post-failure archive or unstarted-stage inventory changed')
    for phase in ('L1','references'):
        for tail in ('exit-code','container-absent'):
            name=f'{phase}-{tail}.txt'
            m.check(batch/name,files[name])
        m.require((batch/f'{phase}-exit-code.txt').read_text().strip()==('1' if phase=='L1' else '0')
                  and (batch/f'{phase}-container-absent.txt').read_text().strip()=='absent',
                  'Original stop or cleanup differs')
    l1, ref = 'L1/recovery.json','references/receipt.json'
    for phase,name in [('L1',l1),('references',ref)]:
        m.check(batch/name,published['phases'][phase]['receipt'])
    failed, references = m.read(batch/l1),m.read(batch/ref)
    m.require(failed['status']=='failed' and failed['scientific_work_complete'] is False
              and failed['cleanup_verified'] and not failed.get('outputs')
              and failed['error']=='SignatureError: Gate 13 v3 freeze differs'
              and 'line 664, in train' in failed['traceback']
              and failed['optimizer_returns']==10000 and failed['counters']==f['arms']['L1']['work']
              and [x['step'] for x in failed['saved_endpoints']]==f['steps']
              and references['status']=='complete' and references['cleanup_verified']
              and all(r['commit']==commit and r['freeze_sha256']==m.V1_SHA
                      and r['authorization_sha256']==published['authorization_sha256']
                      and r['backend']==f['backend'] for r in (failed,references)),
              'Failure must follow the complete original scientific loop and exact reference phase')
    m.require(replay['status']=='incomplete_failed_post_training_freeze_dispatch'
              and replay['source_commit']==commit and replay['freeze_sha256']==m.V1_SHA
              and replay['authorization_sha256']==published['authorization_sha256']
              and set(replay['metrics'])==set(map(str,f['steps']))
              and replay['orientation_replay']['observations']==2*len(f['steps'])*f['support']['evaluation_observations']
              and replay['native_compatibility_replay']['passed'],
              'Exact saved-data replay is required')
    p = old.paths(f)
    # Complete the identity checks that were skipped after the bad freeze dispatch.
    inv = old.parent.admit(p)
    mesh = p['oracle']/'geometry/mesh.ply'
    identity = m.item(mesh)
    m.require(identity==inv['files']['oracle']['geometry/mesh.ply']==failed['input_identities']['oracle'],
              'Original shared mesh identity differs')
    import numpy as np
    vertices,_ = old.parent.g.mesh_arrays(mesh)
    bounds = np.stack([vertices.min(0),vertices.max(0)]).astype(float)
    for name in ('initial.json','photometric-indices.u32le','sampling-tapes.jsonl','training.jsonl'):
        m.check(batch/'L1'/name,files['L1/'+name])
    tape = batch/'L1/photometric-indices.u32le'
    m.require(tape.stat().st_size==10000*512*4 and m.digest(tape)==f['support']['photometric_index_sha256'],
              'Original fitting observer closure differs')
    for name in ('initial.json','sampling-tapes.jsonl'):
        m.check(batch/'L1'/name,f['additional_inputs']['L0'][name])
    checkpoints = {}
    for step in f['steps'][1:]:
        name = f'L1/checkpoint-{step:05d}.pth'
        m.check(batch/name,files[name])
        checkpoints[str(step)] = files[name]
    exports = {}
    for camera in old.HELD:
        relative = f'L1/step-10000/camera-{camera}/materials.npz'
        m.check(batch/relative,files[relative])
        view,_ = old.parent.view(camera,'oracle',p,bounds)
        _,error = endpoint_material(batch/relative,view)
        exports[str(camera)] = dict(path=relative,identity=files[relative],
            count=len(view['pixel_indices']),max_Q_axis_reconstruction_abs=error)
    m.require(sum(x['count'] for x in exports.values())==19516,'Held support changed')
    return dict(status='admitted_for_gate15_continuation',failure_manifest=m.item(m.ROOT/m.FAILURE),
                original=dict(path=str(batch),commit=commit,freeze_sha256=m.V1_SHA,
                    authorization_sha256=published['authorization_sha256'],authorization=m.item(authorization),
                    freeze=m.item(batch/'freeze.json'),reference_receipt=m.item(batch/ref),
                    failed_receipt=m.item(batch/l1),native_status=failed['status'],native_exit_code=1),
                post_failure_inventory=m.item(manifest),
                saved_replay=published['files']['saved-analysis.json'],step=10000,
                checkpoint_deserializations_this_review=0,scientific_launches_this_review=0,
                checkpoint_roundtrip_witness=dict(
                    basis='Each native saved evaluation follows successful owned CPU load, metadata/state equality and strict load in the frozen loop',
                    steps=f['steps'][1:],artifact_identities=checkpoints),
                skipped_finalization=dict(
                    freeze='Original committed Gate 15 path, digest, definition and authorization checked independently',
                    dataset_and_index_observer='Admitted input inventory checked; saved index count, byte length and frozen digest checked',
                    source_geometry='Loaded saved oracle mesh without tracing; identity matches the original receipt',
                    final_storage_reconciliation='Reuse the failure-path disk reconciliation and independently verified external inventory; live success ledger is unavailable',
                    output_hashes='Bound to post-failure hashes; native success-time inventory unavailable',
                    native_success='Original failed receipt remains authoritative for operational status'),
                held_exports=exports,oracle_mesh=identity,
                scope='Saved observations and numeric material exports only. No approval to load historical checkpoints.')


if __name__=='__main__':
    decision = review()
    m.write(m.ROOT/m.ADMISSION,decision)
    print(m.ROOT/m.ADMISSION,m.digest(m.ROOT/m.ADMISSION))
