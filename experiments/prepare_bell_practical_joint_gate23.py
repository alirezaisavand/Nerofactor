"""CPU-only data admission, immutable source inventory and prospective work freeze."""
from pathlib import Path
from shutil import copyfile
from hashlib import sha256
import json
import numpy as np

from benchmarks import bell_practical_joint_gate23 as m

INPUT_ROOT=Path('/home/isavand/paper/evidence/bell-practical-joint-gate23-inputs-99d3f558d15a4ebca7aeed75a50e3caf')
OUTPUT=Path('/home/isavand/paper/evidence/bell-practical-joint-gate23-v2-7316f3825cda45ee9373aaa67423a9ba')


def build():
    proposal=m.read(m.ROOT/'docs/results/publication_gate22/complete-v2/joint-recovery-inputs.json')
    g22=m.geometry.plan('399246e93e54d992e7112c3437dc7bd0e39478e3fd30f15b561899074b768460')
    source=Path(g22['host_output']);base=m.original.read(m.ROOT/m.original.FREEZE);old=m.original.paths(base)
    report=m.ROOT/'docs/results/publication_gate23/preparation-v2';report.mkdir(parents=True,exist_ok=True)
    if not INPUT_ROOT.exists():
        INPUT_ROOT.mkdir()
        for c,row in proposal['observations'].items():
            group='fitting' if c in proposal['splits']['train'] else 'evaluation'
            path=INPUT_ROOT/group/f'{c}.npz';path.parent.mkdir(exist_ok=True)
            copyfile(m.check(Path(row['file_path']),row['file']),path)
            target=INPUT_ROOT/'rgb'/f'{c}.npy';target.parent.mkdir(exist_ok=True)
            identity=m.read(source/'acquisition-verified.json')['files'][f'linear/{c}.npy']
            copyfile(m.check(source/f'acquisition/linear/{c}.npy',identity),target)
        copyfile(m.check(Path(proposal['mesh_path']),proposal['mesh']),INPUT_ROOT/'mesh.ply')
        (INPUT_ROOT/'initial').mkdir()
        for key,name in [('initial','base'),('Final-Ambient','ambient')]:
            copyfile(old[key],INPUT_ROOT/f'initial/{name}.json')
        m.write(INPUT_ROOT/'admission.json',dict(protocol=m.PROTOCOL,geometry_admitted_by_researcher=True,
            producing_source_commit='7428c09192007e094f4b75c9485d32b184967502',
            checkpoint_sha256='4da406dff11e1d3552c3a39c99032d6e3c88e2c79b732126fec4b016ba1c5086',
            mesh_sha256='e1b81601da48a113052fe9486d2205fe5c334c2a14973396a1646573d5cb5224',
            host_training_exit_record_missing=True,native_training_admission=m.item(m.ROOT/'docs/results/publication_gate22/complete-v2/training-admission.json'),
            splits=proposal['splits'],truth_in_fitting=False,source_handoff=m.item(source/'handoff-review.json')))
    files={str(p.relative_to(INPUT_ROOT)):m.item(p) for p in sorted(INPUT_ROOT.rglob('*')) if p.is_file()}
    m.require(files['mesh.ply']['sha256']==proposal['mesh']['sha256'],'Mesh mismatch')
    counts={c:r['eligible'] for c,r in proposal['observations'].items()}
    record=dict(protocol=m.PROTOCOL,roots=dict(data=str(INPUT_ROOT),oracle=str(old['oracle']/'geometry'),
            audit=str(source/'evaluate/300000'),acquisition=str(source/'acquisition'),l1=str(old['completed_g16'].parent/'unused')),
        data_files=files,counts=counts,splits=proposal['splits'],panel=proposal['splits']['train']+proposal['splits']['validation']+proposal['splits']['held_view_nvs'],
        dataset_sha256=files['admission.json']['sha256'],geometry_admission=files['admission.json'],
        base_initial=m.read(INPUT_ROOT/'initial/base.json'),ambient_initial=m.read(INPUT_ROOT/'initial/ambient.json'),
        proposal=m.item(m.ROOT/'docs/results/publication_gate22/complete-v2/joint-recovery-inputs.json'),
        compatibility_panel=proposal['compatibility_panel'])
    record['roots'].update(l1=str(Path(g22['reference_root'])),third=str(old['completed_g16']/'held'))
    # Only admitted current numeric inputs are used. No historical checkpoint/camera pickle loads.
    truth_names=['mesh.ply']+[f'{group}/{c}.npz' for c in counts for group in ('rays','labels')]
    gen=m.read(old['oracle']/'geometry/generation.json')
    identities={x['path']:{k:x[k] for k in ('bytes','sha256')} for x in gen['outputs']}
    record['truth_files']={name:identities['geometry/'+name] for name in truth_names}
    record['audit_files']={name:m.item(source/'evaluate/300000'/name)
        for c in counts for name in [f"{'fitting' if c in proposal['splits']['train'] else 'rasters'}/{c}.npz"]}
    ref=m.read(Path(g22['reference_root'])/'receipt.json')
    record['l1_files']={f'camera-{c}.npz':ref['outputs'][f'camera-{c}.npz'] for c in counts}
    record['acquisition_files']={f'patches/{c}.npz':m.item(source/f'acquisition/patches/{c}.npz') for c in counts}
    native,held=m.original.gate19.archive_receipts(old)
    for c in proposal['splits']['held_view_nvs']:
        record['audit_files'][f'incident-{c}.npz']=m.item(source/f'evaluate/300000/incident-{c}.npz')
    m.require(record['base_initial']==m.read(old['initial']) and record['ambient_initial']==native['Final-Ambient']['initial'],
              'Accepted initialization metadata differs')
    record['third_files']={f'third-camera-{c}.npz':held['outputs'][f'third-camera-{c}.npz'] for c in proposal['splits']['held_view_nvs']}
    missing={}
    for c in proposal['splits']['held_view_nvs']:
        with np.load(old['oracle']/f'geometry/labels/{c}.npz',allow_pickle=False) as z:ids=z['pixel_indices']
        third=m.numeric(m.check(old['completed_g16']/f'held/third-camera-{c}.npz',record['third_files'][f'third-camera-{c}.npz']))
        diff=np.setdiff1d(ids,third['pixels'])
        missing[c]=dict(count=len(diff),indices_sha256=m.geometry.indices_hash(diff))
    m.require(sum(v['count'] for v in missing.values())==330,'Third truth inventory changed')
    m.require(files['initial/base.json']['sha256']==base['base_initial']['sha256'],'Foreign base initialization anchor')
    record['third_missing']=missing
    for c in counts:m.view(record,dict(data=INPUT_ROOT),int(c))
    from experiments.train_bell_practical_joint_gate23 import trainer_source
    work=m.work(counts)
    limits={k:v for k,v in base['arms'][m.ARM]['limits'].items() if k not in ('boundary_predictor_calls','boundary_predictor_points','smoothness_field_calls')}
    recipe=dict(base['arms'][m.ARM],geometry='Gate22-L1',protocol=m.PROTOCOL,work=work,
        limits=dict(limits,**work,arm_seconds=9000,wall_seconds=9000,inner_seconds=8940,output_bytes=8*1024**3))
    f=dict(record,host_output=str(OUTPUT),image=base['image'],backend=base['backend'],arm=m.ARM,
        steps=list(m.STEPS),initialization=base['initialization'],recipe=recipe,arms={m.ARM:recipe},
        reference_freeze_sha256='399246e93e54d992e7112c3437dc7bd0e39478e3fd30f15b561899074b768460',
        index_sha256=m.index_hash(491272),training_work=work,
        compatibility_work=dict(shader_calls=32,shadow_rays=32*24*1536),
        reference_work=dict(independent_shadow_directions=133693440+779223040,
                            independent_BRDF_point_directions=133693440+779223040),
        lights=dict(L1=m.original.g15.LIGHTS['L1'],third=base['reserved_unseen_illumination']),
        resources=dict(reference_seconds=3600,compatibility_seconds=600,held_seconds=10800,
            training_seconds=9000,analysis_seconds=2400,verification_seconds=600,whole_seconds=29400,
            reference_bytes=512*1024**2,compatibility_bytes=64*1024**2,held_bytes=512*1024**2,
            output_bytes_per_arm=8*1024**3,batch_bytes=10*1024**3,gpu=0,CPU_threads=4,
            host_memory_GiB=64,cuda_fraction=.25,pids=128,kill_grace=30),
        trainer_sha256=sha256(trainer_source().encode()).hexdigest(),sources={})
    ceiling=m.original.g15.angular_work(19838,128,1)['shadow_directions']
    f['held_work']=dict(shadow_directions=ceiling,BRDF_point_directions=2*ceiling,
        analytic_environment_point_directions=2*ceiling,learned_environment_point_directions=ceiling,
        component_point_directions=5*ceiling)
    f['support']=dict(fitting_observations=491272,evaluation_observations=515265,
        training_observation_exposures=5120000,effective_training_passes=5120000/491272,
        cameras=[dict(camera=int(c),common=counts[c]) for c in record['panel']],
        restriction='reconstructed positive-facing closest hits only; no oracle correspondence selection',
        photometric_index_sha256=f['index_sha256'])
    # Bind external comparators only for offline analysis.
    f['comparators']=dict(Gate20=dict(root=base['host_output']+'/'+m.ARM,geometry='oracle',illumination='learned',support='oracle-assisted correspondence'),
        Gate19=dict(root=m.original.gate19.read(m.ROOT/m.original.gate19.FREEZE)['host_output']+'/Final-Ambient-O1',geometry='broad-O1',illumination='known L1',support='oracle-assisted correspondence'))
    f['comparator_receipts']={k:m.item(Path(v['root'])/'recovery.json') for k,v in f['comparators'].items()}
    previous='docs/protocols/BELL_PRACTICAL_JOINT_GATE23_V1.freeze.json'
    f['supersedes_preparation']=dict(commit='0da50c47297ad37ee4ffb1659b999cebf5dcba48',freeze=m.item(m.ROOT/previous))
    f['fitting_isolation']=dict(output_mount='fresh batch/fitting-worker -> /outputs',
        native_history='/outputs/Final-Ambient-Joint',
        readonly_inputs=['reconstructed data','scalar public compatibility admission','pinned source','authorization'],
        collection='same-filesystem rename after container removal; preserve partial bytes and native identities')
    m.require(not OUTPUT.exists(),'Execution output already exists')
    (report/'inputs.json').write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return f


def freeze():
    f=build()
    names=['benchmarks/bell_practical_joint_gate23.py','experiments/train_bell_practical_joint_gate23.py',
        'experiments/render_bell_practical_joint_gate23.py','experiments/analyze_bell_practical_joint_gate23.py',
        'experiments/bell_practical_joint_gate23.py','experiments/prepare_bell_practical_joint_gate23.py',
        'experiments/run_bell_practical_joint_gate23.sh','tests/scientific/test_bell_practical_joint_gate23.py',
        'tests/scientific/test_bell_practical_joint_gate23_isolation_pooling.py',
        'docs/protocols/BELL_PRACTICAL_JOINT_GATE23_V2.md','docs/results/publication_gate23/preparation-v2/inputs.json',
        'docs/protocols/BELL_PRACTICAL_JOINT_GATE23_V1.freeze.json',
        'docs/results/publication_gate22/complete-v2/publication-manifest.json',
        'docs/results/publication_gate22/complete-v2/JOINT_RECOVERY_PROTOCOL.md',
        'docs/results/publication_gate22/complete-v2/joint-recovery-inputs.json']
    parent=m.read(m.ROOT/m.original.FREEZE)
    for name,sha in parent['sources'].items():
        m.require(m.digest(m.ROOT/name)==sha,'Accepted scientific source changed: '+name)
    f['sources']={name:m.item(m.ROOT/name) for name in dict.fromkeys([*parent['sources'],*names])}
    m.write(m.ROOT/m.FREEZE,f)
    return m.digest(m.ROOT/m.FREEZE)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true',required=True)
    parser.parse_args()
    print(freeze())
