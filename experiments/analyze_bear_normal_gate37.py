"""Compare the two fixed 50k endpoints using the established Bear scan evaluations."""
import inspect
import json

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import analyze_bear_full_endpoint_gate34 as parent
from experiments import bear_normal_gate37 as gate, bear_normal_gate37_train as train
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require


def validation_rows(path):
    scope = dict(vars(parent))
    source = replace(inspect.getsource(parent.validation_rows),(('len(rows)==300','len(rows)==50'),))
    exec(compile(source,'gate37-validation-readback','exec'),scope)
    return scope['validation_rows'](path)


def checked_arm(f,args,batch,arm):
    receipts = {}
    for op in ('train','extract'):
        label = f'{arm}-{op}'
        root = batch/label
        r = read(root/'receipt.json')
        require(r['study_arm']==arm and r['status']=='complete' and r['cleanup_verified']
                and r['mask_policy']==f['mask_policy']
                and all(r[k]==v for k,v in parent.identity(f,args,f'geometry_{op}').items())
                and (batch/f'{label}-exit-code.txt').read_text().strip()=='0'
                and (batch/f'{label}-container-absent.txt').read_text().strip()=='absent',
                'Incomplete Gate 37 native phase: '+label)
        receipts[op]=r
    training,extraction = receipts['train'],receipts['extract']
    root = batch/f'{arm}-train'
    meshroot = batch/f'{arm}-extract'
    require(training['adam_returns']==training['mask_forward_calls']==train.STOP
            and training['validation_calls']==training['periodic_saves']==50
            and training['work']==f['work']['geometry_train'] and training['prefix_work']==f['prefix_work']
            and training['prefix_gate']['passed'] and training['prefix_gate']['network_bytes_match_archive']
            and training['prefix_gate']==read(root/'prefix-regression.json')
            and training['checkpoint_loads']==extraction['checkpoint_loads']==1
            and extraction['SDF_gate']['passed'] and extraction['work']['SDF_grid_points']==512**3
            and extraction['work']['extractions']==1
            and all(0<=v<=f['work']['geometry_extract'][k] for k,v in extraction['work'].items()),
            'Incomplete fixed Gate 37 history')
    for step in train.KEEP:
        check(root/f'checkpoints/model-step{step}.pth',training['retained_checkpoints'][str(step)])
    require(training['retained_checkpoints'][str(train.STOP)]==training['endpoint_checkpoint']==extraction['endpoint_checkpoint'],
            'Detached extracted Gate 37 checkpoint')
    check(root/'checkpoints/model.pth',training['endpoint_checkpoint'])
    check(root/'stability-activation.jsonl',training['stability_ledger'])
    archive = parent.prefix_inputs(f,arm)
    short = train.comparable_receipt(dict(training,training_witnesses=[
        r for r in training['training_witnesses'] if r['completed']<=1000]))
    require(parent.compare_prefix(short,read(archive/'receipt.json'),root,archive)==training['prefix_gate']['max_abs'],
            'Gate 37 first-1k replay differs')
    with np.load(meshroot/'SDF-witnesses.npz',allow_pickle=False) as z:
        witness = extraction['SDF_gate']
        require(len(z['points'])==witness['samples']==extraction['work']['SDF_gradient_points']
                and int(z['eligible'].sum())==witness['eligible']
                and int((z['eligible']&~z['consistent']).sum())==witness['interior_failures']
                and int(z['signed_failed'].sum())==witness['signed_orientation_failures'],
                'Detached Gate 37 SDF witness')
    normal = training['normal_supervision']
    expected = f['normal_work']['guided_updates'] if arm=='guided' else 0
    require(normal['applied_updates']==expected and normal['active_rays']==expected*512
            and [r['step'] for r in normal['probes']]==list(train.PROBES)
            and normal['reverse_sweeps']<=f['normal_work']['reverse_sweeps_per_arm'],
            'Detached Gate 37 gradient and supervision ledger')
    if expected:
        with check(root/'normal-coverage.jsonl',normal['coverage_ledger']).open() as fp:
            coverage = [json.loads(line) for line in fp]
        iterations = sorted(set(range(train.START,train.END,250))|{s for s in train.PROBES if train.weight(s)>0.})
        require([r['step'] for r in coverage]==iterations and all(
            r['weight']==train.weight(r['step']) and 0<=r['eligible']<=r['foreground']<=512 for r in coverage),
            'Detached Gate 37 sampled target coverage')
    return root,training,extraction,check(meshroot/'candidate.ply',extraction['geometry']['mesh'])


def comparative_scoring():
    ns = dict(vars(parent),ARMS=gate.ARMS,METHODS=(*gate.ARMS,'gate31'))
    for fn in (parent.held_scores,parent.tray_scores,parent.figures,parent.primary_contrast):
        source = inspect.getsource(fn).replace('continuous','guided')
        if fn is parent.primary_contrast:
            source = source.replace("['all_methods']","['A_B_common']").replace(
                'finite first hits in scan and all three meshes','finite first hits in scan and both 50k meshes')
        exec(compile(source,'gate37-'+fn.__name__,'exec'),ns)
    return ns


def verify(f,args,batch):
    require((batch/'image-id.txt').read_text().strip()==f['image'],'Detached Gate 37 GPU runtime')
    context = parent.context_inputs(f)
    archive = f['context']
    out = batch/'comparison'
    out.mkdir()
    proof,validation,scenes,samples,surfaces,topology = {},{},{},{},{},{}
    scan,v,t = parent.metric_scene(check(parent.Path(f['reference_path']),f['reference']))
    n = f['offline']['surface_samples_per_mesh']
    scan_points = parent.area_samples(v,t,n)
    for arm in gate.ARMS:
        root,g,x,path = checked_arm(f,args,batch,arm)
        scene,vertices,faces = parent.metric_scene(path)
        scenes[arm] = scene
        a,b = parent.distance(scan,parent.area_samples(vertices,faces,n)),parent.distance(scene,scan_points)
        require(len(a)==len(b)==n,'Detached bidirectional surface budget')
        surfaces[arm] = parent.surface_scores(a,b)
        samples[f'{arm}_to_scan'],samples[f'scan_to_{arm}'] = a,b
        topology[arm] = x['geometry']['topology_after']
        validation[arm] = validation_rows(root/'logs/val.txt')
        require(abs(validation[arm][-1]['psnr']-g['last_validation']['native_PSNR'])<=5e-6,'Detached validation')
        proof[arm] = dict(native_train=item(root/'receipt.json'),native_extract=item(batch/f'{arm}-extract/receipt.json'),
            mesh=item(path),prefix_regression=g['prefix_gate'],training_work=g['work'],extraction_work=x['work'],
            training_seconds=g['wall_seconds'],extraction_seconds=x['wall_seconds'],
            train_peak_GPU_bytes=g['peak_cuda_allocated_bytes'],extract_peak_GPU_bytes=x['peak_cuda_allocated_bytes'],
            normal_supervision=g['normal_supervision'])
    require(proof['original']['prefix_regression']['network_sha256']==
            proof['guided']['prefix_regression']['network_sha256'],'Gate 37 arms diverged before the intervention')
    np.savez_compressed(out/'surface-distances.npz',**samples)
    context_mesh = read(parent.ROOT/archive['extraction']['path'])
    gate31,_,_ = parent.metric_scene(check(parent.Path(archive['mesh_path']),context_mesh['geometry']['mesh']))
    ns = comparative_scoring()
    held,held_work = ns['held_scores'](f,scenes,context,out)
    tray,tray_work = ns['tray_scores'](f,dict(scenes,gate31=gate31,scan=scan),out)
    ns['figures'](out,f['regional'],validation)
    require(4*n==f['offline']['distance_queries'],'Detached surface distance query count')
    work = dict(held_primary_rays=held_work,tray_profile_rays=tray_work,distance_queries=4*n)
    write(out/'analysis.json',dict(arms=proof,endpoint_updates=train.STOP,held=held,bidirectional_surface=surfaces,
        topology=topology,tray=tray,primary_tray_contrast=ns['primary_contrast'](tray),validation=validation,work=work))
    write(batch/'verification.json',dict(parent.identity(f,args,'verify'),status='complete',
          results={p.name:item(p) for p in sorted(out.iterdir())}))
