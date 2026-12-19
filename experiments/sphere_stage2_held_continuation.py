"""Held-only numerical continuation of the verified Sphere Stage-II endpoints."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import time
import resource

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import sphere_stage2_joint_plan as parent
from experiments import sphere_stage2_held as old
from experiments import sphere_stage2_hdr_quadrature as q
from experiments import analyze_sphere_stage2_joint as analysis
from infrastructure.signatures import require
from scientific_variants.geometry_tensor_ide_v1 import bind_method

ROOT=parent.ROOT
g=parent.g
m=parent.m
PROTOCOL='sphere-stage2-held-hdr-continuation-v1'
FREEZE='docs/protocols/SPHERE_STAGE2_HELD_HDR_CONTINUATION_V1.freeze.json'
OUTPUT=Path('/home/isavand/paper/evidence/sphere-stage2-held-hdr-continuation-v1-3d50f8e73df9474cb679c63e836f4a9b')
RESULT='docs/results/anisotropic_geometry/stage2-held-hdr-continuation-v1'
ARMS=parent.ARMS
PARENT_COMMIT='7d4c7957ead8750723107cc6adbac23dfa0b33d2'
PARENT_FREEZE='e98f7ef9548a1357eaf46d14f13f7392985c6b07b17b973e91a9524a6410c958'
PARENT_AUTH='9fe95be9bc872e0b7d3eaaf2475a33551a567767512de04468540be2212cd128'
LIMITS=dict(directions=24000000000,light_direction_slots=72000000000,oracle_primary_rays=10240,
            material_predictor_points=5602)
RESOURCES=dict(seconds=28800,inner_seconds=28740,verification_seconds=1800,kill_grace=30,
               cpus=4,memory_GiB=64,cuda_fraction=.25,output_bytes=1024**3)
HEIGHTS=(2048,4096,8192)


def original_args():
    return SimpleNamespace(commit=PARENT_COMMIT,freeze_sha256=PARENT_FREEZE,authorization_sha256=PARENT_AUTH)


def admission():
    f=parent.frozen(ROOT/parent.FREEZE,PARENT_FREEZE)
    root=parent.OUTPUT
    require(g.digest(root/'authorization.json')==PARENT_AUTH and g.read(root/'authorization.json')==parent.authorization(f,PARENT_COMMIT,PARENT_FREEZE),'Foreign training approval')
    require((root/'host-exit-code.txt').read_text().strip()=='125','Unexpected original termination')
    failed=g.read(root/'N-A/held/receipt.json')
    require(failed['status']=='failed' and failed['error']=='SignatureError: Refined component/contrast absolute convergence failed','Foreign held failure')
    for name,item in failed['outputs'].items():g.check(root/'N-A/held'/name,item)
    homes={}
    for a in ARMS:
        r=parent.receiver_plan(f,a);folder=root/a/'Final-Ambient-Joint'
        require((root/a/'Final-Ambient-Joint-verification-exit-code.txt').read_text().strip()=='0','Unverified parent history')
        receipt=parent.training_receipt(r,original_args(),folder,False)
        numeric={k:receipt['outputs'][k] for k in ('step-10000/material-state.npz','step-10000/illumination.npz','step-10000/outer-light-state.npz')}
        for name,item in numeric.items():g.check(folder/name,item)
        homes[a]=dict(receipt=g.item(folder/'recovery.json'),numeric=numeric,state_sha256=receipt['endpoint_numeric_state_sha256'],
                      compatibility=g.item(root/a/'compatibility/receipt.json'),verification=g.item(root/a/'Final-Ambient-Joint-verification-exit-code.txt'))
    return f,homes


def proposal():
    f,homes=admission()
    files=set(f['sources'])|{parent.FREEZE,'experiments/sphere_stage2_hdr_quadrature.py','experiments/sphere_stage2_held_continuation.py',
         'experiments/run_sphere_stage2_held_continuation.sh','tests/test_sphere_stage2_hdr_quadrature.py','experiments/report_sphere_stage2_joint.py'}
    return dict(protocol=PROTOCOL,output=str(OUTPUT),image=f['image'],parent_root=str(parent.OUTPUT),parent_commit=PARENT_COMMIT,
                parent_freeze=PARENT_FREEZE,parent_authorization=PARENT_AUTH,endpoints=homes,original_reference_seal=f['reference_seal'],
                failure=g.item(parent.OUTPUT/'N-A/held/receipt.json'),failure_capture=g.item(parent.OUTPUT/'N-A/held/oracle-10-base-512.npz'),
                numeric_policy=dict(start_exponent=q.START,maximum_exponent=q.MAX_LEVEL,scrambles=[list(x) for x in q.SEEDS],
                    absolute=.003,relative=.002,aligned_grid_heights=list(HEIGHTS),validation_camera=10,failed_pixel=28218,
                    witnesses=['oracle-failed','oracle-grazing','N-A-recovered','T-A-recovered']),
                limits=LIMITS,resources=RESOURCES,optimizer_updates=0,checkpoint_reads=0,retries=0,
                sources={name:g.item(ROOT/name) for name in sorted(files)})


def authorization(f,commit,digest):
    return dict(approved=True,source_commit=commit,freeze_sha256=digest,execution=f,launches=1)


def frozen(path,digest):
    f=g.read(path);require(g.digest(path)==digest and f['protocol']==PROTOCOL,'Wrong continuation freeze')
    for name,item in f['sources'].items():g.check(ROOT/name,item)
    return f


def context(f,args):
    return dict(protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,authorization_sha256=args.authorization_sha256)


def select(view,field,idx):
    return {k:v[idx] for k,v in view.items()},{k:v[idx] for k,v in field.items()}


def execute(f,args):
    import torch
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from infrastructure.stage_sources import activate,PINS
    from infrastructure.verified_ray_backend import load
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_joint_held_gate20 import validate_reloaded_map
    from experiments.bell_neural_material_e16 import state_hash
    original=parent.frozen(ROOT/parent.FREEZE,PARENT_FREEZE)
    par=Path('/inputs/parent');hdr_path=Path('/inputs/hdr');oracle_path=Path('/inputs/oracle')
    validate_runtime((args.authorization,par,hdr_path,oracle_path,*(Path('/inputs')/a/k for a in ARMS for k in ('data','held'))))
    out=Path('/outputs');require(not (out/'receipt.json').exists(),'Consumed continuation')
    require(g.digest(par/'authorization.json')==PARENT_AUTH and g.item(par/'N-A/held/receipt.json')==f['failure'],'Changed parent evidence')
    start=time.monotonic();counts=dict.fromkeys(f['limits'],0);files={};size=0
    r=dict(context(f,args),status='incomplete',cleanup_verified=False,counters=counts,outputs=files,optimizer_updates=0,checkpoint_reads=0,views={},validation={})
    def charge(k,n):
        counts[k]+=int(n);require(counts[k]<=f['limits'][k] and time.monotonic()-start<f['resources']['inner_seconds'],'Frozen continuation work/time cap')
    def record(name,z):
        nonlocal size
        path=out/name;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream:np.savez_compressed(stream,**z)
        files[name]=g.item(path);size+=files[name]['bytes'];require(size<=f['resources']['output_bytes'],'Output cap')
    def forbidden(*a,**k):raise RuntimeError('Checkpoint deserialization forbidden')
    def work():
        require(torch.__version__=='1.8.1+cu111' and torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name(0),'Wrong native runtime')
        torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(f['resources']['cuda_fraction'])
        require(load('predicate_fp64',f['image'])==original['backend'],'Wrong tracing backend')
        activate('material',PINS['material'])
        from raytracing import RayTracer
        hdr=torch.from_numpy(np.load(g.check(hdr_path,original['receivers']['N-A']['HDR_identity']),allow_pickle=False)).cuda()
        env=q.EnvironmentProposal(torch,hdr);tape=q.tapes(torch,hdr.device)
        config=parent.receiver_plan(original,'N-A')
        v,t,views=old.oracle_views(config,dict(oracle=oracle_path),charge)
        oracle_tracer=RayTracer(v.astype('f4'),t.astype('i4'))
        oracle_fields={}
        for c,view in views.items():
            field,ok=old.fixed(view,np.ones(len(view['pixel_indices']),bool));views[c],oracle_fields[c]=select(view,field,np.flatnonzero(ok))
            record(f'N-A/held/view-{c}.npz',views[c])
        original_pixels=m.numeric(g.check(par/'N-A/held/oracle-10-base-512.npz',f['failure_capture']))['pixels']
        np.testing.assert_array_equal(views[10]['pixel_indices'],original_pixels)
        models={};receivers={}
        for a in ARMS:
            config=parent.receiver_plan(original,a);folder=par/a/'Final-Ambient-Joint';expected=f['endpoints'][a]
            require(g.item(folder/'recovery.json')==expected['receipt'],'Detached endpoint receipt')
            inputs=dict(data=Path('/inputs')/a/'data',held=Path('/inputs')/a/'held',endpoint=folder)
            v,t=m.original.g13.g.mesh_arrays(m.check(inputs['data']/'mesh.ply',config['data_files']['mesh.ply']))
            tracer=RayTracer(v.astype('f4'),t.astype('i4'))
            shader,learned,trained=old.restore(config,original_args(),inputs,tracer,torch)
            r.setdefault('light_reload',{})[a]=validate_reloaded_map(folder,trained,learned,torch)
            models[a]=(tracer,shader,learned,trained)
            for c,oracle in views.items():
                view=old.receiver(config,inputs,c);recovered=old.predicted_field(shader,view,torch,charge)
                ids=np.intersect1d(view['pixel_indices'],oracle['pixel_indices'],assume_unique=True)
                i=np.searchsorted(view['pixel_indices'],ids);j=np.searchsorted(oracle['pixel_indices'],ids)
                matched=np.zeros(len(view['pixel_indices']),bool);matched[i]=np.linalg.norm(view['position'][i]-oracle['position'][j],axis=1)<=config['correspondence_distance']
                fixed,defined=old.fixed(view,matched)
                receivers[a,c]=(view,recovered,fixed,defined)
                record(f'{a}/held/material-{c}.npz',dict(pixel_indices=view['pixel_indices'],**recovered,fixed_defined=defined,
                       position=view['position'],normals=view['normals'],fixed_axis=fixed['axis']))
        def run(name,view,field,tracer,learned,roles):
            counter=0
            def capture(z):
                nonlocal counter
                record(f'ledgers/{name}/{counter:04}.npz',z);counter+=1
            def fetch(rows,lo,hi,rep):return q.suffix(torch,view,field,rows,lo,hi,rep,env,hdr,tape,tracer,learned,roles,charge)
            state,gates=q.adaptive(view['pixel_indices'],fetch,capture)
            record(f'states/{name}.npz',state)
            r['views'][name]=dict(roles=list(roles),suffixes=counter,gates=gates)
            return state['components']
        # Independent texture-aligned rule against the nested proposal on the
        # original failing pixel, a geometry-defined grazing point, and each
        # actual recovered field at the failed pixel (or nearest panel pixel).
        witnesses=[];view,field=views[10],oracle_fields[10]
        for name,i in (('oracle-failed',int(np.searchsorted(view['pixel_indices'],28218))),
                       ('oracle-grazing',int(np.argmin((view['normals']*view['outgoing']).sum(1))))):
            vv,ff=select(view,field,np.array([i]));witnesses.append((name,vv,ff,oracle_tracer,None,('original','rotated')))
        for a in ARMS:
            view,field,_,_=receivers[a,10];i=int(np.argmin(abs(view['pixel_indices']-28218)))
            vv,ff=select(view,field,np.array([i]));tr,_,learned,_=models[a]
            witnesses.append((a+'-recovered',vv,ff,tr,learned,('estimated','original','rotated')))
        for name,view,field,tr,learned,roles in witnesses:
            estimate=run('validation-'+name,view,field,tr,learned,roles)[1]
            previous=None;passed=False
            for height in HEIGHTS:
                grid=q.aligned_grid(torch,view,field,tr,hdr,learned,roles,height,charge)
                record(f'validation/{name}-{height}.npz',dict(pixels=view['pixel_indices'],components=grid))
                if previous is not None:
                    gates=[q.convergence(grid[:,i,j],previous[:,i,j]) for i in range(len(roles)) for j in range(3)]
                    cross=[q.convergence(grid[:,i,j],estimate[:,i,j]) for i in range(len(roles)) for j in range(3)]
                    if all(x['passed'] for x in gates+cross):passed=True;break
                previous=grid
            r['validation'][name]=dict(pixel=int(view['pixel_indices'][0]),height=height,passed=passed,gates=gates,cross=cross)
            require(passed,'Independent environment-aligned witness failed: '+name)
        r['validation_admitted']=True
        for c,view in views.items():
            components=run(f'oracle-{c}',view,oracle_fields[c],oracle_tracer,None,('original','rotated'))
            record(f'N-A/held/oracle-{c}.npz',dict(pixels=view['pixel_indices'],components=components))
            for a in ARMS:
                view,recovered,fixed,defined=receivers[a,c];tr,_,learned,_=models[a]
                pred=run(f'{a}-{c}-recovered',view,recovered,tr,learned,('estimated','original','rotated'))
                i=np.flatnonzero(defined);vv,ff=select(view,fixed,i)
                control=run(f'{a}-{c}-fixed',vv,ff,tr,None,('original','rotated'))
                components=np.zeros((2,len(defined),5,3,3));components[:,:,:3]=pred;components[:,i,3:]=control
                record(f'{a}/held/camera-{c}.npz',dict(pixels=view['pixel_indices'],components=components))
        for a,(_,shader,_,trained) in models.items():require(state_hash(shader)==trained['endpoint_numeric_state_sha256'],'Endpoint changed')
    try:
        with torch.no_grad(),patch.object(torch,'load',forbidden):run_with_cleanup(work,torch)
        r.update(status='complete',cleanup_verified=True)
    except BaseException as exc:r.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        r.update(elapsed_seconds=time.monotonic()-start,peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        g.write(out/'receipt.json',r)


def same_gates(actual,saved):
    require(len(actual)==len(saved),'Convergence gate inventory differs')
    for x,y in zip(actual,saved):
        require(x['passed']==y['passed'],'Convergence decision differs')
        for k in ('maximum_rgb_difference','relative_l2'):
            np.testing.assert_allclose(x[k],y[k],rtol=2e-12,atol=1e-15)


def verify(f,args):
    root=OUTPUT;r=g.read(root/'receipt.json')
    require(all(r.get(k)==v for k,v in context(f,args).items()) and r['status']=='complete' and r['cleanup_verified']
            and r['validation_admitted'] and r['optimizer_updates']==r['checkpoint_reads']==0,'Incomplete continuation')
    require((root/'native-exit-code.txt').read_text().strip()=='0' and (root/'container-absent.txt').read_text().strip()=='absent','Missing host completion')
    for name,item in r['outputs'].items():g.check(root/name,item)
    require(set(r['outputs'])=={x.relative_to(root).as_posix() for x in root.rglob('*.npz')},'Unexpected numeric captures')
    require(set(r['light_reload'])==set(ARMS) and all(v['passed'] and v['maximum_absolute']<=2e-5
                and v['relative_L2']<=2e-6 for v in r['light_reload'].values()),'Endpoint map reload differs')
    work=0;lights=0;states={}
    for name,meta in r['views'].items():
        saved=m.numeric(root/'states'/f'{name}.npz')
        captures=[m.numeric(root/'ledgers'/name/f'{i:04}.npz') for i in range(meta['suffixes'])]
        for z in captures:
            cost=len(z['rows'])*(int(z['end'])-int(z['begin']))*8
            work+=cost;lights+=cost*len(meta['roles'])
        state,gates=q.replay(saved['pixels'],captures)
        for k,v in state.items():np.testing.assert_array_equal(v,saved[k])
        require(len(gates)==len(meta['gates']),'Comparison count changed')
        for actual,stored in zip(gates,meta['gates']):same_gates(actual,stored)
        states[name]=saved
    require(set(r['validation'])==set(f['numeric_policy']['witnesses']),'Incomplete numerical witnesses')
    for name,witness in r['validation'].items():
        state=states['validation-'+name];roles=r['views']['validation-'+name]['roles'];previous=None
        for h in HEIGHTS:
            z=m.numeric(root/'validation'/f'{name}-{h}.npz');np.testing.assert_array_equal(z['pixels'],state['pixels'])
            cost=2*h*h;work+=cost;lights+=cost*len(roles)
            if previous is not None:
                gates=[q.convergence(z['components'][:,i,j],previous[:,i,j]) for i in range(len(roles)) for j in range(3)]
                cross=[q.convergence(z['components'][:,i,j],state['components'][1,:,i,j]) for i in range(len(roles)) for j in range(3)]
            previous=z['components']
            if h==witness['height']:break
        same_gates(gates,witness['gates']);same_gates(cross,witness['cross'])
        require(all(x['passed'] for x in gates+cross),'Independent validation replay failed')
    expected={'validation-'+x for x in f['numeric_policy']['witnesses']}|{f'oracle-{c}' for c in parent.pair.HELD}|{f'{a}-{c}-{role}' for a in ARMS for c in parent.pair.HELD for role in ('recovered','fixed')}
    require(set(states)==expected,'Held state inventory differs')
    predicted=0
    original=parent.frozen(ROOT/parent.FREEZE,PARENT_FREEZE)
    for c in parent.pair.HELD:
        oracle=m.numeric(root/'N-A/held'/f'oracle-{c}.npz');state=states[f'oracle-{c}']
        for k in ('pixels','components'):np.testing.assert_array_equal(oracle[k],state[k])
        source=m.numeric(root/'N-A/held'/f'view-{c}.npz')
        np.testing.assert_array_equal(source['pixel_indices'],oracle['pixels'])
        for a in ARMS:
            saved=m.numeric(root/a/'held'/f'camera-{c}.npz');z=m.numeric(root/a/'held'/f'material-{c}.npz');predicted+=len(z['pixel_indices'])
            config=parent.receiver_plan(original,a)
            view=old.receiver(config,dict(held=Path(original['receivers'][a]['held_root'])),c)
            for k in ('pixel_indices','position','normals'):np.testing.assert_array_equal(z[k],view[k])
            ids=np.intersect1d(view['pixel_indices'],source['pixel_indices'],assume_unique=True)
            i=np.searchsorted(view['pixel_indices'],ids);j=np.searchsorted(source['pixel_indices'],ids)
            matched=np.zeros(len(view['pixel_indices']),bool);matched[i]=np.linalg.norm(view['position'][i]-source['position'][j],axis=1)<=config['correspondence_distance']
            fixed_field,eligible=old.fixed(view,matched)
            np.testing.assert_array_equal(z['fixed_defined'],eligible)
            np.testing.assert_allclose(z['fixed_axis'],fixed_field['axis'],rtol=0,atol=2e-12)
            recovered=states[f'{a}-{c}-recovered'];fixed=states[f'{a}-{c}-fixed'];defined=z['fixed_defined']
            np.testing.assert_array_equal(saved['pixels'],recovered['pixels']);np.testing.assert_array_equal(saved['pixels'][defined],fixed['pixels'])
            np.testing.assert_array_equal(saved['components'][:,:,:3],recovered['components']);np.testing.assert_array_equal(saved['components'][:,defined,3:],fixed['components'])
            require((saved['components'][:,~defined,3:]==0).all(),'Undefined material rendered')
    require(r['counters']==dict(directions=work,light_direction_slots=lights,oracle_primary_rays=10240,material_predictor_points=predicted)
            and all(v<=f['limits'][k] for k,v in r['counters'].items()),'Actual work differs')
    source=m.numeric(root/'N-A/held/view-10.npz')
    require(r['validation']['oracle-failed']['pixel']==28218 and
            r['validation']['oracle-grazing']['pixel']==int(source['pixel_indices'][np.argmin((source['normals']*source['outgoing']).sum(1))]),
            'Oracle validation selection differs')
    for a in ARMS:
        ids=m.numeric(root/a/'held/material-10.npz')['pixel_indices']
        require(r['validation'][a+'-recovered']['pixel']==int(ids[np.argmin(abs(ids-28218))]),'Recovered validation selection differs')
    # The original scoring implementation changes only the read-only source of
    # training receipts/light arrays and the already verified held admission.
    def training(receiver,*unused):return parent.training_receipt(receiver,original_args(),parent.OUTPUT/receiver['receiving_arm']/'Final-Ambient-Joint',False)
    run=bind_method(analysis.analyze,[("light=m.numeric(root/a/'Final-Ambient-Joint/step-10000/illumination.npz')",
                                      "light=m.numeric(parent_root/a/'Final-Ambient-Joint/step-10000/illumination.npz')")],
                    verify_training=training,verify_held=lambda *a:r,parent_root=parent.OUTPUT)
    run(original,original_args(),root)
    from experiments import report_sphere_stage2_joint as report
    summary=g.read(root/'summary.json');values,panels=report.common_captures(root,original,summary)
    extra=report.supplemental(parent.OUTPUT,original,values,summary)
    g.write(root/'supplemental.json',extra)
    report.figures(parent.OUTPUT,original,summary,extra,values,panels,root)
    histories=[parent.OUTPUT/a/'Final-Ambient-Joint' for a in ARMS]
    pair=dict(initial_equal=g.read(histories[0]/'initial.json')==g.read(histories[1]/'initial.json'))
    for name in ('sampling-tapes.jsonl','gaussian-tapes.jsonl'):
        with (histories[0]/name).open('rb') as x,(histories[1]/name).open('rb') as y:
            pair[name]=dict(equal_rows=sum(a==b for a,b in zip(x,y)))
    manifest=dict(paired_sampling=pair,output_bytes=sum(x.stat().st_size for x in root.rglob('*') if x.is_file()))
    text=report.report_text(summary,extra,manifest)
    text=text.replace('Both fresh Final-Ambient-Joint histories completed exactly 10,000 updates. All mandatory native and file-only checks passed.',
        'Both archived Final-Ambient-Joint histories completed exactly 10,000 updates. Their numeric endpoints were reused in the separate held-only continuation. All continuation numerical and file-only checks passed.')
    (root/'REPORT.md').write_text(text)
    g.write(root/'verification.json',dict(context(f,args),status='complete',native_receipt=g.item(root/'receipt.json'),summary=g.item(root/'summary.json'),
                                        counters=r['counters'],figures={x.name:g.item(x) for x in root.glob('*.png')}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('preflight','native','verify'))
    for k in ('commit','freeze-sha256','authorization-sha256'):parser.add_argument('--'+k,required=True)
    parser.add_argument('--authorization',type=Path,required=True);args=parser.parse_args()
    f=frozen(ROOT/FREEZE,args.freeze_sha256)
    require(g.digest(args.authorization)==args.authorization_sha256 and g.read(args.authorization)==authorization(f,args.commit,args.freeze_sha256),'Exact execution approval required')
    if args.phase=='preflight':require(f==proposal() and not OUTPUT.exists(),'Changed plan or consumed output');print(OUTPUT)
    elif args.phase=='native':execute(f,args)
    else:verify(f,args)


if __name__=='__main__':main()
