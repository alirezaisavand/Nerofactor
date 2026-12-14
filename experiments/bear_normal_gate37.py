"""Two exact approvals for the convention-gated targets and matched 50k Bear screen."""
import argparse
from contextlib import redirect_stdout
from importlib.metadata import version
import inspect
import os
from pathlib import Path
from shutil import copyfile, disk_usage
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import bear_full_endpoint_gate34 as full, bear_screen_gate34 as screen, bear_gate31 as parent
from experiments import bear_normal_gate37_train as train, bear_normal_gate37_targets as target
from experiments import stablenormal_gate36 as normal
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, digest

FREEZE = 'docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V4.freeze.json'
V3_FREEZE = 'docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V3.freeze.json'
V3_SHA = '5d0a3401d49db5ec9ffbea7ca613c7b008e30993a9700a2d0f221bf28f1c6ab0'
V2_FREEZE = 'docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V2.freeze.json'
V2_SHA = 'ed7147a9caff6ab44dba6c22facd45561ac68ef531fb0ff5870f342723b69b30'
V1_FREEZE = 'docs/protocols/BEAR_NORMAL_GUIDANCE_GATE37_V1.freeze.json'
V1_SHA = '238219dea3943d63a4a0ca6b6181f657ad3bcd1c612764c16d1ba7fb6fe86648'
PROTOCOL = 'bear-normal-guidance-gate37-v4'
PARENT_SHA = 'd0d4e63745dd3b6f92658f97cc245ba3fbfa2ea481b255dba2274bbebc45fa1b'
ANACONDA_SITE_PACKAGES = Path('/usr/local/anaconda3/lib/python3.11/site-packages')
ARMS = ('original','guided')
PHASES = tuple(f'{arm}-{phase}' for arm in ARMS for phase in ('train','extract'))
NORMAL_WORK = dict(first_iteration=train.START,stop_before=train.END,peak=train.PEAK,
    normal_probe_iterations=list(train.PROBES),reverse_sweeps_per_arm=len(train.PROBES)*(len(train.COMPONENTS)+1),
    guided_updates=train.END-train.START,guided_training_rays=(train.END-train.START)*512,
    native_foreground_sample_slots_max=(train.END-train.START)*512*160,additional_native_forwards=0)
PREDICT_WORK = dict(cat_convention_forwards=2,bear_fitting_forwards=76,reused_predictions=10,
    maximum_forwards=78,held_or_validation_predictions=0,seconds=3600,kill_grace_seconds=30,
    cpus=4,output_bytes=target.MAX_OUTPUT,cuda_allocator_fraction=.4)


if __name__=='__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()


def extraction_source():
    from experiments.bear_gate31_native import geometry_endpoint
    source = inspect.getsource(geometry_endpoint)
    source = source.split("    data=staged_members(G_INPUT,f['acquisition_files'],TRAIN_ROLES,f['split'])")[0]
    return replace(source,(
        ("training['adam_returns']==300000","training['adam_returns']==STOP"),
        ('own_checkpoint(selected,300000,','own_checkpoint(selected,STOP,'),
    )) + "    r['endpoint_checkpoint']=identity\n    budget();persist()\n"


def generated():
    return dict(geometry_train=full.fingerprint(train.geometry_train),
        native_binding=full.fingerprint(train.native_binding),extraction=full.fingerprint(extraction_source),
        render_core=full.fingerprint(lambda:train.render_binding(ROOT)))


def derive(base):
    return dict(protocol=PROTOCOL,arms=list(ARMS),phase_order=list(PHASES),updates_per_arm=train.STOP,
        geometry_checkpoints=list(train.KEEP),scheduler_end=train.HORIZON,
        work=dict(geometry_train={k:v//3 for k,v in base['work']['geometry_train'].items()},
                  geometry_extract={k:v for k,v in base['work']['geometry_extract'].items() if k!='primary_rays'}),
        resources=dict(base['resources'],geometry_train_outer_seconds=24000,geometry_train_inner_seconds=23940,
                       batch_seconds=90000),
        prefix={a:base['prefix']['original'] for a in ARMS},generated_trainer_SHA256=generated())


def plan(sha):
    path = ROOT/FREEZE
    require(digest(path)==sha,'Detached Gate 37 freeze')
    p = read(path)
    base = screen.plan(PARENT_SHA)
    overrides = derive(base)
    require(p['revision_of']==dict(path=V3_FREEZE,sha256=V3_SHA) and digest(ROOT/V3_FREEZE)==V3_SHA
            and digest(ROOT/V2_FREEZE)==V2_SHA and digest(ROOT/V1_FREEZE)==V1_SHA
            and set(p['cat_rgb'])=={str(cam) for cam in target.CAMERAS}
            and p['parent']==dict(path=screen.FREEZE,sha256=PARENT_SHA) and p['training']==overrides
            and p['predict_work']==PREDICT_WORK and p['normal_work']==NORMAL_WORK
            and p['convention']==target.WITNESS and p['inputs']['raster']==train.RASTER,
            'Changed Gate 37 design, raster or work')
    for name,i in p['sources'].items():
        check(ROOT/name,i)
    return dict(base,**overrides,output=p['training_output'],prediction_output=p['prediction_output'],
        gate37=p,normal_work=NORMAL_WORK,target_inventory=p['inputs']['inventory'])


def authorization(f,commit,sha,phase,target_seal=None):
    common = dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,phase=phase,
                  launches=1,retries=0,historical_checkpoint_reads=0,independent_rendering=0,material_updates=0)
    if phase=='predictions':
        return dict(common,output=f['prediction_output'],work=PREDICT_WORK,convention=target.WITNESS,
                    cat_rgb=f['gate37']['cat_rgb'],
                    raster=train.RASTER,gate36=f['gate37']['inputs']['archive']['inference'],
                    optimizer_updates=0)
    require(phase=='geometry' and target_seal is not None,'Bind the admitted target seal for geometry')
    _,bound = target_binding(f,target_seal)
    return geometry_authorization(f,common,bound)


def geometry_authorization(f,common,bound):
    return dict(common,output=f['output'],image=f['image'],acquisition=f['acquisition_manifest'],
        targets=bound,raster=train.RASTER,phase_order=[*PHASES,'verify'],seed=6033,geometry_source=f['scientific_sources']['geometry'],
        updates_per_arm=train.STOP,checkpoint_reads={p:[1000 if p.endswith('-train') else train.STOP] for p in PHASES},
        scheduler_end=train.HORIZON,work=f['work'],resources=f['resources'],prefix_work=f['prefix_work'],
        offline=f['offline'],normal_work=NORMAL_WORK,gpu_inference_calls=0)


def target_binding(f,sha):
    out = Path(f['prediction_output'])
    seal = read(check(out/'target-seal.json',dict(bytes=(out/'target-seal.json').stat().st_size,sha256=sha)))
    convention = read(check(out/'convention.json',seal['convention']))
    inputs = f['gate37']['inputs']
    require(seal['execution']['freeze_sha256']==digest(ROOT/FREEZE)
            and seal['execution']['protocol']==PROTOCOL and seal['execution']['phase']=='predictions'
            and seal['execution']==convention['execution']
            and (out/'exit-code.txt').read_text().strip()=='0' and convention['passed'] and seal['calls']==78
            and seal['reused']==inputs['archive']['reused'],'Detached or failed Gate 37 convention/target execution')
    execution = seal['execution']
    prediction_auth = out/'authorization.json'
    require(digest(prediction_auth)==execution['authorization_sha256']
            and read(prediction_auth)==authorization(f,execution['commit'],execution['freeze_sha256'],'predictions'),
            'Detached Gate 37 prediction authorization')
    check(out/'freeze.json',item(ROOT/FREEZE))
    for name,i in convention['artifacts'].items():
        check(out/name,i)
    import numpy as np
    witness = {}
    for camera in target.CAMERAS:
        binding = f['gate37']['cat_rgb'][str(camera)]
        require(convention['artifacts'][f'convention-cat-{camera}-rgb.png']==binding['identity'],
                'Detached executed Cat witness RGB identity')
        _,hit,optical,_ = target.verified_cat_input(inputs,camera,binding)
        name = f'convention-cat-{camera}.npz'
        with np.load(check(out/name,convention['artifacts'][name]),allow_pickle=False) as z:
            witness[camera] = (z['normal_model'],z['valid'],hit,optical)
    replayed = target.witness_gate(witness)
    require(replayed['passed'] and replayed=={k:convention[k] for k in replayed},
            'Recorded Gate 37 coordinate witness differs from saved-array replay')
    wanted = {str(r['camera']):r for r in inputs['inventory'] if str(r['camera']) not in seal['reused']}
    require(set(seal['generated'])==set(wanted),'Detached Gate 37 generated fitting inputs')
    for cam,row in seal['generated'].items():
        require(all(row[k]==v for k,v in wanted[cam].items()),'Changed Gate 37 image identity')
        check(out/f'predictions/bear-{cam}.npz',row['file'])
    root = out/'training-targets'
    manifest = read(check(root/'targets.json',seal['target_manifest']))
    require(manifest['convention_passed'] and manifest['convention']==seal['convention']
            and manifest['images']==inputs['inventory']
            and {p.name for p in root.iterdir()}=={'targets.npy','targets.json'},'Unexpected Gate 37 training mount')
    train.packed_targets(root,manifest)
    return root,dict(seal_sha256=sha,manifest_sha256=seal['target_manifest']['sha256'],
                     inference_execution=seal['execution'],packed=manifest['packed'])


def approval(f,args,path,bound_stage):
    mode = 'predictions' if args.phase in ('prediction-preflight','predict') else 'geometry'
    require(path==path.resolve() and digest(path)==args.authorization_sha256,'Detached Gate 37 authorization bytes')
    a = read(path)
    if bound_stage:
        common = dict(approved=True,protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
                      phase='geometry',launches=1,retries=0,historical_checkpoint_reads=0,
                      independent_rendering=0,material_updates=0)
        expected = geometry_authorization(f,common,a['targets'])
    else:
        expected = authorization(f,args.commit,args.freeze_sha256,mode,a.get('targets',{}).get('seal_sha256'))
    require(a==expected,'Exact Gate 37 authorization required')
    return a


def stage(f,batch):
    source = batch/'runtime-source'
    source.mkdir()
    names = {**f['native_sources'],**f['gate37']['sources'],screen.FREEZE:item(ROOT/screen.FREEZE),FREEZE:item(ROOT/FREEZE)}
    for name,identity in names.items():
        dest = source/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        copyfile(check(ROOT/name,identity),dest)
        check(dest,identity)
    prefix_source = full.prefix_inputs(f,'original')
    dest = batch/'prefix-input'
    dest.mkdir()
    for name,identity in f['prefix']['original']['files'].items():
        check(Path(copyfile(prefix_source/name,dest/name)),identity)


def native(f,args):
    from experiments import bear_gate31_native as body
    from experiments.bell_illumination_reference_gate15 import validate_runtime

    a = approval(f,args,Path('/authorization.json'),True)
    arm,op = args.phase.split('-')
    active = f'geometry_{op}'
    inputs = (Path('/inputs/jit'),)
    if op=='train':
        inputs += (Path('/inputs/training'),Path('/inputs/prefix'))
        if arm=='guided':
            inputs += (train.TARGET_ROOT,)
    else:
        inputs += (Path('/inputs/G'),Path('/inputs/domain.npy'))
    validate_runtime(inputs)
    call = SimpleNamespace(**dict(vars(args),phase=active))
    f = dict(f,study_arm=arm,prefix_reference=f['prefix'][arm],targets=a['targets'])
    ns = dict(vars(body),STOP=train.STOP)
    exec(compile(extraction_source(),'gate37-extract','exec'),ns)

    def extract(plan,bound,r,*rest):
        previous = read(Path('/inputs/G/receipt.json'))
        require(previous['study_arm']==arm and previous['prefix_gate']['passed']
                and previous['prefix_gate']['archive']==plan['prefix_reference']['identity'],
                'Foreign Gate 37 extraction endpoint')
        r['study_arm']=arm
        ns['geometry_endpoint'](plan,bound,r,*rest)

    with patch.object(body,'geometry_train',train.geometry_train),patch.object(body,'run_geometry',train.run_geometry),          patch.object(body,'geometry_endpoint',extract):
        parent.native(f,call,authorize=lambda *_:None)


def geometry_verifier():
    # Open3D's CPU dependencies use the Gate 36 recovery import policy.
    sys.path[:] = [p for p in sys.path if Path(p).resolve()!=ANACONDA_SITE_PACKAGES]
    import open3d
    from experiments.analyze_bear_normal_gate37 import verify
    require(hasattr(open3d.t.geometry,'RaycastingScene'),'Open3D CPU raycasting import unavailable')
    return verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prediction-preflight','predict','preflight','stage','verify',*PHASES))
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--authorization',type=Path)
    args = parser.parse_args()
    f = plan(args.freeze_sha256)
    if args.phase in PHASES:
        native(f,args)
        return
    normal.revision(ROOT,args.commit)
    predict = args.phase in ('prediction-preflight','predict')
    batch = Path(f['prediction_output'] if predict else f['output'])
    path = args.authorization or batch/'authorization.json'
    a = approval(f,args,path,False)
    if predict:
        inputs = f['gate37']['inputs']
        v = target.v2.plan(inputs['archive']['freeze']['sha256'])
        if args.phase=='prediction-preflight':
            require(not os.path.lexists(batch) and target.bind(f)==inputs,'Detached Gate 37 inference inputs or replayed batch')
            for cam in target.CAMERAS:
                target.verified_cat_input(inputs,cam,f['gate37']['cat_rgb'][str(cam)])
            target.check_prediction_runtime(v)
            normal.model_files(v)
            with redirect_stdout(sys.stderr):
                target.prediction_imports(v)
            require(disk_usage(batch.parent).free>=PREDICT_WORK['output_bytes'],'Insufficient target staging disk')
            print(batch)
        else:
            check(batch/'freeze.json',item(ROOT/FREEZE))
            execution = dict(protocol=PROTOCOL,phase='predictions',commit=args.commit,
                             freeze_sha256=args.freeze_sha256,authorization_sha256=args.authorization_sha256)
            target.run(dict(inputs,acquisition_root=f['acquisition_root'],cat_rgb=f['gate37']['cat_rgb']),batch,execution)
        return

    require({k:version(k) for k in f['cpu_runtime']}==f['cpu_runtime']
            and sys.executable==f['cpu_interpreter'],'Detached Gate 37 CPU verifier environment')
    if args.phase=='preflight':
        require(not os.path.lexists(batch),'Gate 37 geometry output already consumed')
        screen.host_inputs(screen.plan(PARENT_SHA))
        root = Path(f['prediction_output'])/'training-targets'
        r=f['resources']
        print('\n'.join(map(str,(batch,f['image'],f['acquisition_root'],f['jit_cache_root'],f['domain']['path'],
             r['batch_seconds'],r['geometry_train_outer_seconds'],r['geometry_train_inner_seconds'],
             r['geometry_extract_outer_seconds'],r['geometry_extract_inner_seconds'],r['verify_seconds'],root))))
        return
    check(batch/'freeze.json',item(ROOT/FREEZE))
    if args.phase=='stage':
        stage(f,batch)
    else:
        geometry_verifier()(f,args,batch)


if __name__=='__main__':
    main()
