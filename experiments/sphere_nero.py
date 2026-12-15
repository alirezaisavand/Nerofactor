"""N-I and N-A. Transport for the pinned official Stage I trainer, no training CLI."""
from contextlib import contextmanager, ExitStack
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks import sphere_pair as pair
from experiments import bell_nero_gate29_train as parent
from experiments.sphere_nero_observation import observe

SPLIT = {k: list(map(str,v)) for k,v in [('train',pair.FIT),('validation',pair.VAL),('held_view_nvs',pair.HELD)]}
W = pair.SIZE
PIXELS = [0,W-1,W,(W-1)*W,W*W-1,(W+1)*(W//2),257*W+685]
VAL_RAYS = (W//4)**2
RETAIN = (1000,50000,150000)  # 300k is also kept as the endpoint by the parent.
ACCESS = {k:dict.fromkeys(['rgb','K','pose'], len(SPLIT[k])) for k in ('train','validation')}


def configuration(cfg, arm, seed=6033):
    pair.check(arm in ('N-I','N-A') and cfg['loss']==parent.LOSSES and
               cfg['total_step']==300000 and cfg['optimizer_type']=='adam' and
               cfg['lr_type']=='warm_up_cos', 'Unexpected recipe')
    cfg['name'] = 'sphere_'+arm
    cfg['random_seed'] = seed
    for obj in [cfg, cfg['train_dataset_cfg'], cfg['val_set_list'][0]['cfg']]:
        pair.check(obj['database_name']=='syn/bell', 'Unexpected native template')
        obj['database_name'] = 'syn/sphere'
    return cfg


def validate(root, files, split, expected):
    pair.check(split == SPLIT and set(files)=={'cameras.json'} | {
        f'sphere/{i}.png' for i in pair.FIT+pair.VAL}, 'Invalid fitting manifest')
    pair.check({str(p.relative_to(root)) for p in root.rglob('*')}==set(files)|{'sphere'},
               'Training mount contains unexpected data')
    for name, item in files.items():
        parent.g.check(root/name,item)
    pair.check(expected==files['cameras.json']['sha256'], 'Unbound camera subset')
    cams=json.loads((root/'cameras.json').read_bytes())
    pair.check(set(cams)==set(SPLIT['train']+SPLIT['validation']), 'Camera set differs')
    return {c:tuple(np.array(a,np.float32) for a in arrays) for c,arrays in cams.items()}


class Views(parent.RGBOnly):
    bind = parent.bind_method(parent.Acquisition.bind, [
        ("a.root/'bell'", "a.root/'sphere'"), ("name=='syn/bell'", "name=='syn/sphere'"),
        ('database.random.seed(g.SEED)', 'database.random.seed(a.seed)')])


@contextmanager
def bind(database,renderer,dataset,root,cameras,split,seed=6033):
    pair.check(split==SPLIT, 'Unexpected split')
    acq=Views(root,cameras,split)
    acq.seed=seed
    cls=renderer.NeROShapeRenderer
    with ExitStack() as stack:
        for module in (renderer,dataset):
            for key in ('parse_database_name','get_database_split'):
                stack.enter_context(patch.object(module,key,getattr(module,key)))
        stack.enter_context(patch.object(renderer,'build_imgs_info',renderer.build_imgs_info))
        stack.enter_context(patch.object(cls,'test_step',parent.adapter.validation_rgb_only(cls.test_step)))
        acq.bind(database,renderer,dataset)
        yield acq


def camera_witness(network,cameras,split,torch):
    records = {}
    for i in (split['train'][0],split['train'][-1],split['validation'][0]):
        p,k=cameras[i]
        imgs=dict(imgs=torch.zeros(1,3,pair.SIZE,pair.SIZE),poses=torch.from_numpy(p)[None],
                  Ks=torch.from_numpy(k)[None])
        batch,poses,rows,h,w=network._construct_ray_batch(imgs)
        pair.check((h,w,rows)==(pair.SIZE,pair.SIZE,pair.SIZE**2),'Unexpected camera dimensions')
        got=network._process_ray_batch({key:x[PIXELS] for key,x in batch.items()},poses)
        expected=pair.primary(p.astype(float),k.astype(float),np.array(PIXELS))
        error=[float(abs(a.detach().numpy()-b).max()) for a,b in zip(got,expected)]
        pair.check(max(error)<=2e-6 and all(torch.isfinite(x).all() for x in got),'Camera mismatch')
        records[i]=error
    return records


def chunk(role,report):
    if role=='train':
        return 512
    return min(512,VAL_RAYS-report['ray_counts']['validation']%VAL_RAYS)


def record_validation(out,step,metrics,value):
    scalar={}
    for name,values in metrics.items():
        array=np.asarray(values)
        pair.check(array.size>0 and np.isfinite(array).all(),'Invalid native validation value')
        scalar[name]=dict(count=int(array.size),mean=float(array.mean(dtype=np.float64)))
    pair.check(scalar['psnr']['mean']==float(value),'Native PSNR scalar differs')
    with (out/'validation.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(step=step,PSNR=float(value),metrics=scalar),allow_nan=False)+'\n')


def trainer():
    """Adapt only dataset bindings, checks and retention. Upstream Trainer.run is untouched."""
    batch=parent.bind_method(parent.batched_camera_witness, [
        ("policy['constructed_ray_rows'],128,128", "policy['constructed_ray_rows'],SIZE,SIZE")], SIZE=pair.SIZE)
    return parent.bind_method(parent.run, [
        ("cfg['dataset_dir']=str(root)", "configuration(cfg,f['arm'],f['seed'])\n    cfg['dataset_dir']=str(root)"),
        ('122*128**2','len(SPLIT["train"])*SIZE**2'), ("camera='58'", "camera='5'"),
        ("==(6033,g.STEP", "==(f['seed'],g.STEP"),
        ("and not n.color_network.cfg['human_light']", "and n.color_network.outer_light[0].in_features==f['scalar_ide_features']==72 and not n.color_network.cfg['human_light']"),
        ("adapter.bind_acquisition(database,renderer,train_dataset,root,cameras,f['splits'])",
         "adapter.bind_acquisition(database,renderer,train_dataset,root,cameras,f['splits'],f['seed'])"),
        ('and count==512 and kwargs', 'and count==chunk(role,r) and kwargs'),
        ('100000,200000,g.STEP','100000,150000,200000,g.STEP'),
        ("    with adapter.bind_acquisition", "    with observe(renderer,native.name2loss['init_sdf_reg'],out,torch,caps,r), adapter.bind_acquisition"),
        ("                r['kept'][str(step)]=g.item(retained)", "                r['kept'][str(step)]=g.item(retained)\n                r.setdefault('retained_network_sha256',{})[str(step)]=state_sha(self.network.state_dict())"),
        ("            r['validation_calls']+=1", "            record_validation(out,k,metrics,value)\n            r['validation_calls']+=1")],
        g=SimpleNamespace(**{**vars(parent.g),'KEEP':RETAIN}), ACCESS=ACCESS, SPLIT=SPLIT, SIZE=pair.SIZE,
        observe=observe, record_validation=record_validation, chunk=chunk, configuration=configuration, adapter=SimpleNamespace(validate_rgb_root=validate,bind_acquisition=bind),
        ray_witness=camera_witness,batched_camera_witness=batch)


def extract(network,field,folder,outside,torch,row,budget,progress):
    from experiments import bell_nero_gate29_evaluate as ev
    pair.check(row['step'] in (50000,150000,300000), 'Undeclared snapshot')
    capture=parent.bind_method(ev.capture,[("'official-nero-300000.ply'", "('official-nero-%d.ply'%row['step'])")])
    raw=capture(network,field,folder,outside,torch,row,budget,progress)
    valid,any_inside=ev.inherited.p.policy.domain_cells(outside)
    return ev.controls.capture_runner().__globals__['candidate'](raw,valid,any_inside,folder,row)
