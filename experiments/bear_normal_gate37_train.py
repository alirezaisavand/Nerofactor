"""Gate 34 A training with one optional foreground-rendered normal objective."""
import ast
from contextlib import contextmanager
import inspect
import json
import math
from pathlib import Path
import textwrap
from unittest.mock import patch

import numpy as np

from audits.bear_gate31 import SIZE
from benchmarks.bell_nero_gate29 import check, item, read
from experiments import bear_full_endpoint_gate34_train as full
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require

STOP = 50000
KEEP = (1000, 15000, 30000, STOP)
HORIZON = 300000
START, END, PEAK = 1000, 20000, .005
PROBES = (1000, 4999, 9999, 14999, 19999, 29999, 49999)
COMPONENTS = ('loss_rgb','loss_eikonal','loss_mask','loss_curv','loss_opacity','loss_occ')
KEY = 'loss_gate37_normal'
RASTER = dict(height=SIZE[0],width=SIZE[1])
SAMPLE_EPS = 1e-4
MOMENT_EPS = .05
PIXEL_ATOL = .002
TARGET_ROOT = Path('/inputs/normal-targets')


def weight(step):
    if START <= step < END:
        return .5*PEAK*(1+math.cos(math.pi*(step-START)/(END-START)))
    return 0.


def foreground_moment(torch, gradient, inner, weights):
    """Use exactly the native foreground-only transmittance and SDF gradients."""
    field = weights.new_zeros((*weights.shape,3))
    if gradient is not None:
        length = torch.norm(gradient,dim=-1,keepdim=True)
        field[inner] = gradient/length.clamp_min(SAMPLE_EPS)
    return (field*weights.unsqueeze(-1)).sum(dim=1)


def angular_objective(torch, moment, opacity, target, eligible):
    """Bounded signed angular reward with a fixed, observed-target denominator."""
    eligible = eligible.to(dtype=moment.dtype)
    a = opacity.clamp(0.,1.)
    # Retain the native graph through both the SDF normal and foreground weights.
    scale = torch.sqrt(moment.square().sum(dim=-1)+(MOMENT_EPS*a).square()+1e-12)
    dot = ((moment*target).sum(dim=-1)/scale).clamp(-1.,1.)
    reward = (.5*(1.+dot)).square()
    return ((1.-a*reward)*eligible).sum()/eligible.sum().clamp_min(1.)


def recover_pixels(torch, dirs, camera, intrinsics):
    """Invert the native edge-origin (col+.5,row+.5) camera directions."""
    ray = torch.bmm(intrinsics[camera],dirs.unsqueeze(-1)).squeeze(-1)
    centers = ray[:,:2]/ray[:,2:]
    indices = (centers-.5).round().long()
    h,w = SIZE
    require(bool(torch.all(torch.abs(centers-(indices+.5))<=PIXEL_ATOL))
            and bool(torch.all((indices[:,0]>=0)&(indices[:,0]<w)&(indices[:,1]>=0)&(indices[:,1]<h))),
            'Gate 37 native ray does not map to an authenticated pixel center')
    return indices[:,1]*w+indices[:,0]


def packed_targets(root, manifest):
    require(manifest.get('raster')==RASTER,'Unexpected Gate 37 packed raster height or width')
    path = check(root/'targets.npy',manifest['packed'])
    data = np.load(path,allow_pickle=False,mmap_mode='r')
    require(data.shape==(len(manifest['images']),math.prod(SIZE),4)
            and data.dtype==np.float32 and data.flags.c_contiguous,'Unexpected packed normal raster')
    return data


def lookup_targets(torch, packed, dirs, camera, intrinsics):
    pixels = recover_pixels(torch,dirs,camera,intrinsics)
    return torch.from_numpy(packed[camera.numpy(),pixels.numpy()])


def world_targets(torch, raw, rotation):
    """Rotate model left/up/toward into the calibrated world frame."""
    return torch.bmm(-raw.unsqueeze(1),rotation).squeeze(1)


def render_source(source):
    return replace(textwrap.dedent(source), (
        ('    outer_mask = ~inner_mask','    outer_mask = ~inner_mask\n    normal_gradient = None'),
        ('        sampled_color[inner_mask], occ_info, albedo_color, shaded_color',
         '        normal_gradient = gradients\n        sampled_color[inner_mask], occ_info, albedo_color, shaded_color'),
        ("    outputs['loss_opacity'] = opacity_loss",
         """    if is_train and normal_weight(step)>0.:
        outputs['gate37_moment'] = foreground_moment(torch,normal_gradient,inner_mask,weights_inner)
    outputs['loss_opacity'] = opacity_loss"""),
    ))


def render_binding(root):
    path = root/'scientific_sources/geometry_g/network/renderer.py'
    source = path.read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='NeROShapeRenderer')
    method = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='render_core')
    lines = source.splitlines(keepends=True)
    return render_source(''.join(lines[method.lineno-1:method.end_lineno]))


def geometry_train():
    return replace(full.geometry_train(), (
        ('t.lr_manager.end_iter==g.STEP','t.lr_manager.end_iter==HORIZON'),
        ("'depth':300","'depth':g.LIMITS['validation_calls']"),
        ('        monitor.initialize(t)\n','        monitor.initialize(t)\n        supervision.initialize(t)\n'),
        ("        if name=='before_backward' and vals['step']<1000:",
         "        if name=='before_backward' and vals['step'] in NORMAL_PROBES:\n"
         "            supervision.probe(t,vals,monitor.parameters)\n"
         "        if name=='before_backward' and vals['step']<1000:"),
    ))


def native_binding():
    return replace(full.native_binding(), (
        ('cfg=dict(cfg,SDF_loss_weight=3)','cfg=dict(cfg,SDF_loss_weight=3,total_step=STOP)'),
        ('best_saves_max=300,periodic_saves=300,validation_calls=300',
         'best_saves_max=50,periodic_saves=50,validation_calls=50'),
        ('        derivative=stack.enter_context(select(renderer,mask_observer))',
         '        derivative=stack.enter_context(select(renderer,mask_observer))\n'
         '        stack.enter_context(supervision.bind(renderer.NeROShapeRenderer,derivative))'),
        ('FG_WITNESS=texture_witness,monitor=monitor,',
         'FG_WITNESS=texture_witness,monitor=monitor,supervision=supervision,HORIZON=HORIZON,NORMAL_PROBES=NORMAL_PROBES,'),
        ("    observer=LegacyObserver if arm=='original' else continuous.Observer",
         "    observer=LegacyObserver"),
        ("        if arm=='continuous':\n            stack.enter_context(selected(loss))\n",''),
    ))


def comparable_receipt(row):
    require(row['scheduler']['end_iter']==HORIZON,'Changed Gate 37 scheduler horizon')
    projected = dict(row)
    for key in ('effective_trainer','effective_renderer'):
        require(row[key]['total_step']==STOP,'Changed Gate 37 endpoint')
        projected[key] = dict(row[key],total_step=HORIZON)
    return projected


class Supervision:
    def __init__(self, out, report, torch, plan, root):
        self.out,self.report,self.torch,self.plan,self.root = out,report,torch,plan,root
        self.guided = plan['study_arm']=='guided'
        report['normal_supervision'] = dict(applied_updates=0,probes=[],reverse_sweeps=0,active_rays=0)
        self.receipt = report['normal_supervision']

    def initialize(self, trainer):
        if not self.guided:
            return
        rotate = trainer.network.train_poses[:,:,:3]
        self.intrinsics = trainer.network.train_imgs_info['Ks'].cpu()
        self.rotation = rotate.detach()
        binding = read(TARGET_ROOT/'targets.json')
        wanted = self.plan['targets']['manifest_sha256']
        from infrastructure.stage_sources import digest
        require(digest(TARGET_ROOT/'targets.json')==wanted
                and binding['images']==self.plan['target_inventory'] and binding['convention_passed']
                and tuple(trainer.network.train_imgs_info['imgs'].shape[-2:])==SIZE
                and list(trainer.network.train_ids)==[a['filename'] for a in binding['images']],
                'Detached Gate 37 target staging or calibration')
        self.normals = packed_targets(TARGET_ROOT,binding)
        # Native train_losses aliases val_losses. Use a new list to isolate validation.
        trainer.train_losses = [*trainer.train_losses,self.loss]

    @contextmanager
    def bind(self, renderer, derivative):
        if not self.guided:
            yield
            return
        original = renderer.render_core
        code = render_source(inspect.getsource(original))
        require(code==render_binding(self.root),'Detached native Gate 37 render insertion')
        ns = dict(original.__globals__,normal_weight=weight,foreground_moment=foreground_moment)
        exec(compile(code,'gate37-render-core','exec'),ns)
        train_step = derivative.train_step

        def tracked(net,step):
            if weight(step)==0.:
                return train_step(net,step)
            start,n = net.train_batch_i,net.cfg['train_ray_num']
            sl = slice(start,start+n)
            batch = net.train_batch
            camera,dirs,mask = batch['idxs'][sl,0],batch['dirs'][sl],batch['masks'][sl]
            raw = lookup_targets(self.torch,self.normals,dirs,camera,self.intrinsics)
            outputs = train_step(net,step)
            self.attach(outputs,raw,camera,mask,step)
            return outputs

        with patch.object(derivative,'render_core',ns['render_core']),patch.object(derivative,'train_step',tracked):
            yield

    def attach(self, outputs, raw, camera, mask, step):
        torch = self.torch
        a = outputs['fg_acc']
        moment = outputs.pop('gate37_moment')
        require(len(a)==len(raw)==512,'Unexpected Gate 37 native supervision beam')
        raw,mask = raw.to(a.device),mask.to(a.device)
        eligible = (mask>.5)&(raw[:,3]>.5)
        target = world_targets(torch,raw[:,:3],self.rotation[camera.to(a.device)])
        loss = angular_objective(torch,moment,a,target,eligible)
        outputs['gate37_loss'] = loss
        self.receipt['applied_updates']+=1
        self.receipt['active_rays']+=len(a)
        if (step-START)%250==0 or step in PROBES:
            length = torch.norm(moment.detach(),dim=-1)
            stats = dict(step=step,weight=weight(step),rays=len(a),foreground=int((mask>.5).sum()),
                eligible=int(eligible.sum()),low_opacity=int((eligible&(a<.1)).sum()),
                small_moment=int((eligible&(length<=MOMENT_EPS*a.detach()+1e-6)).sum()),
                eligible_opacity_sum=float(a.detach()[eligible].sum()),loss=float(loss.detach()))
            with (self.out/'normal-coverage.jsonl').open('a') as fp:
                fp.write(json.dumps(stats,allow_nan=False)+'\n')

    @staticmethod
    def loss(outputs, data, step):
        return {KEY:weight(step)*outputs['gate37_loss']} if weight(step)>0. else {}

    def probe(self, trainer, values, parameters):
        from experiments.bear_initialization_gate32_train import vector, cosine

        torch = self.torch
        step = values['step']
        log = values['log_info']
        normal = log.get(KEY)
        terms = {name:log[name].mean() for name in COMPONENTS if name in log}
        if normal is not None:
            terms[KEY] = normal.mean()
        self.receipt['reverse_sweeps']+=sum(int(v.requires_grad) for v in terms.values())
        require(self.receipt['reverse_sweeps']<=self.plan['normal_work']['reverse_sweeps_per_arm'],
                'Gate 37 gradient diagnostic cap exceeded')
        grads = {name:vector(torch,torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
                       if loss.requires_grad else (None,)*len(parameters),parameters) for name,loss in terms.items()}
        require(all(np.isfinite(g).all() for g in grads.values()),'Nonfinite Gate 37 SDF component gradient')
        prior = grads.get(KEY)
        self.receipt['probes'].append(dict(step=step,weight=weight(step) if self.guided else 0.,
            native_weighted_loss={n:float(x.detach()) for n,x in terms.items()},
            gradient_norm={n:float(np.linalg.norm(x)) for n,x in grads.items()},
            cosines={} if prior is None else {n:cosine(prior,x) for n,x in grads.items() if n!=KEY}))


def run_geometry(out,source,plan,report,torch,cfg,budget,progress):
    from infrastructure.stage_sources import ROOT
    watch = Supervision(out,report,torch,plan,ROOT)
    caps = plan['prefix_work']
    used = report['prefix_work'] = dict.fromkeys(caps,0)

    def charge(key,amount):
        require(0<=amount<=caps[key]-used[key],'Gate 37 prefix diagnostic cap: '+key)
        used[key]+=amount

    def admit(path,r,reference,t,original):
        projected = comparable_receipt(r)
        full.admit_prefix(path,projected,reference,t,original)
        r['prefix_gate']=projected['prefix_gate']

    namespace = dict(vars(full.parent),G_UPDATES=STOP,G_KEEP=KEEP,geometry_train=geometry_train,
        prefix=full.prefix,LegacyObserver=full.LegacyObserver,patch=patch,admit_prefix=admit,
        STOP=STOP,HORIZON=HORIZON,NORMAL_PROBES=PROBES,supervision=watch,charge=charge)
    exec(compile(native_binding(),'gate37-training-binding','exec'),namespace)
    namespace['run_geometry'](out,source,plan,report,torch,cfg,budget,progress)
    expected = END-START if watch.guided else 0
    require(report['prefix_gate']['passed'] and used==caps and report['stability_rows']==1000
            and report['paired_v2_reverse_sweeps']==0 and watch.receipt['applied_updates']==expected
            and watch.receipt['active_rays']==expected*512 and [p['step'] for p in watch.receipt['probes']]==list(PROBES),
            'Incomplete Gate 37 geometry or normal work')
    report['stability_ledger']=item(out/full.legacy.LEDGER)
    if watch.guided:
        watch.receipt['coverage_ledger']=item(out/'normal-coverage.jsonl')
