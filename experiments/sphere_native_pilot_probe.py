"""Native replay, bounded render/backward timing and independent composite stencils."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from benchmarks import sphere_native_pilot as pilot
from experiments.sphere_native_pilot_reference import compare, load, profile
from experiments.sphere_native_pilot_train import assets, optimizer_check
from experiments.train_geometry_appearance_gate27 import load_state
from infrastructure.signatures import require
from scientific_variants.geometry_appearance_gate27 import frame_and_view, SCALE
from scientific_variants.geometry_spd_appearance_gate28 import reflectance
from scientific_variants.geometry_tensor_ide_v1 import bind_method
from scientific_variants.sphere_native_learned_v2 import bind


def rng():
    return torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()


def restore(state):
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])


def seed(value):
    torch.manual_seed(value)
    torch.cuda.manual_seed(value)


def tensor(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float32)


def checked_core(model, observer):
    return bind_method(type(model).render_core, [
        ('    dirs = rays_d.unsqueeze', '    observer.layout(inner_mask)\n    dirs = rays_d.unsqueeze'),
        ("    outputs = {", "    observer.compose(weights,sampled_color,inner_mask)\n    outputs = {"),
    ], observer=observer)


class Plane(nn.Module):
    def __init__(self, normal, point, depth, layout):
        super().__init__()
        self.normal, self.point, self.depth, self.layout = normal, point, depth, layout

    def signed(self, points):
        rays = self.layout.rays
        depth=self.depth[rays,None] if torch.is_tensor(self.depth) and self.depth.ndim else self.depth
        return ((points-self.point[rays])*self.normal[rays]).sum(-1,keepdim=True)-depth

    def forward(self, points):
        return torch.cat((self.signed(points),points.new_zeros((len(points),256))),-1)

    def gradient(self, points):
        with torch.enable_grad():
            points = points.requires_grad_(True)
            return torch.autograd.grad(self.signed(points).sum(), points, create_graph=True)[0]


class Composite(nn.Module):
    """Controlled local light readout using native NeuS samples and weights."""
    def __init__(self, frame, width, diffuse, f0, moment, decoder, eta, archived=None, gain=1.):
        super().__init__()
        self.frame,self.width,self.diffuse,self.f0 = frame,width,diffuse,f0
        self.moment,self.decoder,self.eta,self.archived,self.gain = moment,decoder,eta,archived,gain

    def layout(self, mask):
        self.rays = torch.nonzero(mask)[:,0]

    def forward(self, points,normals,views,features,human_poses,step=None):
        from utils.raw_utils import linear_to_srgb

        rays = self.rays
        diffuse = self.diffuse[rays]
        if self.archived is None:
            frame = self.frame[rays,:,:2]
            q = self.width[rays].square()
            q = torch.diag_embed(q if self.eta else q.mean(-1,keepdim=True).expand_as(q))
            u, m = self.moment.physical(normals,views,q,frame)
            specular = self.decoder(u)*SCALE*reflectance(m,self.f0)
        else:
            specular = self.archived[rays]
        color = linear_to_srgb(diffuse+self.gain*specular)
        self.specular = color-linear_to_srgb(diffuse)
        return color, {}

    def compose(self, weights, colors, mask):
        self.parts = dict(weights=weights,
                          inner=mask, background=(weights[...,None]*colors*(~mask)[...,None]).sum(1))
        specular = colors.new_zeros(colors.shape)
        specular[mask] = self.specular
        self.parts['specular'] = (specular*weights[...,None]).sum(1)


class Budget:
    def __init__(self, f, elapsed):
        self.f, self.elapsed = f, elapsed
        self.calls = self.slots = 0

    def render(self, rays):
        self.calls += 1
        self.slots += rays*self.f['probe']['native_slots']
        require(self.calls<=self.f['probe']['native_calls'] and self.slots<=self.f['probe']['native_sample_slots'],
                'Native probe render budget exceeded')
        self.elapsed()


def network(cfg, renderer, field, name, f, inputs):
    seed(f['seed'])
    # Official construction uses CPU tensor factories before transfer.
    torch.set_default_tensor_type('torch.FloatTensor')
    try:
        if name=='N':
            return renderer.NeROShapeRenderer(cfg,training=False).cuda()
        with bind(field,renderer,eta=pilot.ARMS.index(name),assets=inputs,
                  implementation=f.get('implementation','reference')):
            return renderer.NeROShapeRenderer(cfg,training=False).cuda()
    finally:
        torch.set_default_tensor_type('torch.cuda.FloatTensor')


def numeric_replay(inputs, limits, implementation):
    """Compare explicit FP32 cases and first derivatives on CPU and native CUDA."""
    from scientific_variants import sphere_anchored_moments as anchor
    from scientific_variants.sphere_v2_real import NativeMoments
    from scientific_variants.sphere_native_learned_v2 import bandwidth

    theta, table, rotation = inputs
    normals = [[0.,0.,1.],[0.,0.,1.],[.1,.6,.7],[.8,.2,.3],[0.,0.,1.],[0.,0.,1.]]
    outgoing = [[0.,0.,1.],[1.,.01,.004],[.2,.1,.85],[.7,-.2,.3],[1.,0.,0.],[.3,.2,-1.]]
    logits = [[0.,0.,0.,0.,0.,0.],[-1.,2.,-1.,.25,0.,.1],[0.,.3,-.2,-.2,.1,.4],
              [.6,-.12,.25,0.,.15,.2],[0.,0.,0.,0.,0.,0.],[.1,0.,0.,0.,0.,0.]]
    eps=torch.backends.cuda.matmul.allow_tf32
    pairs=[]
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        for device in ('cpu','cuda'):
            torch.set_default_tensor_type('torch.FloatTensor')
            scalar, moment_class=anchor.ScalarAnchor,NativeMoments
            if device=='cuda' and implementation=='fused':
                from scientific_variants.sphere_v2_fast import FastMoments,FastAnchor
                scalar,moment_class=FastAnchor,FastMoments
            with patch.object(anchor.base,'fixed_rotation',lambda:rotation.copy()):
                moment=moment_class(scalar(**table)).float().to(device).requires_grad_(False)
            moment.map.load_state_dict({k:torch.from_numpy(v) for k,v in theta.items()},strict=True)
            raw=torch.tensor(np.column_stack((normals,logits)),dtype=torch.float32,device=device).requires_grad_()
            n=nn.functional.normalize(raw[:,:3],dim=-1)
            view=nn.functional.normalize(torch.tensor(outgoing,device=device,dtype=raw.dtype),dim=-1)
            u=anchor.base.spd.frame(n)
            value=torch.cat(moment.physical(n,view,bandwidth(raw[:,3:],u,1),u),-1)
            loss=value.square().sum()
            step_grad,=torch.autograd.grad(loss,raw,retain_graph=True)
            grad,=torch.autograd.grad(loss,raw,create_graph=True)
            require(bool(torch.allclose(step_grad,grad,atol=limits['numeric_gradient_atol'],
                                        rtol=limits['numeric_rtol'])),'Native first/higher-order dispatch mismatch')
            curvature,=torch.autograd.grad(grad.square().sum(),raw)
            require(all(bool(torch.isfinite(x).all()) for x in (value,grad,curvature))
                    and bool((value[-2:]==0).all()),'Native grazing or isotropic finite witness differs')
            pairs.append((value.detach().cpu().numpy(),step_grad.detach().cpu().numpy()))
    finally:
        torch.backends.cuda.matmul.allow_tf32=eps
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    errors=[float(abs(a-b).max()) for a,b in zip(*pairs)]
    require(np.allclose(pairs[0][0],pairs[1][0],rtol=limits['numeric_rtol'],atol=limits['numeric_value_atol'])
            and np.allclose(pairs[0][1],pairs[1][1],rtol=limits['numeric_rtol'],atol=limits['numeric_gradient_atol']),
            'Native physical feature CPU/CUDA numeric replay differs')
    return dict(cases=len(normals),FP32_max_absolute=errors[0],gradient_max_absolute=errors[1],
                tf32_during_witness=False,finite_curvature=True)


def benchmark(f, renderer, field, cfg, inputs, charge, *, names=None, trace=None):
    from types import SimpleNamespace
    from experiments.bell_nero_gate29_train import state_sha
    from torch.nn.functional import normalize

    settings = f['probe']
    seed(8041)
    view = normalize(torch.rand(settings['benchmark_rays'],3,device='cuda')-.5,dim=-1)
    origin = 2*view
    directions = normalize(-view+.19*torch.randn_like(view),dim=-1)
    poses = origin.new_zeros((len(origin),3,4))
    results, replay = {}, {}
    for name in (('N',*pilot.ARMS) if names is None else names):
        model = network(cfg,renderer,field,name,f,inputs)
        shader = model.color_network
        optimizer = torch.optim.Adam(model.parameters())
        if name!='N':
            checked = {}
            optimizer_check(SimpleNamespace(network=model,optimizer=optimizer),checked)
        else:
            checked = {}
        state = state_sha(model.state_dict())
        before = rng()
        timer = []
        torch.cuda.reset_peak_memory_stats()
        for j in range(settings['benchmark_warmup']+settings['benchmark_steps']+2):
            restore(before)
            torch.cuda.synchronize()
            from contextlib import nullcontext
            profile_this=trace is not None and j==0
            start = perf_counter()
            with torch.autograd.profiler.profile(use_cuda=True) if profile_this else nullcontext() as profiler:
                model.zero_grad()
                charge.render(len(origin))
                step=settings['benchmark_step']
                out = model.render(origin,directions,*model.near_far_from_sphere(origin,directions),poses,
                                   step=step,cos_anneal_ratio=model.get_anneal_val(step))
                # Zero optimizer updates. Backward includes the derivative through
                # native create_graph=True SDF gradients.
                loss = ((out['ray_rgb']-.43).square().sum(-1)+.001).sqrt().mean()
                loss = loss+.1*out['gradient_error'].mean()
                loss.backward()
                torch.cuda.synchronize()
            end = perf_counter()
            if profile_this:
                trace(name,profiler)
            if j<2:
                gradient = model.sdf_network.lin0.weight_v.grad
                require(gradient is not None and bool(gradient.norm()>0) and bool(torch.isfinite(gradient).all()),
                        'Native Eikonal or RGB double backward failed')
                if name!='N':
                    require(all(p.grad is None for p in shader.physical.parameters()) and
                            shader.tensor.grad is not None and bool(torch.isfinite(shader.tensor.grad).all()),
                            'Missing or nonfinite physical head gradient')
                witness = (out['ray_rgb'].detach().cpu().numpy(),gradient.detach().cpu().numpy(),
                           tuple(t.numpy() for t in rng()))
                if j==0:
                    first = witness
                else:
                    error = max(float(abs(a-b).max()) for a,b in zip(first[:2],witness[:2]))
                    require(error<=settings['replay_atol'] and all(np.array_equal(a,b) for a,b in
                            zip(first[2],witness[2])), 'Scoped CUDA replay differs')
                    replay[name] = error
            elif j>=2+settings['benchmark_warmup']:
                timer.append(end-start)
        results[name] = dict(seconds=timer, median=float(np.median(timer)), initializer=state,
                             samples_per_call=len(origin)*settings['native_slots'],
                             peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), **checked)
        if name=='I-A':
            initial_i = first
        elif name=='T-A' and 'I-A' in results:
            require(results['I-A']['initializer']==state and
                    float(abs(initial_i[0]-first[0]).max())<=settings['replay_atol'] and
                    all(np.array_equal(a,b) for a,b in zip(initial_i[2],first[2])),
                    'Native initial tensor/scalar RGB, weights or sample RNG differ')
        del model, shader, optimizer, out
        torch.cuda.empty_cache()
    return results,replay


def render_panel(f, model, shader, frame, view, depth, charge):
    # One explicit all-miss ray plus the entire paired multiview stencil.
    n = len(view)
    origin = 2*view
    shift = torch.cross(view,view.new_tensor([0.,0.,1.]).expand_as(view),dim=-1)*.14
    origin = origin+shift
    origin = torch.cat((origin,origin[:1]+20*frame[:1,:,0]),0)
    view = torch.cat((view,view[:1]),0)
    point = torch.cat((shift*.15,shift[:1]*.15),0)
    normal = torch.cat((frame[:,:,2],frame[:1,:,2]),0)
    z = tensor(np.linspace(.7,3.3,f['probe']['native_slots']))[None].expand(n+1,-1)
    human = origin.new_zeros((n+1,3,4))
    plane = Plane(normal,point,depth,shader)
    charge.render(n+1)
    original_sdf, original_shader = model.sdf_network, model.color_network
    try:
        model.sdf_network, model.color_network = plane, shader
        outputs = checked_core(model,shader)(model,origin,-view,z,human,cos_anneal_ratio=1.,
                                                step=f['probe']['objective_probe_step'])
    finally:
        model.sdf_network, model.color_network = original_sdf, original_shader
    require(not bool(shader.parts['inner'][-1].any()),'Missing native background-only witness')
    require(bool(shader.parts['inner'][:-1].any()) and bool(torch.isfinite(outputs['ray_rgb']).all()),
            'Native composite fixture missing foreground or finite outputs')
    return dict(total=outputs['ray_rgb'][:-1],specular=shader.parts['specular'][:-1],
                background=shader.parts['background'][:-1],weights=shader.parts['weights'],
                inner=shader.parts['inner'],miss=outputs['ray_rgb'][-1])


def diffuse_at(stencil, offset, h):
    """Local diffuse function through the archived center and half-step nodes."""
    center=stencil[:,0]
    before,after=stencil[:,7:9],stencil[:,5:7]
    t=offset[...,None]/(.5*h)
    return center+(.5*t*(after-before)+t.square()*(.5*(after+before)-center[:,None])).sum(1)


def gradient_witness(f, model, moment, decoder, eta, fields, center, diffuse, f0, h, charge):
    """Use one RGB function for the live adjoint and its centered differences."""
    def evaluate(state):
        shift=state[:,:2]
        frame,view=frame_and_view(fields,center+shift)
        radiance=diffuse_at(diffuse,shift,h)
        shader=Composite(frame,fields[:,6:],radiance,f0,moment,decoder,eta)
        return render_panel(f,model,shader,frame,view,state[:,2],charge)

    axes=('normal_u','normal_v','depth')
    state=fields.new_zeros((len(fields),len(axes))).requires_grad_()
    base=evaluate(state)
    gradients={}
    for key in ('total','specular'):
        ad,=torch.autograd.grad(base[key].sum(),state,retain_graph=key=='total')
        gradients[key]=dict(ad=ad.detach().cpu().numpy(),fd=[])
    steps=(.5*h,.5*h,f['probe']['reference_distance'])
    with torch.no_grad():
        for j,step in enumerate(steps):
            offset=torch.zeros_like(state)
            offset[:,j]=step
            plus,minus=evaluate(offset),evaluate(-offset)
            for key in gradients:
                column=(plus[key]-minus[key]).sum(1)/(2*step)
                gradients[key]['fd'].append(column.cpu().numpy())
    results={}
    for key,item in gradients.items():
        fd=np.stack(item['fd'],axis=1)
        ad=item['ad']
        total_fd,total_ad=fd.sum(0),ad.sum(0)
        normal=lambda x: f['probe']['fp32_gradient_atol']+.03*abs(x[..., :2]).max(axis=-1)
        depth=lambda x:.05+.12*abs(x[...,2])
        def tolerances(x):
            return np.stack((normal(x),normal(x),depth(x)),axis=-1)
        residual=abs(total_fd-total_ad)
        tolerance=tolerances(total_fd)
        def serial(x):
            return np.where(np.isfinite(x),x,None).tolist()
        results[key]=dict(ad=serial(ad),fd=serial(fd),residual=serial(abs(fd-ad)),
                          diagnostic_tolerance=serial(tolerances(fd)),
                          summed_ad=serial(total_ad),summed_fd=serial(total_fd),
                          summed_residual=serial(residual),summed_tolerance=serial(tolerance),
                          passed=bool(np.isfinite(ad).all() and np.isfinite(fd).all() and (residual<=tolerance).all()))
    return dict(axes=list(axes),steps=list(steps),components=results,
                foreground_slots=base['inner'][:-1].sum(1).cpu().tolist(),
                rays=len(fields)+1,charged_calls=charge.calls,charged_slots=charge.slots)


def panel_probe(f, renderer, field, cfg, inputs, charge, out):
    root=Path('/inputs/probe-reference')
    fref=f['probe_reference']['files']
    data=load(root,'panel.npz',fref['panel.npz'])
    fields, offsets = data['fields'], data['offsets']
    groups, views = fields.shape[:2]
    rows = tensor(np.repeat(fields.reshape(-1,8),9,axis=0))
    off = tensor(np.repeat(offsets[:,None],views,axis=1).reshape(-1,2))
    frame, view = frame_and_view(rows,off)
    true_frame,_ = frame_and_view(rows,torch.zeros_like(off))
    f0=tensor(data['f0'])
    wdelta=float(data['log_width_difference'])
    zd=f['probe']['reference_distance']
    h=float(data['h'])
    records={'total':[],'specular':[]}
    captures={}
    errors={'I-A':[],'T-A':[]}
    native_ad=[]
    model=network(cfg,renderer,field,'T-A',f,inputs)
    moment=model.color_network.physical
    for l, light in enumerate(('L0','L1','L2')):
        truth_radiance = tensor(np.repeat(data['target'][:,:,None,l],9,axis=2).reshape(-1,3,3))
        with torch.no_grad():
            fixed = render_panel(f,model,Composite(true_frame,rows[:,6:],truth_radiance[:,0],f0,moment,None,1,
                                 archived=truth_radiance[:,1]),true_frame,view,0.,charge)
        nominal = data['nominal'][:,:,:,l].reshape(-1,3,3)
        for name in ('reference',*pilot.ARMS):
            if name=='reference':
                decoder, eta = None,1
            else:
                key=f'{light}-{f["seed"]}-{name}.npz'
                decoder=load_state(pilot.gate.check(root/key,fref[key])).cuda()
                eta=pilot.ARMS.index(name)

            def call(width_factor=0.,gain=1.,depth=0.,orientation=frame, archive=nominal[:,1]):
                w=rows[:,6:]*np.exp(width_factor)
                shader=Composite(orientation,w,tensor(nominal[:,0]),f0,moment,decoder,eta,
                                 archived=tensor(archive) if decoder is None else None,gain=gain)
                return render_panel(f,model,shader,orientation,view,depth,charge)

            with torch.no_grad():
                values=dict(base=call(), ahead=call(depth=zd),behind=call(depth=-zd),
                            more=call(wdelta,archive=data['varied'][1,:,:,:,l,1].reshape(-1,3)),
                            less=call(-wdelta,archive=data['varied'][0,:,:,:,l,1].reshape(-1,3)),
                            bright=call(gain=np.exp(.02)),dim=call(gain=np.exp(-.02)))
            for key, value in values.items():
                for k, a in value.items():
                    captures[f'{light}-{name}-{key}-{k}']=a.detach().cpu().numpy()
            if decoder is not None:
                prepare=lambda x:x.reshape(groups*views,9,*x.shape[1:])
                diffuse=prepare(tensor(nominal[:,0]))
                center=off.reshape(groups*views,9,2)[:,0]
                case_fields=rows.reshape(groups*views,9,-1)[:,0]
                tf32=torch.backends.cuda.matmul.allow_tf32
                try:
                    # Differencing a short stencil needs the continuous FP32
                    # matmul path, including the fitted light decoder. Keep
                    # the native renderer's TF32 policy outside this check.
                    torch.backends.cuda.matmul.allow_tf32=f['probe'].get('witness_tf32',tf32)
                    with torch.enable_grad():
                        witness=gradient_witness(f,model,moment,decoder,eta,case_fields,center,diffuse,f0,h,charge)
                    witness['matmul_allow_tf32']=torch.backends.cuda.matmul.allow_tf32
                finally:
                    torch.backends.cuda.matmul.allow_tf32=tf32
                witness.update(light=light,arm=name,reference_eligible=data['eligible'].tolist())
                native_ad.append(witness)
                pilot.gate.write(out/(f'{light}-{name}-gradient-witness.json'),witness)
                require(witness['components']['total']['passed'],
                        f'Native composed gradient FD differs ({light} {name})')
        for channel in records:
            target=fixed[channel].cpu().numpy().reshape(groups,views,9,3)[:,:,0]
            for k,use in enumerate(data['eligible']):
                if use.sum()<2:
                    continue
                cell=dict(light=light,group=k,views=int(use.sum()))
                for name in ('reference',*pilot.ARMS):
                    value=lambda x:captures[f'{light}-{name}-{x}-{channel}'].reshape(groups,views,9,3)[k,use]
                    base=value('base')
                    j1=(base[:,5:7]-base[:,7:9])/h
                    j2=(value('ahead')[:,0]-value('behind')[:,0])/(2*zd)*f['probe']['depth_coordinate_scale']
                    j=np.concatenate((j1.swapaxes(1,2),j2[...,None]),2)
                    jn=np.stack(((value('bright')[:,0]-value('dim')[:,0])/.04,
                                 (value('more')[:,0]-value('less')[:,0])/(2*wdelta)),-1)
                    cell[name]=profile(base[:,0],target[k,use],j,jn)
                    if channel=='total' and name in errors:
                        errors[name].extend((base[:,0]-target[k,use]).ravel().tolist())
                records[channel].append(cell)
    np.savez_compressed(out/'native-composite.npz',**captures)
    return dict(metrics={k:compare(v,f['probe']['gradient_floor']) for k,v in records.items()},
                by_light={light:{k:compare([x for x in v if x['light']==light],f['probe']['gradient_floor'])
                                  for k,v in records.items()} for light in ('L0','L1','L2')},
                records=records, gradient_witness=native_ad,
                held_rgb_rmse={k:float(np.sqrt(np.mean(np.square(v)))) for k,v in errors.items()})


def run(f,args,out,report,torch_,elapsed,progress):
    import yaml
    import nvdiffrast.torch.ops as ops
    from network import renderer,field
    from experiments.bell_nero_gate29_train import texture_witness

    require(torch_ is torch,'Detached native probe runtime')
    plugin=pilot.gate.check(Path(ops._get_plugin().__file__),f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'])
    cfg=yaml.safe_load(pilot.gate.check(pilot.gate.CODE_MOUNT/pilot.gate.CONFIG,
                                       f['mounted_official'][pilot.gate.CONFIG]).read_text())
    (out/'assets').symlink_to(pilot.gate.CODE_MOUNT/'assets',target_is_directory=True)
    import os
    os.chdir(out)
    inputs=assets(f,pilot.NATIVE_ASSETS)
    # Runtime probes are isolated from both freshly seeded training workers.
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    charge=Budget(f,elapsed)
    try:
        report['numeric_replay']=numeric_replay(inputs,f['probe'],f.get('implementation','reference'))
        progress()
        with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Optimizer update in native probe')):
            texture=texture_witness(network(cfg,renderer,field,'N',f,inputs).color_network,torch)
            timing,replay=benchmark(f,renderer,field,cfg,inputs,charge)
            report.update(timing=timing,replay=replay,plugin=pilot.gate.item(plugin),FG_texture_witness=texture)
            progress()
            report['composite']=panel_probe(f,renderer,field,cfg,inputs,charge,out)
    finally:
        report.update(native_calls=charge.calls,native_sample_slots=charge.slots)
        torch.set_default_tensor_type('torch.FloatTensor')
        progress()


def profile_run(f,args,out,report,torch_,elapsed,progress):
    """One profiler trace each for original NeRO and the original V2 tensor arm."""
    from contextlib import ExitStack
    import os
    import yaml
    import nvdiffrast.torch.ops as ops
    from network import renderer,field
    from scientific_variants import sphere_anchored_moments, sphere_native_learned_v2, sphere_v2_real

    plugin=pilot.gate.check(Path(ops._get_plugin().__file__),f['jit_cache']['nvdiffrast_plugin/nvdiffrast_plugin.so'])
    cfg=yaml.safe_load((pilot.gate.CODE_MOUNT/pilot.gate.CONFIG).read_text())
    (out/'assets').symlink_to(pilot.gate.CODE_MOUNT/'assets',target_is_directory=True)
    os.chdir(out)
    inputs=assets(f,pilot.NATIVE_ASSETS)
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    charge=Budget(f,elapsed)

    def scoped(fn,name):
        def wrapped(*args,**kwargs):
            with torch.autograd.profiler.record_function(name):
                return fn(*args,**kwargs)
        return wrapped

    def trace(name,profiler):
        def event(e):
            return dict(name=e.key,count=e.count,cpu_us=e.cpu_time_total,cuda_us=e.cuda_time_total,
                        self_cpu_us=e.self_cpu_time_total)
        profiler.export_chrome_trace(str(out/(name+'-trace.json')))
        pilot.gate.write(out/(name+'-operators.json'),[event(e) for e in profiler.key_averages()])

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Optimizer in profiling')))
            for obj, name, tag in (
                (sphere_anchored_moments.ScalarAnchor,'forward','v2.anchor'),
                (sphere_v2_real.NativeMoments,'physical','v2.physical'),
                (sphere_v2_real.NativeMoments,'rotate','v2.rotation'),
                (sphere_v2_real,'powers','v2.powers'),
                (sphere_native_learned_v2,'bandwidth','v2.bandwidth'),
            ):
                stack.enter_context(patch.object(obj,name,scoped(getattr(obj,name),tag)))
            timing,replay=benchmark(f,renderer,field,cfg,inputs,charge,names=('N','T-A'),trace=trace)
        report.update(timing=timing,replay=replay,plugin=pilot.gate.item(plugin))
    finally:
        report.update(native_calls=charge.calls,native_sample_slots=charge.slots)
        torch.set_default_tensor_type('torch.FloatTensor')
        progress()
