"""One bounded offline fit of the Sphere dual-moment approximation."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from infrastructure.signatures import require
from scientific_variants import sphere_moment_teacher as teacher
from scientific_variants import sphere_moments as moment
from scientific_variants.geometry_appearance_gate27 import local_frame

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT/'docs/protocols/SPHERE_DUAL_MOMENT_FIT_V1.freeze.json'
STEP = .001
THRESHOLDS = dict(features=.08, normal=.20, tensor=.20, mass=.02, mass_jac=.12,
                  stress=.35)
FLOORS = dict(features=.1, normal=.25, tensor=.25, mass=.05, mass_jac=.03)
CELL_SHAPE = np.array([8, 8, 8, 4])
LIMITS = dict(seed=6033, training_states=8192, held_states=512, stress_states=16,
              convergence_states=32, training_order=32, held_order=48, fine_order=64,
              updates=3000, batch=64, threads=4, seconds=10800, grace=30,
              direction_slots=280_000_000, output_bytes=128*1024**2)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cases(count, reserve, seed):
    """Disjoint checkerboard cells in intrinsic coordinates with in-cell jitter."""
    rng = np.random.default_rng(seed)
    cells = np.indices(CELL_SHAPE).reshape(4, -1).T
    ids = cells[(cells.sum(1) % 2) == reserve]
    selected = ids[np.tile(rng.permutation(len(ids)), (count+len(ids)-1)//len(ids))[:count]]
    c, low, gap, phi = ((selected+rng.random((count, 4))) / CELL_SHAPE).T
    cosine = .004 + .996*c**2
    lo = np.log(.041)+low*np.log(.98/.041)
    hi = lo + gap*(np.log(.99)-lo)
    frame = Rotation.random(count, random_state=rng).as_matrix()
    angles = phi*np.pi/2
    sine = np.sqrt(1-cosine**2)
    outgoing = np.stack((sine*np.cos(angles), sine*np.sin(angles), cosine), 1)
    view = np.einsum('bij,bj->bi',frame,outgoing)
    tape = tuple(torch.from_numpy(x) for x in (frame, view, np.exp(np.stack((lo,hi),1))))
    warp = torch.from_numpy(rng.uniform(-.35, .35, size=count))
    return (*tape[:2],teacher.ambient_from_widths(tape[0],tape[2],warp)), selected


def stress_cases():
    """Keep Gate 28's axis, chart and grazing states plus exact isotropy controls."""
    widths = torch.tensor([[.041,.041],[.041,.99],[.12,.65],[.20,.70],[.499,.501],
                           [.041,.99],[.98,.99],[.099,.10],[.5,.5],[.5,.5],
                           [.04+.001,.95],[.97,.97],[.06,.65],[.08,.80],
                           [.12,.12],[.04+.001,.80]],dtype=torch.float64)
    elevation = widths.new_tensor([90,89.99,87.76,87.65,89,.7,1.5,35,90,12,5,1,45,85,1.2,89.999])
    angle = torch.deg2rad(14 + 17*torch.arange(len(widths),dtype=widths.dtype))
    patch = local_frame(widths.new_tensor([[.22,-.14]]).expand(len(widths),2), torch.zeros_like(angle))
    el = torch.deg2rad(elevation)
    local = torch.stack((el.cos()*angle.cos(),el.cos()*angle.sin(),el.sin()),dim=1)
    frame = patch @ local_frame(torch.zeros_like(widths),torch.full_like(angle,.43))
    view = (patch@local[...,None]).squeeze(-1)
    return frame,view,teacher.ambient_from_widths(frame,widths,torch.full_like(angle,.33))


def stencils(items, axes, h, fn, *, transport=False):
    """Paired centered derivatives at fixed world view, with explicit horizon admission."""
    frames,view,ambient = items
    offsets = frames.new_zeros((len(frames),5))
    values = fn(*teacher.physical_state(*items, offsets,transport=transport))
    deriv = []
    for axis in axes:
        delta = offsets.clone()
        delta.scatter_(1,axis[:, None],h)
        plus = teacher.physical_state(*items,delta,transport=transport)
        minus = teacher.physical_state(*items,-delta,transport=transport)
        require(bool(all(((state[0]*view).sum(1)>0).all() for state in (plus,minus))),
                'Centered derivative crosses outgoing horizon')
        deriv.append((fn(*plus)-fn(*minus))/(2*h))
    return values,torch.stack(deriv,dim=-1)


def query(items, axes, h, fn, *, transport=False, chunk=8):
    parts = [stencils(tuple(x[i:i+chunk] for x in items),axes[:, i:i+chunk],h,fn,transport=transport)
             for i in range(0,len(items[0]),chunk)]
    return tuple(torch.cat(z) for z in zip(*parts))


def angular_product(x):
    feature = x[:, :144].reshape(len(x),2,72)
    mass = x[:, 144:]
    return feature * mass[..., None]


def loss_value(p, j, t, k):
    # Fixed norm floors from Gate 28. Optimize the conditional blocks,
    # reflectance masses and unnormalized harmonic integrals jointly.
    def normalized(a,b,floor):
        a,b = a.flatten(1),b.flatten(1)
        return ((a-b).square().sum(1)/b.square().sum(1).clamp_min(floor**2)).mean()

    value = normalized(p[:, :144],t[:, :144],.1)+normalized(p[:,144:],t[:,144:],.05)
    value = value + normalized(angular_product(p),angular_product(t),.05)
    angular = normalized(j[:, :144],k[:, :144],.25)
    masses = normalized(j[:,144:],k[:,144:],.03)
    def product_jac(x, dx):
        mass = x[:,144:,None,None]
        angle = x[:,:144].reshape(-1,2,72,1)
        angular_jac = dx[:,:144].reshape(-1,2,72,dx.shape[-1])
        return mass*angular_jac + angle*dx[:,144:,None,:]
    energy = normalized(product_jac(p,j),product_jac(t,k),.05)
    return value + .5*(angular+masses+energy)


def predict(net, n, v, q, tangent):
    return torch.cat(net.physical(n,v,q,tangent), dim=1)


def describe(a,b,floor):
    diff = torch.linalg.vector_norm((a-b).flatten(1),dim=1)
    scale = torch.linalg.vector_norm(b.flatten(1),dim=1).clamp_min(floor)
    return summary(diff/scale)


def summary(values):
    require(bool(torch.isfinite(values).all()),'Nonfinite error statistic')
    return dict(median=float(values.median()),p95=float(torch.quantile(values,.95)),
                maximum=float(values.max()),count=len(values))


def errors(p,j,t,k):
    args = dict(features=(p[:,:144],t[:,:144]),normal=(j[:,:144,:2],k[:,:144,:2]),
                tensor=(j[:,:144,2:],k[:,:144,2:]),mass=(p[:,144:],t[:,144:]),
                mass_jac=(j[:,144:],k[:,144:]))
    out = {key:describe(*pair,FLOORS[key]) for key,pair in args.items()}
    out['unnormalized'] = describe(angular_product(p),angular_product(t),.05)
    return out


def light_descent(p,j,t,k,target):
    """Known band-limited RGB and normal-descent sign at perturbed observations."""
    gen = torch.Generator().manual_seed(3881)
    light = torch.randn(72,3,dtype=t.dtype,generator=gen)
    light = light/light.norm(dim=0)*.25
    f0 = t.new_tensor([.04,.30,.82])
    fresnel = torch.stack((f0,1-f0))

    def decode(y):
        return ((y[:,144:,None] + angular_product(y)@light)*fresnel).sum(1)

    pred, ref, rgb = map(decode,(p,t,target))
    def gradient(x,dx,residual):
        dmass = dx[:,144:]
        dm = dx[:,:144].reshape(len(x),2,72,dx.shape[-1])
        h = x[:,:144].reshape(len(x),2,72)
        kernel = (1+h@light)[...,None]*dmass[:,:,None]+x[:,144:,None,None]*(dm.transpose(-1,-2)@light).transpose(-1,-2)
        jac = (kernel*fresnel[...,None]).sum(1)
        return (jac*residual[...,None]).sum(1)

    gp,gt = gradient(p,j[:,:,:2],pred-rgb),gradient(t,k[:,:,:2],ref-rgb)
    norm = gt.norm(dim=1)
    ok = norm>1e-7
    return dict(rgb_rmse=float((pred-ref).square().mean().sqrt()),
                normal_gradient_relative=describe(gp,gt,1e-7),
                wrong_or_flat=int((((gp*gt).sum(1)<=0)&ok).sum()),
                defined=int(ok.sum()),undefined=int((~ok).sum()))


def automatic_jacobian(net, items, *, transport=False):
    """Forward AD through the actual learned physical path at the held centers."""
    def fn(offset):
        return predict(net,*teacher.physical_state(*items,offset,transport=transport))
    base = items[0].new_zeros((len(items[0]),5))
    cols = []
    for index in range(2 if transport else 5):
        u = torch.zeros_like(base)
        u[:,index] = 1.
        y, tangent = torch.func.jvp(fn, (base,), (u,))
        cols.append(tangent)
    return y,torch.stack(cols,dim=-1)


def precision_and_gauge(net,items):
    p,j = automatic_jacobian(net,items)
    single,single_jac = automatic_jacobian(deepcopy(net).float(),tuple(x.float() for x in items))
    n,v,q,u = teacher.physical_state(*items,items[0].new_zeros((len(items[0]),5)))
    a = p.new_tensor(.913)
    rotate = torch.stack((a.cos(),-a.sin(),a.sin(),a.cos())).reshape(2,2)
    changed = predict(net,n,v,rotate.T@q@rotate,u@rotate)
    return dict(fp32_features=describe(single.double(),p,.1),
                fp32_normal=describe(single_jac.double()[:,:144,:2],j[:,:144,:2],.25),
                gauge=describe(changed,p,.1))


def evaluate(net, held, stress, charge):
    def integrate(order, independent=False):
        return lambda *v:teacher.integrate(*v,order,charge,independent=independent)

    panels = {}
    panels_array = {}
    combined = tuple(torch.cat((x,y)) for x,y in zip(held,stress))
    for name,items in (('held',held),('stress',stress)):
        frames = items[0]
        axes = torch.arange(5).expand(len(frames),5).T
        teacher_fn = integrate(LIMITS['held_order'])
        t,k = query(items,axes,STEP,teacher_fn)
        p,j = automatic_jacobian(net,items)
        transported = query(items,axes[:2],STEP,teacher_fn,transport=True)[1]
        transported_pred = automatic_jacobian(net,items,transport=True)[1]
        off = frames.new_zeros((len(frames),5))
        off[:,0],off[:,1] = .006,-.004
        target = torch.cat([teacher_fn(*teacher.physical_state(
            *(x[i:i+8] for x in items),off[i:i+8])) for i in range(0,len(frames),8)])
        report = errors(p,j,t,k)
        report['transported_normal'] = describe(transported_pred[:,:144],transported[:,:144],.25)
        report['known_light'] = light_descent(p,j,t,k,target)
        normal_error = (j[:,:144,:2]-k[:,:144,:2]).flatten(1).norm(dim=1) / k[:,:144,:2].flatten(1).norm(dim=1).clamp_min(.25)
        report['small_mass_counts'] = (t[:,144:]<teacher.MASS_FLOOR).sum(0).tolist()
        if name == 'stress':
            report['per_case_normal'] = normal_error.tolist()
        panels[name] = report
        panels_array[name] = (p,j,t,k)
        panels_array[name+'_cosine'] = (items[0][:,:,2]*items[1]).sum(1)

    # Reserve all stress rows and evenly spread held rows. Use finer independent
    # geometry and a separate step check, both decided without model outcomes.
    index = torch.cat((torch.linspace(0,len(held[0])-1,LIMITS['convergence_states']-len(stress[0])).long(),
                       len(held[0])+torch.arange(len(stress[0]))))
    audit = tuple(x[index] for x in combined)
    axes = torch.arange(5).expand(len(index),5).T
    fine_fn = integrate(LIMITS['fine_order'],independent=True)
    fine,fine_jac = query(audit,axes,STEP/2,fine_fn)
    _,fine_full_step = query(audit,axes,STEP,fine_fn)
    coarse,coarse_jac = (torch.cat((panels_array['held'][i],panels_array['stress'][i]))[index] for i in (2,3))
    convergence = errors(coarse,coarse_jac,fine,fine_jac)
    convergence['step_normal'] = describe(fine_full_step[:,:144,:2],fine_jac[:,:144,:2],.25)
    p,j = automatic_jacobian(net,audit)
    fine_errors = errors(p,j,fine,fine_jac)
    grazing = ((j[:,:144,:2]-fine_jac[:,:144,:2]).flatten(1).norm(dim=1) /
               fine_jac[:,:144,:2].flatten(1).norm(dim=1).clamp_min(.25))
    historical = grazing[-len(stress[0]):][[5,6]]
    # Separately publish candidate errors and teacher resolution error.
    panels['independent_fine'] = fine_errors
    panels['independent_fine']['historical_grazing_normal'] = historical.tolist()
    panels['teacher_convergence'] = convergence
    panels['precision_and_gauge'] = precision_and_gauge(net,audit)
    panels_array['independent_index'] = index
    panels_array['independent_fine'] = (p,j,fine,fine_jac)
    return panels,panels_array


def fit(output, work, expected_directions):
    start = monotonic()
    torch.manual_seed(work['seed'])
    directions = 0

    def charge(count):
        nonlocal directions
        require(directions+count <= work['direction_slots'],'Teacher direction cap')
        directions += count

    def phase(name):
        progress = dict(phase=name,directions=directions,seconds=monotonic()-start)
        write(output/'progress.json',progress)
        print(json.dumps(progress),flush=True)

    phase('teacher')
    training,cells = cases(work['training_states'], 0, work['seed'])
    held,held_cells = cases(work['held_states'], 1, work['seed']+1)
    require(not set(map(tuple,cells)) & set(map(tuple,held_cells)), 'Overlapping sampling cells')
    row = torch.arange(work['training_states'])
    axes = torch.stack((row%2, 2+(row//2)%3))
    with torch.no_grad():
        def targets(*args):
            return teacher.integrate(*args,work['training_order'],charge)
        p,j = query(training,axes,STEP,targets)
        np.savez(output/'training-targets.npz', frame=training[0],view=training[1],ambient=training[2],
                 cells=cells,axes=axes,values=p,jacobian=j)

    phase('fit')
    model = moment.Moments().float()
    model.map.requires_grad_(True)
    optimizer = torch.optim.Adam(model.map.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(work['seed']+2)
    x = tuple(a.float() for a in training)
    losses = []
    for step in range(work['updates']):
        indices = torch.randint(len(row),(work['batch'],),generator=generator)
        # Training differences share physical coordinates and steps with the
        # teacher. Held scoring differentiates the model with forward AD.
        pred,jac = stencils(tuple(a[indices] for a in x),axes[:,indices],STEP,
                            lambda *args:predict(model,*args))
        loss = loss_value(pred,jac,p[indices].float(),j[indices].float())
        require(bool(torch.isfinite(loss)),'Nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step%100==0 or step+1==work['updates']:
            value = dict(updates=step+1,loss=float(loss.detach()))
            with (output/'fit.jsonl').open('a') as stream:
                stream.write(json.dumps(value)+'\n')
            losses.append(value)
    model.map.requires_grad_(False)
    np.savez(output/'model.npz',**{k:v.detach().numpy() for k,v in model.map.state_dict().items()})

    phase('held')
    stress = stress_cases()
    require(len(stress[0])==work['stress_states'],'Detached stress inventory')
    with torch.no_grad():
        panels,arrays = evaluate(model.double(),held,stress,charge)
        capture = dict(held_cells=held_cells)
        for key,value in arrays.items():
            if isinstance(value,tuple):
                capture.update({key+'_'+suffix:x.detach().numpy()
                                for suffix,x in zip(('learned','learned_jac','teacher','teacher_jac'),value)})
            else:
                capture[key] = value.detach().numpy()
        np.savez(output/'held-evidence.npz',**capture)
    write(output/'accuracy.json',panels)
    require(directions==expected_directions,'Teacher inventory count differs from the freeze')

    phase('runtime')
    from experiments.sphere_moment_fixture import perf
    from unittest.mock import patch
    import math
    with patch.object(np,'math',math,create=True):
        timing = perf(sizes=(512,),fitted=model.float())['points'][512]
    metrics = panels['held']
    stress_metrics = panels['stress']
    convergence = panels['teacher_convergence']
    precision = panels['precision_and_gauge']
    gates = {key:metrics[key]['p95']<=THRESHOLDS[key] for key in FLOORS}
    gates.update(feature_max=metrics['features']['maximum']<=.30,
                 stress_feature_max=stress_metrics['features']['maximum']<=.40,
                 stress_normal=stress_metrics['normal']['p95']<=THRESHOLDS['stress'],
                 stress_tensor=stress_metrics['tensor']['p95']<=THRESHOLDS['stress'],
                 historical_grazing=max(panels['independent_fine']['historical_grazing_normal'])<=THRESHOLDS['stress'],
                 teacher_normal=convergence['normal']['p95']<=.12,
                 teacher_tensor=convergence['tensor']['p95']<=.12,
                 teacher_mass=convergence['mass']['p95']<=.01,
                 teacher_step=convergence['step_normal']['p95']<=.04,
                 gauge=precision['gauge']['maximum']<=1e-10,
                 fp32_normal=precision['fp32_normal']['p95']<=.035,
                 timing=timing['T_over_G']<=4.)
    result = dict(status='completed',directions=directions,updates=work['updates'],gates=gates,
                  approximation_supported=all(gates.values()),accuracy=panels,training=losses,
                  runtime_512=timing,seconds=monotonic()-start,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    require(sum(x.stat().st_size for x in output.iterdir())+1024**2 <= work['output_bytes'],'Output cap')
    result['artifacts'] = {x.name:digest(x) for x in sorted(output.iterdir())}
    write(output/'receipt.json',result)
    print(json.dumps(dict(completed=True,checks=gates,directions=directions)),flush=True)


def write(path, data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')


def verify_authorization(path):
    import scipy
    freeze = json.loads(FREEZE.read_text())
    expected = json.loads(path.read_text())
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    status = subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=ROOT,text=True)
    require(not status,'Fitting requires a clean approved source')
    binding = dict(approved=True, protocol=freeze['protocol'],commit=commit,
                   freeze_sha256=digest(FREEZE),output=freeze['output'],limits=LIMITS)
    require(expected==binding and freeze['limits']==LIMITS,'Exact one-shot fitting authorization required')
    require(all(digest(ROOT/key)==value for key,value in freeze['source'].items()),'Fitting source differs')
    require(all(digest(Path(key))==value for key,value in freeze['external'].items()),
            'Pinned numerical comparison inputs differ')
    require(freeze['runtime']==dict(python=platform.python_version(),torch=torch.__version__,
                                   numpy=np.__version__,scipy=scipy.__version__),
            'Numerical packages differ')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
            len(os.sched_getaffinity(0))==LIMITS['threads'],'Expected isolated four-CPU worker')
    return freeze,binding


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--authorization',type=Path,required=True)
    args = cli.parse_args()
    freeze,binding = verify_authorization(args.authorization)
    output = Path(freeze['output'])
    output.mkdir(exist_ok=False)
    write(output/'authorization.json',binding)
    (output/'freeze.json').write_bytes(FREEZE.read_bytes())
    torch.set_num_threads(LIMITS['threads'])
    torch.set_num_interop_threads(1)
    try:
        fit(output,LIMITS,freeze['expected_directions'])
    except BaseException as exc:
        write(output/'failure.json',dict(status='failed',error=repr(exc)))
        raise


if __name__=='__main__':
    main()
