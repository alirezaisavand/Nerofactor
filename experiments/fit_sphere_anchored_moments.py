"""Single authorized V2 residual fit on authenticated V1 physical arrays."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
from time import monotonic
from unittest.mock import patch

import numpy as np
import scipy
import torch
from torch.nn import functional as F

from experiments import fit_sphere_moments as v1
from experiments import prepare_sphere_scalar_anchor as scalar
from infrastructure.signatures import require
from scientific_variants import sphere_anchored_moments as model
from scientific_variants import sphere_moment_teacher as teacher
from scientific_variants import sphere_moments as base

ROOT = v1.ROOT
FREEZE = ROOT/'docs/protocols/SPHERE_DUAL_MOMENT_FIT_V2.freeze.json'
ARCHIVE = Path('/home/isavand/paper/evidence/sphere-dual-moment-fit-v1-894ae812fc0f44ce9c76a67babf8db2')
LIMITS = dict(seed=6033,updates=30000,batch=64,warmup_updates=500,
              high_lr=.001,initial_lr=.0002,final_lr=.0001,threads=4,
              seconds=7200,grace=30,output_bytes=128*1024**2,teacher_directions=0,
              address_space_bytes=24*1024**3)
DEVELOPMENT_SEED = v1.LIMITS['seed']+1
RESERVE_SEED = 11031


def rate(update,work):
    if update<=work['warmup_updates']:
        t = (update-1)/(work['warmup_updates']-1)
        return (1-t)*work['initial_lr']+t*work['high_lr']
    t = (update-work['warmup_updates'])/(work['updates']-work['warmup_updates'])
    return work['final_lr']+.5*(1+math.cos(math.pi*t))*(work['high_lr']-work['final_lr'])


def reserved_cells(fitting,development):
    used = set(map(tuple,fitting)) | set(map(tuple,development))
    all_cells = np.indices(v1.CELL_SHAPE).reshape(4,-1).T
    spare = np.array([row for row in all_cells if tuple(row) not in used],dtype=np.int64)
    rng = np.random.default_rng(RESERVE_SEED)
    return spare[rng.permutation(len(spare))]


def reserve_identity(fitting,development):
    cells = reserved_cells(fitting,development).astype('<i8')
    return dict(count=len(cells),cells_sha256=hashlib.sha256(cells.tobytes()).hexdigest(),
                cell_order_seed=RESERVE_SEED,within_cell_seed=RESERVE_SEED+1)


def numeric(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def audit_inputs():
    manifest = json.loads((ROOT/'docs/results/anisotropic_geometry/dual-moment-fit-v1/artifact-manifest.json').read_text())
    require(str(ARCHIVE)==manifest['external_output'],'Detached V1 artifact root')
    for key in ('receipt.json','authorization.json','accuracy.json','training-targets.npz','held-evidence.npz'):
        identity = manifest['artifacts'][key]
        path = ARCHIVE/key
        require(path.stat().st_size==identity['bytes'] and v1.digest(path)==identity['sha256'], 'V1 capture identity differs')


def training_tape(anchor,items,axes):
    """Cache deterministic shifted physical inputs and spline values, before fitting."""
    combined = []
    for i in range(0,len(items[0]),256):
        chunk = tuple(x[i:i+256] for x in items)
        zero = chunk[0].new_zeros((len(chunk[0]),5))
        d = [zero.scatter(1,axis[i:i+256,None],v1.STEP) for axis in axes]
        shifts = (zero,d[0],-d[0],d[1],-d[1])
        rows = []
        for offset in shifts:
            n,v,q,u = teacher.physical_state(*chunk,offset)
            c,log_q,_,_ = model.coordinates(n,v,q,u)
            require(bool((c>0).all()),'Training stencil crosses outgoing horizon')
            rows.append((n,v,q,u,anchor(c.clamp(0.,1.),log_q)))
        combined.append(tuple(torch.stack(x,dim=1) for x in zip(*rows)))
    return tuple(torch.cat(x) for x in zip(*combined))


def loss(net,tape,p,k):
    feature,mass,log_odds = net.physical(*(x.flatten(0,1) for x in tape),return_log_ratio=True)
    y = torch.cat((feature,mass),1).reshape(len(p),5,146)
    center = y[:,0]
    j = torch.stack((y[:,1]-y[:,2],y[:,3]-y[:,4]),2)/(2*v1.STEP)
    physical_loss = v1.loss_value(center,j,p,k)
    # The capped-spin monomials improve raw coefficient conditioning. Give
    # the upper bands direct supervision as well as the pooled V1 objective.
    high = torch.as_tensor(np.tile(np.tile(base.ORDER[1]>=8,2),2))
    def rel(a,b,floor):
        return ((a-b).flatten(1).square().sum(1)/b.flatten(1).square().sum(1).clamp_min(floor**2)).mean()
    band_loss = rel(center[:,:144][:,high],p[:,:144][:,high],.1)
    band_loss = band_loss + .5*rel(j[:,:144][:,high],k[:,:144][:,high],.25)
    true_odds = p[:,145].clamp_min(1e-30).log()-(p[:,144]-p[:,145]).clamp_min(1e-30).log()
    ratio_loss = F.smooth_l1_loss(log_odds.reshape(len(p),5)[:,0],true_odds)
    return physical_loss+.25*band_loss+.02*ratio_loss


def energy_jac(x,j):
    moment = x[:,:144].reshape(-1,2,72,1)
    mass = x[:,144:,None,None]
    return moment*j[:,144:,None,:]+mass*j[:,:144,:].reshape(-1,2,72,j.shape[-1])


def report(p,j,t,k):
    stats = v1.errors(p,j,t,k)
    a,b = energy_jac(p,j),energy_jac(t,k)
    stats['unnormalized_normal'] = v1.describe(a[...,:2],b[...,:2],.05)
    stats['unnormalized_tensor'] = v1.describe(a[...,2:],b[...,2:],.05)
    stats['ratio_log_odds_abs'] = v1.summary((torch.logit((p[:,145]/p[:,144]).clamp(1e-30,1-1e-12))-
                                              torch.logit((t[:,145]/t[:,144]).clamp(1e-30,1-1e-12))).abs())
    return stats


@torch.no_grad()
def development(net,path,output):
    archive = numeric(path)
    held,cells = v1.cases(v1.LIMITS['held_states'],1,DEVELOPMENT_SEED)
    require(np.array_equal(archive['held_cells'],cells),'Detached development input order')
    stress = v1.stress_cases()
    keys = ('held','stress','independent_fine')
    pairs = tuple(torch.cat(x) for x in zip(held,stress))
    index = archive['independent_index']
    inventory = (held,stress,tuple(x[index] for x in pairs))
    results,arrays = {},{}
    for key,items in zip(keys,inventory):
        p,j = v1.automatic_jacobian(net,items)
        t,k,old,old_j = (torch.from_numpy(archive[f'{key}_{label}']) for label in
                         ('teacher','teacher_jac','learned','learned_jac'))
        stats = report(p,j,t,k)
        if key in ('held','stress'):
            # V1 did not save the displaced exact target. Use the same
            # linearized target for both saved V1 and current predictions.
            target = t+.006*k[:,:,0]-.004*k[:,:,1]
            stats['linearized_known_light'] = v1.light_descent(p,j,t,k,target)
            stats['linearized_known_light_v1'] = v1.light_descent(old,old_j,t,k,target)
        if key=='independent_fine':
            per_row = (j[:,:144,:2]-k[:,:144,:2]).flatten(1).norm(dim=1)/k[:,:144,:2].flatten(1).norm(dim=1).clamp_min(.25)
            stress_only = per_row[index>=len(held[0])]
            stats['historical_grazing_normal'] = stress_only[[5,6]].tolist()
            stats['exact_scalar_rows_feature_and_normal'] = {
                str(i):report(p[index==len(held[0])+i],j[index==len(held[0])+i],
                             t[index==len(held[0])+i],k[index==len(held[0])+i])
                for i in (0,8,9,11,14)}
        results[key] = stats
        for suffix,x in (('learned',p),('learned_jac',j)):
            arrays[f'{key}_{suffix}'] = x.numpy()
    results['precision_and_gauge'] = v1.precision_and_gauge(net,inventory[-1])
    results['teacher_convergence_v1'] = json.loads((ARCHIVE/'accuracy.json').read_text())['teacher_convergence']
    np.savez(output/'development-evidence.npz',**arrays)
    return results


def gates(panels,timing):
    ordinary,stress = panels['held'],panels['stress']
    convergence = panels['teacher_convergence_v1']
    precision = panels['precision_and_gauge']
    out = {k:ordinary[k]['p95']<=v1.THRESHOLDS[k] for k in v1.FLOORS}
    return dict(out,feature_max=ordinary['features']['maximum']<=.30,
        stress_feature_max=stress['features']['maximum']<=.40,
        stress_normal=stress['normal']['p95']<=.35,stress_tensor=stress['tensor']['p95']<=.35,
        historical_grazing=max(panels['independent_fine']['historical_grazing_normal'])<=.35,
        teacher_normal=convergence['normal']['p95']<=.12,teacher_tensor=convergence['tensor']['p95']<=.12,
        teacher_mass=convergence['mass']['p95']<=.01,teacher_step=convergence['step_normal']['p95']<=.04,
        gauge=precision['gauge']['maximum']<=1e-10,fp32_normal=precision['fp32_normal']['p95']<=.035,
        timing=timing['T_over_G']<=4.)


def execute(output,freeze):
    from experiments.sphere_moment_fixture import perf

    start = monotonic()
    torch.manual_seed(LIMITS['seed'])
    training = numeric(ARCHIVE/'training-targets.npz')
    held_cells = numeric(ARCHIVE/'held-evidence.npz')['held_cells']
    require(reserve_identity(training['cells'],held_cells)==freeze['final_reservation'],
            'Detached final reservation')
    anchor = model.ScalarAnchor(**numeric(scalar.ANCHOR_ROOT/'anchor.npz')).float()
    with torch.no_grad():
        tape = training_tape(anchor,tuple(torch.from_numpy(training[k]).float() for k in ('frame','view','ambient')),
                             torch.from_numpy(training['axes']))
        p,k = (torch.from_numpy(training[key]).float() for key in ('values','jacobian'))
    net = model.AnchoredMoments(anchor).float()
    net.map.requires_grad_(True)
    optimizer = torch.optim.Adam(net.map.parameters(),lr=LIMITS['initial_lr'])
    rng = torch.Generator().manual_seed(LIMITS['seed']+2)
    records = []
    for step in range(1,LIMITS['updates']+1):
        lr = rate(step,LIMITS)
        optimizer.param_groups[0]['lr'] = lr
        idx = torch.randint(len(p),(LIMITS['batch'],),generator=rng)
        objective = loss(net,tuple(x[idx] for x in tape),p[idx],k[idx])
        require(bool(torch.isfinite(objective)),'Nonfinite V2 fitting objective')
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        if step==1 or step%100==0:
            record = dict(update=step,loss=float(objective.detach()),lr=lr,seconds=monotonic()-start)
            with (output/'fit.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            records.append(record)
    net.map.requires_grad_(False)
    np.savez(output/'model.npz',**{k:v.detach().numpy() for k,v in net.map.state_dict().items()})
    results = development(deepcopy(net).double(),ARCHIVE/'held-evidence.npz',output)
    v1.write(output/'development.json',results)

    with patch.object(np,'math',math,create=True), patch.object(base,'Moments',
            lambda:model.AnchoredMoments(deepcopy(anchor))):
        timing = perf(sizes=(512,),fitted=net)['points'][512]
    checks = gates(results,timing)
    receipt = dict(status='completed',phase='development_only',development_gates=checks,
                   meets_development_thresholds=all(checks.values()),final_admission='unmeasured',
                   runtime_512=timing,anchors=freeze['anchor'],updates=LIMITS['updates'],teacher_directions=0,
                   training=records,seconds=monotonic()-start,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    require(sum(p.stat().st_size for p in output.iterdir())+2**20<=LIMITS['output_bytes'],'Output cap')
    receipt['artifacts'] = {p.name:v1.digest(p) for p in sorted(output.iterdir())}
    v1.write(output/'receipt.json',receipt)


def verify_authorization(path):
    freeze = json.loads(FREEZE.read_text())
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    status = subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=ROOT,text=True)
    require(not status,'Expected clean approved V2 checkout')
    binding = dict(approved=True,protocol=freeze['protocol'],commit=commit,freeze_sha256=v1.digest(FREEZE),
                   output=freeze['output'],limits=LIMITS)
    require(json.loads(path.read_text())==binding and freeze['limits']==LIMITS,'Exact one-shot V2 authorization required')
    require(all(v1.digest(ROOT/key)==value for key,value in freeze['source'].items()),'V2 source identity differs')
    require(all(v1.digest(Path(key))==value for key,value in freeze['external'].items()),'Pinned timing inputs differ')
    require(all(v1.digest(scalar.ANCHOR_ROOT/key)==value for key,value in freeze['anchor'].items()),
            'Scalar anchor identity differs')
    require(freeze['runtime']==dict(python=platform.python_version(),torch=torch.__version__,
        numpy=np.__version__,scipy=scipy.__version__), 'Numerical packages differ')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==LIMITS['threads'],
            'Expected isolated CPU affinity')
    audit_inputs()
    return freeze,binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorization',type=Path,required=True)
    args = parser.parse_args()
    freeze,binding = verify_authorization(args.authorization)
    output = Path(freeze['output'])
    output.mkdir(exist_ok=False)
    v1.write(output/'authorization.json',binding)
    (output/'freeze.json').write_bytes(FREEZE.read_bytes())
    torch.set_num_threads(LIMITS['threads'])
    torch.set_num_interop_threads(1)
    try:
        execute(output,freeze)
    except BaseException as exc:
        v1.write(output/'failure.json',dict(status='failed',error=repr(exc)))
        raise


if __name__=='__main__':
    main()
