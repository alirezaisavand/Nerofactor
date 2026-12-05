"""One frozen CPU-only analytic appearance and local normal-gradient benchmark."""
import argparse
from collections import Counter
from hashlib import sha256
import itertools
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import geometry_appearance_gate26 as model
from benchmarks.bell_reference_e11 import environment, kernel
from infrastructure.signatures import require

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'docs/protocols/GEOMETRY_APPEARANCE_GATE26_V1.json'
LUT = ROOT/'scientific_sources/geometry_g/assets/bsdf_256_256.bin'


def item(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class Limit(RuntimeError):
    pass


class Work:
    def __init__(self, slots, seconds):
        self.start = time.monotonic()
        self.slots = slots
        self.seconds = seconds
        self.count = Counter()

    def charge(self, key, slots):
        if time.monotonic()-self.start >= self.seconds:
            raise Limit('Cooperative wall limit reached')
        if sum(self.count.values())+slots > self.slots:
            raise Limit('Directional sample ceiling reached')
        self.count[key] += int(slots)


def stopped(sig, frame):
    raise Limit(f'Watchdog signal {sig}')


def stencil(center, h):
    axes = np.eye(2)*h
    return np.concatenate((np.array([center]), center+axes, center-axes, center+axes/2, center-axes/2))


def derivative(values, h, small):
    return np.moveaxis((values[5:7]-values[7:9])/h if small else (values[1:3]-values[3:5])/(2*h),0,-1)


def discrepancy(fine, coarse, absolute, relative):
    return float(np.max(abs(fine-coarse)/(absolute+relative*np.maximum(abs(fine),abs(coarse)))))


def evaluate(frame, outgoing, m, args, work, counters, kind):
    plan, lights, table = args
    steps = plan['orders']
    h = plan['difference_step_radians']
    tolerance = plan['convergence']
    refs = [model.METHODS.index(k) for k in ('C','D','E_iso','E','band_reference','reference')]

    def compare(fine, coarse):
        # Test the physical reference separately from the angular moment routes.
        # All are required for common numerical eligibility.
        rt = [discrepancy(fine[:,i],coarse[:,i],*tolerance['radiance']) for i in refs]
        if kind == 'gradient':
            jt = [discrepancy(derivative(fine[:,i],h,True),derivative(coarse[:,i],h,True),
                              *tolerance['quadrature_jacobian']) for i in refs]
            fd = [discrepancy(derivative(fine[:,i],h,True),derivative(fine[:,i],h,False),
                              *tolerance['step_jacobian']) for i in refs]
        else:
            jt = fd = [0.]*len(refs)
        rules = dict(zip((model.METHODS[i] for i in refs),
                         [dict(radiance=a,quadrature_jacobian=b,step_jacobian=c) for a,b,c in zip(rt,jt,fd)]))
        return rules, max(rt+jt+fd)<=1.

    history = []
    cache = {}
    for order in steps[:2]:
        value,small,radial = model.appearance(frame,outgoing,m['widths'],np.array(plan['color']),plan['metallic'],
                                              lights,table,order,work.charge,**cache)
        cache = dict(small=small,radial=radial)
        if order == steps[0]:
            coarse = value
    gates,passed = compare(value,coarse)
    history.append(dict(coarse=steps[0],fine=steps[1],normalized_differences=gates,passed=passed))
    if not passed and counters[kind]<plan['refinements'][kind]:
        counters[kind]+=1
        refined,_,_ = model.appearance(frame,outgoing,m['widths'],np.array(plan['color']),plan['metallic'],
                                        lights,table,steps[2],work.charge,**cache)
        coarse = value
        gates,passed = compare(refined,coarse)
        history.append(dict(coarse=steps[1],fine=steps[2],normalized_differences=gates,passed=passed))
        value = refined
    evidence = dict(passed=passed,tried=history,
                    refinement_limit_reached=not passed and counters[kind]>=plan['refinements'][kind])
    if not passed:
        evidence['last_coarse_value'] = coarse.tolist()
    return value,evidence


def midpoint(frame, outgoing, m, plan, order, charge):
    """Independent incident-space Cartesian Kurt kernel on the accepted midpoint grid."""
    color = np.array(plan['color'])
    major, minor = m['widths']
    mu = (np.arange(order)+.5)/order
    phi = 2*np.pi*mu
    one = np.sqrt(1-mu*mu)
    local = np.stack(np.broadcast_arrays(np.cos(phi)[:,None]*one,np.sin(phi)[:,None]*one,mu),-1)
    n = torch.from_numpy(frame[:,2].copy())[None]
    wo = torch.from_numpy(outgoing)[None]
    params = {k:torch.tensor(v,dtype=torch.float64) for k,v in dict(
        a=[[minor]],b=[[np.sqrt(major**2-minor**2)]],u=[frame[:,0].tolist()],
        color=[color.tolist()],metallic=[[plan['metallic']]]).items()}
    result = np.zeros((len(plan['lights']),2,3))
    for start in range(0,order,16):
        slots = local[start:start+16].reshape(-1,3)
        charge('incident_crosscheck',len(slots)*len(plan['lights']))
        wi = torch.from_numpy(slots@frame.T)[None]
        diffuse,specular = kernel(wi,wo,n,params)
        weight = (wi*n[:,None]).sum(-1).clamp(min=0)[0]*(2*np.pi/order**2)
        for j,light in enumerate(plan['lights'].values()):
            illumination = environment(wi[0],light)*weight[:,None]
            result[j,0] += (diffuse[0]*illumination).sum(0).numpy()
            result[j,1] += (specular[0]*illumination).sum(0).numpy()
    return np.concatenate((result,result.sum(axis=1,keepdims=True)),axis=1)


def run(plan, out, work):
    counters = Counter()
    lighting = [model.Environment(light,work.charge) for light in plan['lights'].values()]
    table = np.fromfile(LUT,dtype='<f4').reshape(256,256,2).astype(float)
    args = plan,lighting,table
    h = plan['difference_step_radians']
    materials = {x['name']:x for x in plan['materials']}
    phases = {}
    with (out/'cases.jsonl').open('x',buffering=1) as stream:
        def save(row):
            stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')

        start = time.monotonic()
        seen = {}
        stencils = itertools.product(plan['view_elevations_deg'],plan['view_azimuths_deg'],
                                     enumerate(plan['gradient_centers_radians']),materials)
        for el,az,(centered,center),material in stencils:
            m=materials[material]
            offsets=stencil(center,h)
            frame=model.transported(offsets,np.deg2rad(m['orientation_deg']))
            value,check=evaluate(frame,model.view(el,az),m,args,work,counters,'gradient')
            row=dict(phase='gradient',material=material,elevation=el,azimuth=az,center=centered,
                     convergence=check,value=value.tolist())
            save(row)
            key=material,el,az,centered
            if list(key) in plan['incident_anchors']:
                seen[key]=value
        phases['gradient_seconds']=time.monotonic()-start

        start = time.monotonic()
        for (name,el,az,center),values in seen.items():
            m=materials[name]
            offsets=stencil(plan['gradient_centers_radians'][center],h)
            indices=[0,5,6,7,8]
            frame=model.transported(offsets[indices],np.deg2rad(m['orientation_deg']))
            coarse,fine=[np.stack([midpoint(F,model.view(el,az),m,plan,n,work.charge) for F in frame])
                         for n in plan['incident_orders']]
            slope=values[indices,-1]
            def jac(a):
                return (a[1:3]-a[3:5])/h
            tol=plan['convergence']
            summary={
                'incident_coarse_fine_radiance':discrepancy(fine,coarse,*tol['radiance']),
                'incident_slope_radiance':discrepancy(fine,slope,*tol['radiance']),
                'incident_coarse_fine_jacobian':discrepancy(jac(fine),jac(coarse),*tol['quadrature_jacobian']),
                'incident_slope_jacobian':discrepancy(jac(fine),jac(slope),*tol['quadrature_jacobian'])}
            save(dict(phase='incident_check',material=name,elevation=el,azimuth=az,center=center,
                      normalized_differences=summary,slope=slope.tolist(),incident_coarse=coarse.tolist(),
                      incident_fine=fine.tolist()))
        phases['incident_check_seconds']=time.monotonic()-start

        start = time.monotonic()
        name,el=plan['angular_sweep']['material_and_elevation']
        m=materials[name]
        frame=model.transported([[0.,0.]],np.deg2rad(m['orientation_deg']))
        for az in plan['angular_sweep']['azimuths_deg']:
            value,check=evaluate(frame,model.view(el,az),m,args,work,counters,'single')
            save(dict(phase='azimuth',material=name,elevation=el,azimuth=az,convergence=check,value=value[0].tolist()))
        phases['azimuth_seconds']=time.monotonic()-start

        start = time.monotonic()
        cells=list(itertools.product(plan['landscape']['axis_radians'],repeat=2))
        for name,(el,az) in itertools.product(plan['landscape']['materials'],plan['landscape']['views_deg']):
            m=materials[name]
            for offset in cells:
                frame=model.transported([offset],np.deg2rad(m['orientation_deg']))
                value,check=evaluate(frame,model.view(el,az),m,args,work,counters,'single')
                save(dict(phase='landscape',material=name,elevation=el,azimuth=az,offset=offset,
                          convergence=check,value=value[0].tolist()))
        phases['landscape_seconds']=time.monotonic()-start
    return phases,dict(counters)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--plan-sha256',required=True)
    opts=parser.parse_args()
    worktree=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    require(worktree==opts.commit and not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT),
            'Run only clean, hash-bound committed sources')
    require(item(PLAN)==opts.plan_sha256,'Foreign protocol hash')
    plan=json.loads(PLAN.read_text())
    require(all(item(ROOT/name)==sha for name,sha in plan['sources'].items()),'Frozen evaluator source has changed')
    require(plan['threads']==1 and plan['slots']<=200_000_000 and plan['outer_seconds']<=3600,
            'Budget exceeds the authorized ceiling')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM,stopped)
    work=Work(plan['slots'],plan['cooperative_seconds'])
    out=Path(plan['output'])
    out.mkdir()
    (out/'plan.json').write_bytes(PLAN.read_bytes())
    receipt=dict(status='incomplete',commit=opts.commit,plan_sha256=opts.plan_sha256,
                 python=sys.version,numpy=np.__version__,torch=torch.__version__,threads=1,optimizer_updates=0,
                 checkpoint_loads=0,gpu_queries=0)
    try:
        with threadpool_limits(1):
            phases,refinement=run(plan,out,work)
        receipt.update(status='complete',phase_seconds=phases,refinements=refinement)
    except BaseException as exc:
        receipt.update(status='partial',reason=str(exc))
        raise
    finally:
        receipt.update(slots_by_route=dict(work.count),total_slots=sum(work.count.values()),
                       wall_seconds=time.monotonic()-work.start,
                       case_sha256=item(out/'cases.jsonl') if (out/'cases.jsonl').is_file() else None)
        (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
