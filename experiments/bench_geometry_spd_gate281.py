"""Single staged, direction-budgeted CPU fixture for support-aware moments."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import resource
import signal
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import geometry_appearance_gate27 as gate27
from experiments import bench_geometry_spd_gate28 as base
from infrastructure.signatures import require
from scientific_variants import geometry_spd_support_gate281 as sp
from scientific_variants import donut_tensor_d8 as tensor

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT/'docs/results/publication_gate28/preparation-v1'
LIMIT = 9_999_808  # Reserve at most 192 slots for the separate focused test.
OLD_DIRS = 768
STRESS_ADVANCE = .5
CONFIRMATION = (
    ((.07,.83), .55, 71.), ((.72,.92), 2.25, 153.),
    ((.065,.79), 87.4, 33.), ((.046,.88), 89.97, 106.),
    ((.045,.043), 90., 9.), ((.52,.25), 16., 215.),
)
H = base.H


def raw_state(rows, frame, v, offsets):
    return base.physical_state(rows, frame, v, offsets)


def pack(rule, state, budget):
    a,b=sp.moments(*state,rule,charge=budget.meter('moments'))
    return torch.cat((a,b),dim=-1)


def numerical_reference(rows,frame,v,order,budget):
    def sample(u):
        return base.independent_moments(*raw_state(rows,frame,v,u),order,budget)
    return base.centered(sample,rows.dtype,len(rows))


def actual_jacobians(rule, rows, frame, v, budget):
    origin=torch.zeros((len(rows),5),dtype=rows.dtype)
    def sample(x):
        return pack(rule,raw_state(rows,frame,v,x),budget)
    columns=[]
    for i in range(origin.shape[1]):
        impulse=torch.zeros_like(origin)
        impulse[:,i]=1
        signal_value,jvp=torch.autograd.functional.jvp(sample,origin,impulse)
        columns.append(jvp)
    jac=torch.stack(columns,-1)
    check=origin.requires_grad_()
    actual=sample(check)
    projection=torch.linspace(-.2,.3,actual.shape[1],dtype=check.dtype)
    reverse=torch.autograd.grad((actual*projection).sum(),check)[0]
    recomposed=(jac*projection[None,:,None]).sum(1)
    require(bool(torch.isfinite(jac).all() & torch.isfinite(reverse).all()),'Nonfinite SPD moment derivative')
    torch.testing.assert_close(reverse,recomposed,atol=1e-8,rtol=1e-7)
    return signal_value.detach().numpy(),jac.detach().numpy(),float((reverse-recomposed).abs().max())


def stats_relative(a,b,floor):
    a,b=[v.reshape(len(v),-1) for v in (a,b)]
    magnitude=np.linalg.norm(b,axis=-1)
    absolute=np.linalg.norm(a-b,axis=-1)
    result=absolute/np.maximum(magnitude,floor)
    return dict(relative=result.tolist(),absolute=absolute.tolist(),reference_norm=magnitude.tolist(),
                actual_norm=np.linalg.norm(a,axis=-1).tolist(),p95=float(np.quantile(result,.95)),
                worst=float(result.max()))


def scores(a,j,b,k):
    return dict(features=stats_relative(a[:,:144],b[:,:144],.1),
                mass=stats_relative(a[:,144:],b[:,144:],.05),
                normal_jac=stats_relative(j[:,:144,:2],k[:,:144,:2],.25),
                tensor_jac=stats_relative(j[:,:144,2:],k[:,:144,2:],.25),
                mass_jac=stats_relative(j[:,144:],k[:,144:],.03))


def gauge_checks(rule,rows,frame,v,budget,values):
    zeros=torch.zeros((len(rows),5),dtype=rows.dtype)
    q,basis,n,v=raw_state(rows,frame,v,zeros)
    angle=.37
    rotate=q.new_tensor([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    shifted=pack(rule,(rotate.T@q@rotate,basis@rotate,n,v),budget).numpy()
    return stats_relative(shifted[:,:144],values[:,:144],.1)


def seams(rule,budget):
    # Near-normal synthetic slices through both new endpoints and the old .04
    # transition. Preserve the corresponding continuous unnormalized weights.
    frame=torch.eye(3,dtype=torch.double).expand(3,-1,-1)
    q=torch.diag_embed(frame.new_tensor([.2**2,.7**2]).expand(3,-1))
    radius=frame.new_tensor([sp.BLEND_START,.04,sp.BLEND_END])
    az=frame.new_tensor(.37)
    theta=radius.asin()
    eps=1e-6

    def evaluate(t):
        v=torch.stack((t.sin()*az.cos(),t.sin()*az.sin(),t.cos()),-1)
        return pack(rule,(q,frame[:,:,:2],frame[:,:,2],v),budget)

    a,ja=torch.autograd.functional.jvp(evaluate,theta-eps,torch.ones_like(theta))
    b,jb=torch.autograd.functional.jvp(evaluate,theta+eps,torch.ones_like(theta))
    jump=b-a-eps*(ja+jb)
    return dict(radii=radius.tolist(),epsilon=eps,
                simple_two_sided_difference=(b-a).norm(dim=1).tolist(),
                derivative_difference=(jb-ja).norm(dim=1).tolist(),
                extrapolated_jump=stats_relative((a+jump)[:,:144].numpy(),a[:,:144].numpy(),.1))


def choose_stress(rows,frame,v,budget,out):
    ref=numerical_reference(rows,frame,v,64,budget)
    old=json.loads((PRIOR/'stress-replay.json').read_text())['records']
    old_summary=json.loads((PRIOR/'accuracy.json').read_text())
    baseline_p95=next(x['stress']['normal_jac']['p95'] for x in old_summary['results']
        if x['slots']==OLD_DIRS and x['rule']['measure']=='radius')
    report=[]
    qualifying=[]
    for i,rule in enumerate(sp.RULES):
        value,jac,ad=actual_jacobians(rule,rows,frame,v,budget)
        metric=scores(value,jac,*ref)
        chart=gauge_checks(rule,rows,frame,v,budget,value)
        seam=seams(rule,budget)
        upper=base.LIMITS
        passed=(metric['normal_jac']['p95']<=min(upper['stress_normal_jac_p95'],STRESS_ADVANCE*baseline_p95)
            and metric['tensor_jac']['p95']<=upper['stress_tensor_jac_p95']
            and metric['features']['worst']<=upper['stress_features_worst']
            and seam['extrapolated_jump']['worst']<=upper['worst_moment_jump'])
        if passed:
            qualifying.append(i)
        report.append(dict(rule=asdict(rule),directions_per_gauge=rule.slots,metrics=metric,chart=chart,
                           seams=seam,ad_reverse_recomposition_max=ad,advance=passed))
        gate27.write(out/f'stress-{rule.slots}.json',report[-1])
    gate27.write(out/'stress.json',dict(stress_ids=list(range(24,32)),radius768_p95=baseline_p95,
        reference_order=64,reference_step=H,archived_reference_convergence_and_baseline=old,
        results=report,eligible_rules=qualifying))
    return qualifying,ref


def known_light_for_rules(f,rows,frame,v,eligible,budget):
    independent=base.independent
    definitions=[json.loads(gate27.GATE26.read_text())['lights'][l] for l in ('L0','L1')]
    definitions.append(gate27.asymmetric(definitions[-1]))
    lights=[independent.Environment(light,lambda _,n:budget.add('light_setup',n)) for light in definitions]
    ids=[5,10,17,21,23,31]
    width=rows[ids,6:]
    frame,v=frame[ids],v[ids]
    f0=np.array([.19,.13,.07])
    zero=torch.zeros((len(ids),2),dtype=torch.double)
    probes=[zero]
    for k in range(2):
        d=zero.clone()
        d[:,k]=H
        probes.extend([d,-d])

    def evaluate(rule):
        values=[]
        for probe in probes:
            rotated=frame@base.c.local_frame(probe,torch.zeros_like(probe[:,0]))
            if rule is None:
                values.append(np.concatenate([independent.physical_specular(b[None],wo,w,f0,lights,48,
                    lambda _,n:budget.add('independent_radiance',n),bands=False)[0]
                    for b,wo,w in zip(rotated.numpy(),v.numpy(),width.numpy())]))
            else:
                def reduce(wi,w,fifth):
                    kernel=base.c.kernel_weight(w,fifth,torch.from_numpy(f0)).numpy()
                    budget.add('candidate_light',len(wi)*wi.shape[1]*len(lights))
                    a=np.stack([(l.exact(wi.numpy())*kernel).sum(1) for l in lights],1)
                    return torch.from_numpy(a)
                value=sp.integrate(torch.diag_embed(width.square()),rotated[:,:,:2],rotated[:,:,2],v,
                    rule,reduce,charge=budget.meter('candidate_light_directions'))
                values.append(value.numpy())
        return values[0],np.stack([(values[i]-values[i+1])/(2*H) for i in (1,3)],-1)
    ref,rj=evaluate(None)
    output={}
    for i in eligible:
        rgb,j=evaluate(sp.RULES[i])
        output[i]=dict(rows=ids,lights=list(f['lights']),rmse=np.sqrt(((rgb-ref)**2).mean((0,2))).tolist(),
            jacobian=[stats_relative(j[:,p],rj[:,p],1e-4) for p in range(len(lights))])
    return output


def nominal(f,rows,frame,v,eligible,stress_reference,budget,out):
    ref0=numerical_reference(rows[:24],frame[:24],v[:24],32,budget)
    truth,jacobian=(np.concatenate((a,b)) for a,b in zip(ref0,stress_reference))
    known=known_light_for_rules(f,rows,frame,v,eligible,budget)
    results=[]
    for i in eligible:
        rule=sp.RULES[i]
        a,j,ad=actual_jacobians(rule,rows,frame,v,budget)
        typical=scores(a[:24],j[:24],truth[:24],jacobian[:24])
        worst=scores(a[24:],j[24:],truth[24:],jacobian[24:])
        chart=gauge_checks(rule,rows,frame,v,budget,a)
        seam=seams(rule,budget)
        old_names=dict(features_p95=typical['features']['p95'],features_worst=typical['features']['worst'],
            normal_jac_p95=typical['normal_jac']['p95'],tensor_jac_p95=typical['tensor_jac']['p95'],
            mass_p95=typical['mass']['p95'],mass_jac_p95=typical['mass_jac']['p95'],
            chart_p95=chart['p95'],chart_worst=chart['worst'],illumination_rmse=max(known[i]['rmse']),
            illumination_jac_p95=max(x['p95'] for x in known[i]['jacobian']),
            stress_normal_jac_p95=worst['normal_jac']['p95'],
            stress_tensor_jac_p95=worst['tensor_jac']['p95'],stress_features_worst=worst['features']['worst'],
            worst_moment_jump=seam['extrapolated_jump']['worst'])
        require(set(old_names)==set(base.LIMITS)-{'cost_ratio_at_512'},'Incomplete preserved limits')
        failed=[k for k,x in old_names.items() if x>base.LIMITS[k]]
        report=dict(rule=asdict(rule),typical=typical,stress=worst,chart=chart,seam=seam,known_light=known[i],
                    ad_reverse_recomposition_max=ad,threshold_metrics=old_names,failed=failed)
        gate27.write(out/f'nominal-{rule.slots}.json',report)
        results.append((i,failed))
    return [i for i,failed in results if not failed]


def confirm(rule,budget,out):
    rows=torch.tensor([[.05,.41,.83,*base.independent.view(el,az),*w] for w,el,az in CONFIRMATION],
                      dtype=torch.double)
    frame,v=base.c.frame_and_view(rows,torch.zeros((len(rows),2),dtype=torch.double))
    ref=numerical_reference(rows,frame,v,64,budget)
    alt=numerical_reference(rows,frame,v,48,budget)
    a,j,ad=actual_jacobians(rule,rows,frame,v,budget)
    metrics=scores(a,j,*ref)
    convergence=scores(*alt,*ref)
    upper=base.LIMITS
    passed=(metrics['normal_jac']['p95']<=upper['stress_normal_jac_p95'] and
            metrics['tensor_jac']['p95']<=upper['stress_tensor_jac_p95'] and
            metrics['features']['worst']<=upper['stress_features_worst'] and convergence['normal_jac']['p95']<.05)
    gate27.write(out/'confirmation.json',dict(rule=asdict(rule),probes=CONFIRMATION,passed=passed,
                independent_48_vs_64=convergence,metrics=metrics,ad_reverse_recomposition_max=ad))
    return passed


def run(out,budget):
    f,rows,frame,v=base.observations()
    eligible,ref=choose_stress(rows[24:],frame[24:],v[24:],budget,out)
    if not eligible:
        return dict(decision='blocked_stress',nominal_runs=0,confirmation_runs=0,cpu_timings=0)
    complete=nominal(f,rows,frame,v,eligible,ref,budget,out)
    if not complete:
        return dict(decision='blocked_nominal',nominal_runs=len(eligible),confirmation_runs=0,cpu_timings=0)
    rule=sp.RULES[complete[0]]
    if not confirm(rule,budget,out):
        return dict(decision='blocked_confirmation',nominal_runs=len(eligible),confirmation_runs=1,cpu_timings=0)
    with patch.object(base.m,'appearance_class',sp.appearance_class),          patch.object(base,'differentiated_witness',lambda *_:None):
        timing=base.perf('SPD',rule,budget)
    gate27.write(out/'cpu-cost.json',timing)
    previous=json.loads((PRIOR/'G.json').read_text())['counts'][-1]['mean_total_seconds']
    ratio=timing['counts'][-1]['mean_total_seconds']/previous
    return dict(decision='native_witness_justified',selected_rule=asdict(rule),nominal_runs=len(eligible),
                confirmation_runs=1,cpu_timings=1,cpu_cost_ratio=ratio,
                cpu_cost_passed=ratio<=base.LIMITS['cost_ratio_at_512'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    args.output.mkdir()
    base.initialize()
    budget=base.Budget(LIMIT)
    result={}
    start=time.monotonic()
    def terminate(*_):
        raise TimeoutError('Gate 28.1 fixture wall ceiling')
    signal.signal(signal.SIGTERM,terminate)
    try:
        result=run(args.output,budget)
        result['status']='complete'
    except BaseException as exc:
        result=dict(status='partial',failure=str(exc))
        raise
    finally:
        prepared=['scientific_variants/geometry_spd_support_gate281.py','experiments/bench_geometry_spd_gate281.py',
                  'docs/protocols/GEOMETRY_SPD_SUPPORT_GATE281_V1.md']
        result.update(direction_slots=dict(budget.work),total_slots=sum(budget.work.values()),
            wall_seconds=time.monotonic()-start,cpu_threads=torch.get_num_threads(),peak_rss=resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss*1024,research_checkpoint_loads=0,optimizer_updates=0,
            compiled_runtime=dict(python=sys.version.split()[0],numpy=np.__version__,torch=torch.__version__),
            source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in prepared})
        gate27.write(args.output/'receipt.json',result)


if __name__=='__main__':
    main()
