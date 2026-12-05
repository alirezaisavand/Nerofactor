"""Bounded synthetic CPU witnesses for physical geometry appearance, no fitting."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.special import sph_harm
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import geometry_appearance_gate26 as independent
from benchmarks import geometry_appearance_gate27 as gate27
from infrastructure.signatures import require
from scientific_variants import donut_tensor_d8 as spd
from scientific_variants import geometry_appearance_gate27 as c
from scientific_variants import geometry_spd_appearance_gate28 as m
from scientific_variants.geometry_tensor_ide_v1 import appearance_class as gate24_class

RULES = (m.Rule(6,4), m.Rule(8,6), m.Rule(10,8), m.Rule(12,10), m.Rule(16,12),
         m.Rule(8,8,'cdf'), m.Rule(12,10,'cdf'))
# All thresholds are declared before fixture execution. Relative error uses
# a feature/derivative norm floor; the grazing stress panel is gated separately.
LIMITS = dict(features_p95=.08, features_worst=.30, normal_jac_p95=.20,
    tensor_jac_p95=.20, mass_p95=.02, mass_jac_p95=.12, chart_p95=.035,
    chart_worst=.15, illumination_rmse=.00015, illumination_jac_p95=.12,
    stress_normal_jac_p95=.35, stress_tensor_jac_p95=.35, stress_features_worst=.40,
    worst_moment_jump=.035, cost_ratio_at_512=4.)
CAPS = dict(accuracy=5900000, cost=4100000)
FACTOR_WIDTH_COORDINATES = .15
H = .001


class Budget:
    def __init__(self, limit):
        self.limit=limit
        self.work=Counter()

    def add(self, name, count):
        require(sum(self.work.values())+count<=self.limit, 'Gate 28 direction ceiling')
        self.work[name]+=count

    def meter(self,name):
        return lambda count:self.add(name,count)


def initialize():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU-only fixture')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(6033)


def ambient_logits(frame, widths):
    # Invert Ambient's bounded eigenvalue map on the synthetic plate only.
    y=(widths.square()-spd.MID)/spd.SPAN
    y0=(m.INITIAL_WIDTH**2-spd.MID)/spd.SPAN
    logits=y/(1-y.square()).sqrt()-y0/math.sqrt(1-y0*y0)
    s=(frame[:,:,:2]*logits[:,None])@frame[:,:,:2].transpose(-2,-1)
    return s[:,(0,1,2,0,0,1),(0,1,2,1,2,2)]


def observations():
    freeze=json.loads(gate27.FREEZE.read_text())
    _, held, _, _=gate27.inventory(freeze)
    aliases=[np.asarray(a)[[0,7,14,21,29,35]] for a in held.values()]
    cases=torch.from_numpy(np.concatenate(aliases))
    frame,v=c.frame_and_view(cases,torch.zeros((len(cases),2),dtype=torch.double))
    rows=[]
    # Width extremes, polar incidence and both sides of the numerical
    # azimuth-gauge threshold. Perturb the normal relative to a fixed world v.
    for i,(width,elevation) in enumerate(zip(
        ((.041,.041),(.041,.99),(.12,.65),(.20,.7),(.499,.501),(.04+.001,.99),(.98,.99),(.099,.10)),
        (90.,89.99,87.76,87.65,89.0,.7,1.5,35.))):
        ex=torch.tensor([[.22,-.14,.43,*independent.view(elevation,14+17*i),*width]],dtype=torch.double)
        af,av=c.frame_and_view(ex,torch.zeros((1,2),dtype=torch.double))
        rows.append((ex,af,av))
    rows=[torch.cat((a,*[r[k] for r in rows])) for k,a in enumerate((cases,frame,v))]
    return freeze,*rows


def physical_state(rows, frame, v, offsets):
    plane=c.local_frame(offsets[:,:2],torch.zeros_like(offsets[:,0]))
    n=(frame@plane)[:,:,2]
    # For the normal columns orientation comes from the actual projected
    # ambient field, including non-tangent components and not a rigid transport.
    raw=ambient_logits(frame,rows[:,6:])
    cross=frame[:,:,2:3]@frame[:,:,0:1].transpose(-1,-2)
    warp=.33*(cross+cross.transpose(-1,-2))
    raw=raw+warp[:,(0,1,2,0,0,1),(0,1,2,1,2,2)]
    e=torch.tensor([[1,1,1,0,0,0],[1,-1,0,.3,0,0],[0,0,0,1,.4,-.2]],dtype=rows.dtype)
    raw=raw+FACTOR_WIDTH_COORDINATES*(offsets[:,2:] @ e)
    basis=spd.frame(n)
    return spd.ambient_q(raw,basis,initial_width=m.INITIAL_WIDTH),basis,n,v


def independent_moments(q,basis,n,v,order,budget):
    """Eigenbasis only in the reference; independent kernel and SciPy SH."""
    eig,u=np.linalg.eigh(q.detach().numpy())
    world=np.concatenate((basis.numpy()@u,n.numpy()[...,None]),axis=-1)
    width=np.sqrt(eig)
    view=np.einsum('bi,bij->bj',v.numpy(),world)
    budget.add('independent_moments',len(q)*4*order*order)
    wi,w,oh=independent.slope_rule(view,width,order)
    ring=wi@world.transpose(0,2,1)
    az=np.arctan2(ring[...,1],ring[...,0])
    incl=np.arccos(ring[...,2].clip(-1,1))
    order_ml=c.coefficients()[0]
    y=sph_harm(order_ml[0],order_ml[1],az[...,None],incl[...,None])
    weight=np.stack((w,w*(1-oh.clip(0,1))**5),1)
    mass=weight.sum(-1)
    h=(weight@np.concatenate((y.real,y.imag),-1))/np.maximum(mass[...,None],1e-14)
    return np.concatenate((h.reshape(len(q),144),mass),-1)


def features(*args,rule,budget,gauge='view'):
    a,b=m.moments(*args,rule,gauge=gauge,charge=budget.meter('candidate_moments'))
    return torch.cat((a,b),-1)


def centered(fn,dtype,count):
    zero=torch.zeros((count,5),dtype=dtype)
    values=[]
    for i in range(zero.shape[1]):
        delta=zero.clone()
        delta[:,i]=H
        values.append((fn(delta)-fn(-delta))/(2*H))
    return np.asarray(fn(zero)),np.stack(values,-1)


def err(a,b,*,minimum):
    z=(a-b).reshape(len(a),-1)
    ref=b.reshape(len(b),-1)
    result=np.linalg.norm(z,axis=-1)/np.maximum(np.linalg.norm(ref,axis=-1),minimum)
    return dict(median=float(np.median(result)), p95=float(np.quantile(result,.95)),max=float(result.max()))


def feature_errors(a,j,b,k,sel):
    a,j,b,k=[x[sel] for x in (a,j,b,k)]
    return dict(features=err(a[:,:144],b[:,:144],minimum=.1),
        normal_jac=err(j[:,:144,:2],k[:,:144,:2],minimum=.25),
        tensor_jac=err(j[:,:144,2:],k[:,:144,2:],minimum=.25),
        mass=err(a[:,144:],b[:,144:],minimum=.05),
        mass_jac=err(j[:,144:],k[:,144:],minimum=.03))


def lighting_panel(f, rows, frame, v, budget):
    definitions=[json.loads(gate27.GATE26.read_text())['lights'][l] for l in ('L0','L1')]
    definitions.append(gate27.asymmetric(definitions[-1]))
    lights=[independent.Environment(light,lambda _,n:budget.add('light_setup',n)) for light in definitions]
    ids=[5,10,17,21,23,31]
    width=rows[ids,6:]
    normal_frame=frame[ids]
    world_view=v[ids]
    f0=np.array([.19,.13,.07])
    offsets=torch.zeros((len(ids),2),dtype=torch.double)
    probes=[offsets]
    for k in range(2):
        shift=offsets.clone();shift[:,k]=H
        probes.extend([shift,-shift])

    def compare(rule):
        values=[]
        for probe in probes:
            rotated=normal_frame@c.local_frame(probe,torch.zeros_like(probe[:,0]))
            if rule is None:
                values.append(np.concatenate([independent.physical_specular(b[None],wo,w,f0,lights,48,
                    lambda _,n:budget.add('independent_radiance',n),bands=False)[0]
                    for b,wo,w in zip(rotated.numpy(),world_view.numpy(),width.numpy())]))
                continue
            tangent=rotated[:,:,:2]
            q=torch.diag_embed(width.square())
            budget.add('candidate_radiance_directions',len(ids)*rule.slots)
            wi,w,fifth=m.slope_rule(q,tangent,rotated[:,:,2],world_view,
                tuple(q.new_tensor(a) for a in m.quadrature(rule)),rule.measure)
            kernel=c.kernel_weight(w,fifth,torch.from_numpy(f0))
            budget.add('candidate_radiance_light',len(ids)*rule.slots*len(lights))
            values.append(np.stack([(light.exact(wi.numpy())*kernel.numpy()).sum(1) for light in lights],1))
        return values[0],np.stack([(values[i]-values[i+1])/(2*H) for i in (1,3)],-1)
    truth,refjac=compare(None)
    output=[]
    for rule in RULES:
        rgb,j=compare(rule)
        output.append(dict(illuminations=list(f['lights']),rows=ids,rmse=np.sqrt(((rgb-truth)**2).mean((0,2))).tolist(),
            jac_p95=[err(j[:,i],refjac[:,i],minimum=1e-4)['p95'] for i in range(len(lights))]))
    return output


def accuracy(budget):
    f,rows,frame,v=observations()
    n=len(rows)
    centered_state=lambda u:physical_state(rows,frame,v,u)
    zero=torch.zeros((n,5),dtype=torch.double)
    reference=lambda u:independent_moments(*centered_state(u),32,budget)
    truth,refjac=centered(reference,rows.dtype,n)
    low=independent_moments(*centered_state(zero),24,budget)
    q,axis,normal,outgoing=centered_state(zero)
    # Arm C is measured on its original transported known-width inventory.
    budget.add('accepted_C',24*1024)
    wi,b,fifth=c.slope_samples(frame[:24],v[:24],rows[:24,6:],16)
    arm_c=c.physical_features(wi,b,fifth).detach().numpy()
    accepted_args=(torch.diag_embed(rows[:24,6:].square()),frame[:24,:,:2],frame[:24,:,2],v[:24])
    accepted_physical=independent_moments(*accepted_args,32,budget)[:,:144]
    c_score=err(arm_c,accepted_physical,minimum=.1)
    angle=.37
    rotate=axis.new_tensor([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    c_args=(rotate.T@q@rotate,axis@rotate,normal,outgoing)
    # Analyze just the near-normal gauge switch with both gauges at identical
    # points, conditional on positive facing and holding physical Q fixed.
    two=tuple(x[[26,27]] for x in (q,axis,normal,outgoing))
    radiance=lighting_panel(f,rows,frame,v,budget)
    record=[]
    for rule,known in zip(RULES,radiance):
        fn=lambda u:features(*centered_state(u),rule=rule,budget=budget).numpy()
        pred,jac=centered(fn,rows.dtype,n)
        chart=features(*c_args,rule=rule,budget=budget).numpy()
        chart_gap=err(chart[:,:144],pred[:,:144],minimum=.1)
        # Force view-aligned form for the just-above switch row and compare
        # to its chart branch at exactly the same geometry.
        alternate=features(*two,rule=rule,budget=budget,gauge='chart').numpy()
        configured=features(*two,rule=rule,budget=budget).numpy()
        switch=err(configured[:,:144],alternate[:,:144],minimum=.1)
        nominal=feature_errors(pred,jac,truth,refjac,slice(0,24))
        stress=feature_errors(pred,jac,truth,refjac,slice(24,None))
        compact=features(*accepted_args,rule=rule,budget=budget).numpy()[:,:144]
        scores=dict(features_p95=nominal['features']['p95'], features_worst=nominal['features']['max'],
            normal_jac_p95=nominal['normal_jac']['p95'],tensor_jac_p95=nominal['tensor_jac']['p95'],
            mass_p95=nominal['mass']['p95'],mass_jac_p95=nominal['mass_jac']['p95'],
            chart_p95=chart_gap['p95'], chart_worst=chart_gap['max'],
            illumination_rmse=max(known['rmse']),illumination_jac_p95=max(known['jac_p95']),
            stress_normal_jac_p95=stress['normal_jac']['p95'],
            stress_tensor_jac_p95=stress['tensor_jac']['p95'],stress_features_worst=stress['features']['max'],
            worst_moment_jump=switch['max'])
        record.append(dict(rule=asdict(rule),slots=rule.slots,nominal=nominal,stress=stress,
            chart=chart_gap, gauge_switch=switch,known_light=known,
            gate27_C=err(compact,arm_c,minimum=.1),scores=scores,
            failed=[k for k,v in scores.items() if v>LIMITS[k]]))
    return dict(rule_thresholds=LIMITS, results=record, gate27_C_vs_independent=c_score,
        reference_24_vs_32=err(low,truth,minimum=.1),reference_points=n,
        note='Centered finite differences of the live projected ambient field with constant world view.')


def stress_replay(budget):
    """Separate radial/gauge errors from independent reference step and order effects."""
    _,rows,frame,v=observations()
    rows,frame,v=(x[24:] for x in (rows,frame,v))

    def normal_jac(fn,h):
        zero=torch.zeros((len(rows),5),dtype=rows.dtype)
        jac=[]
        for j in range(2):
            u=zero.clone()
            u[:,j]=h
            jac.append((fn(*physical_state(rows,frame,v,u))-fn(*physical_state(rows,frame,v,-u)))/(2*h))
        return np.stack(jac,-1)

    def reference(order,h):
        return normal_jac(lambda *a:independent_moments(*a,order,budget),h)

    def candidate(rule,h,gauge):
        return normal_jac(lambda *a:features(*a,rule=rule,budget=budget,gauge=gauge).numpy(),h)

    ref=reference(64,H/2)
    coarse=reference(48,H/2)
    full_step=reference(64,H)
    a=candidate(RULES[4],H/2,'view')
    a_h=candidate(RULES[4],H,'view')
    fixed=candidate(RULES[4],H/2,'chart')
    records=[]
    for j,row in enumerate(rows):
        def relative(x,y):
            return float(np.linalg.norm(x[j,:144]-y[j,:144])/
                         max(.25,np.linalg.norm(y[j,:144])))
        records.append(dict(case=24+j,widths=row[6:].tolist(),
            outgoing_cosine=float((frame[j,:,2]*v[j]).sum()),
            reference_order_difference=relative(coarse,ref),
            reference_step_difference=relative(full_step,ref),
            radial768_view=relative(a,ref),radial768_fixed_chart=relative(fixed,ref),
            radial768_step_difference=relative(a_h,a)))
    return dict(records=records, order_pair=[48,64], steps=[H,H/2])


def fixture_parent():
    """Pinned CPU appearance with actual MLP layout and stand-in CPU FG access."""
    from scientific_sources.geometry_g.utils import ref_utils
    from unittest.mock import patch

    class Embedding:
        def __init__(self,f):
            self.f=2**torch.arange(f,dtype=torch.float32)

        def __call__(self,x):
            u=x[...,None]*self.f
            return torch.cat((x,u.sin().flatten(1),u.cos().flatten(1)),-1)

    def get_embedder(f,_):
        return Embedding(f),3+6*f

    def texture(lut,uv,**kw):
        # CPU equivalent of a clamped bilinear sample at normalized UV.
        return F.grid_sample(lut.permute(0,3,1,2),uv*2-1,padding_mode='border',
                             align_corners=False).permute(0,2,3,1)

    def display(x):
        s=x.clamp_min(1e-8)
        return torch.where(x<=.0031308,x*12.92,1.055*s.pow(1/2.4)-.055)

    path=c.NATIVE/'network/field.py'
    lut=c.NATIVE/'assets/bsdf_256_256.bin'
    scoped=dict(torch=torch,nn=nn,F=F,np=np,get_embedder=get_embedder,linear_to_srgb=display,
                dr=SimpleNamespace(texture=texture),generate_ide_fn=ref_utils.generate_ide_fn)
    native=c.source_definitions(path,{'AppShadingNetwork','make_predictor','IdentityActivation','ExpActivation'},scoped)
    class Fixture(native.AppShadingNetwork):
        def __init__(self,cfg):
            fromfile=np.fromfile
            def load_lut(path,*a,**kw):
                require(path=='assets/bsdf_256_256.bin','Unexpected fixture asset')
                return fromfile(lut,*a,**kw)
            with patch.object(torch.Tensor,'cuda',lambda x:x),patch.object(np,'fromfile',load_lut):
                super().__init__(cfg)
    return Fixture


def differentiated_witness(rule,budget):
    _,rows,frame,v=observations()
    rows,frame,v=(x[[4,24,26,29,31]] for x in (rows,frame,v))
    offset=torch.zeros((len(v),5),dtype=rows.dtype,requires_grad=True)
    def project(x):
        a=features(*physical_state(rows,frame,v,x),rule=rule,budget=budget)
        w=torch.linspace(-.1,.2,a.shape[1],dtype=a.dtype)
        return (a*w).sum(-1)
    y=project(offset)
    actual=torch.autograd.grad(y.sum(),offset)[0].detach().numpy()
    _,fd=centered(lambda x:project(x).detach().numpy(),rows.dtype,len(v))
    require(np.isfinite(actual).all(),'Nonfinite physical or normal gradient')
    return dict(relative=err(actual,fd,minimum=.05),max_absolute=float(abs(actual-fd).max()))


def perf(arm,rule,budget):
    base=fixture_parent()
    factory=(base if arm=='G' else gate24_class(base) if arm=='Gate24' else
             m.appearance_class(base,rule,charge=budget.meter('performance_moments')))
    rng=torch.get_rng_state()
    baseline=base({})
    reference_rng=torch.get_rng_state()
    torch.set_rng_state(rng)
    net=factory({})
    require(torch.equal(reference_rng,torch.get_rng_state()) and
            all(torch.equal(val,net.state_dict()[key]) for key,val in baseline.state_dict().items()),
            'Appearance initialization changed common tensors or RNG')
    del baseline
    inventory=[]
    q_gradient=None
    for n in (64,256,512):
        gen=torch.Generator().manual_seed(6033)
        normal=F.normalize(torch.randn(n,3,generator=gen)+torch.tensor([0,0,2.]),dim=-1)
        v=F.normalize(normal+.8*torch.randn(n,3,generator=gen),dim=-1)
        p=torch.randn(n,3,generator=gen)*.1
        feature=torch.randn(n,256,generator=gen)*.1
        vals=[]
        for _ in range(2):
            net.zero_grad()
            normal=normal.detach().requires_grad_()
            feature=feature.detach().requires_grad_()
            t=time.monotonic()
            out=net(p,normal,v,feature,None,True)
            forward=time.monotonic()-t
            require(torch.isfinite(out[0]).all(),'Appearance fixture output nonfinite')
            t=time.monotonic()
            out[0].square().mean().backward()
            back=time.monotonic()-t
            vals.append(dict(forward_seconds=forward,backward_seconds=back))
            require(torch.isfinite(normal.grad).all() and torch.isfinite(feature.grad).all(),'Nonfinite appearance gradient')
        if arm == 'SPD':
            q_gradient=float(net.spd_weight.grad.norm())
            require(q_gradient>0 and net.roughness_predictor_x[0].weight_g.grad is None and
                    net.roughness_predictor_y[0].weight_g.grad is None,'Unexpected tensor or legacy roughness gradient')
        inventory.append(dict(points=n,runs=vals,mean_total_seconds=float(np.mean(
            [x['forward_seconds']+x['backward_seconds'] for x in vals])),
            peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    return dict(arm=arm,rule=None if rule is None else asdict(rule),counts=inventory,
        parameter_count=sum(p.numel() for p in net.parameters()),rng_preserved=True,
        common_state_bytes_preserved=True,head_gradient=q_gradient,
        derivative_witness=differentiated_witness(rule,budget) if arm=='SPD' else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('accuracy','stress-replay','G','Gate24','SPD'))
    p.add_argument('output',type=Path)
    p.add_argument('--rule',type=int,choices=range(len(RULES)))
    p.add_argument('--cap',type=int)
    opts=p.parse_args()
    maximum=CAPS['accuracy' if opts.phase in ('accuracy','stress-replay') else 'cost']
    cap=maximum if opts.cap is None else opts.cap
    require(0<=cap<=maximum and not opts.output.exists(),'Invalid fixture cap or evidence path')
    initialize()
    start=time.monotonic()
    budget=Budget(cap)
    try:
        if opts.phase in ('accuracy','stress-replay'):
            data=(accuracy if opts.phase=='accuracy' else stress_replay)(budget)
        else:
            data=perf(opts.phase,None if opts.rule is None else RULES[opts.rule],budget)
        data['status']='complete'
    except BaseException as exc:
        data=dict(status='failed',error=str(exc))
        raise
    finally:
        data.update(slots=dict(budget.work),total_slots=sum(budget.work.values()),seconds=time.monotonic()-start,
                    memory_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    runtime={'threads':torch.get_num_threads(),'python':sys.version.split()[0],
                             'numpy':np.__version__,'torch':torch.__version__})
        gate27.write(opts.output,data)


if __name__=='__main__':
    main()
