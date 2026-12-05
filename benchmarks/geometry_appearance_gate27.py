"""Frozen local acquisition, reference admission and budgets for Gate 27."""
from collections import Counter
from hashlib import sha256
import itertools
import json
from pathlib import Path
import time

import numpy as np

from benchmarks import geometry_appearance_gate26 as physical
from experiments.geometry_appearance_gate26 import derivative, discrepancy, stencil
from infrastructure.signatures import require

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT/'docs/protocols/GEOMETRY_APPEARANCE_GATE27_V1.freeze.json'
GATE26 = ROOT/'docs/protocols/GEOMETRY_APPEARANCE_GATE26_V1.json'
OUTPUT = 'geometry-appearance-gate27-v1-7e8e2af8a2994f3a9a3388e9667802be'


def digest(path):
    with open(path,'rb') as stream:
        h=sha256()
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False,sort_keys=True)
        stream.write('\n')


def asymmetric(l1):
    """Reuse all directions and powers. Pair gains sum to three exactly."""
    gains=(1.25,.875,.875)
    pairs=zip(l1['lobes'],itertools.chain.from_iterable((g,g) for g in gains))
    return dict(ambient=l1['ambient'],lobes=[dict(r,RGB=[x*g for x in r['RGB']]) for r,g in pairs])


def plan(digest_expected):
    require(digest(FREEZE)==digest_expected,'Wrong Gate 27 freeze')
    f=json.loads(FREEZE.read_text())
    require(f['protocol']=='geometry-appearance-gate27-v1','Wrong Gate 27 protocol')
    for name,expected in f['sources'].items():
        require(digest(ROOT/name)==expected,'Frozen source changed: '+name)
    return f


def authorization(f,commit,sha):
    return dict(approved=True,commit=commit,freeze_sha256=sha,output=f['output'],protocol=f['protocol'],
                histories=f['histories'],updates_per_history=f['updates'],batch=f['batch'],
                workload=f['limits'],runtime=f['runtime'],retries=0,historical_checkpoint_loads=0,
                geometry_optimizer_updates=0)


def inventory(f):
    p=f['cases']
    def build(patch_ids,widths,angles,cameras):
        return np.array([(*p['patches_rad'][idx],np.deg2rad(angle),*physical.view(*angle_view),*width)
                for idx,width,angle,angle_view in itertools.product(patch_ids,widths,angles,cameras)])

    fit=build(range(len(p['patches_rad'])),p['fit_widths'],p['fit_orientations_deg'],
              list(itertools.product(p['fit_elevations_deg'],p['fit_azimuths_deg'])))
    modes={}
    for name,new_w,new_a,new_v in (('view',False,False,True),('orientation',False,True,False),
                                  ('width',True,False,False),('all',True,True,True)):
        modes[name]=build(p['held_patches'],p['held_widths'] if new_w else [p['fit_widths'][i] for i in (0,2,4)],
                          p['held_orientations_deg'] if new_a else p['sampled_fit_orientations_deg'],
                          p['held_views_deg'] if new_v else p['sampled_fit_views_deg'])
    sweep=build([0],[p['held_widths'][-1]],[p['held_orientations_deg'][0]],
                [(35,k) for k in range(0,360,15)])
    grid=build([0],p['held_widths'],[p['held_orientations_deg'][0]],p['landscape_views_deg'])
    check=lambda a: {tuple(np.round(x,14)) for x in a}
    require(not any(check(fit)&check(a) for a in (*modes.values(),sweep,grid)),'Held row enters the fit')
    require(all(len(check(x))==len(x) for x in (fit,*modes.values(),sweep,grid)),'Duplicate within a cohort')
    return fit,modes,sweep,grid


def reference_geometry(row,offsets):
    patch=physical.transported(row[None,:2],0.)[0]
    return patch@physical.transported(offsets,row[2]),patch@row[3:6]


class CounterBudget:
    def __init__(self,limits,deadline):
        self.limits=limits
        self.deadline=deadline
        self.work=Counter()

    def charge(self,key,count):
        require(time.monotonic()<self.deadline and 0<=count and self.work[key]+count<=self.limits[key],
                f'Gate 27 work or time ceiling ({key})')
        self.work[key]+=int(count)


def reference_at(row,offsets,lights,f,order,budget):
    frame,wo=reference_geometry(row,offsets)
    color=np.array(f['color'])
    f0=.04*(1-f['metallic'])+f['metallic']*color
    spec,energy,_=physical.physical_specular(frame,wo,row[6:],f0,lights,order,
        lambda _,n:budget.charge('reference_directions',n),bands=False)
    diffuse=physical.diffuse_light(frame,lights,max(12,order//2),
        lambda _,n:budget.charge('reference_directions',n))*color*(1-f['metallic'])
    return np.stack((diffuse,spec,diffuse+spec),axis=2),energy


def converged(row,offsets,lights,f,budget,refinements,key):
    tol=f['convergence']
    h=f['difference_step']
    orders=f['reference_orders']
    previous=reference_at(row,offsets,lights,f,orders[0],budget)
    attempts=[]
    for j,order in enumerate(orders[1:]):
        result=reference_at(row,offsets,lights,f,order,budget)
        radiance=max(discrepancy(b,a,*tol['radiance']) for a,b in zip(previous,result))
        quad=step=0.
        if len(offsets)==9:
            quad=max(discrepancy(derivative(b,h,True),derivative(a,h,True),*tol['quadrature_jacobian'])
                     for a,b in zip(previous,result))
            step=max(discrepancy(derivative(a,h,True),derivative(a,h,False),*tol['step_jacobian'])
                     for a in result)
        passed=max(radiance,quad,step)<=1.
        attempts.append(dict(order=order,passed=passed,radiance=radiance,quadrature_jacobian=quad,step_jacobian=step))
        if passed or j==1 or refinements[key]>=f['refinements'][key]:
            return result,attempts,None if passed else previous
        refinements[key]+=1
        previous=result


def choose_order(f,fit,lights,budget,refinements,log):
    orders=f['quadrature']['orders']
    errors={order:[] for order in orders}
    jacobians={order:[] for order in orders}
    h=f['difference_step']
    for idx in f['quadrature']['calibration_fit_ids']:
        row=fit[idx]
        offsets=stencil(f['centers_rad'][-1],h)
        (ref,_),checks,coarse=converged(row,offsets,lights,f,budget,refinements,'calibration')
        log(dict(phase='order_selection',id=idx,checks=checks,coarse=coarse,reference=ref))
        if not checks[-1]['passed']:
            continue
        frame,wo=reference_geometry(row,offsets)
        f0=.04*(1-f['metallic'])+f['metallic']*np.array(f['color'])
        jref=derivative(ref[:,:,2],h,True)
        for order in orders:
            rgb,_,_=physical.physical_specular(frame,wo,row[6:],f0,lights,order,
                lambda _,n:budget.charge('reference_directions',n),bands=False)
            errors[order].append(((rgb[0]-ref[0,:,1])**2).mean(-1))
            jacobians[order].append(np.linalg.norm(derivative(rgb+ref[:,:,0],h,True)-jref,axis=(-2,-1))/
                                    np.maximum(1e-4,np.linalg.norm(jref,axis=(-2,-1))))
    scores={}
    for order in orders:
        count=len(errors[order])
        if count<f['quadrature']['minimum_eligible']:
            scores[order]=dict(passed=False,eligible=count)
            continue
        rmse=np.sqrt(np.mean(errors[order],axis=0))
        p95=np.quantile(jacobians[order],.95,axis=0)
        scores[order]=dict(eligible=count,specular_RMSE=rmse.tolist(),jacobian_p95=p95.tolist(),
                           passed=bool(np.all(rmse<=f['quadrature']['max_specular_RMSE']) and
                                       np.all(p95<=f['quadrature']['max_relative_jacobian_p95'])))
    chosen=next((order for order in orders if scores[order]['passed']),None)
    return chosen,scores
