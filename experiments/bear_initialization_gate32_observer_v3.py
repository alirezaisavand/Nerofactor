"""Read native weighted loss tensors without changing Gate 32 optimization."""
from itertools import combinations
import json
import math
import resource
import time
from types import FunctionType

import numpy as np

from benchmarks.bell_nero_gate29 import item, write
from experiments import bear_initialization_gate32_train as v2
from infrastructure.signatures import require

NATIVE = dict(rgb='loss_rgb',eikonal='loss_eikonal',curvature='loss_curv',
              opacity='loss_opacity',inner='loss_sdf_small',outer='loss_sdf_large')
RAW = dict(rgb='loss_rgb',eikonal='gradient_error',curvature='loss_curv',opacity='loss_opacity')
TERM_ORDER = ('rgb','eikonal','curvature','opacity','foreground','background','inner','outer')
PAIRED_PROBE = ('m01-s3',749)
LEDGER = 'stability-activation.jsonl'


def finite(value):
    x=float(value)
    return x if math.isfinite(x) else None


def stability_row(torch, outputs, log_info, weight, step):
    """Use the current native forward's points and values, with the exact two reductions."""
    row=dict(step=step,weight=weight)
    with torch.no_grad():
        radius=torch.norm(outputs['sdf_pts'].detach(),dim=-1)
        sdf=outputs['sdf_vals'].detach()
        for name,use,violation in (
            ('inner',radius<.1,sdf-(radius-.1)),
            ('outer',radius>1.05,(radius-1.05)-sdf),
        ):
            hinge=torch.clamp(violation[use],min=0.)
            key=NATIVE[name]
            weighted=log_info[key].detach().mean()
            if hinge.numel():
                mean=hinge.mean()
                positive=(hinge>0).sum()
                above=(hinge>1e-5).sum()
                threshold=(mean>1e-5).sum() if name=='inner' else above
                raw=(mean if name=='inner' else hinge.sum())/(threshold+1e-3)
                counts=torch.stack((positive,above,threshold,(~torch.isfinite(hinge)).sum())).cpu().tolist()
                values=torch.stack((mean,hinge.max(),raw,weighted)).cpu().tolist()
            else:
                counts=[0,0,0,0]
                values=[0.,0.,0.,float(weighted)]
            row[name]=dict(candidates=hinge.numel(),positive=counts[0],above_threshold=counts[1],
                           normalization_count=counts[2],nonfinite=counts[3],mean_hinge=finite(values[0]),
                           maximum_hinge=finite(values[1]),raw_loss=finite(values[2]),weighted_loss=finite(values[3]))
    return row


def native_terms(torch, outputs, log_info, mask, weights, stability):
    raw={name:outputs[key].mean().detach() for name,key in RAW.items()}
    raw.update(inner=stability['inner']['raw_loss'],outer=stability['outer']['raw_loss'])
    fg=torch.nn.functional.l1_loss(mask,mask*outputs['fg_acc'],reduction='mean')
    bg=((1-mask)*outputs['fg_acc']).mean()
    raw.update(foreground=fg.detach(),background=bg.detach())
    weighted={n:log_info[key].mean() for n,key in NATIVE.items()}
    weighted.update(foreground=fg*weights['foreground'],background=bg*weights['background'])
    return raw,weighted


def component_gradients(torch, raw, weighted, weights, parameters):
    results,rows={},{}
    sweeps=0
    for name,loss in weighted.items():
        if loss.requires_grad:
            gradients=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
            sweeps+=1
        else:
            gradients=(None,)*len(parameters)
        vector=v2.vector(torch,gradients,parameters)
        bad=int((~np.isfinite(vector)).sum())
        norm=finite(np.linalg.norm(vector))
        used=sum(g is not None for g in gradients)
        scale=weights[name]
        rows[name]=dict(status='nonfinite' if bad else 'detached' if not loss.requires_grad else
                        'unused' if not used else 'zero' if norm==0 else 'sub_floor' if norm<=v2.NORM_FLOOR else 'active',
                        unweighted_loss=None if raw[name] is None else finite(raw[name]),weighted_loss=finite(loss.detach()),
                        weight=scale,gradient_norm=None if norm is None or scale==0 else norm/abs(scale),
                        weighted_gradient_norm=norm,used_parameters=used,nonfinite_gradient_elements=bad)
        results[name]=vector
    return results,rows,sweeps


def vector_comparison(want, got, summed_term_norm):
    bad=dict(native=int((~np.isfinite(got)).sum()),summed=int((~np.isfinite(want)).sum()))
    error=finite(np.linalg.norm(want-got))
    native_norm=finite(np.linalg.norm(got))
    tolerance=None if summed_term_norm is None else 1e-8+2e-4*summed_term_norm
    return dict(native_gradient_norm=native_norm,summed_gradient_norm=finite(np.linalg.norm(want)),
                sum_of_component_norms=summed_term_norm,gradient_sum_error=error,gradient_sum_tolerance=tolerance,
                relative_residual=error/native_norm if error is not None and native_norm else None,
                nonfinite_elements=bad,passed=error is not None and tolerance is not None and error<=tolerance)


class Observer(v2.Observer):
    def initialize(self, trainer):
        super().initialize(trainer)
        self.report['observer_version']='native-weighted-v3'
        self.report['stability_rows']=0
        self.report['stability_logging_wall_seconds']=0.
        self.report['paired_v2_reverse_sweeps']=0
        self.report['gradient_hook_counts']=[len(p._backward_hooks or {}) for p in self.parameters]

    def seal_failure(self,row):
        path=self.out/f'failed-gradient-probe-{row["step"]:04d}.json'
        write(path,row)
        self.report['failed_gradient_probe']=dict(path=path.name,identity=item(path))

    def before(self, trainer, values):
        step=values['step']
        self.charge('training_rays',512)
        self.charge('training_renderer_slots',512*160)
        require(step==self.report['stability_rows']<v2.STEPS,'Unexpected stability ledger chronology')
        torch=self.torch
        outputs,log_info=values['outputs'],values['log_info']
        require(outputs['sdf_pts'].shape==(len(outputs['sdf_vals']),3)
                and len(outputs['sdf_vals'])<=512*160,'Gate 32 stability observation ceiling')
        start=time.monotonic()
        stability=stability_row(torch,outputs,log_info,self.weights['inner'](step),step)
        with (self.out/LEDGER).open('a') as stream:
            stream.write(json.dumps(stability,allow_nan=False)+'\n')
        self.report['stability_rows']+=1
        self.report['stability_logging_wall_seconds']+=time.monotonic()-start
        if step not in v2.PROBES:
            return

        started=time.monotonic()
        net=trainer.network
        cursor=net.train_batch_i
        require(cursor==512*(step+1),'Unpaired ray cursor')
        mask=net.train_batch['masks'][cursor-512:cursor].to(values['loss'].device)
        weights={n:float(call(step)) for n,call in self.weights.items()}
        raw,weighted=native_terms(torch,outputs,log_info,mask,weights,stability)
        components,terms,sweeps=component_gradients(torch,raw,weighted,weights,self.parameters)
        self.charge('diagnostic_reverse_sweeps',sweeps)
        groups=dict(loss_mask=('foreground','background'),**{k:(n,) for n,k in NATIVE.items()})
        missing=set(groups)-set(log_info)
        extra={k for k in log_info if k.startswith('loss')}-set(groups)-{'loss_occ'}
        losses={}
        for key,names in groups.items():
            expected=[terms[n]['unweighted_loss'] for n in names]
            got=finite(log_info[key].detach().mean())
            want=None if None in expected else sum(x*weights[n] for x,n in zip(expected,names))
            losses[key]=dict(native=got,reconstructed=want,passed=got is not None and want is not None
                             and math.isclose(got,want,rel_tol=3e-6,abs_tol=2e-8))
        occ=log_info['loss_occ']
        row=dict(step=step,LR=float(values['lr']),terms=terms,additional_reverse_sweeps=sweeps,
                 native_loss_composition=dict(unknown=sorted(extra),missing=sorted(missing),
                                              inactive_occlusion=not occ.requires_grad and finite(occ.mean())==0.,
                                              terms=losses),
                 stability_activation=stability,
                 cpu_rng_sha256=v2.rng_digest(torch.get_rng_state()),
                 cuda_rng_sha256=v2.rng_digest(torch.cuda.get_rng_state()),
                 host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if (self.report['study_arm'],step)==PAIRED_PROBE:
            # Repeat the V2 measurement on the same retained graph for this
            # one prospective failure site. It never enters native backward.
            try:
                old_raw,old_activation=v2.reductions(torch,outputs,mask)
                old_vectors,old=v2.term_gradients(torch,old_raw,weights,self.parameters)
                self.report['paired_v2_reverse_sweeps']=old['additional_reverse_sweeps']
                row['paired_v2_terms']=old
                row['paired_v2_stability']=old_activation
                self.legacy_sum=(np.sum(list(old_vectors.values()),axis=0),
                                 sum(t['weighted_gradient_norm'] for t in old['terms'].values()))
            except BaseException as exc:
                row['paired_v2_error']=dict(type=type(exc).__name__,message=str(exc))
                self.seal_failure(row)
                raise
        else:
            self.legacy_sum=None

        valid=all(t['nonfinite_gradient_elements']==0 for t in terms.values())
        row['cosines']={a+'__'+b:v2.cosine(components[a],components[b]) if valid else None
                        for a,b in combinations(TERM_ORDER,2)}
        row['cosines']['mask__stability']=(v2.cosine(components['foreground']+components['background'],
                                                   components['inner']+components['outer']) if valid else None)
        norms=[terms[n]['weighted_gradient_norm'] for n in TERM_ORDER]
        row['diagnostic_wall_seconds']=time.monotonic()-started
        self.pending=(row,np.sum([components[n] for n in TERM_ORDER],axis=0),
                      None if None in norms else sum(norms),v2.vector(torch,self.parameters,self.parameters))

    def check_total(self,trainer,step):
        if step not in v2.PROBES:
            return
        row,want,norm,before=self.pending
        got=v2.vector(self.torch,(p.grad for p in self.parameters),self.parameters)
        row.update(vector_comparison(want,got,norm))
        composition=row['native_loss_composition']
        row['passed']=row['passed'] and not composition['unknown'] and not composition['missing'] \
            and composition['inactive_occlusion'] and all(r['passed'] for r in composition['terms'].values())
        if self.legacy_sum is not None:
            row['paired_v2_comparison']=vector_comparison(self.legacy_sum[0],got,self.legacy_sum[1])
        if not row['passed']:
            starts=np.cumsum([0]+[p.numel() for p in self.parameters])
            row['parameter_residuals']={}
            for name,a,b in zip(self.report['shared_sdf_parameter_names'],starts[:-1],starts[1:]):
                segment=vector_comparison(want[a:b],got[a:b],None)
                row['parameter_residuals'][name]={k:segment[k] for k in (
                    'native_gradient_norm','summed_gradient_norm','gradient_sum_error',
                    'relative_residual','nonfinite_elements')}
            self.seal_failure(row)
            require(False,'Diagnostic vs actual SDF backward mismatch')
        self.pending=row,got,norm,before


_run = FunctionType(v2.run.__code__, dict(v2.run.__globals__, Observer=Observer), name='run_v3_observer')


def run(out,source,plan,report,torch,cfg,budget,progress,arm,charge):
    _run(out,source,plan,report,torch,cfg,budget,progress,arm,charge)
    require(report['stability_rows']==v2.STEPS and report['paired_v2_reverse_sweeps']<=8
            and (arm==PAIRED_PROBE[0])==any('paired_v2_comparison' in p for p in report['probes']),
            'Incomplete supplemental Gate 32 diagnostic inventory')
    report['stability_ledger']=item(out/LEDGER)
