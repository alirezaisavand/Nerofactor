from copy import deepcopy
from hashlib import sha256
from subprocess import check_output

import numpy as np
import pytest
import torch

from benchmarks.bell_nero_gate29 import item, read
from experiments import bear_initialization_gate32_observer_v3 as obs
from experiments import bear_initialization_gate32_v2 as v2
from experiments import bear_initialization_gate32_v3 as v3
from infrastructure.signatures import SignatureError
from test_bear_initialization_gate32 import pinned_losses


def test_native_weighted_probes_and_stability_leave_cpu_adam_unchanged():
    losses=pinned_losses()

    def run(observe):
        torch.manual_seed(31)
        network=torch.nn.utils.weight_norm(torch.nn.Linear(3,1))
        optimizer=torch.optim.Adam(network.parameters(),lr=.0001)
        records=[]
        # Hold points fixed; exercise the inactive and active scalar normalization.
        sample=torch.tensor([[.02,0.,0.],[.06,0.,0.],[1.06,0.,0.],[1.15,0.,0.]])
        for step,hinge in ((0,0.),(499,9e-6),(500,1.1e-5),(749,.001),(999,0.)):
            optimizer.zero_grad()
            y=network(sample).flatten()
            base=sample[:,0]
            targets=torch.stack((base[0]-.1+hinge,base[1]-.1+hinge,base[2]-1.05-.00002,base[3]-1.05+.04))
            sdf=targets+(y-y.detach())  # Prescribe hinge values while retaining the SDF network derivatives.
            mask=torch.tensor([0.,1.,0.,1.])
            acc=torch.sigmoid(y)
            fg=torch.nn.functional.l1_loss(mask,mask*acc)
            bg=((1-mask)*acc).mean()
            outputs=dict(sdf_pts=sample,sdf_vals=sdf,fg_acc=acc,loss_mask=fg+bg,loss_rgb=(y-.6).square(),
                         gradient_error=y.square(),loss_curv=y.sin().mean(),loss_opacity=y.exp().mean(),loss_occ=torch.zeros(1))
            cfg=dict(SDF_loss_weight=3)
            classes=(losses.NeRFRenderLoss,losses.EikonalLoss,losses.CurvLoss,losses.OpacityLoss,losses.InitSDFRegLoss,
                     losses.OccLoss,losses.MaskLoss)
            log={}
            for klass in classes:
                log.update(klass(cfg)(outputs,{},step))
            total=sum(v.mean() for k,v in log.items() if k.startswith('loss'))
            if observe:
                weight=obs.v2.stability_weight(step,3)
                rng=torch.get_rng_state()
                row=obs.stability_row(torch,outputs,log,weight,step)
                raw,weighted=obs.native_terms(torch,outputs,log,mask,dict(foreground=losses.MaskLoss(cfg).get_mask_weight(step),
                    background=losses.MaskLoss(cfg).get_mask_weight(step)),row)
                torch.testing.assert_close(weighted['inner'],log['loss_sdf_small'].mean(),rtol=0,atol=0)
                torch.testing.assert_close(weighted['outer'],log['loss_sdf_large'].mean(),rtol=0,atol=0)
                assert row['inner']['normalization_count']==int(hinge>1e-5)
                assert row['outer']['normalization_count']==1
                assert row['inner']['weighted_loss']==float(log['loss_sdf_small'])
                if step in (499,500):
                    denominator=1e-3 if step==499 else 1+1e-3
                    assert row['inner']['raw_loss']==pytest.approx(row['inner']['mean_hinge']/denominator)
                weights=dict(rgb=losses.NeRFRenderLoss(cfg).cosine_weight_schedule(step),
                             eikonal=.1,curvature=.001,opacity=.001,inner=weight,outer=weight,
                             foreground=losses.MaskLoss(cfg).get_mask_weight(step),
                             background=losses.MaskLoss(cfg).get_mask_weight(step))
                g,terms,sweeps=obs.component_gradients(torch,raw,weighted,weights,tuple(network.parameters()))
                old_raw,_=obs.v2.reductions(torch,outputs,mask)
                old_g,old_row=obs.v2.term_gradients(torch,old_raw,weights,tuple(network.parameters()))
                assert sweeps==8 and all(p.grad is None for p in network.parameters())
                assert torch.equal(rng,torch.get_rng_state())
            total.backward()
            if observe:
                params=tuple(network.parameters())
                native=obs.v2.vector(torch,(p.grad for p in params),params)
                compared=obs.vector_comparison(sum(g.values()),native,
                                               sum(q['weighted_gradient_norm'] for q in terms.values()))
                assert compared['passed']
                assert obs.vector_comparison(sum(old_g.values()),native,
                    sum(q['weighted_gradient_norm'] for q in old_row['terms'].values()))['passed']
            optimizer.step()
            records.extend(p.detach().clone() for p in network.parameters())
            records.extend(v.detach().clone() for state in optimizer.state.values() for v in state.values())
        return records

    assert all(torch.equal(a,b) for a,b in zip(run(False),run(True)))


def test_failed_probe_seals_residual_and_nonfinite_counts_before_raise(tmp_path):
    a=torch.nn.Parameter(torch.ones(2))
    b=torch.nn.Parameter(torch.ones(1))
    a.grad=torch.tensor([float('nan'),.4])
    b.grad=torch.tensor([.7])
    receipt={'shared_sdf_parameter_names':['lin.weight_g','lin.weight_v']}
    monitor=obs.Observer(tmp_path,receipt,torch,{},'fixture',3,lambda *_:None)
    monitor.parameters=(a,b)
    monitor.legacy_sum=None
    row=dict(step=749,terms={'inner':{'weighted_loss':.2}},stability_activation={'inner':{'normalization_count':0}},
             native_loss_composition=dict(unknown=[],missing=[],inactive_occlusion=True,terms={'x':{'passed':True}}),
             cpu_rng_sha256='cpu',cuda_rng_sha256='cuda')
    monitor.pending=(row,np.ones(3),2.,np.ones(3))
    with pytest.raises(SignatureError,match='Diagnostic vs actual'):
        monitor.check_total(None,749)
    bound=receipt['failed_gradient_probe']
    path=tmp_path/bound['path']
    report=read(path)
    assert item(path)==bound['identity'] and report['gradient_sum_error'] is None
    assert report['gradient_sum_tolerance']==pytest.approx(.00040001)
    assert report['nonfinite_elements']=={'native':1,'summed':0}
    assert set(report['parameter_residuals'])=={'lin.weight_g','lin.weight_v'}


def test_v3_frozen_recovery_reuses_authenticated_v2_and_stages_cpu_closure(tmp_path):
    digest=v3.digest(v3.ROOT/v3.FREEZE)
    f=v3.plan(digest)
    old=v2.plan(v3.digest(v3.ROOT/v2.FREEZE))
    assert {k for k in old if old[k]!=f[k]}=={'protocol','output','launcher','native_sources','resources'}
    with v3.binding():
        original=v3.archived_inputs(f)
        v3.core.stage(f,tmp_path)
    assert str(original)==old['output']
    detached=deepcopy(f)
    detached['archive']['commit']='0'*40
    with pytest.raises(SignatureError,match='Detached Gate 32 V2 publication'):
        v3.archived_inputs(detached)
    auth=v3.authorization(f,'fixture',digest)
    assert auth['arm_order']==list(v3.REMAINING) and set(auth['checkpoint_reads'])==set(v3.REMAINING)
    assert auth['geometry_optimizer_updates_max']==4000 and auth['historical_checkpoint_reads']==0
    source=v3.combined_source()
    assert sha256(source.encode()).hexdigest()==f['combined_verifier_sha256']
    assert 'arm_origin(arm)' in source and 'expected.items()' in source
    compile(source,'mixed-origins','exec')
    code=("import sys; sys.path.insert(0,sys.argv[1]); from experiments import bear_initialization_gate32_v3 as v; "
          "assert len(v.plan(sys.argv[2])['execute_arms'])==4; assert 'torch' not in sys.modules; print('staged')")
    assert check_output(['python3','-I','-B','-c',code,str(tmp_path/'runtime-source'),digest],text=True).strip()=='staged'
