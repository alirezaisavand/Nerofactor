import inspect
from hashlib import sha256
from subprocess import check_output
from types import SimpleNamespace

import pytest
import torch

from benchmarks.bell_nero_gate29 import read
from experiments import bear_inner_stability_gate33 as gate
from experiments import bear_inner_stability_gate33_train as observer
from infrastructure.signatures import SignatureError
from scientific_variants import geometry_inner_stability_gate33 as variant
from test_bear_initialization_gate32 import pinned_losses


def example(h,with_inner=True,dtype=torch.float32):
    radii=torch.tensor([.0625,.0625,1.125,1.125] if with_inner else [1.125,1.125],dtype=dtype)
    xyz=torch.stack((radii,torch.zeros_like(radii),torch.zeros_like(radii)),-1)
    outer=(radii[-2:]-1.05)+torch.tensor([-.006,.003],dtype=dtype)
    sdf=torch.cat((radii[:2]-.1+h,outer)) if with_inner else outer
    return xyz,torch.nn.Parameter(sdf)


def evaluate(cls,h,with_inner=True,dtype=torch.float32,step=749):
    points,sdf=example(h,with_inner,dtype)
    record=cls({'SDF_loss_weight':3})(dict(sdf_pts=points,sdf_vals=sdf),{},step)
    grads={name:torch.autograd.grad(value,sdf,retain_graph=True)[0] if value.requires_grad else None
           for name,value in record.items()}
    return record,grads,points,sdf


def test_same_native_loss_body_and_only_denominator_differs():
    module=pinned_losses()
    source=inspect.getsource(module.InitSDFRegLoss.__call__)
    shifted=variant.transformed(source)
    from textwrap import dedent
    assert shifted.replace(variant.REPLACEMENT,variant.ORIGINAL)==dedent(source)


@pytest.mark.parametrize('h',[7.491e-6,0.,-1e-5,1.4e-5])
def test_native_value_derivative_and_outer_parity(h):
    module=pinned_losses()
    cls=module.name2loss['init_sdf_reg']
    original=cls.__call__
    old,old_grad,_,_=evaluate(cls,h)
    with variant.selected(module):
        new,new_grad,p,sdf=evaluate(module.name2loss['init_sdf_reg'],h)
        t=observer.stability_row(torch,dict(sdf_pts=p,sdf_vals=sdf),new,1.5094247159483385,749)
        assert gate.valid_inner(t['inner'])
    assert cls.__call__ is original
    torch.testing.assert_close(new['loss_sdf_large'],old['loss_sdf_large'],rtol=0,atol=0)
    torch.testing.assert_close(new_grad['loss_sdf_large'],old_grad['loss_sdf_large'],rtol=0,atol=0)
    if 0<h<1e-5:
        torch.testing.assert_close(old['loss_sdf_small'],1001*new['loss_sdf_small'],rtol=3e-7,atol=0)
        torch.testing.assert_close(old_grad['loss_sdf_small'],1001*new_grad['loss_sdf_small'],rtol=3e-7,atol=0)
        assert t['inner']['legacy_normalization_count']==0
    if h>1e-5:
        torch.testing.assert_close(new['loss_sdf_small'],old['loss_sdf_small'],rtol=0,atol=0)
        torch.testing.assert_close(new_grad['loss_sdf_small'],old_grad['loss_sdf_small'],rtol=0,atol=0)
        assert t['inner']['legacy_normalization_count']==1
    if h<=0:
        assert float(new['loss_sdf_small'])==0.
        if h<0:
            assert torch.count_nonzero(new_grad['loss_sdf_small'])==0


def test_continuity_same_dtype_and_empty_inner_behavior():
    module=pinned_losses()
    cls=module.InitSDFRegLoss
    old,old_grad,_,_=evaluate(cls,0.,False)
    with variant.selected(module):
        below,bg,_,_=evaluate(cls,1e-5-1e-10,dtype=torch.float64,step=0)
        above,ag,_,_=evaluate(cls,1e-5+1e-10,dtype=torch.float64,step=0)
        empty,empty_grad,p,sdf=evaluate(cls,0.,False)
        assert cls({})(dict(sdf_pts=p,sdf_vals=sdf),{},1000)=={}
    assert below['loss_sdf_small'].dtype==above['loss_sdf_small'].dtype==torch.float64
    assert float(above['loss_sdf_small']-below['loss_sdf_small'])==pytest.approx(6e-10/1.001,rel=1e-6)
    torch.testing.assert_close(bg['loss_sdf_small'],ag['loss_sdf_small'],rtol=0,atol=0)
    torch.testing.assert_close(empty['loss_sdf_small'],old['loss_sdf_small'],rtol=0,atol=0)
    torch.testing.assert_close(empty['loss_sdf_large'],old['loss_sdf_large'],rtol=0,atol=0)
    torch.testing.assert_close(empty_grad['loss_sdf_large'],old_grad['loss_sdf_large'],rtol=0,atol=0)
    assert empty_grad['loss_sdf_small'] is old_grad['loss_sdf_small'] is None
    z=observer.stability_row(torch,dict(sdf_pts=p,sdf_vals=sdf),empty,1.5094247159483385,749)
    assert z['inner']['candidates']==0 and z['inner']['denominator'] is None and gate.valid_inner(z['inner'])


def test_adam_parity_outside_intervention():
    module=pinned_losses()
    def update(h,has_inner,step):
        p,y=example(h,has_inner)
        adam=torch.optim.Adam([y],lr=.0001)
        stab=module.InitSDFRegLoss({'SDF_loss_weight':3})(dict(sdf_pts=p,sdf_vals=y),{},step)
        (sum(v.mean() for v in stab.values())+y.square().mean()).backward()
        adam.step()
        state=adam.state[y]
        return [a.detach().clone() for a in (y,state['exp_avg'],state['exp_avg_sq'],state['step'])]
    for case in ((.0002,True,499),(-.0002,True,749),(0.,False,749),(.000005,True,1000)):
        old=update(*case)
        with variant.selected(module):
            new=update(*case)
        assert all(torch.equal(a,b) for a,b in zip(old,new))


def test_real_observer_at_749_uses_native_weighted_terms(tmp_path,monkeypatch):
    module=pinned_losses()
    xyz,sdf=example(7.491e-6)
    fg_acc=torch.sigmoid(sdf[0]).expand(512)
    mask=torch.arange(512).remainder(2).float()
    fg=torch.nn.functional.l1_loss(mask,mask*fg_acc)
    bg=((1-mask)*fg_acc).mean()
    outs=dict(sdf_pts=xyz,sdf_vals=sdf,fg_acc=fg_acc,loss_mask=fg+bg,loss_rgb=sdf.square(),
              gradient_error=sdf.square(),loss_curv=sdf.square().mean(),loss_opacity=sdf.square().mean(),
              loss_occ=torch.zeros(1))
    step=749
    cfg=dict(SDF_loss_weight=3)
    with variant.selected(module):
        log={}
        for name in ('nerf_render','eikonal','curv','opacity','mask','init_sdf_reg','occ'):
            log.update(module.name2loss[name](cfg)(outs,{},step))
    total=sum(x.mean() for x in log.values())
    weights=dict(rgb=module.NeRFRenderLoss(cfg).cosine_weight_schedule,eikonal=module.EikonalLoss(cfg).get_eikonal_weight,
                 curvature=module.CurvLoss(cfg).get_curvature_weight,opacity=module.OpacityLoss(cfg).get_opacity_weight,
                 foreground=module.MaskLoss(cfg).get_mask_weight,background=module.MaskLoss(cfg).get_mask_weight,
                 inner=lambda s:gate.core.study.stability_weight(s,3),outer=lambda s:gate.core.study.stability_weight(s,3))
    record=dict(study_arm=gate.ARM,stability_rows=step,stability_logging_wall_seconds=0.,paired_v2_reverse_sweeps=0)
    work=[]
    monitor=observer.Observer(tmp_path,record,torch,cfg,'fixture',3,lambda key,n:work.append((key,n)))
    monitor.parameters=(sdf,)
    monitor.weights=weights
    train=SimpleNamespace(network=SimpleNamespace(train_batch_i=512*(step+1),train_batch={'masks':mask.repeat(step+1)}))
    monkeypatch.setattr(torch.cuda,'get_rng_state',torch.get_rng_state)
    monitor.before(train,dict(step=step,outputs=outs,log_info=log,loss=total,lr=.0000749))
    assert sdf.grad is None
    total.backward()
    monitor.check_total(train,step)
    probe=monitor.pending[0]
    assert probe['passed'] and probe['terms']['inner']['weighted_gradient_norm']>0
    assert probe['stability_activation']==read(tmp_path/'stability-activation.jsonl')
    assert gate.valid_inner(probe['stability_activation']['inner']) and record['paired_v2_reverse_sweeps']==0
    assert [n for k,n in work if k=='diagnostic_reverse_sweeps']==[8]
    detached=dict(probe['stability_activation']['inner'],normalization_count=0)
    assert not gate.valid_inner(detached)


def test_frozen_control_dispatch_and_staging(tmp_path):
    sha=gate.digest(gate.ROOT/gate.FREEZE)
    f=gate.plan(sha)
    old=gate.prior.plan(gate.digest(gate.ROOT/gate.prior.FREEZE))
    assert f['native_work_per_arm']==old['native_work_per_arm']
    assert f['study_work_per_arm']==old['study_work_per_arm']
    control=gate.control_inputs(f)
    assert control.receipt['probes'][6]['step']==749
    assert control.receipt['probes'][6]['paired_v2_comparison']['passed'] is False
    with pytest.raises(SignatureError,match='Detached Gate 33 archived source identity'):
        gate.control_inputs(dict(f,control=dict(f['control'],identity=dict(f['control']['identity'],commit='0'*40))))
    for factory,key in ((gate.verifier_source,'paired_verifier_sha256'),(gate.admission_source,'ledger_verifier_sha256')):
        code=factory()
        assert sha256(code.encode()).hexdigest()==f[key]
        compile(code,key,'exec')
    auth=gate.authorization(f,'fixture',sha)
    assert auth['arm_order']==[gate.ARM] and auth['checkpoint_reads']=={gate.ARM:[1000]}
    assert auth['historical_checkpoint_reads']==0 and auth['retries']==0
    with gate.binding():
        gate.core.stage(f,tmp_path)
    root=tmp_path/'runtime-source'
    assert not list(root.rglob('*.pth')) and not (root/'docs/results/publication_gate32/recovery-v3').exists()
    cmd=("import sys; sys.path.insert(0,sys.argv[1]); from experiments import bear_inner_stability_gate33 as g; "
         "assert g.plan(sys.argv[2])['execute_arms']==['m01-s3']; assert 'torch' not in sys.modules; print('staged')")
    assert check_output(['python3','-I','-B','-c',cmd,str(root),sha],text=True).strip()=='staged'


def test_generated_offline_admission_rejects_legacy_reduction(tmp_path):
    import json
    from benchmarks.bell_nero_gate29 import item

    module=pinned_losses()
    xyz,sdf=example(7.491e-6)
    root=tmp_path/gate.ARM
    root.mkdir()
    ledger=root/'stability-activation.jsonl'
    with variant.selected(module):
        data=dict(sdf_pts=xyz,sdf_vals=sdf)
        module_loss=module.InitSDFRegLoss({'SDF_loss_weight':3})
        f=gate.plan(gate.digest(gate.ROOT/gate.FREEZE))
        rows=[]
        for step in range(1000):
            weight=gate.core.study.stability_weight(step,3)
            rows.append(observer.stability_row(torch,data,module_loss(data,{},step),weight,step))

    def save():
        ledger.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
        receipt=dict(observer_version=observer.OBSERVER,scientific_variant=variant.VARIANT,stability_rows=1000,
                    inner_stability_denominator=variant.DENOMINATOR,paired_v2_reverse_sweeps=0,
                    probes=[dict(step=s,passed=True,stability_activation=rows[s]) for s in f['probes']],
                    stability_ledger=item(ledger))
        (root/'receipt.json').write_text(json.dumps(receipt,allow_nan=False))

    ns=dict(vars(gate.prior),intervention=observer,valid_inner=gate.valid_inner)
    exec(compile(gate.admission_source(),'fixture-gate33-admit','exec'),ns)
    admit=ns['stability_admission']
    save()
    result,bound=admit(f,tmp_path,gate.ARM)
    assert bound==item(ledger) and result['inner']['positive_updates']==1000
    assert result['inner']['legacy_count_nonzero_updates']==0
    # Record the legacy denominator despite authenticating the edited file.
    rows[748]['inner']['raw_loss']=rows[748]['inner']['mean_hinge']/1e-3
    rows[748]['inner']['weighted_loss']=rows[748]['inner']['raw_loss']*rows[748]['weight']
    save()
    with pytest.raises(SignatureError,match='Invalid Gate 32 stability counts or reduction'):
        admit(f,tmp_path,gate.ARM)
