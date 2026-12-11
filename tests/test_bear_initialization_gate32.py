import importlib.util

import numpy as np
import pytest

from experiments import bear_initialization_gate32_train as probe
from experiments.analyze_bear_initialization_gate32 import coarse_surface, factorial, region_masks
from experiments.bear_initialization_gate32 import FREEZE, ROOT, plan
from infrastructure.stage_sources import digest


def pinned_losses():
    pytest.importorskip('torch')
    path=ROOT/'scientific_sources/geometry_g/network/loss.py'
    spec=importlib.util.spec_from_file_location('gate32_loss_fixture',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_two_exact_schedule_changes():
    from unittest.mock import patch
    loss=pinned_losses()
    base=loss.MaskLoss({}).get_mask_weight
    get=loss.MaskLoss.get_mask_weight
    assert list(probe.CELLS)==['m03-s3','m03-s1','m01-s3','m01-s1','m10-s3','m10-s1']
    for m,s in probe.CELLS.values():
        with patch.object(loss.MaskLoss,'get_mask_weight',lambda self,t:probe.mask_weight(get(self,t),t,m)):
            new=loss.MaskLoss({}).get_mask_weight
            assert new(0)==pytest.approx(m)
            assert all(new(t)==base(t) for t in (1000,1001,5000,30000,299999))
            if m==.3:
                assert all(new(t)==base(t) for t in probe.PROBES)
            else:
                assert new(999)!=base(999)
        assert all(probe.stability_weight(t,s)==s for t in (0,499,500))
        assert probe.stability_weight(750,s)==pytest.approx(s/2)
        assert probe.stability_weight(1000,s)==0


def test_focused_observer_preserves_adam_and_inner_threshold():
    import torch
    p_losses=pinned_losses()

    def history(observe):
        p=torch.nn.Parameter(torch.tensor([.06,.021,.15],dtype=torch.float64))
        q=torch.nn.Parameter(torch.tensor([.12,.16],dtype=torch.float64))
        optimizer=torch.optim.Adam([p,q],lr=.001)
        output=[]
        for step in (0, 499, 500, 999):
            optimizer.param_groups[0]['lr']=5e-4*step/5000
            optimizer.zero_grad()
            acc=torch.sigmoid(p)
            pts=torch.tensor([[.03,0.,0.],[.06,0.,0.],[1.07,0.,0.],[1.11,0.,0.]],dtype=p.dtype)
            # An inner mean below the scalar switch and mixed outer hinge activity.
            sdf=torch.stack((p[0]-.12999, p[0]-.10, q[0]-.12, q[1]))
            mask=torch.tensor([1.,0.,0.],dtype=p.dtype)
            fg=torch.nn.functional.l1_loss(mask,mask*acc)
            bg=((1-mask)*acc).mean()
            terms=dict(fg_acc=acc,sdf_pts=pts,sdf_vals=sdf,loss_mask=fg+bg,
                       loss_rgb=(p-p.square()).square(),gradient_error=q.square().mean(),
                       loss_curv=p.sin().mean(),loss_opacity=(-acc.log()).mean())
            m=probe.mask_weight(p_losses.MaskLoss({}).get_mask_weight(step),step,.1)
            weighted=p_losses.InitSDFRegLoss({'SDF_loss_weight':3})(terms,{},step)
            target=fg*m+bg*m+sum(weighted.values())+terms['loss_rgb'].mean()+terms['gradient_error']*.1+terms['loss_curv']*.001+terms['loss_opacity']*.001
            if observe:
                raw,act=probe.reductions(torch,terms,mask)
                stability=probe.stability_weight(step,3)
                assert float(raw['inner'])*stability==pytest.approx(float(weighted['loss_sdf_small']),abs=1e-9)
                assert float(raw['outer'])*stability==pytest.approx(float(weighted['loss_sdf_large']),abs=1e-9)
                if step==0:
                    assert act['small']['positive']==1
                    assert act['small']['threshold_count']==0
                    assert float(raw['inner'])==pytest.approx(.005)
                    assert act['large']['threshold_count']==1
                contrib,witness=probe.term_gradients(torch,raw,dict(rgb=1.,eikonal=.1,
                    curvature=.001,opacity=.001,foreground=m,background=m,inner=stability,outer=stability),(p,q))
                assert witness['additional_reverse_sweeps']==8
                assert p.grad is None and q.grad is None
            target.backward()
            if observe:
                got=np.concatenate((p.grad.numpy(),q.grad.numpy()))
                assert np.allclose(np.sum(list(contrib.values()),axis=0),got,atol=1e-12)
            optimizer.step()
            output += [x.detach().clone() for x in (p,q,*(optimizer.state[v][k] for v in (p,q) for k in ('exp_avg','exp_avg_sq','step')))]
        return output
    assert all(torch.equal(x,y) for x,y in zip(history(False),history(True)))


def test_no_surface_and_undefined_cosine():
    field=np.full((64,64,64),-1,np.float32)
    m,r=coarse_surface(field,np.empty((0,3)),np.empty((0,3),np.uint64))
    assert m is None and r['status']=='no_zero_crossing' and r['negative_cell_volume']>0
    assert probe.cosine(np.zeros(2),np.ones(2)) is None
    assert probe.cosine(np.array([1e-15,0.]),np.ones(2)) is None
    assert factorial({k:None for k in probe.CELLS})['status']=='undefined_in_one_or_more_cells'


def test_scan_cohorts_are_disjoint():
    x=np.array([[.14,0.,0.],[.30,0.,.030],[.30,0.,.060],[-.15,0.,.3],[.02,0.,-.3],[1.,1.,1.]])
    n=np.array([[0.,0.,1.],[1.,0.,0.],[0.,0.,1.],[1.,0.,0.],[0.,0.,1.],[0.,0.,1.]])
    hit=np.array([True]*5+[False])
    rows=region_masks(x,n,hit)
    assert np.array_equal(sum(rows[k].astype(int) for k in rows if k!='whole'),hit.astype(int))
    assert all(rows[name][i] for i,name in enumerate(list(rows)[1:]))


def test_frozen_generated_wrapper_and_isolated_launcher():
    f=plan(digest(ROOT/FREEZE))
    runner=probe.generated_runner()
    compile(runner,'gate32-trainer-wrapper','exec')
    assert "t.lr_manager.end_iter==300000" in runner
    assert "vals['loss']" in runner and 'loss.backward()' not in runner and 't.run()' in runner
    assert f['study_work_per_arm']['diagnostic_reverse_sweeps']==64
    assert f['native_work_per_arm']['training_rays']==512_000
    assert f['sphere_status']=='not_admitted' and len(f['arms'])==6
    shell=(ROOT/'experiments/run_bear_initialization_gate32.sh').read_text()
    mounts=[line for line in shell.splitlines() if '--mount' in line]
    assert len(mounts)==5 and all('reference' not in x and 'held' not in x for x in mounts)
    assert not any(n.startswith('docs/') for n in f['native_sources'])
