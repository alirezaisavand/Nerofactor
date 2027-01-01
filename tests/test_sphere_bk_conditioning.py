from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from experiments import sphere_bk_conditioning as p
from experiments import analyze_sphere_bk_conditioning as a
from experiments import train_sphere_bk_conditioning as t
from scientific_variants import sphere_spectral_conditioning as s


def test_caps_and_original_step_chain():
    w=np.array([.999997,.99995])
    old,new,z,J=s.escape_steps(w,.02,.0005)
    assert (old<=w).all() and np.max(w-old)<1e-10
    np.testing.assert_allclose(w-new,s.CAP,rtol=0,atol=1e-15)
    assert (J>0).all() and (z>s.KNEE).all()


def test_penalty_is_gauge_invariant_and_zero_at_initialization():
    torch=pytest.importorskip('torch')
    hi=torch.tensor([1.,20.,20.],dtype=torch.float64,requires_grad=True)
    lo=torch.tensor([1.,.1,20.],dtype=torch.float64,requires_grad=True)
    diag=torch.diag_embed(torch.stack((hi,lo),-1))
    angle=.3
    R=torch.tensor([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    z=s.largest(torch,R@diag@R.T)
    np.testing.assert_allclose(z.detach().numpy(),hi.detach().numpy(),atol=1e-12)
    s.cost(torch,z).backward()
    assert hi.grad[0]==0 and hi.grad[1]>0
    assert np.isfinite(hi.grad.numpy()).all() and np.isfinite(lo.grad.numpy()).all()


def test_real_ambient_dispatch_captures_matrix_without_changing_q():
    torch=pytest.importorskip('torch')
    from scientific_variants.donut_tensor_initialization_d9 import weak_start_shader
    class Core:
        tensor_arm='D9-T'
        def features(self,p): return p
        def mx_predictor(self,f): return f[:,:2]
        def my_predictor(self,f): return f[:,:2]
        def rotation_predictor(self,f): return f[:,:2]
        def kd_predictor(self,f): return f
        def metallic_predictor(self,f): return f[:,:1]
    base=weak_start_shader(Core)
    seen=[]
    acq=SimpleNamespace(observe_upper=True,record_upper=seen.append)
    wrapped=s.observe_shader(base,acq)
    pts=torch.tensor([[.2,.3,.4],[25.,.2,.1]],requires_grad=True)
    n=torch.tensor([[0.,0.,1.],[0.,1.,0.]])
    a=wrapped().predict_tensor(pts,n)
    b=base().predict_tensor(pts,n)
    assert all(torch.equal(x,y) for x,y in zip(a,b)) and len(seen)==1
    loss=s.cost(torch,seen[0])
    assert loss>0
    loss.backward()
    assert bool(torch.isfinite(pts.grad).all())
    acq.observe_upper=False
    wrapped().predict_tensor(pts,n)
    assert len(seen)==1


def test_compiled_trainer_contains_one_extra_objective_and_probe():
    source=t.compile_source(True)
    assert source.count('include_diffuse_white=include_diffuse_white)+penalty')==1
    assert source.count('spectral=penalty')==1
    assert source.count('for step in range(10000):')==1


def test_escape_gate_with_frozen_archive_if_available():
    fpath=p.ROOT/p.FREEZE
    if not fpath.exists():
        pytest.skip('Host freeze unavailable')
    f=p.frozen(fpath,p.g.digest(fpath))
    if not Path(f['escape']['root']).exists():
        pytest.skip('Host width evidence unavailable')
    _,fields,target,_,_=p.load_field(f)
    old,new,_,_=p.target_widths(f,fields[1])
    folder=Path(f['escape']['root'])
    states=[p.numeric(folder/f'independent/4000-{i}.npz') for i in (0,1)]
    draws=[]
    for lo in range(0,p.width.DRAWS,p.width.BLOCK):
        z=p.numeric(folder/f'native/4000-{lo:04}.npz')['rgb']
        draws.append(z[:,[0,0,1]])
    # This CPU fixture substitutes the baseline capture for the extremely small
    # original step. The real original-step render remains mandatory on GPU.
    result=a.escape_statistics(fields[1],old,new,[states[0],*states],np.concatenate(draws),target)
    assert result['admitted'] and result['worst_scramble_physical_minus_pre_bound']<0
    flat=[states[0]]*3
    assert not a.escape_statistics(fields[1],old,new,flat,np.concatenate(draws),target)['admitted']


def test_escape_gates_staging_and_actual_native_training_binding(tmp_path,monkeypatch):
    fpath=p.ROOT/p.FREEZE
    if not fpath.exists():
        pytest.skip('Host freeze unavailable')
    f=p.frozen(fpath,p.g.digest(fpath))
    if not Path(f['baseline']['root']).exists():
        pytest.skip('Host baseline unavailable')
    args=SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')

    binding=f['escape_admission']
    detached=dict(binding,commit='foreign-execution')
    with pytest.raises(ValueError,match='incomplete or detached'):
        p.stage(dict(f,escape_admission=detached),args,tmp_path)
    assert not (tmp_path/'data').exists()

    p.stage(f,args,tmp_path)
    paths=dict(data=tmp_path/'data/beckmann',compatibility=tmp_path/'compatibility')
    load=p.bound_training(f,args,paths['data'],paths['compatibility'])
    assert load['receiving_arm']==p.ARM and load['public_admission']['escape_admitted']
    assert load['fitting_observations']==2848 and load['recipe']['work']['component_reverse_sweeps']==36
    assert load['data_files']['geometry.npz']==f['baseline']['data_files']['geometry.npz']

    # Let the rebound function compile and enter its actual fixed-light branch.
    # Stop at the native runtime boundary before importing HDR data or using CUDA.
    from experiments import bell_illumination_reference_gate15 as runtime

    class ReachedFixedLightBoundary(Exception):
        pass

    def stop(inputs):
        assert inputs==(Path('/inputs/hdr'),)
        raise ReachedFixedLightBoundary

    monkeypatch.setattr(runtime,'validate_runtime',stop)
    with pytest.raises(ReachedFixedLightBoundary):
        t.execute(load,args,paths,p.frozen)
    assert args.initial==paths['data']/'initial/base.json'
    assert args.output==Path('/outputs')/a.metrics.m.ARM
