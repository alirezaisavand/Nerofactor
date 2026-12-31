import numpy as np
import pytest
from types import SimpleNamespace
from pathlib import Path

from experiments import sphere_bk_width_mechanism as p
from experiments import analyze_sphere_bk_width_mechanism as a
from experiments import sphere_stage2_hdr_quadrature as q


def test_increasing_width_stencils_exact_on_quadratics():
    for step,offsets in zip(p.STEPS,p.OFFSETS):
        widths=.8+p.H*np.array(offsets)
        loss=(2*widths**2-widths)[:,None]
        np.testing.assert_allclose(a.secants(loss,step),2.2,atol=1e-13)


def test_bound_scale_agrees_with_independent_finite_difference():
    widths=np.array([.322067,.999997])
    z,factor=a.response_factor(widths)
    def decoded(x):
        return np.sqrt((1+.04**2)/2+(1-.04**2)/2*x/np.sqrt(1+x*x))
    eps=np.array([1e-6,1e-2])
    np.testing.assert_allclose(decoded(z),widths,rtol=0,atol=1e-15)
    np.testing.assert_allclose((decoded(z+eps)-decoded(z-eps))/(2*eps),factor,rtol=1e-6,atol=1e-14)
    assert factor[1]<factor[0]*1e-6


def test_photo_decomposition_uses_paired_block_uncertainty():
    rng=np.random.RandomState(14)
    widths=.8+p.H*np.array(p.OFFSETS[0])
    target=np.full((2,3),.4)
    ref=np.ones((5,2,3))*(widths[:,None,None]-.3)
    noise=rng.normal(size=(p.DRAWS,1,2,3))*.01
    native=ref+noise-noise.mean(0)
    grad=((native[:,2]-target).sum(-1))/a.charbonnier(native[:,2],target)
    z=a.statistics(2000,ref,np.broadcast_to(ref,(4,*ref.shape)),native,grad,target,np.full(2,.8))
    v=z['pooled']
    assert np.min(v['nonlinear_sampling_loss']['estimate'])>0
    np.testing.assert_allclose(v['forward_gap_loss']['estimate'],0.,atol=3e-15)
    np.testing.assert_allclose(np.array(v['expected_native_fd']['estimate']),
            np.array(v['nonlinear_sampling_fd']['estimate'])+v['native_mean_radiance_fd']['estimate'])
    assert v['AD_minus_FD']['se']>0
    assert z['independent']['pooled_resolved_sign']==1


def test_native_draw_differentiates_width_and_preserves_diffuse_tapes():
    torch=pytest.importorskip('torch')
    view=dict(position=np.zeros((32,3)),normals=np.tile([0.,0.,1.],(32,1)),outgoing=np.tile([0.,0.,1.],(32,1)))
    field=dict(widths_major_minor=np.tile([.8,.3],(32,1)),axis=np.tile([1.,0.,0.],(32,1)),
               major_grid=(.8+p.H*np.array(p.OFFSETS[0]))[:,None]+np.zeros(32),
               color=np.ones((32,3)),metallic=np.ones((32,1)))
    seen=[]
    def shade(pos,n,o,cov,basis,color,metal,seed,train):
        diffuse=torch.rand(32,3)*.02
        seen.append((seed,train,diffuse.clone()))
        major=(cov.diagonal(dim1=-2,dim2=-1).sum(-1)-.3**2).sqrt()
        return dict(linear_rgb=diffuse+major[:,None],linear_diffuse=diffuse)
    def loss(self,rgb,gt):
        return ((rgb-gt).square().sum(-1)+.001).sqrt()
    shader=SimpleNamespace(shade_tensor=shade)
    renderer=SimpleNamespace(NeROMaterialRenderer=SimpleNamespace(compute_rgb_loss=loss))
    calls=[]
    rgb,ad=p.native_draw(torch,shader,renderer,view,field,np.zeros((32,3)),10,
                        lambda k,n:calls.append((k,n)),device='cpu')
    assert len(seen)==5 and all(x[0]==p.SEEDS['specular']+10 and x[1] for x in seen)
    assert all(torch.equal(x[2],seen[0][2]) for x in seen)
    np.testing.assert_allclose(ad,a.secants(a.charbonnier(rgb,0.),2000)[0],atol=2e-7,rtol=1e-6)
    assert calls.count(('native_reverse_sweeps',1))==1


def test_quadrature_context_is_local():
    original=q.TOL.copy()
    with p.precise_quadrature():
        assert q.MAX_LEVEL==21
        z=np.ones((4,3))
        assert not q.convergence(z,z+.0006)['passed']
    assert q.TOL==original and q.MAX_LEVEL==18


def test_frozen_archived_fields_when_available():
    path=p.ROOT/p.FREEZE
    if not path.exists():
        pytest.skip('Host freeze unavailable')
    f=p.frozen(path,p.g.digest(path))
    if not all(Path(x['path']).exists() for x in f['inputs'].values()):
        pytest.skip('Host evidence unavailable')
    view,data,target,_,_=p.load_inputs(f)
    assert len(view['pixel_indices'])==target.shape[0]==32
    assert np.median(data[0]['widths_major_minor'][:,0])<.4
    assert (data[1]['widths_major_minor'][:,0]>=.995).all()


def test_file_only_reports_complete_frozen_capture(tmp_path):

    freeze=p.ROOT/p.FREEZE
    if not freeze.exists():
        pytest.skip('Host freeze unavailable')
    f=p.g.read(freeze)
    if not all(Path(x['path']).exists() for x in f['inputs'].values()):
        pytest.skip('Host evidence unavailable')
    view,fields,target,_,_=p.load_inputs(f)
    args=SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    outputs={}
    cases={}
    counters=p.LIMITS.copy()
    counters['independent_directions']=counters['independent_light_slots']=8*32*2**14*10

    def save(name,z):
        path=tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,**z)
        outputs[name]=p.g.item(path)
    for step,field in zip(p.STEPS,fields):
        native_rgb=[]
        for k,width in enumerate(field['major_grid']):
            name=f'{step}-{k}'
            captures=[]
            def fetch(rows,lo,hi,rep):
                return np.broadcast_to(width[rows,None,None,None],(len(rows),1,2,3))*(hi-lo)
            def record(z):
                key=f'ledgers/{name}/{len(captures):04}.npz'
                save(key,z)
                captures.append(key)
            with p.precise_quadrature():
                z,gates=q.adaptive(view['pixel_indices'],fetch,record)
            cases[name]=dict(ledger=captures,gates=gates)
            save(f'independent/{name}.npz',z)
            native_rgb.append(z['components'][1,:,0,2])
        for lo in range(0,p.DRAWS,p.BLOCK):
            save(f'native/{step}-{lo:04}.npz',dict(pixels=view['pixel_indices'],indices=np.arange(lo,lo+p.BLOCK),
                          rgb=np.broadcast_to(native_rgb,(p.BLOCK,5,32,3)),ad=np.ones((p.BLOCK,32))))
    (tmp_path/'native-exit-code.txt').write_text('0\n')
    (tmp_path/'container-absent.txt').write_text('absent\n')
    p.g.write(tmp_path/'receipt.json',dict(p.identity(args),status='complete',counters=counters,outputs=outputs,
                                           integrations=cases,seconds=0.))
    a.verify(f,args,tmp_path)
    summary=p.g.read(tmp_path/'summary.json')
    assert len(summary['pixels'])==32 and set(summary['steps'])=={'2000','4000'}
    assert (tmp_path/'loss-curves.png').is_file() and (tmp_path/'verification.json').is_file()
