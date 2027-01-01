from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import sphere_uniform_width as p
from experiments import train_sphere_uniform_width as u


def test_d9_map_and_initial_physical_gradient():
    torch=pytest.importorskip('torch')
    from scientific_variants.donut_tensor_d8 import bounded_local

    raw=torch.zeros(6,dtype=torch.float64,requires_grad=True)
    w0,origin,scale=u.width_coordinates(torch,raw)
    w=u.material(torch,raw,'D9')[0]
    direct=u.material(torch,raw,'Physical')[0]
    np.testing.assert_allclose(w.detach(),w0,atol=1e-15,rtol=0)
    torch.testing.assert_allclose(direct,w)
    gradients=[torch.autograd.grad(x.sum(),raw,retain_graph=True)[0][:2] for x in (w,direct)]
    for gradient in gradients:
        torch.testing.assert_allclose(gradient,scale)
    moved=raw.detach().clone()
    moved[:2]=torch.tensor([1.1,-.4])
    z=origin+moved[:2]
    np.testing.assert_allclose(u.material(torch,moved,'D9')[0].square(),
                               bounded_local(torch.diag(z)).diag(),atol=1e-15,rtol=0)


@pytest.mark.parametrize('arm',u.ARMS)
def test_projection_preserves_the_authored_axis_order(arm):
    torch=pytest.importorskip('torch')
    raw=torch.tensor([-90.,180.,.2,.2,.2,.2],dtype=torch.float64)
    u.project(torch,raw,arm)
    w,c,m=u.material(torch,raw,arm)
    assert abs(float(w[0]-w[1]))<=1e-15
    assert .04<=float(w[1])<=float(w[0])+1e-15<=1+1e-15
    assert torch.equal(raw[2:],torch.full_like(raw[2:],.2))
    if arm=='Physical':
        separate=torch.tensor([90.,-90.,.2,.2,.2,.2],dtype=torch.float64)
        u.project(torch,separate,arm)
        np.testing.assert_allclose(u.material(torch,separate,arm)[0],[1.,.04],atol=1e-15,rtol=0)


def test_actual_two_step_training_route_cpu(tmp_path):
    torch=pytest.importorskip('torch')

    class Shader:
        def shade_tensor(self,p,n,o,Q,frame,c,m,seed,training):
            return dict(linear_rgb=Q.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).to(c)*c+m,
                        diffuse_light=torch.ones_like(c),color=c,metal=m)
        def regularize_tensor(self,p,n,out):
            c,m=self.scalar_material(p+.02)
            return (c-out['color']).abs().sum(-1)+(m-out['metal']).abs().sum(-1),.002*c.mean(),.001*m.mean()

    renderer=SimpleNamespace(compute_rgb_loss=lambda self,x,y:((x-y).square().sum(-1)+.001).sqrt(),
                             compute_diffuse_light_regularization=lambda self,d:d.sum(-1)*0)
    val={k:torch.tensor(v,dtype=torch.float32).repeat(4,1) for k,v in
         zip(u.KEYS,([0,0,0],[0,0,1],[0,0,1],[1,0,0],[.51,.6,.7]))}
    histories=[]
    for arm in u.ARMS:
        folder=tmp_path/arm
        folder.mkdir()
        charge=[]
        audit=SimpleNamespace(step=lambda *unused:nullcontext())
        histories.append(u.run_arm(torch,Shader(),renderer,val,val,arm,folder,audit,charge.append,
                                   steps=2,batch=2,evaluations=(0,2)))
        assert charge==[4]*8+[2]*2+[4]*8
    for phase in range(2):
        np.testing.assert_allclose(histories[0][phase]['widths'],histories[1][phase]['widths'],atol=1e-9,rtol=0)
        assert histories[0][phase]['validation_RMSE']==histories[1][phase]['validation_RMSE']


def test_archived_training_input_isolates_director(tmp_path):
    path=p.ROOT/p.FREEZE
    if not path.exists():
        pytest.skip('Host freeze unavailable')
    f=p.frozen(path,p.g.digest(path))
    if not Path(f['baseline']['root']).exists():
        pytest.skip('Host acquisition unavailable')
    p.inputs(f,tmp_path)
    z=p.read_payload(f,tmp_path/'fit.npz')
    assert set(z)=={f'{group}_{key}' for group in ('fit','val') for key in u.KEYS}
    assert z['fit_axis'].shape==(2848,3) and z['val_axis'].shape==(32,3)
