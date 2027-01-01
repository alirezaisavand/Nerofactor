import ast
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import run_smoothcylinder_normal as p
from experiments import smoothcylinder_normal_prior as prior
from experiments import smoothcylinder_normal_train as t


def test_orientation_only_gradient_and_schedule():
    torch=pytest.importorskip('torch')
    g=torch.tensor([[1.,.2,0],[1.,.3,0]],requires_grad=True)
    alpha=torch.tensor([[.6,.3],[.2,.1]],requires_grad=True)
    v,m=t.moment(torch,g,torch.tensor([[True,False],[False,True]]),alpha)
    loss,used=t.angular(torch,v,m,torch.tensor([[0.,1.,0],[1.,0.,0]]),torch.tensor([True,False]))
    grad,adjoint=torch.autograd.grad(loss,(g,alpha),allow_unused=True)
    assert used.tolist()==[True,False] and adjoint is None
    assert grad[0].norm()>0 and torch.all(grad[1]==0)
    assert t.weight(999)==0 and t.weight(1000)==.005 and 0<t.weight(19999)<.005 and t.weight(20000)==0


def test_calibrated_row_major_pixel_recovery():
    torch=pytest.importorskip('torch')
    audit=p.g.read(p.ROOT/p.transfer.AUDIT)
    import json
    cameras=json.loads(p.transfer.camera_transport(audit)[0])
    keys=list(p.transfer.pair.FIT[:2])
    K=torch.as_tensor(np.stack([cameras[str(i)][1] for i in keys]),dtype=torch.float32)
    xy=torch.tensor([[0,0],[1079,0],[0,1],[1079,1079],[653,388]],dtype=torch.float32)
    camera=torch.tensor([0,1,0,1,1])
    expected=torch.cat((xy+.5,torch.ones((len(xy),1))),dim=1)
    dirs=torch.bmm(torch.inverse(K[camera]),expected.unsqueeze(-1)).squeeze(-1)
    got=t.pixels(torch,dirs,camera,K)
    assert torch.equal(got,xy[:,0].long()+1080*xy[:,1].long())


def test_reliability_requires_both_regions_and_adequate_coverage():
    good=dict(reference=5000,count=4900,coverage=.98,median=9.,p90=28.)
    rows={str(i):dict(top_cap=dict(good),sidewall=dict(good)) for i in range(12)}
    assert prior.decision(rows)[0]
    for i in range(3):
        rows[str(i)]['top_cap'].update(coverage=.7)
    assert not prior.decision(rows)[0]


def test_actual_native_bindings_compile():
    dispatcher=p.native_entry()
    assert dispatcher.__name__=='native' and t.generated().__name__=='run'
    torch=pytest.importorskip('torch')
    restore=torch.load
    for phase in ('train','evaluate'):
        with dispatcher.__globals__['owned_reads'](torch,{},phase):
            assert torch.load is not restore
        assert torch.load is restore
    f=p.g.read(p.ROOT/p.transfer.FREEZE)
    official=Path(f['official_root'])/'network/renderer.py'
    if not official.exists():
        pytest.skip('Host official source unavailable')
    src=official.read_text()
    cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='NeROShapeRenderer')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='render_core')
    import textwrap,linecache
    extract=textwrap.dedent(''.join(src.splitlines(keepends=True)[method.lineno-1:method.end_lineno]))
    name='<smoothcylinder-official-render-fixture>'
    linecache.cache[name]=(len(extract),None,extract.splitlines(keepends=True),name)
    ns={}
    exec(compile(extract,name,'exec'),ns)
    candidate=t.render_binding(ns['render_core'],None)
    assert 'orientation_moment' in candidate.__code__.co_consts


def test_launcher_gates_training_and_mounts_target_only():
    launcher=p.launcher()
    subprocess.run(['bash','-n'],input=launcher,text=True,check=True)
    assert launcher.index('cpu_phase admit 1800')<launcher.index('launch T-A train')
    assert 'if test ! -f "$out/orientation/targets.json"; then' in launcher
    assert 'launch N-A train' not in launcher and 'dst=/inputs/orientation,readonly' in launcher
    assert 'dst=/inputs/depth' not in launcher and 'for arm in T-A; do' in launcher
