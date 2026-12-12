"""Focused source, objective and execution-boundary regressions on CPU stand-ins."""
import ast
from contextlib import contextmanager
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from benchmarks.bell_nero_gate29 import item, read, write
from experiments import analyze_bear_regularization_gate35 as score
from experiments import bear_regularization_gate35 as gate
from experiments import bear_regularization_gate35_train as train
from infrastructure.signatures import SignatureError
from test_bear_initialization_gate32 import pinned_losses


def frozen():
    return gate.plan(gate.digest(gate.ROOT/gate.FREEZE))


def test_auth_and_collapsed_mounts(tmp_path):
    f = frozen()
    auth = gate.authorization(f,'fixture',gate.digest(gate.ROOT/gate.FREEZE))
    assert list(auth['owned_cpu_checkpoint_reads'].values()) == [[1000],[150000],[1000],[150000]]
    assert auth['phase_order'] == ['strong-train','strong-extract','zero-train','zero-extract','verify']
    assert auth['scheduler_end'] == 300000 and auth['updates_per_arm'] == 150000
    assert auth['historical_checkpoint_reads'] == auth['continuation_updates'] == 0
    assert auth['diagnostics']['additional_forwards'] == 0
    gate.stage(f,tmp_path)
    for arm in train.ARMS:
        mount = tmp_path/f'{arm}-prefix-input'
        assert [p.name for p in mount.iterdir()] == ['receipt.json']
        assert item(mount/'receipt.json') == f['control']['receipt']
    source = tmp_path/'runtime-source'
    assert (source/gate.FREEZE).exists() and (source/gate.screen.FREEZE).exists()
    assert not list(source.rglob('*.pth'))
    with patch.object(gate,'ROOT',source), patch.object(gate.screen,'ROOT',source), patch.object(gate.full,'ROOT',source):
        assert gate.plan(auth['freeze_sha256']) == f
    path = tmp_path/'auth.json'
    write(path,dict(auth, factors={}))
    with pytest.raises(SignatureError, match='Exact Gate 35'):
        gate.approval(f,SimpleNamespace(commit='fixture',freeze_sha256=auth['freeze_sha256'],
                                       authorization_sha256=gate.digest(path)),path)


def test_only_stability_strength_or_curvature_weight_changes():
    torch = pytest.importorskip('torch')
    losses = pinned_losses()
    values = dict(sdf_pts=torch.tensor([[.05,0.,0.],[1.1,0.,0.]]),
                  sdf_vals=torch.tensor([-.04,-.03],requires_grad=True))
    for step in (0,500,501,749,999,1000,150000):
        a = losses.InitSDFRegLoss(dict(SDF_loss_weight=3))(values,{},step)
        c = losses.InitSDFRegLoss(dict(SDF_loss_weight=10))(values,{},step)
        assert a.keys() == c.keys()
        for name in a:
            torch.testing.assert_close(c[name],a[name]*(10/3))
        sample = dict(loss_curv=values['sdf_vals'].abs().mean())
        raw = sample['loss_curv']
        on = losses.CurvLoss({})(sample,{},step)['loss_curv']
        with patch.object(losses.CurvLoss,'get_curvature_weight',train.zero_curvature):
            off = losses.CurvLoss({})(sample,{},step)['loss_curv']
        torch.testing.assert_close(on,raw.reshape(1)*.001)
        assert float(off.detach()) == 0.
        assert torch.autograd.grad(off,values['sdf_vals'],retain_graph=True)[0].count_nonzero() == 0
        assert torch.autograd.grad(raw,values['sdf_vals'],retain_graph=True)[0].count_nonzero() == 2


def curvature_body(torch):
    from torch.nn import functional as F
    path = gate.ROOT/'scientific_sources/geometry_g/network/renderer.py'
    source = path.read_text()
    function = next(n for n in ast.walk(ast.parse(source))
                    if isinstance(n,ast.FunctionDef) and n.name=='get_curvature_loss')
    ns = dict(torch=torch,F=F,np=np)
    code = textwrap.dedent(''.join(source.splitlines(keepends=True)[function.lineno-1:function.end_lineno]))
    exec(compile('\n'*(function.lineno-1)+code,str(path),'exec'),ns)
    return ns['get_curvature_loss']


@pytest.mark.parametrize('n', (3,4))
def test_native_curvature_capture_preserves_rng_values_and_gradients(n):
    torch = pytest.importorskip('torch')
    fn = curvature_body(torch)
    class Base:
        get_curvature_loss = fn

    class Derivative(Base):
        def compute_sdf_alpha(self,p):
            return p, p[:,0]

        def train_step(self,step):
            x = self.points
            self.compute_sdf_alpha(x)
            return dict(loss_curv=self.get_curvature_loss(x,self.initial).mean())

    report = {'curvature_forward':[]}
    charged = []
    observer = train.Observer(None,report,torch,{},dict(study_arm='zero',prefix_reference={},initial_state_sha256='fixture'),
                              lambda k,n:charged.append((k,n)))
    net = Derivative()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        net.points = torch.tensor([[.003,0.,0.],[.06,0.,0.],[.15,0.,0.],[.004,0.,0.]][:n],requires_grad=True)
        # A differentiable toy vector function creates both saturated and unsaturated dot products.
        net.sdf_network = SimpleNamespace(gradient=lambda p:torch.stack(
            (torch.ones_like(p[:,0]),torch.where(p[:,0]>.01,100.*p[:,1],0.),100.*p[:,2]),dim=1))
        net.initial = net.sdf_network.gradient(net.points)
        before = torch.get_rng_state()
        baseline = net.train_step(0)['loss_curv']
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(before)
        with observer.observe_forward(Base,Derivative):
            measured = net.train_step(0)['loss_curv']
        assert torch.equal(torch.get_rng_state(),expected_rng)
        torch.testing.assert_close(measured,baseline,atol=0,rtol=0)
        a,b = (torch.autograd.grad(loss,net.points,retain_graph=True)[0] for loss in (measured,baseline))
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert charged == [('curvature_sample_slots',n)]
    row = report['curvature_forward'][0]
    assert row['near']==n-2 and row['off']==2
    assert row['locally_gradient_eligible']+row['high_saturation']+row['low_saturation']==n
    assert row['cross_axis']==(0 if n==3 else 1)
    if n==4:
        assert max(row['tangent_displacement']['p0_p50_p95_p99_max']) < 1.001e-4
    assert Derivative.get_curvature_loss is fn and not observer.enabled


@pytest.mark.parametrize('arm', tuple(train.ARMS))
@pytest.mark.parametrize('aborted', (False,True))
def test_actual_native_binding_scopes_hooks_and_coefficients(tmp_path,monkeypatch,arm,aborted):
    from experiments import bell_geometry_gate10_train_v1 as original

    torch_cpu = pytest.importorskip('torch')
    loss = pinned_losses()
    original_stability = loss.InitSDFRegLoss.__call__
    original_curvature = loss.CurvLoss.get_curvature_weight
    original_mask = loss.MaskLoss.get_mask_weight
    events = []

    class Renderer:
        get_curvature_loss = curvature_body(torch_cpu)
        def __init__(self):
            self._shuffle_train_batch()
        def _shuffle_train_batch(self):
            events.append('shuffle')
        def compute_sdf_alpha(self,*args):
            raise AssertionError('CPU binding fixture must not render')
        def test_step(self,index,step):
            return dict(gt_depth=None,gt_mask=None,step=step)

    class Loader:
        dataset=SimpleNamespace(is_train=True)
        def __iter__(self):
            return iter([0])

    def forbidden_load(*args,**kwargs):
        pytest.fail('CPU binding fixture must not load checkpoints')

    loader_iter = Loader.__iter__
    torch = SimpleNamespace(utils=SimpleNamespace(data=SimpleNamespace(DataLoader=Loader)),
                            get_rng_state=lambda:SimpleNamespace(clone=lambda:'fixture'),load=forbidden_load)
    renderer = SimpleNamespace(NeROShapeRenderer=Renderer,name2renderer={'shape':Renderer})
    monkeypatch.setitem(sys.modules,'network',SimpleNamespace(renderer=renderer,loss=loss))
    data = {}
    monkeypatch.setattr(train.screen.full.parent,'staged_members',lambda *args:data)
    f = dict(study_arm=arm,prefix_reference={},diagnostics=dict(per_arm={arm:{}}),prefix_work={},
             acquisition_files={},initial_state_sha256='fixture',
             split=dict(train=[(str(i),i) for i in range(86)],validation=[('1484.jpg',49)]))

    def exercise(ns,out,source,f,receipt,t,cfg,budget,progress):
        derivative = renderer.name2renderer['shape']
        assert derivative is not Renderer and t is torch and source==tmp_path/'source' and out==tmp_path
        assert ns['g'].STEP==150000 and ns['HORIZON']==300000 and ns['g'].LIMITS['validation_calls']==150
        assert ns['LATE']==train.LATE and ns['g'].read_staged(f,Path('/inputs/training')) is data
        assert f['splits']['train']==[str(i) for i in range(86)]
        assert cfg['SDF_loss_weight']==train.ARMS[arm]['stability'] and cfg['total_step']==150000
        assert loss.CurvLoss(cfg).get_curvature_weight(149999)==train.ARMS[arm]['curvature']
        assert loss.InitSDFRegLoss.__call__ is original_stability
        assert loss.MaskLoss(cfg).get_mask_weight(0)==pytest.approx(.1)
        assert derivative.get_curvature_loss is not Renderer.get_curvature_loss
        assert derivative().test_step(0,999)==dict(step=999)
        assert list(Loader())==[0] and ns['state'].loader_cpu=='fixture'
        assert ns['state'].before==ns['state'].after==['fixture']
        assert torch.load is not forbidden_load and (budget,progress)==('budget','progress')
        if aborted:
            raise RuntimeError('binding fixture abort')
        receipt.update(mask_forward_calls=150000,checkpoint_loads=1,prefix_gate={'passed':True},
                       stability_rows=1000,paired_v2_reverse_sweeps=0,continuation={'fixture':True},
                       curvature_forward=[dict(step=s) for s in train.CURVATURE_STEPS],
                       late_probes=[dict(step=s) for s in train.LATE])
        (out/train.legacy.LEDGER).touch()

    monkeypatch.setattr(original,'exercise',exercise,raising=False)
    monkeypatch.setattr(train,'geometry_train',lambda:'def run(*args):\n    exercise(globals(),*args)\n')
    args = (tmp_path,tmp_path/'source',f,{},torch,{},'budget','progress')
    if aborted:
        with pytest.raises(RuntimeError,match='binding fixture abort'):
            train.run_geometry(*args)
    else:
        train.run_geometry(*args)
    assert events == ['shuffle']
    assert renderer.name2renderer['shape'] is Renderer and Loader.__iter__ is loader_iter
    assert loss.CurvLoss.get_curvature_weight is original_curvature and loss.MaskLoss.get_mask_weight is original_mask
    assert torch.load is forbidden_load


def test_zero_curvature_is_excluded_from_actual_prefix_gradient_sum(tmp_path):
    torch = pytest.importorskip('torch')
    p = torch.tensor(.4,requires_grad=True)
    vals = p.expand(2)
    output = dict(sdf_pts=torch.tensor([[.05,0.,0.],[1.1,0.,0.]]),sdf_vals=vals,
                  loss_rgb=vals.square(),gradient_error=vals.square(),loss_curv=p.square(),
                  loss_opacity=p.abs(),fg_acc=vals)
    mask = torch.tensor([1.,0.])
    loss = pinned_losses()
    stability = loss.InitSDFRegLoss({})(output,{},0)
    log = dict(stability,loss_rgb=p.square(),loss_eikonal=p.square(),loss_curv=p.square()*0.,
               loss_opacity=p.abs(),loss_mask=((1-p)+p)/2,loss_occ=torch.zeros(1))
    receipt = dict(stability_rows=0,stability_logging_wall_seconds=0.,study_arm='zero',
                   raw_curvature_reverse_sweeps=0,shared_sdf_parameter_names=['p'])
    obs = train.Observer(tmp_path,receipt,torch,{},dict(study_arm='zero',prefix_reference={},initial_state_sha256='f'),
                         lambda *args:None)
    obs.parameters = (p,)
    obs.weights = {key:lambda step:1. for key in train.legacy.TERM_ORDER}
    obs.weights.update(curvature=lambda s:0., inner=lambda s:3., outer=lambda s:3.)
    net = SimpleNamespace(train_batch_i=512,train_batch={'masks':mask.repeat(256)})
    t = SimpleNamespace(network=net)
    total = sum(v.mean() for v in log.values())
    with patch.object(torch.cuda,'get_rng_state',torch.get_rng_state):
        obs.before(t,dict(step=0,outputs=dict(output,fg_acc=vals.repeat(256)),log_info=log,loss=total,lr=0.))
    total.backward()
    obs.check_total(t,0)
    row = obs.pending[0]
    assert row['passed'] and 'curvature' not in row['objective_gradient_terms']
    assert row['terms']['curvature']['gradient_norm'] == pytest.approx(.8)
    assert row['terms']['curvature']['weighted_gradient_norm'] == 0.


def test_pairwise_profile_domains_use_each_treatments_own_support(tmp_path,monkeypatch):
    f = dict(regional=dict(x_mm=[0,4,8,12,16],y_mm=[0,4,8,12,16],origin_z=1.25,relief_radius_cells=1),
             offline=dict(tray_profile_rays=125))
    skips = {'scan':[], 'original':[], 'strong':[0], 'zero':[1], 'gate31':[2]}
    def visible(key,tape):
        depth = np.full(len(tape),1.)
        depth[skips[key]] = np.inf
        normal = np.zeros((len(tape),3))
        normal[:,2] = 1. if key=='scan' else -1.
        return depth,normal
    def region(x,n,s):
        masks = {k:s.copy() for k in ('tray_floor','tray_rim','tray_inner_walls')}
        return masks
    monkeypatch.setattr(score.full,'visible',visible)
    monkeypatch.setattr(score.full,'region_masks',region)
    result,used = score.tray_scores(f,{k:k for k in skips},tmp_path)
    assert used==125
    assert result['original']['all_methods']['floor']['common']==22
    for key,method in [('A_C_common','strong'),('A_D_common','zero')]:
        assert result['original'][key]['floor']['common']==result[method][key]['floor']['common']==24
    assert set(score.primary_tray(result))=={'A_C_common','A_D_common'}


def test_file_verifier_entry_binds_results_and_budget(tmp_path,monkeypatch):
    # Tiny file fixtures exercise the real comparison writer without tracing rays or importing scientific models.
    batch = tmp_path/'run'
    archive = tmp_path/'archive'
    context = tmp_path/'context'
    for p in (batch,archive,context,archive/'comparison',archive/'original-extract'):
        p.mkdir()
    (batch/'image-id.txt').write_text('cpu-fixture\n')
    r = dict(last_validation={'native_PSNR':18.5},probes=[],stability_ledger={},work={},wall_seconds=1.,
             continuation={},inventory={},material_handoff={},geometry={'topology_after':{},'mesh':{}})
    write(archive/'original-extract/receipt.json',r)
    write(context/'gate31.json',r)
    (context/'validation.csv').write_text('step,psnr,ssim\n300000,18.5,0.5\n')
    np.savez(archive/'comparison/surface-distances.npz',original_to_scan=[.1],scan_to_original=[.2])
    rows = [dict(step=150000,psnr=18.5,ssim=.5)]
    prior = dict(validation={'original':rows},held={'pooled':{'continuous':{}}},
                 tray={'continuous':{'own':{}}},bidirectional_surface={'continuous':{},'gate31':{}},
                 topology={'continuous':{},'gate31':{}})
    monkeypatch.setattr(gate,'archived_control',lambda f,deep=False:(archive,r,prior))
    monkeypatch.setattr(score.full,'context_inputs',lambda f:context)
    monkeypatch.setattr(score.full,'ROOT',tmp_path)
    monkeypatch.setattr(score,'check',lambda path,i:path)
    monkeypatch.setattr(score.full,'metric_scene',lambda path:(path,None,None))
    monkeypatch.setattr(score.full,'area_samples',lambda v,t,n:np.zeros((n,3)))
    monkeypatch.setattr(score.full,'distance',lambda scene,pts:np.zeros(len(pts)))
    monkeypatch.setattr(score,'item',lambda path:{'fixture':path.name})
    monkeypatch.setattr(score.screen,'validation_rows',lambda path:rows)
    monkeypatch.setattr(train.screen.full,'load_ledger',lambda path:[])
    monkeypatch.setattr(score,'snapshot_series',lambda *args:{})
    monkeypatch.setattr(score,'ray_agreement',lambda *args:{'fixture':True})
    monkeypatch.setattr(score,'checked_arm',lambda f,a,b,k,c:(b/f'{k}-train',r,r,b/f'{k}.ply',{}))
    monkeypatch.setattr(score,'held_scores',lambda f,s,c,o:({'scored':list(s)},0))
    monkeypatch.setattr(score,'tray_scores',lambda f,s,o:({},0))
    monkeypatch.setattr(score,'primary_tray',lambda tray:{})
    monkeypatch.setattr(score,'figures',lambda *args:None)
    f = dict(protocol='gate35-fixture',image='cpu-fixture',control={},reference_path=str(tmp_path/'scan'),reference={},
             context=dict(extraction={'path':'context/gate31.json'},mesh_path=str(tmp_path/'gate31.ply'),
                          validation={'path':'context/validation.csv'}),
             offline=dict(surface_samples_per_mesh=1,distance_queries=4))
    args = SimpleNamespace(commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
    score.verify(f,args,batch)
    result = read(batch/'comparison/analysis.json')
    assert result['held']['scored']==['original','strong','zero']
    assert set(result['context'])=={'B_150k','Gate31_300k'}
    assert result['work']['distance_queries']==4
    assert read(batch/'verification.json')['status']=='complete'


def test_treatment_admission_rechecks_invariants_without_checkpoint_match():
    f = frozen()
    _,a,_ = gate.archived_control(f)
    c = dict(a, effective_trainer=dict(a['effective_trainer'],SDF_loss_weight=10),
             effective_renderer=dict(a['effective_renderer'],SDF_loss_weight=10),
             endpoint_network_sha256='different trajectory')
    matches = train.settings_matches(c,a,'strong')
    assert all(matches.values())
    c['initial_agreement'] = matches
    assert train.prefix_gate(c,f['control'])['passed']
    c['effective_trainer']['total_step'] = 300000
    assert not train.settings_matches(c,a,'strong')['effective_trainer']


@pytest.mark.parametrize('phase', gate.PHASES)
def test_native_dispatch_uses_shared_control_and_150k_endpoint(monkeypatch, phase):
    import inspect
    from experiments import bear_gate31_native as body
    from experiments import bell_illumination_reference_gate15 as runtime

    f = frozen()
    original = body.geometry_endpoint
    arm,suffix = phase.split('-')
    monkeypatch.setattr(gate,'approval',lambda *args:None)
    monkeypatch.setattr(runtime,'validate_runtime',lambda inputs:None)
    def run(plan,args,authorize):
        assert plan['study_arm']==arm and plan['prefix_reference']==f['control']
        assert args.phase==('geometry_train' if suffix=='train' else 'geometry_extract')
        endpoint = inspect.getclosurevars(body.geometry_endpoint).nonlocals['endpoint']
        assert endpoint.__globals__['STOP']==150000 and body.run_geometry is train.run_geometry
        authorize(plan,args,None)
    monkeypatch.setattr(gate.full.parent,'native',run)
    gate.native(f,SimpleNamespace(phase=phase))
    assert body.geometry_endpoint is original
