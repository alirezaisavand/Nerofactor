"""Focused CPU fixtures for supervised geometry arithmetic and dispatch."""
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from audits.bear_gate31 import SIZE
from experiments import bear_normal_gate37 as gate, bear_normal_gate37_train as train
from experiments import bear_normal_gate37_targets as target
from infrastructure.signatures import SignatureError


def test_mixed_sdf_normal_and_neus_weight_derivatives():
    points = torch.tensor([[.2,.1,.5],[.7,.3,.4]],dtype=torch.float64,requires_grad=True)
    curvature = torch.tensor(.3,dtype=torch.float64,requires_grad=True)
    logits = torch.tensor([.1,-.4],dtype=torch.float64,requires_grad=True)
    inner = torch.tensor([[True,True]])
    truth = torch.tensor([[.6,0.,.8]],dtype=torch.float64)

    def value(k,l):
        sdf = points[:,2]+k*points[:,0].square()+.25*points[:,1].square()
        gradient, = torch.autograd.grad(sdf.sum(),points,create_graph=True)
        alpha = l.sigmoid()
        w = torch.stack((alpha[0],(1.-alpha[0])*alpha[1])).reshape(1,2)
        moment = train.foreground_moment(torch,gradient,inner,w)
        return train.angular_objective(torch,moment,w.sum(dim=1),truth,torch.tensor([True]))

    loss = value(curvature,logits)
    d_k,d_l = torch.autograd.grad(loss,(curvature,logits))
    assert abs(float(d_k))>.001 and bool((d_l.abs()>.001).all())
    assert torch.autograd.gradcheck(value,(curvature,logits),eps=1e-6,atol=1e-7,rtol=1e-5)


def test_signed_zero_support_and_anti_evasion():
    target_normal = torch.tensor([[0.,0.,1.]],dtype=torch.float64)
    yes,no = torch.tensor([True]),torch.tensor([False])
    a = torch.tensor([0.],dtype=torch.float64,requires_grad=True)
    m = torch.zeros(1,3,dtype=torch.float64,requires_grad=True)
    low = train.angular_objective(torch,m,a,target_normal,yes)
    assert low.item()==1.
    dm,da = torch.autograd.grad(low,(m,a))
    assert torch.isfinite(dm).all() and da.item()<0.
    a = torch.tensor([.8],dtype=torch.float64,requires_grad=True)
    pos = a[:,None]*target_normal
    aligned = train.angular_objective(torch,pos,a,target_normal,yes)
    opposed = train.angular_objective(torch,-pos,a,target_normal,yes)
    assert 0.<aligned.item()<opposed.item()<=1.
    invalid = train.angular_objective(torch,pos,a,torch.zeros_like(target_normal),no)
    assert invalid.item()==0. and torch.autograd.grad(invalid,a)[0].item()==0.
    w = torch.zeros((1,2))
    empty = train.foreground_moment(torch,None,torch.zeros((1,2),dtype=torch.bool),w)
    assert torch.equal(empty,torch.zeros((1,3)))


def test_legacy_ray_pixel_lookup_and_world_signs():
    K = torch.tensor([[[800.,2.,511.],[0.,750.,364.],[0.,0.,1.]],
                      [[670.,-1.,488.],[0.,710.,275.],[0.,0.,1.]]])
    h,w = SIZE
    pixels = torch.tensor([[0.,0.],[w-1.,h-1.],[31.,29.]])
    camera = torch.tensor([1,0,1])
    directions = torch.bmm(torch.inverse(K[camera]),torch.cat((pixels+.5,torch.ones(3,1)),1).unsqueeze(-1)).squeeze(-1)
    assert train.recover_pixels(torch,directions,camera,K).tolist()==[0,h*w-1,29*w+31]
    with pytest.raises(SignatureError,match='pixel center'):
        train.recover_pixels(torch,directions+.01,camera,K)
    R = torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
    assert train.world_targets(torch,torch.tensor([[1.,0.,0.]]),R).tolist()==[[0.,1.,0.]]


def test_bear_saved_normals_pack_and_recover_native_pixels(tmp_path):
    f = gate.plan(gate.digest(gate.ROOT/gate.FREEZE))
    inputs = target.bind(f)
    assert inputs['raster']==dict(height=1024,width=768)
    inventory = inputs['inventory']
    reuse = inputs['archive']['reused']
    assert len(reuse)==10
    selected = [i for i,row in enumerate(inventory) if str(row['camera']) in reuse][:2]
    rows = [inventory[i] for i in selected]
    fixture = dict(inputs,inventory=rows)
    target.write(tmp_path/'convention.json',dict(passed=True))
    target.pack(tmp_path,fixture,{},dict(passed=True))
    root = tmp_path/'training-targets'
    manifest = target.read(root/'targets.json')
    assert manifest['raster']==inputs['raster'] and manifest['images']==rows
    packed = train.packed_targets(root,manifest)
    with pytest.raises(SignatureError,match='height or width'):
        train.packed_targets(root,dict(manifest,raster=dict(height=768,width=1024)))
    with pytest.raises(SignatureError,match='height or width'):
        train.packed_targets(root,{k:v for k,v in manifest.items() if k!='raster'})

    calibration = Path(f['acquisition_root'])/'train/calibration.npz'
    with np.load(target.check(calibration,f['acquisition_files']['train/calibration.npz']),allow_pickle=False) as cal:
        assert list(zip(cal['filenames'][selected],cal['camera_ids'][selected]))==[
            (row['filename'],row['camera']) for row in rows]
        pose = cal['pose'][selected,:,:3].astype(np.float32)
        K = torch.from_numpy(cal['K'][selected].astype(np.float32))
    h,w = SIZE
    rc = np.array([[0,0],[0,w-1],[1,0],[h-1,0],[h-1,w-1],[511,w-1],[512,0],[427,313],[812,621]])
    rc = np.tile(rc,(2,1))
    camera = torch.arange(len(rows)).repeat_interleave(len(rc)//len(rows))
    image_points = torch.cat((torch.from_numpy(rc[:,::-1].copy()).float()+.5,torch.ones(len(rc),1)),1)
    # Native _construct_ray_batch multiplies row-vector homogeneous centers by K^-T.
    directions = torch.bmm(image_points.unsqueeze(1),K[camera].inverse().transpose(1,2)).squeeze(1)
    expected_pixels = rc[:,0]*w+rc[:,1]
    np.testing.assert_array_equal(train.recover_pixels(torch,directions,camera,K).numpy(),expected_pixels)
    got = train.lookup_targets(torch,packed,directions,camera,K)

    expected_raw,expected_valid,expected_world = [],[],[]
    for i,row in enumerate(rows):
        archive = reuse[str(row['camera'])]
        with np.load(target.check(Path(archive['path']),archive['file']),allow_pickle=False) as z:
            y,x = rc[camera.numpy()==i].T
            raw = z['normal_model'][y,x]
            expected_raw.extend(raw)
            expected_valid.extend(z['valid'][y,x])
            expected_world.extend(-raw @ pose[i])
    np.testing.assert_array_equal(got[:,:3].numpy(),expected_raw)
    np.testing.assert_array_equal(got[:,3].numpy().astype(bool),expected_valid)
    got_world = train.world_targets(torch,got[:,:3],torch.from_numpy(pose)[camera])
    np.testing.assert_allclose(got_world.numpy(),expected_world,rtol=0.,atol=2e-7)


def test_prediction_preflight_refuses_same_area_transposed_inputs(tmp_path,monkeypatch):
    from PIL import Image
    f = gate.plan(gate.digest(gate.ROOT/gate.FREEZE))
    h,w = SIZE
    name,_ = f['split']['train'][0]
    relative = f'train/rgb/{name}'
    wrong_rgb = tmp_path/relative
    wrong_rgb.parent.mkdir(parents=True)
    Image.new('RGB',(h,w)).save(wrong_rgb)
    bad = dict(f,acquisition_root=str(tmp_path),acquisition_files=dict(f['acquisition_files']))
    bad['acquisition_files'][relative] = target.item(wrong_rgb)
    with pytest.raises(SignatureError,match='raster width or height'):
        target.bind(bad)

    wrong_npz = tmp_path/'transposed.npz'
    np.savez_compressed(wrong_npz,normal_model=np.zeros((w,h,3),dtype=np.float32),
                        valid=np.zeros((w,h),dtype=bool))
    actual = target.read_normal_export
    def swapped_export(path,identity):
        return actual(wrong_npz,target.item(wrong_npz))
    monkeypatch.setattr(target,'read_normal_export',swapped_export)
    with pytest.raises(SignatureError,match='normal raster layout'):
        target.bind(f)


def test_verified_cat_inputs_and_fixed_convention_control():
    f = gate.plan(gate.digest(gate.ROOT/gate.FREEZE))['gate37']['inputs']
    data = {}
    for camera in target.CAMERAS:
        rgb,hit,n,_ = target.cat_input(f,camera)
        assert rgb.size==(128,128)
        data[camera]=(-n,hit,hit,n)
    assert target.witness_gate(data)['passed']
    bad = {c:(n*np.array([-1,1,1]),ok,hit,ref) for c,(n,ok,hit,ref) in data.items()}
    report = target.witness_gate(bad)
    assert not report['passed'] and not report['axes']['0/1']['passed']
    forged = {c:(n,np.zeros_like(ok),hit,ref) for c,(n,ok,hit,ref) in data.items()}
    assert not target.witness_gate(forged)['passed']


def test_gate37_freeze_and_projection():
    sha = gate.digest(gate.ROOT/gate.FREEZE)
    f = gate.plan(sha)
    prior = gate.read(gate.ROOT/gate.V1_FREEZE)
    assert f['gate37']['inputs']==dict(prior['inputs'],raster=train.RASTER)
    assert f['gate37']['training']==dict(prior['training'],protocol=gate.PROTOCOL)
    for key in ('predict_work','normal_work','convention','parent'):
        assert f['gate37'][key]==prior[key]
    assert f['updates_per_arm']==50000 and f['scheduler_end']==300000
    assert f['work']['geometry_train']['training_rays']==50000*512
    assert f['work']['geometry_train']['validation_rays']==50*256*192
    assert 'primary_rays' not in f['work']['geometry_extract']
    assert f['prefix']['original']==f['prefix']['guided']
    assert train.weight(999)==0 and train.weight(1000)==.005 and train.weight(20000)==0.
    assert train.comparable_receipt(dict(scheduler=dict(end_iter=300000),
        effective_trainer=dict(total_step=50000),effective_renderer=dict(total_step=50000)))['effective_trainer']['total_step']==300000
    for body in (train.geometry_train(),train.native_binding(),train.render_binding(gate.ROOT),gate.extraction_source()):
        compile(body,'gate37-fixture','exec')


@pytest.mark.parametrize('arm',gate.ARMS)
def test_generated_native_entry_scopes_variant_and_callbacks(tmp_path,monkeypatch,arm):
    from experiments import bell_nero_gate29, bell_nero_gate29_train
    from scientific_variants import geometry_background_opacity_v1 as opacity

    events = []
    renderer = SimpleNamespace()
    loss = SimpleNamespace(MaskLoss=type('MaskLoss',(),{'get_mask_weight':lambda self,step:.3}))
    network = ModuleType('network')
    network.renderer,network.loss = renderer,loss
    monkeypatch.setitem(sys.modules,'network',network)
    monkeypatch.setattr(train.full.parent,'staged_members',lambda *args:{})
    monkeypatch.setattr(train.full.parent,'FIT_CAMERAS',0)

    class Derivative:
        def test_step(self,index,step):
            return {'gt_depth':0,'gt_mask':0,'image':1}

    @contextmanager
    def select(_renderer,_observer):
        events.append('selected')
        yield Derivative
        events.append('restored')

    @contextmanager
    def owned(*args):
        yield

    class Observer:
        def __init__(self,*args):
            pass

    class Supervision:
        @contextmanager
        def bind(self,original,derivative):
            assert original is renderer.NeROShapeRenderer and derivative is Derivative
            events.append('prior')
            yield
            events.append('prior restored')

    def capture(src,namespace,*args,**kwargs):
        if not isinstance(src,str) or not src.startswith('def run('):
            return exec_builtin(src,namespace,*args,**kwargs)
        def fake_run(out,source,plan,r,torch,cfg,budget,progress):
            assert events==['selected','prior']
            assert cfg['total_step']==50000 and cfg['SDF_loss_weight']==3
            assert plan['splits']=={'train':[],'validation':['1484.jpg']}
            assert namespace['g'].LIMITS['validation_calls']==50 and namespace['HORIZON']==300000
            assert Derivative().test_step(0,0)=={'image':1}
            assert loss.MaskLoss().get_mask_weight(0)==pytest.approx(.1)
            r.update(mask_forward_calls=50000,checkpoint_loads=1)
        namespace['run']=fake_run

    monkeypatch.setattr(opacity,'select',select)
    monkeypatch.setattr(bell_nero_gate29,'owned_checkpoint_read',owned)
    monkeypatch.setattr(bell_nero_gate29_train,'texture_witness',lambda *a:None)
    renderer.NeROShapeRenderer = object
    exec_builtin = exec
    namespace=dict(vars(train.full.parent),G_UPDATES=50000,G_KEEP=train.KEEP,geometry_train=train.geometry_train,
        prefix=train.full.prefix,LegacyObserver=Observer,patch=train.patch,admit_prefix=None,STOP=train.STOP,
        HORIZON=train.HORIZON,NORMAL_PROBES=train.PROBES,supervision=Supervision(),charge=None,exec=capture)
    # Intercept only the lightweight trainer closure, leaving the actual outer binding executable.
    def intercept(code,scope):
        assert code.co_filename.endswith('bear_gate31_adapters.py')
        capture('def run(',scope)
    namespace['exec']=intercept
    exec(compile(train.native_binding(),'gate37-native-fixture','exec'),namespace)
    report={}
    plan=dict(acquisition_files={},split={'train':[],'validation':[('1484.jpg',49)]},study_arm=arm,
              initial_state_sha256='fixture',prefix_reference={'identity':{}})
    namespace['run_geometry'](tmp_path,Path('/fixture'),plan,report,SimpleNamespace(),{},None,None)
    assert events==['selected','prior','prior restored','restored']
    assert loss.MaskLoss().get_mask_weight(0)==.3


def test_actual_generated_render_core_returns_live_foreground_moment():
    # Use the pinned render body with two inner and one outer sample.
    class Surface:
        cfg = {'use_refscores':False}
        slope = torch.tensor(.3,requires_grad=True)
        density = torch.tensor(.6,requires_grad=True)
        outer_nerf = None
        sdf_network = SimpleNamespace(sdf=lambda p:p[:,:1])

        def compute_density_alpha(self,points,dists,dirs,outer):
            return torch.full_like(dists,.9),torch.zeros_like(points)

        def compute_sdf_alpha(self,points,dists,dirs,anneal,step):
            value = self.slope*points[:,2].square()+points[:,0]
            gradients, = torch.autograd.grad(value.sum(),points,create_graph=True)
            return self.density.sigmoid().expand_as(dists),gradients,points,torch.ones(1),value

        def color_network(self,points,normals,views,features,poses,step):
            return torch.zeros_like(points),{},points,points

        def get_curvature_loss(self,points,gradients):
            return gradients[:,0]*0.

        def binary_cross_entropy(self,probability,target):
            return probability*0.

        def compute_occ_loss(self,*args):
            return torch.zeros(1)

    ns = dict(torch=torch,F=torch.nn.functional,normal_weight=train.weight,foreground_moment=train.foreground_moment)
    exec(compile(train.render_binding(gate.ROOT),'gate37-cpu-render-fixture','exec'),ns)
    r = Surface()
    origin = torch.tensor([[0.,0.,0.]],requires_grad=True)
    direction = torch.tensor([[0.,0.,1.]])
    depth = torch.tensor([[.1,.3,.9]])
    pose = torch.zeros((1,3,4))
    before = ns['render_core'](r,origin,direction,depth,pose,step=999)
    after = ns['render_core'](r,origin,direction,depth,pose,step=1000)
    assert 'gate37_moment' not in before
    assert torch.equal(before['fg_acc'],after['fg_acc'])
    assert after['acc'].item()>after['fg_acc'].item()
    loss = train.angular_objective(torch,after['gate37_moment'],after['fg_acc'],
                                   torch.tensor([[1.,0.,0.]]),torch.tensor([True]))
    values = torch.autograd.grad(loss,(r.slope,r.density))
    assert all(torch.isfinite(v) and abs(v.item())>1e-4 for v in values)
