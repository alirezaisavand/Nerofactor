"""Focused CPU fixtures. No native phases, real checkpoint loads, or data generation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks import sphere_nero_baseline as b
from experiments import sphere_nero, sphere_nero_observation as obs
from experiments.run_sphere_nero_baseline import native_entry, owned_reads
from experiments.score_sphere_nero import cast, divergence, pixel_metrics, scene, score_surface


class StubTorch:
    def __init__(self):
        self.reads=[]
        self.cuda=SimpleNamespace(get_rng_state=lambda: self.get_rng_state())

    def load(self,stream,**kwargs):
        self.reads.append(stream.name)
        return stream.read()

    def get_rng_state(self):
        return SimpleNamespace(numpy=lambda:np.arange(32,dtype=np.uint8))


def test_checkpoints():
    """Exercise the actual window wrapper on bytes, without pickle."""
    from infrastructure.signatures import SignatureError
    for phase,cap in [('train',1),('evaluate',3)]:
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'owned'
            path.write_bytes(b'fixture')
            torch=StubTorch()
            report={'checkpoint_loads':0}
            with owned_reads(torch,report,phase):
                for index in range(cap+1):
                    report['checkpoint_window']=str(path)
                    with path.open('rb') as stream:
                        try:
                            assert torch.load(stream,map_location='cpu')==b'fixture'
                        except SignatureError:
                            assert index==cap
                        else:
                            assert index<cap
            assert len(torch.reads)==report['checkpoint_loads']==cap


def test_ledger():
    import hashlib
    from infrastructure.signatures import SignatureError
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        path=root/'hashes'
        with path.open('wb') as stream:
            ledger=obs.RayLedger(root,stream,StubTorch(),dict(updates=2,shuffle_permutations=2))
            reverse=np.arange(2047,-1,-1,dtype='i8')
            p=SimpleNamespace(device=SimpleNamespace(type='cpu'),numpy=lambda:reverse)
            ledger.permutation(p)
            ledger.sample(0,512,0)
            ledger.permutation(p)
            ledger.sample(512,512,1)
            try:
                ledger.sample(1024,512,2)
            except SignatureError:
                pass
            else:
                raise AssertionError('Unfrozen update observed')
        raw=path.read_bytes()
        assert len(raw)==192
        assert raw[:32]==hashlib.sha256(reverse[:512].astype('<i4')).digest()
        assert raw[96:128]==hashlib.sha256(np.arange(512,1024,dtype='<i4')).digest()
        a=np.frombuffer(raw,dtype=np.uint8).reshape(2,3,32)
        assert divergence(a[:,1],a[:,2])['differing_updates']==0
        assert divergence(a[:,0],a[:,2])['first_update']==1


def test_native_observation():
    import torch
    from unittest.mock import patch
    from scientific_variants.geometry_appearance_gate27 import source_definitions
    source=Path('/home/isavand/paper/evidence/nero-stage1-source-WHGIj1rs')
    renderer=source_definitions(source/'network/renderer.py',{'NeROShapeRenderer'},
                                dict(nn=torch.nn,torch=torch))
    loss=source_definitions(source/'network/loss.py',{'Loss','InitSDFRegLoss'},
                            dict(np=np,torch=torch)).InitSDFRegLoss
    cls=renderer.NeROShapeRenderer
    real=cls.train_step
    rng=StubTorch()
    rng.no_grad=torch.no_grad
    rng.norm=torch.norm
    rng.clamp=torch.clamp
    with TemporaryDirectory() as tmp, patch.object(torch.Tensor,'cuda',lambda x:x):
        net=object.__new__(cls)
        net.cfg={'train_ray_num':512}
        net.is_nerf=False
        net.train_batch={'rgbs':torch.arange(2048)[:,None],'idxs':torch.zeros((2048,1))}
        net.tbn=2048
        net.train_poses=torch.zeros(1,3,4)
        net._process_ray_batch=lambda batch,poses:(batch['rgbs'],None,None,None,None)
        net.get_anneal_val=lambda step:0.
        net.render=lambda *xs,**kw:{'ray_rgb':xs[0]}
        net.compute_rgb_loss=lambda predicted,target:(predicted-target).float().abs().mean()
        report={}
        torch.manual_seed(6033)
        with obs.observe(renderer,loss,Path(tmp),rng,dict(shuffle_permutations=1,updates=1),report):
            net._shuffle_train_batch()
            assert int(net.train_step(0)['loss_rgb'])==0
            values={'sdf_pts':torch.tensor([[0.,0.,0.],[1.1,0.,0.]]),'sdf_vals':torch.tensor([0.,0.])}
            loss({})(values,{'step':0},0)
        assert report=={'observed_ray_batches':1,'observed_shuffles':1} and cls.train_step is real
        assert (Path(tmp)/'ray-and-rng.sha256').stat().st_size==96


def test_dispatch():
    # Compile the real generated boundaries. Verify the native entry passes the
    # selected arm's manifest and scopes the only deserialize path.
    assert 'owned_reads' in native_entry().__code__.co_names
    assert 'observe' in sphere_nero.trainer().__code__.co_names
    assert sphere_nero.chunk('validation',{'ray_counts':{'validation':72704}})==196
    source=Path(b.ROOT/'experiments/run_sphere_nero_baseline.sh').read_text()
    assert source.count('dst=/inputs/training,readonly')==2
    assert 'dst=/inputs/oracle' not in source and 'cpu_phase pair 3600' in source
    f=b.proposal()
    args=SimpleNamespace(arm='N-A',commit='fixture',freeze_sha256='freeze',authorization_sha256='approval')
    ctx=b.context(f,args,'train')
    assert ctx['arm']=='N-A' and ctx['acquisition_seal']==b.SEAL
    assert b.authorization(f,args.commit,args.freeze_sha256)['owned_cpu_checkpoint_steps_per_arm']==[1000,*b.STEPS]
    # Historical V1 acquisition roots have swapped semantics. A new baseline
    # must now reject them even though their frozen byte identities match.
    from infrastructure.signatures import SignatureError
    try:
        b.preflight(f)
    except SignatureError as exc:
        assert 'fitting roots do not match their declared material roles' in str(exc)
    else:
        raise AssertionError('Admitted swapped Sphere fitting roots')


def test_mesh():
    import open3d as o3d
    vertices=np.array([[0,0,1],[1,0,1],[0,1,1]],dtype=np.float32)
    t=np.array([[0,1,2]])
    rays=np.array([[.1,.1,0,0,0,1],[1,1,0,0,0,1]],dtype=np.float32)
    original,_=scene(o3d,vertices,t,1)
    changed,_=scene(o3d,vertices+[0,0,.125],t[:,::-1],1)
    row=pixel_metrics(cast(original,rays,o3d,1),cast(changed,rays,o3d,1),np.ones(2))
    assert row['IoU']==1 and np.isclose(row['axial_signed']['mean'],.125,atol=1e-6)
    assert row['above_90']==1
    empty=pixel_metrics(cast(original,rays,o3d,1),cast(None,rays,o3d,1),np.ones(2))
    assert empty['IoU']==0 and empty['precision'] is None
    scores=score_surface(np.array([.01,.02]),np.array([.02,.03]),2.,[.01])
    assert np.isclose(scores['E'],.01) and scores['fscore']['0.01']['F']==2/3


if __name__=='__main__':
    for test in (test_checkpoints,test_ledger,test_mesh,test_native_observation,test_dispatch):
        test()
        print(test.__name__, 'passed',flush=True)
