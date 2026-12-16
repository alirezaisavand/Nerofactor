"""Small CPU fixtures for the real representation, renderer and dispatch boundaries."""
from pathlib import Path
import json
import inspect
import math
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks import sphere_native_pilot as pilot
from experiments import run_sphere_native_pilot as cli
from experiments import sphere_native_pilot_probe as probe
from experiments import sphere_native_pilot_score as score
from experiments import sphere_native_pilot_train as train
from scientific_variants import sphere_anchored_moments as anchored
from scientific_variants import geometry_appearance_gate27 as fixture
from scientific_variants import sphere_native_learned_v2 as native
from scientific_variants.sphere_v2_real import NativeMoments, bounded_local


class PilotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        info=pilot.ROOT/'docs/results/anisotropic_geometry/learned-transfer-v1/native-preparation.json'
        cls.weights, cls.table, cls.rotation=native.read_assets(json.loads(info.read_text())['assets'])

    def test_real_v2_equivalence_and_hessian(self):
        with patch.object(anchored.base,'fixed_rotation',lambda:self.rotation.copy()):
            original=anchored.AnchoredMoments(anchored.ScalarAnchor(**self.table)).double()
            candidate=NativeMoments(anchored.ScalarAnchor(**self.table)).double()
        state={k:torch.from_numpy(v) for k,v in self.weights.items()}
        for model in (original,candidate):
            model.map.load_state_dict(state,strict=True)
        generator=torch.Generator().manual_seed(6033)
        raw=torch.randn(24,9,generator=generator,dtype=torch.double)
        raw[0,:3]=raw.new_tensor([0.,0.,1.])
        raw[0,3:]=0
        raw[1,3:]=0
        raw.requires_grad_()
        views=F.normalize(raw.detach()[:,:3]+raw.new_tensor([.3,-.1,.3]),dim=1)
        def value(model, physical):
            n=F.normalize(raw[:,:3],dim=1)
            u=anchored.base.spd.frame(n)
            q=physical(raw[:,3:],u,1)
            values=model.physical(n,views,q,u)
            output=torch.cat(values,-1)
            adjoint=torch.autograd.grad(output.square().sum(),raw,create_graph=True)[0]
            return output,adjoint
        b,jb=value(candidate,native.bandwidth)
        if torch.__version__.startswith('1.8.'):
            with self.assertRaisesRegex(RuntimeError,'complex dtype'):
                value(original,anchored.base.bandwidth)
            adjoint=jb.detach()
            direction=torch.randn(raw.shape,generator=generator,dtype=raw.dtype)
            base=raw.detach().clone()
            with torch.no_grad():
                raw.copy_(base+1e-6*direction)
            pos,_=value(candidate,native.bandwidth)
            with torch.no_grad():
                raw.copy_(base-1e-6*direction)
            neg,_=value(candidate,native.bandwidth)
            fd=(pos.square().sum()-neg.square().sum())/2e-6
            self.assertTrue(torch.allclose(fd,(adjoint*direction).sum(),atol=2e-6,rtol=2e-6))
            with torch.no_grad():
                raw.copy_(base)
            _,jb=value(candidate,native.bandwidth)
        else:
            a,ja=value(original,anchored.base.bandwidth)
            self.assertTrue(torch.allclose(a,b,rtol=2e-8,atol=2e-9))
            self.assertTrue(torch.allclose(ja,jb,rtol=6e-7,atol=3e-8))
        self.assertTrue(torch.isfinite(torch.autograd.grad(jb.square().sum(),raw)[0]).all())
        x=torch.randn(48,2,2,generator=generator,dtype=torch.double)
        x=(x+x.transpose(1,2))/2
        self.assertTrue(torch.allclose(bounded_local(x),anchored.base.spd.bounded_local(x)))

    def test_generated_bindings(self):
        f=pilot.gate.read(pilot.ROOT/pilot.baseline.FREEZE)
        official=Path(f['official_root'])
        source=official/'train/trainer.py'
        fn=train.generated_training()
        self.assertEqual(fn.__globals__['g'].STEP,300000)
        self.assertEqual(fn.__globals__['g'].KEEP,(1000,))
        self.assertIs(fn.__globals__['capture_state'],train.capture_state)
        fields=fixture.source_definitions(source,{'Trainer'},{'Tensor':torch.Tensor})
        self.assertIn("range(start_step, self.cfg['total_step'])",
                      inspect.getsource(fields.Trainer.run))
        self.assertIn('pilot_train',cli.native_entry().__globals__)

    def test_native_shader_optimizer_boundary(self):
        from experiments import bench_geometry_spd_gate28 as bench
        from experiments.bell_nero_gate29 import official_concat_alias

        official=Path(pilot.gate.read(pilot.ROOT/pilot.baseline.FREEZE)['official_root'])
        with patch.object(bench.c,'NATIVE',official),patch.object(np,'math',math,create=True),official_concat_alias(torch):
            parent=bench.fixture_parent()
            variants=[]
            for eta in (0,1):
                torch.manual_seed(6033)
                field=SimpleNamespace(AppShadingNetwork=parent)
                renderer=SimpleNamespace(AppShadingNetwork=parent)
                with native.bind(field,renderer,eta=eta,assets=(self.weights,self.table,self.rotation)):
                    variants.append(renderer.AppShadingNetwork({}))
                self.assertIs(renderer.AppShadingNetwork,parent)
            ns=F.normalize(torch.tensor([[.1,-.2,.9],[.5,.2,.6]]),dim=1).requires_grad_()
            view=F.normalize(torch.tensor([[.4,-.05,.9],[.8,.4,.2]]),dim=1)
            outputs, grads = [], []
            for candidate in variants:
                model=SimpleNamespace(color_network=candidate)
                optimizer=torch.optim.Adam(candidate.parameters())
                report={}
                train.optimizer_check(SimpleNamespace(network=model,optimizer=optimizer),report)
                self.assertGreater(report['optimizer_appearance']['frozen'],0)
                output=candidate(ns*.1,ns,view,ns.new_zeros((2,256)),None,True)[0]
                gradient,normal=torch.autograd.grad(output.square().sum(),(candidate.tensor_bias,ns),create_graph=True)
                self.assertTrue(torch.isfinite(torch.autograd.grad(normal.square().sum(),ns)[0]).all())
                outputs.append(output)
                grads.append(gradient)
        self.assertTrue(torch.equal(*outputs))
        self.assertTrue(torch.allclose(grads[0][:3].sum(),grads[1][:3].sum()))
        self.assertGreater(float((grads[1]-grads[0]).detach().abs().max()),1e-7)

    def test_generated_file_only_boundaries(self):
        f=pilot.gate.read(pilot.ROOT/pilot.baseline.FREEZE)
        f=dict(f,endpoint=pilot.ENDPOINT,material_to_arm={'anisotropic':list(pilot.ARMS)},
               screen=SimpleNamespace())
        args=SimpleNamespace(arm='I-A',commit='fixture',freeze_sha256='fixture',authorization_sha256='fixture')
        with TemporaryDirectory() as directory:
            root=Path(directory)
            for call in (lambda:score.completed_training(f,args,root),lambda:score.pairing(f,args,root),
                         lambda:next(score.meshes(f,args,root))):
                with self.assertRaises(FileNotFoundError):
                    call()
            if torch.__version__.startswith('1.8.'):
                return  # Geometry scoring uses the separately pinned host interpreter.
            pilot.gate.write(root/'training-comparison.json',{})
            pilot.gate.write(root/'pilot-admission.json',{})
            stopped=RuntimeError('bounded CPU scorer boundary')
            with patch.object(score,'pairing',return_value={}),patch.object(score,'meshes',side_effect=stopped):
                with self.assertRaisesRegex((RuntimeError,FileNotFoundError),'bounded CPU scorer boundary|exit-code'):
                    score.verify(f,args,root)

    def test_native_compositor_cpu(self):
        official=Path(pilot.gate.read(pilot.ROOT/pilot.baseline.FREEZE)['official_root'])
        definitions=fixture.source_definitions(official/'network/renderer.py',
                                               {'NeROShapeRenderer'},dict(nn=torch.nn,torch=torch,F=F,np=np))
        cls=definitions.NeROShapeRenderer
        model=cls.__new__(cls)
        torch.nn.Module.__init__(model)
        model.cfg=dict(freeze_inv_s_step=None,apply_occ_loss=False)
        model.sdf_network=torch.nn.Identity()
        model.color_network=torch.nn.Identity()
        model.deviation_network=lambda x:x.new_ones((len(x),1))*48.
        model.compute_density_alpha=lambda points,dists,dirs,nerf: (dists*.16,points.new_full(points.shape,.2))
        model.outer_nerf=None
        packing=lambda x:torch.as_tensor(x,dtype=torch.float32)
        conversion=fixture.source_definitions(official/'utils/raw_utils.py',{'linear_to_srgb'},dict(torch=torch,np=np))
        frame=torch.eye(3).expand(3,-1,-1)
        view=F.normalize(torch.tensor([[.2,.35,1.],[-.35,.15,1.],[.5,-.3,1.]]),dim=-1)
        lum=torch.full((3,3),.12)
        depth=torch.tensor(.015,requires_grad=True)
        f=dict(probe=dict(native_slots=160,objective_probe_step=1000))
        budget=SimpleNamespace(render=lambda n:self.assertEqual(n,4))
        with patch.object(probe,'tensor',packing),patch.dict('sys.modules',{'utils.raw_utils':conversion}):
            def run(d):
                sh=probe.Composite(frame,torch.ones(3,2)*.4,lum*.5,lum,None,None,1,archived=lum)
                return probe.render_panel(f,model,sh,frame,view,d,budget)
            answer=run(depth)
            ad,=torch.autograd.grad(answer['total'].sum(),depth)
            fd=(run(depth.detach()+1e-3)['total'].sum()-run(depth.detach()-1e-3)['total'].sum())/.002
        self.assertTrue(torch.allclose(ad,fd,rtol=.03,atol=.002))
        self.assertFalse(answer['inner'][-1].any())
        self.assertTrue(bool((answer['background']>0).any()))
        self.assertTrue(bool((answer['specular']>0).all()))

    def test_diffuse_jet_matches_both_finite_difference_inputs(self):
        base=torch.arange(54,dtype=torch.double).reshape(2,9,3)*.001
        h=.004
        zero=torch.zeros((2,2),dtype=base.dtype,requires_grad=True)
        out=probe.diffuse_at(base,zero,h)
        self.assertTrue(torch.equal(out,base[:,0]))
        ad,=torch.autograd.grad(out.sum(),zero)
        for axis in range(2):
            shift=torch.zeros_like(zero)
            shift[:,axis]=h/2
            plus=probe.diffuse_at(base,shift,h)
            minus=probe.diffuse_at(base,-shift,h)
            self.assertTrue(torch.allclose(plus,base[:,5+axis],atol=1e-12,rtol=0))
            self.assertTrue(torch.allclose(minus,base[:,7+axis],atol=1e-12,rtol=0))
            self.assertTrue(torch.allclose((plus-minus).sum(1)/h,ad[:,axis],atol=1e-12,rtol=0))

    def test_fused_layout_reference(self):
        from scientific_variants.sphere_v2_fast import FastAnchor,FastMoments

        with patch.object(anchored.base,'fixed_rotation',lambda:self.rotation.copy()):
            old=NativeMoments(anchored.ScalarAnchor(**self.table)).double()
            new=FastMoments(FastAnchor(**self.table)).double()
        new.load_state_dict(old.state_dict(),strict=True)
        generator=torch.Generator().manual_seed(6033)
        normal=F.normalize(torch.randn(12,3,generator=generator,dtype=torch.double),dim=1).requires_grad_()
        v=F.normalize(normal.detach()+.3,dim=1)
        x=torch.randn(12,6,generator=generator,dtype=torch.double,requires_grad=True)
        def evaluate(net):
            u=anchored.base.spd.frame(normal)
            return torch.cat(net.physical(normal,v,native.bandwidth(x,u,1),u),1)
        a,b=evaluate(old),evaluate(new)
        self.assertTrue(torch.equal(a,b))
        for c,d in zip(torch.autograd.grad(a.square().sum(),(normal,x)),
                       torch.autograd.grad(b.square().sum(),(normal,x))):
            self.assertTrue(torch.allclose(c,d,atol=1e-12,rtol=1e-12))

    def test_early_screen(self):
        def arm(e,dent,iou):
            return dict(empty=False,passes=[dict(whole=dict(E=e)) for _ in range(2)],
                        inward_deformation=dict(extent=dict(all=dict(fraction_of_support=dent))),
                        support=dict(held=dict(IoU=iou)))
        f=dict(screen=dict(relative_error=.1,dent_area=.005,silhouette_floor=.005,distance_floor=2e-6))
        rows={'I-A-50000-shared':arm(.01,.015,.92),'T-A-50000-shared':arm(.008,.014,.919)}
        self.assertEqual(score.screen(rows,None,f,1.,0.)['status'],'promising')
        rows['T-A-50000-shared']=arm(.008,.014,.91)
        self.assertEqual(score.screen(rows,None,f,1.,0.)['status'],'harmful')
        rows['T-A-50000-shared']=arm(.0098,.014,.921)
        self.assertEqual(score.screen(rows,None,f,1.,0.)['status'],'inconclusive')


if __name__=='__main__':
    unittest.main()
