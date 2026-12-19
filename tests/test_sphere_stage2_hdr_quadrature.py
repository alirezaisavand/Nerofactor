"""CPU-only numerical controls for the nested HDR/Beckmann mixture."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from benchmarks.beckmann_reflectance_v2 import integrate
from experiments import sphere_stage2_hdr_quadrature as q
from experiments.bell_highlight_pilot_e11d import kernel_axes


class QuadratureTest(unittest.TestCase):
    def test_environment_density_and_rotation(self):
        hdr=torch.ones((4,8,3),dtype=torch.float64)
        hdr[1,3]=100
        env=q.EnvironmentProposal(torch,hdr)
        t=torch.cos(torch.arange(5,dtype=torch.float64)*np.pi/4)
        self.assertAlmostEqual(float((env.density*(t[:-1]-t[1:])[:,None]*2*np.pi/8).sum()),1.,places=12)
        u=torch.quasirandom.SobolEngine(3,scramble=True,seed=17).draw(256,dtype=torch.float64)
        a,b=env.sample(u,False),env.sample(u,True)
        torch.testing.assert_allclose(env.pdf(a,False),env.pdf(b,True),rtol=0,atol=1e-14)
        torch.testing.assert_allclose(a.norm(dim=-1),torch.ones(256,dtype=torch.float64),rtol=0,atol=1e-12)

    def test_mixture_constant_light(self):
        # This integrates the unchanged kernel using all four proposals, without
        # ray tracing, against the independent accepted slope-space reflectance.
        hdr=torch.ones((4,8,3),dtype=torch.float64);env=q.EnvironmentProposal(torch,hdr)
        n=torch.tensor([[0.,0.,1.]],dtype=torch.float64);a=torch.tensor([[1.,0.,0.]],dtype=torch.float64)
        b=torch.cross(n,a,dim=-1);wo=torch.tensor([[.6,0.,.8]],dtype=torch.float64)
        widths=torch.tensor([[.95,.045]],dtype=torch.float64);color=torch.tensor([[.8,.1,.03]],dtype=torch.float64);metal=torch.tensor([[.9]],dtype=torch.float64)
        accum=torch.zeros((2,3),dtype=torch.float64);count=2**15
        for i in range(4):
            u=torch.quasirandom.SobolEngine(3,scramble=True,seed=11+i).draw(count,dtype=torch.float64)
            if i<2:wi=env.sample(u,bool(i))[None]
            elif i==2:
                z=u[:,0].sqrt();r=(1-u[:,0]).sqrt();phi=2*np.pi*u[:,1]
                wi=torch.stack((r*phi.cos(),r*phi.sin(),z),-1)[None]
            else:wi=q.slope_sample(torch,u,n,a,b,widths,wo)
            density=q.mixture_pdf(torch,wi,n,a,b,widths,wo,env)
            fd,fs=kernel_axes(torch,wi,wo,dict(n=n,axis=a,widths=widths,color=color,metallic=metal))
            weight=wi[...,2].clamp_min(0)/density
            accum+=torch.stack(((fd*weight[...,None]).sum((0,1)),(fs*weight[...,None]).sum((0,1))))/(4*count)
        expected=integrate(wo.numpy(),widths.numpy(),color.numpy(),metal.numpy(),128)
        np.testing.assert_allclose(accum.numpy(),np.stack((expected['diffuse'][0],expected['specular'][0])),atol=3e-4,rtol=.002)

    def test_adaptive_replay_and_refinement(self):
        records=[]
        def fetch(rows,lo,hi,rep):
            # Level 2 fails; the nested suffix is chosen such that levels 3/4 converge.
            mean=1. if hi==2 else (1.1 if hi==4 else 1.05)
            return np.full((len(rows),1,2,3),4*(hi-lo)*mean)
        with patch.object(q,'START',1),patch.object(q,'MAX_LEVEL',4):
            state,gates=q.adaptive(np.arange(3),fetch,records.append)
            replayed,_=q.replay(np.arange(3),records)
        for k,v in state.items():np.testing.assert_array_equal(v,replayed[k])
        self.assertTrue((state['levels']>2).all())

    def test_concentrated_hdr_and_narrow_lobe(self):
        class Visible:
            def trace(self,o,d):return o,d,torch.ones_like(d[...,0])*10
        hdr=torch.full((16,32,3),.1,dtype=torch.float64);hdr[4,12]=50
        view=dict(pixel_indices=np.array([0]),position=np.array([[0.,0.,0.]]),
                  normals=np.array([[0.,0.,1.]]),outgoing=np.array([[.6,0.,.8]]))
        field=dict(axis=np.array([[1.,0.,0.]]),widths_major_minor=np.array([[.95,.045]]),
                   color=np.array([[.8,.1,.03]]),metallic=np.array([[.9]]))
        env=q.EnvironmentProposal(torch,hdr);tape=q.tapes(torch,hdr.device)
        tracer=Visible();roles=('original','rotated');charge=lambda *a:None
        coarse=q.aligned_grid(torch,view,field,tracer,hdr,None,roles,512,charge)
        fine=q.aligned_grid(torch,view,field,tracer,hdr,None,roles,1024,charge)
        records=[]
        state,_=q.adaptive(view['pixel_indices'],lambda rows,lo,hi,rep:
            q.suffix(torch,view,field,rows,lo,hi,rep,env,hdr,tape,tracer,None,roles,charge),records.append)
        for a,b in ((coarse,fine),(state['components'][1],fine)):
            for r in range(2):
                for c in range(3):self.assertTrue(q.convergence(b[:,r,c],a[:,r,c])['passed'])


if __name__=='__main__':unittest.main()
