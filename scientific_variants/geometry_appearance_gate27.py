"""Fixed-geometry native feature proxies and differentiable physical illumination."""
import ast
import math
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from benchmarks.beckmann_reflectance_v2 import nodes
from infrastructure.signatures import require
from scientific_variants.geometry_tensor_ide_v1 import (
    corrected_block, quadrupole, reflected_moment, tangent_deviator,
)

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT/'scientific_sources/geometry_g'
SCALE = 5.
INITIAL_RADIANCE = .125
ARMS = ('A','B','C','D')


def source_definitions(path, names, scope):
    """Load pinned standalone definitions without importing the native renderer."""
    tree=ast.parse(path.read_text(),filename=str(path))
    picked=[x for x in tree.body if getattr(x,'name',None) in names]
    require(len(picked)==len(names),'Pinned source definitions differ')
    exec(compile(ast.Module(body=picked,type_ignores=[]),str(path),'exec'),scope)
    return SimpleNamespace(**{k:scope[k] for k in names})


@lru_cache(maxsize=1)
def decoder_factory():
    return source_definitions(NATIVE/'network/field.py',
        {'IdentityActivation','ExpActivation','make_predictor'},dict(nn=nn,torch=torch)).make_predictor


def lighting_decoder(seed):
    torch.manual_seed(seed)
    model=decoder_factory()(144,3,activation='exp',exp_max=0.)
    nn.init.constant_(model[-2].bias,math.log(INITIAL_RADIANCE/SCALE))
    return model


@lru_cache(maxsize=1)
def coefficients():
    helper=source_definitions(NATIVE/'utils/ref_utils.py',
        {'generalized_binomial_coeff','assoc_legendre_coeff','sph_harm_coeff','get_ml_array'},dict(np=np,math=math))
    order=helper.get_ml_array(5)
    co=np.zeros((17,36),np.float32)
    for j,(m,l) in enumerate(order.T):
        for k in range(l-m+1):
            co[k,j]=helper.sph_harm_coeff(l,m,k)
    return order,co


def sh(directions,bandwidth=None):
    """Native IDE basis and FP32 coefficients, without the hard-coded CUDA factory."""
    xyz=directions.float()
    order,co=coefficients()
    matrix=xyz.new_tensor(co)
    x,y,z=xyz.unbind(-1)
    powers=torch.arange(17,device=xyz.device)
    vz=z[...,None]**powers
    # Multiply successively to preserve derivatives at x=y=0, including m=0.
    h=torch.complex(x,y)
    letters=[torch.ones_like(h)]
    for _ in range(16):
        letters.append(letters[-1]*h)
    value=(vz@matrix)*torch.stack(letters,-1)[...,order[0].tolist()]
    if bandwidth is not None:
        l=xyz.new_tensor(order[1])
        value=value*torch.exp(-.5*l*(l+1)*bandwidth.float())
    return torch.cat((value.real,value.imag),-1)


def local_frame(offset,angle):
    """Analytic rotation with finite first and second derivatives at the origin."""
    x,y=offset.unbind(-1)
    zero=torch.zeros_like(x)
    k=torch.stack((zero,zero,x,zero,zero,y,-x,-y,zero),-1).reshape(-1,3,3)
    z=(offset**2).sum(-1)[:,None,None]
    safe=torch.sqrt(z.clamp_min(1e-12))
    a=torch.where(z<1e-10,1-z/6+z*z/120,torch.sin(safe)/safe)
    b=torch.where(z<1e-10,.5-z/24+z*z/720,.5*torch.sinc(safe/(2*math.pi))**2)
    rotation=torch.eye(3,dtype=offset.dtype,device=offset.device)+a*k+b*(k@k)
    c,s=torch.cos(angle),torch.sin(angle)
    one=torch.ones_like(c)
    axes=torch.stack((c,-s,zero,s,c,zero,zero,zero,one),-1).reshape(-1,3,3)
    return rotation@axes


def frame_and_view(rows,offset):
    """Patch and outgoing are fixed during a local normal perturbation."""
    patch=local_frame(rows[:,:2],torch.zeros_like(rows[:,0]))
    frame=patch@local_frame(offset,rows[:,2])
    world_view=(patch@rows[:,3:6,None]).squeeze(-1)
    return frame,world_view


def spd_world(frame,widths):
    basis=frame[:,:,:2]
    # This is known physical Q in its transported eigenframe. Ambient can
    # supply Q via its bounded tangent projection in a future predicted route.
    return (basis*widths[:,None,:].square())@basis.transpose(-1,-2)


def native_features(arm,frame,outgoing,widths):
    n=frame[:,:,2]
    r=2*(n*outgoing).sum(-1,keepdim=True)*n-outgoing
    bandwidth=2*widths.square()
    blocks=[sh(r,w[:,None]) for w in bandwidth.unbind(-1)]
    if arm=='B':
        q=spd_world(frame,widths)/widths.square().sum(-1)[:,None,None]
        logits=q[:,(0,1,2,0,0,1),(0,1,2,1,2,2)]
        moment=quadrupole(reflected_moment(tangent_deviator(logits,n),n,r))
        blocks=[corrected_block(d,w[:,None].float(),tuple(x.float() for x in moment))
                for d,w in zip(blocks,bandwidth.unbind(-1))]
    return torch.cat(blocks,-1)


def slope_samples(frame,outgoing,widths,order):
    """Differentiable form of Gate 26's exact-support quadrature."""
    u,wu,phi,wp=[frame.new_tensor(np.array(x,copy=True)) for x in nodes(order)]
    v=(outgoing[:,None]@frame).squeeze(1)
    vx,vy,c=v[:,0:1],v[:,1:2],v[:,2:3]
    minor_angle_x=widths[:,0:1]*vx
    minor_angle_y=widths[:,1:2]*vy
    # In the accepted rule theta is a quadrature gauge at polar incidence.
    # The predeclared panel avoids this singular direction.
    azimuth=torch.atan2(minor_angle_y,minor_angle_x)+phi
    ax=widths[:,0:1]*azimuth.cos()
    ay=widths[:,1:2]*azimuth.sin()
    a=vx*ax+vy*ay
    b=ax.square()+ay.square()
    q=torch.sqrt(a.square()+c.square()*b)
    pos=a>=0
    stop=torch.where(pos,(a+q)/(c*b),c/(q-torch.where(pos,torch.zeros_like(a),a)))
    mass=-torch.expm1(-stop.square())
    radial=mass[:,:,None]*u
    radius=torch.sqrt(-torch.log1p(-radial))
    ch=torch.rsqrt(1+b[:,:,None]*radius.square())
    hn=torch.stack((ax[:,:,None]*radius*ch,ay[:,:,None]*radius*ch,ch),-1)
    oh=(c[:,:,None]+a[:,:,None]*radius)*ch
    wi=2*oh[...,None]*hn-v[:,None,None,:]
    prob=mass[:,:,None]*wp[:,None]*wu[None,:]/(2*math.pi)
    weight=wi[...,2]/ch*prob
    world=wi.reshape(len(v),-1,3)@frame.transpose(1,2)
    return world,weight.flatten(1),(1-oh.clamp(0,1)).pow(5).flatten(1)


def kernel_weight(weight,fifth,f0):
    return weight[...,None]*(f0+(1-f0)*fifth[...,None])


def normalized_moment(directional_basis,weight):
    mass=weight.sum(-1,keepdim=True)
    return ((directional_basis.double()*weight[...,None]).sum(1)/mass.clamp_min(1e-14)).float().where(
        mass>=1e-14,torch.zeros_like(directional_basis[:,0]))


def physical_features(world,weight,fifth):
    harmonics=sh(world)
    return torch.cat((normalized_moment(harmonics,weight),
                      normalized_moment(harmonics,weight*fifth)),-1)


def integrate_learned(model,angular,weight):
    features=torch.cat((angular,angular),-1)
    return (model(features)*weight.float()).sum(1)*SCALE


def predict(model,arm,rows,offset,energy,f0,order):
    frame,wo=frame_and_view(rows,offset)
    width=rows[:,6:]
    if arm in ('A','B'):
        return model(native_features(arm,frame,wo,width))*SCALE*energy
    world,weight,fifth=slope_samples(frame,wo,width,order)
    if arm=='C':
        return model(physical_features(world,weight,fifth))*SCALE*energy
    return integrate_learned(model,sh(world),kernel_weight(weight,fifth,f0))
