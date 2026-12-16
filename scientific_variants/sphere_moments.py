"""Dual physical moments in the native [Re Y, Im Y] layout."""
from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scientific_variants import donut_tensor_d8 as spd
ORDER = np.array([(m,l) for l in (1,2,4,8,16) for m in range(l+1)]).T

# Proper involution with X z = y. X Rz(t) X = Ry(t).
X = np.array([[-1.,0,0],[0,0,1],[0,1,0]])


@lru_cache(None)
def fixed_rotation():
    """Represent X once per band in native coordinates including five zero columns."""
    from scipy.special import sph_harm_y
    m,ell=ORDER
    i=np.arange(256)
    z=1-(2*i+1)/len(i)
    phase=i*(np.pi*(3-np.sqrt(5)))
    u=np.column_stack((np.sqrt(1-z*z)*np.cos(phase),np.sqrt(1-z*z)*np.sin(phase),z))

    def design(v):
        y=sph_harm_y(ell,m,np.arccos(v[:,2:]),np.arctan2(v[:,1:2],v[:,0:1]))
        return np.column_stack((y.real,y.imag))

    a,b=design(u),design(u@X)
    mat=np.zeros((72,72))
    for l in np.unique(ell):
        idx=np.where(ell==l)[0]
        ids=np.r_[idx,idx[1:]+36]
        mat[np.ix_(ids,ids)]=np.linalg.lstsq(a[:,ids],b[:,ids],rcond=None)[0]
    assert abs(a@mat-b).max()<1e-12
    return mat


def powers(z,n):
    # Do not divide by z or raise a complex zero to an autograd power.
    x=torch.stack((torch.ones_like(z),z),-1)
    while x.shape[-1]<=n:
        x=torch.cat((x,x*x[...,-1:]*z[...,None]),-1)
    return x[..., :n+1]


def bandwidth(s,u,eta):
    xx,yy,zz,xy,xz,yz=s.double().unbind(-1)
    h=torch.stack((xx,xy,xz,xy,yy,yz,xz,yz,zz),-1).view(-1,3,3)
    local=u.double().transpose(1,2)@h@u.double()
    eye=torch.eye(2,dtype=h.dtype,device=h.device)
    d=(local+local.transpose(1,2))*.5-local.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None]*eye
    y=(.5**2-spd.MID)/spd.SPAN
    x=((xx+yy+zz)/3+y/math.sqrt(1-y*y))[:,None,None]*eye+eta*d
    return spd.bounded_local(x).to(s)


def reflection_frame(n,v,u):
    c=(n*v).sum(-1,keepdim=True)
    r=2*c*n-v
    # Shortest rotation on tangent vectors. For inactive points use n as a safe pole.
    r=torch.where(c>0,r,n)
    t=u-(n+r)[:,:,None]*((r[:,None,:]@u)/(1+c.clamp_min(0)[:,None,:]))
    return torch.cat((t,r[:,:,None]),-1)


def masses(logits):
    a=F.softplus(logits[:,0])
    return torch.stack((a,a*torch.sigmoid(logits[:,1])),1)


class Moments(nn.Module):
    def __init__(self):
        super().__init__()
        m=ORDER[0].astype(int)
        terms=[]
        for j,r in enumerate(m):
            terms.extend((j,r-2*k,k,0) for k in range(1+r//2))
            if r%2:
                terms.append((j,1,(r+1)//2,1))
        for k,a in zip(('slot','p','q','anti'),zip(*terms)):
            self.register_buffer(k,torch.tensor(a))
        self.register_buffer('order',torch.tensor(m))
        self.register_buffer('fixed',torch.from_numpy(fixed_rotation()))
        self.register_buffer('swap',torch.from_numpy(X))
        self.map=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                               nn.Linear(64,2*len(terms)+2))
        self.map.requires_grad_(False)

    def rotate(self,x,b):
        # Factor using unit complex phases, no angles, phase cuts or pole derivatives.
        # If the projected pole is small, rotate the world by X before factorization.
        alt=b[:,2,2].abs()>.8
        a=torch.where(alt[:,None,None],self.swap.to(b)@b,b)
        sinb=torch.linalg.vector_norm(a[:,:2,2],dim=1)
        phases=torch.stack((torch.complex(-a[:,2,0],a[:,2,1])/sinb,
                            torch.complex(a[:,2,2],sinb),
                            torch.complex(a[:,0,2],a[:,1,2])/sinb),1)
        phase=powers(phases/phases.abs(),16)[:,:,self.order]
        for j in range(3):
            if j:
                x=x@self.fixed.to(x)
            y=torch.complex(x[...,:36],x[...,36:])*phase[:,j,None,:]
            x=torch.cat((y.real,y.imag),-1)
        return torch.where(alt[:,None,None],x@self.fixed.to(x),x)

    def forward(self,n,v,s,eta=1,tangent=None):
        u=spd.frame(n) if tangent is None else tangent
        return self.physical(n,v,bandwidth(s,u,eta),u)

    def physical(self,n,v,q,u):
        """Evaluate moments for an already projected squared-width tensor."""
        a,b=(v[:,None,:]@u).squeeze(1).unbind(1)
        z=torch.complex(a,b)
        t=q[:,0,0]+q[:,1,1]
        d=torch.complex(q[:,0,0]-q[:,1,1],2*q[:,0,1])/t
        c=(n*v).sum(-1)
        state=torch.stack((c.clamp_min(0),torch.log(t*.5),(d*d.conj()).real,
                           (d*z.conj()*z.conj()).real),1)
        result=self.map(state)
        mass=masses(result[:,:2])*(c>0)[:,None]
        zp=powers(z,16)[:,self.p]
        mon=torch.where(self.anti.bool(),zp.conj(),zp)*powers(d,8)[:,self.q]
        val=result[:,2:].reshape(-1,2,len(self.p))*mon[:,None,:]
        local=val.new_zeros(len(n),2,36).index_add(2,self.slot,val)
        x=self.rotate(torch.cat((local.real,local.imag),-1),reflection_frame(n,v,u))
        return x.masked_fill(mass[:,:,None]<1e-14,0).flatten(1),mass


def widen(first):
    """Duplicate 72 angular channels and preserve any leading position channels."""
    with torch.random.fork_rng(devices=[]):
        layer=nn.Linear(first.in_features+72,first.out_features)
    with torch.no_grad():
        w=first.weight_g*F.normalize(first.weight_v,dim=1)
        half=w[:,-72:]*.5
        layer.weight.copy_(torch.cat((w[:,:-72],half,half),1))
        layer.bias.copy_(first.bias)
    return nn.utils.weight_norm(layer)
