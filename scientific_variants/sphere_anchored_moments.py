"""Scalar-anchored 144-channel physical moments with smooth anisotropic residuals."""
import math

import torch
from torch import nn

from scientific_variants import sphere_moments as base

SPIN_SCALE = .08
DEVIATOR_SCALE = .15
LOG_Q_MIN = math.log(.04**2)


def spline_axis(knots, x):
    """Four C1 Hermite weights with shared slopes on nonuniform knots."""
    low = torch.searchsorted(knots, x.contiguous(), right=True).clamp(1, len(knots)-1)-1
    high = low+1
    before = (low-1).clamp_min(0)
    after = (high+1).clamp_max(len(knots)-1)
    width = knots[high]-knots[low]
    t = (x-knots[low])/width
    square = t.square()
    smooth = square*(3-2*t)
    left_slope = t*(t-1).square()*width/(knots[high]-knots[before])
    right_slope = square*(t-1)*width/(knots[after]-knots[low])
    indices = torch.stack((before,low,high,after),-1)
    weights = torch.stack((-left_slope,1-smooth-right_slope,smooth+left_slope,right_slope),-1)
    return indices,weights


class ScalarAnchor(nn.Module):
    """Log masses and real spin coefficients in the scalar reflection frame."""
    def __init__(self, cosine, log_q, table):
        super().__init__()
        self.register_buffer('cosine',torch.as_tensor(cosine))
        self.register_buffer('log_q',torch.as_tensor(log_q))
        self.register_buffer('table',torch.as_tensor(table))

    def forward(self,c,log_q):
        i,w = spline_axis(self.cosine,c)
        j,u = spline_axis(self.log_q,log_q)
        # Contract along roughness first to avoid a full 16-neighbor autograd tape.
        value = torch.zeros((len(c),self.table.shape[-1]),dtype=c.dtype,device=c.device)
        for k in range(4):
            patch = self.table[i[:,k,None],j]
            value = value + (patch*u[...,None]).sum(1)*w[:,k,None]
        return value


def coordinates(n,v,q,u):
    a,b = (v[:,None,:]@u).squeeze(1).unbind(1)
    z = torch.complex(a,b)
    tr = q[:,0,0]+q[:,1,1]
    d = torch.complex(q[:,0,0]-q[:,1,1],2*q[:,0,1])/tr
    return (n*v).sum(-1),torch.log(.5*tr),z,d


def scalar_spin(z):
    return z*torch.rsqrt(z.abs().square()+SPIN_SCALE**2)


class AnchoredMoments(base.Moments):
    """Retain V1 rotation/layout. Every learned contribution vanishes at Q=qI."""
    def __init__(self,anchor):
        super().__init__()
        self.anchor = anchor
        direct = self.q==0
        # Add a second scalar-invariant modulation to each d-free monomial.
        self.register_buffer('residual_slot',torch.cat((self.slot,self.slot[direct])))
        self.register_buffer('residual_p',torch.cat((self.p,self.p[direct])))
        self.register_buffer('residual_q',torch.cat((self.q,self.q[direct])))
        self.register_buffer('residual_anti',torch.cat((self.anti,self.anti[direct])))
        self.register_buffer('direct',direct)
        self.map = nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                 nn.Linear(64,4+2*len(self.residual_slot)))
        nn.init.zeros_(self.map[-1].bias)
        nn.init.normal_(self.map[-1].weight,std=.01)
        self.map.requires_grad_(False)

    def physical(self,n,v,q,u,scalar=None,*,return_log_ratio=False):
        c,log_q,z,d = coordinates(n,v,q,u)
        c_eval = c.clamp(0.,1.)
        scalar = self.anchor(c_eval,log_q) if scalar is None else scalar
        z_scaled = scalar_spin(z)
        d2 = d.abs().square()
        d_scaled = d*torch.rsqrt(d2+DEVIATOR_SCALE**2)
        spin_alignment = (d*z_scaled.conj().square()).real
        x = torch.stack((2*c_eval-1,1-2*log_q/LOG_Q_MIN,2*d2,spin_alignment),1)
        raw = self.map(x)
        invariants = torch.stack((spin_alignment,d2),1)
        shifts = (raw[:,:4].reshape(-1,2,2)*invariants[:,None]).sum(2)
        log_mass = scalar[:,0]+4*torch.tanh(shifts[:,0]/4)
        log_ratio_odds = scalar[:,1]+16*torch.tanh(shifts[:,1]/16)
        i0 = log_mass.exp()*(c>0)
        mass = torch.stack((i0,i0*log_ratio_odds.sigmoid()),1)

        z_powers = base.powers(z_scaled,16)
        phase = z_powers[:,self.residual_p]
        phase = torch.where(self.residual_anti.bool(),phase.conj(),phase)
        deviator = base.powers(d_scaled,8)[:,self.residual_q]
        modulation = torch.cat((torch.where(self.direct,spin_alignment[:,None],1.),
                                d2[:,None].expand(-1,36)),dim=1)
        residual = raw[:,4:].reshape(len(n),2,-1)*(phase*deviator*modulation)[:,None,:]
        local = scalar[:,2:].reshape(len(n),2,36)*z_powers[:,None,self.order]
        local = local.index_add(2,self.residual_slot,residual)
        world = self.rotate(torch.cat((local.real,local.imag),-1),base.reflection_frame(n,v,u))
        feature = world.masked_fill(mass[:,:,None]<1e-14,0.).flatten(1)
        return (feature,mass,log_ratio_odds) if return_log_ratio else (feature,mass)
