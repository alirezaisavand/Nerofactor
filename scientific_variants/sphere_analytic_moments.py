"""Fixed physical anchors and a bounded quadratic reflected-covariance remainder."""
import numpy as np
import torch
from torch import nn

from scientific_variants import sphere_anchored_moments as original
from scientific_variants import sphere_differential_moments as differential

base = original.base
ARMS = ('scalar','first','covariance')


class AnalyticMoments(nn.Module):
    rotate = base.Moments.rotate

    def __init__(self,anchor,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.anchor=anchor
        m,ell=base.ORDER
        start=np.arange(len(m))-m
        for name,data in dict(order=m,ell=ell,minus_order=np.abs(m-2),
                up=start+np.minimum(m+2,ell),down=start+np.abs(m-2),
                up_weight=np.sqrt(np.maximum((ell-m)*(ell+m+1)*(ell-m-1)*(ell+m+2),0)),
                down_weight=np.sqrt(np.maximum((ell+m)*(ell-m+1)*(ell+m-1)*(ell-m+2),0)),
                casimir=ell*(ell+1),diagonal=2*(ell*(ell+1)-m*m)).items():
            self.register_buffer(name,torch.as_tensor(data))
        self.register_buffer('fixed',torch.from_numpy(base.fixed_rotation()))
        self.register_buffer('swap',torch.from_numpy(base.X))

    def forward(self,n,v,s,eta=1,tangent=None):
        u=base.spd.frame(n) if tangent is None else tangent
        return self.physical(n,v,base.bandwidth(s,u,eta),u)

    def apply_diffusion(self,x,a,b,d):
        """1/2 contraction of the tangent covariance and the rotation Hessian."""
        lower=x[:,:,self.down]
        lower=torch.where(self.order<2,lower.conj()*torch.where(self.order==1,-1.,1.),lower)
        upper=x[:,:,self.up]
        transverse=torch.complex(a-d,2*b)
        return ((transverse.conj()[:,None,None]*upper*self.up_weight.to(x.real)
                  +transverse[:,None,None]*lower*self.down_weight.to(x.real)
                  -(a+d)[:,None,None]*self.diagonal*x)*.125)

    def physical(self,n,v,q,u):
        c,logq,z,d=original.coordinates(n,v,q,u)
        zs=original.scalar_spin(z)
        powers=base.powers(zs,18)
        table=self.anchor(c.clamp(0.,1.),logq)
        scalar,derivative=table[:,:74],table[:,74:]
        local=scalar[:,2:].reshape(-1,2,36)*powers[:,None,self.order]
        mass_shift=0.
        frame=base.reflection_frame(n,v,u)
        if self.arm!='scalar':
            effective=d/(1+d.abs().square()/differential.TAPER**2)
            minus=powers[:,self.minus_order]
            minus=torch.where(self.order<2,minus.conj(),minus)
            plus=powers[:,self.order+2]
            coeff=derivative[:,2:].reshape(-1,2,2,36)
            opening=coeff[:,:,0]*(effective[:,None]*minus)[:,None]+coeff[:,:,1]*(effective.conj()[:,None]*plus)[:,None]
            mass_shift=derivative[:,:2]*(effective*zs.conj().square()).real[:,None]
            if self.arm=='covariance':
                # dω/ds at mirror reflection, projected into its tangent plane.
                view_t=(v[:,None]@u).squeeze(1)
                slope_map=2*(c[:,None,None]*u+n[:,:,None]*view_t[:,None])
                t=frame[:,:,:2].transpose(1,2)@slope_map
                dev=q-.5*(q[:,0,0]+q[:,1,1])[:,None,None]*torch.eye(2,device=q.device,dtype=q.dtype)
                cov=.5*t@dev@t.transpose(1,2)
                a,b,h=cov[:,0,0],cov[:,0,1],cov[:,1,1]
                # Limit the band-scaled operator, keeping the exact quadratic
                # Taylor remainder at the origin. No subtraction of a linear term.
                scale=(1+(a.square()+2*b.square()+h.square())[:,None]*self.casimir.square()).reciprocal()
                opening=opening+.5*scale[:,None]*self.apply_diffusion(self.apply_diffusion(local,a,b,h),a,b,h)
            local=local+opening
        logs=scalar[:,:2]+mass_shift
        i0=logs[:,0].exp()*(c>0)
        mass=torch.stack((i0,i0*logs[:,1].sigmoid()),1)
        world=self.rotate(torch.cat((local.real,local.imag),-1),frame)
        return world.masked_fill(mass[:,:,None]<1e-14,0.).flatten(1),mass
