"""Physical first-order trace-free anchor and conditioned nonlinear residual."""
import torch
from torch import nn

from scientific_variants.sphere_conditioned_moments import ConditionedMoments
from scientific_variants import sphere_anchored_moments as original

TAPER = .35
RESIDUAL_OPENING = .12
SCALAR_SIZE = 74


class CombinedAnchor(nn.Module):
    def __init__(self,scalar,differential):
        super().__init__()
        self.scalar=scalar
        self.differential=differential

    def forward(self,c,log_q):
        return torch.cat((self.scalar(c,log_q),self.differential(c,log_q)),1)


class DifferentialMoments(ConditionedMoments):
    """The learned term has zero first-order response at exact isotropy."""
    def __init__(self,anchor):
        super().__init__(anchor)
        m=self.order
        self.register_buffer('minus_order',(m-2).abs())
        self.register_buffer('plus_order',m+2)
        direct=torch.cat((self.direct,torch.zeros(36,dtype=torch.bool)))
        self.register_buffer('linear_slots',direct | (self.residual_q==1))

    def residual_coordinates(self,scalar,raw,invariants,z_powers,alignment,d,basis):
        physical,derivative=scalar[:,:SCALAR_SIZE],scalar[:,SCALAR_SIZE:]
        d2=invariants[:,1]
        gate=d2/(d2+RESIDUAL_OPENING**2)
        effective=d/(1+d2/TAPER**2)
        minus=z_powers[:,self.minus_order]
        minus=torch.where(self.order<2,minus.conj(),minus)
        # The shared power tape ends at 16; extend two terms for m+2.
        power17=z_powers[:,-1:]*z_powers[:,1:2]
        extended=torch.cat((z_powers,power17,power17*z_powers[:,1:2]),1)
        plus=extended[:,self.plus_order]
        coefficients=derivative[:,2:].reshape(len(d),2,2,36)
        angular=coefficients[:,:,0]*(effective[:,None]*minus)[:,None]
        angular=angular+coefficients[:,:,1]*(effective.conj()[:,None]*plus)[:,None]

        physical_mass=derivative[:,:2]*(alignment/(1+d2/TAPER**2))[:,None]
        invariants=torch.stack((alignment*gate,d2),1)
        pred=(raw[:,:4].reshape(-1,2,2)*invariants[:,None]).sum(2)
        pred=torch.stack((4*torch.tanh(pred[:,0]/4),16*torch.tanh(pred[:,1]/16)),1)
        return physical,physical_mass+pred,angular,basis*torch.where(self.linear_slots,gate[:,None],1.)
