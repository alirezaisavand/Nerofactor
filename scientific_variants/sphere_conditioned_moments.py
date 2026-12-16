"""Gauge-covariant output Gram conditioning for the 144-channel physical map."""
import torch

from scientific_variants import sphere_anchored_moments as original

RIDGE = .20


def gram_action(basis, residual, slots, ridge=RIDGE):
    """Apply sqrt(trace(G)/2+ridge²) (G+ridge² I)^(-1/2) by spin slot.

    The trace factor preserves RMS scale. With zero basis the action tends
    to identity, so it preserves the first nonzero response at isotropy.
    """
    real,imag=basis.real,basis.imag
    terms=torch.stack((real.square(),real*imag,imag.square()),dim=-1)
    g=terms.new_zeros(len(terms),36,3).index_add(1,slots,terms)
    a,b,c=g.unbind(-1)
    ridge2=ridge**2
    trace=a+c+2*ridge2
    a=a+ridge2
    c=c+ridge2
    # Closed form for SPD 2x2; the strictly positive ridge keeps the
    # determinant away from the rank-one boundary without changing gauge.
    delta=(a*c-b.square()).sqrt()
    gain=(trace*.5).sqrt()/(delta*(trace+2*delta).sqrt())
    x,y=residual.real,residual.imag
    return torch.complex(gain[:,None]*((c+delta)[:,None]*x-b[:,None]*y),
                         gain[:,None]*((a+delta)[:,None]*y-b[:,None]*x))


class ConditionedMoments(original.AnchoredMoments):
    def physical(self,n,v,q,u,scalar=None,*,return_log_ratio=False):
        c,log_q,z,d=original.coordinates(n,v,q,u)
        c_eval=c.clamp(0.,1.)
        scalar=self.anchor(c_eval,log_q) if scalar is None else scalar
        z_scaled=original.scalar_spin(z)
        d2=d.abs().square()
        d_scaled=d*torch.rsqrt(d2+original.DEVIATOR_SCALE**2)
        alignment=(d*z_scaled.conj().square()).real
        x=torch.stack((2*c_eval-1,1-2*log_q/original.LOG_Q_MIN,2*d2,alignment),1)
        raw=self.map(x)
        invariants=torch.stack((alignment,d2),1)
        z_powers=original.base.powers(z_scaled,16)
        phase=z_powers[:,self.residual_p]
        phase=torch.where(self.residual_anti.bool(),phase.conj(),phase)
        deviator=original.base.powers(d_scaled,8)[:,self.residual_q]
        modulation=torch.cat((torch.where(self.direct,alignment[:,None],1.),
                              d2[:,None].expand(-1,36)),dim=1)
        basis=phase*deviator*modulation

        scalar,mass_shift,physical_residual,basis=self.residual_coordinates(
            scalar,raw,invariants,z_powers,alignment,d,basis)
        log_mass=scalar[:,0]+mass_shift[:,0]
        log_odds=scalar[:,1]+mass_shift[:,1]
        i0=log_mass.exp()*(c>0)
        mass=torch.stack((i0,i0*log_odds.sigmoid()),1)

        coeff=raw[:,4:].reshape(len(n),2,-1)*basis[:,None]
        residual=coeff.new_zeros(len(n),2,36).index_add(2,self.residual_slot,coeff)
        residual=gram_action(basis,residual,self.residual_slot)
        local=scalar[:,2:].reshape(len(n),2,36)*z_powers[:,None,self.order]+residual+physical_residual
        world=self.rotate(torch.cat((local.real,local.imag),-1),original.base.reflection_frame(n,v,u))
        feature=world.masked_fill(mass[:,:,None]<1e-14,0.).flatten(1)
        return (feature,mass,log_odds) if return_log_ratio else (feature,mass)

    def residual_coordinates(self,scalar,raw,invariants,z_powers,alignment,d,basis):
        shifts=(raw[:,:4].reshape(-1,2,2)*invariants[:,None]).sum(2)
        return scalar,torch.stack((4*torch.tanh(shifts[:,0]/4),16*torch.tanh(shifts[:,1]/16)),1),0.,basis
