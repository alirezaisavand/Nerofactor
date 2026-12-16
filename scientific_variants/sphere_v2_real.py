"""Real arithmetic for the frozen V2 complex contractions on legacy CUDA."""
import torch

from scientific_variants import sphere_anchored_moments as v2


def multiply(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


def powers(r, i, degree):
    real = torch.stack((torch.ones_like(r), r), -1)
    imag = torch.stack((torch.zeros_like(i), i), -1)
    while real.shape[-1] <= degree:
        a, b = multiply(real, imag, real[..., -1:], imag[..., -1:])
        a, b = multiply(a, b, r[..., None], i[..., None])
        real, imag = torch.cat((real, a), -1), torch.cat((imag, b), -1)
    return real[..., :degree+1], imag[..., :degree+1]


class NativeMoments(v2.AnchoredMoments):
    def __init__(self, anchor):
        super().__init__(anchor)
        # Group the same monomials by harmonic. Gather/reduce avoids a CUDA
        # atomic scatter into repeated indices.
        groups = [(self.residual_slot == j).nonzero().flatten().tolist() for j in range(36)]
        cap = max(map(len, groups))
        self.register_buffer('monomials', self.residual_slot.new_tensor(
            [g + [len(self.residual_slot)]*(cap-len(g)) for g in groups]), persistent=False)

    def select(self,values,name):
        return values[...,getattr(self,name)]

    def reduce(self,real,imag,scale):
        def group(values):
            values=values[:,None]*scale
            pad=torch.cat((values,torch.zeros_like(values[...,:1])),-1)
            return pad[:,:,self.monomials].sum(-1)
        return torch.cat((group(real),group(imag)),-1)

    def rotate(self, x, b):
        alt = b[:, 2, 2].abs() > .8
        fixed = self.fixed.to(x)
        a = torch.where(alt[:, None, None], self.swap.to(b) @ b, b)
        s = a[:, :2, 2].square().sum(1).sqrt()
        real = torch.stack((-a[:, 2, 0]/s, a[:, 2, 2], a[:, 0, 2]/s), 1)
        imag = torch.stack((a[:, 2, 1]/s, s, a[:, 1, 2]/s), 1)
        norm = (real.square()+imag.square()).sqrt()
        pr, pi = powers(real/norm, imag/norm, 16)
        for j in range(3):
            if j:
                x = x @ fixed
            a, b = multiply(x[..., :36], x[..., 36:], self.select(pr[:,j], 'order')[:,None], self.select(pi[:,j], 'order')[:,None])
            x = torch.cat((a, b), -1)
        return torch.where(alt[:, None, None], x @ fixed, x)

    def physical(self, n, v, q, u):
        a, b = (v[:, None, :] @ u).squeeze(1).unbind(1)
        rs = torch.rsqrt(a.square()+b.square()+v2.SPIN_SCALE**2)
        zr, zi = a*rs, b*rs
        trace = q[:, 0, 0]+q[:, 1, 1]
        dr, di = (q[:, 0, 0]-q[:, 1, 1])/trace, 2*q[:, 0, 1]/trace
        d2 = dr.square()+di.square()
        ds = torch.rsqrt(d2+v2.DEVIATOR_SCALE**2)
        alignment = dr*(zr.square()-zi.square()) + 2*di*zr*zi
        c = (n*v).sum(-1)
        c_eval, log_q = c.clamp(0., 1.), (.5*trace).log()
        scalar = self.anchor(c_eval, log_q)
        raw = self.map(torch.stack((2*c_eval-1, 1-2*log_q/v2.LOG_Q_MIN, 2*d2, alignment), 1))
        shifts = (raw[:, :4].reshape(-1, 2, 2)*torch.stack((alignment, d2), 1)[:, None]).sum(2)
        i0 = (scalar[:, 0]+4*torch.tanh(shifts[:, 0]/4)).exp()*(c>0)
        mass = torch.stack((i0, i0*(scalar[:, 1]+16*torch.tanh(shifts[:, 1]/16)).sigmoid()), 1)
        pr, pi = powers(zr, zi, 16)
        rr, ri = powers(dr*ds, di*ds, 8)
        im = self.select(pi,'residual_p')
        r, i = multiply(self.select(pr,'residual_p'), torch.where(self.residual_anti.bool(), -im, im),
                        self.select(rr,'residual_q'), self.select(ri,'residual_q'))
        scale = torch.cat((torch.where(self.direct, alignment[:, None], torch.ones_like(alignment[:, None])), d2[:, None].expand(-1, 36)), 1)
        scale = raw[:, 4:].reshape(len(n), 2, -1)*scale[:, None]
        anchor = scalar[:, 2:].reshape(len(n), 2, 36)

        scalar_pair=torch.cat((anchor*self.select(pr,'order')[:,None],
                               anchor*self.select(pi,'order')[:,None]),-1)
        local=scalar_pair+self.reduce(r,i,scale)
        world = self.rotate(local, v2.base.reflection_frame(n, v, u))
        return world.masked_fill(mass[:, :, None]<1e-14, 0.).flatten(1), mass


def bounded_local(x):
    """The same matrix map using even invariants with a finite Hessian at Q=qI."""
    spd = v2.base.spd
    a, d, b = x[:, 0, 0], x[:, 1, 1], x[:, 0, 1]
    center = (a+d)/2
    radius2 = ((a-d)/2).square()+b.square()
    low = 1+center.square()-radius2
    uv = (low.square()+4*radius2).sqrt()
    total = (2*(1+center.square()+radius2+uv)).sqrt()
    negative = low < 0
    numerator = torch.where(negative, 4*radius2/torch.where(negative, uv-low, torch.ones_like(low)), uv+low)
    mean = center*numerator/(uv*total)
    # uv - (center² - radius²) == 1 + uv - low.
    positive = low > 0
    delta = torch.where(positive, 1+4*radius2/torch.where(positive, uv+low, torch.ones_like(low)), uv-low+1)
    span = spd.SPAN*(1+delta)/(uv*total)
    iso = spd.MID+spd.SPAN*mean
    return spd.symmetric(iso+span*(a-d)/2, iso-span*(a-d)/2, span*b)
