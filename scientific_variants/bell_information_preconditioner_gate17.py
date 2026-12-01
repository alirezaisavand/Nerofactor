"""Physical-coordinate preconditioning of the photometric tensor cotangent."""
import math

import torch

from infrastructure.signatures import require
from infrastructure.surface_q_regularization import normal_transport
from scientific_variants.donut_log_tensor_d11 import tangent_log
from scientific_variants.donut_tensor_d8 import symmetric


def pack(matrix):
    a, d = matrix[..., 0, 0], matrix[..., 1, 1]
    return torch.stack(((a+d)/2, (a-d)/2, (matrix[..., 0, 1]+matrix[..., 1, 0])/2), -1)


def unpack(coordinates):
    mean, diagonal, off_diagonal = coordinates.unbind(-1)
    return symmetric(mean+diagonal, mean-diagonal, off_diagonal)


def encode(q, scale):
    return pack(tangent_log(q))/(2*scale)


def decode(coordinates, scale):
    """Exp of the symmetric log tensor, including its isotropic derivative."""
    center, a, b = (2*scale*coordinates).unbind(-1)
    r2 = a.square()+b.square()
    near = r2 <= 1e-8
    r = torch.where(near, torch.ones_like(r2), r2).sqrt()
    cosh = torch.where(near, 1+r2*(.5+r2/24), r.cosh())
    sinhc = torch.where(near, 1+r2*(1/6+r2/120), r.sinh()/r)
    return center.exp()[..., None, None]*symmetric(cosh+a*sinhc, cosh-a*sinhc, b*sinhc)


def information(jacobian, residual, policy):
    """Average Charbonnier GN information, marginalized over RGB and metallic."""
    require(jacobian.ndim==3 and jacobian.shape[1:]==(3,7) and len(jacobian)>=2
            and residual.shape==jacobian.shape[:2]
            and bool(torch.isfinite(jacobian).all() & torch.isfinite(residual).all()), 'Invalid fitting RGB Jacobian or residual')
    epsilon = policy['charbonnier_epsilon']
    r = residual.double()[...,None]
    s = (r.square().sum(1,keepdim=True)+epsilon).sqrt()
    # Positive square root of the exact RGB-space Hessian. Rationalization
    # avoids division by squared residual at a perfect photometric fit.
    j = jacobian.double()
    j = j/s.sqrt() - (r@(r.transpose(-1,-2)@j))/(s*s.sqrt()*(s+math.sqrt(epsilon)))
    j = j.reshape(-1,7)/math.sqrt(len(jacobian))
    x, y = j[:, :3], j[:, 3:]
    floor = policy['damping_floor']
    nuisance = floor + policy['nuisance_damping_fraction']*j.square().sum()/7
    eye4 = torch.eye(4, dtype=j.dtype, device=j.device)
    k = torch.linalg.solve(y.T@y+nuisance*eye4, y.T@x)
    residual = x-y@k
    # The PSD form avoids cancellation of two similarly sized Gram matrices.
    s = residual.T@residual+nuisance*(k.T@k)
    spectrum, axes = torch.linalg.eigh(s)
    require(bool(torch.isfinite(spectrum).all() & (spectrum >= -floor).all()), 'Invalid projected information')
    spectrum = spectrum.clamp_min(0)
    damping = floor+policy['tensor_damping_fraction']*spectrum.mean()
    nominal = ((spectrum[1]+damping)/(spectrum+damping)).clamp(*policy['gain_bounds'])
    gain = 1+(spectrum/(spectrum+damping))*(nominal-1)
    adjustment = (axes*(gain-1))@axes.T
    singular = torch.svd(j,compute_uv=False).S
    if singular.numel()<7:
        singular = torch.cat((singular,j.new_zeros(7-singular.numel())))
    return adjustment, dict(full_singular_values=singular.tolist(), projected_eigenvalues=spectrum.tolist(),
                            gains=gain.tolist(), nuisance_damping=float(nuisance), tensor_damping=float(damping),
                            unresolved=int((spectrum<=damping).sum()))


def neighbors(points, normals, anchors, anchor_normals, policy):
    distance = (points[:,None]-anchors[None]).square().sum(-1)
    compatible = normals@anchor_normals.T >= policy['normal_cosine_min']
    closest, index = torch.where(compatible,distance,torch.full_like(distance,float('inf'))).min(-1)
    weight = (1-closest/policy['radius']**2).clamp(0,1).square()
    return index, weight


def frame_map(source_normal, target_normal, source_frame, target_frame):
    """Coordinate conjugation induced by minimal normal transport."""
    source_normal = torch.nn.functional.normalize(source_normal.double(),dim=-1)
    target_normal = torch.nn.functional.normalize(target_normal.double(),dim=-1)
    rotation = normal_transport(source_normal,target_normal,torch)
    r = target_frame.double().transpose(-1,-2)@rotation@source_frame.double()
    basis = unpack(torch.eye(3,dtype=r.dtype,device=r.device))
    return pack(r[:,None]@basis@r[:,None].transpose(-1,-2)).transpose(-1,-2)


def photo_correction(photo, q, adjustment, scale):
    """Zero-valued surrogate that modifies only d(photo)/d(Q)."""
    if not bool(adjustment.ne(0).any()):
        return photo.new_zeros(()), None
    gq, = torch.autograd.grad(photo,q,retain_graph=True)
    coordinates = encode(q,scale)
    x = coordinates.detach().requires_grad_()
    gz, = torch.autograd.grad(decode(x,scale),x,gq.detach())
    change = (adjustment.detach()@gz[...,None]).squeeze(-1)
    return ((coordinates-coordinates.detach())*change.detach()).sum(), torch.stack((gz.square().sum(),
              change.square().sum(),(gz*change).sum())).detach()
