"""Support-adapted deterministic integration of Gate 28's two SPD moments."""
import math

import torch
from torch.utils.checkpoint import checkpoint

from scientific_variants import donut_tensor_d8 as spd
from scientific_variants import geometry_spd_appearance_gate28 as legacy

VARIANT = 'geometry_physical_spd_support_v1'
RULES = (legacy.Rule(10, 8), legacy.Rule(12, 10), legacy.Rule(16, 12))
BLEND_START = .02
BLEND_END = .08

_appearance_class_v1 = legacy.appearance_class


def blend_weight(tangent_view):
    radius2 = tangent_view.square().sum(-1)
    t = ((radius2 - BLEND_START**2) / (BLEND_END**2 - BLEND_START**2)).clamp(0, 1)
    return t.square()*t*(10 + t*(-15 + 6*t))


def geometry(q, tangent, normal, outgoing):
    root, _, _ = spd.factor(q)
    u = tangent.to(q.dtype)
    v = outgoing.to(q.dtype)
    n = normal.to(q.dtype)
    vt = (v[:, None] @ u).squeeze(1)
    cosine = (v*n).sum(-1, keepdim=True)
    return root, u, n, vt, cosine


def support_angles(root, tangent_view, cosine, angular_nodes, angular_weights):
    """Place nodes near a=0, where c+2ar-cbr² changes radial support."""
    pole = (tangent_view[:, None] @ root).squeeze(1)
    magnitude = torch.linalg.norm(pole, dim=-1, keepdim=True)
    axis = pole/magnitude
    crossed = torch.stack((-axis[:, 1], axis[:, 0]), dim=-1)
    transition_width = torch.linalg.norm((crossed[:, None] @ root).squeeze(1), dim=-1, keepdim=True)
    # Invert δ = λ sinh(u asinh((π/2)/λ)). Crossing point δ=0
    # has a=0 and scale λ=c sqrt(b at the crossing)/||Q^(1/2) vt||.
    scale = cosine*transition_width/magnitude
    stretch = torch.asinh((math.pi/2)/scale)
    at = stretch*angular_nodes
    delta = scale*at.sinh()
    jacobian = scale*stretch*at.cosh()
    sx = root.new_tensor([1., -1., -1., 1.])[:, None]
    sy = root.new_tensor([1., 1., -1., -1.])[:, None]
    qx = delta.sin()[:, None]*sx
    qy = delta.cos()[:, None]*sy
    ring = torch.stack((qx, qy), -1).flatten(1, 2)
    direction = ring @ legacy.circle_rotation(axis).transpose(-1, -2)
    weights = ((jacobian*angular_weights/(2*math.pi))[:, None].expand(-1, 4, -1)).flatten(1)
    return direction, weights


def radial_kernel(root, u, n, vt, cosine, angular, weights, radial_nodes, radial_weights):
    """Gate 28's direct-radius rule, including its radius-six negligible tail bound."""
    direction = angular @ root
    a = (direction*vt[:, None]).sum(-1)
    b = direction.square().sum(-1)
    discriminant = torch.sqrt(a.square() + cosine.square()*b)
    positive = a >= 0
    tail_inside = cosine + 12*a - 36*cosine*b >= 0
    divisor = torch.where(positive & ~tail_inside, cosine*b, torch.ones_like(a))
    lower_divisor = torch.where(positive, torch.ones_like(a), discriminant-a)
    stop = torch.where(positive, (a+discriminant)/divisor, cosine/lower_divisor)
    length = torch.where(tail_inside, torch.full_like(stop, 6.), stop)
    r = length[..., None]*radial_nodes
    probability = 2*r*torch.exp(-r.square())*length[..., None]*radial_weights*weights[..., None]
    ch = torch.rsqrt(1+b[..., None]*r.square())
    oh = (cosine[..., None]+a[..., None]*r)*ch
    ci = 2*oh*ch-cosine[..., None]
    planar = 2*(oh*ch*r)[..., None]*direction[:, :, None] - vt[:, None, None]
    wi = planar.flatten(1, 2) @ u.transpose(-1, -2) + ci.flatten(1)[..., None]*n[:, None]
    weight = (ci.clamp_min(0)/ch*probability).flatten(1)
    return wi, weight, (1-oh.clamp(0, 1)).pow(5).flatten(1)


def integrate(q, tangent, normal, outgoing, rule, reduce, *, charge=None):
    """Reduce chart/aligned directions, then blend their raw integrals."""
    data = geometry(q, tangent, normal, outgoing)
    root, _, _, vt, cosine = data
    radial, rw, angular, aw = (root.new_tensor(t) for t in legacy.quadrature(rule))
    alpha = blend_weight(vt)
    facing = cosine[:, 0] > 0
    output = None
    for aligned, factor in ((False, 1-alpha), (True, alpha)):
        idx = torch.nonzero(facing & (factor > 0), as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        if charge is not None:
            charge(idx.numel()*rule.slots)
        sample = tuple(x[idx] for x in data)
        if aligned:
            circle, weight = support_angles(sample[0], sample[3], sample[4], radial.new_tensor(
                legacy.quadrature(legacy.Rule(rule.quadrant, rule.quadrant))[0]), 4*aw[:rule.quadrant])
        else:
            circle, weight = angular.expand(idx.numel(), -1, -1), aw.expand(idx.numel(), -1)
        sample = radial_kernel(*sample, circle, weight, radial, rw)
        values = reduce(*sample)
        shape = (-1,) + (1,)*(values.ndim-1)
        scaled = values*factor[idx].reshape(shape)
        if output is None:
            output = scaled.new_zeros((len(q), *scaled.shape[1:]))
        output = output.index_add(0, idx, scaled)
    return output


def moments(q, tangent, normal, outgoing, rule, *, charge=None):
    dtype = normal.dtype
    orders, matrix = legacy.harmonic_polynomials()
    polynomial = orders, normal.new_tensor(matrix)

    def reduce(wi, weight, fifth):
        y = legacy.harmonics(wi.to(dtype), polynomial)
        w = torch.stack((weight, weight*fifth), dim=1)
        mass = w.sum(-1, keepdim=True)
        # Float64 measures, narrowed for the native feature matrix product.
        integral = (w.to(dtype) @ y).to(mass.dtype)
        return torch.cat((integral, mass), -1)

    value = integrate(q, tangent, normal, outgoing, rule, reduce, charge=charge)
    if value is None:
        # Preserve the zero physical gradient on an entirely back-facing chunk.
        zero = (q.sum(dim=(1, 2))*0).to(dtype)[:, None]
        return zero.expand(-1, 144), zero.expand(-1, 2)
    mass = value[:, :, -1:]
    blocks = (value[:, :, :-1]/mass.clamp_min(1e-14)).masked_fill(mass < 1e-14, 0.)
    return blocks.flatten(1).to(dtype), mass.squeeze(-1).to(dtype)


def bounded_moments(q, tangent, n, v, rule, *, charge=None):
    if not len(q):
        return n.new_empty((0, 144)), n.new_empty((0, 2))

    def run(q, tangent, n, v):
        return moments(q, tangent, n, v, rule, charge=charge)

    parts = []
    for args in zip(*(x.split(legacy.CHUNK) for x in (q, tangent, n, v))):
        active = torch.is_grad_enabled() and any(x.requires_grad for x in args)
        parts.append(checkpoint(run, *args, preserve_rng_state=False) if active else run(*args))
    return tuple(torch.cat(block) for block in zip(*parts))


def appearance_class(parent, rule, *, charge=None):
    inherited = _appearance_class_v1(parent, rule, charge=charge)
    class SupportAwareAppearance(inherited):
        appearance_variant = VARIANT

        def integrated(self, features, normals, view):
            q, tangent = self.physical_tensor(features, normals)
            angular, mass = bounded_moments(q, tangent, normals, view, rule, charge=charge)
            roughness = torch.linalg.det(q).sqrt().to(normals.dtype)[:, None]
            return angular, mass, roughness

    return SupportAwareAppearance
