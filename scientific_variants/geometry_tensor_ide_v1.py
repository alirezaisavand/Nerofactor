"""Quadrupole correction to pinned G's two radial specular IDE blocks."""
import inspect
import math
from textwrap import dedent

import torch
from torch import nn
from torch.nn import functional as F

from infrastructure.signatures import require


def outer(a, b):
    return a.unsqueeze(-1) * b.unsqueeze(-2)


def matvec(a, v):
    return (a * v.unsqueeze(-2)).sum(-1)


def tangent_deviator(logits, n):
    """Bound the trace-free part of P S P without a chart or eigensystem."""
    xx, yy, zz, xy, xz, yz = logits.unbind(-1)
    s = torch.stack((xx, xy, xz, xy, yy, yz, xz, yz, zz), -1).reshape(-1, 3, 3)
    sn = matvec(s, n)
    nsn = (sn*n).sum(-1, keepdim=True).unsqueeze(-1)
    nn_t = outer(n, n)
    p = torch.eye(3, dtype=n.dtype, device=n.device) - nn_t
    tr = (xx + yy + zz)[:, None, None] - nsn
    dev = s - outer(sn, n) - outer(n, sn) + nsn*nn_t - 0.5*tr*p
    # Algebraically dev / sqrt(1 + ||dev||_F^2). Scaling avoids overflow in squaring.
    scale = dev.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
    scaled = dev/scale
    return scaled / (scale.reciprocal().square() + scaled.square().sum((-2, -1), keepdim=True)).sqrt()


def reflected_moment(dev, n, r):
    """Second-moment change under the local differential of specular reflection."""
    cosine = (n*r).sum(-1, keepdim=True).unsqueeze(-1)
    dr = matvec(dev, r)
    radial = (dr*r).sum(-1, keepdim=True).unsqueeze(-1)
    return cosine.square()*dev - cosine*(outer(n, dr)+outer(dr, n)) + radial*(outer(n, n)-outer(r, r))


def quadrupole(moment):
    # Same complex SH normalization, phase and m order as G's ref_utils.
    a = math.sqrt(5/(16*math.pi))
    b = math.sqrt(15/(8*math.pi))
    c = math.sqrt(15/(32*math.pi))
    x, y, z = moment.unbind(-2)
    real = torch.stack((3*a*z[:, 2], -b*x[:, 2], c*(x[:, 0]-y[:, 1])), -1)
    imag = torch.stack((torch.zeros_like(x[:, 0]), -b*y[:, 2], 2*c*x[:, 1]), -1)
    return real, imag


def corrected_block(ide, bandwidth, moment):
    # Degrees 1,2,4,8,16 have 2,3,5,9,17 coefficients per real/imag half.
    scale = bandwidth*torch.exp(-3*bandwidth)
    real, imag = moment
    return torch.cat((ide[:, :2], ide[:, 2:5]+scale*real, ide[:, 5:38],
                      ide[:, 38:41]+scale*imag, ide[:, 41:]), -1)


def bind_method(original, replacements, **bindings):
    """Local derivative of the pinned function, retaining every other native operation."""
    src = dedent(inspect.getsource(original))
    for old, new in replacements:
        require(src.count(old) == 1, 'Unexpected pinned source in '+original.__name__)
        src = src.replace(old, new)
    namespace = dict(original.__globals__, **bindings)
    exec(compile(src, '<gate24-'+original.__name__+'>', 'exec'), namespace)
    return namespace[original.__name__]


def appearance_class(parent):
    class TensorAppearance(parent):
        def __init__(self, cfg):
            super().__init__(cfg)
            require(not self.cfg['sphere_direction'] and not self.cfg['human_light'],
                    'Expected Bell directional appearance')
            # These factories consume no CPU/CUDA random draws.
            self.moment_weight = nn.Parameter(torch.zeros(6, 256))
            self.moment_bias = nn.Parameter(torch.zeros(6))

        def specular_features(self, features, n, r, rx, ry, ide_x, ide_y):
            logits = F.linear(features, self.moment_weight, self.moment_bias)
            correction = quadrupole(reflected_moment(tangent_deviator(logits, n), n, r))
            return torch.cat((corrected_block(ide_x, rx, correction),
                              corrected_block(ide_y, ry, correction)), -1)

    # Pass the normalized SDF gradient explicitly. No mutable per-call cache or hook.
    TensorAppearance.forward = bind_method(parent.forward, [
        ('human_poses, step)', 'human_poses, step, normals=normals)')])
    TensorAppearance.predict_specular_lights = bind_method(parent.predict_specular_lights, [
        ('human_poses, step):', 'human_poses, step, normals):'),
        ('torch.cat([ref_roughness_x, ref_roughness_y], -1)',
         'self.specular_features(feature_vectors, normals, reflective, roughness_x, roughness_y, ref_roughness_x, ref_roughness_y)')])
    return TensorAppearance
