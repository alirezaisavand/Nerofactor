"""Geometry-stage SPD angular moments and shared Kurt/Beckmann reflectance."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from infrastructure.signatures import require
from scientific_variants import donut_tensor_d8 as spd
from scientific_variants.geometry_appearance_gate27 import coefficients
from scientific_variants.geometry_tensor_ide_v1 import bind_method

VARIANT = 'geometry_physical_spd_moments_v1'
INITIAL_WIDTH = .5
CHUNK = 32


@dataclass(frozen=True)
class Rule:
    radial: int
    quadrant: int
    measure: str = 'radius'

    def __post_init__(self):
        require(self.radial >= 2 and self.quadrant >= 2 and self.measure in ('radius', 'cdf'),
                'Invalid SPD moment quadrature rule')

    @property
    def slots(self):
        return 4 * self.radial * self.quadrant


@lru_cache(maxsize=16)
def quadrature(rule):
    """Host constants only. The rule is selected before any geometry fitting."""
    radial, wr = np.polynomial.legendre.leggauss(rule.radial)
    a, wa = np.polynomial.legendre.leggauss(rule.quadrant)
    phi = np.concatenate([(a+1)*np.pi/4 + i*np.pi/2 for i in range(4)])
    return (radial+1)/2, wr/2, np.stack((np.cos(phi), np.sin(phi)), -1), np.tile(wa/8, 4)


@lru_cache(maxsize=1)
def harmonic_polynomials():
    order, monomials = coefficients()
    # Changing polynomial basis preserves the pinned SH layout and definitions.
    # Chebyshev powers stay bounded near the polar axis, avoiding monomial
    # cancellation in the high degrees of the inherited float32 implementation.
    from scientific_variants.geometry_appearance_gate27 import NATIVE, source_definitions
    helper = source_definitions(NATIVE/'utils/ref_utils.py',
        {'generalized_binomial_coeff', 'assoc_legendre_coeff', 'sph_harm_coeff'},
        dict(np=np, math=math))
    transform = np.zeros_like(monomials)
    for j, (m, l) in enumerate(order.T):
        c = np.polynomial.chebyshev.poly2cheb(
            [helper.sph_harm_coeff(l, m, k) for k in range(l-m+1)])
        transform[:len(c), j] = c
    return order[0].tolist(), transform


def harmonics(wi, polynomials):
    """Same 72 real/imag channels as native IDE at zero bandwidth."""
    orders, matrix = polynomials
    x, y, z = wi.unbind(-1)
    terms = [torch.ones_like(z), z]
    for _ in range(2, 17):
        terms.append(2*z*terms[-1] - terms[-2])
    polys = torch.stack(terms, -1) @ matrix
    phase = torch.complex(x, y)
    phases = [torch.ones_like(phase)]
    for _ in range(16):
        phases.append(phases[-1]*phase)
    value = polys * torch.stack(phases, -1)[..., orders]
    return torch.cat((value.real, value.imag), -1)


def circle_rotation(cs):
    """Column 0 is the pole of the azimuth quadrants in whitened slope space."""
    c, s = cs.unbind(-1)
    return torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)


def slope_rule(q, tangent, n, v, nodes, measure, gauge='view'):
    """Positive-facing exact radial support, using the principal square root."""
    t, tw, ring, aw = nodes
    root, _, _ = spd.factor(q)
    u = tangent.to(q.dtype)
    vt = (v.to(q.dtype)[:, None] @ u).squeeze(1)
    cosine = (v.to(q.dtype)*n.to(q.dtype)).sum(-1, keepdim=True)
    facing = cosine > 0
    c = torch.where(facing, cosine, torch.ones_like(cosine))
    pole = (vt[:, None] @ root).squeeze(1)
    magnitude = torch.linalg.norm(pole, dim=-1, keepdim=True)
    # At normal incidence the view-aligned angle is undefined. The fallback
    # chart is a numerical gauge. Both gauges integrate the same physical Q.
    use_view = (vt.square().sum(-1, keepdim=True) > .04**2) & (gauge == 'view')
    xy = torch.where(use_view, pole/magnitude.clamp_min(1e-12), pole.new_tensor([1., 0.]))
    az = ring @ circle_rotation(xy).transpose(-1, -2)
    direction = az @ root
    a = (direction*vt[:, None]).sum(-1)
    b = direction.square().sum(-1)
    d = torch.sqrt(a.square() + c.square()*b)
    # Use a bounded denominator for the inactive branch as well. A cap at
    # radius six avoids a huge positive root arbitrarily close to the horizon.
    positive = a >= 0
    if measure == 'radius':
        inside = c + 12*a - 36*c*b >= 0
        divide = torch.where(positive & ~inside, c*b, torch.ones_like(a))
        stop = torch.where(positive, (a+d)/divide, c/(d-a).clamp_min(1e-15))
        length = torch.where(inside, torch.full_like(stop, 6.), stop)
        r = length[..., None]*t
        probability = (2*r*torch.exp(-r.square()))*length[..., None]*tw
    else:
        l = (a+d)/(c*b).clamp_min(1e-30)
        h = c/(d-a).clamp_min(1e-15)
        mass = -torch.expm1(-torch.where(positive,l,h).square())
        r = torch.sqrt(-torch.log1p(-mass[..., None]*t))
        probability = mass[..., None]*tw
    probability = probability * aw[:, None]
    ch = torch.rsqrt(1+b[..., None]*r.square())
    oh = (c[..., None]+a[..., None]*r)*ch
    ci = 2*oh*ch-c[..., None]
    # Form the unit reflected direction in tangent coordinates before mapping
    # to the world frame. Give back-facing points zero specular energy.
    planar = 2*(oh*ch*r)[..., None]*direction[:, :, None] - vt[:, None, None]
    wi = planar.reshape(len(q), -1, 2) @ u.transpose(-1, -2)
    wi = wi + ci.reshape(len(q), -1, 1)*n.to(q.dtype)[:, None]
    weight = torch.where(facing[..., None], ci.clamp_min(0)/ch * probability, 0.)
    fifth = (1-oh.clamp(0, 1)).pow(5)
    return wi, weight.flatten(1), fifth.flatten(1)


def moments(q, tangent, n, v, rule, *, gauge='view', charge=None):
    if charge is not None:
        charge(len(q)*rule.slots)
    dtype = n.dtype
    nodes = tuple(n.new_tensor(x, dtype=q.dtype) for x in quadrature(rule))
    wi, w, f = slope_rule(q, tangent, n, v, nodes, rule.measure, gauge)
    order, matrix = harmonic_polynomials()
    harmonic = harmonics(wi.to(dtype), (order, n.new_tensor(matrix)))
    weights = torch.stack((w, w*f), 1)
    mass = weights.sum(-1)
    ratio = (weights / mass[..., None].clamp_min(1e-14)).to(dtype)
    blocks = (ratio @ harmonic).masked_fill(mass[..., None] < 1e-14, 0.)
    return blocks.flatten(1), mass.to(dtype)


def bounded_moments(q, tangent, n, v, rule, *, chunk=CHUNK, recompute=True, charge=None):
    """Recompute each moment chunk during native loss.backward to bound memory."""
    if not len(n):
        return n.new_empty((0, 144)), n.new_empty((0, 2))

    def run(q, tangent, n, v):
        return moments(q, tangent, n, v, rule, charge=charge)

    def apply(inputs):
        if recompute and torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
            return checkpoint(run, *inputs, preserve_rng_state=False)
        return run(*inputs)

    parts = [apply(inputs) for inputs in zip(*(x.split(chunk) for x in (q,tangent,n,v)))]
    return tuple(torch.cat(block) for block in zip(*parts))


def reflectance(mass, f0):
    return f0*mass[:, :1] + (1-f0)*mass[:, 1:]


@torch.no_grad()
def physical_export(q, tangent):
    """Report physical widths and director validity without eigenvector gradients."""
    major, minor, director, _ = spd.export_axes(q, tangent)
    half_trace = (q[:,0,0]+q[:,1,1])/2
    deviator = torch.stack(((q[:,0,0]-q[:,1,1])/2,q[:,0,1]),-1)
    gap = (torch.linalg.norm(deviator,dim=-1)/half_trace)[:,None]
    # The axis at exactly repeated widths is only a coordinate placeholder.
    return dict(world_Q=spd.world_tensor(q,tangent), major=major, minor=minor,
                principal_director=director, orientation_defined=gap>0,
                orientation_eligible=gap>=.1, gap=gap)


def appearance_class(parent, rule, *, charge=None):
    """Keep pinned G's two lighting MLPs, diffuse route and occlusion mixing."""
    class PhysicalSPDAppearance(parent):
        appearance_variant = VARIANT

        def __init__(self, cfg):
            super().__init__(cfg)
            require(not self.cfg['sphere_direction'] and not self.cfg['human_light'],
                    'Physical SPD appearance requires directional Bell-style lighting')
            # Keep the original state/optimizer inventory and RNG. The two
            # radial heads and FG table remain in the state but are inactive.
            like = self.albedo_predictor[0].weight
            self.spd_weight = nn.Parameter(like.new_zeros(6, 256))
            self.spd_bias = nn.Parameter(like.new_zeros(6))

        def physical_tensor(self, features, normal):
            tangent = spd.frame(normal)
            q = spd.ambient_q(F.linear(features, self.spd_weight, self.spd_bias),
                              tangent, initial_width=INITIAL_WIDTH)
            return q, tangent

        def integrated(self, features, normals, view):
            q, tangent = self.physical_tensor(features, normals)
            angular, mass = bounded_moments(q, tangent, normals, view, rule, charge=charge)
            # Native intermediate-result API expects a scalar roughness map.
            roughness = torch.linalg.det(q).sqrt().to(normals.dtype)[:, None]
            return angular, mass, roughness

        def predict_materials(self, points, feature_vectors, normals=None):
            require(normals is not None, 'Physical SPD material export requires SDF normals')
            q, _ = self.physical_tensor(feature_vectors, F.normalize(normals,dim=-1))
            x = torch.cat((feature_vectors, points), -1)
            return self.metallic_predictor(x), torch.linalg.det(q).sqrt().to(x.dtype)[:, None], self.albedo_predictor(x)

    ray_light = parent.predict_specular_lights
    original_features = (
        'ref_roughness_x = self.sph_enc(reflective, roughness_x)\n'
        '    ref_roughness_y = self.sph_enc(reflective, roughness_y)\n'
        '    roughness = torch.sqrt(roughness_x * roughness_y + 1e-6)  # pn,1\n'
        '    ref_roughness = torch.cat([ref_roughness_x, ref_roughness_y], -1)  # pn,72*2'
    )
    PhysicalSPDAppearance.predict_specular_lights = bind_method(ray_light, [
        ('roughness_x, roughness_y, human_poses, step):', 'ref_roughness, roughness, human_poses, step):'),
        (original_features, '# Gate 28 supplies both integrated blocks and scalar diagnostic.')])
    original_roughness = (
        'roughness_x = self.roughness_predictor_x(torch.cat([feature_vectors, points], -1))\n'
        '    roughness_y = self.roughness_predictor_y(torch.cat([feature_vectors, points], -1))\n'
        '    roughness = torch.sqrt(roughness_x * roughness_y + 1e-6)'
    )
    original_reflectance = (
        'fg_uv = torch.cat([torch.clamp(NoV, min=0.0, max=1.0), torch.clamp(roughness, min=0.0, max=1.0)], -1)\n'
        '    pn, bn = points.shape[0], 1\n'
        "    fg_lookup = dr.texture(self.FG_LUT, fg_uv.reshape(1, pn // bn, bn, -1).contiguous(), filter_mode='linear',\n"
        "                           boundary_mode='clamp').reshape(pn, 2)\n"
        '    specular_ref = (specular_albedo * fg_lookup[:, 0:1] + fg_lookup[:, 1:2])'
    )
    PhysicalSPDAppearance.forward = bind_method(parent.forward, [
        ('    NoV = torch.sum(normals * view_dirs, -1, keepdim=True)\n',''),
        (original_roughness, 'angular, mass, roughness = self.integrated(feature_vectors, normals, view_dirs)'),
        ('roughness_x, roughness_y,\n', 'angular, roughness,\n'),
        (original_reflectance, 'specular_ref = reflectance(mass, specular_albedo)')], reflectance=reflectance)
    return PhysicalSPDAppearance


@contextmanager
def selected_appearance(rule, *, charge=None):
    """Use inside a separately approved Gate 22-derived native worker."""
    from network import field, renderer
    require(field.AppShadingNetwork is renderer.AppShadingNetwork, 'Unexpected G appearance class')
    derivative = appearance_class(field.AppShadingNetwork, rule, charge=charge)
    with patch.object(field, 'AppShadingNetwork', derivative), patch.object(renderer, 'AppShadingNetwork', derivative):
        yield derivative
