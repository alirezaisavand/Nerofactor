"""Scene-independent slope-space teacher and physical derivative coordinates."""
from functools import lru_cache
import math
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import sph_harm_y

from benchmarks.geometry_appearance_gate26 import slope_rule as reference_slopes
from infrastructure.signatures import require
from scientific_variants import geometry_spd_appearance_gate28 as quadrature
from scientific_variants import sphere_moments as moment
from scientific_variants.geometry_appearance_gate27 import local_frame, source_definitions, NATIVE

MASS_FLOOR = 1e-14
INITIAL_WIDTH = .5
CHANNELS = (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)


@lru_cache(maxsize=1)
def polynomials():
    """Native basis in stable FP64 Chebyshev form before any downcast."""
    helper = source_definitions(NATIVE/'utils/ref_utils.py',
        {'generalized_binomial_coeff', 'assoc_legendre_coeff', 'sph_harm_coeff'},
        dict(np=SimpleNamespace(math=math,sqrt=np.sqrt,pi=np.pi,prod=np.prod,arange=np.arange)))
    matrix = np.zeros((17, 36), dtype=np.float64)
    for j, (m, degree) in enumerate(moment.ORDER.T):
        power = [helper.sph_harm_coeff(degree, m, k) for k in range(degree-m+1)]
        coeff = np.polynomial.chebyshev.poly2cheb(power)
        matrix[:len(coeff), j] = coeff
    return moment.ORDER[0].tolist(), torch.from_numpy(matrix)


def integrate(n, v, q, tangent, order, charge, *, independent=False):
    """Return world-space conditional SH blocks and their unconditioned masses."""
    require(n.dtype == torch.float64 and n.device.type == 'cpu', 'Expected CPU FP64 teacher')
    charge(len(n) * 4 * order**2)
    if independent:
        # Separately implemented Gaussian-CDF support mapping in eigen-coordinates.
        eig, axes = np.linalg.eigh(q.numpy())
        frame = np.concatenate((tangent.numpy() @ axes, n.numpy()[..., None]), axis=-1)
        view = np.einsum('bi,bij->bj', v.numpy(), frame)
        active = view[:, 2] > 0
        view[~active] = (0., 0., 1.)
        wi, weight, oh = reference_slopes(view, np.sqrt(eig), order)
        world = wi @ frame.transpose(0, 2, 1)
        m, ell = moment.ORDER
        y = sph_harm_y(ell, m, np.arccos(world[..., 2:3].clip(-1, 1)),
                      np.arctan2(world[..., 1:2], world[..., 0:1]))
        basis = torch.from_numpy(np.concatenate((y.real, y.imag), axis=-1))
        weight[~active] = 0.
        w = torch.from_numpy(weight)
        fifth = torch.from_numpy((1-oh.clip(0, 1))**5)
    else:
        rule = quadrature.Rule(order, order)
        nodes = tuple(torch.as_tensor(x, dtype=n.dtype) for x in quadrature.quadrature(rule))
        wi, w, fifth = quadrature.slope_rule(q, tangent, n, v, nodes, rule.measure)
        basis = quadrature.harmonics(wi, polynomials())
    weights = torch.stack((w, w*fifth), dim=1)
    mass = weights.sum(-1)
    conditional = ((weights @ basis) / mass.clamp_min(MASS_FLOOR)[..., None])
    conditional = conditional.masked_fill(mass[..., None] < MASS_FLOOR, 0.)
    result = torch.cat((conditional.flatten(1), mass), dim=1)
    require(bool(torch.isfinite(result).all()), 'Nonfinite moment teacher output')
    return result


def ambient_from_widths(frame, widths, warp):
    """Invert the planned scalar/deviator map, with an observable ambient cross term."""
    y = (widths.square()-moment.spd.MID) / moment.spd.SPAN
    eig = y / (1-y.square()).sqrt()
    anchor = (INITIAL_WIDTH**2-moment.spd.MID) / moment.spd.SPAN
    mean = eig.mean(1)
    tangent, n = frame[:, :, :2], frame[:, :, 2:]
    dev = (tangent * (eig-mean[:, None])[:, None]) @ tangent.transpose(-1, -2)
    cross = tangent[:, :, :1] @ n.transpose(-1, -2)
    eye = torch.eye(3, dtype=widths.dtype, device=widths.device)
    raw = ((mean-anchor/np.sqrt(1-anchor**2))[:, None, None]*eye
           + dev + warp[:, None, None]*(cross+cross.transpose(-1, -2)))
    return raw[:, CHANNELS[0], CHANNELS[1]]


def physical_state(frame, view, ambient, offset, *, transport=False):
    """Two normal radians and three symmetric log-SPD coordinates.

    The ambient tensor is held fixed for normal motion in the main route.
    The transport control carries the original Q in its moving tangent frame.
    """
    moved = frame @ local_frame(offset[:, :2], torch.zeros_like(offset[:, 0]))
    tangent, n = moved[:, :, :2], moved[:, :, 2]
    q = moment.bandwidth(ambient, frame[:, :, :2] if transport else tangent, 1)
    mean, diag, cross = offset[:, 2:].unbind(1)
    log_step = moment.spd.symmetric(mean+diag, mean-diag, cross) / np.sqrt(2.)
    # Congruence gives dQ = Q^1/2 * d(log_step) * Q^1/2 at zero.
    root = moment.spd.factor(q)[0]
    q = (root @ torch.matrix_exp(log_step.to(root)) @ root).to(n)
    return n, view, q, tangent
