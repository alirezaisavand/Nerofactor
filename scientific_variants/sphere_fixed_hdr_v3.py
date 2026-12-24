"""Differentiable lookup of the authored Sphere HDR on fixed-light training rays."""
import math

from experiments.analyze_sphere_stage2_reference import STRENGTH


def lookup(torch, hdr, directions):
    """Evaluate the original periodic bilinear texture in scene-linear RGB.

    Longitude is canonical at an exact pole. Both angular coordinates are
    locally assigned zero transverse derivative there, where longitude is
    undefined. Non-pole directions retain the derivative of the texture map.
    """
    x, y, z = directions.double().unbind(-1)
    pole = (x == 0) & (y == 0)
    safe_x = torch.where(pole, torch.ones_like(x), x)
    safe_y = torch.where(pole, torch.zeros_like(y), y)
    radius = torch.sqrt(safe_x.square()+safe_y.square())
    radius = torch.where(pole, torch.zeros_like(radius), radius)
    height, width = hdr.shape[:2]
    u = torch.remainder(.5-torch.atan2(safe_y, safe_x)/(2*math.pi), 1.)
    v = torch.atan2(radius, z)/math.pi
    x, y = u*width-.5, v*height-.5
    x0, y0 = x.floor().long(), y.floor().long()
    a, b = (x-x0)[..., None], (y-y0)[..., None]
    h0, h1 = y0.clamp(0,height-1), (y0+1).clamp(0,height-1)
    w0, w1 = x0%width, (x0+1)%width
    upper = (1-a)*hdr[h0,w0]+a*hdr[h0,w1]
    lower = (1-a)*hdr[h1,w0]+a*hdr[h1,w1]
    return (STRENGTH*((1-b)*upper+b*lower)).to(directions.dtype)
