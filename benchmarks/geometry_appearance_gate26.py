"""CPU local Kurt appearance, native-band analytic proxies and transported frames."""
from math import pi

import numpy as np
from scipy.special import eval_legendre
import torch

from benchmarks.beckmann_reflectance_v2 import integrate as unit_reflectance, nodes, radial_domain
from scientific_variants.geometry_tensor_ide_v1 import reflected_moment, tangent_deviator

DEGREES = (1, 2, 4, 8, 16)
METHODS = ('shared_bandwidth', 'A', 'B', 'C', 'D', 'E_iso', 'E', 'F', 'band_reference', 'reference')
COMPONENTS = ('diffuse', 'specular', 'total')


def transported(offsets, orientation):
    """Minimal rotation of [major, minor, normal] from the reference plane."""
    u = np.asarray(offsets, dtype=np.float64)
    x, y = u.T
    zero = np.zeros_like(x)
    cross = np.stack((zero, zero, x, zero, zero, y, -x, -y, zero), axis=1).reshape(-1, 3, 3)
    delta = np.linalg.norm(u, axis=1)[:, None, None]
    rotation = np.eye(3) + np.sinc(delta/pi)*cross + .5*np.sinc(delta/(2*pi))**2*(cross@cross)
    c, s = np.cos(orientation), np.sin(orientation)
    return rotation@np.array([[c,-s,0],[s,c,0],[0,0,1]])


def view(elevation, azimuth):
    el, az = np.deg2rad([elevation, azimuth])
    return np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])


class Environment:
    """Exact environment and its common native sparse SH projection."""
    def __init__(self, definition, charge):
        self.axes = np.array([row['axis'] for row in definition['lobes']], dtype=np.float64)
        self.colors = np.array([row['RGB'] for row in definition['lobes']], dtype=np.float64)
        self.power = np.array([row['power'] for row in definition['lobes']])
        samples, weight = np.polynomial.legendre.leggauss(64)
        x = (1+samples)/2
        charge('light_projection', len(x)*len(self.axes))
        zonal = x[:,None]**self.power[None]
        self.coefficients = {l:(2*l+1)/4*((weight*eval_legendre(l,x))@zonal) for l in (0,*DEGREES)}
        self.dc = np.array(definition['ambient']) + self.coefficients[0]@self.colors
        self.ambient = np.array(definition['ambient'])

    def exact(self, world):
        return self.ambient + ((world@self.axes.T).clip(0,1)**self.power)@self.colors

    def degree(self, dot, degree):
        return (eval_legendre(degree,dot)*self.coefficients[degree])@self.colors

    def higher(self, dot):
        return sum(self.degree(dot,l) for l in (4,8,16))

    def radial(self, reflections, bandwidths):
        dots = reflections@self.axes.T
        terms = {l:self.degree(dots,l)*np.exp(-l*(l+1)/2*bandwidths).mean() for l in DEGREES}
        return self.dc + sum(terms.values()), terms


def slope_rule(local_views, widths, order):
    """Accepted exact-support Beckmann Gaussian slope rule with incident directions."""
    u, wu, phi, wp = nodes(order)
    v = np.asarray(local_views)
    m = np.broadcast_to(widths, (len(v), 2))
    phi = np.arctan2(m[:,1]*v[:,1], m[:,0]*v[:,0])[:,None]+phi
    a, b, stop = radial_domain(v, m, phi)
    umax = -np.expm1(-stop**2)
    radius = np.sqrt(-np.log1p(-umax[:,:,None]*u))
    ch = 1/np.sqrt(1+b[:,:,None]*radius**2)
    hn = np.stack((m[:,0,None,None]*np.cos(phi)[:,:,None]*radius*ch,
                   m[:,1,None,None]*np.sin(phi)[:,:,None]*radius*ch,ch),-1)
    oh = (v[:,2,None,None]+a[:,:,None]*radius)*ch
    wi = 2*oh[...,None]*hn-v[:,None,None,:]
    prob = umax[:,:,None]*wu*wp[None,:,None]/(2*pi)
    return wi.reshape(len(v),-1,3), (wi[...,2]/ch*prob).reshape(len(v),-1), oh.reshape(len(v),-1)


def diffuse_light(frames, lighting, order, charge):
    u, wu, phi, wp = nodes(order)
    radial = np.sqrt(1-u*u)
    local = np.stack(np.broadcast_arrays(np.cos(phi)[:,None]*radial,
                               np.sin(phi)[:,None]*radial,u),-1).reshape(-1,3)
    charge('lambert_light',len(frames)*len(local)*len(lighting))
    world = local@frames.transpose(0,2,1)
    weight = (wp[:,None]*wu*u/pi).ravel()
    return np.stack([weight@light.exact(world) for light in lighting],1)


def physical_specular(frames, outgoing, widths, f0, lighting, order, charge, *, bands):
    count = len(frames)*4*order*order
    charge('slope_reference' if bands else 'small_quadrature',count*len(lighting))
    local_views = (outgoing@frames).reshape(-1,3)
    wi, weight, oh = slope_rule(local_views,widths,order)
    world = wi@frames.transpose(0,2,1)
    kernel = weight[...,None]*(f0+(1-f0)*(1-oh.clip(0,1))[...,None]**5)
    energy = kernel.sum(1)
    rgb = np.empty((len(frames),len(lighting),3))
    moments = np.empty((len(frames),len(lighting),3,3)) if bands else None
    for j,light in enumerate(lighting):
        rgb[:,j] = (kernel*light.exact(world)).sum(1)
        if bands:
            dot = world@light.axes.T
            for i,term in enumerate((light.degree(dot,1),light.degree(dot,2),light.higher(dot))):
                moments[:,j,i] = (kernel*term).sum(1)/energy
    return rgb, energy, moments


def scalar_fg(table, cosine, bandwidths, f0):
    # Native texture coordinates are normalized, with sample centers at (i+.5)/256.
    uv = np.column_stack((cosine,np.full_like(cosine,np.sqrt(np.prod(bandwidths)+1e-6))))
    size = table.shape[0]
    x,y = np.clip(size*uv-.5,0,size-1).T
    x0,y0 = x.astype(int),y.astype(int)
    x1,y1 = np.minimum(x0+1,size-1),np.minimum(y0+1,size-1)
    sx,sy = (x-x0)[:,None],(y-y0)[:,None]
    low = table[y0,x0]*(1-sx)+table[y0,x1]*sx
    high = table[y1,x0]*(1-sx)+table[y1,x1]*sx
    fg = low*(1-sy)+high*sy
    return f0*fg[:,0:1]+fg[:,1:2]


def radial_proxies(frames, outgoing, widths, f0, lighting, table):
    n = frames[:,:,2]
    cosine = n@outgoing
    reflection = 2*cosine[:,None]*n-outgoing
    # Normal-incidence small-slope outgoing variance matches 2*width².
    bandwidths = 2*np.asarray(widths)**2
    energy = scalar_fg(table,cosine,bandwidths,f0)
    q = (frames[:,:,:2]*np.asarray(widths)**2)@frames[:,:,:2].transpose(0,2,1)
    tensor = torch.from_numpy(q/sum(np.asarray(widths)**2))
    logits = tensor[:,(0,1,2,0,0,1),(0,1,2,1,2,2)]
    moment = reflected_moment(tangent_deviator(logits,torch.from_numpy(n)),
                             torch.from_numpy(n),torch.from_numpy(reflection)).numpy()
    scale = (bandwidths*np.exp(-3*bandwidths)).mean()
    common = np.repeat(np.sqrt(np.prod(bandwidths)),2)
    routes = []
    for light in lighting:
        radial, terms = light.radial(reflection,bandwidths)
        # Addition theorem contracts the exact native l=2 perturbation with a zonal light.
        contraction = 1.5*((light.axes@moment)*light.axes).sum(-1)
        correction = scale*(contraction*light.coefficients[2])@light.colors
        routes.append((light.radial(reflection,common)[0],radial,radial+correction,terms[1],terms[2]))
    return np.asarray(routes).transpose(2,0,1,3), energy


def appearance(frames, outgoing, widths, color, metallic, lighting, table, order, charge, small=None, radial=None):
    """Evaluate the common reference and isolated angular/FG contrasts."""
    f0 = .04*(1-metallic)+metallic*color
    physical, energy, moments = physical_specular(frames,outgoing,widths,f0,lighting,order,charge,bands=True)
    cosine = frames[:,:,2]@outgoing
    gmean = np.sqrt(np.prod(widths))
    aligned_views = outgoing@frames
    mono = unit_reflectance(aligned_views,np.full((len(frames),2),gmean),np.broadcast_to(color,(len(frames),3)),
                            np.full(len(frames),metallic),order,batch=len(frames),
                            charge=lambda count,returned: None if returned else charge('isotropic_reflectance',count))
    diffuse = diffuse_light(frames,lighting,max(order//2,12),charge)*color*(1-metallic)
    if small is None:
        small,_,_ = physical_specular(frames,outgoing,widths,f0,lighting,12,charge,bands=False)
    if radial is None:
        charge('radial_light_decodes',len(frames)*len(lighting)*2)
        radial = radial_proxies(frames,outgoing,widths,f0,lighting,table)
    features, fg = radial
    fixed, a, b, base1, base2 = features.transpose(2,0,1,3)
    dc = np.array([light.dc for light in lighting])
    l1,l2,higher = moments.transpose(2,0,1,3)
    degree2 = a-base2+l2
    higher_order = dc+base1+l2+higher
    specular = np.stack((fg[:,None]*fixed,fg[:,None]*a,fg[:,None]*b,fg[:,None]*degree2,
                         fg[:,None]*higher_order,mono['specular'][:,None]*higher_order,
                         energy[:,None]*higher_order,small,energy[:,None]*(dc+l1+l2+higher),physical),axis=1)
    diffuse = np.broadcast_to(diffuse[:,None],specular.shape)
    return np.stack((diffuse,specular,diffuse+specular),axis=-2),small,radial
