"""A one-sided penalty on the upper eigenvalue of the existing D9 pre-bound map."""
import math
from types import FunctionType, SimpleNamespace

import numpy as np

KNEE = 2.
SCALE = .01 * math.sqrt(.001)
CAP = .01
ADAM_EPS = 1e-4
MID = (1+.04**2)/2
SPAN = (1-.04**2)/2


def encode_width(width):
    y=(width**2-MID)/SPAN
    return y/np.sqrt(1-y*y)


def escape_steps(width,g,lr):
    """A cold scalar Adam step in z and a capped signed physical step in w."""
    y=(width**2-MID)/SPAN
    z=encode_width(width)
    J=SPAN*(1-y*y)**1.5/(2*width)
    gz=g*J
    updated=z-lr*gz/(np.abs(gz)+ADAM_EPS)
    decoded=np.sqrt(MID+SPAN*updated/np.sqrt(1+updated**2))
    original=np.clip(decoded,width-CAP,width+CAP)
    physical=width-np.sign(g)*CAP
    return original,physical,z,J


def largest(torch,matrix):
    a,d,b=matrix[...,0,0],matrix[...,1,1],matrix[...,0,1]
    return (a+d)/2+torch.linalg.norm(torch.stack(((a-d)/2,b),dim=-1),dim=-1)


def cost(torch,upper):
    return .5*SCALE*((upper-KNEE).clamp_min(0)/KNEE).square().mean()


def observe_shader(base,acquisition):
    """Observe the exact matrix entering bounded_local without a second network query."""
    import torch
    from scientific_variants.donut_tensor_initialization_d9 import ambient_from_start

    predict=base.predict_tensor
    tensor=ambient_from_start.__globals__['tensor']

    def capture(matrix):
        acquisition.record_upper(largest(torch,matrix))
        return tensor.bounded_local(matrix)

    observed_tensor=SimpleNamespace(bounded_local=capture)
    observed_start=FunctionType(ambient_from_start.__code__,
                                dict(ambient_from_start.__globals__,tensor=observed_tensor))
    observed_predict=FunctionType(predict.__code__,dict(predict.__globals__,ambient_from_start=observed_start))

    class Observed(base):
        def predict_tensor(self,points,normals):
            call=observed_predict if acquisition.observe_upper else predict
            return call(self,points,normals)

    return Observed
