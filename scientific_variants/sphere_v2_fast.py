"""Fused reductions for the frozen V2 layout, with higher-order Torch fallbacks."""
from functools import lru_cache
from pathlib import Path

import torch

from scientific_variants import sphere_anchored_moments as anchor
from scientific_variants.sphere_v2_real import NativeMoments


@lru_cache(None)
def kernels():
    from torch.utils.cpp_extension import load

    return load('sphere_v2_fast_kernels', [str(Path(__file__).with_name('sphere_v2_fast_kernels.cu'))],
                extra_cuda_cflags=['--fmad=false'])


def eligible(value):
    return value.is_cuda and value.dtype==torch.float32


class Select(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, index, inverse):
        ctx.save_for_backward(index,inverse)
        return value.index_select(-1,index)

    @staticmethod
    def backward(ctx, grad):
        index,inverse=ctx.saved_tensors
        if torch.is_grad_enabled():
            result=grad.new_zeros((*grad.shape[:-1],len(inverse))).index_add(-1,index,grad)
        else:
            result=kernels().select_backward(grad.contiguous(),inverse)
        return result,None,None


def reduce_reference(real, imag, scale, groups):
    values=torch.stack((real,imag),1)[:,None]*scale[:,:,None]
    padded=torch.cat((values,torch.zeros_like(values[...,:1])),-1)
    return padded[...,groups].sum(-1).flatten(-2)


class Reduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, real, imag, scale, groups, slots):
        ctx.save_for_backward(real,imag,scale,groups,slots)
        return kernels().reduce_forward(real.contiguous(),imag.contiguous(),scale.contiguous(),groups)

    @staticmethod
    def backward(ctx, grad):
        real,imag,scale,groups,slots=ctx.saved_tensors
        if torch.is_grad_enabled():
            gr,gi=grad.reshape(*grad.shape[:-1],2,36).index_select(-1,slots).unbind(-2)
            gradients=((gr*scale).sum(1),(gi*scale).sum(1),gr*real[:,None]+gi*imag[:,None])
        else:
            gradients=kernels().reduce_backward(grad.contiguous(),real.contiguous(),imag.contiguous(),
                                                scale.contiguous(),slots)
        return *gradients,None,None


class Spline(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, i, w, j, u):
        ctx.save_for_backward(table,i,w,j,u)
        return kernels().spline_forward(table,i,w,j,u)

    @staticmethod
    def backward(ctx, grad):
        table,i,w,j,u=ctx.saved_tensors
        if torch.is_grad_enabled():
            cells=table[i[:,:,None],j[:,None,:]]
            projected=(cells*grad[:,None,None,:]).sum(-1)
            dw=(projected*u[:,None]).sum(-1)
            du=(projected*w[:,:,None]).sum(1)
        else:
            dw,du=kernels().spline_backward(grad.contiguous(),table,i,w,j,u)
        return None,None,dw,None,du


class FastAnchor(anchor.ScalarAnchor):
    def forward(self,c,log_q):
        if not eligible(c):
            return super().forward(c,log_q)
        i,w=anchor.spline_axis(self.cosine,c)
        j,u=anchor.spline_axis(self.log_q,log_q)
        return Spline.apply(self.table.contiguous(),i,w,j,u)


class FastMoments(NativeMoments):
    def __init__(self, scalar):
        super().__init__(scalar)
        for name,source in (('order',17),('residual_p',17),('residual_q',9)):
            ids=getattr(self,name)
            groups=[(ids==j).nonzero().flatten().tolist() for j in range(source)]
            width=max(map(len,groups))
            self.register_buffer(name+'_inverse',ids.new_tensor(
                [g+[-1]*(width-len(g)) for g in groups]),persistent=False)

    def select(self,values,name):
        index=getattr(self,name)
        if eligible(values):
            return Select.apply(values,index,getattr(self,name+'_inverse'))
        return values.index_select(-1,index)

    def reduce(self,real,imag,scale):
        if eligible(real):
            return Reduce.apply(real,imag,scale,self.monomials,self.residual_slot)
        return reduce_reference(real,imag,scale,self.monomials)
