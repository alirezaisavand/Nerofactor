"""Radiance-stratified, nested QMC for the existing independent Kurt integral.

Four equally allocated proposals: both HDR orientations, cosine incidence,
and the Beckmann Gaussian slope distribution (unconditional reflected support).
Each proposal uses a separate fixed scrambled Sobol stream. The balance PDF is
 evaluated for every direction. Lower-hemisphere slope/HDR samples contribute
zero, without conditioning or renormalization.
"""
import numpy as np
from benchmarks.bell_e11 import convergence,TOL
from experiments.sphere_stage2_held import hdr_lookup
from infrastructure.signatures import require

START=13
MAX_LEVEL=18
SEEDS=((603301,603302,603303,603304),(603311,603312,603313,603314))
CHUNK=16384
BATCH=4
PROPOSALS=4


class EnvironmentProposal:
    def __init__(self,torch,hdr):
        self.torch=torch
        h,w=hdr.shape[:2];self.height=h;self.width=w
        # A texel's bilinear footprint reaches its immediate neighbours.
        # Upper RGB envelope and a strictly positive floor define the proposal
        # only; the actual integrand always uses the original bilinear HDR.
        scalar=hdr.double().amax(-1)
        spread=torch.maximum(scalar,torch.roll(scalar,1,1))
        spread=torch.maximum(spread,torch.roll(scalar,-1,1))
        spread=torch.maximum(spread,torch.cat((spread[:1],spread[:-1]),0))
        spread=torch.maximum(spread,torch.cat((spread[1:],spread[-1:]),0))
        edges=torch.cos(torch.arange(h+1,device=hdr.device,dtype=torch.float64)*np.pi/h)
        area=(edges[:-1]-edges[1:])*(2*np.pi/w)
        density=spread+scalar.max()*1e-6+1e-12
        mass=density*area[:,None];total=mass.sum()
        self.density=density/total
        self.edges=edges
        self.cdf=(mass/total).reshape(-1).cumsum(0);self.cdf[-1]=1.

    def sample(self,u,rotated):
        t=self.torch
        ids=t.searchsorted(self.cdf,u[:,0].contiguous(),right=True).clamp(max=self.cdf.numel()-1)
        y=ids//self.width;x=ids%self.width
        z=self.edges[y]+u[:,1]*(self.edges[y+1]-self.edges[y])
        phi=(.5-(x+u[:,2])/self.width)*(2*np.pi)
        radius=t.sqrt((1-z*z).clamp_min(0))
        d=t.stack((radius*t.cos(phi),radius*t.sin(phi),z),-1)
        return t.stack((-d[:,1],d[:,0],d[:,2]),-1) if rotated else d

    def pdf(self,d,rotated):
        t=self.torch
        if rotated:d=t.stack((d[...,1],-d[...,0],d[...,2]),-1)
        u=t.remainder(.5-t.atan2(d[...,1],d[...,0])/(2*np.pi),1.)
        v=t.acos(d[...,2].clamp(-1,1))/np.pi
        x=(u*self.width).long().clamp(max=self.width-1)
        y=(v*self.height).long().clamp(max=self.height-1)
        return self.density[y,x]


def slope_sample(torch,u,n,a,b,widths,wo):
    """Gaussian polar slopes as in beckmann_reflectance_v2, before support clipping."""
    radius=torch.sqrt(-torch.log1p(-u[:,0]));phi=2*np.pi*u[:,1]
    x=widths[:,0,None]*radius*torch.cos(phi)
    y=widths[:,1,None]*radius*torch.sin(phi)
    h=torch.nn.functional.normalize(n[:,None]+x[...,None]*a[:,None]+y[...,None]*b[:,None],dim=-1)
    return 2*(wo[:,None]*h).sum(-1,keepdim=True)*h-wo[:,None]


def mixture_pdf(torch,wi,n,a,b,widths,wo,env):
    """Incident density: D(h) (n.h) / (4 wo.h), including the slope Jacobian."""
    half=torch.nn.functional.normalize(wi+wo[:,None],dim=-1)
    ch=(half*n[:,None]).sum(-1);oh=(half*wo[:,None]).sum(-1)
    ci=(wi*n[:,None]).sum(-1)
    valid=(ch>0)&(oh>0)
    safe=torch.where(valid,ch,torch.ones_like(ch));o=torch.where(valid,oh,torch.ones_like(oh))
    x=(half*a[:,None]).sum(-1)/widths[:,0,None]
    y=(half*b[:,None]).sum(-1)/widths[:,1,None]
    D=torch.exp(-(x*x+y*y)/safe.square())/(np.pi*widths.prod(1)[:,None]*safe.pow(4))
    slope=torch.where(valid,D*safe/(4*o),torch.zeros_like(D))
    return (env.pdf(wi,False)+env.pdf(wi,True)+ci.clamp_min(0)/np.pi+slope)/4


def tapes(torch,device):
    result=[]
    for seeds in SEEDS:
        result.append([torch.quasirandom.SobolEngine(3,scramble=True,seed=seed).draw(2**MAX_LEVEL,dtype=torch.float64).to(device) for seed in seeds])
    return result


def integrate_directions(torch,tracer,pos,n,wo,params,wi,weights,hdr,learned,roles,charge):
    from experiments.bell_quadrature_e11e import query_visibility
    from experiments.bell_highlight_pilot_e11d import kernel_axes
    count=wi.shape[0]*wi.shape[1];charge('directions',count)
    ci=(n[:,None]*wi).sum(-1);valid=ci>0
    # Query only upper-support directions; other slots carry zero weight. Use
    # a harmless upper direction for rectangular padding of the native BVH call.
    query=torch.where(valid[...,None],wi,n[:,None])
    visible,_=query_visibility(torch,tracer,pos,query);visible=visible&valid
    fd,fs=kernel_axes(torch,wi,wo,dict(n=n,**params))
    weight=weights*ci.clamp_min(0)*visible.to(torch.float64)
    rgb=[]
    for role in roles:
        charge('light_direction_slots',count)
        if role=='estimated':
            light=torch.zeros_like(wi)
            if visible.any():light[visible]=learned(wi[visible]).double()
        else:light=hdr_lookup(torch,hdr,wi,role=='rotated')
        rgb.append(torch.stack(((fd*light*weight[...,None]).sum(1),(fs*light*weight[...,None]).sum(1)),1))
    result=torch.stack(rgb,1)
    require(bool(torch.isfinite(result).all()) and bool((result>=0).all()),'Nonfinite/negative integration')
    return result


def suffix(torch,view,field,rows,begin,end,rep,env,hdr,tape,tracer,learned,roles,charge):
    out=np.zeros((len(rows),len(roles),2,3),np.float64)
    device=hdr.device
    def t(x):return torch.as_tensor(x,dtype=torch.float64,device=device)
    for first in range(0,len(rows),BATCH):
        ix=rows[first:first+BATCH]
        pos,n,wo=(t(view[k][ix]) for k in ('position','normals','outgoing'))
        a=t(field['axis'][ix]);widths=t(field['widths_major_minor'][ix])
        # A unit proposal frame makes the proposal density independent of the
        # original FP32 normal rounding. The actual kernel keeps the raw inputs.
        sn=torch.nn.functional.normalize(n,dim=-1)
        sa=torch.nn.functional.normalize(a-(a*sn).sum(-1,keepdim=True)*sn,dim=-1)
        sb=torch.cross(sn,sa,dim=-1);sv=torch.nn.functional.normalize(wo,dim=-1)
        params=dict(axis=a,widths=widths,color=t(field['color'][ix]),metallic=t(field['metallic'][ix]))
        sums=torch.zeros((len(ix),len(roles),2,3),dtype=torch.float64,device=device)
        for proposal in range(4):
            for start in range(begin,end,CHUNK):
                u=tape[rep][proposal][start:min(end,start+CHUNK)]
                if proposal<2:wi=env.sample(u,proposal==1)[None].expand(len(ix),-1,-1)
                elif proposal==2:
                    z=torch.sqrt(u[:,0]);radius=torch.sqrt(1-u[:,0]);phi=2*np.pi*u[:,1]
                    wi=z[None,:,None]*sn[:,None]+(radius*torch.cos(phi))[None,:,None]*sa[:,None]+(radius*torch.sin(phi))[None,:,None]*sb[:,None]
                else:wi=slope_sample(torch,u,sn,sa,sb,widths,sv)
                pdf=mixture_pdf(torch,wi,sn,sa,sb,widths,sv,env)
                require(bool(torch.isfinite(pdf).all()) and bool((pdf>0).all()),'Invalid balance PDF')
                sums+=integrate_directions(torch,tracer,pos,n,wo,params,wi,1/pdf,hdr,learned,roles,charge)
        out[first:first+len(ix)]=sums.cpu().numpy()
    return out


def total(x):return np.concatenate((x,x.sum(axis=-2,keepdims=True)),axis=-2)


def comparisons(coarse,fine):
    """Original pooled and absolute gates on each scramble pair and their means."""
    pairs=[(coarse[i],fine[i]) for i in range(2)]+[(fine[0],fine[1]),(coarse.mean(0),fine.mean(0))]
    gates=[];errors=np.zeros(len(fine[0]));rank=np.zeros(len(fine[0]))
    for a,b in pairs:
        errors=np.maximum(errors,abs(b-a).max((1,2,3)))
        group=[]
        for r in range(b.shape[1]):
            for c in range(3):
                gate=convergence(b[:,r,c],a[:,r,c]);group.append(gate)
                if not gate['passed']:
                    norm=max(np.linalg.norm(b[:,r,c]),1e-15)
                    rank=np.maximum(rank,np.linalg.norm(b[:,r,c]-a[:,r,c],axis=1)/norm)
        gates.append(group)
    return gates,errors,rank


def choose(coarse,fine,levels):
    gates,errors,rank=comparisons(coarse,fine)
    if all(g['passed'] for group in gates for g in group):return np.empty(0,np.int64),gates
    eligible=np.flatnonzero(levels<MAX_LEVEL)
    absolute=errors>TOL['convergence_rgb_abs']
    require(not (absolute&(levels==MAX_LEVEL)).any(),'Maximum nested level fails absolute convergence')
    require(len(eligible)>0,'Maximum nested level fails pooled convergence')
    mandatory=eligible[absolute[eligible]]
    if len(mandatory):return mandatory,gates
    # Refine the largest unresolved point differences in deterministic batches.
    ranked=eligible[np.lexsort((eligible,-rank[eligible]))]
    return np.sort(ranked[:32]),gates


def adaptive(pixels,fetch,record):
    """Replayable suffix accumulation; distinct fixed scrambles and nested levels."""
    n=len(pixels);levels=np.full(n,START+1,np.int64);rows=np.arange(n)
    def draw(ids,lo,hi):
        values=np.stack([fetch(ids,lo,hi,rep) for rep in range(2)])
        record(dict(rows=ids,begin=np.array(lo),end=np.array(hi),sums=values))
        return values
    base=draw(rows,0,2**START)
    sums=base+draw(rows,2**START,2**(START+1))
    coarse=total(base/(4*2**START));fine=total(sums/(4*2**(START+1)))
    while True:
        chosen,gates=choose(coarse,fine,levels)
        if not len(chosen):return dict(pixels=pixels,components=np.stack((coarse.mean(0),fine.mean(0))),
            coarse_replicates=coarse,fine_replicates=fine,levels=levels),gates
        for level in np.unique(levels[chosen]):
            ids=chosen[levels[chosen]==level];coarse[:,ids]=fine[:,ids]
            sums[:,ids]+=draw(ids,2**int(level),2**(int(level)+1))
            levels[ids]+=1;fine[:,ids]=total(sums[:,ids]/(4*2**(int(level)+1)))


def replay(pixels,captures):
    """Replay the exact adaptive choices and stored suffix sums without GPU work."""
    it=iter(captures);current=None
    def fetch(rows,lo,hi,rep):
        nonlocal current
        if rep==0:current=next(it)
        np.testing.assert_array_equal(current['rows'],rows)
        require(int(current['begin'])==lo and int(current['end'])==hi,'Adaptive suffix ledger differs')
        return current['sums'][rep]
    state,gates=adaptive(pixels,fetch,lambda z:None)
    require(next(it,None) is None,'Unexpected additional suffix captures')
    return state,gates


def aligned_grid(torch,view,field,tracer,hdr,learned,roles,height,charge):
    """Independent full-sphere equirectangular cells; exact solid-angle weights."""
    require(len(view['pixel_indices'])==1,'Focused aligned-grid witness only')
    device=hdr.device;w=2*height
    def t(x):return torch.as_tensor(x,dtype=torch.float64,device=device)
    pos,n,wo=(t(view[k]) for k in ('position','normals','outgoing'))
    params=dict(axis=t(field['axis']),widths=t(field['widths_major_minor']),color=t(field['color']),metallic=t(field['metallic']))
    edges=torch.cos(torch.arange(height+1,dtype=torch.float64,device=device)*np.pi/height)
    sums=torch.zeros((1,len(roles),2,3),dtype=torch.float64,device=device)
    for start in range(0,height*w,CHUNK):
        ids=torch.arange(start,min(start+CHUNK,height*w),device=device);y=ids//w;x=ids%w
        z=(edges[y]+edges[y+1])/2;phi=(.5-(x+.5)/w)*(2*np.pi);rho=torch.sqrt(1-z*z)
        wi=torch.stack((rho*torch.cos(phi),rho*torch.sin(phi),z),-1)[None]
        weight=(edges[y]-edges[y+1])*(2*np.pi/w)
        sums+=integrate_directions(torch,tracer,pos,n,wo,params,wi,weight[None],hdr,learned,roles,charge)
    return total(sums.cpu().numpy())
