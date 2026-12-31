"""File-only replay and paired Charbonnier/width decomposition."""
import numpy as np

from experiments import sphere_bk_width_mechanism as p
from experiments import sphere_stage2_hdr_quadrature as q
from experiments.analyze_sphere_stage2_identifiability import compare_nested
from infrastructure.signatures import require

g=p.g
T95=2.131449545559323  # 15 df, two sided, 16 predeclared independent seed blocks


def charbonnier(rgb,target):
    return np.sqrt(np.square(rgb-target).sum(-1)+.001)


def secants(loss,step):
    """Increasing-width slopes. Width is axis -2 and observation is axis -1."""
    if step==2000:
        h=(loss[...,3,:]-loss[...,1,:])/(2*p.H)
        two_h=(loss[...,4,:]-loss[...,0,:])/(4*p.H)
    else:
        h=(3*loss[...,0,:]-4*loss[...,1,:]+loss[...,2,:])/(2*p.H)
        two_h=(3*loss[...,0,:]-4*loss[...,2,:]+loss[...,4,:])/(4*p.H)
    return np.stack((h,two_h),axis=-2)


def response_factor(width):
    mid=(1+.04**2)/2
    span=(1-.04**2)/2
    y=(width**2-mid)/span
    require((abs(y)<1).all(),'Undefined inverse bounded tensor coordinate')
    return y/np.sqrt(1-y*y), span*(1-y*y)**1.5/(2*width)


def interval(mean,leave_one,pool):
    # Per-ray correlation is retained by leaving out the same seed block for all rays.
    if pool:
        mean=mean.mean(-1)
        leave_one=leave_one.mean(-1)
    n=len(leave_one)
    se=np.sqrt((n-1)/n*np.square(leave_one-leave_one.mean(0)).sum(0))
    return dict(estimate=mean.tolist(),se=se.tolist(),low=(mean-T95*se).tolist(),high=(mean+T95*se).tolist())


def statistics(step,reference,replicates,native,adjoint,target,width):
    """Measure four distinct objectives/derivatives and common-random contrasts."""
    reference_loss=charbonnier(reference,target)
    ref_sec=secants(reference_loss,step)
    rep_sec=secants(charbonnier(replicates,target),step)
    native_loss=charbonnier(native,target)
    _,factor=response_factor(width)

    def metrics(mean_rgb,expected_loss,ad):
        mean_loss=charbonnier(mean_rgb,target)
        expected_fd=secants(expected_loss,step)
        mean_fd=secants(mean_loss,step)
        return dict(expected_native_loss=expected_loss,native_mean_radiance_loss=mean_loss,
                    nonlinear_sampling_loss=expected_loss-mean_loss,forward_gap_loss=mean_loss-reference_loss,
                    expected_native_fd=expected_fd,native_mean_radiance_fd=mean_fd,
                    nonlinear_sampling_fd=expected_fd-mean_fd,forward_gap_fd=mean_fd-ref_sec,
                    native_AD=ad,AD_minus_FD=ad-expected_fd[0],bounded_eigenvalue_AD=ad*factor)

    draws=len(native)
    total=tuple(x.sum(0) for x in (native,native_loss,adjoint))
    point=metrics(*(x/draws for x in total))
    blocks=[]
    for lo in range(0,draws,p.BLOCK):
        omit=tuple(x[lo:lo+p.BLOCK].sum(0) for x in (native,native_loss,adjoint))
        blocks.append(metrics(*((x-y)/(draws-p.BLOCK) for x,y in zip(total,omit))))
    pooled,per_point={},{}
    for key,value in point.items():
        loo=np.stack([b[key] for b in blocks])
        pooled[key]=interval(value,loo,True)
        per_point[key]=interval(value,loo,False)
    err=abs(rep_sec-ref_sec)
    proxy=err.max(0)
    pooled_proxy=abs(rep_sec.mean(-1)-ref_sec.mean(-1)).max(0)

    def signs(fd,tol):
        return np.where((fd-3*tol>0).all(0),1,np.where((fd+3*tol<0).all(0),-1,0))

    z,_=response_factor(width)
    return dict(
        independent=dict(loss=reference_loss.tolist(),pooled_loss=reference_loss.mean(-1).tolist(),
                         fd=ref_sec.tolist(),pooled_fd=ref_sec.mean(-1).tolist(),fd_proxy=proxy.tolist(),
                         pooled_fd_proxy=pooled_proxy.tolist(),
                         resolved_sign=signs(ref_sec,proxy).tolist(),
                         pooled_resolved_sign=int(signs(ref_sec.mean(-1),pooled_proxy))),
        pooled=pooled,per_point=per_point,bound=dict(logit=z.tolist(),dw_dlogit=factor.tolist(),
                     median_dw_dlogit=float(np.median(factor))))


def recommend(result):
    def pair_sign(v,proxy=(0,0)):
        lo=np.asarray(v['low'])-np.asarray(proxy)
        hi=np.asarray(v['high'])+np.asarray(proxy)
        return -1 if (hi<0).all() else 1 if (lo>0).all() else 0

    late=result['4000']
    sign=late['independent']['pooled_resolved_sign']
    v=late['pooled']
    native_sign=pair_sign(v['expected_native_fd'])
    mean_sign=pair_sign(v['native_mean_radiance_fd'])
    # FD/h and 2h compare the same increasing-width slope before acting on a sign.
    if sign==native_sign==-1:
        return ('Both pooled loss measures favor increasing major width near 4k. Test fixed-field scalar coupling '
                'or camera support before spending work on optimizer conditioning.')
    if native_sign==-1 and sign==1:
        if mean_sign==1 and pair_sign(v['nonlinear_sampling_fd'])==-1:
            return ('Paired native loss favors the boundary while averaged-native and independent radiance favor decreasing width. '
                    'Test a single multi-draw radiance-average objective on the same panel before changing the tensor map.')
        if mean_sign==-1 and pair_sign(v['forward_gap_fd'],late['independent']['pooled_fd_proxy'])==-1:
            return ('Averaged-native radiance retains the outward native preference while independent radiance favors decreasing width. '
                    'Prioritize an identical-direction visibility and BRDF-estimator comparison.')
    if sign==native_sign==1:
        if v['AD_minus_FD']['high']<0 or v['AD_minus_FD']['low']>0:
            return ('Both finite differences favor decreasing width, with a resolved AD/FD discrepancy at the fine stencil. '
                    'Check visibility-switch frequency and finite-step sensitivity before changing the bounded map.')
        return ('Both losses favor decreasing width near 4k and the local bounded-map derivative is small. '
                'Test one physically scaled update on the fixed-field objective before proposing a new training history.')
    return ('The paired stencils do not establish one 4k mechanism on this panel. Prioritize the largest resolved loss '
            'or derivative discrepancy in the saved decomposition, with no optimizer change based on unresolved signs.')


def plot(root,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels=[('expected_native_loss','Expected native loss'),('native_mean_radiance_loss','Loss of native mean')]
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.3),layout='constrained')
    for step,offsets,ax in zip(p.STEPS,p.OFFSETS,axes):
        z=result[str(step)]
        x=np.array(offsets)*p.H
        ix=np.argsort(x)
        ax.plot(x[ix],np.asarray(z['independent']['pooled_loss'])[ix],'-o',label='Independent integral')
        for name,label in labels:
            v=z['pooled'][name]
            ax.plot(x[ix],np.asarray(v['estimate'])[ix],'-o',label=label)
            ax.fill_between(x[ix],np.asarray(v['low'])[ix],np.asarray(v['high'])[ix],alpha=.18)
        ax.set(xlabel='Major width offset',ylabel='Pooled Charbonnier loss',title=f'B-K at {step:,} updates')
        ax.spines[['right','top']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(root/'loss-curves.png',dpi=220)
    plt.close(fig)


def verify(f,args,root):
    require((root/'native-exit-code.txt').read_text().strip()=='0'
            and (root/'container-absent.txt').read_text().strip()=='absent','Incomplete native diagnostic')
    r=g.read(root/'receipt.json')
    require(r['status']=='complete' and all(r.get(k)==v for k,v in p.identity(args).items()),
            'Detached native diagnostic')
    require(set(r['outputs'])=={z.relative_to(root).as_posix() for z in root.rglob('*.npz')},
            'Unexpected output inventory')
    verified=set()
    def load(name):
        verified.add(name)
        return p.numeric(g.check(root/name,r['outputs'][name]))
    view,fields,target,_,_=p.load_inputs(f)
    reads=0
    result={}
    count=dict.fromkeys(p.LIMITS,0)
    for step,field in zip(p.STEPS,fields):
        independent=[]
        reps=[]
        for k in range(5):
            name=f'{step}-{k}'
            entry=r['integrations'][name]
            captures=[load(n) for n in entry['ledger']]
            with p.precise_quadrature():
                state,gates=q.replay(view['pixel_indices'],captures)
            compare_nested(entry['gates'],gates)
            saved=load(f'independent/{name}.npz')
            for key,value in state.items(): np.testing.assert_array_equal(value,saved[key])
            independent.append(state['components'][1,:,0,2])
            reps.append(np.concatenate((state['coarse_replicates'][:,:,0,2],state['fine_replicates'][:,:,0,2])))
            reads+=sum(8*len(z['rows'])*(int(z['end'])-int(z['begin'])) for z in captures)
        rgb=[]
        ad=[]
        for lo in range(0,p.DRAWS,p.BLOCK):
            z=load(f'native/{step}-{lo:04}.npz')
            np.testing.assert_array_equal(z['pixels'],view['pixel_indices'])
            np.testing.assert_array_equal(z['indices'],np.arange(lo,lo+p.BLOCK))
            require(z['rgb'].shape==(p.BLOCK,5,32,3) and z['ad'].shape==(p.BLOCK,32),'Detached native draw axes')
            rgb.append(z['rgb']);ad.append(z['ad'])
            count['native_calls']+=p.BLOCK*5
            count['native_shadow_slots']+=p.BLOCK*5*32*1536
            count['native_reverse_sweeps']+=p.BLOCK
        z=statistics(step,np.stack(independent),np.stack(reps,axis=1),np.concatenate(rgb).astype('f8'),
                     np.concatenate(ad).astype('f8'),target,field['widths_major_minor'][:,0])
        z['major_grid']=field['major_grid'].tolist()
        result[str(step)]=z
    count['independent_directions']=count['independent_light_slots']=reads
    require(verified==set(r['outputs']) and r['counters']==count
            and all(v<=p.LIMITS[k] for k,v in count.items()),'Capture inventory or work receipt differs')
    recommendation=recommend(result)
    g.write(root/'summary.json',dict(p.identity(args),pixels=view['pixel_indices'].tolist(),
                steps=result,work=count,seconds=r['seconds'],recommendation=recommendation))
    plot(root,result)
    lines=['# Fixed-field B-K major-width diagnosis','',
           'Signs apply to increasing physical major width. Negative slopes favor wider values.',
           '', '| Archived field | Independent FD | Expected native FD | Native mean-radiance FD | Native AD | Median bound derivative |',
           '|---|---:|---:|---:|---:|---:|']
    for step,z in result.items():
        v=z['pooled']
        lines.append(f"| {step} | {z['independent']['pooled_fd'][0]:+.6g} | {v['expected_native_fd']['estimate'][0]:+.6g} | "
            f"{v['native_mean_radiance_fd']['estimate'][0]:+.6g} | {v['native_AD']['estimate']:+.6g} | "
            f"{z['bound']['median_dw_dlogit']:.5g} |")
    for step,z in result.items():
        v=z['pooled']
        sign=z['independent']['resolved_sign']
        lines+=['',f'## {step} updates','',
                f'Independent fine-stencil numerical proxy {z["independent"]["pooled_fd_proxy"][0]:.5g}. '
                f'The two stencils resolve {sign.count(-1)} outward and {sign.count(1)} inward preferences among 32 rays.',
                '', '| Paired slope contrast | Fine-stencil estimate | 95% tape interval |',
                '|---|---:|---:|']
        for key,label in [('nonlinear_sampling_fd','Expected native minus native mean-radiance loss'),
                          ('forward_gap_fd','Native mean-radiance minus independent loss'),
                          ('AD_minus_FD','Native AD minus expected-native finite difference')]:
            row=v[key]
            estimate,lo,hi=(row[k] if key=='AD_minus_FD' else row[k][0] for k in ('estimate','low','high'))
            lines.append(f'| {label} | {estimate:+.5g} | [{lo:+.5g}, {hi:+.5g}] |')
    lines+=['',recommendation,'',
            'This fixed-field experiment assesses local photometric preference and directional gradients. The two exported '
            'states do not identify the historical cause of the optimizer trajectory. Intervals quantify random-tape '
            'uncertainty on a fixed 32-ray panel, and the quadrature proxy is reported separately.',
            '', '[Per-ray and pooled intervals, both stencils and loss decomposition](summary.json) · [Loss curves](loss-curves.png)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    g.write(root/'verification.json',dict(p.identity(args),native=g.item(root/'receipt.json'),
                      summary=g.item(root/'summary.json'),report=g.item(root/'REPORT.md'),
                      figure=g.item(root/'loss-curves.png')))
