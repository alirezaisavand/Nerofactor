"""Report frozen fit captures without model evaluation or teacher queries."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments import fit_sphere_moments as fit
from scientific_variants import sphere_moment_teacher as physical
from scientific_variants.sphere_moments import ORDER

plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "svg.hashsalt":"sphere-fit-v1","figure.dpi":160,"savefig.dpi":220,"axes.titleweight":"bold"})
BLUE, ORANGE, PURPLE = "#0072B2","#D55E00","#7A5195"


def stat(x):
    return dict(n=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95)),max=float(np.max(x)))


def norms(values):
    return np.linalg.norm(values.reshape(len(values),-1),axis=1)


def scores(p,j,t,k):
    return dict(features=norms(p[:,:144]-t[:,:144])/np.maximum(norms(t[:,:144]),.1),
        normal=norms(j[:,:144,:2]-k[:,:144,:2])/np.maximum(norms(k[:,:144,:2]),.25),
        tensor=norms(j[:,:144,2:]-k[:,:144,2:])/np.maximum(norms(k[:,:144,2:]),.25),
        mass=norms(p[:,144:]-t[:,144:])/np.maximum(norms(t[:,144:]),.05),
        mass_jac=norms(j[:,144:]-k[:,144:])/np.maximum(norms(k[:,144:]),.03))


def physical_coordinates(items):
    with torch.no_grad():
        n,v,q,_ = physical.physical_state(*items,items[0].new_zeros((len(items[0]),5)))
        widths=np.sqrt(np.linalg.eigvalsh(q.numpy()))
        angle=np.degrees(np.arccos((n*v).sum(dim=1).numpy().clip(-1,1)))
    return np.column_stack((angle,np.sqrt(widths.prod(axis=1)),widths[:,1]/widths[:,0])),widths


def bands(p,j,t,k):
    delta=(p[:,:144]-t[:,:144]).reshape(-1,2,72)
    jac=(j[:,:144,:2]-k[:,:144,:2]).reshape(-1,2,72,2)
    out={}
    for band in (1,2,4,8,16):
        slots=np.tile(ORDER[1]==band,2)
        out[band]=dict(feature_squared_share=float((delta[:,:,slots]**2).sum()/(delta**2).sum()),
                       normal_squared_share=float((jac[:,:,slots]**2).sum()/(jac**2).sum()))
    return out


def block_diagnostics(p,j,t,k):
    learned=p[:,:144].reshape(-1,2,72)
    target=t[:,:144].reshape(-1,2,72)
    delta=learned-target
    normal=(j[:,:144,:2]-k[:,:144,:2]).reshape(-1,2,72,2)
    weighted=learned*p[:,144:,None]-target*t[:,144:,None]
    squared={}
    for label,residual in (("moment",delta),("normal",normal),("unnormalized",weighted)):
        axes=tuple(i for i in range(residual.ndim) if i!=1)
        energy=(residual**2).sum(axis=axes)
        squared[label]=(energy/energy.sum()).tolist()
    return dict(squared_error_share_I0_I5=squared,
                teacher_ratio_quantiles=np.quantile(t[:,145]/t[:,144],[0,.05,.5,.95,1]).tolist())


def loss_figure(loss,out):
    fig,ax=plt.subplots(figsize=(7.0,3.5),layout="constrained")
    step=np.array([x["updates"] for x in loss])
    batch=np.array([x["loss"] for x in loss])
    ax.plot(step,batch,"o-",color=BLUE,markersize=3.3,linewidth=1.1,label="Logged fitting minibatch")
    if len(step)>=5:
        tail=np.array([np.median(batch[i-4:i+1]) for i in range(4,len(step))])
        ax.plot(step[4:],tail,color=ORANGE,linewidth=2,label="Five-record running median")
    ax.set(yscale="log",xlabel="Optimizer update",ylabel="Value + derivative objective",title="Dual-moment fit")
    ax.grid(alpha=.22)
    ax.legend(frameon=False)
    fig.savefig(out/"fit-trajectory.svg")
    plt.close(fig)


def figures(x,errors,grazing,out):
    specs=[("Incidence from normal (°)",[0,30,60,75,85,90.0001],False),
           ("Geometric mean width",[.04,.10,.20,.40,.70,1.01],True),
           ("Major/minor width ratio",[.9999,1.10,1.5,2,4,8,25],True)]
    bins={}
    fig,axs=plt.subplots(1,3,figsize=(12,4.0),sharey=True,layout="constrained")
    for i,(ax,(label,edges,logx)) in enumerate(zip(axs,specs)):
        rows=[]
        for a,b in zip(edges[:-1],edges[1:]):
            mask=(x[:,i]>=a)&(x[:,i]<b)
            if mask.any():
                rows.append(dict(low=a,high=b,**{k:stat(v[mask]) for k,v in errors.items()}))
        bins[label]=rows
        ax.scatter(x[:,i],errors["normal"],s=8,alpha=.27,color=BLUE,linewidth=0,label="Held normal error")
        centers=[np.sqrt(d["low"]*d["high"]) if logx else (d["low"]+d["high"])/2 for d in rows]
        for key,color,marker in (("normal",BLUE,"o"),("tensor",ORANGE,"s"),("features",PURPLE,"^")):
            ax.plot(centers,[d[key]["p95"] for d in rows],marker=marker,color=color,lw=1.4,
                    ms=4,label=key.title()+" P95")
        if logx: ax.set_xscale("log")
        ax.set(xlabel=label,yscale="log")
        ax.grid(alpha=.2)
    axs[0].set_ylabel("Relative error with frozen floors")
    axs[2].legend(frameon=False,fontsize=8)
    fig.suptitle("Held error across the physical domain")
    fig.savefig(out/"held-error-cohorts.svg")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9,3.9),layout="constrained")
    axes[0].scatter(grazing["angle"],grazing["learned"],label="Learned vs order 64",color=BLUE,s=21)
    axes[0].scatter(grazing["angle"],grazing["teacher"],label="Order 48 vs order 64",color=ORANGE,s=19,marker="x")
    axes[0].axhline(.35,ls="--",color="#666666",lw=1)
    axes[0].set(xlabel="Stress incidence from normal (°)",ylabel="Relative normal Jacobian error",yscale="log")
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].scatter(grazing["ratio"],grazing["learned"],label="Normal",color=BLUE,s=21)
    axes[1].scatter(grazing["ratio"],grazing["features"],label="Feature",color=PURPLE,s=18,marker="^")
    axes[1].set(xlabel="Stress major/minor width ratio",ylabel="Relative learned error",yscale="log",xscale="log")
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle("Stress states scored with independent quadrature")
    fig.savefig(out/"independent-stress.svg")
    plt.close(fig)
    return bins


def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    loss=[json.loads(line) for line in (root/"fit.jsonl").read_text().splitlines()] if (root/"fit.jsonl").exists() else []
    if loss: loss_figure(loss,out)
    if not (root/"held-evidence.npz").exists():
        return
    torch.set_num_threads(2)
    seed=fit.LIMITS["seed"]
    held,cells=fit.cases(fit.LIMITS["held_states"],1,seed+1)
    stress=fit.stress_cases()
    hx,hw=physical_coordinates(held)
    sx,sw=physical_coordinates(stress)
    with np.load(root/"held-evidence.npz",allow_pickle=False) as z:
        assert np.array_equal(cells,z["held_cells"])
        assert np.allclose(np.cos(np.radians(hx[:,0])),z["held_cosine"],rtol=0,atol=2e-15)
        assert np.allclose(np.cos(np.radians(sx[:,0])),z["stress_cosine"],rtol=0,atol=2e-15)
        fields=("learned","learned_jac","teacher","teacher_jac")
        h=[z[f"held_{key}"] for key in fields]
        s=[z[f"stress_{key}"] for key in fields]
        fine=[z[f"independent_fine_{key}"] for key in fields]
        idx=z["independent_index"]
        radial=[np.concatenate((a,b))[idx] for a,b in zip(h[2:],s[2:])]
    hstats,sstats=scores(*h),scores(*s)
    independent=scores(*fine)
    teacher=scores(*radial,*fine[2:])
    si=idx>=len(hx)
    assert np.array_equal(idx[si]-len(hx),np.arange(len(stress[0])))
    grazing=dict(angle=sx[:,0],ratio=sx[:,2],learned=independent["normal"][si],
                 features=independent["features"][si],teacher=teacher["normal"][si])
    cohorts=figures(hx,hstats,grazing,out)
    fields=["panel","state","incidence_deg","minor_width","major_width",*hstats]
    with (out/"error-distributions.csv").open("w",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(fields)
        panels=(("held",np.arange(len(hx)),hx,hw,hstats),
                ("stress",np.arange(len(sx)),sx,sw,sstats),
                ("independent",idx,np.concatenate((hx,sx))[idx],np.concatenate((hw,sw))[idx],independent),
                ("teacher_convergence",idx,np.concatenate((hx,sx))[idx],np.concatenate((hw,sw))[idx],teacher))
        for label,ids,coords,widths,series in panels:
            for row,state in enumerate(ids):
                values=[coords[row,0],*widths[row],*(series[key][row] for key in hstats)]
                writer.writerow([label,int(state),*(f"{value:.12g}" for value in values)])
    stress_rows=[dict(row=i,widths=w.tolist(),angle=float(sx[i,0]),ratio=float(sx[i,2]),
        learned_fine={key:float(independent[key][si][i]) for key in independent},
        teacher_gap={key:float(teacher[key][si][i]) for key in teacher}) for i,w in enumerate(sw)]
    bands_by_cohort={}
    for label,mask in (("all",np.ones(len(hx),bool)),("grazing_85plus",hx[:,0]>=85),
                       ("near_isotropic",hx[:,2]<1.10),("narrow",hx[:,1]<.10)):
        if mask.any(): bands_by_cohort[label]=bands(*(a[mask] for a in h))
    summary=dict(cohorts=cohorts,stress=stress_rows,band_error_shares=bands_by_cohort,
        schlick_blocks=dict(held=block_diagnostics(*h),stress=block_diagnostics(*s)),
        stress_mass_learned=s[0][:,144:].tolist(),stress_mass_teacher=s[2][:,144:].tolist(),
        loss_summary=dict(first=loss[0]["loss"],last=loss[-1]["loss"],
          last_five_median=float(np.median([x["loss"] for x in loss[-5:]])),
          min_logged=min(x["loss"] for x in loss),
          first_five_median=float(np.median([x["loss"] for x in loss[:5]]))))
    (out/"cohorts.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
