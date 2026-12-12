"""Publication figures and regional tables from verified Gate 34 V3 captures."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audits.bell_calibration_e11 import rays
from benchmarks.bell_nero_gate29 import check, read
from experiments.analyze_bear_full_endpoint_gate34 import plane_relief, winding_error
from experiments.bear_gate31_adapters import SIZE

METHODS=('original','continuous','gate31')
LABELS=('Original · 150k','Continuous · 150k','Gate 31 · 300k')
COLORS=('#0072b2','#d55e00','#009e73')
CAMERAS=(5,35,65)


def verified(batch):
    receipt=read(batch/'verification.json')
    assert receipt['status']=='complete' and receipt['protocol']=='bear-geometry-screen-gate34-v3'
    for file,expected in receipt['results'].items():
        check(batch/'comparison'/file,expected)
    for name in ('original-train','original-extract','continuous-train','continuous-extract','verify','host'):
        assert (batch/f'{name}-exit-code.txt').read_text().strip()=='0'
        if name not in ('verify','host'):
            assert (batch/f'{name}-container-absent.txt').read_text().strip()=='absent'
    return read(batch/'freeze.json'),read(batch/'comparison/analysis.json')


def camera_panels(batch,out,plan):
    # Camera calibration supplies view vectors for the same fixed signed-normal eligibility.
    with np.load(check(Path(plan['held_calibration']),plan['held_calibration_identity']),allow_pickle=False) as z:
        calibrations={int(i):(p,k) for i,p,k in zip(z['camera_ids'],z['pose'],z['K'])}
    shape=(len(CAMERAS),4)
    geometry,ga=plt.subplots(*shape,figsize=(11,8.5),layout='constrained')
    errors,ea=plt.subplots(len(CAMERAS),6,figsize=(12,7.5),layout='constrained')
    coverage,ca=plt.subplots(len(CAMERAS),3,figsize=(8.6,8.3),layout='constrained')
    for row,camera in enumerate(CAMERAS):
        with np.load(batch/'comparison'/f'held-{camera}.npz',allow_pickle=False) as z:
            scan,normal=z['scan_depth'],z['scan_normal']
            hit_scan=np.isfinite(scan)
            common=z['three_way']
            h,w=scan.shape
            pose,k=calibrations[camera]
            _,d=rays(pose,np.diag([w/SIZE[1],h/SIZE[0],1.])@k,h,w)
            eligible=common & (np.einsum('ijk,ijk->ij',normal,-d.reshape(h,w,3))>0)
            for col,m in enumerate(('scan',*METHODS)):
                dep,n=z[f'{m}_depth'],z[f'{m}_normal']
                hit=np.isfinite(dep)
                rgb=np.where(hit[...,None],np.clip((n+1)/2,0,1),.07)
                ga[row,col].imshow(rgb)
                if m=='scan':
                    continue
                j=col-1
                categories=np.where(hit_scan,np.where(hit,1,2),np.where(hit,3,0))
                ca[row,j].imshow(categories,cmap=ListedColormap(['#171b24','#dddeda','#4193ce','#db9340']),vmin=-.5,vmax=3.5)
                error=np.full(scan.shape,np.nan)
                error[common]=scan[common]-dep[common]
                depth=ea[row,j].imshow(error,cmap='RdBu_r',vmin=-.05,vmax=.05)
                angle=np.full(scan.shape,np.nan)
                angle[eligible]=winding_error(normal[eligible],n[eligible])
                angular=ea[row,j+3].imshow(angle,cmap='magma',vmin=0,vmax=90)
        for ax in (ga[row,0],ea[row,0],ca[row,0]):
            ax.set_ylabel(f'Camera {camera}')
        for ax in (*ga[row],*ea[row],*ca[row]):
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,label in zip(ga[0],('Released scan',*LABELS)):
        ax.set_title(label,fontsize=10)
    for ax,label in zip(ca[0],LABELS):
        ax.set_title(label,fontsize=10)
    for ax,label in zip(ea[0],LABELS*2):
        ax.set_title(label,fontsize=9)
    geometry.suptitle('Closest-hit normals in the fixed scan frame')
    errors.suptitle('Held errors on the three-method intersection')
    coverage.suptitle('Closest-hit support · gray shared, blue missing, orange excess')
    errors.colorbar(depth,ax=ea[:,:3],label='Scan minus predicted depth',shrink=.56,extend='both')
    errors.colorbar(angular,ax=ea[:,3:],label='Signed normal error (degrees)',shrink=.56,extend='max')
    for fig,name in ((geometry,'held-normals'),(errors,'held-errors'),(coverage,'held-support')):
        fig.savefig(out/f'{name}.pdf',dpi=160)
        plt.close(fig)


def relief_panels(batch,out,region):
    with np.load(batch/'comparison/tray-profiles.npz',allow_pickle=False) as z:
        r=region['relief_radius_cells']
        x,y=z['x'],z['y']
        zscan=z['scan_height']
        shared=z['floor'] & np.logical_and.reduce([np.isfinite(z[f'{m}_height']) for m in METHODS])
        target,use=plane_relief(zscan,shared,r)
        extent=(x[0,r],x[0,-r-1],y[r,0],y[-r-1,0])
        fig,ax=plt.subplots(2,4,figsize=(12,7),layout='constrained',sharex=True,sharey=True)
        ax[0,0].imshow(np.where(use,target,np.nan),origin='lower',extent=extent,
                       cmap='RdBu_r',vmin=-.003,vmax=.003)
        ax[0,0].set_title('Released scan')
        ax[1,0].set_axis_off()
        for j,m in enumerate(METHODS,1):
            pred,ok=plane_relief(z[f'{m}_height'],shared,r)
            assert np.array_equal(use,ok)
            target_img=ax[0,j].imshow(np.where(use,pred,np.nan),origin='lower',extent=extent,
                                     cmap='RdBu_r',vmin=-.003,vmax=.003)
            error_img=ax[1,j].imshow(np.where(use,target-pred,np.nan),origin='lower',extent=extent,
                                    cmap='RdBu_r',vmin=-.003,vmax=.003)
            ax[0,j].set_title(LABELS[j-1])
            ax[1,j].set_xlabel('Scan x')
        ax[0,0].set_ylabel('Scan y · candidate relief')
        ax[1,1].set_ylabel('Scan y · scan minus candidate')
        fig.suptitle(f'Tray-floor relief on the shared stencil support · {int(use.sum()):,} centers')
        fig.colorbar(target_img,ax=ax[0],label='Relief in normalized units',shrink=.7,extend='both')
        fig.colorbar(error_img,ax=ax[1],label='Signed relief error',shrink=.7,extend='both')
        fig.savefig(out/'tray-floor-relief.pdf',dpi=160)
        plt.close(fig)


def mask_plot(batch,out):
    fig,ax=plt.subplots(1,3,figsize=(10.4,3.2),layout='constrained')
    for m,label,color in zip(METHODS[:2],LABELS,COLORS):
        with (batch/f'{m}-train/mask-components.jsonl').open() as fp:
            history=[json.loads(line) for line in fp]
        assert [v['step'] for v in history]==list(range(20,150001,20))
        for panel,key in zip(ax,('foreground','background','weight')):
            values=np.asarray([v[key] for v in history]).reshape(-1,50).mean(axis=1)
            panel.plot(np.arange(1000,150001,1000),values,label=label,color=color,lw=1)
            panel.set_xlabel('Completed updates')
        for panel in ax[:2]:
            panel.set_yscale('log')
    for p,title in zip(ax,('Foreground term','Background term','Mask coefficient')):
        p.set_title(title)
    ax[0].legend(frameon=False,fontsize=8)
    fig.savefig(out/'mask-trajectories.pdf')
    plt.close(fig)


def regional_table(data,out):
    rows=[]
    for arm,model in data['held']['pooled'].items():
        for scope,regions in model.items():
            if scope=='support':
                continue
            for region,v in regions.items():
                stats={}
                for key in ('signed_depth_scan_minus_candidate','absolute_depth','signed_normal_degrees'):
                    for q,value in zip(('median','p90','p95','p99'),v[key]['quantiles'] or [None]*4):
                        stats[f'{key}_{q}']=value
                rows.append(dict(arm=arm,scope=scope,region=region,reference=v['reference'],evaluated=v['common'],
                                 excluded_or_missing=v['missing'],normal_eligible=v['normal_eligible'],
                                 depth_gt_02=v['depth_gt_02'],normal_gt_45=v['normal_gt_45'],**stats))
    with (out/'held-regional-geometry.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    config,data=verified(args.batch.resolve())
    args.output.mkdir(parents=True)
    camera_panels(args.batch,args.output,config)
    relief_panels(args.batch,args.output,config['regional'])
    mask_plot(args.batch,args.output)
    regional_table(data,args.output)
