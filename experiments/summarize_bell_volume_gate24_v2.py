"""Summarize verified Gate 24 captures and plot paired ray profiles without model queries."""
import argparse
import gzip
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_volume_gate24 as b
from experiments.report_bell_volume_gate24 import dist, numeric

CASES = b.CASES


def evidence(root,verification,case):
    folder=root/case
    a=numeric(b.check(folder/'capture.npz',verification['artifacts'][case+'/capture.npz']))
    d=numeric(b.check(folder/'derived.npz',verification['artifacts'][case+'/derived.npz']))
    hit=np.isfinite(a['mesh_depth'])
    oracle=a['oracle_hit'].ravel()
    displayed=a['validation_inner_mask'].ravel()&(a['native_normal'].max(1)*255>=96)
    background=~oracle&~hit
    artifact=background&displayed
    fg=d['fg_acc']
    genuine_miss=~hit&(fg>=.1)
    return dict(a=a,d=d,hit=hit,oracle=oracle,displayed=displayed,background=background,
                artifact=artifact,fg=fg,foreground_mass_mesh_miss=genuine_miss)


def summarize_case(row,jpeg):
    a,d,fg=row['a'],row['d'],row['fg']
    artifact,missing=row['artifact'],row['foreground_mass_mesh_miss']
    y,x=np.divmod(a['pixels'],32)
    arch=np.asarray(Image.open(jpeg).convert('RGB'))[y,x+64].max(1)>=96
    gt_hits=row['oracle']
    background=row['background']
    forward_mass=a['native_acc'].ravel()
    unnormalized=d['full_depth']
    normalized_shift=np.abs(d['full_normalized_depth']-unnormalized)
    outer_fraction=np.divide(d['outer_numerator'],unnormalized,out=np.full(len(fg),np.nan),where=unnormalized!=0)
    low_fg_outer=(fg<.1)&(d['outer_full_mass']>.5*forward_mass)&(d['outer_numerator']>d['inner_numerator'])
    offsurface=a['validation_sdf']>.01
    return dict(
        selected_pixels=len(fg), bright_replay_agree=int((arch==row['displayed']).sum()),
        archive_only_bright_pixels=a['pixels'][arch&~row['displayed']].tolist(),
        replay_only_bright_pixels=a['pixels'][~arch&row['displayed']].tolist(),
        background_bright_mesh_misses=int(artifact.sum()),
        matching_archive_background_bright_mesh_misses=int((artifact&arch).sum()),
        outer_dominant_low_fg=int((artifact&low_fg_outer).sum()),
        raw_sdf_above_0p01=int((artifact&offsurface).sum()),
        foreground_depth_defined=int(np.isfinite(d['independent_inner_depth'][artifact]).sum()),
        background_fg_acc=dist(fg[artifact]),background_eval_sdf=dist(a['validation_sdf'][artifact]),
        background_gradient_norm=dist(np.linalg.norm(a['validation_gradients'][artifact],axis=1)),
        background_outer_depth_fraction=dist(outer_fraction[artifact]),
        background_total_mass=dist(forward_mass[artifact]),
        background_full_depth_normalization_delta_abs=dist(normalized_shift[artifact]),
        background_full_depth_normalization_delta_above_0p1=int((artifact&(normalized_shift>.1)).sum()),
        foreground_mass_mesh_miss_count=int(missing.sum()),
        foreground_mass_mesh_miss_pixels=a['pixels'][missing].tolist(),
        foreground_mass_mesh_miss_oracle_fg=int((missing & gt_hits).sum()),
        foreground_mass_mesh_miss_counts_by_opacity={
            str(t):int((~row['hit']&(fg>=t)).sum()) for t in (.05,.1,.5,.9)},
        foreground_mass_mesh_miss_any_descending_sdf_crossing=int(
            (missing&(d['sampled_descending_sdf_crossings']>0)).sum()),
        foreground_mass_mesh_miss_midpoint_spread=dist(d['midpoint_spread_90'][missing]),
        foreground_mass_mesh_miss_fg_acc=dist(fg[missing]),
        oracle_background_mesh_hits=a['pixels'][~gt_hits&row['hit']].tolist(),
        oracle_background_and_mesh_miss_with_fg_acc_at_least_0p1=int((background&(fg>=.1)).sum()))


def paired(rows,step):
    g22,g24=(rows[f'g{gate}-{step}'] for gate in (22,24))
    np.testing.assert_array_equal(g22['a']['pixels'],g24['a']['pixels'])
    return dict(shared_background_artifacts=int((g22['artifact']&g24['artifact']).sum()),
                only_gate22_background_artifacts=int((g22['artifact']&~g24['artifact']).sum()),
                only_gate24_background_artifacts=int((g24['artifact']&~g22['artifact']).sum()),
                shared_foreground_mass_mesh_misses=int(
                    (g22['foreground_mass_mesh_miss']&g24['foreground_mass_mesh_miss']).sum()))


def representative(rows,case1,case2,mask,values):
    a,b=(rows[k] for k in (case1,case2))
    eligible=mask(a)&mask(b)
    score=.5*(values(a)+values(b))
    selected=np.flatnonzero(eligible)
    return int(selected[np.argmin(abs(score[selected]-np.median(score[selected])))])


def plot_profiles(rows,plan,folder):
    pair300=('g22-300k','g24-300k')
    pair15=('g22-15k','g24-15k')
    examples=[
        ('300k · bright background mesh miss',pair300,
         representative(rows,*pair300,lambda r:r['artifact'],lambda r:r['a']['validation_sdf'])),
        ('300k · interior mesh hit',pair300,
         representative(rows,*pair300,lambda r:np.isin(r['a']['pixels'],plan['cases']['g22-300k']['cohorts']['interior_foreground']),
                        lambda r:abs(r['d']['full_depth']-r['a']['mesh_depth']))),
        ('15k · opaque mesh miss',pair15,
         representative(rows,*pair15,lambda r:r['foreground_mass_mesh_miss']&(r['fg']>=.5),lambda r:r['fg']))
    ]
    plt.rcParams.update({'pdf.fonttype':42,'font.size':9})
    fig,axes=plt.subplots(3,2,figsize=(9,8),layout='constrained')
    styles={
        'native depth':('#171717','-'),'inner normalized depth':('#188358','--'),
        'dominant midpoint':('#563489','-.'),'mesh hit':('#666666',':')}
    selected=[]
    for row_number,(title,names,i) in enumerate(examples):
        for column,case in enumerate(names):
            row=rows[case]
            a,d=row['a'],row['d']
            pixel=int(a['pixels'][i])
            ax=axes[row_number,column]
            ax2=ax.twinx()
            z=a['z_vals'][i]
            mid=a['mid_z_vals'][i]
            inner=a['inner_mask'][i]
            # Restrict the view to the foreground interval and nearby exterior.
            left,right=float(mid[inner].min()-.3),float(mid[inner].max()+.35)
            omitted=float(a['weights'][i,(z<left)|(z>right)].sum())
            ax.plot(mid,a['alpha'][i],label='Alpha at midpoint',color='#999999',lw=.9)
            ax.plot(z,a['weights'][i]*~inner,label='Outer full-volume weight',color='#cc5500',lw=1.4)
            ax.plot(z,a['weights'][i]*inner,label='Inner full-volume weight',color='#1675af',lw=1.4)
            ax.plot(z,a['weights_inner'][i],label='Independent inner weight',color='#188358',lw=1.0,ls='--')
            ax2.plot(mid,d['inner_sdf_samples'][i],color='#994e8e',lw=1.0,label='Sampled SDF')
            ax2.axhline(0,color='#994e8e',lw=.6,ls=':')
            marks={'native depth':d['full_depth'][i],'inner normalized depth':d['independent_inner_depth'][i],
                   'dominant midpoint':d['dominant_midpoint'][i],'mesh hit':a['mesh_depth'][i]}
            for caption,val in marks.items():
                color,ls=styles[caption]
                if np.isfinite(val):
                    ax.axvline(val,color=color,ls=ls,lw=.8,label=caption)
            ax.set(xlim=(left,right),ylim=(-.01,1.04),xlabel='Ray distance',
                   title=f'{title} · Gate {case[1:3]} · pixel {pixel}')
            ax.grid(axis='y',alpha=.25)
            ax.set_ylabel('Alpha / weight')
            ax2.set_ylabel('SDF',color='#994e8e')
            ax.text(.02,.03,f'Foreground opacity {row["fg"][i]:.3f} · mass beyond panel {omitted:.3f}',
                    transform=ax.transAxes,fontsize=8,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
            if column==0:
                handles,labels=ax.get_legend_handles_labels()
                hs,ls=ax2.get_legend_handles_labels()
                ax.legend(handles+hs,labels+ls,loc='upper right',fontsize=6,ncol=2,framealpha=.95)
            selected.append(dict(case=case,pixel=pixel,cohort=title,full_mass_outside_panel=omitted))
    fig.savefig(folder/'ray-profiles.pdf',metadata={'CreationDate':None})
    plt.close(fig)
    return selected


def plot_misses(rows,folder):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors=['#cccccc','#f7f7f7','#0083b0','#aa4465','#e08000']
    labels=['Unselected','Other selected ray','Mesh hit','Bright oracle-background mesh miss',
            'Mesh miss with foreground opacity ≥ .1']
    fig,axes=plt.subplots(1,4,figsize=(9,2.8))
    for ax,case in zip(axes,CASES):
        row=rows[case]
        types=np.ones(len(row['hit']),dtype=np.uint8)
        types[row['hit']]=2
        types[row['artifact']]=3
        types[row['foreground_mass_mesh_miss']]=4
        raster=np.zeros(1024,dtype=np.uint8)
        raster[row['a']['pixels']]=types
        ax.imshow(raster.reshape(32,32),cmap=ListedColormap(colors),vmin=0,vmax=4,interpolation='nearest')
        ax.set(title=case,xticks=[],yticks=[])
    fig.legend(handles=[Patch(color=c,label=label) for c,label in zip(colors,labels)],
               loc='lower center',ncol=3,fontsize=7)
    fig.tight_layout(rect=(0,.18,1,.94))
    fig.savefig(folder/'selected-support.pdf',metadata={'CreationDate':None})
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    output=args.destination.resolve()
    plan=b.plan('93646c45db4ee64cdd007ada7da42726992a1616b9e0e1134e21b17c8c3dcea1')
    freeze=b.read(root/'freeze.json')
    verification=b.read(root/'verification.json')
    b.require((root/'host-exit-code.txt').read_text().strip()==(root/'verify-exit-code.txt').read_text().strip()=='0'
              and verification['freeze_sha256']==b.digest(root/'freeze.json')
              and verification['authorization_sha256']==b.digest(root/'authorization.json')
              and freeze['output']==str(root) and freeze['protocol']==verification['protocol'],
              'Expected a verified native batch')
    rows={case:evidence(root,verification,case) for case in CASES}
    output.mkdir(parents=True)
    selected=plot_profiles(rows,plan,output)
    plot_misses(rows,output)
    shutil.copyfile(b.check(root/'diagnostic-normals.pdf',verification['figure']),output/'diagnostic-normals.pdf')
    (output/'verification.json.gz').write_bytes(gzip.compress((root/'verification.json').read_bytes(),mtime=0))
    b.write(output/'mechanisms.json',dict(
        cases={k:summarize_case(v,Path(plan['cases'][k]['jpeg'])) for k,v in rows.items()},
        paired={step:paired(rows,step) for step in ('15k','300k')},profile_examples=selected))
    files={p.relative_to(root).as_posix():b.item(p) for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()}
    b.write(output/'artifact-manifest.json',dict(
        evidence_root=str(root),protocol=verification['protocol'],commit=verification['commit'],
        freeze_sha256=verification['freeze_sha256'],image=plan['image'],
        authorization_sha256=verification['authorization_sha256'],files=files,
        symlinks={p.relative_to(root).as_posix():str(p.readlink()) for p in sorted(root.rglob('*')) if p.is_symlink()},
        regular_file_bytes=sum(row['bytes'] for row in files.values()),
        report_artifacts={p.name:b.item(p) for p in sorted(output.iterdir()) if p.is_file()}))


if __name__=='__main__':
    main()
