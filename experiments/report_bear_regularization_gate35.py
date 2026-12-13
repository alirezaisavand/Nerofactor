"""Generate Gate 35 held-view and floor-relief figures from verified numeric evidence."""
import argparse
from pathlib import Path
import sys
from types import FunctionType

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks.bell_nero_gate29 import check, read, write
from experiments import analyze_bear_regularization_gate35 as score
from experiments import bear_regularization_gate35 as gate
from experiments import report_bear_screen_gate34_v3 as base

METHODS = ('original','strong','zero')
LABELS = ('A · control','C · stability 10','D · curvature off')


def verified(batch):
    receipt = read(batch/'verification.json')
    config = read(batch/'freeze.json')
    assert receipt['status']=='complete' and receipt['protocol']==gate.PROTOCOL
    for name in ('commit','authorization_sha256','freeze_sha256'):
        assert name in receipt
    check(batch/'freeze.json',dict(bytes=(batch/'freeze.json').stat().st_size,sha256=receipt['freeze_sha256']))
    check(batch/'authorization.json',dict(bytes=(batch/'authorization.json').stat().st_size,sha256=receipt['authorization_sha256']))
    for name,identity in receipt['results'].items():
        check(batch/'comparison'/name,identity)
    for phase in (*gate.PHASES,'verify','host'):
        assert (batch/f'{phase}-exit-code.txt').read_text().strip()=='0'
        if phase in gate.PHASES:
            assert (batch/f'{phase}-container-absent.txt').read_text().strip()=='absent'
    f = gate.plan(receipt['freeze_sha256'])
    assert config==f and read(batch/'authorization.json')==gate.authorization(f,receipt['commit'],receipt['freeze_sha256'])
    return config,read(batch/'comparison/analysis.json')


def camera_panels(batch,out,plan):
    import inspect
    code = inspect.getsource(base.camera_panels)
    assert code.count("common=z['three_way']")==1
    code = code.replace("common=z['three_way']","common=hit_scan & np.logical_and.reduce([np.isfinite(z[f'{m}_depth']) for m in METHODS])")
    code = code.replace('three-method intersection','A/C/D intersection')
    scope = dict(vars(base),METHODS=METHODS,LABELS=LABELS)
    exec(compile(code,'gate35-held-figures','exec'),scope)
    scope['camera_panels'](batch,out,plan)


def stability_stats(rows):
    result = {}
    for which in ('inner','outer'):
        entries = [row[which] for row in rows]
        active = [row['step'] for row,x in zip(rows,entries) if x['positive']]
        longest = running = 0
        for i,step in enumerate(active):
            running = running+1 if i and step==active[i-1]+1 else 1
            longest = max(longest,running)
        result[which] = dict(
            candidates=sum(r['candidates'] for r in entries),
            positive=sum(r['positive'] for r in entries),
            above_1e_minus_5=sum(r['above_threshold'] for r in entries),
            active_updates=len(active),
            first=active[0] if active else None,
            last=active[-1] if active else None,
            longest_consecutive=longest,
            active_updates_below_switch=sum(r['positive']>0 and r['normalization_count']==0 for r in entries),
            max_hinge=max(r['maximum_hinge'] for r in entries),
            max_weighted_loss=max(r['weighted_loss'] for r in entries),
            max_raw_loss=max(r['raw_loss'] for r in entries))
    return result


def supplement(batch,out,config,data):
    # Render figures from saved arrays only. Sort the snapshot keys as integers so trajectories run forward.
    from matplotlib import pyplot as plt
    import numpy as np
    from experiments.analyze_bear_full_endpoint_gate34 import plane_relief

    diag = data['diagnostics']
    figure_scope = dict(vars(score), colors=dict(zip(METHODS,('#0072b2','#d55e00','#009e73'))))
    from inspect import getsource
    source = getsource(score.figures).replace("points=d['coarse_geometry']", "points=dict(sorted(d['coarse_geometry'].items(),key=lambda pair:int(pair[0])))")
    source = source.replace("    draw(out,f['regional'],validation)\n","").replace("label=arm)", "label=arm,color=colors[arm])")
    exec(compile(source,'gate35-publication-trajectories','exec'),figure_scope)
    figure_scope['figures'](out,config,data['validation'],diag)

    with np.load(batch/'comparison/tray-profiles.npz',allow_pickle=False) as z:
        radius = config['regional']['relief_radius_cells']
        fields = {m:z[f'{m}_height'] for m in ('scan',*METHODS,'gate31')}
        support = z['floor'] & np.logical_and.reduce([np.isfinite(fields[m]) for m in METHODS])
        target,usable = plane_relief(fields['scan'],support,radius)
        x = z['x'][radius:-radius,radius:-radius][usable]
        summary = {}
        for m in METHODS:
            pred,ok = plane_relief(fields[m],support,radius)
            assert np.array_equal(usable,ok)
            a,b = target[usable],pred[usable]
            above = np.abs(b)>np.quantile(np.abs(a),.95)
            summary[m] = dict(centers=int(usable.sum()),signed_pearson=float(np.corrcoef(a,b)[0,1]),
                              rmse=float(np.sqrt(np.mean((a-b)**2))),
                              above_scan_p95=int(above.sum()),
                              scan_x_range=[float(x[above].min()),float(x[above].max())] if above.any() else [])
        write(out/'floor-relief-summary.json',summary)
        for axis in ('x','y'):
            fig,axs = plt.subplots(2,3,figsize=(10,6),sharex=True,sharey=True)
            region = config['regional']
            indices = region[f'{axis}_mm']
            lines = region[f'{axis}_sections_mm']
            coord = z['y' if axis=='x' else 'x']
            roi = z['floor']|z['wall']|z['rim']
            for ax,value in zip(axs.flat,lines):
                i = indices.index(value)
                index = (slice(None),i) if axis=='x' else (i,slice(None))
                for m,label,color in zip(fields,('Released scan',*LABELS,'Gate 31 · 300k'),('#222222','#0072b2','#d55e00','#009e73','#777777')):
                    h = fields[m][index]
                    ax.plot(coord[index],np.where(np.isfinite(h)&roi[index],h,np.nan),color=color,label=label,lw=1.35)
                ax.set_title(f'{axis} = {value/1000:.3f}')
                ax.grid(alpha=.2)
            for ax in list(axs.flat)[len(lines):]:
                ax.set_axis_off()
            fig.subplots_adjust(left=.11,right=.98,bottom=.16,top=.93,hspace=.32,wspace=.12)
            fig.supxlabel('Scan y' if axis=='x' else 'Scan x',y=.077,fontsize=11)
            fig.supylabel('Elevation in normalized scan coordinates',x=.018,fontsize=11)
            fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.007),
                       ncol=5,frameon=False,fontsize=9)
            fig.savefig(out/f'tray-{axis}-sections.pdf')
            plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    batch=args.batch.resolve()
    config,data=verified(batch)
    args.output.mkdir()
    camera_panels(batch,args.output,config)
    relief=FunctionType(base.relief_panels.__code__,dict(vars(base),METHODS=METHODS,LABELS=LABELS))
    relief(batch,args.output,config['regional'])
    base.regional_table(data,args.output)
    supplement(batch,args.output,config,data)
    write(args.output/'stability-summary.json',{name:stability_stats(row['stability']) for name,row in data['diagnostics'].items()})


if __name__=='__main__':
    main()
