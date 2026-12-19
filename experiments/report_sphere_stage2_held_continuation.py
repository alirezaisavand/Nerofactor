"""Collect the frozen continuation result and diagnose any recorded numerical stop."""
import json
from pathlib import Path
from shutil import copyfile
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import sphere_stage2_held_continuation as c
from experiments import sphere_stage2_hdr_quadrature as q
from infrastructure.signatures import require

COMMIT='9f0597f69f3ab08d724640b144b9f011c10ab0fb'
FREEZE='0b8916b2ebc4bc283c4f59a2fbd90e4afcfaea9c91f4d0407e149be0228ce8c4'
AUTH='0a3e646a2c09fa5ab892076d606243e701e06acbee0b6b2ae0549f67d8cb412e'
g=c.g
m=c.m
RESULT='docs/results/anisotropic_geometry/stage2-held-hdr-continuation-v1/execution'


def failed_ledger(root,receipt,name):
    paths=sorted((root/'ledgers'/name).glob('*.npz'))
    if len(paths)<2:return dict(suffixes=len(paths))
    captures=[m.numeric(g.check(x,receipt['outputs'][x.relative_to(root).as_posix()])) for x in paths]
    first=captures[0];n=len(first['rows'])
    sums=np.zeros_like(first['sums']);levels=np.zeros(n,np.int64)
    coarse=np.zeros((2,n,sums.shape[2],3,3));fine=coarse.copy()
    count=np.zeros(n,np.int64)
    for z in captures:
        ids=z['rows'];begin,end=int(z['begin']),int(z['end'])
        np.testing.assert_array_equal(count[ids],np.full(len(ids),begin))
        if begin:coarse[:,ids]=q.total(sums[:,ids]/(4*begin))
        sums[:,ids]+=z['sums'];count[ids]=end
        fine[:,ids]=q.total(sums[:,ids]/(4*end));levels[ids]=int(np.log2(end))
    gates,maximum,rank=q.comparisons(coarse,fine)
    absolute=maximum>.003
    return dict(suffixes=len(paths),points=n,level_counts={str(x):int((levels==x).sum()) for x in np.unique(levels)},
                maximum_absolute=float(maximum.max()),absolute_violations=int(absolute.sum()),
                failed_at_maximum_level=int((absolute&(levels==q.MAX_LEVEL)).sum()),
                largest_normalized_ranking=float(rank.max()),gates=gates,
                worst_row=int(maximum.argmax()))


def main():
    root=c.OUTPUT;out=c.ROOT/RESULT
    f=c.frozen(c.ROOT/c.FREEZE,FREEZE)
    require(g.digest(root/'authorization.json')==AUTH and g.digest(root/'freeze.json')==FREEZE
            and g.read(root/'authorization.json')==c.authorization(f,COMMIT,FREEZE),'Foreign continuation')
    code=int((root/'host-exit-code.txt').read_text())
    require(not out.exists(),'Fresh execution report required');out.mkdir(parents=True)
    r=g.read(root/'receipt.json') if (root/'receipt.json').exists() else None
    if r:
        require(all(r[k]==v for k,v in dict(commit=COMMIT,freeze_sha256=FREEZE,authorization_sha256=AUTH).items()),'Detached native receipt')
        for name,item in r['outputs'].items():g.check(root/name,item)
    for name in ('authorization.json','receipt.json','host-console.txt','native-console.txt','host-exit-code.txt','native-exit-code.txt','container-absent.txt','image-id.txt','tmux-server.pid','verification.json','summary.json','supplemental.json','REPORT.md'):
        if (root/name).is_file():copyfile(root/name,out/name)
    for x in root.glob('*.png'):copyfile(x,out/x.name)
    manifest=dict(source_output=str(root),commit=COMMIT,freeze_sha256=FREEZE,authorization_sha256=AUTH,host_exit=code,
                  native_receipt=g.item(root/'receipt.json') if r else None,reference_seal=f['original_reference_seal'],endpoints=f['endpoints'],
                  actual_output_bytes=sum(x.stat().st_size for x in root.rglob('*') if x.is_file()))
    lines=['# Sphere held-only Stage-II continuation','',f'Frozen host exit code {code}. Both original trained models remain immutable.']
    if r:
        manifest.update(native_status=r['status'],native_error=r.get('error'),actual_work=r['counters'],elapsed_seconds=r['elapsed_seconds'],
                        validation=r['validation'],admitted=r.get('validation_admitted',False),completed_state_count=len(r['views']))
        lines+=['',f"Native status {r['status']} after {r['elapsed_seconds']:.2f} s. Actual direction slots {r['counters']['directions']:,}; light slots {r['counters']['light_direction_slots']:,}; Oracle primary rays {r['counters']['oracle_primary_rays']:,}; receiving material predictor points {r['counters']['material_predictor_points']:,}.",
                '', '## Numerical witnesses','', '| Witness | Pixel | Aligned height | Cross max absolute | Cross max relative L2 | Passed |','|---|---:|---:|---:|---:|---|']
        for name,v in r['validation'].items():lines.append(f"| {name} | {v['pixel']} | {v['height']} | {max(x['maximum_rgb_difference'] for x in v['cross']):.7g} | {max(x['relative_l2'] for x in v['cross']):.7g} | {v['passed']} |")
        if r['status']!='complete':
            failed={p.name:failed_ledger(root,r,p.name) for p in sorted((root/'ledgers').glob('*')) if p.is_dir() and p.name not in r['views']}
            manifest['incomplete_ledgers']=failed
            lines+=['','## Incomplete numerical evaluation','',f"Native stop: {r.get('error')}. Preserve all suffix captures under the original execution identity. No automatic retry was performed."]
            for name,d in failed.items():lines.append(f"- {name}: {json.dumps(d,sort_keys=True)}")
    if code==0:
        v=g.read(root/'verification.json');require(v['status']=='complete' and v['native_receipt']==g.item(root/'receipt.json') and v['summary']==g.item(root/'summary.json'),'Detached verified result')
        for name,item in v['figures'].items():g.check(root/name,item)
        manifest['verified']=True;manifest['verification']=g.item(root/'verification.json')
        lines+=['','The complete independent held evaluation and file-only verification passed. See the [scientific report](REPORT.md), [numerical summary](summary.json), [supplemental analysis](supplemental.json) and comparison figures.']
    else:
        manifest['verified']=False
        lines+=['','The complete held comparison is not admitted. Preserve the successful numerical witnesses, captured arrays and previously accepted validation evidence. Novel-light conclusions require the complete held verification.']
    g.write(out/'execution-manifest.json',manifest)
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
