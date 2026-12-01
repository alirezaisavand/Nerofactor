"""Gate 18 with the source-defined depth foreground as silhouette witness."""
from pathlib import Path

import numpy as np

from benchmarks import cat_confirmation_gate18 as v1

ROOT,read,write,item,check,digest,require=(v1.ROOT,v1.read,v1.write,v1.item,v1.check,v1.digest,v1.require)
PROTOCOL='cat-independent-material-confirmation-gate18-v2'
FREEZE='docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V2.freeze.json'
AUDIT='docs/results/publication_gate18/reference-failure-v1/depth-witness.json'
V1_SHA='443773a780f65b720bcc04c795a1953eafef6ba741ef9f8320d1bb83b8ea2e03'
V1_COMMIT='fd97130824cfc76e9ee8a8d92655e49f877d04c5'
V1_AUTH='f1e0ec31fdb4ecc7fb84f2a7d269cb9e6dbdef50983e3ef4c1a3a10cd45d2a9f'
SOURCES=(v1.FREEZE,AUDIT,'benchmarks/cat_confirmation_gate18_v2.py','experiments/cat_confirmation_gate18_v2.py',
         'experiments/run_cat_confirmation_gate18_v2.sh','tests/scientific/test_cat_confirmation_gate18_v2.py',
         'scientific_sources/material_a/dataset/database.py','docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V2.md')


def __getattr__(name):
    return getattr(v1,name)


def depth_mask(camera,p):
    from PIL import Image

    with Image.open(p['cameras']/f'{camera}-depth.png') as img:
        depth=np.asarray(img)
    require(depth.shape==(800,800) and depth.dtype.kind in 'iu' and depth.min()>=0 and depth.max()<=65535,
            'Unexpected archived Cat depth encoding')
    index=np.floor((np.arange(v1.SIZE)+.5)*800/v1.SIZE).astype(int)
    return (depth[np.ix_(index,index)].astype(np.float32)/65535*15 < 14.5).ravel()


def definition(out):
    base=v1.freeze(ROOT/v1.FREEZE,V1_SHA)
    audit=read(ROOT/AUDIT)
    require(audit['v1_output']==base['host_output'] and audit['v1_commit']==V1_COMMIT
            and audit['v1_freeze_sha256']==V1_SHA and audit['v1_authorization_sha256']==V1_AUTH
            and audit['v1_optimizer_returns']==audit['v1_shadow_directions']==0
            and audit['camera0']['replay_geometry_gate_passes_with_depth_mask']
            and set(audit['panel'])==set(map(str,v1.PANEL)), 'Failed Cat reference identity differs')
    counts=[audit['panel'][str(c)]['maximum_hits_under_depth_IoU'] for c in v1.PANEL]
    held_counts=[audit['panel'][str(c)]['maximum_hits_under_depth_IoU'] for c in v1.HELD]
    ref=dict(v1.g16.g15.angular_work(sum(counts),v1.REFERENCE_REFINE,1),primary_rays=(len(v1.PANEL)-1)*v1.SIZE**2,
             reused_primary_rays=v1.SIZE**2,cpu_ray_checks_max=len(v1.PANEL)*8,maximum_reference_points=sum(counts))
    arms={a:dict(r,protocol=PROTOCOL,work_ceiling=v1.support_work(counts,a)) for a,r in base['arms'].items()}
    return dict(base,protocol=PROTOCOL,host_output=str(out),arms=arms,failed_v1=base['host_output'],audit=item(ROOT/AUDIT),
                silhouette_witness='GlossySyntheticDatabase.get_depth: float32(code)/65535*15 < 14.5',
                camera_numeric_decodes=0,reference_work=ref,
                held_work={k:v1.g16.g15.angular_work(sum(held_counts),v1.HELD_REFINE,len(v)) for k,v in v1.ROLES.items()},
                sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Cat Gate 18 v2 freeze')
    f=read(path)
    out=Path(f['host_output'])
    require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('cat-confirmation-gate18-v2-') and f==definition(out),'Cat v2 freeze differs')
    return f


def authorization(f,commit,sha):
    return dict(v1.authorization(f,commit,sha),protocol=PROTOCOL,camera_numeric_decodes=0,
                failed_v1=f['failed_v1'],depth_witness_audit=f['audit'])


def paths(f,native=False):
    return dict(v1.paths(f,native),failed_v1=Path('/inputs/failed_v1') if native else Path(f['failed_v1']))


def ensure_inputs(f,p):
    inv=v1.ensure_inputs(f,p)
    audit=read(check(ROOT/AUDIT,f['audit']))
    for name,identity in audit['saved_v1_files'].items():
        check(p['failed_v1']/name,identity)
    for c in v1.PANEL:
        row=audit['panel'][str(c)]
        check(p['cameras']/f'{c}-depth.png',row['depth'])
        inv['selected'][str(c)]['maximum_hits_under_IoU']=row['maximum_hits_under_depth_IoU']
    return inv
