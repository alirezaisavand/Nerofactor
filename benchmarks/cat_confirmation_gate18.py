"""Frozen Cat acquisition and conditional admission for one cross-object batch."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks import bell_tensor_gate16_v2 as g16
from benchmarks.bell_e11 import split, TOL, LAW
from benchmarks.bell_geometry_e11 import mesh_arrays
from benchmarks.donut_recovery_v1 import numeric
from infrastructure.verified_ray_backend import identity

ROOT, read, write, check, item, digest, require = (
    g16.ROOT,g16.read,g16.write,g16.check,g16.item,g16.digest,g16.require
)
PROTOCOL='cat-independent-material-confirmation-gate18-v1'
FREEZE='docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V1.freeze.json'
INVENTORY='docs/results/publication_gate18/preparation-v1/cat-inventory.json'
G17='docs/results/publication_gate17/complete-v2/publication-manifest.json'
G16_SHA='ac9e9eac8dc9224e72bdbed5257241c5d9445a1bcf960faf88d0a1643277cb3f'
K1='K1'
TENSOR=tuple(g16.ARMS)
ARMS=(*TENSOR,K1)
STEPS=g16.STEPS
SIZE=128
SPLITS=dict(fitting=[0,4,19,2,127,71,73,56,75,95,93,110,91,7,5,3],
            validation=list(map(int,split()['validation'])),held_out=list(map(int,split()['held_view_nvs'])))
PANEL=tuple(c for rows in SPLITS.values() for c in rows)
HELD=tuple(SPLITS['held_out'])
ROLES={'L1':ARMS,'third':('truth',*ARMS)}
LIGHTS={'L1':g16.g15.LIGHTS['L1'],'third':g16.g15.RELIGHT}
FIELD='E.10 Bell projected [1,2,3] field with Cat bounding-box material coordinates'
BASE, HIGH = g16.g15.BASE,g16.g15.HIGH
REFERENCE_REFINE=len(PANEL)*g16.g15.MAX_VIEW
HELD_REFINE=g16.g15.REFINE_HELD
PHASES=('reference',*ARMS,'held')
SOURCES=(g16.FREEZE,INVENTORY,G17,'docs/protocols/PAPER_ANISOTROPIC_BENCHMARK_E10_V1.md',
    'docs/evidence/PAPER_BENCHMARK_E10_ASSET_INVENTORY_V1.json','benchmarks/cat_confirmation_gate18.py',
    'benchmarks/bell_geometry_e11.py','benchmarks/generate_bell_e11.py','audits/bell_calibration_e11.py',
    'experiments/cat_confirmation_render_gate18.py','experiments/cat_confirmation_gate18.py',
    'experiments/train_cat_confirmation_gate18.py','experiments/analyze_cat_confirmation_gate18.py',
    'experiments/run_cat_confirmation_gate18.sh','docs/protocols/CAT_INDEPENDENT_CONFIRMATION_GATE18_V1.md',
    'tests/scientific/test_cat_confirmation_gate18.py')


def support_work(counts, arm):
    batches=sum((n+511)//512 for n in counts)
    rays=10000*512+len(STEPS)*8*sum(counts)+32*24+2*24*(arm in TENSOR)
    work=dict(shader_calls=10000+len(STEPS)*8*batches+32+2*(arm in TENSOR),
              shadow_rays=rays*1536,component_reverse_sweeps=30)
    if arm in TENSOR:
        work.update(tensor_admission_predictor_calls=2,tensor_admission_reverse_sweeps=2)
    return work


def definition(out):
    from experiments.train_cat_confirmation_gate18 import trainer_source

    parent=g16.freeze(ROOT/g16.FREEZE,G16_SHA)
    proof=read(ROOT/G17)
    require(proof['status']=='verified_complete','Gate 17 result unavailable')
    inv=read(ROOT/INVENTORY)
    require(set(inv['selected'])==set(map(str,PANEL)) and len(set(PANEL))==22
            and set(SPLITS['fitting'])<=set(map(int,split()['train'])) and inv['camera_deserializations']==0,
            'Cat inventory or split differs')
    base=g16.g15.parent.freeze(ROOT/g16.g15.parent.FREEZE,g16.g15.G13_SHA)
    recipes={**parent['arms'],K1:base['arms']['K1-Oracle']}
    all_counts=[inv['selected'][str(c)]['maximum_hits_under_IoU'] for c in PANEL]
    held_counts=[inv['selected'][str(c)]['maximum_hits_under_IoU'] for c in HELD]
    work={arm:support_work(all_counts,arm) for arm in ARMS}
    ar={name:dict(arm,protocol=PROTOCOL,work_ceiling=work[name],
                  trainer_sha256=sha256(trainer_source(name).encode()).hexdigest()) for name,arm in recipes.items()}
    ref=dict(g16.g15.angular_work(sum(all_counts),REFERENCE_REFINE,1),primary_rays=len(PANEL)*SIZE**2,
             cpu_ray_checks_max=len(PANEL)*8,maximum_reference_points=sum(all_counts))
    return dict(protocol=PROTOCOL,host_output=str(out),phases=list(PHASES),panel=list(PANEL),splits=SPLITS,size=SIZE,
                inventory=item(ROOT/INVENTORY),drained_gate17=item(ROOT/G17),brdf=LAW,field=FIELD,lights=LIGHTS,
                convergence=dict(maximum_absolute=.003,relative_L2=.002,base=list(BASE),high=list(HIGH),
                    per_camera=g16.g15.MAX_VIEW,reference_total=REFERENCE_REFINE,held_total_per_light=HELD_REFINE),
                original_geometry_tolerances=TOL,steps=STEPS,image=parent['image'],backend=identity(),
                arms=ar,construction_shader=parent['construction_shader'],active_shader=parent['active_shader'],
                base_initial=parent['base_initial'],policy=parent['policy'],initialization=parent['initialization'],
                reference_work=ref,held_work={k:g16.g15.angular_work(sum(held_counts),HELD_REFINE,len(v))
                                             for k,v in ROLES.items()},
                held_roles={k:list(v) for k,v in ROLES.items()},training_exposures_per_arm=5120000,
                resources=dict(parent['resources'],reference_seconds=10800,reference_inner_seconds=10740,
                               arm_seconds=9000,inner_seconds=8940,held_seconds=7200,held_inner_seconds=7140,
                               reference_output_bytes=1024**3,held_output_bytes=512*1024**2,
                               batch_output_bytes=26*1024**3,analysis_seconds=2400,whole_seconds=51000),
                sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Cat Gate 18 freeze')
    f=read(path)
    out=Path(f['host_output'])
    require(out.resolve()==out and out.parent==Path('/home/isavand/paper/evidence')
            and out.name.startswith('cat-confirmation-gate18-v1-') and f==definition(out),'Cat freeze differs')
    return f


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,host_output=f['host_output'],
                phases=f['phases'],image=f['image'],backend=f['backend'],resources=f['resources'],
                raw_inputs=f['inventory'],reference_work=f['reference_work'],held_work=f['held_work'],
                native_work_max={k:v['work_ceiling'] for k,v in f['arms'].items()},
                maximum_execution_launches=1,conditional_training_on_verified_reference=True,
                optimizer_updates=30000,camera_numeric_decodes=22,historical_pickle_loads=0,
                CPU_pickle='Only fifteen freshly written checkpoints at 2k boundaries; five per arm',retries=False)


def paths(f,native=False):
    inv=read(check(ROOT/INVENTORY,f['inventory']))
    settings=dict(mesh=Path(inv['mesh_path']),cameras=Path(inv['scene']),initial=Path(f['base_initial']['path']),
                  **{arm:Path(f['arms'][arm]['initial']['path']) for arm in ARMS})
    return {k:Path('/inputs')/k for k in settings} if native else settings


def ensure_inputs(f,p):
    """Preflight hashes only. Camera payload decoding belongs to the authorized phase."""
    inv=read(check(ROOT/INVENTORY,f['inventory']))
    check(p['mesh'],inv['mesh'])
    for c in PANEL:
        row=inv['selected'][str(c)]
        check(p['cameras']/f'{c}-camera.pkl',row['camera'])
        check(p['cameras']/f'masks_train/{c}.png',row['mask'])
    for name,recipe in [('initial',f['base_initial']),*((a,f['arms'][a]['initial']) for a in ARMS)]:
        check(p[name],{k:recipe[k] for k in ('bytes','sha256')})
    return inv


def geometry(f,path):
    inv=read(check(ROOT/INVENTORY,f['inventory']))
    v,faces=mesh_arrays(check(path,inv['mesh']))
    a,b,c=v.astype(np.float64)[faces].transpose(1,0,2)
    zero=(np.cross(b-a,c-a)==0).all(1)
    require(np.flatnonzero(zero).tolist()==inv['removed_exact_zero_area_face_ids'],'Oracle degeneracy inventory differs')
    retained=faces[~zero].astype('<i4')
    require(sha256(v.astype('<f4').tobytes()).hexdigest()==inv['vertices_sha256_le_f32']
            and sha256(retained.tobytes()).hexdigest()==inv['retained_triangles_sha256_le_i32'], 'Derived Cat oracle differs')
    return v,retained


def raster(components,ids):
    full=np.zeros((SIZE**2,3,3),np.float64)
    full[ids]=components
    return full


def dataset(reference):
    data={}
    for c in PANEL:
        z=numeric(reference/f'view-{c}.npz')
        ids=z['pixel_indices']
        brdf=z['components'][:,:,0]
        arrays={k:z[k] for k in ('position','normals','outgoing','pixel_indices','hit_mask','axis',
                                 'Q_world','widths_major_minor','color','metallic')}
        require(np.array_equal(np.flatnonzero(z['hit_mask']),ids),'Cat support differs')
        arrays.update(shader_valid=np.ones(len(ids),bool),linear_components=brdf[1],coarse_components=brdf[0],
                      full_linear_components=raster(brdf[1],ids),oracle_position=z['position'],oracle_normals=z['normals'],
                      oracle_Q=z['Q_world'],oracle_widths=z['widths_major_minor'],oracle_axis=z['axis'],
                      oracle_color=z['color'],oracle_metallic=z['metallic'])
        data[c]=arrays
    return data
