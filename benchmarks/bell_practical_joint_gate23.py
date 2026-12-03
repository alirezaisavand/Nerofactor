"""Data and source contracts for one practical Ambient joint history."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from benchmarks import bell_joint_gate20 as original
from benchmarks import bell_practical_gate22_v2 as geometry

ROOT,read,write,item,check,digest,require,numeric=(getattr(original,k) for k in
    ('ROOT','read','write','item','check','digest','require','numeric'))
PROTOCOL='bell-practical-joint-gate23-v2'
FREEZE='docs/protocols/BELL_PRACTICAL_JOINT_GATE23_V2.freeze.json'
INPUTS='docs/results/publication_gate23/preparation-v2/inputs.json'
ARM=original.AMBIENT
PHASES=('reference','compatibility',ARM,'held')
STEPS=original.STEPS
LEARNED=original.LEARNED
KEYS={'pixel_indices','position','normals','outgoing','linear_rgb'}
ROLES=('recovered/estimated','recovered/L1','recovered/third','true/L1','true/third')


def frozen(path,sha):
    require(path==ROOT/FREEZE and digest(path)==sha,'Foreign Gate 23 freeze path or digest')
    f=read(path)
    for name,value in f['sources'].items():check(ROOT/name,value)
    require(f['protocol']==PROTOCOL and f['steps']==list(STEPS) and f['arm']==ARM,'Foreign practical recipe')
    return f


def paths(f,native=False):
    return {k:Path('/inputs')/k if native else Path(v) for k,v in f['roots'].items()}


def verify_files(root,files):
    require({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}==set(files),
            'Unexpected input files in scoped mount')
    for name,value in files.items():check(root/name,value)


def view(f,p,c):
    role='fitting' if str(c) in f['splits']['train'] else 'evaluation'
    z=numeric(check(p['data']/role/f'{c}.npz',f['data_files'][f'{role}/{c}.npz']))
    require(set(z)==KEYS and len(z['pixel_indices'])==f['counts'][str(c)],'Foreign observation schema or count')
    ids=z['pixel_indices']
    require(ids.dtype==np.int64 and np.array_equal(ids,np.unique(ids)) and
            ((ids>=0)&(ids<128**2)).all() and
            all(z[k].shape==(len(ids),3) for k in KEYS-{'pixel_indices'}) and
            (z['linear_rgb']>=0).all() and
            np.allclose(np.linalg.norm(z['normals'],axis=1),1,atol=2e-5,rtol=0) and
            np.allclose(np.linalg.norm(z['outgoing'],axis=1),1,atol=2e-6,rtol=0) and
            ((z['normals']*z['outgoing']).sum(1)>0).all(),'Invalid reconstructed observation')
    full=np.load(check(p['data']/f'rgb/{c}.npy',f['data_files'][f'rgb/{c}.npy']),allow_pickle=False)
    require(full.shape==(128,128,3) and full.dtype==np.float64 and np.isfinite(full).all() and
            (full>=0).all() and np.array_equal(full.reshape(-1,3)[ids],z['linear_rgb']),
            'Photometric image and observation targets disagree')
    return dict(z,shader_valid=np.ones(len(ids),bool),hit_mask=np.isin(np.arange(128**2),ids).reshape(128,128),
                full_linear_rgb=full.reshape(-1,3))


def fit_pool(f,data):
    require(set(map(str,data))==set(f['counts']),'Camera inventory changed')
    result={k:np.concatenate([data[int(c)][k] for c in f['splits']['train']])
            for k in ('position','normals','outgoing','linear_rgb')}
    require(set(result)=={'position','normals','outgoing','linear_rgb'} and
            len(result['position'])==491272,'Optimizer support changed')
    return result


def index_hash(size):
    from benchmarks.bell_dense_known_l2_v1 import index_batches,INDEX_DTYPE
    h=sha256()
    for ids in index_batches(size,6033,10000,512):h.update(ids.astype(INDEX_DTYPE,copy=False).tobytes())
    return h.hexdigest()


def work(counts):
    points=sum(counts.values());calls=sum((n+511)//512 for n in counts.values())
    return dict(shader_calls=10002+48*calls,shadow_rays=(10000*512+2*24+48*points)*1536,
                component_reverse_sweeps=30,tensor_admission_predictor_calls=2,tensor_admission_reverse_sweeps=2)


def authorization(f,commit,sha):
    return dict(approved=True,protocol=PROTOCOL,commit=commit,freeze_sha256=sha,
        host_output=f['host_output'],image=f['image'],backend=f['backend'],phases=list(PHASES),
        researcher_admitted_dataset=True,benchmark_generation_sha256=f['dataset_sha256'],
        geometry_admission_sha256=f['geometry_admission']['sha256'],optimizer_updates=10000,
        training_work=f['training_work'],reference_work=f['reference_work'],held_work=f['held_work'],
        compatibility_work=f['compatibility_work'],resources=f['resources'],
        CPU_pickle='Only five newly written 2k/4k/6k/8k/10k roundtrips',historical_checkpoint_loads=0,
        maximum_execution_launches=1,retries=False)


def identity(f,args,phase):
    return dict(protocol=PROTOCOL,commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,phase=phase)


def phase_receipt(f,args,batch,phase):
    path=batch/phase/('recovery.json' if phase==ARM else 'receipt.json')
    r=read(path)
    require(all(r.get(k)==v for k,v in identity(f,args,phase).items()) and
            r['status']=='complete' and r['cleanup_verified'],'Incomplete or foreign phase')
    for name,value in r['outputs'].items():check(path.parent/name,value)
    return r
