"""Numeric binding for the prospective Sphere Gate-23 Stage-II training freeze."""
import ast
from pathlib import Path

import numpy as np

from benchmarks import bell_practical_joint_gate23 as gate23
from benchmarks import sphere_pair as pair
from experiments import train_bell_practical_joint_gate23 as practical
from experiments.bell_tensor_gate16_v2 import replace

SIZE=270
VALIDATION=pair.VAL[0]
SPLITS={'fitting':list(pair.FIT),'validation':[VALIDATION],'held_out':[]}
PANEL=list(pair.FIT)+[VALIDATION]


def trainer_source():
    # The complete main optimization body is inherited, including initialization,
    # sampling, Adam, RGB, legacy regularization and diffuse-white. Only reports
    # use the retained validation camera instead of rendering the fitting pool.
    return replace(practical.trainer_source(),(
        ('                for camera,d in data.items():',
         '                for camera in splits["validation"]:\n                    d=data[camera]'),
        ("'validation' if camera==58", "'validation' if camera in splits['validation']"),
    ))


def optimizer_ast(source):
    code=ast.parse(source)
    loop=next(n for n in ast.walk(code) if isinstance(n,ast.For)
              and ast.unparse(n.iter)=='range(10000)')
    return ast.dump(loop,include_attributes=False)


def numeric_view(f,p,c):
    gate23.require(str(c) in f['splits']['train'] or c==VALIDATION,
                   'Held data must remain outside the Sphere optimizer worker')
    role='fitting' if str(c) in f['splits']['train'] else 'evaluation'
    name=f'{role}/{c}.npz'
    z=gate23.numeric(gate23.check(p['data']/name,f['data_files'][name]))
    ids=z['pixel_indices']
    gate23.require(set(z)==gate23.KEYS and ids.dtype==np.int64 and np.array_equal(ids,np.unique(ids))
                   and len(ids)==f['counts'][str(c)] and ((ids>=0)&(ids<SIZE**2)).all()
                   and all(z[k].shape==(len(ids),3) for k in gate23.KEYS-{'pixel_indices'})
                   and np.allclose(np.linalg.norm(z['normals'],axis=1),1,atol=2e-5,rtol=0)
                   and np.allclose(np.linalg.norm(z['outgoing'],axis=1),1,atol=2e-6,rtol=0)
                   and ((z['normals']*z['outgoing']).sum(1)>0).all(),'Invalid Sphere Stage-II receiver')
    name=f'rgb/{c}.npy'
    full=np.load(gate23.check(p['data']/name,f['data_files'][name]),allow_pickle=False)
    gate23.require(full.dtype==np.float64 and full.shape==(SIZE,SIZE,3) and np.isfinite(full).all()
                   and (full>=0).all() and np.array_equal(full.reshape(-1,3)[ids],z['linear_rgb']),
                   'Detached Sphere linear-RGB receiver')
    return dict(z,shader_valid=np.ones(len(ids),bool),hit_mask=np.isin(np.arange(SIZE**2),ids).reshape(SIZE,SIZE),
                full_linear_rgb=full.reshape(-1,3))


def fit_data(f,data):
    keys=('position','normals','outgoing','linear_rgb')
    pool={k:np.concatenate([data[int(i)][k] for i in f['splits']['train']]) for k in keys}
    gate23.require(set(map(str,data))==set(f['counts']) and len(pool['position'])==f['fitting_observations'],
                   'Sphere Stage-II inventory drift')
    return pool


def boundary_test():
    # A real generated trainer check, without model, GPU, light or checkpoint work.
    parent=practical.trainer_source()
    source=trainer_source()
    assert optimizer_ast(source)==optimizer_ast(parent)
    compile(source,'sphere-stage2-transfer-native','exec')
    assert 'for camera in splits["validation"]:' in source
    assert 'acquisition.check_learned_dispatch(shader)' in source
    return source


if __name__=='__main__':
    from hashlib import sha256
    print(sha256(boundary_test().encode()).hexdigest())
