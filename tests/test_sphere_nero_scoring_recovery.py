"""Bounded reader and the real recovery/scoring entry on small CPU fixtures."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from benchmarks import bell_nero_gate29 as gate
from experiments import recover_sphere_nero_scoring as recover
from experiments import score_sphere_nero as score
from infrastructure.signatures import SignatureError


def test_streaming(tmp):
    path=tmp/'validation.jsonl'
    with path.open('w') as stream:
        for step in (5000,10000):
            # The record dwarfs the read chunk. Neither per-ray array is decoded.
            stream.write(json.dumps(dict(step=step,PSNR=31.5,
                metrics=dict(loss_eikonal=[.1]*3000,psnr=31.5,ssim=[.92])))+'\n')
    expected=[dict(step=i,PSNR=31.5,SSIM=.92) for i in (5000,10000)]
    assert list(recover.validation_scalars(path,chunk_bytes=7))==expected
    with path.open('ab') as stream:
        stream.write(b'truncated')
    try:
        list(recover.validation_scalars(path,chunk_bytes=13))
    except SignatureError:
        pass
    else:
        raise AssertionError('Accepted a truncated native row')


def test_direction():
    def endpoint(e):
        direction=dict(mean=e,max=e,std=0.)
        return dict(empty=False, passes=[dict(whole=dict(E=e,predicted_to_reference=direction,
                        reference_to_predicted=direction))]*2,support=dict(held=dict(IoU=1-e)),cameras={})
    geometry={'N-A-300000-shared':endpoint(.01),'N-I-300000-shared':endpoint(.025)}
    policy=dict(surface_samples=262144,sampling_family_alpha=.01,relative_penalty=.20,
                uncertainty_multiplier=3,repeat_difference_multiplier=1.)
    value=score.primary_decision(geometry,recover.ROLES,policy,1.,.0001)
    assert value['E_I']==.01 and value['E_A']==.025 and value['margin']==.002
    assert value['outcome']=='penalty_screen_positive' and value['corroboration']['silhouette']
    other=score.primary_decision(geometry,dict(isotropic='N-I',anisotropic='N-A'),policy,1.,.0001)
    assert other['outcome']=='penalty_screen_inconclusive' and other['delta']<0


def test_entry(tmp):
    import open3d
    archive=tmp/'archive'
    archive.mkdir()
    (archive/'analysis').mkdir()
    output=tmp/'output'
    v=np.array([[-.5,-.5,.2],[.5,-.5,.2],[0,.5,.2]],dtype=np.float32)
    t=np.array([[0,1,2]])
    reference=tmp/'reference.npz'
    np.savez(reference,vertices=v,faces=t)
    policy=dict(numpy=np.__version__,open3d=open3d.__version__,cpu_threads=1,primary_ray_slots=36,
        distance_query_slots=40, surface_samples=4, sampling_seeds=[6033,6034],
        fscore_diagonal_fractions=[.005,.01,.02], sampling_family_alpha=.01,
        relative_penalty=.20,uncertainty_multiplier=3,repeat_difference_multiplier=1.,
        output_bytes=2**20,interpreter_sha256=gate.digest(Path(sys.executable).resolve()))
    f=dict(scoring=policy,reference=dict(path=str(reference),identity=gate.item(reference)))
    gate.write(archive/'freeze.json',f)
    gate.write(archive/'authorization.json',dict(commit='old'))
    for phase in score.b.PHASES[:-1]:
        code=archive/f'{phase}-exit-code.txt'
        code.parent.mkdir(exist_ok=True)
        code.write_text('0\n')
        if '/' in phase:
            (archive/f'{phase}-container-absent.txt').write_text('absent\n')
    for phase in ('host','verify'):
        (archive/f'{phase}-exit-code.txt').write_text('1\n')
    roles=dict(material_to_arm=recover.ROLES,images=[])
    evidence=tmp/'material-correspondence.json'
    gate.write(evidence,roles)
    plan=dict(archive=str(archive),archive_receipts={},scoring=policy,material_to_arm=recover.ROLES,
              dent_threshold=.01,limits=dict(cpu_threads=1,virtual_bytes=2**36))
    freeze=tmp/'freeze.json'
    gate.write(freeze,plan)
    digest=gate.digest(freeze)
    auth=tmp/'approval.json'
    gate.write(auth,recover.authorization(plan,'fixture',digest))

    def meshes(*args):
        for arm,z in (('N-A',.19),('N-I',.15)):
            m=v.copy()
            m[:,2]=z
            yield f'{arm}-300000-shared',m,t,{}

    rays=lambda *args:(np.zeros(3),np.tile([0,0,1.],(4,1)))
    with patch.multiple(recover, ROOT=tmp, FREEZE='freeze.json', EVIDENCE='', OUTPUT=output), \
         patch.object(recover,'audit_roles',return_value=roles), \
         patch.object(recover,'compact_pair',return_value={}), \
         patch.object(recover,'proposal',return_value=plan), \
         patch.object(score.b,'clean'), patch.object(score.b,'authorization',return_value=dict(commit='old')), \
         patch.object(score,'load_meshes',side_effect=meshes), \
         patch.multiple(score.pair,SIZE=2,FIT=(1,),VAL=(2,),HELD=(3,),primary=rays,
                        calibration=lambda:[(i,np.eye(3),np.eye(3)) for i in (1,2,3)]), \
         patch.object(recover.os,'sched_getaffinity',return_value={0}), \
         patch.object(recover.resource,'getrlimit',return_value=(2**36,2**36)), \
         patch.dict(recover.os.environ,{'CUDA_VISIBLE_DEVICES':''}), \
         patch.object(sys,'argv',['recover','--authorization',str(auth),'--commit','fixture','--freeze-sha256',digest]):
        recover.main()
    result=gate.read(output/'analysis/verification.json')
    assert (output/'exit-code.txt').read_text()=='0\n'
    assert result['primary_rays']==36 and result['distance_queries']==40
    assert result['primary']['E_A']>result['primary']['E_I']
    assert result['material_to_arm']==recover.ROLES
    assert result['geometry']['N-I-300000-shared']['inward_deformation']['extent']['all']['support']==4


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        root=Path(folder)
        test_streaming(root)
        test_direction()
        test_entry(root)
    print('PASS: streaming, directional penalty, and authorized CPU entry through geometry output.')
