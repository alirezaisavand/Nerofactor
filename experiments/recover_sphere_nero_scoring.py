"""Complete archived Sphere V2 geometry scoring under a separate CPU authorization."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import sys
import traceback
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks import bell_nero_gate29 as gate
from benchmarks import sphere_nero_baseline as baseline
from benchmarks.sphere_material_roles import audit_roles
from experiments import score_sphere_nero as score
from infrastructure.signatures import require

ROOT=baseline.ROOT
ARCHIVE=Path('/home/isavand/paper/evidence/sphere-scalar-nero-baseline-v2-91a7f956c7cc4af593da24f21d303616')
OUTPUT=ARCHIVE.with_name('sphere-scalar-nero-v2-cpu-scoring-recovery-8871ef69c22e4612807823597326cefc')
EVIDENCE='docs/results/anisotropic_geometry/baseline-v2-scoring-recovery'
FREEZE='docs/protocols/SPHERE_NERO_V2_SCORING_RECOVERY.freeze.json'
PROTOCOL='sphere-nero-v2-cpu-scoring-recovery-v1'
ROLES={'isotropic':'N-A','anisotropic':'N-I'}
NUMBER=rb'([-+0-9.eE]+)'
PREFIX=re.compile(rb'^\{"step": (\d+), "PSNR": '+NUMBER+rb', "metrics": \{')
SUFFIX=re.compile(rb'"psnr": '+NUMBER+rb', "ssim": \['+NUMBER+rb'\]\}\}$')


def validation_scalars(path, *, chunk_bytes=1024**2):
    """Keep only 256 bytes at either end of each native validation record."""
    head=tail=b''
    length=0
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(chunk_bytes),b''):
            parts=chunk.split(b'\n')
            for index,part in enumerate(parts):
                if len(head)<256:
                    head+=part[:256-len(head)]
                tail=part[-256:] if len(part)>=256 else (tail+part)[-256:]
                length+=len(part)
                if index==len(parts)-1:
                    continue
                prefix=PREFIX.match(head)
                suffix=SUFFIX.search(tail)
                require(prefix is not None and suffix is not None,'Malformed native validation row')
                score_psnr=float(prefix[2])
                require(score_psnr==float(suffix[1]),'Native validation PSNR fields disagree')
                yield dict(step=int(prefix[1]),PSNR=score_psnr,SSIM=float(suffix[2]))
                head=tail=b''
                length=0
    require(length==0,'Unterminated native validation row')


def proposal():
    f=gate.read(ARCHIVE/'freeze.json')
    paths=[f'{EVIDENCE}/material-correspondence.json',
        'experiments/recover_sphere_nero_scoring.py','experiments/score_sphere_nero.py',
        'benchmarks/sphere_material_roles.py','benchmarks/sphere_nero_baseline.py',
        'tests/test_sphere_nero_scoring_recovery.py','experiments/acquire_sphere_pair.py',
        'tests/test_sphere_nero_baseline.py']
    receipts=['freeze.json','authorization.json','host-exit-code.txt','verify-exit-code.txt',
              'pair-exit-code.txt','verify-console.txt']
    for arm in baseline.ARMS:
        for phase,name in (('train','training.json'),('evaluate','evaluation.json')):
            receipts.extend((f'{arm}/{phase}/{name}',f'{arm}/{phase}-exit-code.txt',
                             f'{arm}/{phase}-container-absent.txt'))
    require(gate.digest(ARCHIVE/'freeze.json')=='77e0b04c538520a02a75ef597faeed7480265afb563b933d775d9d8e29164d63',
            'Foreign native freeze')
    return dict(protocol=PROTOCOL,archive=str(ARCHIVE),output=str(OUTPUT),material_to_arm=ROLES,
                dent_threshold=.01,scoring=f['scoring'],
                limits=dict(cpu_threads=4,virtual_bytes=64*1024**3,wall_seconds=14400,
                            kill_grace_seconds=30,checkpoint_reads=0,GPU=0,optimizer_updates=0,
                            new_fields=0,photometric_renders=0,retries=0),
                archive_receipts={name:gate.item(ARCHIVE/name) for name in receipts},
                project_files={name:gate.item(ROOT/name) for name in paths})


def authorization(f,commit,freeze):
    return dict(approved=True,commit=commit,freeze_sha256=freeze,execution=f)


def compact_pair(f,args,archive):
    observations={}
    streams=[]
    for arm in baseline.ARMS:
        train=archive/arm/'train'
        receipt=baseline.completed_training(f,score.arm_args(args,arm),train)
        require(receipt['observed_ray_batches']==f['work']['updates']
                and receipt['observed_shuffles']==f['work']['shuffle_permutations'],'Detached observer counts')
        streams.append(score.replay_rays(train,f['work']))
        validation=list(validation_scalars(train/'validation.jsonl'))
        require([row['step'] for row in validation]==list(range(5000,300001,5000)) and
                validation[-1]['PSNR']==receipt['last_validation']['PSNR'],'Incomplete native validation')
        stability=score.lines(train/'initial-stability.jsonl')
        require([r['step'] for r in stability]==list(range(1000)),'Incomplete initial stability')
        observations[arm]=dict(initializer=receipt['initializer'],validation=validation,
            stability=dict(inner_positive=[r['step']+1 for r in stability if r['inner_positive']],
                outer_positive=[r['step']+1 for r in stability if r['outer_positive']],
                inner_denominator=[r['step']+1 for r in stability if r['inner_denominator_active']],
                outer_denominator=[r['step']+1 for r in stability if r['outer_denominator_active']]),
            wall_seconds=receipt['wall_seconds'],peak_RSS_bytes=receipt['peak_RSS_bytes'],
            peak_cuda_allocated_bytes=receipt['peak_cuda_allocated_bytes'])
    require(observations['N-I']['initializer']==observations['N-A']['initializer'],'Initialization differs')
    comparison={k:score.divergence(streams[0][:,i],streams[1][:,i])
                for i,k in enumerate(('rays','cpu_rng','cuda_rng'))}
    with (archive/'training-comparison.json').open('rb') as stream:
        stream.seek(-4096,os.SEEK_END)
        tail=stream.read(4096).decode()
    original=json.JSONDecoder().raw_decode(tail.split('"stream_comparison": ',1)[1])[0]
    require(original==comparison,'Detached paired ledger evidence')
    return dict(arms=observations,stream_comparison=comparison)


def execute(plan,output):
    archive=Path(plan['archive'])
    for name,item in plan['archive_receipts'].items():
        gate.check(archive/name,item)
    f=gate.read(archive/'freeze.json')
    auth=gate.read(archive/'authorization.json')
    args=SimpleNamespace(commit=auth['commit'],freeze_sha256=gate.digest(archive/'freeze.json'),
                         authorization_sha256=gate.digest(archive/'authorization.json'))
    require(auth==baseline.authorization(f,args.commit,args.freeze_sha256)
            and f['scoring']==plan['scoring'],'Detached native authorization or scoring definitions')
    for phase in ('verify','host'):
        require((archive/f'{phase}-exit-code.txt').read_text().strip()=='1','Expected archived failed verifier')
    require(not any((archive/'analysis').iterdir()),'The original analysis contains scored outputs')
    roles=audit_roles(baseline.ACQUISITION,f)
    require(roles==gate.read(ROOT/EVIDENCE/'material-correspondence.json') and
            roles['material_to_arm']==plan['material_to_arm']==ROLES,'Sphere role evidence differs')
    gate.write(output/'material-correspondence.json',roles)
    result=compact_pair(f,args,archive)
    result['recovery_authorization_sha256']=gate.digest(output/'authorization.json')
    (output/'analysis').mkdir()
    score.score_geometry(f,args,archive,output/'analysis',result,plan['material_to_arm'],
                         dent_threshold=plan['dent_threshold'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorization',required=True,type=Path)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--freeze-sha256',required=True)
    args=parser.parse_args()
    baseline.clean(args.commit)
    require(gate.digest(ROOT/FREEZE)==args.freeze_sha256,'Sphere recovery freeze mismatch')
    plan=gate.read(ROOT/FREEZE)
    require(plan==proposal(),'Sphere recovery sources or evidence differ')
    auth=gate.read(args.authorization)
    require(auth==authorization(plan,args.commit,args.freeze_sha256),'Missing exact Sphere recovery authorization')
    limits=plan['limits']
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))==limits['cpu_threads']
            and 0<resource.getrlimit(resource.RLIMIT_AS)[0]<=limits['virtual_bytes'],'Expected bounded CPU runtime')
    require(gate.digest(Path(sys.executable).resolve())==plan['scoring']['interpreter_sha256'],
            'Unexpected scoring interpreter')
    OUTPUT.mkdir(exist_ok=False)
    gate.write(OUTPUT/'authorization.json',auth)
    code=1
    try:
        execute(plan,OUTPUT)
        code=0
    except BaseException:
        (OUTPUT/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        (OUTPUT/'exit-code.txt').write_text(f'{code}\n')


if __name__=='__main__':
    main()
