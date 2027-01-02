"""Freeze and execute a bounded CPU-only proxy normal-integration diagnostic."""
import argparse
import os
from pathlib import Path
import subprocess
from importlib.metadata import version

from benchmarks import bell_nero_gate29 as g, sphere_pair as pair
from experiments import smoothcylinder_normal_consensus as archive
from experiments import smoothcylinder_proxy_normals as method
from infrastructure.signatures import require

ROOT = g.ROOT
PROTOCOL = 'smoothcylinder-proxy-normal-integration-v1'
FREEZE = ROOT/'docs/protocols/SMOOTHCYLINDER_PROXY_NORMAL_INTEGRATION_V1.freeze.json'
OUTPUT = archive.OUTPUT.parent/'smoothcylinder-proxy-normal-integration-v1-0228600290954f868e00c76a6393b87a'
WORK = dict(fitting_casts_max=len(pair.FIT)*archive.LATTICE.size, held_casts=2*len(pair.HELD)*pair.SIZE**2,
            vertices_max=150000, faces_max=300000, cg_solves=1, cg_iterations_max=800,
            gpu_calls=0, checkpoint_reads=0, optimizer_updates=0)
RESOURCES = dict(cpus=4, address_space_GiB=16, seconds=1800, kill_grace=30, output_MiB=64)
PACKAGES = ('numpy','scipy','open3d','pillow','matplotlib')


def proposal():
    predecessor = ROOT/'docs/protocols/SMOOTHCYLINDER_CONSENSUS_SCREEN_V1.freeze.json'
    f = g.read(predecessor)
    archive_freeze = ROOT/archive.FREEZE
    a = g.read(archive_freeze)
    seal = f['consensus_targets']
    source_report = ROOT/'docs/results/anisotropic_geometry/smoothcylinder-consensus-screen-v1/execution/geometry-summary.json'
    orientation = g.read(source_report)['topology']['Control-50000']['orientation']
    require(orientation['component_signs']==[-1] and orientation['undefined_faces']==0,'Unexpected original winding')
    proxy = a['inputs']['proxy_mesh']
    require(proxy['identity']==f['control']['evaluate_files']['50000/candidate.ply'],'Wrong T-A mesh')
    return dict(protocol=PROTOCOL,output=str(OUTPUT),policy=method.POLICY,work=WORK,resources=RESOURCES,
        packages={p:version(p) for p in PACKAGES},scoring=f['scoring'],
        inputs=dict(proxy=proxy,seal=dict(path=seal['root']+'/targets.json',identity=seal['seal']),
                    targets=seal['root']+'/targets.npy',calibration=a['inputs']['calibration'],outward_sign=-1),
        evaluation=dict(calibration=f['held_calibration'],depth={str(i):dict(
            path=f['input_root']+f'/depth/Image{i:04}.png',identity=f['held_depth'][f'depth/Image{i:04}.png'])
            for i in pair.HELD}),
        sources={str(name):g.item(ROOT/name) for name in (
            'experiments/run_smoothcylinder_proxy_normals.py','experiments/smoothcylinder_proxy_normals.py',
            'experiments/score_smoothcylinder_proxy_normals.py','experiments/score_smoothcylinder_normal.py',
            'experiments/smoothcylinder_depth_score.py','experiments/report_smoothcylinder_completion.py',
            'experiments/smoothcylinder_normal_consensus.py','experiments/score_sphere_nero.py','benchmarks/sphere_pair.py',
            'docs/protocols/SMOOTHCYLINDER_PROXY_NORMAL_INTEGRATION_V1.md',
            archive_freeze.relative_to(ROOT),source_report.relative_to(ROOT),predecessor.relative_to(ROOT))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-sha256',required=True)
    args = parser.parse_args()
    digest = g.digest(FREEZE)
    f = g.read(FREEZE)
    require(digest==args.freeze_sha256 and f==proposal(),'Detached proxy integration freeze')
    require(len(os.sched_getaffinity(0))==4 and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
            'Wrong CPU execution boundary')
    require(not subprocess.check_output(['git','status','--porcelain']),'Expected clean frozen source')
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    OUTPUT.mkdir(exist_ok=False)
    identity = dict(protocol=PROTOCOL,commit=commit,freeze_sha256=digest)
    g.write(OUTPUT/'execution.json',dict(identity,freeze=f))
    method.refine(f['inputs'],WORK,OUTPUT,identity)
    from experiments import score_smoothcylinder_proxy_normals as offline
    offline.score(f,OUTPUT,identity)
    require(sum(x.stat().st_size for x in OUTPUT.iterdir())<=RESOURCES['output_MiB']*2**20,'Output ceiling')


if __name__=='__main__':
    main()
