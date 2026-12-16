"""Single-phase GPU development for the frozen V2 appearance. No training entry."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from benchmarks import sphere_native_pilot as p
from experiments import run_sphere_native_pilot as entry
from infrastructure.signatures import require

g = p.gate
BASE = 'b5364c295b10097f32c87e106f7a19220d0b5df8'
IMAGE = 'sha256:40024bfedce45251e359d6af63f26bf5a497136d2916d8b06046cc09b5f45331'
FILES = ('experiments/sphere_native_pilot_development.py','experiments/sphere_native_pilot_probe.py',
         'experiments/run_sphere_native_pilot.py','experiments/run_sphere_native_pilot_development.sh',
         'scientific_variants/sphere_v2_real.py','scientific_variants/sphere_native_learned_v2.py',
         'benchmarks/geometry_appearance_gate27.py','benchmarks/geometry_appearance_gate26.py',
         'benchmarks/bell_reference_e11.py','experiments/analyze_geometry_appearance_gate27.py',
         'experiments/geometry_appearance_gate26.py','experiments/train_geometry_appearance_gate27.py')


def launch_plan(out, mode):
    f = p.proposal()
    files = set(f['project_files']) | set(FILES)
    for path in (p.ROOT/'scientific_variants').glob('sphere_v2_fast*'):
        files.add(path.relative_to(p.ROOT).as_posix())
    f.update(protocol='sphere-v2-native-development-'+mode+'-v1',output=str(out),
             development=dict(mode=mode,base=BASE,geometry_updates=0,checkpoint_reads=0,
                              combined_gpu_wall_seconds=1800),
             project_files={name:g.item(p.ROOT/name) for name in sorted(files)})
    if mode=='profile':
        f['implementation']='reference'
        f['probe'].update(native_calls=38,native_sample_slots=38*512*160)
        f['resources'].update(native_inner_seconds=260,native_watchdog_seconds=300)
    else:
        f['implementation']='fused'
        f['probe']['witness_tf32']=mode!='validate-fp32'
        f['probe'].update(native_calls=174,native_sample_slots=5_977_440+42*13*160)
        f['resources'].update(native_inner_seconds=1160,native_watchdog_seconds=1200)
        if mode=='validate-fp32':
            f['probe']['witness_tf32']=False
            f['resources'].update(native_inner_seconds=260,native_watchdog_seconds=300)
    f['resources'].update(host_memory_gib=48,phase_output_bytes=1024**3)
    require(f['image']==IMAGE,'Development runtime image differs')
    return f


def read_plan(path):
    f = g.read(path)
    for name, identity in f['project_files'].items():
        g.check(p.ROOT/name,identity)
    return f


def stage(out, mode):
    require(not out.exists() and not out.is_symlink(),'Development output must be fresh')
    f = launch_plan(out,mode)
    out.mkdir()
    freeze = out/'freeze.json'
    g.write(freeze,f)
    sha = g.digest(freeze)
    g.write(out/'authorization.json',dict(commit=BASE,freeze_sha256=sha,protocol=f['protocol'],
            phase='native',launches=1,retries=0,geometry_updates=0,checkpoint_reads=0,work=f['probe'],
            watchdog_seconds=f['resources']['native_watchdog_seconds']))
    # The development worker never mounts training RGB or checkpoints.
    from shutil import copyfile
    for dest, source, files in (('official',Path(f['official_root']),f['mounted_official']),
                                 ('source',p.ROOT,f['project_files'])):
        for key, identity in files.items():
            target=out/dest/key
            target.parent.mkdir(parents=True,exist_ok=True)
            copyfile(g.check(source/key,identity),target)
            g.check(target,identity)
    moments=out/'moments'
    moments.mkdir()
    for key, item in f['assets'].items():
        identity={k:item[k] for k in ('sha256','bytes')}
        target=moments/(key+'.npz')
        copyfile(g.check(Path(item['path']),identity),target)
        g.check(target,identity)
    for key,item in f['probe_reference']['files'].items():
        g.check(Path(f['probe_reference']['output'])/key,item)
    for value in (f['image'],f['jit_cache_root'],f['probe_reference']['output'],
                  f['resources']['native_watchdog_seconds'],sha):
        print(value)


def run(freeze, sha):
    f = read_plan(freeze)
    require(g.digest(freeze)==sha,'Development freeze checksum differs')
    args=argparse.Namespace(phase='native',arm=None,commit=BASE,freeze_sha256=sha,
                            authorization_sha256=g.digest(Path('/authorization.json')))

    def approval(plan, args, path):
        expected=dict(commit=BASE,freeze_sha256=sha,protocol=f['protocol'],phase='native',
                      launches=1,retries=0,geometry_updates=0,checkpoint_reads=0,work=f['probe'],
                      watchdog_seconds=f['resources']['native_watchdog_seconds'])
        require(Path('/authorization.json')==path and g.read(path)==expected,'Development authorization differs')

    from experiments import sphere_native_pilot_probe as probe
    worker = probe.profile_run if f['development']['mode']=='profile' else probe.run
    with patch.object(p,'approval',approval),patch.object(entry,'probe',worker):
        entry.native_entry()(f,args)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('profile','validate','validate-fp32','native'))
    ap.add_argument('path',type=Path)
    ap.add_argument('--sha')
    args=ap.parse_args()
    if args.mode=='native':
        run(args.path,args.sha)
    else:
        stage(args.path,args.mode)


if __name__=='__main__':
    main()
