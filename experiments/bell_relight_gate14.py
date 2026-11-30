"""Execute only the separately authorized Gate 14 independent integration."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_relight_gate14 as m
from experiments.donut_reconstructed_geometry_v1 import interrupted, save


def approved(f, args, path):
    m.require(len(args.commit) == 40 and m.digest(path) == args.authorization_sha256 and
              m.read(path) == m.authorization(f, args.commit, args.freeze_sha256),
              'Separate exact Gate 14 execution approval required')


def execute(f, args):
    auth = Path('/authorization.json')
    approved(f, args, auth)
    paths = m.paths(native=True)
    outputs = Path('/outputs')
    root = outputs/'render'
    m.require(os.getuid() != 0 and all(os.statvfs(path).f_flag & os.ST_RDONLY for path in
              (Path('/'), m.ROOT, auth, *paths.values())) and
              not os.statvfs(outputs).f_flag & os.ST_RDONLY and
              {row.split(':')[0].strip() for row in Path('/proc/net/dev').read_text().splitlines()[2:]} == {'lo'},
              'Gate 14 requires read-only inputs and networkless non-root execution')
    root.mkdir()
    limit = f['resources']
    started = time.monotonic()
    counters = dict.fromkeys(f['limits'], 0)
    receipt = dict(protocol=m.PROTOCOL, status='incomplete', commit=args.commit, freeze_sha256=args.freeze_sha256,
                   authorization_sha256=args.authorization_sha256, image=f['image'], counters=counters,
                   views={}, cleanup_verified=False)

    def charge(counter, count):
        m.require(time.monotonic()-started < limit['inner_seconds'], 'Gate 14 inner wall limit')
        m.require(counters[counter]+count <= f['limits'][counter], f'Gate 14 work limit {counter}')
        counters[counter] += count

    def integrate_charge(counter, count):
        if counter == 'independent_shadow_directions':
            charge('shadow_directions', count)
            charge('environment_point_directions', count)
        else:
            m.require(counter == 'independent_BRDF_point_directions', 'Unexpected integration charge')
            charge('BRDF_point_directions', count)

    def check_storage():
        m.require(sum(p.stat().st_size for p in outputs.rglob('*') if p.is_file()) <= limit['output_bytes'],
                  'Gate 14 output limit')

    try:
        meshes, cameras = m.load_inputs(paths)
        import torch
        from benchmarks.generate_bell_e11 import run_with_cleanup
        from experiments.bell_quadrature_e11e import controls
        from infrastructure.stage_sources import PINS, activate
        from infrastructure.verified_ray_backend import load

        m.require(torch.__version__ == '1.8.1+cu111' and torch.version.cuda == '11.1' and
                  not torch._C._GLIBCXX_USE_CXX11_ABI and torch.cuda.device_count() == 1 and
                  'A100' in torch.cuda.get_device_name(0),'Reviewed Gate 14 CUDA runtime required')
        backend = load('predicate_fp64',f['image'])
        m.require(backend == f['backend'], 'Gate 14 tracing backend differs')
        activate('material',PINS['material'])
        from raytracing import RayTracer

        receipt.update(backend=backend, quadrature_controls=controls(), runtime=dict(
            torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, device=torch.cuda.get_device_name(0)))
        torch.set_num_threads(limit['cpu_threads'])
        torch.cuda.set_per_process_memory_fraction(limit['cuda_allocator_fraction'])
        integrate = m.integrator()

        def work():
            tracers = {key:RayTracer(v.astype(np.float32), faces.astype(np.int32))
                       for key,(v,faces) in meshes.items()}
            total = 0
            for camera, data in cameras.items():
                def fetch(geometry, selected, grid, prefix):
                    with torch.no_grad():
                        result = integrate(data['views'][geometry], data['fields'][geometry], selected['rows'],
                                           grid, tracers[geometry], torch, integrate_charge)
                    m.validate_capture(result, selected['pixels'], grid)
                    save(root/m.capture_name(camera,geometry,grid,prefix),result)
                    check_storage()
                    return result

                print(f'Gate 14 camera {camera} started', flush=True)
                states, refined = m.solve_camera(data, fetch, total)
                total += len(refined)
                gates = m.gates(states)
                m.require(all(g['passed'] for group in gates.values() for g in group.values()),
                          'Gate 14 paired convergence failed')
                receipt['views'][str(camera)] = dict(refined_pixels=refined, convergence=gates)
                print(f'Gate 14 camera {camera} converged with {len(refined)} refined points', flush=True)
            m.require(counters == m.work(f['common_observations'],total), 'Gate 14 exact work accounting failed')
            receipt['refined_total'] = total

        run_with_cleanup(work,torch)
        receipt['cleanup_verified'] = True
        receipt['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        check_storage()
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        receipt['elapsed_seconds'] = time.monotonic()-started
        receipt['host_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        receipt['outputs'] = {path.name:m.item(path) for path in sorted(root.glob('*.npz'))}
        m.write(root/'receipt.json',receipt)
        check_storage()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight','execute'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+flag, required=True)
    parser.add_argument('--authorization', type=Path)
    args = parser.parse_args()
    f = m.freeze(args.freeze_sha256)
    if args.phase == 'execute':
        execute(f,args)
        return
    m.require(args.authorization is not None, 'Authorization path required')
    approved(f,args,args.authorization)
    out = Path(f['host_output'])
    m.require(out.parent.is_dir() and not out.exists(), 'Fresh Gate 14 batch required')
    paths = m.paths()
    m.load_inputs(paths)
    print(out)
    print(f['image'])
    for key,path in paths.items():
        print(f'{path}\t/inputs/{key}')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM,interrupted)
    main()
