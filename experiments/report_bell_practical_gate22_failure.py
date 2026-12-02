"""File-only verification and inventory of the stopped Gate 22 acquisition."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from benchmarks import bell_practical_gate22 as b
from experiments import bell_practical_acquisition_gate22 as acquisition
from benchmarks.donut_recovery_v1 import numeric

COMMIT = 'aa5af8de86c2dadd8a5bd87b396d957aca1551d9'
SHA = '0be4e1288e3a7bb4b36e07be4b8a91327ecc6d4a8fe634c5ecb5f40318cccba1'


def main():
    f = b.plan(SHA)
    root = Path(f['host_output'])
    output = b.ROOT/'docs/results/publication_gate22/failure-v1'
    receipt = b.read(root/'acquisition/receipt.json')
    b.require(b.geometry.digest(root/'freeze.json') == SHA and
              b.read(root/'authorization.json') == b.authorization(f, COMMIT, SHA) and
              receipt['authorization_sha256'] == b.geometry.digest(root/'authorization.json') and
              receipt['commit'] == COMMIT and receipt['freeze_sha256'] == SHA and
              receipt['status'] == 'incomplete', 'Foreign execution evidence')
    b.require((root/'acquisition-exit-code.txt').read_text().strip() == '1' and
              (root/'acquisition-container-absent.txt').read_text().strip() == 'absent' and
              (root/'image-id.txt').read_text().strip() == f['image'] and
              'Image mask ambiguous on this acquisition' in (root/'acquisition-console.txt').read_text(),
              'Unexpected exit, runtime or cleanup evidence')
    b.require(set(receipt['cameras']) == set(map(str, range(10))) and
              not (root/'train').exists() and not (root/'training').exists() and
              not (root/'evaluate').exists(), 'Unexpected phase inventory')
    rows = []
    replay_differences = []
    for c in range(10):
        rays, _, old, ids = acquisition.rows(f, Path(f['acquisition'])/'geometry', Path(f['reference_root']), c)
        patch = numeric(root/f'acquisition/patches/{c}.npz')
        rgb, png, gates = b.assemble(rays['hit'], old, patch)
        archived_gates=receipt['cameras'][str(c)]['convergence']
        for component, gate in gates.items():
            expected=archived_gates[component]
            b.require(gate['passed'] and expected['passed'] and
                      gate['maximum_rgb_difference']==expected['maximum_rgb_difference'],
                      'Scientific convergence decision or maximum difference changed')
            delta=abs(gate['relative_l2']-expected['relative_l2'])
            b.require(delta<=32*np.finfo(float).eps*max(gate['relative_l2'],expected['relative_l2']),
                      'Convergence diagnostic exceeds reduction roundoff')
            replay_differences.append(delta)
        b.require(np.array_equal(rgb, np.load(root/f'acquisition/linear/{c}.npy', allow_pickle=False)) and
                  np.array_equal(png, np.asarray(Image.open(root/f'acquisition/images/{c}.png'))) and
                  np.array_equal(b.image_mask(png).ravel(), rays['hit']) and
                  np.array_equal(patch['pixels'], ids) and
                  np.array_equal(patch['grids'], np.tile(np.array(b.light.BASE)[:, None], (1, len(ids)))) and
                  not receipt['cameras'][str(c)]['refined'], 'Saved acquisition replay differs')
        rows.append(dict(camera=c, missing_rendered=len(ids), archived_reused=len(old['pixels']),
                         foreground=int(rays['hit'].sum()), convergence=gates))
    for group, suffix in (('patches', 'npz'), ('linear', 'npy'), ('images', 'png')):
        b.require({p.name for p in (root/'acquisition'/group).iterdir()} ==
                  {f'{c}.{suffix}' for c in range(10)}, 'Unexpected saved camera inventory')
    rendered = sum(f['inventory'][str(c)]['missing'] for c in range(11))
    work = rendered*sum(n*n for n in b.light.BASE)
    b.require(receipt['counters'] == dict(independent_shadow_directions=work,
              independent_BRDF_point_directions=work), 'Unexpected integration work')
    summary = dict(status='verified_partial_acquisition_failure', run=str(root), commit=COMMIT,
                   freeze_sha256=SHA, authorization=b.item(root/'authorization.json'),
                   failed_receipt=b.item(root/'acquisition/receipt.json'), cameras=rows,
                   convergence_relative_replay_max_delta=max(replay_differences),
                   saved_cameras=10, saved_missing_observations=sum(x['missing_rendered'] for x in rows),
                   attempted_camera=10, attempted_camera_missing=77, integrated_missing_observations=rendered,
                   independent_shadow_directions=work, independent_BRDF_point_directions=work,
                   failed_camera_arrays_saved=False, failed_mask_pixel_ids_known=False,
                   host_cleanup_marker='absent', native_cleanup_success_flag_present=False,
                   geometry_updates=0, checkpoint_loads=0, material_updates=0,
                   geometry_admitted=False, handoff_created=False, decision='FIX AND PROCEED',
                   interpretation='Image-derived uint8 sRGB support failed the exact oracle-hit equality gate. '
                                  'The failing camera arrays were discarded before serialization. '
                                  'Saved evidence does not distinguish exact-zero linear radiance from '
                                  'positive radiance quantized to black.')
    b.write(output/'verification.json', summary)
    artifacts = {str(p.relative_to(root)): b.item(p) for p in sorted(root.rglob('*')) if p.is_file()}
    b.write(output/'artifact-manifest.json', dict(run=str(root), capture_time='post-failure file-only inventory',
               successful_native_finalization=False, files=artifacts,
               verifier=b.item(Path(__file__).resolve())))
    print(output/'verification.json')


if __name__ == '__main__':
    main()
