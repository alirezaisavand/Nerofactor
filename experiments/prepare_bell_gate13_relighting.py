"""Prepare the four-condition relighting input inventory from numeric exports."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_material_geometry_gate13_v3 as m
from benchmarks.donut_relighting_gate6_v1 import LIGHT, physical_axes
from experiments.finalize_bell_material_geometry_gate13_v3 import AUTH_SHA, COMMIT, FREEZE_SHA, OUT


def endpoint_material(path, view):
    with np.load(path, allow_pickle=False) as exported:
        mask = exported['hit_mask']
        np.testing.assert_array_equal(np.flatnonzero(mask), view['pixel_indices'])
        for key, expected in [('position',view['position']),('normal',view['normals'])]:
            np.testing.assert_array_equal(exported[key][mask], expected.astype(np.float32))
        q = exported['Q_world'][mask].astype(np.float64)
        widths, axis, error = physical_axes(q, view['normals'])
        color = exported['kd'][mask].astype(np.float64)
        metallic = exported['metallic'][mask].astype(np.float64)
        m.require(all(np.isfinite(x).all() and ((0<=x)&(x<=1)).all() for x in (color,metallic)),
                  'Nonfinite or out-of-range endpoint material')
        arrays = dict(widths_major_minor=widths, axis=axis, color=color, metallic=metallic)
        return arrays, error


def prepare():
    f = m.freeze(m.ROOT/m.FREEZE, FREEZE_SHA)
    batch = Path(f['host_output'])
    execution = m.read(OUT/'execution.json')
    m.require(execution['commit']==COMMIT and execution['freeze_sha256']==FREEZE_SHA and
              execution['authorization_sha256']==AUTH_SHA and execution['endpoint']==10000 and
              execution['paired_initialization_and_tapes_verified'], 'Completion record differs')
    manifest = m.read(batch/'analysis/artifact-manifest.json')
    m.check(batch/'analysis/summary.json', manifest['files']['summary.json'])
    m.require(m.read(batch/'analysis/summary.json')['status']=='verified_complete', 'Full pair verification required')
    paths = m.paths()
    inv = m.admit(paths)
    vertices,_ = m.g.mesh_arrays(paths['oracle']/'geometry/mesh.ply')
    bounds = np.stack([vertices.min(0),vertices.max(0)]).astype(float)
    panel = list(map(int,m.split()['held_view_nvs']))
    per_camera = {}
    for camera in panel:
        samples = {}
        geometries = {}
        for arm in m.ARMS:
            receipt_path = batch/arm/'recovery.json'
            m.check(receipt_path,manifest['native'][arm])
            receipt = m.read(receipt_path)
            m.require(receipt['status']=='complete' and receipt['optimizer_returns']==10000, 'Endpoint incomplete')
            name = f'step-10000/camera-{camera}/materials.npz'
            m.check(batch/arm/name,receipt['outputs'][name])
            kind = f['arms'][arm]['geometry']
            view, coverage = m.view(camera,kind,paths,bounds)
            _, tensor_error = endpoint_material(batch/arm/name,view)
            samples[arm] = view['pixel_indices']
            geometries[arm] = dict(export_path=str(batch/arm/name), export=receipt['outputs'][name],
                                   max_Q_axis_reconstruction_abs=tensor_error)
        np.testing.assert_array_equal(samples['K1-Oracle'],samples['K1-O1'])
        common = samples['K1-Oracle']
        per_camera[str(camera)] = dict(common_observations=len(common),
            pixels_sha256_le_u32=sha256(common.astype('<u4').tobytes()).hexdigest(), endpoints=geometries,
            oracle_foreground=int(coverage['oracle_hit'].sum()), O1_foreground=int(coverage['O1_hit'].sum()),
            missing_O1=int((coverage['oracle_hit']&~coverage['O1_hit']).sum()),
            excess_O1=int((~coverage['oracle_hit']&coverage['O1_hit']).sum()),
            original_rays=inv['files']['oracle'][f'geometry/rays/{camera}.npz'],
            original_labels=inv['files']['oracle'][f'geometry/labels/{camera}.npz'],
            original_reference=inv['files']['oracle'][f'references/{camera}.npz'],
            reconstructed_raster=inv['files']['O1'][f'rasters/{camera}.npz'])
    count = sum(row['common_observations'] for row in per_camera.values())
    base,high = m.g.BASE,m.g.HIGH
    baseline = count*sum(n*n for n in base)
    ceiling = baseline + m.g.MAX_TOTAL*sum(n*n for n in high)
    m.write(OUT/'relighting-inputs.json', dict(
        status='prepared_input_inventory_pending_separate_execution_freeze_and_approval',
        parent_commit=COMMIT, parent_freeze_sha256=FREEZE_SHA,
        verified_analysis=m.item(batch/'analysis/artifact-manifest.json'),
        input_inventory=m.item(m.ROOT/m.INVENTORY), input_roots={k:str(v) for k,v in paths.items() if k in ('oracle','O1')},
        mesh={'oracle':inv['files']['oracle']['geometry/mesh.ply'],'O1':inv['files']['O1']['candidate.ply']},
        panel=panel, per_camera=per_camera, common_observations=count, light=LIGHT, exposure=1, indirect='zero',
        roles=['oracle_true','oracle_recovered','O1_true','O1_recovered'],
        grids=list(base), refinement_grids=list(high), refinement_per_camera=m.g.MAX_VIEW, refinement_total=m.g.MAX_TOTAL,
        convergence=dict(absolute_rgb=.003,pooled_relative_l2=.002),
        baseline_work=dict(shadow_directions=2*baseline,BRDF_point_directions=4*baseline,
                           environment_point_directions=2*baseline),
        ceiling_work=dict(shadow_directions=2*ceiling,BRDF_point_directions=4*ceiling,
                          environment_point_directions=2*ceiling,primary_rays=0,native_models=0,
                          optimizer_updates=0,checkpoint_loads=0),
        proposed_resources=dict(m.g.RESOURCES,gpu='A100 GPU0',image=f['image'],backend=f['backend']),
        observed_preparation=dict(primary_rays=0,BRDF_evaluations=0,checkpoint_loads=0)))


if __name__ == '__main__':
    prepare()
