"""Frozen saved-material Bell relighting acquisition and paired refinement."""
from hashlib import sha256
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from benchmarks import bell_material_geometry_gate13_v3 as parent
from benchmarks.bell_e11 import convergence
from benchmarks.donut_relighting_gate6_v1 import LIGHT, POINT_BATCH, DIRECTION_CHUNK
from experiments.prepare_bell_gate13_relighting import endpoint_material
from infrastructure.signatures import require
from infrastructure.stage_sources import ROOT, PINS, baseline, digest

g = parent.g
read, write, check, item = g.read, g.write, g.check, g.item
PROTOCOL = 'bell-unseen-light-geometry-material-gate14-v1'
FREEZE = 'docs/protocols/BELL_UNSEEN_RELIGHT_GATE14_V1.freeze.json'
RESULTS = 'docs/results/publication_gate13/complete-v3'
INPUTS = RESULTS + '/relighting-inputs.json'
PANEL = (11, 105, 114, 17, 76)
GEOMETRIES = ('oracle', 'O1')
ARMS = ('K1-Oracle', 'K1-O1')
MATERIALS = ('true', 'recovered')
ROLES = tuple(f'{geometry}_{material}' for geometry in GEOMETRIES for material in MATERIALS)
COMPONENTS = ('diffuse', 'specular', 'RGB')
BASE, HIGH = g.BASE, g.HIGH
MAX_VIEW, MAX_TOTAL = g.MAX_VIEW, g.MAX_TOTAL
SOURCES = tuple(dict.fromkeys((*parent.SOURCES, parent.FREEZE, INPUTS,
    RESULTS+'/publication-manifest.json', RESULTS+'/artifact-manifest.json', RESULTS+'/execution.json',
    'experiments/finalize_bell_material_geometry_gate13_v3.py', 'experiments/prepare_bell_gate13_relighting.py',
    'benchmarks/donut_relighting_gate6_v1.py', 'benchmarks/material_information_e14.py',
    'experiments/donut_relighting_gate6_v1.py', 'docs/evidence/RAY_BACKEND_E11C_ACCEPTANCE_V2.json',
    'benchmarks/bell_relight_gate14.py', 'experiments/bell_relight_gate14.py',
    'experiments/analyze_bell_relight_gate14.py', 'experiments/run_bell_relight_gate14.sh',
    'tests/scientific/test_bell_relight_gate14.py', 'docs/protocols/BELL_UNSEEN_RELIGHT_GATE14_V1.md',
    'docs/RESEARCH_BACKLOG_GATE14.md')))


def work(count, refined):
    directions = count*sum(n*n for n in BASE) + refined*sum(n*n for n in HIGH)
    return dict(shadow_directions=2*directions, environment_point_directions=2*directions,
                BRDF_point_directions=4*directions, primary_rays=0, native_models=0,
                optimizer_updates=0, checkpoint_loads=0)


def definition(output):
    inputs = read(ROOT/INPUTS)
    resources = inputs['proposed_resources']
    count = sum(row['common_observations'] for row in inputs['per_camera'].values())
    require(count == inputs['common_observations'] == 19516 and inputs['panel'] == list(PANEL)
            and inputs['roles'] == list(ROLES) and inputs['light'] == LIGHT
            and inputs['exposure'] == 1 and inputs['indirect'] == 'zero'
            and inputs['grids'] == list(BASE) and inputs['refinement_grids'] == list(HIGH)
            and inputs['refinement_per_camera'] == MAX_VIEW and inputs['refinement_total'] == MAX_TOTAL
            and inputs['ceiling_work'] == work(count, MAX_TOTAL)
            and all(inputs['baseline_work'][k] == work(count, 0)[k] for k in inputs['baseline_work'])
            and inputs['convergence'] == dict(absolute_rgb=.003, pooled_relative_l2=.002),
            'Prepared Gate 13 relighting definition differs')
    return dict(protocol=PROTOCOL, host_output=str(output), inputs=item(ROOT/INPUTS),
                image=resources['image'], backend=resources['backend'],
                resources=dict(g.RESOURCES, inner_kill_grace_seconds=20,
                               analysis_seconds=600, analysis_kill_grace_seconds=20),
                point_batch=POINT_BATCH, direction_chunk=DIRECTION_CHUNK,
                panel=list(PANEL), roles=list(ROLES), illumination=LIGHT, exposure=1, indirect='zero',
                base=list(BASE), refined=list(HIGH), limits=work(count, MAX_TOTAL),
                max_refine_per_camera=MAX_VIEW, max_refine_total=MAX_TOTAL, common_observations=count,
                convergence=inputs['convergence'], sources={name:digest(ROOT/name) for name in SOURCES})


def freeze(sha):
    path = ROOT/FREEZE
    require(digest(path) == sha, 'Gate 14 freeze SHA differs')
    f = read(path)
    out = Path(f['host_output'])
    require(out.resolve() == out and out.parent == Path('/home/isavand/paper/evidence')
            and out.name.startswith('bell-relight-gate14-') and f == definition(out), 'Gate 14 freeze differs')
    baseline('material', PINS['material'])
    return f


def authorization(f, commit, sha):
    return dict(approved=True, protocol=PROTOCOL, commit=commit, freeze_sha256=sha, host_output=f['host_output'],
                image=f['image'], backend=f['backend'], input_inventory_sha256=f['inputs']['sha256'],
                limits=f['limits'], resources=f['resources'], gpu='0', maximum_execution_launches=1,
                checkpoint_deserialization=False, training=False, retries=False)


def paths(native=False):
    inputs = read(ROOT/INPUTS)
    execution = read(ROOT/RESULTS/'execution.json')
    roots = {k:Path(p) for k,p in inputs['input_roots'].items()}
    for geometry, arm in zip(GEOMETRIES, ARMS):
        roots[geometry+'_endpoint'] = Path(execution['batch'])/arm/'step-10000'
    roots['parent_analysis'] = Path(execution['batch'])/'analysis'
    return {k:Path('/inputs')/k for k in roots} if native else roots


def load_inputs(p):
    inputs = read(ROOT/INPUTS)
    analysis_manifest = ROOT/RESULTS/'artifact-manifest.json'
    check(analysis_manifest, inputs['verified_analysis'])
    check(p['parent_analysis']/'artifact-manifest.json', inputs['verified_analysis'])
    manifest = read(analysis_manifest)
    check(p['parent_analysis']/'summary.json', manifest['files']['summary.json'])
    summary = read(p['parent_analysis']/'summary.json')
    require(summary['status'] == 'verified_complete' and summary['primary_step'] == 10000
            and manifest['commit'] == inputs['parent_commit']
            and manifest['freeze_sha256'] == inputs['parent_freeze_sha256'], 'Gate 13 verification differs')
    meshes = {}
    for geometry,name in zip(GEOMETRIES, ('geometry/mesh.ply','candidate.ply')):
        check(p[geometry]/name, inputs['mesh'][geometry])
        meshes[geometry] = g.mesh_arrays(p[geometry]/name)
    vertices = meshes['oracle'][0]
    bounds = np.stack([vertices.min(0),vertices.max(0)]).astype(float)
    cameras = {}
    for camera in PANEL:
        expected = inputs['per_camera'][str(camera)]
        for field,path in (
                ('original_rays', p['oracle']/f'geometry/rays/{camera}.npz'),
                ('original_labels', p['oracle']/f'geometry/labels/{camera}.npz'),
                ('original_reference', p['oracle']/f'references/{camera}.npz'),
                ('reconstructed_raster', p['O1']/f'rasters/{camera}.npz')):
            check(path, expected[field])
        paired_path = p['parent_analysis']/f'paired-10000-camera-{camera}.npz'
        check(paired_path, manifest['files'][paired_path.name])
        views, fields = {}, {}
        for geometry,arm in zip(GEOMETRIES, ARMS):
            view, masks = parent.view(camera, geometry, p, bounds)
            ids = view['pixel_indices']
            require(len(ids) == expected['common_observations'] and
                    sha256(ids.astype('<u4').tobytes()).hexdigest() == expected['pixels_sha256_le_u32'],
                    'Gate 14 common pixels differ')
            export = p[geometry+'_endpoint']/f'camera-{camera}/materials.npz'
            check(export, expected['endpoints'][arm]['export'])
            recovered, _ = endpoint_material(export, view)
            views[geometry] = view
            truth = {k:view[k] for k in ('widths_major_minor','axis','color','metallic')}
            fields[geometry] = dict(true=truth,recovered=recovered)
        np.testing.assert_array_equal(views['oracle']['pixel_indices'],views['O1']['pixel_indices'])
        np.testing.assert_array_equal(views['oracle']['outgoing'], views['O1']['outgoing'])
        for key,actual in (
                ('oracle_foreground',masks['oracle_hit'].sum()),('O1_foreground',masks['O1_hit'].sum()),
                ('missing_O1',(masks['oracle_hit']&~masks['O1_hit']).sum()),
                ('excess_O1',(~masks['oracle_hit']&masks['O1_hit']).sum())):
            require(actual == expected[key], 'Gate 14 foreground coverage differs')
        with np.load(paired_path, allow_pickle=False) as archive:
            paired = {k:archive[k] for k in archive.files}
        np.testing.assert_array_equal(paired['pixel_indices'], views['oracle']['pixel_indices'])
        cameras[camera] = dict(views=views, fields=fields, masks=masks, paired=paired)
    return meshes,cameras


# Use the accepted Gate 12 selector for one component triplet per condition.
_choose = FunctionType(g.choose.__code__, dict(g.choose.__globals__, ARMS=ROLES, KINDS=('primary',)))


def choose(states, done):
    conditions = {}
    for geometry in GEOMETRIES:
        for index, material in enumerate(MATERIALS):
            conditions[f'{geometry}_{material}'] = dict(
                pixels=states[geometry]['pixels'], components=states[geometry]['components'][:,:,index:index+1])
    return _choose(conditions, done)


def _paired():
    return FunctionType(g.paired.__code__, dict(g.paired.__globals__, choose=choose))


def solve_camera(camera, fetch, refined_total):
    views = {geometry:dict(pixels=view['pixel_indices'], rows=np.arange(len(view['pixel_indices'])))
             for geometry,view in camera['views'].items()}
    return _paired()(views, fetch, refined_total)


def gates(states):
    return {f'{geometry}_{material}': {
        component:convergence(states[geometry]['components'][1,:,i,j], states[geometry]['components'][0,:,i,j])
        for j,component in enumerate(COMPONENTS)}
        for geometry in GEOMETRIES for i,material in enumerate(MATERIALS)}


def integrator():
    """Inject only the declared light and two roles into the accepted Gate 6 loop."""
    from experiments.donut_relighting_gate6_v1 import integrate
    config = SimpleNamespace(ROLES=MATERIALS, POINT_BATCH=POINT_BATCH,
                             DIRECTION_CHUNK=DIRECTION_CHUNK, LIGHT=LIGHT)
    return FunctionType(integrate.__code__,dict(integrate.__globals__,g=config))


def capture_name(camera, geometry, grid, prefix):
    return f'{camera}-{geometry}-{prefix}-{grid}.npz'


def validate_capture(record, pixels, grid):
    values = record['components']
    visible = record['visibility']
    require(set(record) == {'pixels','grid','components','visibility'} and record['grid'].shape == ()
            and record['grid'].dtype.kind in 'iu' and int(record['grid']) == grid
            and record['pixels'].dtype.kind in 'iu' and np.array_equal(record['pixels'],pixels)
            and values.shape == (len(pixels),2,3,3) and values.dtype == np.float64
            and np.isfinite(values).all() and (values>=0).all()
            and np.array_equal(values[:,:,0]+values[:,:,1],values[:,:,2])
            and visible.dtype == np.int64 and visible.shape == (len(pixels),)
            and ((visible>=0)&(visible<=grid**2)).all(), 'Invalid Gate 14 quadrature capture')
