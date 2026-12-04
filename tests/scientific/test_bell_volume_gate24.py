import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from benchmarks import bell_volume_gate24 as b
from experiments import bell_volume_gate24 as native
from experiments.report_bell_volume_gate24 import depth_mechanisms, diagnostic_normals, jpeg_audit
from infrastructure.signatures import SignatureError


SOURCE = b.ROOT / 'scientific_sources/geometry_g'


def load_definitions(path, names, scope):
    path = SOURCE / path
    tree = ast.parse(path.read_text())
    targets = [node for node in ast.walk(tree) if getattr(node, 'name', None) in names]
    assert {node.name for node in targets} == names and len(targets) == len(names)
    exec(compile(ast.Module(body=targets, type_ignores=[]), str(path), 'exec'), scope)


class ToySDF(torch.nn.Module):
    def forward(self, inputs):
        return torch.stack((inputs[..., 2]+.55, inputs[..., 1]), -1)

    def sdf(self, x):
        return self.forward(x)[..., :1]

    def gradient(self, x):
        self.sdf(x)  # A nested SDF call must be charged and excluded from the direct validation capture.
        grad = torch.zeros_like(x)
        grad[..., 2] = 1
        return grad


class ToyAppearance(torch.nn.Module):
    cfg = {'human_light': False}

    def forward(self, points, gradients, dirs, features, poses, inter_results=False, step=None):
        rgb = (points + 2).sigmoid()
        occ = {'reflective': dirs}
        if inter_results:
            return rgb, occ, {}
        return rgb, occ, rgb, rgb


def reflection(sdf, deviation, points, directions, **_):
    value = sdf(points)
    return value, value*0, value


def forbid_extraction():
    raise AssertionError('This function should never be entered')


def toy_ray_samples(self, origins, directions, near, far, perturb):
    assert perturb == 0
    return torch.linspace(0, 4, 160).expand(len(origins), 160)


def toy_inner_alpha(self, points, dists, dirs, cosine, step):
    sc = self.sdf_network(points)[:, 0]
    grad = self.sdf_network.gradient(points)
    alpha = torch.where(points[:, 0] == 0, .6*((sc.abs()<.025) | (
        (sc-.8).abs()<.025)).float(), torch.zeros_like(sc))
    return alpha, grad, sc[:, None], torch.ones_like(sc), sc


def toy_outer_alpha(self, points, dists, dirs, nerf):
    density = torch.ones_like(dists)*.25
    return density, torch.full_like(points, .3)


def rendered_fixture():
    scope = dict(np=np, torch=torch, F=F, get_intersection=reflection)
    methods = {'render', 'render_core', 'compute_validation_info', 'compute_occ_loss', 'binary_cross_entropy'}
    load_definitions('network/renderer.py', methods, scope)
    cls = type('Renderer', (torch.nn.Module,), {
        **{name: scope[name] for name in methods}, 'sample_ray': toy_ray_samples,
        'compute_sdf_alpha': toy_inner_alpha, 'compute_density_alpha': toy_outer_alpha,
        'get_curvature_loss': lambda self, pts, grad: self.sdf_network.gradient(pts)[:, 0],
        'sdf_inter_fun': lambda self, x: self.sdf_network.sdf(x)})
    model = cls().eval()
    model.cfg = {'perturb': 1, 'use_refscores': False, 'occ_loss_step': 20000}
    model.sdf_network = ToySDF()
    model.color_network = ToyAppearance()
    model.deviation_network = model.outer_nerf = None
    field = SimpleNamespace(SDFNetwork=ToySDF, extract_geometry=forbid_extraction)
    caps = dict(checkpoint_loads=1, renders=1, rays=2, sample_slots=320, sdf_forwards=1024,
                sdf_gradients=512, shaded_points=512)
    capture = native.Capture(torch, field, SimpleNamespace(NeROShapeRenderer=cls), model,
                             {'step': 15000}, caps)
    origins = torch.tensor([[0.,0.,-2.],[.3,0.,-2.]])
    directions = torch.tensor([[0.,0.,1.],[0.,0.,1.]])
    with torch.no_grad(), capture:
        capture.phase = 'render'
        output = model.render(origins, directions, None, None, torch.zeros(2,3,4),
                              0, 0, is_train=False, step=14999, is_nerf=False)
        capture.store('native_', native.OUTPUTS, output)
    a = capture.array
    a.update(origins=origins.numpy(), directions=directions.numpy())
    assert sys.getprofile() is None
    return a, capture


def test_capture_and_native_depth_reconstruction():
    a, capture = rendered_fixture()
    d = depth_mechanisms(a)
    assert capture.work['checkpoint_loads'] == 0
    assert capture.work['renders'] == 1 and capture.work['sample_slots'] == 320
    inner = int(a['inner_mask'].sum())
    assert capture.work['sdf_forwards'] == inner*3+6
    assert capture.work['sdf_gradients'] == inner*2+2
    assert capture.work['shaded_points'] == inner+2
    np.testing.assert_allclose(a['validation_sdf'], a['validation_points'][:,2]+.55)
    np.testing.assert_allclose(d['attenuation'][0, a['inner_mask'][0]][0], ((.75+1e-7)/(1+1e-7))**40)
    assert d['secondary_peak'].tolist() == [True, False]
    assert d['dominant_midpoint'][0] > d['dominant_depth'][0]
    assert np.isnan(d['independent_inner_depth'][1])
    assert np.count_nonzero(np.isfinite(d['full_normalized_depth'])) == 2
    capture.phase = 'diagnostics'
    with pytest.raises(SignatureError, match='Exceeded sdf_forwards'):
        with capture:
            capture.net.sdf_network(torch.zeros(1025,3))
    assert sys.getprofile() is None
    a['native_depth'][0] += .001
    with pytest.raises(AssertionError):
        depth_mechanisms(a)


def test_normal_alternatives_preserve_undefined_rows():
    a, _ = rendered_fixture()
    d = depth_mechanisms(a)
    a['mesh_depth'] = np.array([1.45, np.inf])
    a['mesh_normal'] = np.array([[0,0,1],[0,0,0]])
    for key in ('independent_inner_depth','dominant_midpoint'):
        a[key+'_positions'] = a['origins'] + a['directions']*d[key][:,None]
        a[key+'_gradient'] = np.array([[0,0,2.],[np.nan]*3])
        a[key+'_sdf'] = np.array([0,np.nan])
    result = diagnostic_normals(a, d)
    np.testing.assert_array_equal(result['dominant_midpoint'][0], [0,0,1])
    assert np.isnan(result['dominant_midpoint'][1]).all()
    assert np.isnan(result['mesh'][1]).all()
    a['dominant_midpoint_positions'][0,2] -= .01
    with pytest.raises(AssertionError):
        diagnostic_normals(a,d)


def test_exact_native_validation_dispatch_and_exporter(tmp_path):
    tree = ast.parse((SOURCE/'network/renderer.py').read_text())
    shape = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='NeROShapeRenderer')
    test_step = next(n for n in shape.body if isinstance(n, ast.FunctionDef) and n.name=='test_step')
    call = next(n for n in ast.walk(test_step) if isinstance(n, ast.Call) and
                isinstance(n.func, ast.Attribute) and n.func.attr=='render')
    assert [ast.literal_eval(n) for n in call.args[-2:]] == [0,0]
    assert {kw.arg: ast.unparse(kw.value) for kw in call.keywords} == {
        'is_train': 'False', 'step': 'step', 'is_nerf': 'is_nerf'}
    keys = set()
    for n in test_step.body:
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'outputs_keys':
            keys.update(ast.literal_eval(n.value))
        if isinstance(n, ast.AugAssign) and ast.unparse(n.target) == 'outputs_keys':
            keys.update(ast.literal_eval(n.value))
    assert set(native.EXPORT_KEYS) == keys-{'depth','gradient_error','occ_prob_gt'}

    from types import ModuleType
    metrics = ModuleType('metrics_fixture')
    scope = metrics.__dict__
    def border(img, top, bottom, left, right, **options):
        return np.pad(img, ((top,bottom),(left,right),(0,0)), constant_values=options["value"])
    cv2 = SimpleNamespace(copyMakeBorder=border, BORDER_CONSTANT=0)
    scope.update(np=np,cv2=cv2,Path=Path,Loss=object,imsave=None,structural_similarity=None)
    load_definitions('utils/draw_utils.py', {'concat_images', 'concat_images_list'}, scope)
    load_definitions('utils/base_utils.py', {'color_map_backward'}, scope)
    # metrics.py has its own selected top-level definitions.
    path = SOURCE/'network/metrics.py'
    tree = ast.parse(path.read_text())
    definitions = {'ShapeRenderMetrics','draw_materials','get_key_images','process_key_img','compute_psnr'}
    exec(compile(ast.Module(body=[n for n in tree.body if getattr(n,'name',None) in definitions],
                            type_ignores=[]),str(path),'exec'),scope)
    layout = native.exporter_layout(metrics,torch)
    assert layout == {'normal':[0,2],'fg_acc':[4,0]}
    layout['opacity_candidates'] = [[4,0],[4,1],[4,2]]
    image = np.zeros((160,128,3),np.uint8)
    image[128:,:16] = 255
    from PIL import Image
    path = tmp_path/'montage.jpg'
    Image.fromarray(image).save(path,quality=95)
    data = dict(native_normal=np.zeros((2,3)), native_fg_acc=np.array([1.,0.]), pixels=np.array([0,31]))
    assert jpeg_audit(data,path,layout)['best_supported_archive_opacity_tile'] == '4,0'
    data['native_fg_acc'][:] = .2
    assert jpeg_audit(data,path,layout)['best_supported_archive_opacity_tile'] is None


def test_ray_identity_and_rejection():
    o = torch.tensor([[0.,0.,-2.],[0.,0.,-2.]])
    d = torch.tensor([[0.,0.,1.],[1.,0.,0.]])
    ref = dict(origins=o.numpy().astype(float), directions=d.numpy().astype(float))
    assert native.checked_rays((o,d),ref,np.array([0,1])) == {'origin':0.,'direction':0.}
    with pytest.raises(SignatureError, match='validation camera rays differ'):
        native.checked_rays((o,d),ref,np.array([1,0]))
