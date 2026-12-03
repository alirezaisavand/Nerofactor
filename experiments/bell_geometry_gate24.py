"""Explicit directional-appearance derivative on the accepted image-only G lifecycle."""
import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__ == '__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()

from benchmarks import bell_geometry_gate24 as b
from experiments import bell_practical_gate22 as practical
from experiments import bell_geometry_gate11 as lifecycle
from experiments import bell_geometry_gate10_train_v1 as training


def initial_witness(network, optimizer, expected):
    state = dict(network.state_dict())
    full = training.state_sha(state)
    layout = {'color_network.moment_weight': (6,256), 'color_network.moment_bias': (6,)}
    params = dict(network.named_parameters())
    opt = [id(p) for group in optimizer.param_groups for p in group['params']]
    b.require(len(opt) == len(set(opt)) and set(opt) == {id(p) for p in params.values()},
              'Incomplete candidate optimizer inventory')
    for name, shape in layout.items():
        value = state.pop(name)
        b.require(tuple(value.shape) == shape and value.dtype.is_floating_point and
                  bool((value == 0).all()), 'Candidate head must start at zero')
    common = training.state_sha(state)
    b.require(common == expected, 'Gate 22 common initial tensor bytes differ')
    return dict(initial_state_sha256=common, initial_state_sha256_scope='all shared Gate 22 state tensors',
                full_initial_state_sha256=full, added_initial_tensors_zero=True,
                added_parameters=sum(params[n].numel() for n in layout),
                total_trainable_parameters=sum(p.numel() for p in params.values() if p.requires_grad))


@contextmanager
def selected_appearance():
    from network import field, renderer
    from scientific_variants.geometry_tensor_ide_v1 import appearance_class
    b.require(renderer.AppShadingNetwork is field.AppShadingNetwork, 'Unexpected G appearance binding')
    derivative = appearance_class(field.AppShadingNetwork)
    # Both the renderer constructor and the evaluation primitive-call observer see the derivative.
    with patch.object(renderer,'AppShadingNetwork',derivative), patch.object(field,'AppShadingNetwork',derivative):
        yield


def candidate_train(*args):
    with selected_appearance():
        return bound_train()(*args)


def head_norms(shader):
    import math
    result = {}
    for name in ('moment_weight', 'moment_bias'):
        p = getattr(shader, name)
        result[name] = dict(value=float(p.detach().norm().item()),
                            gradient=None if p.grad is None else float(p.grad.detach().norm().item()))
        b.require(all(x is None or math.isfinite(x) for x in result[name].values()), 'Nonfinite directional head')
    return result


def bound_train():
    from scientific_variants.geometry_tensor_ide_v1 import bind_method
    run = bind_method(training.run, [
        ('initial_state_sha256=state_sha(n.state_dict())', "**initial_witness(n,t.optimizer,f['O0']['initial_state_sha256'])"),
        ("report['training_witnesses'].append(row)",
         "row['appearance_head'] = head_norms(t.network.color_network)\n                report['training_witnesses'].append(row)")
    ], head_norms=head_norms, initial_witness=initial_witness, Acquisition=practical.ImagesOnly)
    return run


def candidate_evaluate(f, prior, source, out, report, torch, budget, progress):
    from scientific_variants.geometry_tensor_ide_v1 import bind_method
    # Replay the archived pixel panel on the exact intersection of admissible rays.
    visibility = bind_method(practical.visibility, [
        ("valid=np.flatnonzero(a['valid'])", "valid=np.intersect1d(np.flatnonzero(a['valid']), f['incident_pixel_ids'][c])"),
        ("ids=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]", "ids=valid")])
    with selected_appearance(), patch.object(practical,'visibility',visibility):
        practical.evaluate(f, prior, source, out, report, torch, budget, progress)
    from experiments.evaluate_bell_tensor_appearance_gate24 import render_true
    render_true(f, out, report, torch, budget, progress)


@contextmanager
def selected_objective(renderer, observer):
    with practical.image_objective(renderer, observer) as derivative:
        derivative.geometry_variant = b.VARIANT
        yield derivative


def bindings(stack, f):
    # Keep native lifecycle, Adam loop, checkpoint roundtrips and all original gates.
    for key, value in dict(PROTOCOL=b.PROTOCOL, VARIANT=b.VARIANT, freeze=b.plan, authorization=b.authorization).items():
        stack.enter_context(patch.object(lifecycle.g, key, value))
    stack.enter_context(patch.object(lifecycle, 'select', selected_objective))
    stack.enter_context(patch.object(lifecycle, 'training', SimpleNamespace(run=candidate_train)))
    stack.enter_context(patch.object(lifecycle, 'evaluation', SimpleNamespace(run=candidate_evaluate)))


def completed(root, f, args):
    r = lifecycle.completed_train(root/'train', f, args)
    b.require(r['initial_state_sha256_scope'] == 'all shared Gate 22 state tensors' and
              r['added_parameters'] == 1542 and r['added_initial_tensors_zero'] and
              len(r['full_initial_state_sha256']) == 64 and r['initial_state_sha256'] != r['full_initial_state_sha256'],
              'Incomplete initial state receipts')
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','train','evaluate','verify-train','verify'))
    parser.add_argument('--authorization',type=Path)
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    f = b.plan(args.freeze_sha256)
    out, old = Path(f['host_output']), Path(f['gate22_root'])
    native = args.phase in ('train','evaluate')
    auth = Path('/authorization.json') if native else args.authorization or out/'authorization.json'
    with ExitStack() as stack:
        bindings(stack, f)
        lifecycle.approval(auth, f, args)
        if args.phase == 'preflight':
            import os
            b.require(not os.path.lexists(out), 'Fresh Gate 24 output required')
            for name, identity in f['baseline_files'].items():
                b.check(old/name, identity)
            oracle = Path(f['acquisition'])/'geometry'
            for name, identity in f['eval_files'].items():
                b.check(oracle/name, identity)
            held = Path(f['gate23_held'])
            b.check(held/'receipt.json', f['historical_held_receipt'])
            for camera, files in f['historical_rgb'].items():
                b.check(held/f'camera-{camera}.npz', files['prediction'])
                b.check(held/f'camera-{camera}-support.npz', files['support'])
                b.check(Path(f['reference_root'])/f'camera-{camera}.npz', f['inventory'][camera]['reference'])
            for name, identity in f['jit_cache'].items():
                b.check(Path(f['jit_cache_root'])/name, identity)
            b.check(Path(f['outside_mask_path']), f['outside_mask'])
            training.g.read_staged(b.dataset(f), old/'training')
            for path in (out,f['image'],Path(f['acquisition'])/'geometry',old,f['jit_cache_root'],f['outside_mask_path']):
                print(path)
        elif native:
            lifecycle.native(b.dataset(f, native=True) if args.phase=='train' else f, args)
        else:
            result = completed(out, f, args)
            if args.phase == 'verify':
                from experiments.evaluate_bell_tensor_appearance_gate24 import verify
                verify(f, args, out, old, result)


if __name__ == '__main__':
    main()
