"""Run the bounded Sphere Stage-II factorial after separate exact approval."""
import argparse
from copy import deepcopy
from pathlib import Path
import resource
import sys
import time
from types import FunctionType
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import bell_practical_joint_gate23 as m
from experiments import sphere_stage2_identifiability as plan
from experiments import train_sphere_stage2_identifiability as training
from experiments import sphere_stage2_held as sphere
from experiments import sphere_stage2_hdr_quadrature as q
from experiments import train_sphere_stage2_transfer as inherited
from infrastructure.signatures import require

g = plan.g
INPUTS = Path('/inputs')


def frozen(path, digest):
    f = g.read(path)
    require(f['protocol'] == plan.PROTOCOL and g.digest(path) == digest
            and f['output'] == str(plan.OUTPUT) and f['limits'] == plan.LIMITS
            and f['quadrature']['native_authored'] == plan.NATIVE_AUTHORED, 'Wrong execution freeze')
    for name, identity in f['sources'].items():
        g.check(plan.ROOT/name, identity)
    return f


def context(args):
    return dict(protocol=plan.PROTOCOL, commit=args.commit, freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256)


def selected(root, f, c):
    return m.numeric(g.check(root/f'{c}.npz', f['panel']['files'][f'{c}.npz']))


def authored(view):
    field, valid = sphere.fixed(view, np.ones(len(view['pixel_indices']), bool))
    require(valid.all(), 'Undefined authored tangent in selected panel')
    return field


def probe_panel(root, f):
    all_views = []
    for c, ids in sorted(f['panel']['probes'].items(), key=lambda x:int(x[0])):
        view = selected(root, f, int(c))
        rows = np.searchsorted(view['pixel_indices'], ids)
        np.testing.assert_array_equal(view['pixel_indices'][rows], ids)
        v = plan.subset(view, rows)
        v['camera'] = np.full(len(rows), int(c))
        v['pixel_indices'] += int(c)*270**2
        all_views.append(v)
    return {k: np.concatenate([v[k] for v in all_views]) for k in all_views[0]}


def shader_model(torch, tracer):
    from network import field, renderer
    from scientific_variants.material_a_v1 import native_classes
    from scientific_variants.donut_tensor_shader_d8 import tensor_shader
    from scientific_variants.donut_tensor_initialization_d9 import weak_start_shader

    def trace(o, d):
        a,b,z = tracer.trace(o,d)
        return a,b,z.reshape(-1,1),z.reshape(-1)<10

    native, _ = native_classes(field.MCShadingNetwork, renderer.NeROMaterialRenderer,
                               'A_corrected_core_v1', field.linear_to_srgb)
    return weak_start_shader(tensor_shader(native, field.linear_to_srgb))(deepcopy(m.original.g16.SHADER), trace).cuda()


def authored_ambient_tensor(torch, normals, widths, axis):
    """Invert only the bounded per-point map for an authored-state witness."""
    from scientific_variants import donut_tensor_d8 as tensor_math
    from scientific_variants.donut_tensor_initialization_d9 import ambient_from_start, anchor_logits

    frame = tensor_math.frame(normals)
    target = tensor_math.chart_q(*widths.split(1, dim=1),axis,frame)
    widths_sq, rotation = torch.linalg.eigh(target)
    y = (widths_sq-tensor_math.MID)/tensor_math.SPAN
    mapped = y/torch.sqrt(1-y.square())
    u = frame.double()
    # A Gram-correct right inverse accounts for native FP32 frame rounding.
    dual = u@torch.linalg.inv(u.transpose(-1,-2)@u)
    residual = rotation@torch.diag_embed(mapped)@rotation.transpose(-1,-2)-anchor_logits(frame)
    H = dual@residual@dual.transpose(-1,-2)
    logits = torch.stack((H[:,0,0],H[:,1,1],H[:,2,2],H[:,0,1],H[:,0,2],H[:,1,2]),-1).to(normals.dtype)
    q = ambient_from_start(logits,frame)
    error = float((q-target).abs().max())
    require(error<=1e-6,'Authored covariance cannot be represented by the admitted pointwise Ambient map')
    return q, frame, error


def native_authored(torch, tracer, hdr, probe, param, charge, policy):
    from experiments.cat_diffuse_compatibility_gate18 import AZIMUTH_SEED, observe_draw
    from experiments.bell_neural_material_e16 import state_hash
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from infrastructure.sphere_replay import evaluation_scope

    require(AZIMUTH_SEED == policy['diffuse_azimuth_seed_start'], 'Diffuse azimuth seed base changed')
    torch.manual_seed(6033)
    torch.cuda.manual_seed_all(6033)
    shader = shader_model(torch, tracer)
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    p,n,o = (tensor(probe[k]) for k in ('position','normals','outgoing'))
    local, frame, tensor_error = authored_ambient_tensor(torch,n,tensor(param['widths_major_minor']),tensor(param['axis']))
    color, metallic = tensor(param['color']), tensor(param['metallic'])
    state = state_hash(shader)
    measurements = []
    seeds = []
    with evaluation_scope(shader,torch,np) as scope, native_tensor_default(torch), shader.environment(
            lambda p,d: sphere.hdr_lookup(torch,hdr,d,False), training.FIXED_CALLBACK):
        for j in range(policy['draws']):
            seed = policy['specular_seed_start']+j
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            charge('shader_calls', 1)
            charge('shadow_slots', 24*1536)
            measurements.append(observe_draw(shader,n,j,policy['randomized_diffuse_azimuth'],
                lambda: shader.shade_tensor(p,n,o,local,frame,color,metallic,seed,False),torch,0))
            seeds.append((seed, AZIMUTH_SEED+j))
    require(scope['RNG_and_modes_restored'] and state_hash(shader) == state, 'Authored probe altered the shader')
    return dict(pixels=probe['pixel_indices'], ambient_chart_maximum_absolute=np.array(tensor_error),
                seeds=np.asarray(seeds,dtype=np.int64),
                **{k: np.stack([x[k] for x in measurements]) for k in measurements[0]})


def author_gate_history(draws, baseline, policy):
    from benchmarks.neural_observation_e16 import POLICY, compatibility

    np.testing.assert_array_equal(draws['pixels'],baseline['pixels'])
    require(float(draws['ambient_chart_maximum_absolute'])<=1e-6,'Ambient authored encoding mismatch')
    count = policy['draws']
    components = draws['components']
    require(components.shape == (count,len(baseline['pixels']),3,3), 'Incomplete native authored capture')
    expected_seeds = np.arange(count)[:,None]+[policy['specular_seed_start'],policy['diffuse_azimuth_seed_start']]
    np.testing.assert_array_equal(draws['seeds'],expected_seeds)
    coarse, fine = baseline['components'][:,:,0]
    grid = abs(fine-coarse)
    history = {}
    for n in policy['cumulative_draws']:
        # Bind only the sample-count guard. Historical users retain the original policy.
        evaluate = FunctionType(compatibility.__code__,
                                dict(compatibility.__globals__,POLICY=dict(POLICY,compatibility_repeats=n)))
        history[str(n)] = {name:evaluate(components[:n,:,i],fine[:,i],grid[:,i],
                                        policy['absolute'],policy['relative'])
                           for i,name in enumerate(plan.COMPONENTS)}
    return history


def sensitivity(baseline, measurements):
    """Scale columns by the frozen perturbation, without a likelihood claim."""
    def response(state):
        return state['components'][1,:,0]
    columns, errors, output = [], [], {}
    for name in plan.PERTURBATIONS:
        plus = measurements[name+'-plus']
        minus = baseline if name == 'green' else measurements[name+'-minus']
        def half_difference(values_plus, values_minus):
            return (values_plus-values_minus)/(1 if name == 'green' else 2)
        delta = half_difference(response(plus), response(minus))
        rep = half_difference(plus['fine_replicates'][:,:,0],minus['fine_replicates'][:,:,0])
        coarse = half_difference(plus['components'][0,:,0], minus['components'][0,:,0])
        gap = np.maximum(abs(delta-coarse),abs(rep[0]-rep[1])/2)
        amplitude = np.linalg.norm(delta,axis=(0,2))
        noise = np.linalg.norm(gap,axis=(0,2))
        output[name] = dict(component_l2=amplitude.tolist(), numerical_proxy_l2=noise.tolist(),
                            rgb_resolved=bool(amplitude[2] > 3*noise[2] and amplitude[2] > 1e-8))
        columns.append(delta[:,2].ravel())
        errors.append(gap[:,2].ravel())
    matrix = np.stack(columns,axis=1)
    normalized = matrix/np.maximum(np.linalg.norm(matrix,axis=0),1e-15)
    bound = float(np.linalg.norm(np.stack(errors,axis=1),ord='fro'))
    singular = np.linalg.svd(matrix,compute_uv=False)
    return dict(parameters=output, singular_values=singular.tolist(), numerical_proxy_frobenius=bound,
                normalized_singular_values=np.linalg.svd(normalized,compute_uv=False).tolist(),
                proxy_resolved_directions=int((singular > 3*bound).sum()),
                passed=all(x['rgb_resolved'] for x in output.values()))


def native_render(f, args, phase):
    import torch
    from benchmarks.generate_bell_e11 import run_with_cleanup
    from experiments.bell_illumination_reference_gate15 import validate_runtime
    from infrastructure.stage_sources import activate, PINS
    from infrastructure.verified_ray_backend import load

    root = Path('/outputs')
    dirs = ('panel','hdr') if phase == 'reference' else ('panel','hdr','archive','endpoints')
    validate_runtime((args.authorization, *(INPUTS/k for k in dirs)))
    require(not (root/'receipt.json').exists(), 'Consumed native render output')
    start = time.monotonic()
    counters = dict(directions=0, light_direction_slots=0, shader_calls=0, shadow_slots=0, predictors=0)
    files, runs, validations = {}, {}, {}
    report = dict(context(args), phase=phase, status='failed', outputs=files, runs=runs,
                  counters=counters, validation=validations, updates=0, checkpoint_reads=0)
    pre = phase == 'reference'
    seconds = f['resources']['reference_seconds' if pre else 'held_seconds']
    cap = f['limits']
    caps = dict(directions=cap['pretraining_directions' if pre else 'held_directions'],
                light_direction_slots=cap['pretraining_light_slots' if pre else 'held_light_slots'],
                shader_calls=cap['native_compatibility_calls'] if pre else 0,
                shadow_slots=cap['native_compatibility_shadow_slots'] if pre else 0,
                predictors=0 if pre else f['held_points']*len(plan.ARMS))
    output_bytes = 0

    def charge(key,n):
        counters[key] += n
        require(counters[key] <= caps[key] and time.monotonic()-start < seconds-60, 'Frozen render cap: '+key)

    def record(name, arrays):
        nonlocal output_bytes
        path = root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        files[name] = g.item(path)
        output_bytes += files[name]['bytes']
        require(output_bytes <= f['resources']['phase_output_GiB']*1024**3, 'Frozen output cap')

    def work():
        from experiments.bell_neural_material_e16 import state_hash
        from experiments.bell_joint_held_gate20 import validate_reloaded_map
        from network import field as native_field
        from raytracing import RayTracer

        hdr = torch.from_numpy(np.load(g.check(INPUTS/'hdr', f['panel']['archive']['hdr']['identity']),
                                        allow_pickle=False)).cuda()
        geometry = m.numeric(g.check(INPUTS/'panel/geometry.npz',f['panel']['files']['geometry.npz']))
        tracer = RayTracer(geometry['vertices'].astype('f4'),geometry['faces'].astype('i4'))
        env, tape = q.EnvironmentProposal(torch,hdr), q.tapes(torch,hdr.device)

        def run(name, view, field, learned, roles):
            captures = []

            def capture(z):
                path = f'ledgers/{name}/{len(captures):04}.npz'
                record(path,z)
                captures.append(path)

            def fetch(rows,lo,hi,rep):
                return q.suffix(torch,view,field,rows,lo,hi,rep,env,hdr,tape,tracer,learned,roles,charge)

            state, gates = q.adaptive(view['pixel_indices'], fetch, capture)
            record(f'states/{name}.npz', state)
            runs[name] = dict(roles=list(roles), captures=captures, gates=gates)
            return state

        if pre:
            probe = probe_panel(INPUTS/'panel',f)
            truth = authored(probe)
            baseline = run('authored',probe,truth,None,('original',))
            row = np.array([int((probe['normals']*probe['outgoing']).sum(1).argmin())])
            vv, ff = plan.subset(probe,row), plan.subset(truth,row)
            prior = None
            checks = []
            for height in held_heights(f):
                grid = q.aligned_grid(torch,vv,ff,tracer,hdr,None,('original',),height,charge)
                record(f'aligned-{height}.npz',dict(pixels=vv['pixel_indices'],components=grid))
                if prior is not None:
                    checks = aligned_tests(grid,prior,baseline['components'][1,row])
                    if all(x['passed'] for x in checks):
                        break
                prior = grid
            validations['aligned'] = dict(row=int(row[0]),height=height,gates=checks)
            require(checks and all(x['passed'] for x in checks), 'Independent aligned authored witness failed')
            policy = f['quadrature']['native_authored']
            draws = native_authored(torch,tracer,hdr,probe,truth,charge,policy)
            record('native-authored.npz',draws)
            cumulative = author_gate_history(draws,baseline,policy)
            validations['native_cumulative'] = cumulative
            gates = cumulative[str(policy['draws'])]
            validations['native'] = gates
            require(gates['RGB']['passed'] and gates['RGB']['precision_adequate'],plan.NATIVE_AUTHORED_ERROR)
            results = {}
            for name in plan.PERTURBATIONS:
                signs = (1,) if name == 'green' else (-1,1)
                for sign in signs:
                    key = name+('-plus' if sign == 1 else '-minus')
                    fixed = plan.perturb(truth,probe['normals'],name,sign)
                    results[key] = run(key,probe,fixed,None,('original',))
            validations['sensitivity'] = sensitivity(baseline,results)
            require(validations['sensitivity']['passed'], 'Unresolved material response on fitting witnesses')
            for c in plan.TRAINING_CAMERAS:
                view = selected(INPUTS/'panel',f,c)
                run(f'fit-{c}',view,authored(view),None,('original',))
            return
        for arm, (_, light) in plan.ARMS.items():
            endpoint = INPUTS/'endpoints'/arm
            admission = g.read(endpoint/'admitted.json')
            require(all(admission.get(k) == v for k,v in context(args).items()) and admission['arm'] == arm,
                    'Foreign endpoint admission')
            receipt = g.read(g.check(endpoint/'recovery.json',admission['receipt']))
            name = 'step-10000/material-state.npz'
            state = m.numeric(g.check(endpoint/name,receipt['outputs'][name]))
            shader = shader_model(torch,tracer)
            shader.select_tensor_representation('D9-T')
            shader.cuda()
            shader.load_state_dict({k: torch.from_numpy(v) for k,v in state.items()},strict=True)
            shader.eval().requires_grad_(False)
            require(state_hash(shader) == receipt['endpoint_numeric_state_sha256'], 'Numeric endpoint reload changed')
            model = None
            if light == 'learned':
                def model(d):
                    return native_field.MCShadingNetwork.predict_outer_lights(shader,None,d.to(torch.float32))
                validations[arm] = validate_reloaded_map(endpoint,receipt,model,torch)
            roles = plan.ROLES if model is not None else plan.ROLES[1:]
            for c in plan.pair.HELD:
                key = f'N-A/held/view-{c}.npz'
                view = m.numeric(g.check(INPUTS/'archive'/key,f['panel']['archive']['held_files'][key]))
                field = sphere.predicted_field(shader,view,torch,lambda k,n:charge('predictors',n))
                record(f'material/{arm}-{c}.npz', dict(pixel_indices=view['pixel_indices'],**field))
                run(f'{arm}-{c}',view,field,model,roles)
            require(state_hash(shader) == receipt['endpoint_numeric_state_sha256'], 'Held evaluator altered state')
            del shader

    def no_deserialization(*a, **kw):
        raise RuntimeError('Checkpoint deserialization is outside independent evaluation')

    try:
        require(torch.__version__ == '1.8.1+cu111' and torch.cuda.device_count() == 1
                and 'A100' in torch.cuda.get_device_name(0), 'Unexpected GPU runtime')
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(f['resources']['allocator_fraction'])
        require(load('predicate_fp64', f['image']) == f['backend'], 'Wrong native BVH backend')
        activate('material', PINS['material'])
        with torch.no_grad(), patch.object(torch,'load',no_deserialization):
            run_with_cleanup(work,torch)
        report['status'] = 'complete'
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report.update(seconds=time.monotonic()-start,peak_RSS=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        g.write(root/'receipt.json',report)


def held_heights(f):
    return f['quadrature']['aligned_heights']


def aligned_tests(fine, coarse, mixture):
    return [q.convergence(fine[:,0,i], x[:,0,i]) for x in (coarse,mixture) for i in range(3)]


def training_plan(f,args,arm,data,public_path):
    admission = g.read(data/'admission.json')
    expected = dict(context(args), source=plan.ARMS[arm][0])
    require(all(admission.get(k)==v for k,v in expected.items()), 'Foreign prepared fitting dataset')
    public = g.read(g.check(public_path/'public-admission.json',g.read(public_path/'public-identity.json')))
    require(all(public.get(k)==v for k,v in context(args).items())
            and admission['reference_receipt'] == public['reference_receipt'], 'Detached pretraining gate')
    p = f['panel']
    return dict(f, receiving_arm=arm, arms={m.ARM:dict(geometry=arm)}, public_admission=public,
                dataset_sha256=g.digest(data/'admission.json'), data_files=dict(admission['files'],
                    **{'admission.json':g.item(data/'admission.json')}),
                reference_freeze_sha256=args.freeze_sha256, HDR_identity=p['archive']['hdr']['identity'],
                fitting_observations=p['fitting_observations'], index_sha256=p['index_sha256'],
                counts={str(c):plan.PANEL_PER_CAMERA for c in plan.TRAINING_CAMERAS},
                splits=dict(train=list(map(str,plan.pair.FIT))), support=f['support'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','reuse-reference','replay','verify-replay',
                                         'train','held','verify-train','report'))
    parser.add_argument('--arm',choices=plan.ARMS)
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--authorization',type=Path)
    args = parser.parse_args()
    args.freeze = plan.ROOT/plan.FREEZE
    f = frozen(args.freeze,args.freeze_sha256)
    root = Path(f['output'])
    native = args.phase in ('replay','train','held')
    args.authorization = Path('/authorization.json') if native else (args.authorization or root/'authorization.json')
    require(g.digest(args.authorization)==args.authorization_sha256
            and g.read(args.authorization)==plan.authorization(f,args.commit,args.freeze_sha256),
            'Exact separate authorization required')
    if args.phase == 'preflight':
        from experiments.sphere_stage2_identifiability_replay import source_binding

        require(not root.exists(), 'Consumed output identity')
        plan.verify_inputs(f)
        require(f['v2_reference']==source_binding(), 'V2 reference or replay source changed')
        print(root)
        return
    if args.phase == 'reuse-reference':
        from experiments.sphere_stage2_identifiability_replay import reuse_reference

        reuse_reference(f,args,root)
    elif args.phase == 'verify-replay':
        from experiments.sphere_stage2_identifiability_replay import verify_replay

        verify_replay(f,args,root)
    elif args.phase in ('replay','train'):
        p = dict(data=INPUTS/'data',compatibility=INPUTS/'compatibility')
        bound = training_plan(f,args,args.arm,p['data'],p['compatibility'])
        replay = args.phase == 'replay'
        if replay:
            work = f['replay_work']
            limits = dict(bound['recipe']['limits'],**work)
            limits['inner_seconds'] = f['resources']['replay_seconds']-60
            limits['output_bytes'] = f['replay_output_bytes']
            bound['recipe'] = dict(bound['recipe'],work=work,limits=limits)
            bound['resources'] = dict(bound['resources'],output_bytes_per_arm=f['replay_output_bytes'])
        training.execute(bound,args,p,frozen,replay=replay)
    elif native:
        native_render(f,args,args.phase)
    else:
        from experiments import analyze_sphere_stage2_identifiability as file_only
        file_only.dispatch(f,args,root)


if __name__ == '__main__':
    main()
