"""Use the accepted Ambient optimization loop with a bound HDR dispatch."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks import bell_practical_joint_gate23 as m
from experiments import sphere_stage2_identifiability as plan
from experiments import sphere_stage2_held as sphere
from experiments import train_sphere_stage2_transfer as parent
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require

FIXED_CALLBACK = 'sphere-hdr-only-fixed-v1'
FIXED_DESCRIPTION = 'frozen original Sphere HDR with zero indirect'


def trainer_source(fixed):
    code = parent.boundary_test()
    if not fixed:
        return code
    return replace(code, (
        (" or (lighting_arm!='D1' and name.startswith('outer_light.'))", ""),
        (" if known_l2 else shader\n        optimizer=", "\n        optimizer="),
        ("require(lighting_arm=='D1' or any(name.startswith('outer_light.') and p.grad is not None",
         "require(acquisition.fixed or any(name.startswith('outer_light.') and p.grad is not None"),
        ("'known rotated L2' if lighting_arm=='D1'", "acquisition.light_description if acquisition.fixed"),
    ))


def boundary_test():
    source = trainer_source(True)
    # Only the dispatch-specific disconnected-parameter assertion differs
    # inside the optimizer. Compare the rest structurally, including all losses.
    normalized = source.replace("require(acquisition.fixed or any(name.startswith('outer_light.')",
                                "require(lighting_arm=='D1' or any(name.startswith('outer_light.')")
    assert parent.optimizer_ast(normalized) == parent.optimizer_ast(parent.boundary_test())
    return {light: sha256(compile_source(light == 'fixed').encode()).hexdigest()
            for light in ('fixed', 'learned')}


def compile_source(fixed):
    source = trainer_source(fixed)
    compile(source, 'sphere-stage2-identifiability-trainer', 'exec')
    return source


class Acquisition(parent.Acquisition):
    ADMISSION = 'Sphere-authenticated-Oracle-shared-panel'

    def runtime(self, args):
        from experiments.bell_illumination_reference_gate15 import validate_runtime

        f, p = self.f, self.p
        require(set(p) == {'data', 'compatibility'} and not args.output.exists(), 'Fresh isolated fitter required')
        validate_runtime((args.authorization, *p.values()))
        m.verify_files(p['data'], f['data_files'])
        require({x.name for x in p['compatibility'].iterdir()} == {'public-admission.json','public-identity.json'},
                'Unexpected fitter access to numeric compatibility capture')
        self.anchors = {}
        recipe = dict(f['recipe'], protocol=f['protocol'], geometry=self.kind,
                      initial_sha256=args.initial_sha256, benchmark_generation_sha256=args.benchmark_sha256)
        auth = dict(researcher_admitted_dataset=True, benchmark_generation_sha256=args.benchmark_sha256,
                    geometry_admission_sha256=f['data_files']['geometry.npz']['sha256'])
        return dict(f, arm_training=recipe, tensor_training=dict(recipe, arms=['D9-T','D9-C'],
                    initialization_policy=f['initialization'], surface_q_enabled=False)), auth

    def geometry(self, f, path):
        require(path == self.p['data'], 'Detached Oracle fitting root')
        record = f['data_files']['geometry.npz']
        z = m.numeric(m.check(path/'geometry.npz', record))
        require(set(z) == {'vertices', 'faces'}, 'Geometry archive contains unexpected labels')
        return dict(vertices_native=z['vertices'], triangles=z['faces']), None, dict(mesh=record)

    def compatibility_admitted(self, data, tensor, report):
        # The randomized native compatibility used four fitting cameras
        # outside this worker. The inherited pair-admission uses 24 validation
        # positions, with no reference labels or compatibility arrays mounted.
        path = self.p['compatibility']
        public = m.read(m.check(path/'public-admission.json', m.read(path/'public-identity.json')))
        require(public == self.f['public_admission'] and public['gate']['passed']
                and public['gate']['precision_adequate'], 'Reference validation did not admit the panel')
        report['native_reference_gate'] = public['gate']
        self.storage.json(self.args.output/'isolated-compatibility.json', public)
        view = data[parent.VALIDATION]
        return tuple(tensor(view[k][:24]) for k in ('position','normals','outgoing'))

    def check_learned_dispatch(self, shader):
        if not self.fixed:
            return super().check_learned_dispatch(shader)
        require(shader._environment is not None and shader._environment[1] == FIXED_CALLBACK
                and shader.cfg['indirect_mode'] == 'zero_bounce_v1'
                and shader.cfg['outer_light_version'] == 'direction'
                and shader.cfg['known_environment'] == m.original.g16.SHADER['known_environment'],
                'Fixed HDR dispatch differs')

    def save_light_witness(self, step, destination, shader, optimizer, state_hash, report):
        if not self.fixed:
            return super().save_light_witness(step, destination, shader, optimizer, state_hash, report)
        from experiments.bell_joint_held_gate20 import numeric_state_hash

        self.check_learned_dispatch(shader)
        groups = {id(p) for group in optimizer.param_groups for p in group['params']}
        parameters = list(shader.outer_light.parameters()) + list(shader.inner_light.parameters())
        require(all(not p.requires_grad and p not in optimizer.state and id(p) not in groups
                    for p in parameters), 'Fixed-light parameters entered optimization')
        identity = dict(outer_sha256=state_hash(shader.outer_light), inner_sha256=state_hash(shader.inner_light))
        witnesses = report.setdefault('fixed_light_witnesses', [])
        require(not witnesses or all(witnesses[0][k] == v for k,v in identity.items()), 'Fixed light state changed')
        witnesses.append(dict(identity, step=step, outer_adam_updates=0, inner_adam_states=0))
        report['receiving_arm'] = self.f['receiving_arm']
        if step == 10000:
            values = {k: v.detach().cpu().numpy() for k,v in shader.state_dict().items()}
            require(numeric_state_hash(values) == state_hash(shader), 'Detached numeric weights')
            self.save_npz(destination/'material-state.npz', **values)
            report['endpoint_numeric_state_sha256'] = state_hash(shader)


def execute(f, args, p, freeze_check):
    from unittest.mock import patch
    from benchmarks import bell_reference_e11
    from experiments.bell_illumination_reference_gate15 import validate_runtime

    args.output = Path('/outputs')/m.ARM
    args.phase = m.ARM
    args.image_id = f['image']
    args.initial = p['data']/'initial/base.json'
    args.arm_initial = p['data']/'initial/ambient.json'
    args.oracle = args.benchmark = p['data']
    args.admission = args.verification = p['data']/'admission.json'
    args.initial_sha256 = f['data_files']['initial/base.json']['sha256']
    args.benchmark_sha256 = f['dataset_sha256']
    light = plan.ARMS[f['receiving_arm']][1]
    source = compile_source(light == 'fixed')
    require(sha256(source.encode()).hexdigest() == f['trainer_sha256'][light], 'Generated trainer changed')
    ns = dict(__name__='sphere_stage2_identifiability_native',
              __file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(source, 'sphere-stage2-identifiability-native', 'exec'), ns)
    ns.update(SHADER=m.original.g16.SHADER, POLICY=m.original.g13.POLICY, SIZE=parent.SIZE)
    acquisition = Acquisition(f, p, args, freeze_check)
    acquisition.fixed = light == 'fixed'
    if acquisition.fixed:
        import torch
        path = Path('/inputs/hdr')
        validate_runtime((path,))
        hdr = torch.from_numpy(np.load(m.check(path, f['HDR_identity']), allow_pickle=False)).cuda()

        def lighting(shader, original_shader, arm, calibrated=None):
            acquisition.check_construction_lights(shader)
            require(calibrated is None, 'Foreign light calibration')
            return shader.environment(lambda p,d: sphere.hdr_lookup(torch, hdr, d, False), FIXED_CALLBACK)

        acquisition.light_description = FIXED_DESCRIPTION
        acquisition.active_shader = dict(acquisition.active_shader, illumination_mode=FIXED_CALLBACK)
        ns['shader_lighting'] = lighting
    else:
        require(not Path('/inputs/hdr').exists(), 'True HDR leaked into a learned-light worker')

    def foreign_light(*a, **k):
        raise ValueError('Bell analytic illumination is outside Sphere Stage-II')

    with patch.object(bell_reference_e11, 'environment', foreign_light):
        ns['train'](args, acquisition=acquisition)
