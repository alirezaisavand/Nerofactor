"""Use the accepted Ambient optimization loop with a bound HDR dispatch."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks import bell_practical_joint_gate23 as m
from experiments import sphere_stage2_identifiability as plan
from experiments import sphere_stage2_held as sphere
from experiments import train_sphere_stage2_transfer as parent
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import SignatureError, require
from scientific_variants.sphere_fixed_hdr_v3 import lookup as stable_hdr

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
    return {light: sha256(compile_source(light != 'learned', replay=light == 'replay').encode()).hexdigest()
            for light in ('fixed', 'learned', 'replay')}


def compile_source(fixed, replay=False):
    source = trainer_source(fixed)
    if replay:
        require(fixed, 'Only the original fixed B-K history is replayed')
        source = replace(source, (
            ('for step in range(10000):',f'for step in range({plan.FAIL_STEP+1}):'),
            ("                        optimizer.step();report['optimizer_returns']+=1",
             f"                        require(step < {plan.FAIL_STEP},'Original B-K gradient failure did not reproduce')\n"
             "                        optimizer.step();report['optimizer_returns']+=1"),
        ))
    compile(source, 'sphere-stage2-identifiability-trainer', 'exec')
    return source


class Acquisition(parent.Acquisition):
    ADMISSION = 'Sphere-authenticated-Oracle-shared-panel'
    watch_hdr = False
    capture_hdr = False
    observed_hdr = False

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

    @contextmanager
    def sampling_step(self, step, torch):
        if self.watch_hdr and step == plan.FAIL_STEP+1:
            require(self.observed_hdr, 'Corrected B-K backward witness was not recorded')
        with super().sampling_step(step,torch):
            self.capture_hdr = self.watch_hdr and step == plan.FAIL_STEP
            try:
                yield
            finally:
                self.capture_hdr = False

    def observe_hdr(self, torch, directions, rgb):
        """Observe the lookup's VJP without replacing any gradients."""
        require(directions.requires_grad and rgb.requires_grad, 'HDR direction gradient disconnected')
        path = self.args.output/'hdr-gradient-witness.npz'
        require(not path.exists(), 'Unexpected second authored-light backward probe')
        output_grad = None

        def from_rgb(grad):
            nonlocal output_grad
            output_grad = grad

        def into_direction(grad):
            require(output_grad is not None and not path.exists(), 'Unpaired HDR backward witness')
            bad = ~torch.isfinite(grad).all(-1)
            upstream_ok = torch.isfinite(output_grad).all(-1)
            ratio = directions[:,2]/torch.linalg.norm(directions,dim=-1)
            rounded = ratio.abs() >= 1.
            count = int(bad.sum())
            if count:
                rows = torch.nonzero(bad,as_tuple=False).reshape(-1)[:64]
            else:
                rows = directions[:,:2].square().sum(-1).topk(min(64,len(directions)),largest=False).indices
            def array(x):
                return x.detach().cpu().numpy()
            def finite_payload(x):
                return array(torch.where(torch.isfinite(x),x,torch.zeros_like(x)))
            self.save_npz(path, rows=array(rows), directions=array(directions[rows]), rgb=array(rgb[rows]),
                output_adjoints=finite_payload(output_grad[rows]), input_adjoints=finite_payload(grad[rows]),
                output_adjoint_finite=array(torch.isfinite(output_grad[rows])),
                input_adjoint_finite=array(torch.isfinite(grad[rows])), ratio=array(ratio[rows]),
                counts=np.array([len(directions),count,int((~upstream_ok).sum()),
                                 int((bad&upstream_ok&rounded).sum())],dtype=np.int64),
                step=np.array(plan.FAIL_STEP,dtype=np.int64))
            self.observed_hdr = count == 0 and bool(upstream_ok.all())

        rgb.register_hook(from_rgb)
        directions.register_hook(into_direction)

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


def execute(f, args, p, freeze_check, *, replay=False):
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
    require(not replay or f['receiving_arm']=='B-K', 'Foreign replay arm')
    source = compile_source(light == 'fixed',replay=replay)
    require(sha256(source.encode()).hexdigest() == f['trainer_sha256']['replay' if replay else light],
            'Generated trainer changed')
    ns = dict(__name__='sphere_stage2_identifiability_native',
              __file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(source, 'sphere-stage2-identifiability-native', 'exec'), ns)
    ns.update(SHADER=m.original.g16.SHADER, POLICY=m.original.g13.POLICY, SIZE=parent.SIZE)
    acquisition = Acquisition(f, p, args, freeze_check)
    acquisition.fixed = light == 'fixed'
    acquisition.watch_hdr = f['receiving_arm'] == 'B-K'
    if acquisition.fixed:
        import torch
        path = Path('/inputs/hdr')
        validate_runtime((path,))
        hdr = torch.from_numpy(np.load(m.check(path, f['HDR_identity']), allow_pickle=False)).cuda()

        def fixed_lookup(p,d):
            rgb = sphere.hdr_lookup(torch,hdr,d,False) if replay else stable_hdr(torch,hdr,d)
            if acquisition.capture_hdr:
                acquisition.observe_hdr(torch,d,rgb)
            return rgb

        def lighting(shader, original_shader, arm, calibrated=None):
            acquisition.check_construction_lights(shader)
            require(calibrated is None, 'Foreign light calibration')
            return shader.environment(fixed_lookup, FIXED_CALLBACK)

        acquisition.light_description = FIXED_DESCRIPTION
        acquisition.active_shader = dict(acquisition.active_shader, illumination_mode=FIXED_CALLBACK)
        ns['shader_lighting'] = lighting
    else:
        require(not Path('/inputs/hdr').exists(), 'True HDR leaked into a learned-light worker')

    def foreign_light(*a, **k):
        raise ValueError('Bell analytic illumination is outside Sphere Stage-II')

    with patch.object(bell_reference_e11, 'environment', foreign_light):
        try:
            ns['train'](args, acquisition=acquisition)
        except SignatureError as exc:
            if not replay or str(exc) != plan.REPLAY_ERROR:
                raise
        else:
            require(not replay, 'Original B-K failure did not reproduce')
