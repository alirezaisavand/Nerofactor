"""Isolate Bear stability strength and optimized curvature on the Gate 34 lifecycle."""
from contextlib import contextmanager
import inspect
import json
import textwrap
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import bear_screen_gate34_train as screen
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require

ARMS = {'strong': dict(stability=10, curvature=.001), 'zero': dict(stability=3, curvature=0.)}
legacy = screen.full.legacy
prefix = screen.full.prefix
LATE = (14999, 49999, 149999)
CURVATURE_STEPS = (*prefix.PROBES, *LATE)
NEAR_SDF = .01
SLOTS = 512 * 160
CONTROL_KEYS = ('initial_state_sha256', 'fixed_ray_panel_sha256', 'training_prefix_sha256',
                'shared_sdf_parameter_names', 'effective_trainer', 'effective_renderer',
                'effective_shader', 'scheduler', 'optimizer_defaults', 'FG_texture',
                'loader_transport', 'runtime', 'ray_pool_size', 'gradient_hook_counts', 'mask_policy')


def geometry_train():
    return replace(screen.geometry_train(), (
        ("        if name=='before_optimizer' and vals['step']<1000:",
         "        if name=='before_backward' and vals['step'] in LATE:\n"
         "            monitor.late(t,vals)\n"
         "        if name=='before_optimizer' and vals['step']<1000:"),
    ))


def native_binding():
    return replace(screen.native_binding(), (
        ("    cfg=dict(cfg,SDF_loss_weight=3,total_step=STOP)", """    factors=ARMS[arm]
    cfg=dict(cfg,SDF_loss_weight=factors['stability'],total_step=STOP)"""),
        ("    observer=LegacyObserver if arm=='original' else continuous.Observer\n"
         "    monitor=observer(out,report,torch,cfg,plan['initial_state_sha256'],3,charge)",
         "    monitor=Observer(out,report,torch,cfg,plan,charge)"),
        ("        if arm=='continuous':\n            stack.enter_context(selected(loss))",
         "        if factors['curvature']==0.:\n"
         "            stack.enter_context(patch.object(loss.CurvLoss,'get_curvature_weight',zero_curvature))"),
        ("        stack.enter_context(state.observe_transport(torch,derivative))",
         "        stack.enter_context(state.observe_transport(torch,derivative))\n"
         "        stack.enter_context(monitor.observe_forward(renderer.NeROShapeRenderer,derivative))"),
        ("state=state,HORIZON=HORIZON,ANCHOR=ANCHOR,", "state=state,HORIZON=HORIZON,ANCHOR=ANCHOR,LATE=LATE,"),
        ("        report.update(study_arm=arm,initial_mask=.1,stability=3,\n"
         "                      inner_normalization='continuous_1.001' if arm=='continuous' else 'original')",
         """        report.update(study_arm=arm,initial_mask=.1,stability=factors['stability'],
                      optimized_curvature=factors['curvature'],inner_normalization='original')"""),
    ))


def zero_curvature(self, step):
    return 0.


def settings_matches(actual, reference, arm):
    """Allow only the programmed stability coefficient in the recorded configurations."""
    result = {}
    for key in CONTROL_KEYS:
        expected = reference[key]
        if key in ('effective_trainer', 'effective_renderer'):
            require(expected.get('SDF_loss_weight') == 3, 'Detached common-control stability')
            expected = dict(expected, SDF_loss_weight=ARMS[arm]['stability'])
        result[key] = json.loads(json.dumps(actual[key])) == expected
    return result


def control_receipt(path, reference):
    row = read(check(path, reference['receipt']))
    require(row['status'] == 'complete' and row['cleanup_verified'] and row['adam_returns'] == screen.STOP
            and row['study_arm'] == 'original' and row['stability'] == 3
            and row['inner_normalization'] == 'original' and row['initial_mask'] == .1
            and row['prefix_gate']['passed'] and row['prefix_gate']['network_bytes_match_archive']
            and all(row[k] == v for k, v in reference['identity'].items()), 'Detached Gate 35 common control')
    return row


def instrument_curvature(method):
    # Bind the original native body, inserting only a read-only diagnostic callback.
    source = replace(inspect.getsource(method), (
        ("        return  curvature", "        if observe.enabled:\n"
         "            observe.capture(points, points_shifted, dot)\n"
         "        return  curvature"),
    ))
    return textwrap.dedent(source)


def distribution(values):
    return dict(count=int(values.size),
                p0_p50_p95_p99_max=np.quantile(values, [0,.5,.95,.99,1]).tolist() if values.size else [])


def curvature_stats(displacement, dot, sdf):
    dot, sdf = dot.reshape(-1), sdf.reshape(-1)
    require(displacement.shape == dot.shape == sdf.shape and len(dot) <= SLOTS
            and all(np.isfinite(t).all() for t in (displacement,dot,sdf)), 'Invalid captured curvature samples')
    # Match native dtype when representing the scalar clamp endpoints.
    lo, hi = np.asarray([-1.+1e-6,1.-1e-6], dtype=dot.dtype)
    active = (lo <= dot) & (dot <= hi)  # Torch clamp passes gradients at both endpoints.
    near = abs(sdf) <= NEAR_SDF
    return dict(samples=len(dot), cross_axis=None if not len(dot) else (0 if len(dot)==3 else 1),
                tangent_displacement=distribution(displacement), raw_dot=distribution(dot),
                abs_SDF=distribution(abs(sdf)), high_saturation=int((dot>hi).sum()),
                low_saturation=int((dot<lo).sum()), at_clamp=int(((dot==hi)|(dot==lo)).sum()),
                locally_gradient_eligible=int(active.sum()), near=int(near.sum()),
                near_eligible=int((near&active).sum()), off=int((~near).sum()),
                off_eligible=int((~near&active).sum()))


def _early_before():
    source = inspect.getsource(legacy.Observer.before)
    return replace(source, (
        ("        norms=[terms[n]['weighted_gradient_norm'] for n in TERM_ORDER]",
         """        active_terms=tuple(n for n in TERM_ORDER if n!='curvature' or weights[n]!=0.)
        row['objective_gradient_terms']=list(active_terms)
        row['aggregate_weighted_gradients']={
            'mask':finite(np.linalg.norm(components['foreground']+components['background'])),
            'stability':finite(np.linalg.norm(components['inner']+components['outer']))}
        norms=[terms[n]['weighted_gradient_norm'] for n in active_terms]"""),
        ("[components[n] for n in TERM_ORDER]", "[components[n] for n in active_terms]"),
        ("        norms=[terms[n]['weighted_gradient_norm'] for n in active_terms]",
         """        curve=components['curvature']
        if weights['curvature']==0.:
            curve,count=self.raw_gradient(outputs['loss_curv'])
            require(np.isfinite(curve).all(),'Nonfinite excluded curvature derivative')
            self.charge('excluded_reverse_sweeps',count)
            self.report['raw_curvature_reverse_sweeps']+=count
            terms['curvature']['gradient_norm']=float(np.linalg.norm(curve))
            terms['curvature']['excluded_raw_reverse_sweeps']=count
        row['curvature_directions']={n:v2.cosine(curve,components[n]) for n in ('rgb','eikonal')} if valid else {}
        norms=[terms[n]['weighted_gradient_norm'] for n in active_terms]"""),
    ))


# Keep native-weighted gradient accounting and record the unoptimized raw gradient separately.
_early_ns = dict(legacy.Observer.before.__globals__, PAIRED_PROBE=None)
exec(compile(textwrap.dedent(_early_before()),'gate35-early-gradient-observer','exec'),_early_ns)
class EarlyObserver(screen.full.LegacyObserver):
    before = _early_ns['before']


class Observer(EarlyObserver):
    enabled = False

    def __init__(self, out, report, torch, cfg, plan, charge):
        self.arm = plan['study_arm']
        self.reference = plan['prefix_reference']
        self.factors = ARMS[self.arm]
        super().__init__(out,report,torch,cfg,plan['initial_state_sha256'],self.factors['stability'],charge)

    def initialize(self, trainer):
        super().initialize(trainer)
        r = self.report
        control = control_receipt(Path('/inputs/prefix/receipt.json'), self.reference)
        matched = settings_matches(r, control, self.arm)
        require(all(matched.values()), 'Changed Gate 35 settings: '+str([k for k,v in matched.items() if not v]))
        for step in (0, 1000, 20000, 50000, screen.STOP-1):
            require(self.weights['curvature'](step) == self.factors['curvature'], 'Unexpected native curvature weight')
        r['initial_agreement'] = matched
        r['curvature_forward'] = []
        r['late_probes'] = []
        r['raw_curvature_reverse_sweeps'] = 0

    @contextmanager
    def observe_forward(self, renderer, derivative):
        original = renderer.get_curvature_loss
        ns = dict(original.__globals__, observe=self)
        exec(compile(instrument_curvature(original),'gate35-curvature-forward','exec'), ns)
        train_step = derivative.train_step
        alpha = derivative.compute_sdf_alpha

        def watched_step(net, step):
            if step not in CURVATURE_STEPS:
                return train_step(net, step)
            self.enabled, self.sdf, self.samples = True, None, None
            try:
                outputs = train_step(net, step)
                require((self.sdf is None)==(self.samples is None), 'Incomplete native curvature transport')
                stats = self.samples if self.samples is not None else curvature_stats(
                    np.empty(0,np.float32),np.empty(0,np.float32),np.empty(0,np.float32))
                self.report['curvature_forward'].append(dict(step=int(step), **stats))
                return outputs
            finally:
                self.enabled, self.sdf, self.samples = False, None, None

        def watched_alpha(net, *args, **kwargs):
            result = alpha(net, *args, **kwargs)
            if self.enabled:
                require(self.sdf is None, 'Multiple native curvature batches at one probe')
                self.sdf = result[-1].detach()
            return result

        with patch.object(derivative,'train_step',watched_step), \
             patch.object(derivative,'compute_sdf_alpha',watched_alpha), \
             patch.object(derivative,'get_curvature_loss',ns['get_curvature_loss']):
            yield

    def capture(self, points, shifted, dot):
        require(self.samples is None and self.sdf is not None, 'Detached native curvature capture')
        self.charge('curvature_sample_slots',len(points))
        with self.torch.no_grad():
            offsets = self.torch.norm(shifted.detach()-points.detach(),dim=-1)
            self.samples = curvature_stats(offsets.cpu().numpy(),dot.detach().cpu().numpy(),self.sdf.cpu().numpy())

    def raw_gradient(self, loss):
        if not loss.requires_grad:
            return prefix.vector(self.torch,(None,)*len(self.parameters),self.parameters), 0
        g = self.torch.autograd.grad(loss,self.parameters,retain_graph=True,allow_unused=True)
        return prefix.vector(self.torch,g,self.parameters), 1

    def late(self, trainer, values):
        step = values['step']
        log, out = values['log_info'], values['outputs']
        raw = dict(curvature=out['loss_curv'],rgb=out['loss_rgb'].mean(),eikonal=out['gradient_error'].mean())
        native = dict(curvature=log['loss_curv'].mean(),rgb=log['loss_rgb'].mean(),eikonal=log['loss_eikonal'].mean())
        vectors, rows = {}, {}
        sweeps = 0
        for term, loss in raw.items():
            vector,count = self.raw_gradient(loss)
            self.charge('late_reverse_sweeps',count)
            sweeps += count
            vectors[term] = vector
            require(np.isfinite(vector).all(), 'Nonfinite late diagnostic gradient')
            weight = float(self.weights[term](step))
            value, weighted = float(loss.detach()),float(native[term].detach())
            require(np.isclose(weighted,value*weight,rtol=3e-6,atol=2e-8),'Detached late diagnostic objective')
            norm = float(np.linalg.norm(vector))
            rows[term] = dict(raw_loss=value, weighted_loss=weighted, weight=weight,
                              raw_gradient_norm=norm, weighted_gradient_norm=abs(weight)*norm)
        self.report['late_probes'].append(dict(step=step, terms=rows, reverse_sweeps=sweeps,
            curvature_rgb_cosine=prefix.cosine(vectors['curvature'],vectors['rgb']),
            curvature_eikonal_cosine=prefix.cosine(vectors['curvature'],vectors['eikonal'])))


def prefix_gate(report, reference):
    r = report['step_1000_gate']
    require(r['passed'] and r['own_cpu_roundtrip'] and report['checkpoint_loads']==1
            and report['stability_rows']==1000 and all(report['initial_agreement'].values()),
            'Incomplete Gate 35 natural 1k lifecycle')
    return dict(passed=True, archive=reference['identity'], settings_agreement=report['initial_agreement'],
                fresh_periodic_checkpoint=r['checkpoint'])


def admit_prefix(out, report, reference, trainer, original):
    require(report['adam_returns']==1000 and report['validation_calls']==1, 'Detached Gate 35 lifecycle boundary')
    report['prefix_gate'] = prefix_gate(report, reference)
    write(out/'prefix-regression.json', report['prefix_gate'])


def prefix_work_valid(used, caps):
    return used.keys()==caps.keys() and all(0<=used[k]<=v if k=='diagnostic_reverse_sweeps'
                                           else used[k]==v for k,v in caps.items())


def run_geometry(out,source,plan,report,torch,cfg,budget,progress):
    limits = plan['prefix_work']
    diagnostic = plan['diagnostics']['per_arm'][plan['study_arm']]
    used = report['prefix_work'] = dict.fromkeys(limits,0)
    captured = report['diagnostic_work'] = dict.fromkeys(diagnostic,0)

    def charge(key,amount):
        counters, caps = (used,limits) if key in limits else (captured,diagnostic)
        require(key in caps and 0<=amount<=caps[key]-counters[key], 'Gate 35 diagnostic cap: '+key)
        counters[key] += amount

    namespace = dict(vars(screen.full.parent),G_UPDATES=screen.STOP,G_KEEP=screen.KEEP,geometry_train=geometry_train,
        prefix=prefix,patch=patch,admit_prefix=admit_prefix,STOP=screen.STOP,ANCHOR=screen.ANCHOR,HORIZON=screen.HORIZON,
        state=screen.Capture(out,report),ARMS=ARMS,Observer=Observer,zero_curvature=zero_curvature,LATE=LATE,charge=charge)
    exec(compile(native_binding(),'gate35-native-binding','exec'),namespace)
    namespace['run_geometry'](out,source,plan,report,torch,cfg,budget,progress)
    require(report['prefix_gate']['passed'] and prefix_work_valid(used,limits) and report['stability_rows']==1000
            and report['paired_v2_reverse_sweeps']==0 and report['continuation']
            and [r['step'] for r in report['curvature_forward']]==list(CURVATURE_STEPS)
            and [r['step'] for r in report['late_probes']]==list(LATE),'Incomplete Gate 35 diagnostics')
    report['stability_ledger'] = item(out/legacy.LEDGER)
