"""Observer and two schedule overrides around the admitted Bear trainer."""
from contextlib import ExitStack
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, write
from experiments import bear_gate31_adapters as bear
from infrastructure.signatures import require

STEPS = 1000
PROBES = (0, 19, 99, 249, 499, 500, 749, 999)
SNAPSHOTS = (0, 100, 250, 500, 750, 1000)
MASK_LEVELS = (0.3, 0.1, 1.0)
STABILITY_LEVELS = (3, 1)
CELLS = {f'm{int(m*10):02d}-s{s}': (m, s) for m in MASK_LEVELS for s in STABILITY_LEVELS}
GRID = 64
PANEL_RAYS = 128
NORM_FLOOR = 1e-12


def mask_weight(base, step, initial):
    if step >= STEPS or initial == .3:
        return base
    return base + (initial - .3) * (1 + math.cos(math.pi * step / STEPS)) / 2


def stability_weight(step, initial):
    if step >= STEPS:
        return 0.
    if step <= 500:
        return float(initial)
    return initial * (1 + math.cos(math.pi * (step - 500) / 500)) / 2


def generated_runner():
    source = bear.geometry_train()
    replacements = (
        ('t.lr_manager.end_iter==g.STEP', 't.lr_manager.end_iter==300000'),
        ("'depth':300", "'depth':1"),
        ("        progress()\n\n    os.chdir", "        monitor.initialize(t)\n        progress()\n\n    os.chdir"),
        ("        if name=='before_optimizer' and vals['step']+1 in probes:",
         """        if name=='before_backward':
            monitor.before(t, vals)
        if name=='before_optimizer':
            monitor.check_total(t, vals['step'])
        if name=='before_optimizer' and vals['step']+1 in probes:"""),
        ("            k=report['adam_returns']\n", "            k=report['adam_returns']\n            monitor.after(t, k)\n"),
        ("            t.run()\n", "            t.run()\n            monitor.continuation(t, owned['train_iter'])\n"),
    )
    for before, after in replacements:
        require(source.count(before) == 1, 'Detached Gate 32 observer hook')
        source = source.replace(before, after)
    return source


def reductions(torch, outputs, mask):
    """Probes replay the exact original reductions without changing the objective."""
    acc = outputs['fg_acc']
    r = torch.norm(outputs['sdf_pts'], dim=-1)
    sdf = outputs['sdf_vals']
    inner = r < .1
    outer = r > 1.05
    small = torch.clamp(sdf[inner] - (r[inner] - .1), min=0.)
    large = torch.clamp((r[outer] - 1.05) - sdf[outer], min=0.)
    info = {}
    values = {}
    for name, hinges in [('small', small), ('large', large)]:
        z = hinges.detach().cpu().numpy()
        count = int((z > 1e-5).sum())
        mean = float(hinges.mean().detach()) if z.size else None
        branch = None if not z.size else int(mean > 1e-5) if name == 'small' else count
        positive = z[z>0]
        info[name] = dict(candidates=int(z.size), positive=int(positive.size), above_threshold=count,
                          sum=float(z.sum(dtype=np.float64)), mean=mean, threshold_count=branch,
                          quantiles=np.quantile(z, [0., .5, .95, 1.]).tolist() if z.size else [],
                          positive_quantiles=np.quantile(positive,[0.,.5,.95,1.]).tolist() if positive.size else [])
        if z.size:
            if name == 'small':
                avg = hinges.mean()
                values[name] = avg.sum() / ((avg > 1e-5).sum() + 1e-3)
            else:
                values[name] = hinges.sum() / ((hinges > 1e-5).sum() + 1e-3)
        else:
            values[name] = None
    return dict(rgb=outputs['loss_rgb'].mean(), eikonal=outputs['gradient_error'].mean(),
                curvature=outputs['loss_curv'].mean(), opacity=outputs['loss_opacity'].mean(),
                foreground=torch.nn.functional.l1_loss(mask, mask * acc, reduction='mean'),
                background=((1 - mask) * acc).mean(), inner=values['small'], outer=values['large']), info


def rng_digest(state):
    from hashlib import sha256
    return sha256(state.cpu().numpy().tobytes()).hexdigest()


def vector(torch, values, parameters):
    return np.concatenate([(p.detach().cpu().numpy().ravel().astype(np.float64) if p is not None
                            else np.zeros(ref.numel(), np.float64))
                           for p, ref in zip(values, parameters)])


def cosine(x, y):
    denom = np.linalg.norm(x), np.linalg.norm(y)
    if min(denom) <= NORM_FLOOR:
        return None
    return float(np.clip(np.dot(x, y) / (denom[0] * denom[1]), -1., 1.))


def term_gradients(torch, scalars, weights, parameters):
    weighted = {}
    rows = {}
    sweeps = 0
    for name, loss in scalars.items():
        v = None if loss is None else float(loss.detach().item())
        if loss is None or not loss.requires_grad:
            status = 'absent' if loss is None else 'detached'
            grad = (None,) * len(parameters)
        else:
            grad = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            sweeps += 1
            status = 'unused' if all(g is None for g in grad) else 'active'
        g = vector(torch, grad, parameters)
        n = float(np.linalg.norm(g))
        require(np.isfinite(n) and (v is None or math.isfinite(v)), 'Nonfinite diagnostic loss/gradient')
        if status == 'active' and n <= NORM_FLOOR:
            status = 'zero' if n == 0 else 'sub_floor'
        scale = weights[name]
        rows[name] = dict(status=status, unweighted_loss=v, weighted_loss=None if v is None else scale*v,
                          weight=scale, gradient_norm=n, weighted_gradient_norm=abs(scale)*n,
                          used_parameters=sum(g is not None for g in grad))
        weighted[name] = scale*g
    from itertools import combinations
    report = dict(terms=rows, additional_reverse_sweeps=sweeps,
                  cosines={f'{a}__{b}':cosine(weighted[a], weighted[b])
                           for a,b in combinations(weighted,2)})
    report['cosines']['mask__stability'] = cosine(weighted['foreground']+weighted['background'],
                                                  weighted['inner']+weighted['outer'])
    return weighted, report


class Observer:
    def __init__(self, out, report, torch, cfg, initial_sha, stability, charge):
        self.out, self.report, self.torch, self.charge = out, report, torch, charge
        self.cfg = cfg
        self.initial_sha, self.stability = initial_sha, stability
        self.pending = None

    def initialize(self, trainer):
        from network.loss import MaskLoss, NeRFRenderLoss, EikonalLoss, CurvLoss, OpacityLoss
        from experiments.bell_geometry_gate10_train_v1 import state_sha

        torch = self.torch
        net = trainer.network
        require(self.report['initial_state_sha256']==self.initial_sha, 'Gate 31 initial state changed')
        self.parameters = tuple(p for p in net.sdf_network.parameters() if p.requires_grad)
        self.weights = dict(foreground=MaskLoss(self.cfg).get_mask_weight, background=MaskLoss(self.cfg).get_mask_weight,
                            rgb=NeRFRenderLoss(self.cfg).cosine_weight_schedule,
                            eikonal=EikonalLoss(self.cfg).get_eikonal_weight,
                            curvature=CurvLoss(self.cfg).get_curvature_weight, opacity=OpacityLoss(self.cfg).get_opacity_weight,
                            inner=lambda t: stability_weight(t, self.stability),
                            outer=lambda t: stability_weight(t, self.stability))
        mask = net.train_batch['masks'][:8192]
        ids = torch.cat([torch.nonzero(mask == a).flatten()[:PANEL_RAYS//2] for a in (1, 0)])
        require(ids.numel() == PANEL_RAYS and int((mask[ids] == 1).sum()) == PANEL_RAYS//2,
                'Incomplete paired fitting diagnostic panel')
        self.panel = {k: value[ids].contiguous() for k,value in net.train_batch.items()}
        self.report['fixed_ray_panel_sha256'] = state_sha(self.panel)
        self.report['training_prefix_sha256'] = state_sha({k: v[:STEPS*512] for k,v in net.train_batch.items()})
        self.report['shared_sdf_parameter_names'] = [k for k,p in net.sdf_network.named_parameters() if p.requires_grad]
        self.report['snapshots'] = {}
        self.report['probes'] = []
        self.snapshot(trainer, 0)

    def before(self, trainer, values):
        step = values['step']
        self.charge('training_rays', 512)
        self.charge('training_renderer_slots', 512*160)
        if step not in PROBES:
            return
        import resource

        start = time.monotonic()
        torch = self.torch
        before_alloc = torch.cuda.memory_allocated()
        before_peak = torch.cuda.max_memory_allocated()
        net = trainer.network
        cursor = net.train_batch_i
        require(cursor == 512*(step+1), 'Unpaired ray cursor')
        mask = net.train_batch['masks'][cursor-512:cursor].to(values['loss'].device)
        terms, activation = reductions(torch, values['outputs'], mask)
        weights = {name: float(get(step)) for name,get in self.weights.items()}
        contributions, row = term_gradients(torch, terms, weights, self.parameters)
        self.charge('diagnostic_reverse_sweeps', row['additional_reverse_sweeps'])
        native = values['log_info']
        groups = ((('foreground','background'),'loss_mask'),(('inner',),'loss_sdf_small'),
                  (('outer',),'loss_sdf_large'),(('rgb',),'loss_rgb'),(('opacity',),'loss_opacity'),
                  (('curvature',),'loss_curv'),(('eikonal',),'loss_eikonal'))
        for names, key in groups:
            want = sum(row['terms'][n]['weighted_loss'] or 0 for n in names)
            require(math.isclose(float(native[key].mean().detach()), want, rel_tol=3e-6, abs_tol=2e-8),
                    'Diagnostic reduction diverges from native ' + key)
        require(float(native['loss_occ'].mean().detach()) == 0., 'Unexpected active occlusion term during first 1k')
        row.update(step=step, LR=float(values['lr']), stability_activation=activation,
                   cpu_rng_sha256=rng_digest(torch.get_rng_state()),
                   cuda_rng_sha256=rng_digest(torch.cuda.get_rng_state()),
                   diagnostic_wall_seconds=time.monotonic()-start,
                   diagnostic_start_allocated_bytes=int(before_alloc),
                   diagnostic_peak_watermark_increase_bytes=int(torch.cuda.max_memory_allocated()-before_peak),
                   cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                   host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        predicted = np.sum(list(contributions.values()), axis=0)
        norm_sum = sum(row['terms'][k]['weighted_gradient_norm'] for k in contributions)
        self.pending = (row, predicted, norm_sum, vector(torch, self.parameters, self.parameters))

    def check_total(self, trainer, step):
        if step not in PROBES:
            return
        row, want, norm, before = self.pending
        got = vector(self.torch, (p.grad for p in self.parameters), self.parameters)
        error = float(np.linalg.norm(want-got))
        require(math.isfinite(error) and error <= 1e-8 + 2e-4*norm, 'Diagnostic vs actual SDF backward mismatch')
        row.update(native_gradient_norm=float(np.linalg.norm(got)), gradient_sum_error=error,
                   gradient_sum_tolerance=1e-8+2e-4*norm)
        self.pending = row, got, norm, before

    def after(self, trainer, completed):
        if completed-1 in PROBES:
            row, gradient, _, before = self.pending
            delta = vector(self.torch, self.parameters, self.parameters) - before
            row['SDF_update_norm'] = float(np.linalg.norm(delta))
            row['SDF_update_descent_cosine'] = cosine(delta, -gradient)
            state = trainer.optimizer.state
            for key in ('exp_avg', 'exp_avg_sq'):
                value = vector(self.torch, (state.get(p,{}).get(key) for p in self.parameters), self.parameters)
                row['Adam_'+key+'_norm'] = float(np.linalg.norm(value))
            row['Adam_steps'] = sorted({int(state.get(p,{}).get('step',0)) for p in self.parameters})
            self.report['probes'].append(row)
            self.pending = None
        if completed in SNAPSHOTS:
            self.snapshot(trainer, completed)

    def snapshot(self, trainer, step):
        from infrastructure.sphere_replay import evaluation_scope

        torch = self.torch
        net = trainer.network
        self.charge('grid_SDF_points', GRID**3)
        self.charge('fitting_panel_rays', PANEL_RAYS)
        self.charge('fitting_panel_renderer_slots', PANEL_RAYS*160)
        start = time.monotonic()
        axes = [np.linspace(-1, 1, GRID, dtype=np.float32)] * 3
        xyz = np.stack(np.meshgrid(*axes, indexing='ij'),axis=-1).reshape(-1,3)
        with evaluation_scope(net, torch, np) as restored:
            torch.cuda.manual_seed_all(6033)
            with torch.no_grad():
                z = np.concatenate([net.sdf_network.sdf(torch.from_numpy(x).cuda()).cpu().numpy()
                                    for x in np.split(xyz, 8)]).reshape((GRID,)*3)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
            batch = {k:t.cuda() for k,t in self.panel.items()}
            rays = net._process_ray_batch(batch, net.train_poses)
            values = net.render(*rays, perturb_overwrite=0, cos_anneal_ratio=net.get_anneal_val(step),
                                is_train=True, step=step, is_nerf=False)
            arrays = {k:values[k].detach().cpu().numpy() for k in ('fg_acc','acc')}
        require(restored['RNG_and_modes_restored'] and np.isfinite(z).all()
                and all(np.isfinite(v).all() for v in arrays.values()), 'Nonfinite coarse diagnostic')
        path = self.out / f'snapshot-{step:04d}.npz'
        self.charge('coarse_extraction_slots', 1)
        if z.min() < 0 <= z.max():
            import mcubes
            from importlib.metadata import version
            require(version('PyMCubes')=='0.1.4', 'Unexpected coarse marching-cubes implementation')
            vertices, faces = mcubes.marching_cubes(np.ascontiguousarray(z),0.)
            require(len(faces)<=5*(GRID-1)**3, 'Exceeded coarse marching-cube face bound')
        else:
            vertices,faces = np.empty((0,3),np.float64),np.empty((0,3),np.uint64)
        np.savez_compressed(path, raw_SDF=z, voxel_vertices=vertices, voxel_faces=faces,
                            target_mask=self.panel['masks'].numpy(), **arrays)
        self.report['snapshots'][str(step)] = dict(identity=item(path), wall_seconds=time.monotonic()-start)

    def continuation(self, trainer, iterator):
        """Capture continuation identity without authorizing resume or another load."""
        torch = self.torch
        require(trainer.network.train_batch_i == STEPS*512 and len(self.report['ray_shuffle_rng']) == 1,
                'First 1k should use one ray permutation')
        require(len(self.report['loader_rng']) == 1, 'Unexpected dummy loader restart')
        state = np.random.get_state()
        np.savez_compressed(self.out/'continuation-rng.npz', cpu=torch.get_rng_state().cpu().numpy(),
                           cuda=torch.cuda.get_rng_state_all()[0].cpu().numpy(), numpy=state[1],
                           shuffle_cpu=np.asarray(self.report.pop('ray_shuffle_rng')[0],np.uint8),
                           before_loader_cpu=np.asarray(self.report.pop('loader_rng')[0],np.uint8))
        write(self.out/'continuation-state.json', dict(completed=STEPS, train_ray_cursor=trainer.network.train_batch_i,
              bound_endpoint=self.report['endpoint_checkpoint'], loader_base_seed=int(iterator._base_seed),
              dummy_loader_yielded=int(iterator._num_yielded), numpy=[state[0],*state[2:]],
              python=random.getstate(), module_training={k:v.training for k,v in trainer.network.named_modules()}))


def run(out, source, plan, report, torch, cfg, budget, progress, arm, charge):
    from experiments import bell_geometry_gate10_train_v1 as original
    from experiments.bell_nero_gate29 import owned_checkpoint_read
    from experiments.bell_nero_gate29_train import texture_witness
    from scientific_variants.geometry_background_opacity_v1 import select
    from network import loss, renderer

    root = Path('/inputs/training')
    data = bear.staged_members(root, plan['acquisition_files'], bear.TRAIN_ROLES, plan['split'])
    split = {role:[n for n,_ in plan['split'][role]] for role in bear.TRAIN_ROLES}
    require(len(split['train']) == bear.FIT_CAMERAS and split['validation']==[bear.VALIDATION_CAMERA], 'Detached Bear split')
    bound = bear.ImageAcquisition(root,data,plan['split'])
    mask, stability = CELLS[arm]
    cfg = dict(cfg,total_step=STEPS,SDF_loss_weight=stability)
    monitor = Observer(out, report, torch, cfg, plan['initial_state_sha256'], stability, charge)
    report.update(checkpoint_loads=0, ray_shuffle_rng=[], loader_rng=[])

    base_weight = loss.MaskLoss.get_mask_weight
    def weight(self, step):
        return mask_weight(base_weight(self, step), step, mask)

    def checkpoint(path, step, network, torch, optimizer):
        require(step==STEPS and report['checkpoint_loads']==0, 'Fresh 1k checkpoint only')
        report['checkpoint_window']=str(path)
        try:
            return original.own_checkpoint(path,step,network,torch,optimizer,expected=item(path))
        finally:
            del report['checkpoint_window']

    with ExitStack() as stack:
        bound.bind = lambda *parts: stack.enter_context(bound.bound(*parts))
        def acquisition(bound_root, cameras, split_plan):
            require(bound_root==root and cameras is data and split_plan==split,'Detached G data binding')
            return bound
        g = SimpleNamespace(STEP=STEPS,CADENCE=STEPS,KEEP_STEPS=(),SEED=6033,
                            LIMITS=dict(best_saves_max=1,periodic_saves=1,validation_calls=1),
                            read_staged=lambda f,p:data,item=item)
        ns = dict(vars(original),g=g,Acquisition=acquisition,FIT_CAMERAS=bear.FIT_CAMERAS,
                  HEIGHT=bear.SIZE[0],WIDTH=bear.SIZE[1],own_checkpoint=checkpoint,
                  FG_WITNESS=texture_witness,monitor=monitor,
                  CHECK_PLUGIN=lambda:check(out/'torch_extensions'/plan['plugin'],plan['jit_cache'][plan['plugin']]))
        stack.enter_context(owned_checkpoint_read(torch,report))
        stack.enter_context(patch.object(loss.MaskLoss,'get_mask_weight',weight))
        derivative = stack.enter_context(select(renderer))
        derivative.geometry_variant = 'G_background_opacity_Bear_reviewed_binary_v2'
        native_test = derivative.test_step
        def validation(self, index, step):
            result = native_test(self,index,step)
            del result['gt_depth'],result['gt_mask']
            return result
        derivative.test_step = validation
        native_shuffle = derivative._shuffle_train_batch
        def shuffle(self):
            require(not report['ray_shuffle_rng'], 'First 1k should not reshuffle')
            report['ray_shuffle_rng'].append(torch.get_rng_state().tolist())
            return native_shuffle(self)
        derivative._shuffle_train_batch = shuffle
        # Snapshot the CPU generator before the original payload-free training loader is iterated.
        base_iter = torch.utils.data.DataLoader.__iter__
        def loader_iter(loader):
            if loader.dataset.is_train:
                report['loader_rng'].append(torch.get_rng_state().tolist())
            return base_iter(loader)
        stack.enter_context(patch.object(torch.utils.data.DataLoader,'__iter__',loader_iter))
        exec(compile(generated_runner(),str(Path(__file__).resolve()),'exec'),ns)
        ns['run'](out,source,dict(plan,splits=split),report,torch,cfg,budget,progress)
    require(report['checkpoint_loads']==1 and tuple(map(int,report['snapshots']))==SNAPSHOTS
            and [p['step'] for p in report['probes']]==list(PROBES),'Incomplete Gate 32 inventory')
