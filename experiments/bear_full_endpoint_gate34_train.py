"""Gate 31 full G loop with the two admitted first-1k scientific bindings."""
import inspect
import json
import math
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments import bear_gate31_adapters as parent
from experiments import bear_initialization_gate32_observer_v3 as legacy
from experiments import bear_initialization_gate32_train as prefix
from experiments import bear_inner_stability_gate33_train as continuous
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require
from scientific_variants.geometry_inner_stability_gate33 import selected

ARMS = ('original', 'continuous')
TOLERANCE = {'loss': (3e-6, 2e-8), 'probe': (2e-4, 1e-8),
             'validation': (3e-6, 2e-6), 'array': (0., 2e-6)}


def geometry_train():
    return replace(parent.geometry_train(), (
        ('        progress()\n\n    os.chdir', '        monitor.initialize(t)\n        progress()\n\n    os.chdir'),
        ("            if vals['step']==g.CADENCE:\n",
         "            if vals['step']==g.CADENCE:\n                admit(t)\n"),
        ("        if name=='before_optimizer' and vals['step']+1 in probes:",
         """        if name=='before_backward' and vals['step']<1000:
            monitor.before(t,vals)
        if name=='before_optimizer' and vals['step']<1000:
            monitor.check_total(t,vals['step'])
        if name=='before_optimizer' and vals['step']+1 in probes:"""),
        ("            k=report['adam_returns']\n",
         "            k=report['adam_returns']\n            if k<=1000:\n                monitor.after(t,k)\n"),
    ))


def native_binding():
    return replace(inspect.getsource(parent.run_geometry), (
        ("    rpath=out/'mask-components.jsonl'",
         """    from network import loss
    mask_weight=loss.MaskLoss.get_mask_weight
    def weak_mask(self,step):
        return prefix.mask_weight(mask_weight(self,step),step,.1)
    arm=plan['study_arm']
    cfg=dict(cfg,SDF_loss_weight=3)
    observer=LegacyObserver if arm=='original' else continuous.Observer
    monitor=observer(out,report,torch,cfg,plan['initial_state_sha256'],3,charge)
    rpath=out/'mask-components.jsonl'"""),
        ("            own_checkpoint=owned_checkpoint,FG_WITNESS=texture_witness,",
         """            own_checkpoint=owned_checkpoint,FG_WITNESS=texture_witness,monitor=monitor,
            admit=lambda t: admit_prefix(out,report,plan['prefix_reference'],t,original),"""),
        ("        stack.enter_context(owned_checkpoint_read(torch,report))",
         """        stack.enter_context(owned_checkpoint_read(torch,report))
        stack.enter_context(patch.object(loss.MaskLoss,'get_mask_weight',weak_mask))
        if arm=='continuous':
            stack.enter_context(selected(loss))"""),
        ("        namespace['run'](out,source", """        report.update(study_arm=arm,initial_mask=.1,stability=3,
                      inner_normalization='continuous_1.001' if arm=='continuous' else 'original')
        namespace['run'](out,source"""),
    ))


class LegacyObserver(legacy.Observer):
    # The diagnostic-only V2 reverse from the control receipt is unnecessary here.
    before = FunctionType(legacy.Observer.before.__code__,
                          dict(legacy.Observer.before.__globals__, PAIRED_PROBE=None))


def run_geometry(out, source, plan, report, torch, cfg, budget, progress):
    limits = plan['prefix_work']
    report['prefix_work'] = dict.fromkeys(limits, 0)

    def charge(key, amount):
        count = report['prefix_work'][key]
        require(0 <= amount <= limits[key] - count, 'Bear prefix work cap: ' + key)
        report['prefix_work'][key] += amount

    namespace = dict(vars(parent), geometry_train=geometry_train, prefix=prefix, continuous=continuous,
                     LegacyObserver=LegacyObserver, patch=patch, selected=selected, charge=charge,
                     admit_prefix=admit_prefix)
    exec(compile(native_binding(), 'gate34-native-geometry-binding', 'exec'), namespace)
    namespace['run_geometry'](out, source, plan, report, torch, cfg, budget, progress)
    require(report['prefix_gate']['passed'] and report['prefix_work']==limits
            and report['stability_rows']==1000 and report['paired_v2_reverse_sweeps']==0,
            'Incomplete Gate 34 prefix evidence')
    report['stability_ledger']=item(out/legacy.LEDGER)


def compare_prefix(actual, expected, native_root, reference_root):
    """Match numeric witnesses with explicit tolerances and exact discrete states."""
    maxima = {}

    def compare(a, b, label):
        if isinstance(b, dict):
            require(type(a) is dict and a.keys()==b.keys(), 'Unmatched prefix schema: '+label)
            for key in b:
                compare(a[key],b[key],label+'.'+key)
        elif isinstance(b, list):
            require(type(a) is list and len(a)==len(b),'Unmatched prefix inventory: '+label)
            for value, want in zip(a,b):
                compare(value,want,label)
        elif type(b) is float and not label.endswith('.LR'):
            family = label.split('.')[0]
            rel, atol=TOLERANCE[family]
            require(type(a) in (int,float) and math.isclose(a,b,rel_tol=rel,abs_tol=atol),
                    f'Prefix numerical mismatch: {label} ({a} vs {b})')
            maxima[family]=max(maxima.get(family,0.),abs(a-b))
        else:
            require(a==b,'Prefix exact witness differs: '+label)

    for key in ('initial_state_sha256','fixed_ray_panel_sha256','training_prefix_sha256',
                'shared_sdf_parameter_names','effective_trainer','effective_renderer',
                'effective_shader','scheduler','optimizer_defaults','FG_texture','loader_transport',
                'runtime','ray_pool_size','gradient_hook_counts','mask_policy'):
        value=actual[key]
        if key in ('effective_trainer','effective_renderer'):
            require(value['total_step']==300000 and expected[key]['total_step']==1000,
                    'Detached full-optimization horizon')
            value=dict(value,total_step=1000)
        # Match the JSON representation of native tuples and scalar types.
        require(json.loads(json.dumps(value))==expected[key],'Detached prefix check: '+key)
    require(actual['step_1000_gate']['passed'] and actual['step_1000_gate']['own_cpu_roundtrip']
            and actual['checkpoint_loads']==1,'Incomplete prefix checkpoint gate')
    compare(actual['step_1000_gate']['validation'],expected['step_1000_gate']['validation'],'validation')
    compare(actual['training_witnesses'],expected['training_witnesses'],'loss')
    ignore={'diagnostic_wall_seconds','host_peak_rss_bytes','paired_v2_terms','paired_v2_comparison',
            'paired_v2_stability'}
    def scientific(probes):
        return [{k:v for k,v in row.items() if k not in ignore} for row in probes]
    compare(scientific(actual['probes']),scientific(expected['probes']),'probe')
    compare(load_ledger(native_root/legacy.LEDGER), load_ledger(reference_root/legacy.LEDGER), 'loss')
    for step in prefix.SNAPSHOTS:
        name=f'snapshot-{step:04d}.npz'
        with np.load(native_root/name,allow_pickle=False) as a, np.load(reference_root/name,allow_pickle=False) as b:
            for key in ('target_mask','raw_SDF','fg_acc','acc'):
                x,y=a[key],b[key]
                require(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all() and np.isfinite(y).all()
                        and (np.array_equal(x<0,y<0) if key=='raw_SDF' else True),
                        'Changed prefix snapshot representation or SDF signs')
                delta=float(np.max(abs(x.astype(np.float64)-y)))
                require(delta <= (0. if key=='target_mask' or step==0 else TOLERANCE['array'][1]),
                        'Prefix snapshot differs: '+name+'/'+key)
                maxima[key]=max(maxima.get(key,0.),delta)
    return maxima


def load_ledger(path):
    with path.open() as stream:
        rows=[json.loads(line) for line in stream]
    require([row['step'] for row in rows]==list(range(1000)),'Unmatched prefix ledger chronology')
    return rows


def admit_prefix(out, actual, reference, trainer, original):
    root=Path('/inputs/prefix')
    for name,identity in reference['files'].items():
        check(root/name,identity)
    expected=read(root/'receipt.json')
    expected_origin=reference['identity']
    require(all(expected[k]==v for k,v in expected_origin.items()) and expected['status']=='complete',
            'Detached archived prefix witness')
    try:
        maxima=compare_prefix(actual,expected,out,root)
    except BaseException as exc:
        write(out/'prefix-regression.json',dict(passed=False,archive=expected_origin,error=str(exc)))
        raise
    endpoint=original.state_sha(trainer.network.state_dict())
    actual['prefix_gate']=dict(passed=True,archive=expected_origin,max_abs=maxima,
        network_bytes_match_archive=endpoint==expected['endpoint_network_sha256'],
        fresh_periodic_checkpoint=actual['step_1000_gate']['checkpoint'], network_sha256=endpoint)
    write(out/'prefix-regression.json',actual['prefix_gate'])
