"""Use the Gate 32 V3 observer with explicit continuous-inner ledger semantics."""
import inspect
from types import FunctionType

from benchmarks.bell_nero_gate29 import item
from experiments import bear_initialization_gate32_observer_v3 as prior
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.signatures import require
from scientific_variants.geometry_inner_stability_gate33 import DENOMINATOR, VARIANT, selected

OBSERVER = 'native-weighted-v3-continuous-inner'


def ledger_source():
    return replace(inspect.getsource(prior.stability_row),(
        ("raw=(mean if name=='inner' else hinge.sum())/(threshold+1e-3)",
         "raw=mean/mean.new_tensor(DENOMINATOR) if name=='inner' else hinge.sum()/(threshold+1e-3)"),
        ('    return row', '''    inner=row['inner']
    inner.update(legacy_normalization_count=inner['normalization_count'],
                 normalization_count=None,
                 denominator=DENOMINATOR if inner['candidates'] else None)
    return row'''),
    ))


_ledger = dict(vars(prior),DENOMINATOR=DENOMINATOR)
exec(compile(ledger_source(),'gate33-stability-ledger','exec'),_ledger)
stability_row = _ledger['stability_row']


class Observer(prior.Observer):
    def initialize(self,trainer):
        super().initialize(trainer)
        self.report.update(observer_version=OBSERVER,scientific_variant=VARIANT,
                           inner_stability_denominator=DENOMINATOR)

    before = FunctionType(prior.Observer.before.__code__,dict(prior.Observer.before.__globals__,
                          stability_row=stability_row,PAIRED_PROBE=None))


_run = FunctionType(prior._run.__code__,dict(prior._run.__globals__,Observer=Observer))


def run(out,source,plan,report,torch,cfg,budget,progress,arm,charge):
    from network import loss

    with selected(loss):
        _run(out,source,plan,report,torch,cfg,budget,progress,arm,charge)
    require(report['stability_rows']==1000 and report['paired_v2_reverse_sweeps']==0,
            'Gate 33 observer inventory differs')
    report['stability_ledger']=item(out/prior.LEDGER)
