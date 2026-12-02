"""Execute only the separately approved Bell diffuse-white ablation."""
import argparse
import inspect
from pathlib import Path
import signal
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_regularization_gate21 as m
from experiments import analyze_bell_joint_gate20 as prior_analysis
from experiments import bell_joint_gate20 as native
from experiments import bell_joint_held_gate20 as held
from experiments.bell_tensor_gate16_v2 import replace


def overlay(function, edits=(), **bindings):
    scope = dict(function.__globals__, m=m, **bindings)
    code = replace(inspect.getsource(function), edits)
    exec(compile(code,f'gate21-{function.__name__}','exec'),scope)
    return scope[function.__name__]


def trainer_source(arm):
    m.require(arm==m.AMBIENT,'Gate 21 only permits the Ambient recipe')
    return replace(native.trainer_source(arm),(
        ('include_diffuse_white=ablation is None','include_diffuse_white=False'),
        ('report.update(learned_control=method,diffuse_white_in_objective=True)',
         "report.update(learned_control=method,diffuse_white_in_objective=False,"
         "diffuse_white_diagnostic_coefficient=.01)"),
        ("effective_regularization='legacy_scalar_energy_specular_white_no_surface_Q_v1',",
         f'effective_regularization={m.REGULARIZATION!r},'),
        ("optimization_terms=['RGB_loss','material_prior','diffuse_white_prior'],",
         f'optimization_terms={m.TERMS!r},'),
        ("report.setdefault('optimization_terms',['RGB_loss','material_prior','diffuse_white_prior'])",
         f"report['optimization_terms']={m.TERMS!r}"),
        ("                        if ablation or spatial:\n                            row['optimization_loss']=float(loss.detach())",
         "                        row['optimization_loss']=float(loss.detach())"),
    ))


class Acquisition(native.Acquisition):
    # Only the freeze/protocol and objective change. The inherited acquisition
    # methods intentionally use Gate 20's identical Ambient recipe identifier.
    freeze = staticmethod(m.freeze)

    def save_light_witness(self,step,destination,shader,optimizer,state_hash,report):
        super().save_light_witness(step,destination,shader,optimizer,state_hash,report)
        if step == 0:
            archived,_ = m.control_receipts(self.f,self.p)
            m.require(report['initial']==archived['initial']
                      and report['learned_light_witnesses'][0]==archived['learned_light_witnesses'][0],
                      'Gate 21 material or directional-light state differs before the first update')


execute_training = overlay(native.execute_training, trainer_source=trainer_source, Acquisition=Acquisition)

training_receipt = overlay(held.training_receipt)
held_integrator = overlay(held.integrator)
held_solve = overlay(held.solve, (
    ('learned_environment_point_directions=2*visible','learned_environment_point_directions=visible'),
))
execute_held = overlay(held.execute,training_receipt=training_receipt,integrator=held_integrator,solve=held_solve)
verify_held = overlay(held.verify,solve=held_solve)

verify_native = overlay(prior_analysis.verify_training,(
    ('held.training_receipt(f,args,root,arm)','training_receipt(f,args,root,arm)'),
    ("r['diffuse_white_in_objective'] is True","r['diffuse_white_in_objective'] is False"),
    ("r['optimization_terms']==['RGB_loss','material_prior','diffuse_white_prior']","r['optimization_terms']==m.TERMS"),
    ("r['effective_regularization']=='legacy_scalar_energy_specular_white_no_surface_Q_v1'",
     "r['effective_regularization']==m.REGULARIZATION"),
),training_receipt=training_receipt)


def verify_objective(history):
    for row in history:
        expected = np.float32(row['RGB_loss']) + np.float32(row['material_prior'])
        m.require(np.isfinite(expected) and np.isfinite(row['diffuse_white_prior'])
                  and row['optimization_loss']==float(expected),'Diffuse-white leaked into the objective or log')
    probes = [row for row in history if 'gradient_interactions' in row]
    m.require([row['completed_updates'] for row in probes]==[1,*m.STEPS[1:]]
              and all(np.isfinite(row['gradient_interactions']['terms']['diffuse_white']['gradient_l2'])
                      for row in probes),'Missing counterfactual diffuse-white gradient probes')


def verify_training(f,args,p,batch):
    r,h = verify_native(f,args,p,batch,m.AMBIENT)
    archived,_ = m.control_receipts(f,p)
    candidates = ('photometric-indices.u32le','sampling-tapes.jsonl','gaussian-tapes.jsonl','initial.json')
    m.require(all(r['outputs'][key]==archived['outputs'][key] for key in candidates)
              and r['learned_light_witnesses'][0]==archived['learned_light_witnesses'][0],
              'Gate 21 initial state, directional light, photometric or proposal streams differ')
    m.require(r['diffuse_white_diagnostic_coefficient']==f['arms'][m.AMBIENT]['diffuse_white_diagnostic_coefficient'],
              'Counterfactual diffuse-white coefficient differs')
    verify_objective(h)
    return r,h


def main():
    from experiments.analyze_bell_regularization_gate21 import analyze

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight',*m.PHASES,*(f'verify-{p}' for p in m.PHASES),'analyze'))
    for key in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument(f'--{key}',required=True)
    parser.add_argument('--authorization',type=Path)
    args = parser.parse_args()
    args.freeze = m.ROOT/m.FREEZE
    f = m.freeze(args.freeze,args.freeze_sha256)
    batch = Path(f['host_output'])
    scientific = args.phase in m.PHASES
    if args.phase!='preflight':
        args.authorization = Path('/authorization.json') if scientific else batch/'authorization.json'
    m.require(args.authorization is not None and len(args.commit)==40
              and m.digest(args.authorization)==args.authorization_sha256
              and m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),
              'Exact separate Gate 21 approval required')
    p = m.paths(f,scientific)
    if args.phase=='preflight':
        m.require(batch.parent.is_dir() and not batch.exists(),'Fresh Gate 21 output required')
        m.g13.admit(p)
        m.archives(f,p)
        m.control_receipts(f,p)
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(f'{path}\t/inputs/{key}')
    elif scientific:
        native.validate_runtime((args.authorization,*p.values()))
        (execute_training if args.phase==m.AMBIENT else execute_held)(f,args,p)
    else:
        m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
                  and (batch/'image-id.txt').read_text().strip()==f['image'],'Foreign Gate 21 batch')
        if args.phase=='analyze':
            for phase in m.PHASES:
                native.completed_phase(batch,phase)
            analyze(f,args,p,batch,verify_training,verify_held)
        else:
            phase = args.phase[7:]
            native.completed_phase(batch,phase)
            (verify_training if phase==m.AMBIENT else verify_held)(f,args,p,batch)
        print(f'Gate 21 {args.phase} complete')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,native.interrupted)
    main()
