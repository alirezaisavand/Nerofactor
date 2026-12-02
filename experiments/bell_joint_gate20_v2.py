"""Finish Gate 20 with a fresh D2 and an immutable, previously verified Ambient."""
import argparse
import inspect
from pathlib import Path
import signal
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_joint_gate20_v2 as m
from experiments import analyze_bell_joint_gate20 as analysis
from experiments import bell_joint_gate20 as v1
from experiments import bell_joint_held_gate20 as held
from experiments.bell_tensor_gate16_v2 import replace


def overlay(function,edits,**bindings):
    # Preserve frozen functions and their module globals.
    source=replace(inspect.getsource(function),edits)
    scope=dict(function.__globals__,m=m,**bindings)
    exec(compile(source,f'gate20-v2-{function.__name__}','exec'),scope)
    return scope[function.__name__]


class Acquisition(v1.Acquisition):
    freeze=staticmethod(m.freeze)

    @property
    def active_shader(self):
        return self.f['active_shader']

    def check_construction_profile(self,shader):
        cfg=shader.cfg
        expected=self.f['construction_shader']
        m.require(all(cfg[key]==expected[key] for key in
                      ('known_environment','outer_light_version','indirect_mode','illumination_mode')),
                  'D2 historical construction lighting configuration changed')

    def check_construction_lights(self,shader):
        self.check_construction_profile(shader)
        m.require(shader._environment is None,'D2 analytic admission requires an empty light override')

    def check_learned_dispatch(self,shader):
        self.check_construction_profile(shader)
        active=shader._environment
        m.require(active is not None and active[1]==v1.LEARNED_CALLBACK,
                  'Analytic or foreign lighting leaked into D2 learned fitting/evaluation')


execute_training=overlay(v1.execute_training,(
    ('    args.output=Path(\'/outputs\')/args.phase',
     '    m.require(args.phase==m.D2,"Continuation permits only D2 optimization")\n'
     '    args.output=Path(\'/outputs\')/args.phase'),
    ('namespace.update(SHADER=m.g16.SHADER,POLICY=m.g13.POLICY)',
     "namespace.update(SHADER=f['construction_shader'],POLICY=m.g13.POLICY)"),
),Acquisition=Acquisition)


# Only new D2 is eligible for the continuation's receipt identity.
d2_receipt=overlay(held.training_receipt,())


def endpoint_roots(p,batch):
    return {m.AMBIENT:p['gate20_v1']/m.AMBIENT,m.D2:batch/m.D2}


def endpoint_receipt(f,args,p,root,arm):
    if arm==m.AMBIENT:
        m.require(root==p['gate20_v1']/m.AMBIENT,'Foreign Ambient endpoint mount')
        return m.archived_ambient(f,p)
    m.require(arm==m.D2,'Unknown continuation endpoint')
    return d2_receipt(f,args,root,arm)


def endpoint_identity(f,args,arm):
    if arm==m.AMBIENT:
        return dict(f['archived_ambient']['identity'],protocol=m.original.PROTOCOL)
    m.require(arm==m.D2,'Unknown continuation endpoint identity')
    return dict(commit=args.commit,freeze_sha256=args.freeze_sha256,
                authorization_sha256=args.authorization_sha256,protocol=m.PROTOCOL)


execute_held=overlay(held.execute,(
    ("roots={a:Path('/endpoints')/a for a in m.ARMS}","roots=endpoint_roots(p,Path('/endpoints'))"),
    ('witness=training_receipt(f,args,root,arm)','witness=endpoint_receipt(f,args,p,root,arm)'),
    ('optimizer_returns=0,primary_rays=0,checkpoint_loads=0)',
     'endpoint_origins={arm:endpoint_identity(f,args,arm) for arm in roots},\n'
     '           optimizer_returns=0,primary_rays=0,checkpoint_loads=0)'),
),endpoint_roots=endpoint_roots,endpoint_receipt=endpoint_receipt,endpoint_identity=endpoint_identity)


verify_held=overlay(held.verify,(
    ('    for arm in m.ARMS:',
     '    m.require(r["endpoint_origins"]=={arm:endpoint_identity(f,args,arm) for arm in m.ARMS},\n'
     '              "Held continuation endpoint provenance differs")\n'
     '    for arm,endpoint in endpoint_roots(p,batch).items():'),
    ("m.check(batch/arm/'recovery.json',r['endpoint_receipts'][arm])",
     "endpoint_receipt(f,args,p,endpoint,arm)\n"
     "        m.check(endpoint/'recovery.json',r['endpoint_receipts'][arm])"),
),endpoint_roots=endpoint_roots,endpoint_receipt=endpoint_receipt,endpoint_identity=endpoint_identity)


verify_d2=overlay(analysis.verify_training,(
    ("    root=batch/arm","    m.require(arm==m.D2,'Only new D2 can use continuation verification')\n    root=batch/arm"),
    ("r=held.training_receipt(f,args,root,arm)","r=d2_receipt(f,args,root,arm)"),
    ("dict(m.g16.SHADER,illumination_mode='learned_native')","f['active_shader']"),
),d2_receipt=d2_receipt)


def analysis_inputs(f,args,p,batch):
    """Hash only the files consumed by the final analysis."""
    roots=endpoint_roots(p,batch)
    receipts={arm:endpoint_receipt(f,args,p,path,arm) for arm,path in roots.items()}
    roots[m.KNOWN]=p['completed_g16']/m.KNOWN
    receipts[m.KNOWN]=m.gate19.archive_receipts(p)[0][m.KNOWN]
    paths=['training.jsonl']
    for step in m.STEPS:
        name=f'step-{step:05d}'
        paths.append(f'{name}/illumination.npz')
        for row in f['support']['cameras']:
            camera=row['camera']
            paths.extend((f'{name}/camera-{camera}/materials.npz',f'{name}/camera-{camera}-errors.npz'))
    for arm,root in roots.items():
        for name in paths:
            m.check(root/name,receipts[arm]['outputs'][name])
    return roots,receipts


compare=overlay(analysis.analyze,(
    ("    receipts={a:verify_training(f,args,p,batch,a)[0] for a in m.ARMS}\n"
     "    native=m.gate19.archive_receipts(p)[0]\n"
     "    receipts[m.KNOWN]=native[m.KNOWN]\n"
     "    independent_receipt=held.verify(f,args,p,batch)",
     "    roots,receipts=analysis_inputs(f,args,p,batch)\n"
     "    independent_receipt=verify_held(f,args,p,batch)"),
    ("    roots={**{a:batch/a for a in m.ARMS},m.KNOWN:p['completed_g16']/m.KNOWN}\n",""),
    ("support=f['support'],directional_support_sha256=f['directional_support_sha256']))",
     "support=f['support'],directional_support_sha256=f['directional_support_sha256'],\n"
     "        endpoint_origins=independent_receipt['endpoint_origins']))"),
    ("receipts={a:m.item(batch/a/'recovery.json') for a in m.ARMS},held_receipt=m.item(batch/'held/receipt.json'),",
     "receipts=independent_receipt['endpoint_receipts'],endpoint_origins=independent_receipt['endpoint_origins'],\n"
     "        held_receipt=m.item(batch/'held/receipt.json'),"),
),analysis_inputs=analysis_inputs,verify_held=verify_held)


main=overlay(v1.main,(
    ("    from experiments import analyze_bell_joint_gate20 as analysis\n"
     "    from experiments import bell_joint_held_gate20 as held\n",""),
    ("        m.archives(f,p)\n", "        m.archives(f,p)\n        m.archived_ambient(f,p,check_endpoint_files=True)\n"),
    ("        if args.phase in m.ARMS:\n", "        if args.phase==m.D2:\n"),
    ("            held.execute(f,args,p)","            execute_held(f,args,p)"),
    ("            analysis.analyze(f,args,p,batch)","            compare(f,args,p,batch)"),
    ("            if phase in m.ARMS:\n                analysis.verify_training(f,args,p,batch,phase)\n"
     "            else:\n                held.verify(f,args,p,batch)",
     "            if phase==m.D2:\n                verify_d2(f,args,p,batch,phase)\n"
     "            else:\n                verify_held(f,args,p,batch)"),
),execute_training=execute_training,execute_held=execute_held,compare=compare,
   verify_d2=verify_d2,verify_held=verify_held)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,v1.interrupted)
    main()
