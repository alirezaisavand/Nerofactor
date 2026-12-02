"""Run the accepted Bell recipes with the original D2 directional light."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import signal
import sys
from textwrap import indent

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_joint_gate20 as m
from experiments import bell_geometry_tensor_gate19 as inherited
from experiments import bell_tensor_gate16_v2 as tensor
from experiments import train_bell_material_geometry_gate13_v3 as core
from experiments.bell_illumination_reference_gate15 import validate_runtime
from experiments.cat_confirmation_gate18 import completed_phase
from experiments.donut_reconstructed_geometry_v1 import interrupted

LEARNED_CALLBACK = 'donut-D2-native-directional-MLP-zero-indirect-v1'


def trainer_source(arm):
    m.require(arm in m.ARMS,'Unknown Gate 20 trainer arm')
    if arm==m.AMBIENT:
        code = inherited.trainer_source()
        light = 'rotated L2, Gate 19 O1-only FP64 validation probe'
    else:
        code = core.trainer_source()
        light = 'original Bell v3, accepted Gate 12 geometry-specific reference'
        start = '                if tensor_plan:\n                    u=tensor_math.frame(n)'
        end = "                captures.append(o['linear_rgb'].cpu().numpy())"
        m.require(code.count(start)==code.count(end)==1,'D2 admission forward changed')
        a,b = code.index(start),code.index(end)
        code = code[:a]+'                with acquisition.compatibility_diffuse(shader,draw,torch):\n'+indent(code[a:b],'    ')+code[b:]
        code = tensor.replace(code,(
            ('effective_shader=deepcopy(SHADER)','effective_shader=deepcopy(acquisition.active_shader)'),
            ('        coarse,reference=acquisition.compatibility_rgb(58,ix)',
             "        report['compatibility_diffuse']=acquisition.compatibility_witness(scope,first['pixel_indices'][ix])\n"
             '        coarse,reference=acquisition.compatibility_rgb(58,ix)'),
            ("                from benchmarks.bell_reference_e11 import environment\n"
             "                ENVIRONMENT=acquisition.illumination\n"
             "                truth_light=environment(tensor(directions),ENVIRONMENT).cpu().numpy()",
             '                truth_light=acquisition.illumination_reference(directions)'),
        ))
    return tensor.replace(code,(
        ("    probe_diffuse_white=known_l2 or args.phase in ('D3',*ABLATION_ARMS)",
         '    probe_diffuse_white=True'),
        ("native_tensor_default(torch),light_path('compatibility',32):",
         "native_tensor_default(torch),acquisition.compatibility_light(shader),light_path('compatibility',32):"),
        ('with evaluation_scope(shader,torch,np),torch.no_grad(),native_tensor_default(torch),acquisition.compatibility_light',
         'with evaluation_scope(shader,torch,np) as scope,torch.no_grad(),native_tensor_default(torch),acquisition.compatibility_light')
            if arm==m.D2 else
        ('        acquisition.activate_lights(shader,sibling)','        acquisition.check_construction_lights(shader,sibling)'),
        (repr(light),"'analytic L1, no-grad Oracle reference admission only'"),
        ("                    with light_path('illumination_map'):",
         "                    acquisition.check_learned_dispatch(shader)\n                    with light_path('illumination_map'):"),
        ("                preview=illumination_preview(destination/'illumination-preview.png',light)",
         "                acquisition.save_light_witness(step,destination,shader,optimizer,state_hash,report)\n"
         "                preview=illumination_preview(destination/'illumination-preview.png',light)"),
        ("tensor(pool['linear_components'][selected,2])","tensor(pool['linear_rgb'][selected])"),
        ("        def shade(p,wo,n,step,training,seed=None,export=False):",
         "        def shade(p,wo,n,step,training,seed=None,export=False):\n"
         "            acquisition.check_learned_dispatch(shader)"),
        ("        if known_audit:\n            report['known_lighting_audit']=",
         "        report['learned_control']=method\n"
         "        report['diffuse_white_in_objective']=include_diffuse_white\n"
         "        report.setdefault('optimization_terms',['RGB_loss','material_prior','diffuse_white_prior'])\n"
         "        if known_audit:\n            report['known_lighting_audit']="),
    ))


class Acquisition(inherited.Acquisition):
    freeze = staticmethod(m.freeze)
    # Preserve the historical construction signature. The scoped D2 callback
    # overrides analytic dispatch for optimization and all saved predictions.
    active_shader = dict(m.g16.SHADER,illumination_mode='learned_native')

    def runtime(self,args):
        f,p=self.f,self.p
        validate_runtime((args.authorization,*p.values()))
        m.require(self.kind=='oracle' and args.phase in m.ARMS and args.output==Path('/outputs')/args.phase
                  and not args.output.exists() and args.initial_sha256==f['base_initial']['sha256'],
                  'Fresh Gate 20 Oracle history required')
        self.reference,self.anchors,_=m.archives(f,p)
        arm=dict(f['arms'][args.phase],initial_sha256=args.initial_sha256,
                 benchmark_generation_sha256=m.g13.GENERATION)
        active=dict(f,arm_training=arm)
        if args.phase==m.AMBIENT:
            active['tensor_training']=dict(arm,arms=list(m.g16.pair.d9.ARMS),
                initialization_policy=m.g16.pair.INITIALIZATION,surface_q_enabled=False)
        return active,m.read(args.authorization)

    def dataset(self,f,root,admission,verification):
        m.require((root,admission,verification)==(self.p['oracle'],self.p['admission'],self.p['verification']),
                  'Gate 20 acquisition paths differ')
        if self.record is not None:
            self.record.verify(f['support']['photometric_index_sha256'])
        return m.gate19.dataset(f,self.p,'oracle',self.reference)

    def data_pixels(self,camera):
        return m.gate19.view(self.p,camera,'oracle')[0]['pixel_indices']

    def compatibility_rgb(self,camera,indices):
        m.require(camera==58 and self.data_pixels(camera)[indices].tolist()==self.f['compatibility_diffuse']['pixels'],
                  'Unexpected Gate 20 admission panel')
        return tensor.Acquisition.compatibility_rgb(self,camera,indices)

    def check_construction_lights(self,*models):
        for shader in models:
            if shader is not None:
                m.require(shader.cfg['known_environment']==m.g16.SHADER['known_environment']
                          and shader.cfg['outer_light_version']=='direction'
                          and shader.cfg['indirect_mode']=='zero_bounce_v1'
                          and shader._environment is None,'Gate 20 construction light changed')

    @contextmanager
    def compatibility_light(self,shader):
        self.check_construction_lights(shader)
        old=shader.cfg['known_environment']
        shader.cfg['known_environment']=self.illumination
        try:
            yield
        finally:
            shader.cfg['known_environment']=old
        self.check_construction_lights(shader)

    def check_learned_dispatch(self,shader):
        active=shader._environment
        m.require(active is not None and active[1]==LEARNED_CALLBACK
                  and shader.cfg['outer_light_version']=='direction'
                  and shader.cfg['indirect_mode']=='zero_bounce_v1'
                  and shader.cfg['known_environment']==m.g16.SHADER['known_environment'],
                  'Analytic or foreign lighting leaked into learned fitting/evaluation')

    def initial_identity(self,*args):
        result=core.Acquisition.initial_identity(self,*args)
        m.require(result==self.anchors[m.D2]['initial'],'Fresh D2 start differs from chart recipe anchor')
        return result

    def fit_pool(self,data):
        if self.args.phase==m.AMBIENT:
            pool=tensor.Acquisition.fit_pool(self,data)
        else:
            from experiments.train_bell_dense_known_l2_v1 import RecordedPositions
            from infrastructure.bell_material_pair_gate13 import SamplingAudit
            pool=m.g13.fit_pool(data)
            m.require(self.record is None and set(pool)==set(m.g13.FIT_KEYS),'Invalid D2 fitting pool')
            self.record=RecordedPositions(pool['position'],self.args.output)
            self.sampling=SamplingAudit(self.args.output,self.p['L0']/'sampling-tapes.jsonl')
            for path in (self.record.path,self.sampling.path):
                self.storage.file(path)
            pool['position']=self.record
        rgb=pool.pop('linear_components')[:,2].copy()
        return dict(pool,linear_rgb=rgb)

    @contextmanager
    def sampling_step(self,step,torch):
        if self.args.phase==m.AMBIENT:
            with tensor.Acquisition.sampling_step(self,step,torch):
                yield
        else:
            with core.Acquisition.sampling_step(self,step,torch):
                yield

    def save_light_witness(self,step,destination,shader,optimizer,state_hash,report):
        self.check_learned_dispatch(shader)
        outer=list(shader.outer_light.parameters())
        inner=list(shader.inner_light.parameters())
        group_ids={id(p) for group in optimizer.param_groups for p in group['params']}
        m.require(sum(p.numel() for p in outer)==m.LEARNED['active_parameters']
                  and all(p.requires_grad and id(p) in group_ids for p in outer)
                  and all(not p.requires_grad and p not in optimizer.state for p in inner),
                  'Incorrect trainable directional/indirect parameter set')
        m.require(all((p in optimizer.state)==(step>0) and
                      (step==0 or int(optimizer.state[p]['step'])==step) for p in outer),
                  'Learned illumination Adam state differs from update boundary')
        report.setdefault('learned_light_witnesses',[]).append(dict(
            step=step,outer_sha256=state_hash(shader.outer_light),inner_sha256=state_hash(shader.inner_light),
            outer_adam_updates=step,inner_adam_states=0))
        if step==10000:
            self.save_npz(destination/'outer-light-state.npz',
                          **{k:p.detach().cpu().numpy() for k,p in shader.outer_light.state_dict().items()})


def execute_training(f,args,p):
    args.output=Path('/outputs')/args.phase
    args.image_id=f['image']
    args.initial=p['initial']
    args.arm_initial=p[m.KNOWN] if args.phase==m.AMBIENT else args.initial
    args.oracle=args.benchmark=p['oracle']
    args.admission,args.verification=p['admission'],p['verification']
    args.initial_sha256,args.benchmark_sha256=f['base_initial']['sha256'],m.g13.GENERATION
    code=trainer_source(args.phase)
    m.require(sha256(code.encode()).hexdigest()==f['arms'][args.phase]['trainer_sha256'],'Gate 20 trainer differs')
    namespace=dict(__name__='gate20_native',__file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(code,'bell-joint-gate20-native','exec'),namespace)
    namespace.update(SHADER=m.g16.SHADER,POLICY=m.g13.POLICY)
    namespace['train'](args,acquisition=Acquisition(f,p,args))


def main():
    from experiments import analyze_bell_joint_gate20 as analysis
    from experiments import bell_joint_held_gate20 as held
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight',*m.PHASES,*(f'verify-{p}' for p in m.PHASES),'analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+flag,required=True)
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    args.freeze=m.ROOT/m.FREEZE
    f=m.freeze(args.freeze,args.freeze_sha256)
    batch=Path(f['host_output'])
    native=args.phase in m.PHASES
    if args.phase!='preflight':
        args.authorization=Path('/authorization.json') if native else batch/'authorization.json'
    m.require(args.authorization is not None and len(args.commit)==40
              and m.digest(args.authorization)==args.authorization_sha256
              and m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),
              'Exact separate Gate 20 approval required')
    p=m.paths(f,native)
    if native:
        validate_runtime((args.authorization,*p.values()))
    if args.phase=='preflight':
        m.require(batch.parent.is_dir() and not batch.exists(),'Fresh Gate 20 output required')
        m.g13.admit(p)
        m.archives(f,p)
        print(batch,f['image'],sep='\n')
        for key,value in p.items():
            print(f'{value}\t/inputs/{key}')
    elif native:
        if args.phase in m.ARMS:
            execute_training(f,args,p)
        else:
            held.execute(f,args,p)
    else:
        m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
                  and (batch/'image-id.txt').read_text().strip()==f['image'],'Foreign Gate 20 batch')
        if args.phase=='analyze':
            for phase in m.PHASES:
                completed_phase(batch,phase)
            analysis.analyze(f,args,p,batch)
        else:
            phase=args.phase[7:]
            completed_phase(batch,phase)
            if phase in m.ARMS:
                analysis.verify_training(f,args,p,batch,phase)
            else:
                held.verify(f,args,p,batch)
        print(f'Gate 20 {args.phase} complete')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted)
    main()
