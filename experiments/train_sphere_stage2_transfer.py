"""Numeric binding for the prospective Sphere Gate-23 Stage-II training freeze."""
import ast
from pathlib import Path

import numpy as np

from benchmarks import bell_practical_joint_gate23 as gate23
from benchmarks import sphere_pair as pair
from experiments import train_bell_practical_joint_gate23 as practical
from experiments.bell_tensor_gate16_v2 import replace

SIZE=270
VALIDATION=pair.VAL[0]
SPLITS={'fitting':list(pair.FIT),'validation':[VALIDATION],'held_out':[]}
PANEL=list(pair.FIT)+[VALIDATION]


def trainer_source():
    # The complete main optimization body is inherited, including initialization,
    # sampling, Adam, RGB, legacy regularization and diffuse-white. Only reports
    # use the retained validation camera instead of rendering the fitting pool.
    return replace(practical.trainer_source(),(
        ('                for camera,d in data.items():',
         '                for camera in splits["validation"]:\n                    d=data[camera]'),
        ("'validation' if camera==58", "'validation' if camera in splits['validation']"),
    ))


def optimizer_ast(source):
    code=ast.parse(source)
    target=ast.dump(ast.parse('range(10000)',mode='eval').body,include_attributes=False)
    loops=[n for n in ast.walk(code) if isinstance(n,ast.For)
           and ast.dump(n.iter,include_attributes=False)==target]
    gate23.require(len(loops)==1,'Expected exactly one fixed-budget optimizer loop')
    return ast.dump(loops[0],include_attributes=False)


def numeric_view(f,p,c):
    gate23.require(str(c) in f['splits']['train'] or c==VALIDATION,
                   'Held data must remain outside the Sphere optimizer worker')
    role='fitting' if str(c) in f['splits']['train'] else 'evaluation'
    name=f'{role}/{c}.npz'
    z=gate23.numeric(gate23.check(p['data']/name,f['data_files'][name]))
    ids=z['pixel_indices']
    gate23.require(set(z)==gate23.KEYS and ids.dtype==np.int64 and np.array_equal(ids,np.unique(ids))
                   and len(ids)==f['counts'][str(c)] and ((ids>=0)&(ids<SIZE**2)).all()
                   and all(z[k].shape==(len(ids),3) for k in gate23.KEYS-{'pixel_indices'})
                   and np.allclose(np.linalg.norm(z['normals'],axis=1),1,atol=2e-5,rtol=0)
                   and np.allclose(np.linalg.norm(z['outgoing'],axis=1),1,atol=2e-6,rtol=0)
                   and (z['linear_rgb']>=0).all()
                   and ((z['normals']*z['outgoing']).sum(1)>0).all(),'Invalid Sphere Stage-II receiver')
    name=f'rgb/{c}.npy'
    full=np.load(gate23.check(p['data']/name,f['data_files'][name]),allow_pickle=False)
    gate23.require(full.dtype==np.float64 and full.shape==(SIZE,SIZE,3) and np.isfinite(full).all()
                   and (full>=0).all() and np.array_equal(full.reshape(-1,3)[ids],z['linear_rgb']),
                   'Detached Sphere linear-RGB receiver')
    return dict(z,shader_valid=np.ones(len(ids),bool),hit_mask=np.isin(np.arange(SIZE**2),ids).reshape(SIZE,SIZE),
                full_linear_rgb=full.reshape(-1,3))


def fit_data(f,data):
    keys=('position','normals','outgoing','linear_rgb')
    pool={k:np.concatenate([data[int(i)][k] for i in f['splits']['train']]) for k in keys}
    gate23.require(set(map(str,data))==set(f['counts']) and len(pool['position'])==f['fitting_observations'],
                   'Sphere Stage-II inventory drift')
    return pool


def boundary_test():
    # A real generated trainer check, without model, GPU, light or checkpoint work.
    parent=practical.trainer_source()
    source=trainer_source()
    assert optimizer_ast(source)==optimizer_ast(parent)
    compile(source,'sphere-stage2-transfer-native','exec')
    assert 'for camera in splits["validation"]:' in source
    assert 'acquisition.check_learned_dispatch(shader)' in source
    return source




class Acquisition(practical.Acquisition):
    """Keep the Gate 23 trainer; bind only Sphere RGB and receiving geometry."""
    PANEL=PANEL
    SPLITS=SPLITS
    ADMISSION='researcher-admitted-Sphere-receiving-geometry'
    TARGET_KEYS=()

    def __init__(self,f,p,args,freeze_check):
        super().__init__(f,p,args)
        self.freeze=freeze_check

    def runtime(self,args):
        from experiments.bell_illumination_reference_gate15 import validate_runtime
        f,p=self.f,self.p
        gate23.require(set(p)=={'data','compatibility'},'Sphere fitter has a foreign input root')
        validate_runtime((args.authorization,*p.values()))
        gate23.verify_files(p['data'],f['data_files'])
        gate23.require({x.name for x in p['compatibility'].iterdir()}=={'public-admission.json','public-identity.json'},
                       'Only scalar compatibility evidence may enter the fitter')
        gate23.require(args.phase==gate23.ARM and self.kind==f['receiving_arm'] and not args.output.exists(),
                       'Fresh Sphere material history required')
        recipe=dict(f['recipe'],protocol=f['protocol'],geometry=f['receiving_arm'],
                    initial_sha256=args.initial_sha256,benchmark_generation_sha256=args.benchmark_sha256)
        self.anchors={}
        original=gate23.read(args.authorization)
        bound=original['receivers'][f['receiving_arm']]
        gate23.require(bound['dataset_sha256']==args.benchmark_sha256
                       and bound['geometry_admission_sha256']==f['geometry_admission']['sha256'],
                       'Foreign receiving dataset authorization')
        auth=dict(original,researcher_admitted_dataset=True,
                  benchmark_generation_sha256=bound['dataset_sha256'],
                  geometry_admission_sha256=bound['geometry_admission_sha256'])
        return dict(f,arm_training=recipe,tensor_training=dict(recipe,
                    arms=['D9-T','D9-C'],initialization_policy=f['initialization'],surface_q_enabled=False)),auth

    def dataset(self,f,root,admission,verification):
        gate23.require(root==self.p['data'] and admission==verification==root/'admission.json',
                       'Foreign Sphere acquisition binding')
        gate23.check(admission,f['data_files']['admission.json'])
        if self.record is not None:
            self.record.verify(f['index_sha256'])
            # Native finalization reauthenticates the original input files.
            gate23.verify_files(root,f['data_files'])
        return dict(freeze_sha256=f['reference_freeze_sha256']),{c:numeric_view(f,self.p,c) for c in self.PANEL}

    def fit_pool(self,data):
        from experiments.train_bell_dense_known_l2_v1 import RecordedPositions
        from experiments.train_bell_tensor_gate16 import TensorSamplingAudit
        gate23.require(self.record is None,'Sphere permits one fitting pool')
        pool=fit_data(self.f,data)
        self.record=RecordedPositions(pool['position'],self.args.output)
        self.sampling=TensorSamplingAudit(self.args.output,self.f['recipe']['representation']['training_tape_seed_offset'])
        for path in (self.record.path,self.sampling.path,self.sampling.gaussian):
            self.storage.file(path)
        return dict(pool,position=self.record)

    def compatibility_admitted(self,data,tensor,report):
        p=self.p['compatibility']
        public=gate23.read(gate23.check(p/'public-admission.json',gate23.read(p/'public-identity.json')))
        expected=dict(protocol=self.f['protocol'],phase='compatibility',receiving_arm=self.f['receiving_arm'],
                      commit=self.args.commit,freeze_sha256=self.args.freeze_sha256,
                      authorization_sha256=self.args.authorization_sha256)
        gate23.require(all(public.get(k)==v for k,v in expected.items()) and public['gate']['passed']
                       and public['gate']['precision_adequate'] and public['work']==self.f['compatibility_work'],
                       'Foreign Sphere compatibility admission')
        view=data[VALIDATION]
        pixels=np.asarray(self.f['compatibility_panel']['pixel_ids'])
        rows=np.searchsorted(view['pixel_indices'],pixels)
        np.testing.assert_array_equal(view['pixel_indices'][rows],pixels)
        report['native_reference_gate']=public['gate']
        report['compatibility_diffuse']=public['diffuse_witness']
        report['isolated_compatibility']=gate23.item(p/'public-admission.json')
        self.storage.json(self.args.output/'isolated-compatibility.json',public)
        return tuple(tensor(view[k][rows]) for k in ('position','normals','outgoing'))

    def save_light_witness(self,step,destination,shader,optimizer,state_hash,report):
        super().save_light_witness(step,destination,shader,optimizer,state_hash,report)
        report['receiving_arm']=self.f['receiving_arm']
        if step==10000:
            # Seal a numeric inference export from the certified endpoint.
            # The isolated held worker need not load a sixth checkpoint.
            values={name:v.detach().cpu().numpy() for name,v in shader.state_dict().items()}
            from experiments.bell_joint_held_gate20 import numeric_state_hash
            identity=state_hash(shader)
            gate23.require(numeric_state_hash(values)==identity,'Detached endpoint state export')
            self.save_npz(destination/'material-state.npz',**values)
            report['endpoint_numeric_state_sha256']=identity


def execute(f,args,p,freeze_check):
    """Entry point once the receiving inventory and compatibility are frozen."""
    from hashlib import sha256
    args.output=Path('/outputs')/gate23.ARM
    args.phase=gate23.ARM
    args.image_id=f['image']
    args.initial=p['data']/'initial/base.json'
    args.arm_initial=p['data']/'initial/ambient.json'
    args.oracle=args.benchmark=p['data']
    args.admission=args.verification=p['data']/'admission.json'
    args.initial_sha256=f['data_files']['initial/base.json']['sha256']
    args.benchmark_sha256=f['dataset_sha256']
    source=boundary_test()
    gate23.require(sha256(source.encode()).hexdigest()==f['trainer_sha256'],'Generated Sphere trainer differs')
    namespace=dict(__name__='sphere_stage2_native',__file__=str(gate23.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(source,'sphere-stage2-native','exec'),namespace)
    namespace.update(SHADER=gate23.original.g16.SHADER,POLICY=gate23.original.g13.POLICY,SIZE=SIZE)
    namespace['train'](args,acquisition=Acquisition(f,p,args,freeze_check))


if __name__=='__main__':
    from hashlib import sha256
    print(sha256(boundary_test().encode()).hexdigest())
