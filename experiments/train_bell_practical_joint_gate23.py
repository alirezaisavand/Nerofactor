"""A geometry/RGB-only overlay of the accepted Gate 20 Ambient optimizer."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from benchmarks import bell_practical_joint_gate23 as m
from experiments import bell_joint_gate20 as parent
from experiments.bell_tensor_gate16_v2 import replace
from experiments.train_bell_tensor_gate16 import TensorSamplingAudit
from experiments.train_bell_dense_known_l2_v1 import RecordedPositions
from experiments.bell_illumination_reference_gate15 import validate_runtime


def trainer_source():
    code=parent.trainer_source(m.ARM)
    start=code.index('        # No training gradient or state update enters this independent parity gate.')
    end=code.index('        if heterogeneous:\n            pool=hetero.fit_pool(data)',start)
    code=code[:start]+"""        p,n,wo=acquisition.compatibility_admitted(data,tensor,report)
        progress()
"""+code[end:]
    code=replace(code,(
        ("schema_version=1,protocol=protocol,status='incomplete',arm=args.phase,","schema_version=1,protocol=protocol,status='incomplete',arm=args.phase,phase=args.phase,"),
        ("research_G_handoff_admitted=False", "research_G_handoff_admitted=True"),
        ("O1_handoff_sha256=auth['O1_handoff_sha256'],oracle_assisted_correspondence=True,heterogeneous_dataset=False",
         "geometry_admission_sha256=auth['geometry_admission_sha256'],oracle_assisted_correspondence=False,heterogeneous_dataset=False"),
        ("truth=d['full_linear_components'][:,2].copy()","truth=d['full_linear_rgb'].copy()"),
        ("                    if heterogeneous:\n                        errors,physical=hetero.point_errors(point_pred,{k:d[k][indices] for k in hetero.TARGET_KEYS})\n"
         "                    else:\n                        errors,physical=physical_errors(point_pred,{k:d[k][indices] for k in ('normals','axis','Q_world')})",
         "                    errors={}\n                    physical=dict(truth_comparison='deferred to isolated file-only evaluation')"),
        ("camera-%d-errors.npz","camera-%d-uncertainty.npz"),
        ("                if known_audit:\n                    metrics['illumination']['analytic_agreement'] = acquisition.audit_illumination(directions,light,truth_light)\n",""),
        ("                truth_light=acquisition.illumination_reference(directions)\n"
         "                acquisition.save_npz(destination/'illumination.npz',directions=directions,linear_RGB=light,known_linear_RGB=truth_light)",
         "                acquisition.save_npz(destination/'illumination.npz',directions=directions,linear_RGB=light)"),
        ("                    relative_L2=float(np.sqrt(((light-truth_light)**2*weight).sum()/max((truth_light**2*weight).sum(),1e-15))),\n",""),
        ("                    difference=arrays['linear_rgb'][mask]-arrays['linear_gt'][mask]",
         "                    full_difference=arrays['linear_rgb']-arrays['linear_gt']\n"
         "                    difference=arrays['linear_rgb'][mask]-arrays['linear_gt'][mask]"),
        ("                        RGB_linear_RMSE=float(np.sqrt(np.mean(difference**2)))",
         "                        full_raster_RGB_RMSE=float(np.sqrt(np.mean(full_difference**2))),full_raster_pixels=SIZE*SIZE,\n"
         "                        RGB_linear_RMSE=float(np.sqrt(np.mean(difference**2)))"),
    ))
    return code


class Acquisition(parent.Acquisition):
    freeze=staticmethod(m.frozen)
    ADMISSION='researcher-admitted-Gate22-L1-geometry'
    TARGET_KEYS=()

    def runtime(self,args):
        m.require(set(self.p)=={'data','compatibility'},'Truth root entered fitting worker')
        validate_runtime((args.authorization,*self.p.values()))
        m.verify_files(self.p['data'],self.f['data_files'])
        m.require({x.name for x in self.p['compatibility'].iterdir()}=={'public-admission.json','public-identity.json'},
                  'Only scalar isolated admission may enter fitting')
        m.require(args.phase==m.ARM and self.kind=='Gate22-L1' and not args.output.exists(),
                  'Fresh practical history required')
        recipe=dict(self.f['recipe'],protocol=m.PROTOCOL,geometry='Gate22-L1',
                    initial_sha256=args.initial_sha256,benchmark_generation_sha256=args.benchmark_sha256)
        self.anchors={}  # No oracle control enters the fitting adapter.
        return dict(self.f,arm_training=recipe,tensor_training=dict(recipe,
                    arms=['D9-T','D9-C'],initialization_policy=self.f['initialization'],surface_q_enabled=False)),m.read(args.authorization)

    def geometry(self,f,path):
        m.require(path==self.p['data'],'Explicit practical geometry root required')
        v,t=m.original.g13.g.mesh_arrays(m.check(path/'mesh.ply',f['data_files']['mesh.ply']))
        return dict(vertices_native=v,triangles=t),None,dict(mesh=f['data_files']['mesh.ply'])

    def dataset(self,f,root,admission,verification):
        m.require(root==self.p['data'] and admission==verification==self.p['data']/'admission.json',
                  'Foreign practical data binding')
        m.check(admission,f['data_files']['admission.json'])
        if self.record is not None:self.record.verify(f['index_sha256'])
        return dict(freeze_sha256=f['reference_freeze_sha256']),{int(c):m.view(f,self.p,int(c)) for c in f['panel']}

    def fit_pool(self,data):
        m.require(self.record is None,'Only one fitting pool permitted')
        pool=m.fit_pool(self.f,data)
        self.record=RecordedPositions(pool['position'],self.args.output)
        self.sampling=TensorSamplingAudit(self.args.output,self.f['recipe']['representation']['training_tape_seed_offset'])
        for path in (self.record.path,self.sampling.path,self.sampling.gaussian):self.storage.file(path)
        return dict(pool,position=self.record)

    def compatibility_admitted(self,data,tensor,report):
        receipt=m.read(m.check(self.p['compatibility']/'public-admission.json',
                              m.read(self.p['compatibility']/'public-identity.json')))
        m.require(receipt['protocol']==m.PROTOCOL and receipt['phase']=='compatibility' and receipt['commit']==self.args.commit and
                  receipt['freeze_sha256']==self.args.freeze_sha256 and
                  receipt['authorization_sha256']==self.args.authorization_sha256 and
                  receipt['gate']['passed'] and receipt['gate']['precision_adequate'] and
                  receipt['work']==self.f['compatibility_work'],'Foreign isolated compatibility admission')
        first=data[58];ids=np.asarray(self.f['compatibility_panel']['pixel_ids'])
        ix=np.searchsorted(first['pixel_indices'],ids)
        np.testing.assert_array_equal(first['pixel_indices'][ix],ids)
        report['native_reference_gate']=receipt['gate']
        report['compatibility_diffuse']=receipt['diffuse_witness']
        report['isolated_compatibility']=m.item(self.p['compatibility']/'public-admission.json')
        self.storage.json(self.args.output/'isolated-compatibility.json',receipt)
        return tuple(tensor(first[k][ix]) for k in ('position','normals','outgoing'))

    def illumination_reference(self,*args):
        raise ValueError('True illumination is unavailable in the practical fitting worker')

    def point_errors(self,*args):
        raise ValueError('Physical truth is unavailable in the practical fitting worker')

    def initial_identity(self,*args):
        raise ValueError('Use the generated trainer exact full-state initialization checks')


def execute(f,args,p):
    args.output=Path('/outputs')/m.ARM
    args.image_id=f['image'];args.initial=p['data']/'initial/base.json';args.arm_initial=p['data']/'initial/ambient.json'
    args.oracle=args.benchmark=p['data'];args.admission=args.verification=p['data']/'admission.json'
    args.initial_sha256=f['data_files']['initial/base.json']['sha256'];args.benchmark_sha256=f['dataset_sha256']
    source=trainer_source()
    m.require(sha256(source.encode()).hexdigest()==f['trainer_sha256'],'Practical trainer source changed')
    namespace=dict(__name__='gate23_native',__file__=str(m.ROOT/'experiments/donut_material_recovery_v1.py'))
    exec(compile(source,'bell-practical-joint-gate23-native','exec'),namespace)
    namespace.update(SHADER=m.original.g16.SHADER,POLICY=m.original.g13.POLICY)
    namespace['train'](args,acquisition=Acquisition(f,p,args))
