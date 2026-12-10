"""Real-object bindings for the accepted G and Ambient-Joint trainer functions."""
import ast
from contextlib import ExitStack
import inspect
from pathlib import Path
from types import SimpleNamespace

from infrastructure.signatures import require
from experiments.prepare_bear_gate31 import SIZE, TRAIN_ROLES, ImageAcquisition, staged_members

FIT_CAMERAS=86
VALIDATION_CAMERA='1484.jpg'
VALIDATION_ID=49
G_UPDATES=300000
A_UPDATES=10000
G_KEEP=(1000,15000,30000,50000,300000)
A_KEEP=(2000,4000,6000,8000,10000)
APPEARANCE_SIZE=(512,384)
MATERIAL_VALIDATION_SIZE=(256,192)


def geometry_train():
    """Rebind dimensions and input access only. The authoritative Trainer.run is unchanged."""
    from experiments import bell_geometry_gate10_train_v1 as original
    source=inspect.getsource(original.run)
    for before,after in (
        ('n.tbn==122*g.SIZE**2','n.tbn==FIT_CAMERAS*HEIGHT*WIDTH'),
        ('        original_test=n.test_step',"""        require(n.color_network.cfg['human_light'],'Bear native G requires its original human-light path')
        report['FG_texture']=FG_WITNESS(n.color_network,torch)
        CHECK_PLUGIN()
        original_test=n.test_step"""),
        ("train={k:122 for k in ('rgb','mask','K','pose')}",
         "train={k:FIT_CAMERAS for k in ('rgb','mask','K','pose')}"),
        ("'Unexpected G Bell training configuration'","'Unexpected Bear geometry training configuration'"),
    ):
        require(source.count(before)==1,'Detached G training wrapper')
        source=source.replace(before,after)
    return source


def run_geometry(out,source,plan,report,torch,cfg,budget,progress):
    """Run inside a future isolated native phase with its validated resource envelope."""
    from experiments import bell_geometry_gate10_train_v1 as original
    from experiments.bell_nero_gate29 import owned_checkpoint_read
    from experiments.bell_nero_gate29_train import texture_witness
    from scientific_variants.geometry_background_opacity_v1 import select
    from network import renderer
    from benchmarks.bell_nero_gate29 import check,item
    from infrastructure.stage_sources import ROOT

    root=Path('/inputs/training')
    data=staged_members(root,plan['acquisition_files'],TRAIN_ROLES,plan['split'])
    split={role:[n for n,_ in plan['split'][role]] for role in TRAIN_ROLES}
    require(len(split['train'])==FIT_CAMERAS and split['validation']==[VALIDATION_CAMERA],
            'Bear geometry split differs')
    bound=ImageAcquisition(root,data,plan['split'])
    rpath=out/'mask-components.jsonl'
    report['mask_forward_calls']=0
    report['checkpoint_loads']=0

    def mask_observer(step,fg,bg,total):
        import json
        require(step==report['mask_forward_calls'],'Unexpected geometry mask call order')
        report['mask_forward_calls']+=1
        if (step+1)%20==0:
            require(fg.isfinite().item() and bg.isfinite().item() and total.isfinite().item(),
                    'Nonfinite geometry mask objective')
            from network.loss import MaskLoss
            weight=float(MaskLoss(cfg).get_mask_weight(step))
            with rpath.open('a') as f:
                f.write(json.dumps(dict(step=step+1,weight=weight,foreground=float(fg),background=float(bg)))+'\n')

    def owned_checkpoint(path,step,network,torch,optimizer):
        require(step==1000 and path.is_file(),'Only fresh Bear lifecycle deserialization applies during training')
        report['checkpoint_window']=str(path)
        try:
            return original.own_checkpoint(path,step,network,torch,optimizer,expected=item(path))
        finally:
            del report['checkpoint_window']

    with ExitStack() as stack:
        def acquisition(bound_root,cameras,split_plan):
            require(bound_root==root and cameras is data and split_plan==split,'Unexpected G binder inputs')
            return bound

        bound.bind=lambda *parts:stack.enter_context(bound.bound(*parts))

        namespace=dict(vars(original),g=SimpleNamespace(STEP=G_UPDATES,CADENCE=1000,KEEP_STEPS=G_KEEP,
            SEED=6033,LIMITS=dict(best_saves_max=300,periodic_saves=300,validation_calls=300),
            read_staged=lambda f,root_path:data,item=item),
            Acquisition=acquisition,FIT_CAMERAS=FIT_CAMERAS,HEIGHT=SIZE[0],WIDTH=SIZE[1],
            own_checkpoint=owned_checkpoint,FG_WITNESS=texture_witness,
            CHECK_PLUGIN=lambda:check(out/'torch_extensions'/plan['plugin'],plan['jit_cache'][plan['plugin']]))
        code=compile(geometry_train(),str(ROOT/'experiments/bear_gate31_adapters.py'),'exec')
        exec(code,namespace)
        stack.enter_context(owned_checkpoint_read(torch,report))
        derivative=stack.enter_context(select(renderer,mask_observer))
        derivative.geometry_variant='G_background_opacity_Bear_reviewed_binary_v2'
        original_test=derivative.test_step

        def image_only_validation(self,index,step):
            outputs=original_test(self,index,step)
            del outputs['gt_depth'],outputs['gt_mask']
            return outputs

        derivative.test_step=image_only_validation
        namespace['run'](out,source,dict(plan,splits=split),report,torch,cfg,budget,progress)
    require(report['mask_forward_calls']==G_UPDATES and report['checkpoint_loads']==1,
            'Geometry objective inventory or natural lifecycle incomplete')


def material_train():
    """Compile the accepted Gate 23 material loop with validation-only rectangular exports."""
    from experiments.train_bell_practical_joint_gate23 import trainer_source
    original=trainer_source()
    output=original.replace('SIZE,SIZE','HEIGHT,WIDTH').replace('SIZE*SIZE','HEIGHT*WIDTH')
    for before,after in (
        ('for camera,d in data.items():','for camera in acquisition.PANEL:\n                    d=data[camera]'),
        ("if camera==58 else 'held_out'","if camera==VALIDATION_ID else 'held_out'"),
    ):
        require(output.count(before)==1,'Detached Gate 23 acquisition boundary')
        output=output.replace(before,after)
    require('SIZE' not in output.split('def evaluate(step):',1)[1].split('def work():',1)[0],
            'Square-raster allocation survived in Bear display path')
    def optimizer_loop(text):
        tree=ast.parse(text)
        return next(ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.For) and
                    isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and
                    n.iter.func.id=='range' and len(n.iter.args)==1 and getattr(n.iter.args[0],'value',None)==10000)
    require(optimizer_loop(original)==optimizer_loop(output),'Bear Ambient optimization AST differs')
    return output
