"""Single acquisition and authenticated G lifecycle. No material optimizer."""
import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if __name__ == '__mp_main__':
    from infrastructure.bell_geometry_workers_v2 import bootstrap_geometry_worker
    bootstrap_geometry_worker()

from benchmarks import bell_practical_gate22 as b
from experiments import bell_geometry_gate11 as lifecycle
from experiments import bell_practical_acquisition_gate22 as acquisition
from experiments.bell_geometry_gate10_train_v1 import Acquisition
from experiments.donut_reconstructed_geometry_v1 import save

require = b.require


class ImagesOnly(Acquisition):
    def bind(self, database, renderer, train_dataset):
        super().bind(database, renderer, train_dataset)
        # The pinned test_step requests two arrays exclusively for unused output keys.
        # Remove those outputs. No depth files are synthesized or opened.
        parse = renderer.parse_database_name
        def image_database(*args):
            db = parse(*args)
            def absent_depth(camera):
                self.access('depth',camera)  # Count the 300 legacy validation requests.
                require(self.scope=='validation', 'Validation placeholder outside validation')
                return np.zeros((128,128),np.float32),np.zeros((128,128),bool)
            db.get_depth = absent_depth
            return db
        renderer.parse_database_name = train_dataset.parse_database_name = image_database


@contextmanager
def image_objective(renderer,observer):
    from scientific_variants.geometry_background_opacity_v1 import select
    with select(renderer,observer) as derivative:
        derivative.geometry_variant = b.VARIANT
        original = derivative.test_step
        def rgb_validation(self,index,step):
            outputs = original(self,index,step)
            del outputs['gt_depth'],outputs['gt_mask']
            return outputs
        derivative.test_step = rgb_validation
        yield derivative


def visibility(f, out, torch):
    from experiments.bell_quadrature_e11e import query_visibility
    from raytracing import RayTracer
    folder=out/'300000'
    models=[]
    for path in (Path('/inputs/oracle/mesh.ply'),folder/'candidate.ply'):
        v,t=b.light.parent.g.mesh_arrays(path)
        models.append(RayTracer(v.astype(np.float32),t.astype(np.int32)))
    j=np.arange(128)+.5
    z=1-2*j/128
    phi=j*np.pi*(3-np.sqrt(5))
    directions=np.stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z),axis=-1)
    diagnostics={}
    for c in f['splits']['validation']+f['splits']['held_view_nvs']:
        with np.load(folder/'rasters'/f'{c}.npz',allow_pickle=False) as a:
            valid=np.flatnonzero(a['valid'])
            if not len(valid):
                diagnostics[c]=dict(points=0,direction_pairs=0,above_both=0,horizon_disagreement=0,
                                    visibility_disagreement_above_both=0)
                continue
            ids=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]
            masks=[]; facing=[]
            for role,tracer in zip(('oracle','reconstructed'),models):
                pos=torch.from_numpy(a[role+'_position'][ids].copy()).cuda()
                wi=torch.from_numpy(np.tile(directions,(len(ids),1,1))).cuda()
                mask,_=query_visibility(torch,tracer,pos,wi)
                masks.append(mask.cpu().numpy())
                facing.append(a[role+'_normal'][ids]@directions.T>0)
            common=facing[0]&facing[1]
            diagnostics[c]=dict(points=len(ids),direction_pairs=common.size,above_both=int(common.sum()),
                horizon_disagreement=int(np.count_nonzero(facing[0]^facing[1])),
                visibility_disagreement_above_both=int(np.count_nonzero((masks[0]^masks[1])&common)))
            save(folder/f'incident-{c}.npz',dict(ids=ids,directions=directions,facing=np.stack(facing),
                                                   visible=np.stack(masks)))
    return diagnostics


def evaluate(f, prior, source, out, report, torch, budget, progress):
    from experiments.bell_geometry_gate11_evaluate import run
    run(f,prior,source,out,report,torch,budget,progress)
    with torch.no_grad():
        report['incident_visibility']=visibility(f,out,torch)
    progress()


def bindings(stack, f, args):
    # Bind only entry points in this fresh process. Original sources and tensor math stay pinned.
    for key,value in dict(PROTOCOL=b.PROTOCOL,VARIANT=b.VARIANT,freeze=b.plan,
                          authorization=b.authorization).items():
        stack.enter_context(patch.object(lifecycle.g,key,value))
    stack.enter_context(patch.object(lifecycle.training,'Acquisition',ImagesOnly))
    stack.enter_context(patch.object(lifecycle,'select',image_objective))
    stack.enter_context(patch.object(lifecycle,'evaluation',SimpleNamespace(run=evaluate)))


def verify(f,args,root):
    from experiments.bell_geometry_gate11_verify import verify as replay
    for phase in ('acquisition','train','evaluate'):
        require((root/f'{phase}-exit-code.txt').read_text().strip()=='0' and
                (root/f'{phase}-container-absent.txt').read_text().strip()=='absent','Incomplete host cleanup')
    training=lifecycle.completed_train(root/'train',f,args)
    r=b.read(root/'evaluate/evaluation.json')
    require(r['variant']==b.VARIANT and r['training_receipt']==b.item(root/'train/training.json') and
            len(r['incident_visibility'])==6,'Detached endpoint')
    analysis=root/'analysis'
    analysis.mkdir()
    # Retain Gate 11's numerical replay; identify the derived output with its producing recipe.
    write=b.write
    def write_verification(path,data):
        require(path==analysis/'verification.json','Unexpected geometry verifier output')
        write(path,dict(data,status='complete_verified_same_acquisition_geometry',
                        protocol=b.PROTOCOL,variant=b.VARIANT))
    with patch.object(b.geometry,'write',write_verification):
        replay(f,args,analysis,training)
    endpoint=r['steps'][-1]
    for c,record in r['incident_visibility'].items():
        with np.load(root/f'evaluate/300000/rasters/{c}.npz',allow_pickle=False) as z:
            valid=np.flatnonzero(z['valid'])
        if not len(valid):
            require(all(v==0 for v in record.values()),'Undefined incidence panel counted')
            continue
        with np.load(root/f'evaluate/300000/incident-{c}.npz',allow_pickle=False) as z:
            ids=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]
            above,visible=z['facing'],z['visible']
            require(above.dtype==visible.dtype==bool and above.shape==visible.shape==(2,len(ids),128)
                    and np.array_equal(ids,z['ids']) and z['directions'].shape==(128,3),'Incident panel replay differs')
            common=above[0]&above[1]
            require(record==dict(points=len(ids),direction_pairs=common.size,above_both=int(common.sum()),
                    horizon_disagreement=int((above[0]^above[1]).sum()),
                    visibility_disagreement_above_both=int(((visible[0]^visible[1])&common).sum())),
                    'Incident visibility count replay differs')
    eligible=all(v['passed'] for v in endpoint['views']) and endpoint['SDF_gate']['passed']
    support={}
    if eligible:
        from audits.bell_calibration_e11 import rays
        from benchmarks.bell_geometry_gate10_v1 import read_staged
        fit_dir=root/'joint-fitting'
        fit_dir.mkdir()
        records=b.read(b.check(root/'staged.json',b.read(root/'acquisition-verified.json')['training_manifest']))
        cameras=read_staged(dict(f,train_files=records),root/'training')
        images=b.read(root/'acquisition-verified.json')['files']
        for c in f['splits']['train']:
            _,directions=rays(*cameras[c],128,128)
            name=f'linear/{c}.npy'
            rgb=np.load(b.check(root/'acquisition'/name,images[name]),allow_pickle=False)
            with np.load(root/f'evaluate/300000/fitting/{c}.npz',allow_pickle=False) as z:
                obs=b.material_observations(z['hit'],z['position'],z['normal'],directions,rgb)
                save(fit_dir/f'{c}.npz',obs)
                support[c]=dict(eligible=len(obs['pixel_indices']),miss=int((~z['hit']).sum()),
                                nonpositive=int(z['hit'].sum())-len(obs['pixel_indices']),file=b.item(fit_dir/f'{c}.npz'))
        eligible=all(row['eligible']>0 for row in support.values())
    b.write(root/'handoff-review.json',dict(protocol=b.PROTOCOL,variant=b.VARIANT,step=300000,
        geometry_and_support_eligible=eligible,fitting_inventory=support,admitted=False,material_updates=0,source=args.commit,
        training=b.item(root/'train/training.json'),evaluation=b.item(root/'evaluate/evaluation.json'),
        verification=b.item(analysis/'verification.json'),acquisition=b.item(root/'acquisition-verified.json'),
        checkpoint=training['endpoint_checkpoint'],mesh=b.item(root/'evaluate/300000/candidate.ply'),
        incident_visibility=r['incident_visibility'],quality=f['quality']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['preflight','acquisition','stage','train','verify-train','evaluate','verify'])
    parser.add_argument('--authorization',type=Path)
    for name in ('commit','freeze-sha256','authorization-sha256'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    f=b.plan(args.freeze_sha256)
    root=Path(f['host_output'])
    native=args.phase in ('acquisition','train','evaluate')
    auth=Path('/authorization.json') if native else args.authorization or root/'authorization.json'
    with ExitStack() as stack:
        bindings(stack,f,args)
        lifecycle.approval(auth,f,args)
        if args.phase=='preflight':
            require(not root.exists(),'Fresh output required')
            for name,ident in f['jit_cache'].items():
                b.check(Path(f['jit_cache_root'])/name,ident)
            b.check(Path(f['outside_mask_path']),f['outside_mask'])
            for value in (root,f['image'],Path(f['acquisition'])/'geometry',f['reference_root'],
                          f['jit_cache_root'],f['outside_mask_path']):
                print(value)
        elif args.phase=='acquisition':
            acquisition.reference_images(f,args,Path('/outputs'))
        elif args.phase=='stage':
            acquisition.stage(f,args,root)
        elif args.phase in ('train','evaluate'):
            if args.phase=='train':
                f['train_files']=b.read(Path('/inputs/staged.json'))
                ids=f['splits']['train']+f['splits']['validation']
                require(set(f['train_files'])=={n for c in ids for n in (f'bell/{c}.png',f'bell/masks_train/{c}.png')},
                        'Geometry training mount contains foreign inputs')
            lifecycle.native(f,args)
        elif args.phase=='verify-train':
            lifecycle.completed_train(root/'train',f,args)
        else:
            verify(f,args,root)


if __name__=='__main__':
    main()
