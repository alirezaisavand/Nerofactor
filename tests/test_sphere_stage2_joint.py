"""Focused CPU-only checks for the generated receiving and held boundaries."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
import subprocess
from unittest.mock import patch

import numpy as np
import torch

from experiments import analyze_sphere_stage2_reference as reference
from experiments import analyze_sphere_stage2_joint as analysis
from experiments import sphere_stage2_joint_plan as plan
from experiments import sphere_stage2_held as held
from experiments import train_sphere_stage2_transfer as training
from infrastructure.signatures import SignatureError


class SphereStage2Test(TestCase):
    def test_generated_optimizer(self):
        source=training.boundary_test()
        self.assertEqual(training.optimizer_ast(source),training.optimizer_ast(training.practical.trainer_source()))
        self.assertIn('for camera in splits["validation"]:',source)
        self.assertNotIn('truth_light=acquisition.illumination_reference',source)
        self.assertEqual(plan.PHASES[:4],(('N-A','reference'),('N-A','compatibility'),('T-A','reference'),('T-A','compatibility')))

    def test_optimizer_ast_without_unparse(self):
        with patch.object(ast,'unparse',None,create=True):
            self.assertEqual(training.optimizer_ast(training.boundary_test()),
                             training.optimizer_ast(training.practical.trainer_source()))
            first='for step in range(10000):\n    update(step)\n'
            second='for step in range(10000):\n    update(step+1)\n'
            self.assertNotEqual(training.optimizer_ast(first),training.optimizer_ast(second))
            with self.assertRaises(SignatureError):
                training.optimizer_ast(first+first)
            with self.assertRaises(SignatureError):
                training.optimizer_ast(first.replace('10000','9999'))

    def test_numeric_view_and_fit(self):
        with TemporaryDirectory() as directory:
            root=Path(directory).resolve()
            (root/'fitting').mkdir();(root/'evaluation').mkdir();(root/'rgb').mkdir()
            fit=plan.pair.FIT[0]
            val=training.VALIDATION
            ids=np.array([0,269,270,270**2-1],dtype=np.int64)
            rgb=np.arange(270**2*3,dtype=np.float64).reshape(270,270,3)/270**2
            for c,role in ((fit,'fitting'),(val,'evaluation')):
                direction=np.tile([0.,0.,1.],(len(ids),1)).astype('f4')
                np.savez(root/role/f'{c}.npz',pixel_indices=ids,position=direction*.2,normals=direction,
                         outgoing=direction,linear_rgb=rgb.reshape(-1,3)[ids])
                np.save(root/'rgb'/f'{c}.npy',rgb,allow_pickle=False)
            f=dict(splits=dict(train=[str(fit)]),counts={str(c):len(ids) for c in (fit,val)},
                   fitting_observations=len(ids),data_files={p.relative_to(root).as_posix():plan.g.item(p)
                       for p in root.rglob('*') if p.is_file()})
            data={c:training.numeric_view(f,dict(data=root),c) for c in (fit,val)}
            pooled=training.fit_data(f,data)
            np.testing.assert_array_equal(pooled['linear_rgb'],rgb.reshape(-1,3)[ids])
            with self.assertRaises(SignatureError):
                training.numeric_view(f,dict(data=root),plan.pair.HELD[0])
            self.assertEqual(data[fit]['hit_mask'].shape,(270,270))

    def test_hdr_and_residual(self):
        rnd=np.random.default_rng(6033)
        hdr=rnd.random((5,9,3))
        d=rnd.normal(size=(100,3))
        for rotated in (False,True):
            a=held.hdr_lookup(torch,torch.from_numpy(hdr),torch.from_numpy(d),rotated).numpy()
            np.testing.assert_allclose(a,reference.lookup_numpy(hdr,d,rotated),atol=1e-12,rtol=0)
        residual=analysis.interactions(d,d*.5,d*-.25)
        self.assertLess(residual['closure'],1e-9)

    def test_actual_plan_staging(self):
        with TemporaryDirectory() as directory:
            root=Path(directory).resolve()/'reference'
            saved=root.parent/'audit'
            root.mkdir();saved.mkdir()
            inventories={}
            reference_plan=plan.g.read(reference.ref.FREEZE)
            plan.g.write(root/'freeze.json',reference_plan)
            plan.g.write(root/'reference-verification.json',dict(same_acquisition_RGB_admitted=True))
            np.save(saved/'hdr.npy',np.zeros((2,3,3),np.float32),allow_pickle=False)
            ids=np.arange(0,270**2,270,dtype=np.int64)[:24]
            for arm in plan.ARMS:
                base=root/'receivers'/arm
                worker=base/'worker';held_root=base/'held'
                counts={str(c):dict(admitted=24) for c in plan.pair.ALL}
                for folder in (worker,held_root):
                    (folder/'evaluation').mkdir(parents=True)
                for c in plan.pair.VAL:
                    np.savez(worker/'evaluation'/f'{c}.npz',pixel_indices=ids)
                for c in plan.pair.HELD:
                    np.savez(held_root/'evaluation'/f'{c}.npz',pixel_indices=ids)
                (worker/'mesh.ply').write_text('fixture')
                inventory=dict(mesh=plan.g.item(worker/'mesh.ply'),counts=counts,observations=24*len(plan.pair.FIT),
                               photometric_index_sha256='fixture',
                               worker_files={p.relative_to(worker).as_posix():plan.g.item(p) for p in worker.rglob('*') if p.is_file()},
                               held_files={p.relative_to(held_root).as_posix():plan.g.item(p) for p in held_root.rglob('*') if p.is_file()})
                inventories[arm]=inventory
                plan.g.write(base/'inventory.json',inventory)
            plan.g.write(root/'receiving-inventory.json',inventories)
            plan.g.write(saved/'radiometric-audit.json',dict(unseen_HDR_rotation_admitted=True,
                         component_closure_full_admitted=True,all_foreground_component_relative_L2_le_02=True))
            plan.g.write(saved/'seal.json',dict(source=str(root),original=reference.ORIGINAL,
                         radiometric_audit=plan.g.item(saved/'radiometric-audit.json'),
                         receiving_inventory=plan.g.item(root/'receiving-inventory.json'),
                         reference_verification=plan.g.item(root/'reference-verification.json')))
            plan.stage_inputs(root,saved)
            f=plan.proposal(root,saved)
            for arm in plan.ARMS:
                r=plan.receiver_plan(f,arm)
                self.assertEqual(r['fitting_observations'],24*89)
                self.assertEqual(r['training_work']['shader_calls'],10002+48)
                self.assertEqual(r['training_work']['shadow_rays'],(5120000+48+48*24)*1536)
                self.assertEqual(r['oracle_reference_generation'],arm=='N-A')
                self.assertEqual(len(r['compatibility_panel']['pixel_ids']),24)
                self.assertNotIn('held',str(r['data_root']))
            auth=plan.authorization(f,'fixture','freeze')
            self.assertEqual(auth['owned_CPU_checkpoint_roundtrips_per_arm'],5)
            self.assertEqual(auth['historical_checkpoint_reads'],0)

    def test_launcher_isolation(self):
        launcher=plan.ROOT/'experiments/sphere_stage2_joint_phases.sh'
        subprocess.run(['bash','-n',str(launcher)],check=True)
        source=launcher.read_text()
        fit=source.split('        Final-Ambient-Joint)',1)[1].split('        held)',1)[0]
        self.assertIn('output_root="$output/$arm/fitting-worker"',fit)
        self.assertIn('dst=/inputs/compatibility,readonly',fit)
        self.assertNotIn('/inputs/held',fit)
        self.assertNotIn('/inputs/reference',fit)
        self.assertIn('cleanup\n    name=',source)


def native_preflight(arm):
    """Exercise the real generated entry through read-only data and mesh admission.

    The preflight fixture deliberately has no approval and the geometry boundary
    stops before output creation, model construction or native renderer execution.
    The native CLI would reject this fixture as an execution authorization.
    """
    import sys
    import hashlib
    import open3d as o3d
    from experiments import run_sphere_stage2_joint as entry
    from experiments.score_sphere_nero import scene,cast
    from infrastructure.verified_ray_backend import load
    from infrastructure.stage_sources import activate,PINS,imported_sources

    assert not torch.cuda.is_available() and entry.training is training
    f=plan.g.read(plan.ROOT/plan.FREEZE)
    receiver=plan.receiver_plan(f,arm)
    assert hashlib.sha256(training.boundary_test().encode()).hexdigest()==f['trainer_sha256']
    print('Python',sys.version.split()[0],'Torch',torch.__version__,'NumPy',np.__version__,
          'Open3D',o3d.__version__,flush=True)
    print('ast.unparse exists:',hasattr(ast,'unparse'),'generated trainer:',f['trainer_sha256'],flush=True)
    args=SimpleNamespace(authorization=Path('/preflight/fixture.json'),commit='preflight-only',
                         freeze=plan.ROOT/plan.FREEZE,freeze_sha256=plan.g.digest(plan.ROOT/plan.FREEZE),
                         authorization_sha256='preflight-only')
    fixture=plan.g.read(args.authorization)
    assert fixture['preflight_only'] and 'approved' not in fixture
    assert fixture!=plan.authorization(f,args.commit,args.freeze_sha256)

    class GeometryAdmitted(Exception):
        pass

    original_dataset=training.Acquisition.dataset
    original_geometry=training.Acquisition.geometry
    def checked_dataset(self,*a):
        generation,data=original_dataset(self,*a)
        pool=training.fit_data(self.f,data)
        assert len(pool['position'])==receiver['fitting_observations']
        print(arm,'actual fitting observations',len(pool['position']),
              'validation',len(data[training.VALIDATION]['position']),flush=True)
        return generation,data

    def stop_after_geometry(self,*a):
        geometry,_,_=original_geometry(self,*a)
        assert geometry['vertices_native'].shape[1]==geometry['triangles'].shape[1]==3
        print(arm,'authenticated mesh',len(geometry['vertices_native']),len(geometry['triangles']),flush=True)
        raise GeometryAdmitted

    def forbidden(*a,**kw):
        raise AssertionError('Scientific execution forbidden during preflight')

    with patch.object(training.Acquisition,'dataset',checked_dataset), \
         patch.object(training.Acquisition,'geometry',stop_after_geometry), \
         patch.object(torch,'load',forbidden),patch.object(torch.optim.Adam,'step',forbidden):
        try:
            training.execute(receiver,args,dict(data=Path('/inputs/data'),compatibility=Path('/inputs/compatibility')),plan.frozen)
        except GeometryAdmitted:
            pass
        else:
            raise AssertionError('Generated trainer did not reach the guarded geometry boundary')
    assert not args.output.exists()
    print('Actual generated trainer stopped before output, native model and optimizer construction',flush=True)

    # Actual imported runtime dependencies, including the admitted extension.
    assert load('predicate_fp64',f['image'])==f['backend']
    root,_=activate('material',PINS['material'])
    import raytracing
    from network import field,renderer
    from train.lr_common_manager import WarmUpCosLR
    from scientific_variants.material_a_v1 import native_classes
    from scientific_variants.donut_tensor_shader_d8 import tensor_shader
    from scientific_variants.donut_tensor_initialization_d9 import weak_start_shader
    from infrastructure.material_recovery_e13_evaluation import native_tensor_default
    from infrastructure.sphere_replay import evaluation_scope
    from infrastructure.sphere_visuals import write_view
    from infrastructure.surface_q_regularization import gradient_diagnostics,legacy_energy_specular
    from experiments.bell_quadrature_e11e import controls,midpoint_grid,query_visibility,weighted_components
    from experiments.bell_highlight_pilot_e11d import kernel_axes
    assert hasattr(raytracing,'RayTracer') and hasattr(field,'MCShadingNetwork')
    assert hasattr(renderer,'NeROMaterialRenderer')
    print('Pinned material imports',len(imported_sources(root)),'and exact native backend verified',flush=True)

    # Three synthetic rays only, exercising the held Open3D API in this image.
    vertices=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
    faces=np.array([[0,1,2]],np.int32)
    db,keep=scene(o3d,vertices,faces,4)
    rays=np.array([[.2,.2,1,0,0,-1],[.3,.3,2,0,0,-1],[2,2,1,0,0,-1]],np.float32)
    depth,normals,_=cast(db,rays,o3d,4)
    assert keep.all() and np.isinf(depth[2])
    np.testing.assert_allclose(depth[:2],[1,2],atol=1e-6,rtol=0)
    np.testing.assert_allclose(normals[:2],[[0,0,1],[0,0,1]],atol=1e-6,rtol=0)
    print('Held Open3D API: 3 synthetic rays, expected hits, distances, normals and miss',flush=True)

    # Exercise the generated independent Oracle integration binding without
    # invoking quadrature, and the HDR lookup with the native Torch version.
    with patch.object(held.reference,'paired',return_value='binding-only') as paired:
        result=held.integrate_oracle(dict(pixel_indices=np.array([0])),{},None,torch,
                                     forbidden,forbidden,forbidden,0,0)
        assert result=='binding-only' and paired.call_count==1
    SphereStage2Test('test_hdr_and_residual').test_hdr_and_residual()
    print('Generated Oracle integration binding and native HDR lookup passed',flush=True)
    print('PASS: zero scientific rendering, checkpoint reads or optimizer updates',flush=True)


if __name__=='__main__':
    main()
