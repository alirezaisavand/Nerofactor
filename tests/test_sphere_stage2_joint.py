"""Focused CPU-only checks for the generated receiving and held boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
import subprocess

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


if __name__=='__main__':
    main()
