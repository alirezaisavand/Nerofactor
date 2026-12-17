"""CPU contracts for depth and the actual generated Smoothcylinder launcher."""
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np

from experiments import run_smoothcylinder_transfer as transfer
from experiments.smoothcylinder_depth_score import depth_reference,metrics


class CylinderTest(unittest.TestCase):
    def test_reference_axial_plane(self):
        pose=np.column_stack((np.eye(3),np.zeros(3)))
        k=np.array([[100,0,5],[0,100,5],[0,0,1.]])
        raw=np.full((10,10),17476,dtype='u2')  # z = 2 exactly
        raw[:,0]=65535
        support,z,n,regions=depth_reference(raw,pose,k)
        np.testing.assert_allclose(z[support],2)
        np.testing.assert_allclose(n[5,5],[0,0,-1])
        self.assertTrue(np.isnan(n[5,1]).all())
        q=metrics((support,z,n),(support,z,n),regions)['all']
        self.assertEqual(q['IoU'],1.)
        self.assertEqual(q['angle']['max'],0.)

    def test_actual_generated_launch(self):
        body=transfer.launcher()
        subprocess.run(['bash','-n'],input=body,text=True,check=True)
        self.assertLess(body.index('launch T-A train'),body.index('launch N-A train'))
        self.assertEqual(body.count('launch T-A train'),1)
        self.assertEqual(body.count('launch N-A train'),1)
        plan=transfer.proposal()
        self.assertEqual(transfer.authorization(plan,'commit','digest')['ordered_phases'],
                         ['T-A/train','N-A/train','pair','N-A/evaluate','T-A/evaluate','verify'])
        self.assertEqual({a:v['features'] for a,v in plan['arms'].items()},{'N-A':72,'T-A':144})
        self.assertIn('for arm in N-A T-A;',body)
        self.assertNotIn('launch N-I train',body)
        self.assertNotIn('depth/',body)
        for arm in transfer.ARMS:
            fn=transfer.generated_train(arm)
            self.assertEqual(fn.__globals__['configuration'],transfer.configuration)
            self.assertTrue(any('geometry_witness' in getattr(x,'co_names',()) for x in fn.__code__.co_consts))
        self.assertEqual(transfer.native_entry().__name__,'native')

    def test_staged_view_inventory(self):
        g=transfer.g
        audit=g.read(transfer.ROOT/transfer.AUDIT)
        numeric,held=transfer.camera_transport(audit)
        self.assertEqual(set(held),{str(i) for i in transfer.pair.HELD})
        with TemporaryDirectory() as d:
            q=Path(d)
            (q/'sphere').mkdir()
            (q/'cameras.json').write_bytes(numeric)
            files={'cameras.json':g.item(q/'cameras.json')}
            for i in transfer.pair.FIT+transfer.pair.VAL:
                name=f'sphere/{i}.png'
                (q/name).touch()
                files[name]=g.item(q/name)
            kwargs=(q,files,transfer.sphere.SPLIT,files['cameras.json']['sha256'])
            self.assertEqual(len(transfer.sphere.validate(*kwargs)),90)
            (q/'depth.png').touch()
            with self.assertRaises(ValueError):
                transfer.sphere.validate(*kwargs)


if __name__=='__main__':
    unittest.main()
