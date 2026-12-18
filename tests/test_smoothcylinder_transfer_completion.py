"""Exercise the mixed historical/fresh execution bindings without neural work."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from experiments import recover_smoothcylinder_transfer as completion
from experiments import run_smoothcylinder_transfer as transfer


class CompletionTest(TestCase):
    def test_original_context_in_parent_wrapper(self):
        f=completion.g.read(transfer.ROOT/transfer.FREEZE)
        record=completion.g.read(transfer.ROOT/completion.ADMISSION)
        args=SimpleNamespace(**record['original'],arm='T-A')
        expected=transfer.context(f,args,'train')
        with patch.object(transfer.base,'context',transfer.context):
            self.assertEqual(transfer.base.context(f,args,'train'),expected)
        self.assertEqual(expected['features'],144)
        self.assertEqual(expected['commit'],record['original']['commit'])

    def test_generated_extract_and_original_receipt(self):
        plan=completion.proposal()
        dispatch=completion.native_entry()
        extract=completion.extractor()
        original=completion.original(plan)
        for arm in transfer.ARMS:
            args=SimpleNamespace(commit='new',freeze_sha256='new',authorization_sha256='new',arm=arm,phase='evaluate')
            self.assertEqual(dispatch.__globals__['g'].context(plan,args,'evaluate')['commit'],'new')
            self.assertEqual(extract.__globals__['b'].STEPS,completion.STEPS)
            self.assertEqual(extract.__globals__['adapter'].configuration,transfer.configuration)
            train=Path(plan['parent_root'])/arm/'train'
            expected=SimpleNamespace(**plan['original'],arm=arm)
            with patch.object(completion.os,'statvfs',return_value=SimpleNamespace(f_flag=os.ST_RDONLY)), \
                    patch.object(transfer,'finished',return_value={'verified':True}) as verify:
                result=extract.__globals__['b'].completed_training(plan,args,train)
                self.assertEqual(result,{'verified':True})
                verify.assert_called_once_with(original,expected,train)
        generated=completion.mesh_loader()
        self.assertEqual(generated.__globals__['b'].ARMS,transfer.ARMS)
        self.assertEqual(generated.__globals__['b'].context,completion.context)

    def test_launcher_and_authorization(self):
        body=completion.launcher()
        subprocess.run(['bash','-n'],input=body,text=True,check=True)
        self.assertNotIn('launch T-A train',body)
        self.assertNotIn('launch N-A train',body)
        self.assertNotIn('cpu_phase pair',body)
        self.assertIn('for arm in N-A T-A; do',body)
        self.assertIn('src='+str(transfer.OUTPUT)+'/$arm/train,dst=/inputs/training-result,readonly',body)
        plan=completion.proposal()
        auth=completion.authorization(plan,'new','digest')
        self.assertEqual(auth['owned_checkpoint_steps_per_arm'],[50000,150000,300000])
        self.assertEqual(auth['optimizer_updates'],0)
        self.assertEqual(auth['ordered_phases'],['N-A/evaluate','T-A/evaluate','verify'])
        old=completion.original(plan)
        self.assertEqual(plan['scoring'],old['scoring'])
        self.assertEqual(plan['assets'],old['assets'])
        self.assertEqual(plan['arms'],old['arms'])

    def test_generated_mesh_receipt_boundary(self):
        import numpy as np
        from experiments import score_sphere_nero as old
        from experiments.bell_geometry_gate11_evaluate import p as inherited
        from infrastructure.signatures import SignatureError

        plan=completion.proposal()
        args=SimpleNamespace(commit='new',freeze_sha256='new',authorization_sha256='new',arm='N-A')
        trained=completion.g.read(Path(plan['parent_root'])/'N-A/train/training.json')
        with TemporaryDirectory() as folder:
            root=Path(folder)
            target=root/'N-A/evaluate'
            target.mkdir(parents=True)
            row=dict(completion.context(plan,args,'evaluate'),status='complete',
                     cleanup_verified=True,checkpoint_loads=3,artifacts={},
                     training_receipt=completion.admission(plan)['measurements']['training']['N-A'],
                     steps=[dict(step=s,checkpoint=trained['endpoint_checkpoint'] if s==300000
                                 else trained['kept'][str(s)],network_sha256='wrong')
                            for s in completion.STEPS])
            completion.g.write(target/'evaluation.json',row)
            # The actual generated mesh reader reaches the archived receipt
            # and rejects an endpoint identity before inspecting any geometry.
            generated=completion.mesh_loader()
            with patch.object(np,'load',return_value=np.zeros((2,2,2))), \
                    patch.object(inherited.policy,'domain_cells',return_value=(None,None)):
                with self.assertRaisesRegex(SignatureError,'Detached captured endpoint'):
                    next(generated(plan,args,root))


if __name__=='__main__':
    main()
