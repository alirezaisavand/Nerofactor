"""CPU-only checks for the frozen continuation boundaries."""
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import sphere_native_continuation as p
from experiments import run_sphere_native_continuation as entry
from experiments import sphere_native_continuation_train as train
from experiments.sphere_native_continuation_tensor import principal
from experiments.sphere_native_continuation_score import decision


class ContinuationTest(unittest.TestCase):
    def test_generated_entries(self):
        for replay in (True,False):
            f=train.make_training({'files':{}},'I-A',replay,None)
            self.assertIn('ReplayComplete',f.__globals__)
            self.assertEqual(f.__globals__['g'].KEEP,() if replay else (150000,))
            self.assertEqual(f.__globals__['START'],50000)
        self.assertEqual(entry.native_entry().__name__,'native')

    def test_generated_scoring_boundary(self):
        import open3d
        from experiments import sphere_native_continuation_score as score
        original=score.bind_method

        class Reached(RuntimeError):
            pass

        def construct(fn,changes,**namespace):
            generated=original(fn,changes,**namespace)
            if fn is score.original.score_geometry:
                self.assertEqual(generated.__globals__['b'].STEPS,p.STEPS)
                self.assertNotIn('b',generated.__code__.co_varnames)
            return generated

        with TemporaryDirectory() as d:
            root=Path(d)/'original'
            root.mkdir()
            destination=Path(d)/'recovery'
            destination.mkdir()
            p.g.write(root/'training-comparison.json',{})
            for phase in p.PHASES[:-1]:
                path=root/(phase+'-exit-code.txt')
                path.parent.mkdir(exist_ok=True)
                path.write_text('0\n')
                if '/' in phase:
                    (root/(phase+'-container-absent.txt')).write_text('absent\n')
            f=p.proposal()
            f['scoring'].update(numpy=np.__version__,open3d=open3d.__version__)
            with patch.object(score,'pair',return_value={}),patch.object(score,'bind_method',construct), \
                    patch.object(score.original.os,'sched_getaffinity',return_value={0,1,2,3}), \
                    patch.object(score.original.gate,'check',side_effect=Reached):
                with self.assertRaises(Reached):
                    score.verify(f,None,root,destination=destination)
            self.assertTrue((destination/'analysis').is_dir())
            self.assertFalse((root/'analysis').exists())

    def test_rng_restore(self):
        import torch
        orig_py,orig_np,orig_torch=random.getstate(),np.random.get_state(),torch.get_rng_state()
        try:
            with TemporaryDirectory() as d:
                path=Path(d)
                a=torch.Generator().manual_seed(19).get_state()
                b=torch.Generator().manual_seed(20).get_state()
                n=np.random.RandomState(21).get_state()
                pstate=random.Random(22).getstate()
                np.savez(path/'continuation-rng.npz',cpu=a.numpy(),cuda=b.numpy(),numpy_keys=n[1])
                cuda=SimpleNamespace(get_rng_state=lambda:cuda.value,
                                     set_rng_state=lambda x:setattr(cuda,'value',x))
                mock=SimpleNamespace(from_numpy=torch.from_numpy,get_rng_state=torch.get_rng_state,
                                     set_rng_state=torch.set_rng_state,cuda=cuda)
                side=dict(python_rng=json.loads(json.dumps(pstate)),numpy_rng=dict(generator=n[0],
                          offset=n[2],gaussian_pending=n[3],gaussian=n[4]))
                train.restore_rng(mock,path,side,p.g.item(path/'continuation-rng.npz'))
                self.assertEqual(random.getstate(),pstate)
                self.assertTrue(np.array_equal(np.random.get_state()[1],n[1]))
                self.assertEqual(train.rng_state(mock),[hashlib.sha256(x.numpy()).hexdigest() for x in (a,b)])
        finally:
            random.setstate(orig_py)
            np.random.set_state(orig_np)
            torch.set_rng_state(orig_torch)

    def test_tensor_principal(self):
        q=np.array([[[.1,0],[0,.1]],[[.1,0],[0,.4]]])
        t=np.repeat(np.eye(3)[None,:,:2],2,axis=0)
        l,r,v,e=principal(q,t,.01)
        np.testing.assert_allclose(l,[[.1,.1],[.1,.4]])
        np.testing.assert_allclose(r,[1,2])
        np.testing.assert_allclose(abs(v[1]),[0,1,0])
        np.testing.assert_array_equal(e,[False,True])

    def test_saved_50k_metrics_through_final_rule(self):
        archive=p.g.read(p.ROOT/p.EVIDENCE)
        source=Path(archive['source'])/'analysis/verification.json'
        d=p.g.read(p.g.check(source,archive['files']['analysis/verification.json']))
        geometry={k.replace('50000',str(step)):v for step in p.STEPS
                  for k,v in d['geometry'].items()}
        f=p.proposal()
        result=decision(geometry,f['material_to_arm'],{'screen':f['screen']},d['reference']['diagonal'],0)
        self.assertEqual(result['status'],'promising')
        self.assertEqual(result['endpoint'],300000)


if __name__=='__main__':
    unittest.main()
