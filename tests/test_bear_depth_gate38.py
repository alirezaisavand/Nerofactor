import unittest

import numpy as np

from audits import bear_depth_gate38 as audit
from experiments import prepare_bear_depth_gate38 as pilot
from infrastructure.stage_sources import ROOT


class BearDepthAudit(unittest.TestCase):
    def setUp(self):
        self.rules = audit.read(audit.PREPARATION/'sparse-admission-rules.json')
        self.intrinsic = np.array([[600.,0.,384.],[0.,600.,512.],[0.,0.,1.]])
        self.pose = np.repeat(np.c_[np.eye(3),np.zeros(3)][None],4,axis=0)
        self.pose[:,0,3] = [-.32,-.11,.13,.34]
        self.k = np.broadcast_to(self.intrinsic,(4,3,3))
        self.point = np.array([.12,-.09,.87])

    def test_recovers_front_point_from_fitting_rays(self):
        pixels,z = audit.project(self.point,self.pose,self.k)
        code, record = audit.screen_track(pixels,self.pose,self.k,self.rules)
        self.assertEqual(code,'passed')
        np.testing.assert_allclose(record['point'],self.point,rtol=0,atol=2e-14)
        np.testing.assert_allclose(record['z'],z,rtol=0,atol=2e-14)
        self.assertTrue((record['depth']>z).all())
        self.assertLess(record['max_loo_depth'],1e-12)

    def test_rejects_weak_baseline_and_pixel_outlier(self):
        near = self.pose.copy()
        near[:,0,3] *= .001
        pixels,_ = audit.project(self.point,near,self.k)
        self.assertEqual(audit.screen_track(pixels,near,self.k,self.rules)[0],'low_angle')
        pixels,_ = audit.project(self.point,self.pose,self.k)
        pixels[-1,0] += 10.
        self.assertEqual(audit.screen_track(pixels,self.pose,self.k,self.rules)[0],'reprojection_or_cheirality')

    def test_half_res_integer_mvs_matches_edge_origin_ray(self):
        k_map = pilot.stereo_matrix(self.intrinsic)
        pixels = np.array([[0,0],[49,162],[383,511]])
        z = np.array([1.,1.7,2.])
        full_edge_xy = 2*(pixels+.5)
        h = np.c_[full_edge_xy,np.ones(len(pixels))]
        q = np.linalg.solve(self.intrinsic,h.T).T
        np.testing.assert_allclose(pilot.ray_length(pixels,z,k_map),z*np.linalg.norm(q,axis=1),
                                   rtol=0,atol=1e-14)

    def test_fixed_proposal_and_fitting_only_source_partition(self):
        p = pilot.proposal()
        self.assertEqual(p,audit.read(ROOT/'docs/protocols/BEAR_FITTING_STEREO_GATE38_V1.proposal.json'))
        a,b = p['pools'].values()
        self.assertTrue(set(a['source_views']).isdisjoint(b['source_views']))
        nonfitting = {i for key,rows in audit.read(audit.FREEZE)['split'].items()
                      if key!='train' for _,i in rows}
        self.assertTrue(set(map(int,p['inputs'])).isdisjoint(nonfitting))
        for pool in (a,b):
            for row in pool['worklist']:
                self.assertEqual(len(set(row['sources'])),4)
                self.assertTrue(set(row['sources'])<=set(pool['source_views']))
                self.assertNotIn(row['camera'],row['sources'])
                self.assertTrue(set(row['sources']).isdisjoint(pool['targets']))
        work = p['work']
        self.assertEqual(work['depth_map_jobs'],2*sum(len(lane['worklist']) for lane in (a,b)))
        self.assertEqual(work['map_pixel_slots'],work['depth_map_jobs']*512*384)
        self.assertEqual(work['optimizer_updates'],0)


if __name__=='__main__':
    unittest.main()
