import unittest

import cv2
import numpy as np

from experiments import smoothcylinder_stereo as s
from experiments.score_smoothcylinder_stereo import spatial


class StereoTests(unittest.TestCase):
    def test_native_pixel_centers_and_axial_roundtrip(self):
        k = np.array([[1500.,0,540], [0,1500.,540], [0,0,1.]])
        reduced = s.map_matrix(k)
        pixels = np.array([[0,0],[359,359],[179,180]])
        native = k.copy()
        native[:2,2] -= .5
        np.testing.assert_allclose(s.optical(reduced,pixels),s.optical(native,pixels*3+1))
        pose = np.column_stack((np.eye(3),[.02,0,1]))
        points = s.unproject(pose,reduced,pixels,np.array([1.5,2.,2.5]))
        back, z = s.project(pose,reduced,points)
        np.testing.assert_allclose(back,pixels,atol=1e-12)
        np.testing.assert_allclose(z,[1.5,2.,2.5])

    def test_subpixel_sweep_and_texture_abstention(self):
        cv2.setNumThreads(1)
        generator = np.random.default_rng(17)
        image = generator.uniform(.15,.85,(72,72)).astype(np.float32)
        image = cv2.blur(image,(3,3))
        image[:22,:22] = .5
        K = np.array([[100.,0,36],[0,100.,36],[0,0,1.]])
        pose = np.column_stack((np.eye(3),np.zeros(3)))
        src, poses = [], []
        for shift in (-.24,-.16,.20,.28):
            poses.append(np.column_stack((np.eye(3),[shift,0,0])))
            transform = np.array([[1.,0,50*shift],[0,1,0]])
            view = cv2.warpAffine(image,transform,(72,72))
            src.append(.8*view+.05)
        result = s.sweep(image,src,pose,poses,K,np.linspace(.38,.68,37))
        z = result['z'][20:-12,20:-12]
        good = z>0
        self.assertGreater(good.mean(),.8)
        self.assertLess(np.median(np.abs(z[good]-2)),.008)
        self.assertFalse(result['z'][5:13,5:13].any())

    def test_independent_depth_and_occluder_gate(self):
        K = np.array([[100.,0,16],[0,100.,16],[0,0,1.]])
        pose = np.column_stack((np.eye(3),np.zeros(3)))
        shifts = [-.24,-.20,.20,.24]
        other = [np.column_stack((np.eye(3),[x,0,0])) for x in shifts]
        good = np.full((33,33),2,np.float32)
        pairs = [(p,good) for p in other]
        result, counts = s.fuse(good,good,K,pose,pairs,pairs)
        self.assertGreater(counts['accepted'],500)
        self.assertEqual(result['z'][16,16],2)
        hidden = [(p,good*.8) for p in other]
        result,counts = s.fuse(good,good,K,pose,hidden,pairs)
        self.assertFalse(result['z'].any())
        self.assertGreater(counts['occluded_opposite_transfers'][1],0)
        self.assertFalse(s.fuse(good,good+.03,K,pose,pairs,pairs)[0]['z'].any())

    def test_spatial_gate_rejects_single_quadrant(self):
        rules=dict(grid=4,eligible_cell=16,occupied_cell=10,min_region_pixels=100,
                   min_coverage=.25,min_cell_coverage=.5)
        region=np.ones((40,40),bool)
        use=np.zeros_like(region)
        use[:20,:20]=True
        result=spatial(region,use,rules)
        self.assertEqual(result['accepted'],400)
        self.assertFalse(result['passed'])
        self.assertTrue(spatial(region,region,rules)['passed'])
