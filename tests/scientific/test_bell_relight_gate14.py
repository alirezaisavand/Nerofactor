"""CPU fixtures for pairing, quadrature replay and coverage."""
import unittest

import numpy as np

from benchmarks import bell_relight_gate14 as m
from experiments.analyze_bell_relight_gate14 import score, support


class RelightTest(unittest.TestCase):
    def setUp(self):
        self.camera = dict(views={geometry:dict(pixel_indices=np.array([3,11,19])) for geometry in m.GEOMETRIES})
        self.visits = []

    def fetch(self, geometry, selected, grid, prefix, *, unresolved=False):
        pixels = selected['pixels']
        self.visits.append((geometry,grid,prefix,pixels.tolist()))
        value = np.ones((len(pixels),2,3,3),np.float64)*.05
        if geometry == 'O1' and (grid==m.BASE[1] or (unresolved and grid==m.HIGH[1])):
            value[pixels==11,1,1] += .01
        value[:,:,2] = value[:,:,0]+value[:,:,1]
        data = dict(pixels=pixels,grid=np.array(grid),components=value,visibility=np.full(len(pixels),grid**2,np.int64))
        m.validate_capture(data,pixels,grid)
        return data

    def test_single_condition_failure_refines_both_shared_geometry_calls(self):
        states, done = m.solve_camera(self.camera,self.fetch,0)
        self.assertEqual(done,[11])
        self.assertEqual(len(self.visits),8)
        self.assertEqual([(g,n,p) for g,n,_,p in self.visits[4:]],
            [(g,n,[11]) for g in m.GEOMETRIES for n in m.HIGH])
        self.assertTrue(all(g['passed'] for role in m.gates(states).values() for g in role.values()))
        for geom in m.GEOMETRIES:
            np.testing.assert_array_equal(states[geom]['grids'][:,1],m.HIGH)

    def test_unresolved_high_resolution_stops_and_never_retries(self):
        with self.assertRaisesRegex(ValueError,'Refined component'):
            m.solve_camera(self.camera,lambda *args:self.fetch(*args,unresolved=True),0)
        self.assertEqual(len(self.visits),8)

    def test_total_refinement_ceiling_stops_before_any_further_capture(self):
        with self.assertRaisesRegex(ValueError,'refinement budget exhausted'):
            m.solve_camera(self.camera,self.fetch,m.MAX_TOTAL)
        self.assertEqual(len(self.visits),4)

    def test_corrupt_component_sum_is_rejected(self):
        selected = dict(pixels=np.array([3]))
        record = self.fetch('oracle',selected,m.BASE[0],'base')
        record['components'][0,1,2,0] += 1.
        with self.assertRaisesRegex(ValueError,'quadrature capture'):
            m.validate_capture(record,selected['pixels'],m.BASE[0])

    def test_cross_geometry_undefined_and_known_background(self):
        result = support(dict(oracle_hit=np.array([1,1,0,0,1],bool),
            O1_hit=np.array([1,0,1,0,1],bool), positive_pool=np.array([1,0,0,0,0],bool)))
        np.testing.assert_array_equal(result['known_cross_geometry'],[1,0,0,1,0])
        np.testing.assert_array_equal(result['unknown_oracle'],[0,1,0,0,1])
        np.testing.assert_array_equal(result['unknown_O1'],[0,0,1,0,1])
        self.assertEqual(result['missing_O1'].sum(),1)
        self.assertEqual(result['excess_O1'].sum(),1)

    def test_contrast_uncertainty_is_a_separate_two_grid_measure(self):
        result = score(np.ones((2,3)), np.ones((2,3))*1.1, np.array([True,False]), np.ones((2,3))*.001)
        self.assertAlmostEqual(result['relative_l2'],.1)
        self.assertAlmostEqual(result['two_grid_difference_rmse'],.001)
        self.assertEqual(result['count'],1)

    def test_work_charges_two_geometries_and_four_conditions(self):
        limits = m.work(19516,128)
        self.assertEqual(limits['shadow_directions'],14132183040)
        self.assertEqual(limits['BRDF_point_directions'],2*limits['shadow_directions'])
        self.assertEqual(limits['checkpoint_loads'],0)


if __name__ == '__main__':
    unittest.main()
