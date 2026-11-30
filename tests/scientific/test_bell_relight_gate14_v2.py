"""The Gate 6 return layout at the real Gate 14 validation and replay seam."""
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import bell_relight_gate14 as base
from benchmarks import bell_relight_gate14_v2 as m


class CaptureAxes(unittest.TestCase):
    def test_gate6_role_major_capture_keeps_values_and_preserves_pairing(self):
        pixels = np.array([3,11,19])
        components = np.arange(54,dtype=np.float64).reshape(2,3,3,3) / 100
        components[:,:,2] = components[:,:,0] + components[:,:,1]

        def gate6_result(view, materials, rows, grid, tracer, torch, charge):
            return dict(pixels=pixels[rows], grid=np.array(grid),
                        components=components[:,rows], visibility=np.arange(len(rows), dtype=np.int64))

        rows = np.arange(len(pixels))
        raw = gate6_result(None, None, rows, m.BASE[0], None, None, None)
        with self.assertRaisesRegex(ValueError, 'Invalid Gate 14 quadrature capture'):
            base.validate_capture(raw, pixels, m.BASE[0])
        with patch.object(base, 'integrator', return_value=gate6_result):
            integrate = m.integrator()
        converted = integrate(None, None, rows, m.BASE[0], None, None, None)
        m.validate_capture(converted, pixels, m.BASE[0])
        for role in range(2):
            np.testing.assert_array_equal(converted['components'][:,role], components[role])
        np.testing.assert_array_equal(converted['visibility'], raw['visibility'])
        np.testing.assert_array_equal(converted['pixels'], raw['pixels'])

        camera = {'views': {geometry:{'pixel_indices':pixels} for geometry in m.GEOMETRIES}}

        def fetch(geometry, selection, grid, prefix):
            capture = integrate(None, None, selection['rows'], grid, None, None, None)
            m.validate_capture(capture, selection['pixels'], grid)
            return capture

        states, refined = m.solve_camera(camera, fetch, 0)
        self.assertEqual(refined, [])
        self.assertTrue(all(gate['passed'] for role in m.gates(states).values() for gate in role.values()))

    def test_one_point_refinement_and_unexpected_upstream_layout(self):
        sums = np.ones((2,1,3,3), dtype=np.float64)
        sums[:,:,2] = 2.
        raw = dict(pixels=np.array([42]), grid=np.array(1024), components=sums, visibility=np.array([17],dtype=np.int64))
        with patch.object(base, 'integrator', return_value=lambda *args:raw):
            integrate = m.integrator()
        v = integrate(None, None, np.array([0]), 1024, None, None, None)
        m.validate_capture(v, raw['pixels'], 1024)
        self.assertEqual(v['components'].shape, (1,2,3,3))
        raw['components'] = v['components']
        with self.assertRaisesRegex(ValueError, 'Unexpected Gate 6 role-major capture shape'):
            integrate(None, None, np.array([0]), 1024, None, None, None)


if __name__ == '__main__':
    unittest.main()
