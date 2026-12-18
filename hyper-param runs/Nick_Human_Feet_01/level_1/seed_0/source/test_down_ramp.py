import unittest

import numpy as np

from .track import Track


class DownRampTests(unittest.TestCase):
    def test_platform_descent_and_ground(self):
        track = Track(dict(terrain=[dict(type='down_ramp', start=1, length=2, rise=.32)]), 8, 3)
        np.testing.assert_allclose(
            track.height(np.array([-1, 0, 1, 1.5, 2, 2.5, 3, 5]), 0),
            [.32, .32, .32, .24, .16, .08, 0, 0],
        )
        self.assertAlmostEqual(float(track.height(2, 0)), .16)
        self.assertEqual(float(track.height(0, 2)), 0)

    def test_requires_platform_and_positive_dimensions(self):
        for key in ('start', 'length', 'rise'):
            for value in (0, -1):
                feature = dict(type='down_ramp', start=1, length=2, rise=.32)
                feature[key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    Track(dict(terrain=[feature]), 8, 3)


if __name__ == '__main__':
    unittest.main()
