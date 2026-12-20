import unittest

import numpy as np

from .track import Track


class BlockWidthTests(unittest.TestCase):
    def make_track(self, **kwargs):
        feature = dict(type='block', start=4, length=.3, height=.5, **kwargs)
        return Track(dict(width=3, walls=1.5, terrain=[feature]), 10, 3)

    def test_centered_block_leaves_both_gaps_and_preserves_walls(self):
        track = self.make_track(width=1)
        np.testing.assert_allclose(
            track.height(4.1, [-1.6, -1, -.5, 0, .5, 1, 1.6]),
            [1.5, 0, .5, .5, .5, 0, 1.5],
        )
        np.testing.assert_allclose(track.height([3.9, 4, 4.3], 0), [0, .5, 0])

    def test_default_spans_track(self):
        np.testing.assert_allclose(self.make_track().height(4.1, [-1, 0, 1]), [.5, .5, .5])

    def test_gap_retains_underlying_ramp(self):
        track = Track(dict(terrain=[
            dict(type='ramp', start=1, length=2, rise=.32),
            dict(type='block', start=4, length=.3, height=.5, width=1),
        ]), 10, 3)
        np.testing.assert_allclose(track.height(4.1, [-1, 0, 1]), [.32, .5, .32])

    def test_invalid_width(self):
        for width in (0, -1, float('nan'), float('inf')):
            with self.subTest(width=width), self.assertRaises(ValueError):
                self.make_track(width=width)
