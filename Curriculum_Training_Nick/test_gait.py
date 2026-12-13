import unittest
import numpy as np
from .rewards import gait_reference, gait_reward
from .settings import load_config

class GaitTests(unittest.TestCase):
    def setUp(self):
        self.w = load_config()['rewards']

    def test_phases(self):
        for phase, mask in [(0,[1,1]), (np.pi/2,[0,1]), (np.pi,[1,1]), (3*np.pi/2,[1,0]), (2*np.pi,[1,1])]:
            offsets, stance = gait_reference(phase, self.w)
            np.testing.assert_array_equal(stance, mask)
            np.testing.assert_allclose(offsets[stance], 0)

    def test_tracking_and_fixed_speed(self):
        offsets, stance = gait_reference(np.pi/2, self.w)
        state = dict(phase=np.pi/2, gait_default=np.zeros((2,2)), gait_positions=offsets,
                     gait_low=np.full((2,2),-2.), gait_high=np.zeros((2,2)),
                     foot_contacts=stance, fell=False, vx=self.w['target_speed'], vy=0.)
        terms = gait_reward(state,self.w)
        self.assertAlmostEqual(terms['joint_tracking'],1.5)
        self.assertEqual(terms['contact_pattern'],1.)
        self.assertEqual(terms['velocity_match'],0.)
        self.w['velocity_match_weight']=1.2
        self.assertAlmostEqual(gait_reward(state,self.w)['velocity_match'],1.2)
        self.assertLess(gait_reward(dict(state,vx=0.),self.w)['velocity_match'],1.2)
        self.assertEqual(gait_reward(dict(state,foot_contacts=~stance),self.w)['contact_pattern'],0.)
        self.assertLess(gait_reward(dict(state,gait_positions=np.zeros((2,2))),self.w)['joint_tracking'],1.5)
        self.assertTrue(all(v==0 for v in gait_reward(dict(state,fell=True),self.w).values()))
