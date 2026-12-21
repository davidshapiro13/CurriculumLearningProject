import unittest
from unittest.mock import patch
import numpy as np
from .settings import load_config
from .environment import RunningEnv

class FinishHoldTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.env = RunningEnv(self.config)
        self.env.reset(seed=0)

    def tearDown(self):
        self.env.close()

    def test_wait_success_retreat_and_reset(self):
        e=self.env
        with patch.object(e, 'fallen_body', return_value=None), patch.object(e, 'progress', return_value=100):
            self.assertEqual(e.outcome(), (None, False))
            e.data.time=.99
            self.assertFalse(e.outcome()[1])
            e.data.time=1.0
            self.assertTrue(e.outcome()[1])
        with patch.object(e, 'progress', return_value=0), patch.object(e, 'fallen_body', return_value=None):
            self.assertFalse(e.outcome()[1])
            self.assertIsNone(e.finish_crossed_at)
        e.reset(seed=0)
        self.assertIsNone(e.finish_crossed_at)

    def test_contact_and_tilt_penalties(self):
        e=self.env
        with patch.object(e, 'progress', return_value=100), patch.object(e, 'fallen_body', return_value=None):
            e.outcome()
        with patch.object(e, 'progress', return_value=100), patch.object(e, 'fallen_body', return_value='torso'):
            _, _, terminated, _, info=e.step(np.zeros(e.action_space.shape))
            self.assertTrue(terminated)
            self.assertFalse(info['success'])
            self.assertEqual(info['reward_terms']['finish'],0)
            self.assertEqual(info['reward_terms']['fall'],-self.config['rewards']['fall_penalty'])
        e.reset(seed=0)
        e.data.body('torso').xmat[8]=.5
        with patch.object(e, 'progress', return_value=100), patch.object(e, 'fallen_body', return_value=None):
            self.assertEqual(e.outcome(),('finish_posture',False))

    def test_legacy_config(self):
        self.env.task.pop('finish_hold_seconds')
        with patch.object(self.env,'progress',return_value=100), patch.object(self.env,'fallen_body',return_value=None):
            self.assertTrue(self.env.outcome()[1])

if __name__ == '__main__':
    unittest.main()
