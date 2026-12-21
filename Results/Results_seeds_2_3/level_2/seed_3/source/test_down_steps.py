import copy
import unittest
import numpy as np
from .settings import load_config
from .track import Track
from .environment import RunningEnv


class DownStepsTests(unittest.TestCase):
    def test_heights(self):
        track = Track(dict(terrain=[dict(type='down_steps', start=3, count=4, rise=.08, run=.5)]), 15, 3)
        np.testing.assert_allclose(track.height(np.array([-1, 0, 2.99, 3, 3.5, 4, 4.5, 8]), 0),
                                   [.32, .32, .32, .24, .16, .08, 0, 0])
        self.assertEqual(float(track.height(0, 2)), 0)

    def test_spawn_and_reset(self):
        config = load_config()
        config['curriculum'].update(stages=[dict(name='down', terrain=[dict(type='down_steps', start=3, count=4, rise=.08, run=.5)])], start_stage=0)
        flat = copy.deepcopy(config)
        flat['curriculum']['stages'] = [dict(name='flat')]
        env, base = RunningEnv(config), RunningEnv(flat)
        try:
            for _ in range(2):
                obs, _ = env.reset(seed=0)
                base.reset(seed=0)
                self.assertAlmostEqual(env.data.qpos[2] - base.data.qpos[2], .32)
                values = obs.values() if isinstance(obs, dict) else [obs]
                self.assertTrue(all(np.isfinite(v).all() for v in values))
                _, _, terminated, _, _ = env.step(np.zeros(env.action_space.shape))
                self.assertFalse(terminated)
        finally:
            env.close()
            base.close()


if __name__ == '__main__':
    unittest.main()
