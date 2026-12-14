"""Footfall event and reward composition checks; no training."""
import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile
import json
import numpy as np
from .gait import FootfallTracker
from .environment import RunningEnv
from .settings import load_config
from .rewards_experiments import reward_2, experimental_gait_reward as reward_3


class GaitTests(unittest.TestCase):
    def setUp(self):
        self.tracker = FootfallTracker(.05, .1)
        self.positions = np.zeros(2)
        self.tracker.reset([True, True], self.positions)

    def land(self, foot, travel=.2, air=.06):
        contacts = np.ones(2, dtype=bool)
        contacts[foot] = False
        self.tracker.update(contacts, self.positions, air)
        self.positions[foot] += travel
        return self.tracker.update([True, True], self.positions, .003)

    def test_alternation_only_on_landings(self):
        self.assertEqual(self.land(0), 0)  # First establishes the sequence.
        self.assertEqual(self.land(1), 1)
        self.assertEqual(self.land(0), 1)
        self.assertEqual(self.land(0), 0)
        self.assertEqual(self.tracker.update([True, True], self.positions, .1), 0)

    def test_contact_chatter_backward_and_small_steps(self):
        self.land(0)
        self.assertEqual(self.land(1, air=.01), 0)
        self.assertEqual(self.land(1, travel=-.2), 0)
        self.assertEqual(self.land(1, travel=.01), 0)
        self.assertEqual(self.land(1), 1)

    def test_hops_and_reset(self):
        self.land(0)
        self.tracker.update([False, False], self.positions, .06)
        self.positions += .2
        self.assertEqual(self.tracker.update([True, True], self.positions, .003), 0)
        self.assertIsNone(self.tracker.last_foot)
        self.land(1)
        self.tracker.reset([True, True], self.positions)
        self.assertIsNone(self.tracker.last_foot)
        np.testing.assert_array_equal(self.tracker.air_time, [0, 0])
        self.assertEqual(self.land(0), 0)

    def test_reward_and_environment_inputs(self):
        cfg = load_config(Path(__file__).parent / 'experiments/walking_gait.json')
        states = []
        def capture(state, weights):
            states.append(state)
            return reward_3(state, weights)
        env = RunningEnv(cfg, reward_function=capture)
        try:
            obs, _ = env.reset(seed=42)
            self.assertEqual(obs.shape, (357,))
            env.step(np.zeros(17))
            s = dict(states[-1], vx=1., fell=False, alternating_footfalls=1,
                     foot_positions_x=[.6, 0.])
            baseline, original_terms = reward_2(s, cfg['rewards'])
            value, terms = reward_3(s, cfg['rewards'])
            self.assertAlmostEqual(value-baseline, 3.)
            self.assertEqual(terms['alternating_footfall'], 2.)
            self.assertEqual(reward_3(dict(s, foot_positions_x=[2., 0.]), cfg['rewards'])[1]['step_size'], 1.)
            self.assertEqual(reward_3(dict(s, foot_positions_x=[.3, 0.]), cfg['rewards'])[1]['step_size'], .5)
            with self.assertRaises(ValueError):
                reward_3(s, dict(cfg['rewards'], step_size_target=0))
            for key, term in original_terms.items():
                self.assertEqual(terms[key], term)
            for changes in [dict(fell=True), dict(vx=0), dict(vx=-1), dict(vx=.3)]:
                state = dict(s, **changes)
                self.assertEqual(reward_3(state, cfg['rewards'])[0],
                                 reward_2(state, cfg['rewards'])[0])
        finally:
            env.close()



class GaitIntegrationTests(unittest.TestCase):
    def config(self):
        return load_config(Path(__file__).parent / 'experiments/walking_gait.json')

    def test_episode_endings_and_physics_tracking(self):
        env = RunningEnv(self.config())
        try:
            env.reset(seed=0)
            env.start[0] -= 30
            with patch.object(env, 'fallen_body', return_value=None), patch.object(env.gait, 'update', wraps=env.gait.update) as update:
                env.steps = 1498
                _, _, terminated, truncated, _ = env.step(np.zeros(17))
                self.assertFalse(terminated or truncated)
                self.assertEqual(update.call_count, 5)
                _, _, terminated, truncated, info = env.step(np.zeros(17))
                self.assertFalse(terminated)
                self.assertTrue(truncated)
                self.assertEqual(info['end_reason'], 'timeout')
            env.reset(seed=0)
            env.steps = 1499
            with patch.object(env, 'fallen_body', return_value='torso'):
                _, _, terminated, truncated, info = env.step(np.zeros(17))
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(info['reward_terms']['fall'], -200)
                self.assertEqual(info['reward_terms']['step_size'], 0)
                self.assertNotIn('finish', info['reward_terms'])
        finally:
            env.close()

    def test_training_saved_policy_and_ranking(self):
        from .train import train
        from .evaluation import policy_score, evaluate, saved_reward
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
        self.assertGreater(policy_score(dict(reward=10, success=0, distance=0), 'reward'),
                           policy_score(dict(reward=5, success=1, distance=20), 'reward'))
        with tempfile.TemporaryDirectory() as directory:
            cfg = self.config()
            cfg['environment']['max_episode_steps'] = 20
            cfg['ppo'].update(n_steps=16, batch_size=8, n_epochs=1, hidden_layers=[16,16])
            cfg['training'].update(evaluation_episodes=1, evaluate_every_episodes=2)
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(cfg))
            run = train(3, path, Path(directory) / 'run')
            policy = PPO.load(run / 'latest')
            self.assertGreater(policy._n_updates, 0)
            self.assertEqual(policy.observation_space.shape, (357,))
            normalizer = VecNormalize.load(str(run / 'latest_normalization.pkl'), DummyVecEnv([lambda: RunningEnv(cfg)]))
            normalizer.training = False
            normalizer.norm_reward = False
            try:
                records = evaluate(policy, normalizer, cfg, run / 'model.xml', saved_reward(run), 1, 42)
                self.assertEqual(len(records), 1)
            finally:
                normalizer.close()


if __name__ == '__main__':
    unittest.main()
