"""Knee shaping for the Homework 3 gait experiment."""
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from .settings import load_config
from .environment import RunningEnv
from .rewards_experiments import calculate_reward
from .train import train

CONFIG = Path(__file__).parent / 'experiments/walking_gait_knees.json'

class KneeGaitTests(unittest.TestCase):
    def test_reward_gates_alternation_and_disabled_baseline(self):
        config = load_config(CONFIG)
        states = []
        def capture(state, weights):
            states.append(state)
            return calculate_reward(state, weights)
        env = RunningEnv(config, reward_function=capture)
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs.shape, (378,))
            self.assertTrue(env.observation_space.contains(obs))
            env.step(np.zeros(17))
            s = dict(states[-1], phase=np.pi/2, knees=np.deg2rad([-10,-65]),
                     vx=1., fell=False, torso_up=1., height=1.4, dt=.015)
            w = config['rewards']
            total, terms = calculate_reward(s, w)
            self.assertAlmostEqual(terms['knees'], .45)
            baseline, base_terms = calculate_reward(s, dict(w, knee_weight=0))
            self.assertNotIn('knees', base_terms)
            self.assertAlmostEqual(total-baseline, .45)
            for change in [dict(fell=True), dict(vx=0), dict(vx=.3), dict(vx=-1)]:
                self.assertEqual(calculate_reward(dict(s, **change), w)[1]['knees'], 0)
            alternate = dict(s, phase=3*np.pi/2, knees=np.deg2rad([-65,-10]))
            self.assertAlmostEqual(calculate_reward(alternate,w)[1]['knees'], .45)
            for knees in [[-10,-10],[-65,-65],[-65,-10]]:
                self.assertLess(calculate_reward(dict(s,knees=np.deg2rad(knees)),w)[1]['knees'],.45)
        finally:
            env.close()

    def test_training_and_reload(self):
        from stable_baselines3 import PPO
        with tempfile.TemporaryDirectory() as directory:
            config=load_config(CONFIG)
            config['environment']['max_episode_steps']=20
            config['ppo'].update(n_steps=16,batch_size=8,n_epochs=1,hidden_layers=[16,16])
            config['training'].update(evaluation_episodes=1,evaluate_every_episodes=2)
            path=Path(directory)/'config.json'
            path.write_text(json.dumps(config))
            run=train(3,path,Path(directory)/'run')
            policy=PPO.load(run/'latest')
            self.assertGreater(policy._n_updates,0)
            env=RunningEnv(config)
            try:
                obs,_=env.reset(seed=0)
                action,_=policy.predict(obs)
                self.assertEqual(action.shape,(17,))
                self.assertTrue(np.isfinite(env.step(action)[1]))
            finally:
                env.close()
