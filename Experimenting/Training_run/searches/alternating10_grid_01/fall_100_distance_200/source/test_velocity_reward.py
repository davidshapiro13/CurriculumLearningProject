import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from .settings import load_config
from .environment import RunningEnv
from .rewards_velocity_tracking import calculate_reward
from .train import train
from .evaluation import saved_reward

CONFIG = Path(__file__).parent / 'experiments/velocity_tracking.json'

class VelocityRewardTests(unittest.TestCase):
    def test_tracking_penalties_and_dt(self):
        w = load_config(CONFIG)['rewards']
        s = dict(dt=.015, base_linear_velocity=[1,0,0], base_angular_velocity=[0,0,0],
                 joint_velocity=np.zeros(17), joint_acceleration=np.zeros(17), joint_torques=np.zeros(17),
                 action=np.zeros(17), previous_action=np.zeros(17), nonfoot_floor_contacts=0, landing_air_times=[])
        total, terms = calculate_reward(s,w)
        self.assertAlmostEqual(total,.0225)
        self.assertEqual(len(terms),9)
        self.assertAlmostEqual(calculate_reward(dict(s,dt=.03),w)[0],2*total)
        changed=dict(s,base_linear_velocity=[0,0,1],base_angular_velocity=[1,1,1],
                     joint_velocity=np.ones(17),joint_acceleration=np.ones(17),joint_torques=np.ones(17),
                     action=np.ones(17),nonfoot_floor_contacts=2,landing_air_times=[.7,.3])
        value,t=calculate_reward(changed,w)
        self.assertLess(value,total)
        self.assertAlmostEqual(t['feet_air_time'],0)
        for k in ['vertical_velocity','angular_velocity','joint_motion','joint_torques','action_rate','collisions']:
            self.assertLess(t[k],0)

    def test_simulation_snapshot_training(self):
        from stable_baselines3 import PPO
        c=load_config(CONFIG)
        env=RunningEnv(c)
        try:
            obs,_=env.reset(seed=0)
            self.assertEqual(obs.shape,(369,))
            self.assertTrue(env.observation_space.contains(obs))
            _,r,_,_,info=env.step(np.zeros(17))
            self.assertTrue(np.isfinite(r))
            self.assertEqual(len(info['reward_terms']),9)
        finally:env.close()
        with tempfile.TemporaryDirectory() as d:
            c['environment']['max_episode_steps']=20
            c['ppo'].update(n_steps=16,batch_size=8,n_epochs=1,hidden_layers=[16,16])
            c['training'].update(evaluation_episodes=1,evaluate_every_episodes=2)
            p=Path(d)/'config.json';p.write_text(json.dumps(c))
            run=train(3,p,Path(d)/'run')
            self.assertTrue((run/'rewards_velocity_tracking.py').exists())
            model=PPO.load(run/'latest')
            self.assertGreater(model._n_updates,0)
            env=RunningEnv(c,run/'model.xml',reward_function=saved_reward(run))
            try:
                obs,_=env.reset(seed=0)
                action,_=model.predict(obs)
                self.assertTrue(np.isfinite(env.step(action)[1]))
            finally:env.close()
