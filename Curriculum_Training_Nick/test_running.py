"""Run: python -m unittest Curriculum_Training_Nick.test_running"""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import mujoco
import numpy as np
from .environment import RunningEnv, TRACK_OBSERVATION_SIZE
from .evaluation import episode_score, policy_score, saved_reward
from .rewards import calculate_reward
from .settings import load_config, check_curriculum
from .track import Grid, Track
from .train import train


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.env = RunningEnv(self.config)
        self.env.reset(seed=1)
        self.addCleanup(self.env.close)

    def test_stock_model_and_reset(self):
        self.assertEqual(self.env.model.nu, 17)
        self.assertEqual(self.env.model.neq, 0)
        obs, _ = self.env.reset(seed=4)
        self.assertEqual(obs.shape, (348 + 4 + 17 + TRACK_OBSERVATION_SIZE,))
        self.env.step(np.zeros(17))
        repeated, _ = self.env.reset(seed=4)
        np.testing.assert_array_equal(obs, repeated)
        self.assertTrue(np.all(np.abs(self.env.data.qpos[:3] - self.env.model.qpos0[:3]) <= self.config['environment']['reset_noise']))
        self.assertIsNone(self.env.fallen_body())

    def test_contact_definition(self):
        floor = self.env.floor
        foot = self.env.model.geom('right_foot').id
        hand = self.env.model.geom('right_hand').id
        for pair, distance, fails in [((floor, foot), 0, False), ((foot, floor), -0.01, False),
                                       ((hand, floor), 0, True), ((floor, hand), -0.01, True),
                                       ((floor, hand), 0.001, False), ((foot, hand), -0.01, False)]:
            contact = SimpleNamespace(geom1=pair[0], geom2=pair[1], dist=distance)
            with patch.object(self.env, 'data', SimpleNamespace(ncon=1, contact=[contact])):
                self.assertEqual(self.env.fallen_body() is not None, fails)

    def test_finish_is_forward_displacement_not_sideways_or_path_length(self):
        self.env.data.qpos[1] += 21
        mujoco.mj_forward(self.env.model, self.env.data)
        self.assertFalse(self.env.outcome()[1])
        self.env.data.qpos[0] += 20.01
        mujoco.mj_forward(self.env.model, self.env.data)
        _, _, terminated, truncated, info = self.env.step(np.zeros(17))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info['success'])
        self.assertEqual(info['reward_terms']['finish'], 500)
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(17))

    def test_fall_overrides_simultaneous_finish(self):
        self.env.start[0] -= 21
        with patch.object(self.env, 'fallen_body', return_value='torso'):
            _, _, terminated, truncated, info = self.env.step(np.zeros(17))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info['end_reason'], 'fall')
        self.assertEqual(info['reward_terms']['fall'], -200)
        self.assertEqual(info['reward_terms']['finish'], 0)

    def test_short_contact_during_action(self):
        with patch.object(self.env, 'fallen_body', side_effect=[None, None, 'left_shin']):
            _, _, terminated, _, info = self.env.step(np.zeros(17))
        self.assertTrue(terminated)
        self.assertEqual(info['fallen_body'], 'left_shin')
        self.assertAlmostEqual(self.env.data.time, 2 * self.env.model.opt.timestep)

    def test_timeout_and_boundary_precedence(self):
        self.env.task['max_episode_steps'] = 2
        self.assertFalse(self.env.step(np.zeros(17))[3])
        self.assertTrue(self.env.step(np.zeros(17))[3])
        self.env.reset(seed=1)
        self.env.steps = 1
        with patch.object(self.env, 'fallen_body', return_value='torso'):
            _, _, terminated, truncated, _ = self.env.step(np.zeros(17))
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_control_mapping(self):
        for value, expected in [(-1, -0.4), (0, 0), (1, 0.4)]:
            self.env.reset(seed=1)
            self.env.step(np.full(17, value))
            np.testing.assert_allclose(self.env.data.ctrl, expected)


class TrainingTests(unittest.TestCase):
    def test_episode_budget_updates_and_saved_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config()
            config['environment']['max_episode_steps'] = 20
            config['ppo'].update(n_steps=16, batch_size=8, n_epochs=1, hidden_layers=[16, 16])
            config['training'].update(evaluation_episodes=1, evaluate_every_episodes=2)
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config))
            run = train(3, path, Path(directory) / 'run')
            manifest = json.loads((run / 'run.json').read_text())
            self.assertEqual(manifest['completed_episodes'], 3)
            self.assertEqual(manifest['training_steps'], 60)
            self.assertGreater(manifest['optimizer_epochs'], 0)
            with (run / 'episodes.csv').open() as output:
                self.assertEqual(len(list(csv.DictReader(output))), 3)
            self.assertTrue((run / 'best.zip').exists())
            self.assertTrue((run / 'best_normalization.pkl').exists())
            self.assertTrue(callable(saved_reward(run)))


class ForwardReachTests(unittest.TestCase):
    def test_reach_requires_upright_forward_motion_and_swing(self):
        from .rewards import forward_reach_reward
        weights = load_config()['rewards']
        foot = dict(ahead=.35, clearance=.1, relative_vx=1., contact=False)
        state = dict(fell=False, torso_up=1., height=1.4, vx=1., heading=1., swing_feet=[foot, foot])
        self.assertAlmostEqual(forward_reach_reward(state, weights), .5)
        for change in (dict(fell=True), dict(torso_up=.7), dict(vx=0.), dict(vx=-1.), dict(heading=-1.)):
            self.assertEqual(forward_reach_reward(dict(state, **change), weights), 0.)
        for change in (dict(contact=True), dict(clearance=.01), dict(relative_vx=0.), dict(ahead=-.1)):
            feet = [dict(foot, **change), dict(foot, **change)]
            self.assertEqual(forward_reach_reward(dict(state, swing_feet=feet), weights), 0.)

    def test_reach_caps_and_treats_both_sides_equally(self):
        from .rewards import forward_reach_reward
        weights = load_config()['rewards']
        swing = dict(ahead=.35, clearance=.1, relative_vx=1., contact=False)
        support = dict(swing, contact=True)
        state = dict(fell=False, torso_up=1., height=1.4, vx=1., heading=1., swing_feet=[swing, support])
        expected = forward_reach_reward(state, weights)
        self.assertAlmostEqual(expected, .25)
        self.assertEqual(forward_reach_reward(dict(state, swing_feet=[support, swing]), weights), expected)
        self.assertEqual(forward_reach_reward(dict(state, swing_feet=[dict(swing, ahead=2.), support]), weights), expected)


class TrackTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.env = RunningEnv(self.config)
        self.addCleanup(self.env.close)

    def stage(self, name):
        return [s.get('name') for s in self.config['curriculum']['stages']].index(name)

    def test_straight_track_measures_world_x_and_y(self):
        self.env.reset(seed=0, options={'stage': 0})
        s, lateral, tangent = self.env.track.locate([7.25, -0.4])
        self.assertAlmostEqual(s, 7.25)
        self.assertAlmostEqual(lateral, -0.4)
        np.testing.assert_allclose(tangent, [1, 0])

    def test_turn_geometry(self):
        track = Track(dict(path=[dict(straight=3), dict(turn=90, radius=10)]), 30, 3)
        end, tangent = track.pose_at(3 + np.pi / 2 * 10)
        np.testing.assert_allclose(end, [13, 10], atol=1e-4)
        np.testing.assert_allclose(tangent, [0, 1], atol=1e-3)
        s, lateral, _ = track.locate([13 - 0.5, 10])  # Half a meter left of the arc's end.
        self.assertAlmostEqual(s, 3 + np.pi * 5, delta=2e-3)  # 2 cm path pieces.
        self.assertAlmostEqual(lateral, 0.5, delta=1e-3)
        right = Track(dict(path=[dict(turn=-90, radius=10)]), 30, 3)
        np.testing.assert_allclose(right.pose_at(np.pi * 5)[0], [10, -10], atol=1e-4)

    def test_physics_terrain_matches_measured_ground(self):
        self.env.reset(seed=0, options={'stage': self.stage('steps')})
        geom = np.zeros(1, np.int32)
        for x, expected in [(5.9, 0.0), (6.2, 0.08), (6.7, 0.16), (7.7, 0.32), (11.5, 0.0)]:
            top = np.array([x, 0.3, 2.0])
            depth = mujoco.mj_ray(self.env.model, self.env.data, top, np.array([0, 0, -1.0]), None, 1, -1, geom)
            self.assertAlmostEqual(2.0 - depth, expected, places=6)
            self.assertAlmostEqual(float(self.env.ground_height(top[:2])), expected, places=6)

    def test_flat_stages_add_no_contacts(self):
        # Explicitly test the no-wall variant, rather than the walled defaults.
        for stage in self.config['curriculum']['stages']:
            stage['walls'] = 0.0
        self.env.tracks.clear()
        self.env.track_index = None
        self.env.reset(seed=0, options={'stage': self.stage('gentle_left')})
        for _ in range(30):
            self.env.step(np.zeros(17))
            touching = {int(c.geom1) for c in self.env.data.contact[:self.env.data.ncon]}
            touching |= {int(c.geom2) for c in self.env.data.contact[:self.env.data.ncon]}
            self.assertNotIn(self.env.terrain, touching)

    def test_touching_terrain_with_body_is_a_fall(self):
        hand = self.env.model.geom('right_hand').id
        foot = self.env.model.geom('right_foot').id
        for other, fails in ((hand, True), (foot, False)):
            contact = SimpleNamespace(geom1=self.env.terrain, geom2=other, dist=-0.001)
            with patch.object(self.env, 'data', SimpleNamespace(ncon=1, contact=[contact])):
                self.assertEqual(self.env.fallen_body() is not None, fails)

    def test_observation_size_is_identical_on_every_stage(self):
        shapes = {self.env.reset(seed=0, options={'stage': i})[0].shape
                  for i in range(len(self.config['curriculum']['stages']))}
        self.assertEqual(shapes, {self.env.observation_space.shape})

    def test_progress_follows_the_curve(self):
        self.env.reset(seed=0, options={'stage': self.stage('gentle_left')})
        point, tangent = self.env.track.pose_at(10.0)
        self.env.data.qpos[:2] += point - self.env.center()[:2]
        mujoco.mj_forward(self.env.model, self.env.data)
        self.assertAlmostEqual(self.env.progress(), 10.0 - self.env.start_progress, places=6)

    def test_replay_draws_earlier_stages(self):
        self.env.set_stage(2)
        self.env.curriculum = dict(self.env.curriculum, replay_fraction=0.5)
        drawn = {self.env.reset(seed=i)[1]['stage'] for i in range(40)}
        self.assertEqual(drawn, {0, 1, 2})
        self.env.curriculum = dict(self.env.curriculum, replay_fraction=0.0)
        self.assertEqual({self.env.reset(seed=i)[1]['stage'] for i in range(10)}, {2})
        with self.assertRaises(ValueError):
            self.env.set_stage(99)

    def test_bad_tracks_fail_when_config_loads(self):
        env = self.config['environment']
        for stage in (dict(bend=[]), dict(path=[dict(turn=30)]),
                      dict(terrain=[dict(type='stairs', start=1)]),
                      dict(terrain=[dict(type='block', start=30, length=1, height=0.1)]),  # Past finish.
                      dict(length=60, terrain=[dict(type='block', start=40, length=10, height=0.1)]),  # Off grid.
                      dict(terrain=[dict(type='block', start=5, length=1, height=2.0)])):  # Too tall.
            config = json.loads(json.dumps(self.config))
            config['curriculum']['stages'] = [stage]
            with self.assertRaises(ValueError, msg=stage):
                check_curriculum(config)
        self.assertEqual(Track(dict(), 20, 3).heightfield(Grid.from_config(env)).max(), 0)


class CurriculumTrainingTests(unittest.TestCase):
    def test_stages_advance_and_are_logged(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config()
            config['environment']['max_episode_steps'] = 20
            config['ppo'].update(n_steps=16, batch_size=8, n_epochs=1, hidden_layers=[16, 16])
            config['training'].update(evaluation_episodes=1, evaluate_every_episodes=2)
            config['curriculum'].update(advance='episodes', episodes_per_stage=1, replay_fraction=0.0)
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config))
            run = train(4, path, Path(directory) / 'run')
            manifest = json.loads((run / 'run.json').read_text())
            self.assertGreaterEqual(manifest['curriculum_stage'], 2)
            self.assertEqual([h['stage'] for h in manifest['stage_history']],
                             list(range(manifest['curriculum_stage'] + 1)))
            self.assertTrue((run / 'stage_0_final.zip').exists())
            with (run / 'episodes.csv').open() as output:
                stages = [int(row['stage']) for row in csv.DictReader(output)]
            self.assertEqual(stages[0], 0)
            self.assertGreater(max(stages), 0)
            evaluations = [json.loads(line) for line in (run / 'evaluations.jsonl').read_text().splitlines()]
            self.assertTrue(all('stage_metrics' in e for e in evaluations))



class WallTests(unittest.TestCase):
    def test_all_stages_have_walls(self):
        config = load_config()
        self.assertTrue(all(s['walls'] == 1.5 for s in config['curriculum']['stages']))
        for stage in config['curriculum']['stages']:
            track = Track(stage, config['environment']['finish_distance'], config['environment']['track_width'])
            self.assertAlmostEqual(float(track.height(1, track.width / 2 + .1)), 1.5)

    def test_wall_contact_includes_feet_but_not_center_floor(self):
        env = RunningEnv(load_config())
        try:
            env.reset(seed=0)
            foot = env.model.geom('right_foot').id
            contact = SimpleNamespace(geom1=env.terrain, geom2=foot, dist=-.001,
                                      pos=np.array([1., env.track.width / 2, .5]))
            with patch.object(env, 'data', SimpleNamespace(ncon=1, contact=[contact])):
                self.assertEqual(env.wall_contact_body(), 'right_foot')
                self.assertEqual(env.fallen_body(), 'right_foot')
                contact.dist = .001
                self.assertIsNone(env.wall_contact_body())
                contact.dist = -.001
                contact.pos[1] = 0
                self.assertIsNone(env.wall_contact_body())
                self.assertIsNone(env.fallen_body())
        finally:
            env.close()

    def test_wall_penalty_ends_episode_and_overrides_finish(self):
        config = load_config()
        env = RunningEnv(config)
        try:
            env.reset(seed=0)
            with patch.object(env, 'wall_contact_body', return_value='right_foot'), patch.object(env, 'progress', return_value=100):
                _, _, terminated, truncated, info = env.step(np.zeros(17))
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertTrue(info['wall_contact'])
            self.assertFalse(info['success'])
            self.assertEqual(info['reward_terms']['wall_contact'], -100)
            self.assertEqual(info['reward_terms']['fall'], -200)
            self.assertEqual(info['reward_terms']['finish'], 0)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
