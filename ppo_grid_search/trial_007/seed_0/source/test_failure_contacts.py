import unittest
from unittest.mock import patch
from types import SimpleNamespace
from .settings import load_config
from .environment import RunningEnv


class FailureContactTests(unittest.TestCase):
    def test_ground_and_wall_rules(self):
        config = load_config()
        env = RunningEnv(config)
        try:
            env.reset(seed=0)
            for mode in ('non_foot', 'above_waist'):
                env.task['failure_contact_mode'] = mode
                for name in ('torso', 'right_upper_arm', 'left_lower_arm', 'lwaist', 'pelvis', 'right_thigh', 'left_shin', 'right_foot'):
                    body = env.model.body(name).id
                    upper = name in ('torso', 'right_upper_arm', 'left_lower_arm')
                    expected = upper if mode == 'above_waist' else name != 'right_foot'
                    with patch.object(env, 'ground_contacts', return_value={body}), patch.object(env, 'wall_contact_body', return_value=None):
                        self.assertEqual(env.fallen_body(), name if expected else None)
                    geom = next(i for i in range(env.model.ngeom) if env.model.geom_bodyid[i] == body)
                    point, tangent = env.track.pose_at(1.0)
                    import numpy as np
                    xy = point + np.array([-tangent[1], tangent[0]]) * (env.track.width / 2 + .05)
                    contact = SimpleNamespace(dist=-.001, geom1=env.terrain, geom2=geom, pos=[*xy, 0])
                    with patch.object(env, 'data', SimpleNamespace(ncon=1, contact=[contact])):
                        self.assertEqual(env.wall_contact_body(), name if (mode == 'non_foot' or upper) else None)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
