"""Search setup/report checks for manual execution; no training is launched."""
import json
from pathlib import Path
import tempfile
import unittest
from .search_rounds import aggregate_seeds, combinations, report, save_json


class SearchRoundTests(unittest.TestCase):
    def test_exact_grids(self):
        self.assertEqual([len(list(combinations(n))) for n in range(1,5)], [16,16,16,16])
        first = list(combinations(1))
        self.assertEqual(first[0], dict(effort_cost=0, contact_cost=0))
        self.assertEqual(first[-1], dict(effort_cost=.5, contact_cost=.000001))
        self.assertEqual({c['fall_penalty'] for c in combinations(2)}, {100,200,500,1000})
        self.assertEqual({c['finish_bonus'] for c in combinations(2)}, {100,200,500,1000})
        self.assertEqual({c['wall_contact_penalty'] for c in combinations(3)}, {0,50,100,200})
        self.assertEqual({c['forward_velocity_weight'] for c in combinations(3)}, {.5,1.25,2.5,5})
        fourth = list(combinations(4))
        self.assertEqual({c['upright_weight'] for c in fourth}, {0,2,5,10})
        self.assertEqual({tuple(c[k] for k in ('torso_heading_weight','pelvis_heading_weight','foot_heading_weight')) for c in fourth},
                         {(0,0,0),(.25,.25,.1),(.5,.5,.25),(1,1,.5)})

    def test_seed_average_spread_and_incomplete_exclusion(self):
        rows = []
        for seed, speed in enumerate([1, 2, 3, 4]):
            rows.append(dict(combination='trial_01', seed=seed, run=f'seed_{seed}',
                status='completed', REWARD_EFFORT_COST=.1, mean_speed=speed,
                mean_distance=speed * 2, finish_rate=.5, fall_rate=.5,
                wall_hit_rate=0, mean_seconds=2, mean_steps=100))
        result = aggregate_seeds(rows, [0, 1, 2, 3])[0]
        self.assertEqual(result['mean_speed'], 2.5)
        self.assertEqual(result['mean_distance'], 5)
        self.assertAlmostEqual(result['speed_seed_std'], (5 / 3) ** .5)
        rows[-1]['status'] = 'failed'
        result = aggregate_seeds(rows, [0, 1, 2, 3])[0]
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['completed_seeds'], 3)
        self.assertIsNone(result['mean_speed'])

    def test_separate_speed_distance_winners_and_failed_trials(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            trials = [dict(name=name, changes=dict(effort_cost=.1,contact_cost=0), status='completed')
                      for name in ('fast','far')]
            trials.append(dict(name='failed', changes=dict(effort_cost=.2,contact_cost=0), status='failed'))
            save_json(folder/'round.json', dict(round=1,trials=trials))
            for name,speed,distance in [('fast',3,5),('far',1,20)]:
                run=folder/name;run.mkdir()
                metrics=dict(mean_speed=speed,mean_distance=distance,speed_std=0,distance_std=0,
                             finish_rate=float(name=='far'),fall_rate=float(name=='fast'),wall_hit_rate=0,
                             mean_seconds=distance/speed,mean_steps=100,successful_mean_speed=None)
                save_json(run/'search_result.json',dict(metrics=metrics,wall_seconds=1))
            text=report(folder)
            self.assertIn('BEST SPEED: fast',text)
            self.assertIn('BEST DISTANCE: far',text)
            winners=json.loads((folder/'winners.json').read_text())
            self.assertEqual(winners['speed'][0]['trial'],'fast')
            self.assertEqual(winners['distance'][0]['trial'],'far')
            self.assertTrue((folder/'summary.csv').exists())


if __name__ == '__main__':
    unittest.main()
