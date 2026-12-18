import json
from pathlib import Path
import tempfile
import unittest

from .threshold_experiment import prepare, report, seed_statistics
from .settings import DEFAULT_CONFIG, load_config


class ThresholdTests(unittest.TestCase):
    def test_crossing_and_tail(self):
        records = [dict(training_episodes=e, training_steps=e * 10,
                        metrics=dict(success=s, distance=d, reward=d))
                   for e, s, d in [(0, 0, 0), (50, .8, 12), (90, .6, 14), (100, 1, 20)]]
        result = seed_statistics(records, .8, 100, .1)
        self.assertEqual(result['threshold_steps'], 500)
        self.assertEqual(result['tail_distance'], 17)
        self.assertIsNone(seed_statistics(records[:3], .9, 100, .1)['threshold_steps'])

    def test_preparation_and_report(self):
        self.check_report(4)

    def test_single_seed_report(self):
        self.check_report(1)

    def check_report(self, seed_count):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'experiment'
            protocol = prepare(output, DEFAULT_CONFIG, episodes=100, seed_count=seed_count)
            original = load_config(DEFAULT_CONFIG)
            for seed in protocol['seeds']:
                config = load_config(output / f'config_seed_{seed}.json')
                self.assertEqual(config['rewards'], original['rewards'])
                self.assertEqual(len(config['curriculum']['stages']), 1)
                self.assertEqual(config['training']['seed'], seed)
                run = output / f'seed_{seed}'
                run.mkdir()
                (run / 'run.json').write_text(json.dumps(dict(status='completed', completed_episodes=100)))
                records = [dict(stage=0, training_episodes=e, training_steps=e * 10,
                                metrics=dict(success=.9 if seed != protocol['seeds'][0] and e else 0,
                                             distance=15, reward=100)) for e in (0, 90, 100)]
                (run / 'evaluations.jsonl').write_text('\n'.join(map(json.dumps, records)))
            report(output)
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(summary['reached_count'], seed_count - 1)
            if seed_count == 1:
                self.assertIsNone(summary['asymptotic_estimate']['distance']['sample_sd'])
                self.assertNotIn('NaN', (output / 'summary.json').read_text())
            self.assertIsNone(summary['mean_threshold_steps_all_runs'])
            self.assertEqual(summary['asymptotic_estimate']['distance']['mean'], 15)
            for name in ('learning_curves', 'time_to_threshold', 'asymptotic_performance'):
                self.assertGreater((output / f'{name}.png').stat().st_size, 1000)
            with self.assertRaises(FileExistsError):
                prepare(output, DEFAULT_CONFIG)


if __name__ == '__main__':
    unittest.main()
