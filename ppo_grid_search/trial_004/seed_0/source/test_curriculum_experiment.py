import json
from pathlib import Path
import tempfile
import unittest

from .curriculum_experiment import prepare, run
from .settings import load_config


class CurriculumExperimentTests(unittest.TestCase):
    def test_two_level_training_transfer_and_fresh_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = load_config()
            config['curriculum']['stages'] = config['curriculum']['stages'][:2]
            config['environment']['max_episode_steps'] = 8
            config['ppo'].update(n_steps=8, batch_size=8, n_epochs=1, hidden_layers=[8])
            config['training'].update(evaluation_episodes=1, evaluate_every_episodes=2)
            path = root / 'config.json'
            path.write_text(json.dumps(config))
            output = root / 'experiment'
            protocol = prepare(output, path, episodes=4)
            self.assertEqual(len(protocol['seeds']), 1)
            self.assertEqual(protocol['phases'][1]['transfer_from'], 'level_0')
            self.assertIsNone(protocol['phases'][-1]['transfer_from'])
            run(output, generate_videos=False)
            for phase in protocol['phases']:
                folder = output / phase['name']
                manifest = json.loads((folder / 'seed_0' / 'run.json').read_text())
                self.assertEqual(manifest['completed_episodes'], 4)
                self.assertGreater(manifest['optimizer_epochs'], 0)
                self.assertEqual(manifest['checkpoint_selection'], 'distance')
                self.assertEqual(manifest['initialize_from'] is not None, phase['name'] == 'level_1')
                records = [json.loads(line) for line in (folder / 'seed_0' / 'evaluations.jsonl').read_text().splitlines()]
                best = json.loads((folder / 'seed_0' / 'best_metrics.json').read_text())
                self.assertEqual(best['metrics']['distance'], max(r['metrics']['distance'] for r in records))
                self.assertEqual(records[0]['training_steps'], 0)
                for name in ('asymptotic_performance', 'time_to_threshold'):
                    self.assertTrue((folder / f'{name}.png').exists())
            results = json.loads((output / 'comparison.json').read_text())['results']
            self.assertGreater(results[0]['pretraining_steps'], 0)
            self.assertEqual(results[1]['pretraining_steps'], 0)
            self.assertTrue((output / 'comparison_time_to_threshold.png').exists())
            self.assertTrue((output / 'results' / 'comparison_learning_curves.png').exists())
            self.assertTrue((output / 'results' / 'level_0' / 'learning_curves.png').exists())
            with self.assertRaises(ValueError):
                run(output, generate_videos=False)

    def test_multiple_seeds_preparation(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'experiment'
            protocol = prepare(output, episodes=5, seeds=3, baseline_episodes=40)
            self.assertEqual(protocol['seeds'], [0, 1, 2])
            config = json.loads((output / 'hardest_fresh' / 'config_seed_2.json').read_text())
            self.assertEqual(config['training']['seed'], 2)
            self.assertEqual(config['training']['episodes'], 40)
            level_config = json.loads((output / 'level_0' / 'config_seed_2.json').read_text())
            self.assertEqual(level_config['training']['episodes'], 5)
            self.assertEqual(len(config['curriculum']['stages']), 1)
            self.assertEqual(config['curriculum']['stages'][0], load_config()['curriculum']['stages'][-1])


if __name__ == '__main__':
    unittest.main()
