import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from threading import Barrier

from .curriculum_experiment import prepare, run
from .settings import load_config


class CurriculumExperimentTests(unittest.TestCase):
    def test_baseline_overlaps_curriculum(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            phases = [dict(name='level_0', track='straight', transfer_from=None),
                      dict(name='level_1', track='ramp', transfer_from='level_0'),
                      dict(name='hardest_fresh', track='ramp', transfer_from=None)]
            (output / 'protocol.json').write_text(json.dumps(dict(phases=phases, seeds=[4, 5])))
            barrier = Barrier(4, timeout=10)

            def fake_train(command, log, label):
                folder = Path(command[command.index('--run') + 1])
                phase = folder.parent.name
                if phase in ('level_0', 'hardest_fresh'):
                    self.assertNotIn('--initialize-from', command)
                    barrier.wait()  # All four processes must overlap.
                else:
                    source = Path(command[command.index('--initialize-from') + 1])
                    self.assertEqual(source, output / 'level_0' / folder.name)
                    self.assertTrue((source / 'run.json').exists())
                folder.mkdir(parents=True)
                (folder / 'run.json').write_text(json.dumps(dict(status='completed')))
                return 0

            def check_report(folder):
                for seed in (4, 5):
                    self.assertTrue((folder / f'seed_{seed}' / 'run.json').exists())

            with patch(__package__ + '.curriculum_experiment.run_logged', side_effect=fake_train) as train, \
                 patch(__package__ + '.curriculum_experiment.report_phase', side_effect=check_report) as report, \
                 patch(__package__ + '.curriculum_experiment.comparison') as comparison:
                run(output, workers=2, baseline_workers=2, generate_videos=False)
                self.assertEqual(train.call_count, 6)
                self.assertEqual(report.call_count, 3)
                comparison.assert_called_once_with(output)

    def test_parallel_seeds_transfer_and_reporting(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            phases = [dict(name='level_0', track='straight', transfer_from=None),
                      dict(name='level_1', track='ramp', transfer_from='level_0')]
            seeds = [2, 3]
            (output / 'protocol.json').write_text(json.dumps(dict(phases=phases, seeds=seeds)))
            for phase in phases:
                (output / phase['name']).mkdir()
            barrier = Barrier(2, timeout=10)

            def fake_train(command, log, label):
                folder = Path(command[command.index('--run') + 1])
                if folder.parent.name == 'level_1':
                    source = Path(command[command.index('--initialize-from') + 1])
                    self.assertEqual(source, output / 'level_0' / folder.name)
                    for seed in seeds:
                        self.assertTrue((output / 'level_0' / f'seed_{seed}' / 'run.json').exists())
                else:
                    self.assertNotIn('--initialize-from', command)
                barrier.wait()  # Fails if training is accidentally sequential.
                folder.mkdir()
                (folder / 'run.json').write_text(json.dumps(dict(status='completed')))
                return 0

            def check_report(folder):
                for seed in seeds:
                    self.assertTrue((folder / f'seed_{seed}' / 'run.json').exists())

            with patch(__package__ + '.curriculum_experiment.run_logged', side_effect=fake_train), \
                 patch(__package__ + '.curriculum_experiment.report_phase', side_effect=check_report) as report, \
                 patch(__package__ + '.curriculum_experiment.make_video') as video, \
                 patch(__package__ + '.curriculum_experiment.comparison') as comparison:
                run(output, workers=2)
                self.assertEqual(report.call_count, 2)
                self.assertEqual(video.call_count, 4)
                comparison.assert_called_once_with(output)

    def test_invalid_workers(self):
        with self.assertRaises(ValueError):
            run(Path('unused'), workers=0)

    def test_parallel_failure_stops_before_next_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            phases = [dict(name='level_0', track='straight', transfer_from=None),
                      dict(name='level_1', track='ramp', transfer_from='level_0')]
            (output / 'protocol.json').write_text(json.dumps(dict(phases=phases, seeds=[2, 3])))
            with patch(__package__ + '.curriculum_experiment.run_logged', return_value=1) as train, \
                 patch(__package__ + '.curriculum_experiment.report_phase') as report:
                with self.assertRaises(RuntimeError):
                    run(output, generate_videos=False, workers=2)
                for call in train.call_args_list:
                    self.assertEqual(call.args[1].parent.name, 'level_0')
                report.assert_not_called()

    def test_two_level_training_transfer_and_fresh_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = load_config()
            config['training']['seed'] = 0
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
            config_path = Path(temp) / 'config.json'
            base = load_config()
            base['training']['seed'] = 0
            config_path.write_text(json.dumps(base))
            protocol = prepare(output, config_path, episodes=5, seeds=3, baseline_episodes=40)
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
