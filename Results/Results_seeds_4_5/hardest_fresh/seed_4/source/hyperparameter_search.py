"""Grid search PPO learning rate, batch size, and clip range.

Each trial is a single-track, multi-seed experiment with the same run artifacts,
learning curves, summaries, and optional videos as ``threshold_experiment``.
"""
import argparse
import copy
import csv
import itertools
import json
from pathlib import Path
import sys

from .settings import DEFAULT_CONFIG, load_config
from .progress import run_logged
from .threshold_experiment import report as report_trial

DEFAULT_OUTPUT = Path(__file__).parent / 'experiments' / 'ppo_grid_search'


def _values(value, cast, name):
    try:
        values = [cast(item.strip()) for item in value.split(',') if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f'invalid {name} list: {error}') from error
    if not values:
        raise argparse.ArgumentTypeError(f'{name} must contain at least one value')
    return values


def prepare(output, config_path=DEFAULT_CONFIG, learning_rates=None, batch_sizes=None,
            clip_ranges=None, episodes=None, seeds=1, threshold=None):
    config = load_config(config_path)
    learning_rates = learning_rates or [config['ppo']['learning_rate']]
    batch_sizes = batch_sizes or [config['ppo']['batch_size']]
    clip_ranges = clip_ranges or [config['ppo']['clip_range']]
    budget = config['training']['episodes'] if episodes is None else episodes
    target = config['curriculum']['success_threshold'] if threshold is None else threshold
    if seeds < 1 or budget < 1 or not 0 < target <= 1:
        raise ValueError('Seeds/episodes must be positive and threshold must be in (0, 1].')
    if any(rate <= 0 for rate in learning_rates) or any(clip <= 0 for clip in clip_ranges):
        raise ValueError('Learning rates and clip ranges must be positive.')
    for batch in batch_sizes:
        if batch < 2 or not isinstance(batch, int) or config['ppo']['n_steps'] % batch:
            raise ValueError(f'Each batch size must be an integer >= 2 and divide n_steps={config["ppo"]["n_steps"]}.')

    output.mkdir(parents=True, exist_ok=False)
    (output / 'baseline.json').write_text(json.dumps(config, indent=2))
    seed_ids = list(range(config['training']['seed'], config['training']['seed'] + seeds))
    trials = []
    for index, (rate, batch, clip) in enumerate(itertools.product(learning_rates, batch_sizes, clip_ranges), 1):
        name = f'trial_{index:03d}'
        trial_config = copy.deepcopy(config)
        trial_config['ppo'].update(learning_rate=rate, batch_size=batch, clip_range=clip)
        trial_config['training']['episodes'] = budget
        trial_config['curriculum'].update(stages=config['curriculum']['stages'][:1], start_stage=0,
                                          replay_fraction=0.0, evaluate_earlier=False)
        trial = dict(name=name, learning_rate=rate, batch_size=batch, clip_range=clip)
        trials.append(trial)
        directory = output / name
        directory.mkdir()
        (directory / 'baseline.json').write_text(json.dumps(trial_config, indent=2))
        protocol = dict(seeds=seed_ids, episodes=budget, threshold=target, tail_fraction=.1,
                        threshold_rule='first evaluation success >= threshold',
                        hyperparameters={key: trial[key] for key in ('learning_rate', 'batch_size', 'clip_range')},
                        source_config=str(Path(config_path).resolve()))
        (directory / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        for seed in seed_ids:
            seed_config = copy.deepcopy(trial_config)
            seed_config['training']['seed'] = seed
            (directory / f'config_seed_{seed}.json').write_text(json.dumps(seed_config, indent=2))
    search = dict(seeds=seed_ids, episodes=budget, threshold=target,
                  objective='maximize final-10%-window success, then minimize its across-seed standard deviation; distance and reward break ties',
                  trials=trials)
    (output / 'search.json').write_text(json.dumps(search, indent=2))
    print(f'Prepared {len(trials)} trials × {seeds} seed(s) in {output}', flush=True)
    return search


def _make_video(directory, seed):
    code = run_logged([sys.executable, '-u', '-m', __package__, 'video', '--run',
                       str(directory / f'seed_{seed}'), '--output',
                       str(directory / f'seed_{seed}_video.mp4')],
                      directory / f'seed_{seed}_video.log', f'{directory.name} / seed {seed} / video')
    if code:
        print(f'Video export failed; inspect {directory}/seed_{seed}_video.log. Training remains saved.', flush=True)
    return code


def _aggregate(output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    search = json.loads((output / 'search.json').read_text())
    rows = []
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for trial in search['trials']:
        folder = output / trial['name']
        summary = json.loads((folder / 'summary.json').read_text())
        runrows = summary['seeds']
        tails = {metric: [r[f'tail_{metric}'] for r in runrows] for metric in ('success', 'distance', 'reward')}
        row = dict(trial=trial['name'], learning_rate=trial['learning_rate'], batch_size=trial['batch_size'],
                   clip_range=trial['clip_range'], mean_tail_success=float(np.mean(tails['success'])),
                   sd_tail_success=float(np.std(tails['success'], ddof=1)) if len(runrows) > 1 else 0.0,
                   mean_tail_distance=float(np.mean(tails['distance'])),
                   mean_tail_reward=float(np.mean(tails['reward'])))
        rows.append(row)
        protocol = json.loads((folder / 'protocol.json').read_text())
        label = f"lr={trial['learning_rate']:g}, batch={trial['batch_size']}, clip={trial['clip_range']:g}"
        for seed in protocol['seeds']:
            history = [json.loads(line) for line in (folder / f'seed_{seed}' / 'evaluations.jsonl').read_text().splitlines()]
            for ax, metric in zip(axes, ('success', 'distance', 'reward')):
                ax.step([r['training_episodes'] for r in history], [r['metrics'][metric] for r in history],
                        where='post', alpha=.7, label=label if seed == protocol['seeds'][0] else None)
                ax.set_ylabel(dict(success='Success rate', distance='Distance (m)', reward='Episode reward')[metric])
    rows.sort(key=lambda r: (-r['mean_tail_success'], r['sd_tail_success'], -r['mean_tail_distance'], -r['mean_tail_reward']))
    best = rows[0]
    search['ranking'] = rows
    search['best_trial'] = best['trial']
    (output / 'search.json').write_text(json.dumps(search, indent=2))
    with (output / 'search_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    axes[0].axhline(search['threshold'], color='red', linestyle='--', label='Success threshold')
    axes[0].legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel('Training episodes')
    fig.suptitle('PPO hyperparameter grid search (one curve per trial/seed)')
    fig.tight_layout()
    fig.savefig(output / 'learning_curves.png', dpi=160)
    plt.close(fig)
    print(f"Best trial: {best['trial']} (success={best['mean_tail_success']:.3f}, variability={best['sd_tail_success']:.3f})", flush=True)


def run(output, generate_videos=True):
    search = json.loads((output / 'search.json').read_text())
    for trial in search['trials']:
        directory = output / trial['name']
        for seed in search['seeds']:
            run_dir = directory / f'seed_{seed}'
            if run_dir.exists():
                raise ValueError(f'{run_dir} exists; prepare a fresh output directory (partial runs are not resumed).')
            command = [sys.executable, '-u', '-m', __package__, 'train', '--config',
                       str(directory / f'config_seed_{seed}.json'), '--run', str(run_dir)]
            code = run_logged(command, directory / f'seed_{seed}.log', f'{trial["name"]} / seed {seed}')
            if code:
                raise RuntimeError(f'Training failed; inspect {directory}/seed_{seed}.log')
            manifest = json.loads((run_dir / 'run.json').read_text())
            if manifest['status'] != 'completed' or manifest['completed_episodes'] != search['episodes']:
                raise RuntimeError(f'Training did not complete the requested budget: {run_dir}')
            if generate_videos:
                _make_video(directory, seed)
        report_trial(directory)
    _aggregate(output)


def report(output):
    search = json.loads((output / 'search.json').read_text())
    for trial in search['trials']:
        report_trial(output / trial['name'])
    _aggregate(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'report', 'videos'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--learning-rates', type=lambda v: _values(v, float, 'learning rates'))
    parser.add_argument('--batch-sizes', type=lambda v: _values(v, int, 'batch sizes'))
    parser.add_argument('--clip-ranges', type=lambda v: _values(v, float, 'clip ranges'))
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--no-videos', action='store_true', help='Skip video export after each training run')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output, args.config, args.learning_rates, args.batch_sizes, args.clip_ranges,
                args.episodes, args.seeds, args.threshold)
    elif args.command == 'run':
        run(args.output, not args.no_videos)
    elif args.command == 'report':
        report(args.output)
    else:
        search = json.loads((args.output / 'search.json').read_text())
        for trial in search['trials']:
            for seed in search['seeds']:
                _make_video(args.output / trial['name'], seed)


if __name__ == '__main__':
    main()
