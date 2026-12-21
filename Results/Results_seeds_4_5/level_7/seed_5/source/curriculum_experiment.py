"""Fixed-budget curriculum transfers versus fresh hardest-track training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import shutil
from pathlib import Path
import sys

from .settings import DEFAULT_CONFIG, load_config
from .progress import run_logged
from .threshold_experiment import prepare as prepare_phase, report as report_phase

DEFAULT_OUTPUT = Path(__file__).parent / 'experiments' / 'comparison_01'


def prepare(output, config_path=DEFAULT_CONFIG, episodes=None, seeds=1, threshold=None, baseline_episodes=None):
    config = load_config(config_path)
    budget = config['training']['episodes'] if episodes is None else episodes
    target = config['curriculum']['success_threshold'] if threshold is None else threshold
    if seeds < 1 or budget < 1 or (baseline_episodes is not None and baseline_episodes < 1) or not 0 < target <= 1:
        raise ValueError('Positive seeds/episodes and threshold in (0, 1] required')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'baseline.json').write_text(json.dumps(config, indent=2))
    phases = []
    stages = config['curriculum']['stages']
    for index, stage in enumerate(stages):
        phases.append(dict(name=f'level_{index}', stage_index=index, track=stage.get('name', str(index)),
                           transfer_from=f'level_{index - 1}' if index else None))
    phases.append(dict(name='hardest_fresh', stage_index=len(stages) - 1,
                       track=phases[-1]['track'], transfer_from=None))
    for phase in phases:
        selected = copy.deepcopy(config)
        selected['curriculum'].update(stages=[stages[phase['stage_index']]], start_stage=0)
        path = output / f'{phase["name"]}_config.json'
        path.write_text(json.dumps(selected, indent=2))
        phase_budget = baseline_episodes if phase['name'] == 'hardest_fresh' and baseline_episodes is not None else budget
        prepare_phase(output / phase['name'], path, phase_budget, target, seeds)
    protocol = dict(phases=phases, seeds=list(range(config['training']['seed'], config['training']['seed'] + seeds)),
                    episodes_per_phase=budget, threshold=target, tail_fraction=.1,
                    transfer='best evaluation mean distance; earliest checkpoint wins ties; PPO and normalization retained',
                    progression='fixed episode budget per level, regardless of success',
                    baseline_episodes=baseline_episodes or budget,
                    comparison=('equal hardest-stage episode budget; curriculum includes additional pretraining'
                                if baseline_episodes is None else
                                f'{budget * len(stages)} total curriculum episodes versus {baseline_episodes} fresh episodes'))
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(f'Prepared {len(phases)} phases × {seeds} seed(s) in {output}')
    return protocol


def comparison(output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    protocol = json.loads((output / 'protocol.json').read_text())
    phases = protocol['phases']
    groups = [phases[-2]['name'], 'hardest_fresh']
    labels = ['Curriculum → hardest', 'Fresh hardest']
    summaries = [json.loads((output / name / 'summary.json').read_text()) for name in groups]
    rows = []
    for name, summary in zip(groups, summaries):
        for row in summary['seeds']:
            seed = row['seed']
            prior_steps = sum(json.loads((output / p['name'] / f'seed_{seed}' / 'run.json').read_text())['training_steps']
                              for p in phases[:-2]) if name != 'hardest_fresh' else 0
            budget = json.loads((output / name / f'seed_{seed}' / 'run.json').read_text())['training_steps']
            rows.append(dict(method=name, **row, pretraining_steps=prior_steps, hardest_training_steps=budget,
                             total_training_steps=prior_steps + budget,
                             total_threshold_steps=None if row['threshold_steps'] is None else prior_steps + row['threshold_steps']))
    (output / 'comparison.json').write_text(json.dumps(dict(protocol=protocol, results=rows), indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ('success', 'distance', 'reward')):
        for i, summary in enumerate(summaries):
            values = [r[f'tail_{metric}'] for r in summary['seeds']]
            ax.scatter([i] * len(values), values)
            if len(values) > 1:
                ax.errorbar(i, np.mean(values), yerr=np.std(values, ddof=1), fmt='ks', capsize=5)
        ax.set_xticks([0, 1], labels, fontsize=8)
        ax.set_title(metric)
        ax.set_xlim(-.5, 1.5)
    fig.suptitle('Hardest track: final 10% performance (dots = seeds; mean ± SD if multiple)')
    fig.tight_layout()
    fig.savefig(output / 'comparison_asymptotic_performance.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, key, budget_key, title in zip(axes, ('threshold_steps', 'total_threshold_steps'),
            ('hardest_training_steps', 'total_training_steps'), ('Hardest-level steps only', 'Including all curriculum pretraining')):
        for i, name in enumerate(groups):
            selected = [r for r in rows if r['method'] == name]
            reached = [r[key] for r in selected if r[key] is not None]
            for row in selected:
                value = row[key]
                ax.scatter(i, row[budget_key] if value is None else value, marker='x' if value is None else 'o')
                if value is None:
                    ax.annotate(f'Seed {row["seed"]}: not reached', (i, row[budget_key]),
                                xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)
            if reached:
                ax.scatter(i, np.mean(reached), marker='_', s=300, color='black')
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-.65, 1.65)
        ax.margins(y=.25)
        ax.set_title(title)
        ax.set_ylabel('Environment steps')
    fig.suptitle(f'Time to {protocol["threshold"]:.0%} success; black mark = reached-only mean')
    fig.tight_layout()
    fig.savefig(output / 'comparison_time_to_threshold.png', dpi=160)
    plt.close(fig)
    results = output / 'results'
    results.mkdir(exist_ok=True)
    # Compare the same final track, including pretraining in the curriculum x-axis.
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for name, label in zip(groups, labels):
        for seed in protocol['seeds']:
            prior = sum(json.loads((output / p['name'] / f'seed_{seed}' / 'run.json').read_text())['completed_episodes']
                        for p in phases[:-2]) if name != 'hardest_fresh' else 0
            history = [json.loads(line) for line in
                       (output / name / f'seed_{seed}' / 'evaluations.jsonl').read_text().splitlines()]
            for ax, metric in zip(axes, ('success', 'distance', 'reward')):
                ax.step([prior + r['training_episodes'] for r in history],
                        [r['metrics'][metric] for r in history], where='post', label=f'{label}, seed {seed}')
                ax.set_ylabel(dict(success='Success rate', distance='Distance (m)', reward='Episode reward')[metric])
    axes[0].axhline(protocol['threshold'], color='red', linestyle='--', label='Success threshold')
    axes[0].legend()
    axes[0].set_title('Final-stage evaluations (curriculum curve begins after pretraining)')
    axes[-1].set_xlabel('Total training episodes, including curriculum pretraining')
    fig.tight_layout()
    fig.savefig(results / 'comparison_learning_curves.png', dpi=160)
    plt.close(fig)
    for path in output.glob('comparison*'):
        if path.is_file():
            shutil.copy2(path, results / path.name)
    for phase in phases:
        destination = results / phase['name']
        destination.mkdir(exist_ok=True)
        for name in ('learning_curves.png', 'asymptotic_performance.png', 'time_to_threshold.png',
                     'summary.json', 'seed_metrics.csv'):
            shutil.copy2(output / phase['name'] / name, destination / name)


def make_video(directory, seed):
    """Keep rendering failures separate from successful training."""
    code = run_logged([sys.executable, '-u', '-m', __package__, 'video',
                       '--run', str(directory / f'seed_{seed}'),
                       '--output', str(directory / f'seed_{seed}_video.mp4')],
                      directory / f'seed_{seed}_video.log', f'{directory.name} / seed {seed} / video')
    if code:
        print(f'Video export failed: {directory}/seed_{seed}_video.log. '
              'Training results are saved; continuing. Retry with the videos command.', flush=True)
    return code


def videos(output):
    protocol = json.loads((output / 'protocol.json').read_text())
    failures = 0
    for phase in protocol['phases']:
        for seed in protocol['seeds']:
            failures += bool(make_video(output / phase['name'], seed))
    if failures:
        raise RuntimeError(f'{failures} video export(s) failed; inspect the video logs.')


def run(output, generate_videos=True, workers=1, baseline_workers=0):
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a positive integer')
    if not isinstance(baseline_workers, int) or baseline_workers < 0:
        raise ValueError('baseline_workers must be a nonnegative integer')
    protocol = json.loads((output / 'protocol.json').read_text())
    # Reject partial reruns before launching any work.
    if any((output / p['name'] / f'seed_{s}').exists() for p in protocol['phases'] for s in protocol['seeds']):
        raise ValueError('Run folders already exist. Prepare a new output directory; interrupted runs are not resumable.')
    baseline = next((p for p in protocol['phases'] if p['name'] == 'hardest_fresh'), None)
    if baseline_workers and (baseline is None or baseline['transfer_from'] is not None):
        raise ValueError('Parallel baseline requires an independent hardest_fresh phase')

    def train_phase(phase, phase_workers):
        directory = output / phase['name']
        def train_seed(seed):
            command = [sys.executable, '-u', '-m', __package__, 'train',
                       '--config', str(directory / f'config_seed_{seed}.json'),
                       '--run', str(directory / f'seed_{seed}'), '--best-by-distance']
            if phase['transfer_from']:
                command += ['--initialize-from', str(output / phase['transfer_from'] / f'seed_{seed}')]
            print(f'Training {phase["name"]} ({phase["track"]}), seed {seed}', flush=True)
            code = run_logged(command, directory / f'seed_{seed}.log',
                              f'{phase["name"]} / seed {seed}')
            if code:
                raise RuntimeError(f'Training failed; inspect {directory}/seed_{seed}.log')
            manifest = json.loads((directory / f'seed_{seed}' / 'run.json').read_text())
            if manifest['status'] != 'completed':
                raise RuntimeError('Training interrupted; stopping curriculum')
        # Each task launches an independent Python training process. Finish all
        # seeds before advancing, so transfers always use the same seed's model.
        if phase_workers == 1:
            for seed in protocol['seeds']:
                train_seed(seed)
        else:
            with ThreadPoolExecutor(max_workers=min(phase_workers, len(protocol['seeds']))) as pool:
                list(pool.map(train_seed, protocol['seeds']))

    def finish_phase(phase):
        directory = output / phase['name']
        # Rendering and shared reports stay serial, after training completes.
        if generate_videos:
            for seed in protocol['seeds']:
                make_video(directory, seed)
        report_phase(directory)

    if baseline_workers:
        # Baseline training is independent; keep all plotting/rendering on the
        # main thread. These workers are additional to curriculum workers.
        with ThreadPoolExecutor(max_workers=1) as background:
            baseline_future = background.submit(train_phase, baseline, baseline_workers)
            for phase in protocol['phases']:
                if phase['name'] == 'hardest_fresh':
                    continue
                if baseline_future.done():
                    baseline_future.result()  # Surface failures before another stage.
                train_phase(phase, workers)
                finish_phase(phase)
            baseline_future.result()
        finish_phase(baseline)
    else:
        for phase in protocol['phases']:
            train_phase(phase, workers)
            finish_phase(phase)
    comparison(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'report', 'videos'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--episodes', type=int, help='Training episodes per level and for the fresh baseline')
    parser.add_argument('--baseline-episodes', type=int, help='Override the fresh final-stage baseline budget')
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--no-videos', action='store_true', help='Skip automatic video export during training')
    parser.add_argument('--workers', type=int, default=1,
                        help='Concurrent seed training processes per stage (default: 1)')
    parser.add_argument('--baseline-workers', type=int, default=0,
                        help='Additional baseline processes alongside the curriculum; 0 runs baseline afterward')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.baseline_workers < 0:
        parser.error('--baseline-workers must be nonnegative')
    if args.command == 'prepare':
        prepare(args.output, args.config, args.episodes, args.seeds, args.threshold, args.baseline_episodes)
    elif args.command == 'run':
        run(args.output, generate_videos=not args.no_videos, workers=args.workers,
            baseline_workers=args.baseline_workers)
    elif args.command == 'videos':
        videos(args.output)
    else:
        protocol = json.loads((args.output / 'protocol.json').read_text())
        for phase in protocol['phases']:
            report_phase(args.output / phase['name'])
        comparison(args.output)


if __name__ == '__main__':
    main()
