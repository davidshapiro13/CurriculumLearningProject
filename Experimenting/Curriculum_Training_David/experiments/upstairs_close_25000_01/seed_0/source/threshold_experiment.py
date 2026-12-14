"""Multi-seed, first-stage experiment and learning-efficiency figures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import json
from pathlib import Path
import sys

from .settings import DEFAULT_CONFIG, load_config
from .progress import run_logged

DEFAULT_OUTPUT = Path(__file__).parent / 'experiments' / 'round_4_threshold_01'


def prepare(output, config_path, episodes=None, threshold=None, seed_count=4):
    if not isinstance(seed_count, int) or seed_count < 1:
        raise ValueError('seed_count must be a positive integer')
    config = load_config(config_path)
    config['curriculum'].update(stages=config['curriculum']['stages'][:1], start_stage=0,
                                replay_fraction=0.0, evaluate_earlier=False)
    if episodes is not None:
        config['training']['episodes'] = episodes
    threshold = config['curriculum']['success_threshold'] if threshold is None else threshold
    if config['training']['episodes'] <= 0 or not 0 < threshold <= 1:
        raise ValueError('Episodes must be positive and threshold must be in (0, 1].')
    output.mkdir(parents=True, exist_ok=False)
    seeds = list(range(config['training']['seed'], config['training']['seed'] + seed_count))
    protocol = dict(seeds=seeds, episodes=config['training']['episodes'], threshold=threshold,
                    tail_fraction=0.1, threshold_rule='first evaluation success >= threshold',
                    source_config=str(Path(config_path).resolve()))
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (output / 'baseline.json').write_text(json.dumps(config, indent=2))
    for seed in seeds:
        seeded = copy.deepcopy(config)
        seeded['training']['seed'] = seed
        (output / f'config_seed_{seed}.json').write_text(json.dumps(seeded, indent=2))
    return protocol


def seed_statistics(records, threshold, episodes, tail_fraction):
    crossing = next((r for r in records if r['metrics']['success'] >= threshold), None)
    tail = [r for r in records if r['training_episodes'] >= episodes * (1 - tail_fraction)]
    if not tail:
        raise ValueError('No evaluations in the final training window')
    return dict(threshold_steps=None if crossing is None else crossing['training_steps'],
                threshold_episodes=None if crossing is None else crossing['training_episodes'],
                tail_evaluations=len(tail),
                **{f'tail_{metric}': sum(r['metrics'][metric] for r in tail) / len(tail)
                   for metric in ('success', 'distance', 'reward')})


def report(output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    protocol = json.loads((output / 'protocol.json').read_text())
    count = len(protocol['seeds'])
    histories, rows = [], []
    for seed in protocol['seeds']:
        run = output / f'seed_{seed}'
        manifest = json.loads((run / 'run.json').read_text())
        if manifest['status'] != 'completed' or manifest['completed_episodes'] != protocol['episodes']:
            raise ValueError(f'{run} did not complete the requested budget')
        records = [json.loads(line) for line in (run / 'evaluations.jsonl').read_text().splitlines()]
        if any(r['stage'] != 0 for r in records):
            raise ValueError('Expected only stage zero')
        histories.append(records)
        rows.append(dict(seed=seed, **seed_statistics(records, protocol['threshold'],
                                                     protocol['episodes'], protocol['tail_fraction'])))
    with (output / 'seed_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reached = [r['threshold_steps'] for r in rows if r['threshold_steps'] is not None]
    summary = dict(protocol=protocol, seeds=rows, reached_count=len(reached),
                   mean_threshold_steps_reached_only=float(np.mean(reached)) if reached else None,
                   mean_threshold_steps_all_runs=float(np.mean(reached)) if len(reached) == count else None,
                   asymptotic_estimate={metric: dict(mean=float(np.mean([r[f'tail_{metric}'] for r in rows])),
                       sample_sd=float(np.std([r[f'tail_{metric}'] for r in rows], ddof=1)) if count > 1 else None)
                       for metric in ('success', 'distance', 'reward')})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    # Evaluation episodes differ slightly across seeds because evaluation occurs at rollout ends.
    # Align by episode budget using last observed values, without inventing interpolated crossings.
    grid = np.unique([r['training_episodes'] for history in histories for r in history])
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for ax, metric in zip(axes, ('success', 'distance', 'reward')):
        aligned = []
        for seed, history in zip(protocol['seeds'], histories):
            x = np.array([r['training_episodes'] for r in history])
            y = np.array([r['metrics'][metric] for r in history])
            ax.step(x, y, where='post', alpha=.25 if count > 1 else 1, label=f'Seed {seed}')
            aligned.append(y[np.searchsorted(x, grid, side='right') - 1])
        if count > 1:
            mean, sd = np.mean(aligned, axis=0), np.std(aligned, axis=0, ddof=1)
            ax.step(grid, mean, where='post', color='black', label=f'{count}-seed mean')
            ax.fill_between(grid, mean - sd, mean + sd, step='post', alpha=.15, color='black', label='±1 sample SD')
        ax.axvspan(protocol['episodes'] * .9, protocol['episodes'], color='orange', alpha=.12)
        ax.set_ylabel(dict(success='Success rate', distance='Distance (m)', reward='Episode reward')[metric])
    axes[0].axhline(protocol['threshold'], linestyle='--', color='red', label='Success threshold')
    axes[0].legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel('Training episodes (last observed evaluation carried forward)')
    fig.tight_layout()
    fig.savefig(output / 'learning_curves.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for index, (row, history) in enumerate(zip(rows, histories)):
        value = row['threshold_steps']
        ax.scatter(index, history[-1]['training_steps'] if value is None else value,
                   marker='x' if value is None else 'o', color='red' if value is None else 'blue')
        if value is None:
            ax.annotate('Not reached', (index, history[-1]['training_steps']), xytext=(0, 8),
                        textcoords='offset points', ha='center')
    if reached:
        ax.axhline(np.mean(reached), linestyle='--', label=f'Mean of {len(reached)}/{count} reached runs')
        ax.legend()
    ax.set_xticks(range(count), [f'Seed {s}' for s in protocol['seeds']])
    ax.set_ylabel('Environment steps to first threshold crossing')
    ax.set_title(f'Success threshold: {protocol["threshold"]:.0%} (crosses mark unreached run budgets)')
    ax.margins(y=.25)
    fig.tight_layout()
    fig.savefig(output / 'time_to_threshold.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, metric in zip(axes, ('success', 'distance', 'reward')):
        values = [r[f'tail_{metric}'] for r in rows]
        ax.scatter(range(count), values, label='Seed tail mean')
        positions = list(range(count))
        labels = [str(s) for s in protocol['seeds']]
        if count > 1:
            ax.errorbar(count + .5, np.mean(values), yerr=np.std(values, ddof=1), fmt='ks', capsize=5, label='Mean ± SD')
            positions.append(count + .5)
            labels.append('Mean')
        ax.set_xticks(positions, labels)
        ax.set_title(metric)
        ax.set_xlabel('Training seed')
    axes[0].legend(fontsize=8)
    fig.suptitle('Asymptotic-performance estimate: final 10% of training episodes')
    fig.tight_layout()
    fig.savefig(output / 'asymptotic_performance.png', dpi=160)
    plt.close(fig)
    print(f'Figures and summary saved in {output}', flush=True)


def run_all(output, workers):
    protocol = json.loads((output / 'protocol.json').read_text())
    if any((output / f'seed_{seed}').exists() for seed in protocol['seeds']):
        raise ValueError('Run folders already exist; use a new output directory for a fresh experiment.')
    def run_seed(seed):
        print(f'Starting seed {seed}: {protocol["episodes"]} episodes', flush=True)
        return run_logged([sys.executable, '-u', '-m', 'Curriculum_Training_David', 'train',
                           '--config', str(output / f'config_seed_{seed}.json'),
                           '--run', str(output / f'seed_{seed}')],
                          output / f'seed_{seed}.log', f'seed {seed}')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(run_seed, protocol['seeds']))
    if any(codes):
        raise RuntimeError(f'Training failed (exit codes {codes}); inspect seed logs.')
    report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'report'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--seeds', type=int, default=4, help='Number of training seeds to prepare')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output, args.config, args.episodes, args.threshold, args.seeds)
        print(f'Prepared {args.seeds} fresh seeds in {args.output}')
    elif args.command == 'run':
        run_all(args.output, args.workers)
    else:
        report(args.output)


if __name__ == '__main__':
    main()
