"""Independently launched reward-search rounds on curriculum stage zero.

Run from the repository root:
    python -m Curriculum_Training_David.search_rounds --round 1

No work runs on import. Each search root freezes a baseline shared by all rounds.
"""
import argparse
import copy
import csv
from datetime import datetime
import itertools
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

PACKAGE = 'Curriculum_Training_David'
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = Path(__file__).parent / 'searches' / 'reward_rounds_4seeds_01'
TRAINING_SEED_COUNT = 4
ROUND_GRIDS = {
    1: [('effort_cost', [0, .1, .2, .5]),
        ('contact_cost', [0, .0000001, .0000005, .000001])],
    2: [('fall_penalty', [100, 200, 500, 1000]),
        ('finish_bonus', [100, 200, 500, 1000])],
    3: [('wall_contact_penalty', [0, 50, 100, 200]),
        ('forward_velocity_weight', [.5, 1.25, 2.5, 5])],
    4: [('upright_weight', [0, 2, 5, 10]),
        (('torso_heading_weight', 'pelvis_heading_weight', 'foot_heading_weight'),
         [(0, 0, 0), (.25, .25, .1), (.5, .5, .25), (1, 1, .5)])],
}


def combinations(round_number):
    axes = ROUND_GRIDS[round_number]
    for values in itertools.product(*(values for _, values in axes)):
        changes = {}
        for (key, _), value in zip(axes, values):
            if isinstance(key, tuple):
                changes.update(zip(key, value))
            else:
                changes[key] = value
        yield changes


def save_json(path, data):
    # Atomic publication prevents a report from reading half-written results.
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def baseline_for(args):
    from .settings import load_config
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'baseline.json'
    if path.exists():
        if args.config is not None:
            raise ValueError('This search already has a frozen baseline. Omit --config or use a new --output root.')
        base = load_config(path)
    else:
        base = load_config(args.config) if args.config is not None else load_config()
        base = copy.deepcopy(base)
        base['curriculum'].update(stages=[base['curriculum']['stages'][0]], start_stage=0,
                                  replay_fraction=0.0, evaluate_earlier=False)
        base['training']['torch_threads'] = 1
        if args.episodes is not None:
            base['training']['episodes'] = args.episodes
        save_json(path, base)
        save_json(args.output / 'evaluation_protocol.json', {
            'checkpoint': 'latest', 'episodes': args.evaluation_episodes,
            'seed': args.evaluation_seed, 'stage': 0,
            'training_seeds': list(range(base['training']['seed'], base['training']['seed'] + TRAINING_SEED_COUNT)),
            'speed_definition': 'mean across episodes of forward track displacement / simulated seconds',
        })
    if args.episodes is not None and args.episodes != base['training']['episodes']:
        raise ValueError('Episode budget differs from the frozen baseline; use a new --output root.')
    protocol = json.loads((args.output / 'evaluation_protocol.json').read_text())
    expected_seeds = list(range(base['training']['seed'], base['training']['seed'] + TRAINING_SEED_COUNT))
    if protocol.get('training_seeds') != expected_seeds:
        raise ValueError('This output root does not use the four-seed protocol; use a new --output root.')
    if (protocol['episodes'], protocol['seed']) != (args.evaluation_episodes, args.evaluation_seed):
        raise ValueError('Evaluation settings must match the shared protocol in evaluation_protocol.json.')
    return base, protocol


def evaluate_final(run, protocol):
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from .environment import RunningEnv
    from .settings import load_config
    from .evaluation import saved_reward
    torch.set_num_threads(1)
    config = load_config(run / 'config.json')
    reward_fn = saved_reward(run)
    normalizer = VecNormalize.load(str(run / 'latest_normalization.pkl'),
        DummyVecEnv([lambda: RunningEnv(config, run / 'model.xml', reward_function=reward_fn)]))
    normalizer.training = False
    normalizer.norm_reward = False
    env = RunningEnv(config, run / 'model.xml', reward_function=reward_fn)
    records = []
    try:
        policy = PPO.load(run / 'latest.zip', device='cpu')
        for seed in range(protocol['seed'], protocol['seed'] + protocol['episodes']):
            obs, _ = env.reset(seed=seed, options={'stage': 0})
            start = float(env.data.time)
            total = 0.0
            while True:
                action, _ = policy.predict(normalizer.normalize_obs(obs), deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    elapsed = float(env.data.time) - start
                    records.append(dict(seed=seed, distance=info['distance'], seconds=elapsed,
                        speed=info['distance'] / elapsed if elapsed > 0 else 0.0,
                        steps=info['steps'], success=info['success'], end_reason=info['end_reason'],
                        wall_contact=info.get('wall_contact', False), reward=total))
                    break
        successes = [r for r in records if r['success']]
        metrics = {f'mean_{key}': float(np.mean([r[key] for r in records]))
                   for key in ('distance', 'speed', 'seconds', 'steps')}
        metrics.update(distance_std=float(np.std([r['distance'] for r in records])),
                       speed_std=float(np.std([r['speed'] for r in records])),
                       finish_rate=len(successes)/len(records),
                       fall_rate=sum(r['end_reason']=='fall' for r in records)/len(records),
                       wall_hit_rate=sum(r['wall_contact'] for r in records)/len(records),
                       successful_mean_speed=float(np.mean([r['speed'] for r in successes])) if successes else None)
        return dict(protocol=protocol, metrics=metrics, episodes=records)
    finally:
        env.close()
        normalizer.close()


def trial_worker(config_path, run, protocol_path):
    from .train import train
    started = time.monotonic()
    train(config_path=config_path, run=run)
    manifest = json.loads((run / 'run.json').read_text())
    if manifest['status'] != 'completed':
        raise RuntimeError('Training did not complete; no final evaluation will be ranked.')
    result = evaluate_final(run, json.loads(protocol_path.read_text()))
    result['wall_seconds'] = time.monotonic() - started
    save_json(run / 'search_result.json', result)


def aggregate_seeds(rows, seeds):
    """Rank only combinations with every training seed evaluated successfully."""
    groups = {}
    for row in rows:
        groups.setdefault(row['combination'], []).append(row)
    combined = []
    for name, members in groups.items():
        completed = [r for r in members if r['status'] == 'completed']
        complete = len(completed) == len(seeds) and {r['seed'] for r in completed} == set(seeds)
        row = dict(trial=name, status='completed' if complete else 'incomplete',
                   completed_seeds=len(completed), required_seeds=len(seeds),
                   runs=[r['run'] for r in members])
        row.update({k: v for k, v in members[0].items() if k.startswith('REWARD_')})
        for key in ('mean_speed', 'mean_distance', 'finish_rate', 'fall_rate', 'wall_hit_rate',
                    'mean_seconds', 'mean_steps'):
            row[key] = statistics.mean(r[key] for r in completed) if complete else None
        for metric in ('speed', 'distance'):
            row[f'{metric}_seed_std'] = statistics.stdev(r[f'mean_{metric}'] for r in completed) if complete else None
        combined.append(row)
    return combined


def write_rows(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(round_dir):
    manifest = json.loads((round_dir / 'round.json').read_text())
    rows = []
    for trial in manifest['trials']:
        run = round_dir / trial['name']
        result_path = run / 'search_result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        run_path = run / 'run.json'
        training = json.loads(run_path.read_text()) if run_path.exists() else {}
        row = dict(trial=trial['name'], status='completed' if result else trial.get('status', 'pending'),
                   run=str(run), **{'REWARD_' + k.upper(): v for k,v in trial['changes'].items()})
        row.update(training_episodes=training.get('completed_episodes'), training_steps=training.get('training_steps'))
        row.update({key: result['metrics'][key] if result else None for key in
                    ('mean_speed','mean_distance','speed_std','distance_std','finish_rate','fall_rate',
                     'wall_hit_rate','mean_seconds','mean_steps','successful_mean_speed')})
        row['wall_seconds'] = result['wall_seconds'] if result else None
        if 'training_seeds' in manifest:
            row.update(combination=trial['combination'], seed=trial['seed'])
        rows.append(row)
    if 'training_seeds' in manifest:
        write_rows(round_dir / 'seed_results.csv', rows)
        save_json(round_dir / 'seed_results.json', rows)
        rows = aggregate_seeds(rows, manifest['training_seeds'])
    write_rows(round_dir / 'summary.csv', rows)
    save_json(round_dir / 'summary.json', rows)
    eligible = [r for r in rows if r['status']=='completed']
    lines = [f"Round {manifest['round']}: {len(eligible)}/{len(rows)} combinations completed.",
             'Final checkpoints; same fresh evaluation seeds. Speed is mean episode distance/time.',
             'Speed can favor short falls. Inspect finish/fall rates. Distance is capped near the track finish.']
    winners = {}
    for metric, title in [('mean_speed','SPEED'),('mean_distance','DISTANCE')]:
        if not eligible:
            lines.append(f'{title}: no completed evaluations yet.');continue
        best = max(r[metric] for r in eligible)
        tied = [r for r in eligible if math.isclose(r[metric], best, rel_tol=1e-9, abs_tol=1e-9)]
        winners[title.lower()] = tied
        for row in tied:
            lines.append(f"BEST {title}: {row['trial']} | speed {row['mean_speed']:.3f} m/s | "
                         f"distance {row['mean_distance']:.3f} m | finish {row['finish_rate']:.0%} | "
                         f"fall {row['fall_rate']:.0%} | wall hit {row['wall_hit_rate']:.0%}")
            lines.append('  ' + ', '.join(f'{k}={v}' for k,v in row.items() if k.startswith('REWARD_')))
            if 'runs' in row:
                lines.append(f"  Across-seed standard deviation: speed {row['speed_seed_std']:.3f} m/s; "
                             f"distance {row['distance_seed_std']:.3f} m")
                lines.append('  Runs: ' + ', '.join(row['runs']))
            else:
                lines.append(f"  Run: {row['run']}")
    if 'training_seeds' in manifest:
        lines.append(f"Equal-weight averages across training seeds {manifest['training_seeds']}; all four required for ranking.")
    else:
        lines.append('Legacy single-training-seed results.')
    save_json(round_dir / 'winners.json', winners)
    (round_dir / 'results.txt').write_text('\n'.join(lines) + '\n')
    return '\n'.join(lines)


def export_winner_videos(round_dir):
    """Film representative episodes of the winning configurations' ranked checkpoints."""
    from .evaluation import export_best_video
    print(report(round_dir), flush=True)
    winners = json.loads((round_dir / 'winners.json').read_text())
    if not winners:
        raise ValueError('No completed combinations available to film.')
    exports = {}
    errors = []
    for metric in ('speed', 'distance'):
        for index, winner in enumerate(winners.get(metric, [])):
            suffix = '' if index == 0 else f'_tie_{index + 1}'
            output = round_dir / f'best_{metric}{suffix}.mp4'
            try:
                # Resolve locally so copied search directories remain usable.
                runs = [round_dir / Path(p).name for p in winner.get('runs', [winner.get('run')])]
                candidates = [(run, json.loads((run / 'search_result.json').read_text())) for run in runs]
                run, result = min(candidates, key=lambda item:
                    abs(item[1]['metrics'][f'mean_{metric}'] - winner[f'mean_{metric}']))
                episode = min(result['episodes'], key=lambda record:
                    abs(record[metric] - result['metrics'][f'mean_{metric}']))
                export_best_video(run, output=output, stage=0, checkpoint='latest', selected_episode=episode)
                metadata = dict(winner=winner, run=str(run), selected_episode=episode,
                    checkpoint='latest.zip', selection='Training seed closest to winning mean; episode closest to that seed mean.')
                save_json(output.with_suffix('.json'), metadata)
                exports[output.name] = metadata
            except Exception as exc:
                errors.append(f'{output.name}: {exc}')
                print(f'Video export failed for {output.name}: {exc}', flush=True)
    save_json(round_dir / 'videos.json', dict(exports=exports, errors=errors))
    if errors:
        raise RuntimeError('Video export failed; training results are saved. Retry with --videos-only. ' + '; '.join(errors))


def run_round(args):
    base, protocol = baseline_for(args)
    round_dir = args.output / f'round_{args.round}'
    round_dir.mkdir(exist_ok=False)
    configs = round_dir / 'configs';configs.mkdir()
    trials = []
    for index, changes in enumerate(combinations(args.round), 1):
        combination = f'trial_{index:02d}'
        for seed in protocol['training_seeds']:
            name = f'{combination}_seed_{seed}'
            config = copy.deepcopy(base)
            config['rewards'].update(changes)
            config['training']['seed'] = seed
            save_json(configs / f'{name}.json', config)
            trials.append(dict(name=name, combination=combination, seed=seed, changes=changes, status='pending'))
    manifest = dict(round=args.round, workers=args.workers, episodes=base['training']['episodes'],
                    training_seeds=protocol['training_seeds'], started=datetime.now().isoformat(), trials=trials)
    save_json(round_dir / 'round.json', manifest)
    print(f"Round {args.round}: {len(trials) // TRAINING_SEED_COUNT} combinations × four seeds = {len(trials)} training runs, {args.workers} workers, "
          f"{base['training']['episodes']} episodes each; stage zero only.\nOutput: {round_dir}", flush=True)
    pending = list(trials)
    active = {}
    stop = False
    def request_stop(signum, frame):
        nonlocal stop
        stop = True
    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = time.monotonic()
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    try:
        while pending or active:
            if stop:
                print('Stopping active trials; no additional trials will start.', flush=True)
                break
            while pending and len(active) < args.workers and not stop:
                trial = pending.pop(0);name=trial['name']
                log = (round_dir / f'{name}.log').open('w')
                try:
                    process = subprocess.Popen([sys.executable, '-m', f'{PACKAGE}.search_rounds',
                        '--trial-config', str(configs / f'{name}.json'), '--trial-run', str(round_dir / name),
                        '--protocol', str(args.output / 'evaluation_protocol.json')],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                except Exception:
                    log.close();raise
                trial['status']='running';active[process]=(trial,log)
                print(f'Started {name}: {trial["changes"]}', flush=True)
            for process, (trial, log) in list(active.items()):
                code = process.poll()
                if code is None:continue
                log.close();del active[process]
                result_exists = (round_dir / trial['name'] / 'search_result.json').exists()
                trial['status'] = 'completed' if code == 0 and result_exists else 'failed'
                trial['exit_code'] = code
                print(f"{trial['name']}: {trial['status']}", flush=True)
                save_json(round_dir / 'round.json', manifest)
                report(round_dir)
            save_json(round_dir / 'round.json', manifest)
            if active:time.sleep(1)
    finally:
        # Each child owns its process group, so cancellation targets only this round.
        for process in active:
            if process.poll() is None:
                try:os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:pass
        deadline = time.monotonic()+15
        for process, (trial,log) in active.items():
            try:process.wait(timeout=max(.1,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait()
            log.close();trial['status']='interrupted'
        for sig, handler in previous.items():signal.signal(sig, handler)
        manifest.update(elapsed_seconds=time.monotonic()-started,
                        status='completed' if all(t['status']=='completed' for t in trials) else 'incomplete')
        save_json(round_dir / 'round.json', manifest)
        print(report(round_dir), flush=True)
    if manifest['status'] == 'completed':
        export_winner_videos(round_dir)
        return 0
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', type=int, choices=range(1,5))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--episodes', type=int, help='Default: baseline TRAIN_EPISODES (10,000). Frozen for all rounds.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Shared search root, not a per-round folder.')
    parser.add_argument('--config', type=Path, help='Baseline config; only on first use of a new search root.')
    parser.add_argument('--evaluation-episodes', type=int, default=20)
    parser.add_argument('--evaluation-seed', type=int, default=30000)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--videos-only', action='store_true', help='Export speed/distance winner videos from saved results; no training.')
    parser.add_argument('--trial-config', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--trial-run', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--protocol', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trial_config:
        if args.trial_run is None or args.protocol is None:parser.error('Worker requires run and protocol')
        trial_worker(args.trial_config, args.trial_run, args.protocol);return
    if args.round is None:parser.error('--round is required')
    if args.workers <= 0 or args.evaluation_episodes <= 0 or (args.episodes is not None and args.episodes <= 0):
        parser.error('workers, episodes and evaluation-episodes must be positive')
    args.output = args.output.resolve()
    if args.videos_only:
        export_winner_videos(args.output / f'round_{args.round}');return
    if args.report_only:
        print(report(args.output / f'round_{args.round}'));return
    sys.exit(run_round(args))


if __name__ == '__main__':
    main()
