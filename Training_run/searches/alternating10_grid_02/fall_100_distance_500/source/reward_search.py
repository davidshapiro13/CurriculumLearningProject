"""Run the requested 3x3 reward grid and produce distance statistics/plots."""
import argparse
import concurrent.futures
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/curriculum-matplotlib")

import numpy as np


def report(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    for i, penalty in enumerate((100, 200, 1000)):
        ax = axes[i]
        for distance in (100, 200, 500):
            run = folder / f'fall_{penalty}_distance_{distance}'
            if not (run / 'episodes.csv').exists():
                continue
            with (run / 'episodes.csv').open() as stream:
                records = [r for r in csv.DictReader(stream) if all(r.get(k) for k in ('distance', 'steps', 'end_reason', 'reward'))]
            if not records:
                continue
            values = np.array([float(r['distance']) for r in records])
            if len(values) >= 100:
                ax.plot(np.arange(100, len(values) + 1), np.convolve(values, np.ones(100)/100, mode='valid'),
                        label=f'Distance weight {distance}')
            row = dict(fall_penalty=-penalty, distance_weight=distance, episodes=len(records),
                       training_steps=sum(int(r['steps']) for r in records),
                       mean_training_distance=float(values.mean()),
                       last100_distance=float(values[-100:].mean()),
                       last1000_distance=float(values[-1000:].mean()),
                       last1000_fall_rate=float(np.mean([r['end_reason']=='fall' for r in records[-1000:]])),
                       mean_episode_actions=float(np.mean([int(r['steps']) for r in records])))
            manifest = run/'run.json'
            row['status'] = json.loads(manifest.read_text())['status'] if manifest.exists() else 'running'
            evaluation = run/'search_evaluation.json'
            row.update(evaluation_distance=None, evaluation_fall_rate=None, evaluation_actions=None)
            if evaluation.exists():
                metrics = json.loads(evaluation.read_text())['metrics']
                row.update(evaluation_distance=metrics['distance'], evaluation_fall_rate=metrics['fall_rate'], evaluation_actions=metrics['steps'])
            rows.append(row)
        ax.set_title(f'Fall penalty = −{penalty}')
        ax.set_xlabel('Completed training episode')
        ax.grid(alpha=.25)
        if ax.lines: ax.legend()
    axes[0].set_ylabel('Forward distance (m), trailing 100-episode mean')
    fig.suptitle('Reward-weight search · alternating footfall weight = 10 · training seed = 0')
    fig.tight_layout()
    fig.savefig(folder/'distance_moving_average_100.png', dpi=160)
    fig.savefig(folder/'distance_moving_average_100.pdf')
    plt.close(fig)
    if rows:
        with (folder/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (folder/'summary.json').write_text(json.dumps(rows,indent=2))
    return rows


def evaluate_latest(run):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from .environment import RunningEnv
    from .evaluation import evaluate, summarize, saved_reward
    from .settings import load_config
    torch.set_num_threads(1)
    cfg=load_config(run/'config.json');reward=saved_reward(run)
    normalizer=VecNormalize.load(str(run/'latest_normalization.pkl'), DummyVecEnv([lambda:RunningEnv(cfg,run/'model.xml',reward_function=reward)]))
    normalizer.training=False;normalizer.norm_reward=False
    try:
        policy=PPO.load(run/'latest',device='cpu')
        records=evaluate(policy,normalizer,cfg,run/'model.xml',reward,20,30000)
        (run/'search_evaluation.json').write_text(json.dumps(dict(checkpoint='latest',seed=30000,metrics=summarize(records),episodes=records),indent=2))
    finally:normalizer.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--episodes',type=int,default=10000)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--report-only',action='store_true')
    parser.add_argument('--evaluate-run',type=Path)
    args=parser.parse_args()
    if args.evaluate_run:
        evaluate_latest(args.evaluate_run);return
    folder=args.output
    if folder is None:parser.error('--output is required')
    if args.report_only:report(folder);return
    folder.mkdir(parents=True,exist_ok=False)
    configs=folder/'configs';configs.mkdir()
    base=json.loads(Path('Training_run/experiments/walking_gait_knees_v2_weight3.json').read_text())
    base['rewards']['alternating_footfall_weight']=10.0
    jobs=[]
    for penalty in (100,200,1000):
        for distance in (100,200,500):
            name=f'fall_{penalty}_distance_{distance}'
            cfg=copy.deepcopy(base);cfg['rewards'].update(fall_penalty=penalty,distance_weight=distance)
            cfg['training']['episodes']=args.episodes
            path=configs/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
            jobs.append((name,path))
    (folder/'search.json').write_text(json.dumps(dict(episodes=args.episodes,workers=args.workers,
        alternating_footfall_weight=10,seed=base['training']['seed'],evaluation_seed=30000,evaluation_episodes=20,
        evaluation_checkpoint='latest',moving_average_window=100),indent=2))
    def worker(job):
        name,path=job;run=folder/name
        print(f'Starting {name}',flush=True)
        with (folder/f'{name}.log').open('w') as log:
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR='/tmp/curriculum-matplotlib')
            result=subprocess.run([sys.executable,'-m','Training_run','train','--config',str(path),'--run',str(run)],stdout=log,stderr=subprocess.STDOUT,env=env)
            if result.returncode==0:
                result=subprocess.run([sys.executable,'-m','Training_run.reward_search','--evaluate-run',str(run)],stdout=log,stderr=subprocess.STDOUT,env=env)
        print(f'Finished {name}: exit {result.returncode}',flush=True)
        return name,result.returncode
    started=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(worker,job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            name,code=future.result();report(folder)
    rows=report(folder)
    (folder/'completion.json').write_text(json.dumps(dict(elapsed_seconds=time.monotonic()-started,complete=all(r['status']=='completed' and r['evaluation_distance'] is not None for r in rows) and len(rows)==9),indent=2))
    print(f'Reports saved to {folder}',flush=True)


if __name__=='__main__':main()
