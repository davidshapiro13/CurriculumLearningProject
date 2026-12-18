"""PPO and experiment bookkeeping. Tune config.py instead."""
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

from .environment import RunningEnv, build_model_xml
from .evaluation import evaluate, summarize, policy_score, saved_reward
from .settings import load_config, DEFAULT_CONFIG


def train(episodes=None, config_path=DEFAULT_CONFIG, run=None, initialize_from=None,
          best_by_distance=False):
    config = load_config(config_path)
    episodes = config['training'].get('episodes', 10000) if episodes is None else episodes
    if episodes <= 0:
        raise ValueError('episodes must be positive')
    import gymnasium
    import mujoco
    import stable_baselines3
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import torch

    run = Path(run or Path(__file__).parent / 'runs' / datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    run.mkdir(parents=True, exist_ok=False)
    (run / 'config.json').write_text(json.dumps(config, indent=2))
    if Path(config_path).suffix == '.py':
        shutil.copyfile(config_path, run / 'config.py')
    # Stock humanoid plus this run's terrain heightfield; tracks only change its heights.
    (run / 'model.xml').write_text(build_model_xml(config))
    shutil.copyfile(Path(__file__).with_name('rewards.py'), run / 'rewards.py')
    source = run / 'source'
    source.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copyfile(path, source / path.name)
    manifest = dict(requested_episodes=episodes, completed_episodes=0, training_steps=0,
                    versions=dict(gymnasium=gymnasium.__version__, mujoco=mujoco.__version__,
                                  stable_baselines3=stable_baselines3.__version__, torch=torch.__version__))
    reward_fn = saved_reward(run)
    model_path = run / 'model.xml'
    torch.set_num_threads(config['training']['torch_threads'])
    ppo = dict(config['ppo'])
    hidden = ppo.pop('hidden_layers')
    initial_std = ppo.pop('log_std_init')
    activation = {'relu': torch.nn.ReLU, 'tanh': torch.nn.Tanh}[ppo.pop('activation', 'tanh')]
    ortho_init = ppo.pop('ortho_init', True)
    raw_env = DummyVecEnv([lambda: RunningEnv(config, model_path, reward_function=reward_fn)])

    if initialize_from is None:
        env = VecNormalize(raw_env, gamma=ppo['gamma'])
    else:
        initialize_from = Path(initialize_from).resolve()
        env = VecNormalize.load(str(initialize_from / 'best_normalization.pkl'), raw_env)
        env.training = True
        env.norm_reward = True
    manifest.update(initialize_from=str(initialize_from) if initialize_from else None,
                    checkpoint_selection='distance' if best_by_distance else 'curriculum_score')
    curriculum = config['curriculum']
    stage_names = [stage.get('name', f'stage {index}') for index, stage in enumerate(curriculum['stages'])]
    
    policy_name = 'MlpPolicy'
    policy_kwargs = dict(net_arch=dict(pi=hidden, vf=hidden), log_std_init=initial_std,
                         activation_fn=activation, ortho_init=ortho_init)
    if config['environment'].get('multi_input', False):
        from .extractors import BodyTrackExtractor
        policy_name = 'MultiInputPolicy'
        # Separate extractors keep the actor and critic independent, as with MlpPolicy.
        policy_kwargs.update(features_extractor_class=BodyTrackExtractor, share_features_extractor=False)
    policy = PPO(policy_name, env, seed=config['training']['seed'], device='cpu', verbose=0,
                 policy_kwargs=policy_kwargs, **ppo)
    if initialize_from is not None:
        policy = PPO.load(initialize_from / 'best.zip', env=env, device='cpu')
        policy.set_random_seed(config['training']['seed'])

    class EpisodeCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.completed = 0
            self.episode_return = 0.0
            self.best_score = None
            self.next_evaluation = config['training']['evaluate_every_episodes']
            self.started = time.monotonic()
            self.last_print = self.started
            self.last_eval_steps = -1
            self.term_totals = {}
            self.stage = curriculum['start_stage']
            self.stage_started = 0  # Completed training episodes when this stage began.
            self.stage_history = [dict(stage=self.stage, track=stage_names[self.stage], episode=0, steps=0)]

        def promote(self):
            """Unlock the next track. Earlier tracks stay in the mix via replay_fraction."""
            if self.stage + 1 >= len(stage_names):
                return
            self.save_pair(f'stage_{self.stage}_final')
            self.stage += 1
            self.stage_started = self.completed
            env.env_method('set_stage', self.stage)  # Takes effect at the next reset.
            self.stage_history.append(dict(stage=self.stage, track=stage_names[self.stage],
                                           episode=self.completed, steps=self.num_timesteps))
            print(f'Curriculum: advancing to stage {self.stage} ({stage_names[self.stage]}) '
                  f'after {self.completed} episodes.', flush=True)

        def save_pair(self, name):
            self.model.save(run / name)
            env.save(str(run / f'{name}_normalization.pkl'))

        def assess(self):
            if self.last_eval_steps == self.num_timesteps:
                return
            # The current stage decides promotion; earlier stages are checked for forgetting.
            stages = range(self.stage + 1) if curriculum.get('evaluate_earlier', True) else [self.stage]
            stage_records = {stage: evaluate(self.model, env, config, model_path, reward_fn,
                                             config['training']['evaluation_episodes'],
                                             config['training']['evaluation_seed'], stage)
                             for stage in stages}
            stage_metrics = {stage: summarize(records) for stage, records in stage_records.items()}
            metrics = stage_metrics[self.stage]
            record = dict(training_episodes=self.completed, training_steps=self.num_timesteps,
                          stage=self.stage, track=stage_names[self.stage], metrics=metrics,
                          stage_metrics={str(stage): m for stage, m in stage_metrics.items()},
                          episodes=stage_records[self.stage],
                          earlier_episodes=[r for stage in stages if stage != self.stage for r in stage_records[stage]])
            with (run / 'evaluations.jsonl').open('a') as output:
                output.write(json.dumps(record) + '\n')
            score = (metrics['distance'],) if best_by_distance else policy_score(metrics, self.stage)
            if self.best_score is None or score > self.best_score:
                self.best_score = score
                self.save_pair('best')
                (run / 'best_metrics.json').write_text(json.dumps(record, indent=2))
            self.save_pair('latest')
            self.last_eval_steps = self.num_timesteps
            earlier = ', '.join(f"{stage}: {m['success']:.0%}" for stage, m in stage_metrics.items() if stage != self.stage)
            print(f"Evaluation at episode {self.completed}, stage {self.stage} ({stage_names[self.stage]}): "
                  f"success {metrics['success']:.0%}, distance {metrics['distance']:.2f} m, "
                  f"return {metrics['reward']:.1f}" + (f" | earlier stages {earlier}" if earlier else ''), flush=True)
            if (curriculum['advance'] == 'success' and metrics['success'] >= curriculum['success_threshold']
                    and self.completed - self.stage_started >= curriculum['min_episodes']):
                self.promote()

        def _on_training_start(self):
            self.assess()  # Untrained baseline also ensures a video-able checkpoint exists.

        def _on_step(self):
            self.episode_return += float(env.get_original_reward()[0])
            info = self.locals['infos'][0]
            for key, value in info['reward_terms'].items():
                self.term_totals[key] = self.term_totals.get(key, 0.0) + value
            if self.locals['dones'][0]:
                self.completed += 1
                record = dict(episode=self.completed, stage=info['stage'], track=info['track'],
                              steps=info['steps'], distance=info['distance'],
                              success=info['success'], end_reason=info['end_reason'], reward=self.episode_return)
                path = run / 'episodes.csv'
                exists = path.exists()
                with path.open('a', newline='') as output:
                    writer = csv.DictWriter(output, fieldnames=list(record))
                    if not exists:
                        writer.writeheader()
                    writer.writerow(record)
                with (run / 'reward_terms.jsonl').open('a') as output:
                    output.write(json.dumps(dict(episode=self.completed, terms=self.term_totals)) + '\n')
                self.episode_return = 0.0
                self.term_totals = {}
                if (curriculum['advance'] == 'episodes'
                        and self.completed - self.stage_started >= curriculum['episodes_per_stage']):
                    self.promote()
            now = time.monotonic()
            if now - self.last_print >= 15:
                elapsed = now - self.started
                eta = elapsed / self.completed * (episodes - self.completed) / 60 if self.completed else None
                print(f'Episodes {self.completed}/{episodes} | steps {self.num_timesteps:,} | '
                      f'ETA {eta:.1f} min (approximate)' if eta is not None else 'Collecting first episode...', flush=True)
                self.last_print = now
            return self.completed < episodes

        def _on_rollout_end(self):
            if self.completed >= self.next_evaluation:
                self.assess()
                self.next_evaluation = self.completed + config['training']['evaluate_every_episodes']

    callback = EpisodeCallback()
    status = 'completed'
    print(f'Run: {run}\nTraining for exactly {episodes} completed episodes.', flush=True)
    try:
        policy.learn(total_timesteps=episodes * config['environment']['max_episode_steps'] + ppo['n_steps'], callback=callback)
        callback.assess()
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted; saving latest checkpoint.', flush=True)
    except Exception:
        status = 'failed'
        raise
    finally:
        policy.save(run / 'latest')
        env.save(str(run / 'latest_normalization.pkl'))
        manifest.update(completed_episodes=callback.completed, training_steps=policy.num_timesteps,
                        optimizer_epochs=policy._n_updates, status=status,
                        curriculum_stage=callback.stage, stage_history=callback.stage_history)
        (run / 'run.json').write_text(json.dumps(manifest, indent=2))
        env.close()
    if not policy._n_updates:
        print('No PPO update occurred: use more episodes or reduce ppo.n_steps for a smoke test.', flush=True)
    print(f'Saved {run}. Completed {callback.completed} training episodes.', flush=True)
    return run
