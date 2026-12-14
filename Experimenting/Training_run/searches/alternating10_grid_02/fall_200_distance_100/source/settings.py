"""Configuration loading; edit config.py rather than this plumbing."""
import json
import runpy
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name('config.py')


def load_config(path=DEFAULT_CONFIG):
    path = Path(path)
    if path.suffix == '.py':
        variables = runpy.run_path(str(path))
        config = {section: {key[len(prefix) + 1:].lower(): value
                           for key, value in variables.items() if key.startswith(prefix + '_')}
                  for section, prefix in {'environment': 'ENV', 'rewards': 'REWARD',
                                          'ppo': 'PPO', 'training': 'TRAIN'}.items()}
    else:
        # Existing run snapshots and older experiment JSON remain readable.
        config = json.loads(path.read_text())
    for section, keys in {
        'environment': ('max_episode_steps', 'frame_skip', 'gait_frequency_hz'),
        'rewards': ('height_tolerance',),
        'ppo': ('learning_rate', 'n_steps', 'batch_size', 'n_epochs'),
        'training': ('evaluate_every_episodes', 'evaluation_episodes', 'torch_threads'),
    }.items():
        for key in keys:
            if section == 'rewards' and config[section].get('mode') == 'velocity_tracking':
                continue
            if config[section][key] <= 0:
                raise ValueError(f'{section}.{key} must be positive')
    for section, keys in {'environment': ('max_episode_steps', 'frame_skip'),
                          'ppo': ('n_steps', 'batch_size', 'n_epochs'),
                          'training': ('evaluate_every_episodes', 'evaluation_episodes', 'torch_threads')}.items():
        for key in keys:
            if not isinstance(config[section][key], int):
                raise ValueError(f'{section}.{key} must be an integer')
    ppo = config['ppo']
    env = config['environment']
    if env.get('foot_shape', 'sphere') not in ('flat', 'ankled', 'sphere'):
        raise ValueError('environment.foot_shape must be flat, ankled, or sphere')
    if env.get('control_mode') == 'delta_position':
        import math
        for key in ('max_action_degrees', 'position_kp', 'position_kd'):
            value = env.get(key, 0)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'environment.{key} must be finite and positive')
    if ppo.get('lr_schedule', 'constant') not in ('constant', 'cosine_warmup'):
        raise ValueError('ppo.lr_schedule must be constant or cosine_warmup')
    if not 0 < ppo.get('lr_warmup_fraction', 0.05) < 1:
        raise ValueError('ppo.lr_warmup_fraction must be between 0 and 1 (exclusive)')
    if not 0 <= ppo.get('lr_min_ratio', 0.1) <= 1:
        raise ValueError('ppo.lr_min_ratio must be between 0 and 1')
    rewards = config['rewards']
    if rewards.get('mode') == 'velocity_tracking':
        import math
        if not math.isfinite(rewards['tracking_sigma']) or rewards['tracking_sigma'] <= 0:
            raise ValueError('tracking_sigma must be finite and positive')
        if env.get('control_mode') != 'native':
            raise ValueError('velocity_tracking experiment requires native torque controls')
    if env.get('terminate_at_finish', True) and env.get('finish_distance', 0) <= 0:
        raise ValueError('finish_distance must be positive when finish termination is enabled')
    if rewards.get('mode') == 'homework3':
        import math
        for key in ('step_size_target', 'footfall_min_air_time', 'footfall_min_forward_travel'):
            if not math.isfinite(rewards[key]) or rewards[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
    for weight, keys in [('speed_weight', ('speed_tolerance',)),
                         ('knee_weight', ('knee_tolerance_degrees', 'knee_speed_gate'))]:
        if rewards.get(weight, 0):
            for key in keys:
                if rewards[key] <= 0:
                    raise ValueError(f'rewards.{key} must be positive')
    if rewards.get('forward_reach_weight', 0) < 0:
        raise ValueError('forward_reach_weight must be nonnegative')
    if rewards.get('forward_reach_weight', 0):
        for key in ('forward_reach_meters', 'forward_reach_speed', 'forward_reach_swing_speed'):
            if rewards[key] <= 0:
                raise ValueError(f'rewards.{key} must be positive')
        if not 0 <= rewards['forward_reach_min_up'] < 1 or rewards['forward_reach_clearance'] < 0:
            raise ValueError('Invalid forward reach posture or clearance threshold')
    if ppo['n_steps'] < 2 or ppo['batch_size'] < 2 or ppo['n_steps'] % ppo['batch_size']:
        raise ValueError('n_steps must be a multiple of batch_size; both must be >= 2')
    if not 0 < ppo['gamma'] <= 1 or not 0 <= ppo['gae_lambda'] <= 1:
        raise ValueError('Invalid PPO discount or GAE lambda')
    return config
