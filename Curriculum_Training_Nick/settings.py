import json
import runpy
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name('config.py')
SECTIONS = {'environment': 'ENV', 'rewards': 'REWARD', 'ppo': 'PPO', 'training': 'TRAIN',
            'curriculum': 'CURRICULUM'}


def load_config(path=DEFAULT_CONFIG):
    path = Path(path)
    if path.suffix == '.py':
        variables = runpy.run_path(str(path))
        config = {section: {key[len(prefix) + 1:].lower(): value
                           for key, value in variables.items() if key.startswith(prefix + '_')}
                  for section, prefix in SECTIONS.items()}
    else:
        # JSON is used for this package's saved run snapshots.
        config = json.loads(path.read_text())
    for section, keys in {
        'environment': ('finish_distance', 'max_episode_steps', 'frame_skip', 'gait_frequency_hz',
                        'track_width', 'terrain_cell', 'terrain_max_height'),
        'rewards': ('height_tolerance',),
        'ppo': ('learning_rate', 'n_steps', 'batch_size', 'n_epochs'),
        'training': ('evaluate_every_episodes', 'evaluation_episodes', 'torch_threads'),
        'curriculum': ('success_threshold', 'min_episodes', 'episodes_per_stage'),
    }.items():
        for key in keys:
            if config[section][key] <= 0:
                raise ValueError(f'{section}.{key} must be positive')
    for section, keys in {'environment': ('max_episode_steps', 'frame_skip'),
                          'ppo': ('n_steps', 'batch_size', 'n_epochs'),
                          'training': ('evaluate_every_episodes', 'evaluation_episodes', 'torch_threads'),
                          'curriculum': ('min_episodes', 'episodes_per_stage', 'start_stage')}.items():
        for key in keys:
            if not isinstance(config[section][key], int):
                raise ValueError(f'{section}.{key} must be an integer')
    r = config['rewards']
    if not 0 <= r['double_support_threshold'] < 1:
        raise ValueError('double_support_threshold must be in [0, 1)')
    for key in ('joint_tracking_weight', 'contact_pattern_weight', 'velocity_match_weight',
                'target_speed', 'hip_amplitude', 'knee_amplitude'):
        if not 0 <= r[key] < float('inf'):
            raise ValueError(f'rewards.{key} must be finite and nonnegative')
    if config['environment']['observation_mode'] != 'extended':
        raise ValueError('Gait reward requires extended observations for the phase clock')
    ppo = config['ppo']
    rewards = config['rewards']
    if rewards.get('wall_contact_penalty', 0) < 0:
        raise ValueError('wall_contact_penalty must be nonnegative; it is subtracted from reward')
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
    check_curriculum(config)
    return config


def check_curriculum(config):
    """Build every stage once so typos fail at startup, not hours into training."""
    from .track import Grid, Track
    env, curriculum = config['environment'], config['curriculum']
    stages = curriculum['stages']
    if not stages:
        raise ValueError('CURRICULUM_STAGES needs at least one stage')
    if curriculum['advance'] not in ('success', 'episodes'):
        raise ValueError("CURRICULUM_ADVANCE must be 'success' or 'episodes'")
    if not 0 < curriculum['success_threshold'] <= 1 or not 0 <= curriculum['replay_fraction'] < 1:
        raise ValueError('success_threshold must be in (0, 1] and replay_fraction in [0, 1)')
    if not 0 <= curriculum['start_stage'] < len(stages):
        raise ValueError('CURRICULUM_START_STAGE must name an existing stage')
    grid = Grid.from_config(env)
    for stage in stages:
        track = Track(stage, env['finish_distance'], env['track_width'])
        if track.heightfield(grid).max() + 0.02 > env['terrain_max_height']:
            raise ValueError(f'Track {track.name} is taller than ENV_TERRAIN_MAX_HEIGHT allows')
