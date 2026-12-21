"""Train from scratch on only the final stage of the selected curriculum."""
from pathlib import Path as _Path
import runpy as _runpy

globals().update({
    key: value
    for key, value in _runpy.run_path(str(_Path(__file__).with_name('config.py'))).items()
    if key.startswith(('ENV_', 'REWARD_', 'PPO_', 'TRAIN_', 'CURRICULUM_'))
})

CURRICULUM_STAGES = [CURRICULUM_STAGES[-1]]
CURRICULUM_START_STAGE = 0
CURRICULUM_REPLAY_FRACTION = 0.0
CURRICULUM_EVALUATE_EARLIER = False
TRAIN_EPISODES = 80000
