"""Standalone ascending-stairs with a flat finish example, using the designer's other settings."""
from pathlib import Path
import runpy

globals().update({key: value for key, value in
                  runpy.run_path(str(Path(__file__).with_name('config.py'))).items()
                  if key.startswith(('ENV_', 'CURRICULUM_', 'REWARD_', 'PPO_', 'TRAIN_'))})
CURRICULUM_STAGES = [
    dict(name='up_stairs', width=3.0, walls=1.5,
         terrain=[dict(type='steps', start=3, count=4, rise=0.08, run=0.5, down=False)]),
]
CURRICULUM_START_STAGE = 0
