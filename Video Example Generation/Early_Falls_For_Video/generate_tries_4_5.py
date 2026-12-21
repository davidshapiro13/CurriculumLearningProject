"""Recreate the training episodes four and five; verify against original logs."""
import csv
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def generate(seed):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    group = seed // 2 * 2
    original = ROOT / f'Results_seeds_{group}_{group+1}' / 'level_0' / f'seed_{seed}'
    package = f'early_replay_{seed}'
    spec = importlib.util.spec_from_file_location(package, original / 'source/__init__.py',
                                                 submodule_search_locations=[str(original / 'source')])
    module = importlib.util.module_from_spec(spec)
    sys.modules[package] = module
    spec.loader.exec_module(module)
    training = importlib.import_module(package + '.train')
    base = training.RunningEnv
    class FilmedEnv(base):
        def __init__(self, *args, **kwargs):
            kwargs['render_mode'] = 'rgb_array'
            super().__init__(*args, **kwargs)
            self.episode_number = 1
            self.writer = None

        def step(self, action):
            result = super().step(action)
            if self.episode_number <= 3:
                if result[2] or result[3]:
                    self.episode_number += 1
                return result
            if self.writer is None:
                self.writer = imageio.get_writer(str(OUT / f'seed_{seed}_try_{self.episode_number}.mp4'),
                    fps=1 / (self.model.opt.timestep * self.task['frame_skip']), codec='libx264')
            frame = Image.fromarray(self.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, frame.width, 30), fill='black')
            draw.text((8, 8), f'Seed {seed} | Level 0 | Training attempt {self.episode_number} (recreated)', fill='white')
            self.writer.append_data(np.asarray(frame))
            if result[2] or result[3]:
                self.writer.close()
                self.writer = None
                self.episode_number += 1
            return result

        def close(self):
            if self.writer is not None:
                self.writer.close()
                self.writer = None
            super().close()

    training.RunningEnv = FilmedEnv
    replay = OUT / 'recreated_runs' / f'seed_{seed}_first_five'
    training.train(episodes=5, config_path=original / 'config.json', run=replay, best_by_distance=True)
    with (original / 'episodes.csv').open() as f:
        expected = list(csv.DictReader(f))[3:5]
    with (replay / 'episodes.csv').open() as f:
        actual = list(csv.DictReader(f))[3:5]
    checks = []
    for a, b in zip(expected, actual):
        match = (a['steps'] == b['steps'] and a['end_reason'] == b['end_reason']
                 and np.isclose(float(a['distance']), float(b['distance']), rtol=1e-6, atol=1e-6))
        checks.append(dict(episode=int(a['episode']), matches_logged_steps_distance_outcome=bool(match),
                           original=a, recreated=b))
    (OUT / f'seed_{seed}_tries_4_5_verification.json').write_text(json.dumps(checks, indent=2))
    print('VERIFICATION', seed, [c['matches_logged_steps_distance_outcome'] for c in checks], flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        generate(int(sys.argv[1]))
    else:
        for seed in (1,):
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), str(seed)], check=True)
