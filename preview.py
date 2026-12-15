"""Preview editable environments without training: python -m CurriculumLearningProject.preview."""
import argparse
from datetime import datetime
from pathlib import Path
import re

from PIL import Image

from CurriculumLearningProject.environment import RunningEnv
from CurriculumLearningProject.preview_curriculum import stage_image
from CurriculumLearningProject.settings import load_config

ROOT = Path(__file__).resolve().parent


def plain_floor(env):
    # Remove material bindings, including the stock checker texture. Rendering only.
    env.model.geom_matid[env.floor] = -1
    env.model.geom_rgba[env.floor] = [.82, .85, .88, 1]
    env.model.geom_matid[env.terrain] = -1
    env.model.geom_rgba[env.terrain] = [.48, .57, .65, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.py')
    parser.add_argument('--stage', type=int, help='Only preview this level (zero-based)')
    parser.add_argument('--output', type=Path, help='New output folder; defaults to timestamped previews/')
    args = parser.parse_args()
    config = load_config(args.config)
    count = len(config['curriculum']['stages'])
    if args.stage is not None and not 0 <= args.stage < count:
        parser.error(f'--stage must be between 0 and {count - 1}')
    indices = range(count) if args.stage is None else [args.stage]
    output = args.output or ROOT / 'previews' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True, exist_ok=False)
    env = RunningEnv(config)
    thumbnails = []
    try:
        plain_floor(env)
        for index in indices:
            picture = stage_image(env, index, seed=0, detail_elevation=-65)
            name = re.sub(r'[^A-Za-z0-9_-]+', '_', env.track.name).strip('_') or 'track'
            path = output / f'stage_{index:02d}_{name}.png'
            picture.save(path)
            thumbnails.append(picture.resize((960, 370), Image.Resampling.LANCZOS))
            print(f'Saved {path}', flush=True)
    finally:
        env.close()
    sheet = Image.new('RGB', (960, 370 * len(thumbnails)), 'white')
    for index, picture in enumerate(thumbnails):
        sheet.paste(picture, (0, index * 370))
    sheet.save(output / 'overview.png')
    print(f'Overview: {output / "overview.png"}', flush=True)


if __name__ == '__main__':
    main()
