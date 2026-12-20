"""Archive interrupted baseline attempts and rerun only hardest_fresh."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent
sys.path.insert(0, str(ROOT.parent))
from CurriculumLearningProject.progress import run_logged
from CurriculumLearningProject.curriculum_experiment import make_video, comparison
from CurriculumLearningProject.threshold_experiment import report
from CurriculumLearningProject.settings import load_config


def main():
    directory = OUTPUT / 'hardest_fresh'
    protocol = json.loads((directory / 'protocol.json').read_text())
    seeds = protocol['seeds']
    for seed in seeds:
        load_config(directory / f'config_seed_{seed}.json')
        run = directory / f'seed_{seed}'
        if run.exists():
            manifest = run / 'run.json'
            if not manifest.exists() or json.loads(manifest.read_text())['status'] != 'interrupted':
                raise RuntimeError(f'{run}: expected an interrupted run; refusing to overwrite it.')
    archive = directory / ('interrupted_' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    archive.mkdir()
    for seed in seeds:
        for path in (directory / f'seed_{seed}', directory / f'seed_{seed}.log',
                     directory / f'seed_{seed}_video.mp4', directory / f'seed_{seed}_video.json',
                     directory / f'seed_{seed}_video.log'):
            if path.exists():
                path.rename(archive / path.name)
    print(f'Previous attempts preserved in {archive}', flush=True)

    def train_seed(seed):
        run = directory / f'seed_{seed}'
        command = [sys.executable, '-u', '-m', 'CurriculumLearningProject', 'train',
                   '--config', str(directory / f'config_seed_{seed}.json'),
                   '--run', str(run), '--best-by-distance']
        code = run_logged(command, directory / f'seed_{seed}.log', f'hardest_fresh / seed {seed}')
        if code or json.loads((run / 'run.json').read_text())['status'] != 'completed':
            raise RuntimeError(f'Seed {seed} did not complete; results saved in {run}')

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(train_seed, seeds))
    report(directory)
    for seed in seeds:
        make_video(directory, seed)
    comparison(OUTPUT)
    print('Hardest baseline and comparison reports completed.', flush=True)


if __name__ == '__main__':
    # Module subprocesses need the package parent on their import path.
    import os
    os.chdir(ROOT.parent)
    main()
