"""Continue Nick's MultiInput curriculum from the completed straight-stage best checkpoint."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from CurriculumLearningProject.progress import run_logged
from CurriculumLearningProject.curriculum_experiment import make_video
from CurriculumLearningProject.threshold_experiment import report
from CurriculumLearningProject.settings import load_config


def main():
    output = Path(__file__).resolve().parent
    protocol = json.loads((output / 'protocol.json').read_text())
    for phase in protocol['phases']:
        directory = output / phase['name']
        if (directory / 'seed_0').exists():
            raise ValueError(f'Run already exists: {directory / "seed_0"}')
        load_config(directory / 'config_seed_0.json')
    for phase in protocol['phases']:
        directory = output / phase['name']
        command = [sys.executable, '-u', '-m', 'CurriculumLearningProject', 'train',
                   '--config', str(directory / 'config_seed_0.json'),
                   '--run', str(directory / 'seed_0'), '--best-by-distance',
                   '--initialize-from', phase['initialize_from']]
        print(f'Training {phase["name"]}: {phase["track"]}', flush=True)
        code = run_logged(command, directory / 'seed_0.log', phase['name'])
        if code:
            raise RuntimeError(f'Training failed: {directory / "seed_0.log"}')
        manifest = json.loads((directory / 'seed_0' / 'run.json').read_text())
        if manifest['status'] != 'completed':
            raise RuntimeError('Training interrupted; stopping curriculum')
        report(directory)
        make_video(directory, 0)
    print('All seven remaining stages completed.', flush=True)


if __name__ == '__main__':
    main()
