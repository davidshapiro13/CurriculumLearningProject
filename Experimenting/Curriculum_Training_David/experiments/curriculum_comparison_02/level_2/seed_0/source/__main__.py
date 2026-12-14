"""CLI: python -m Curriculum_Training_David train ... / python -m Curriculum_Training_David video ..."""
import argparse
from pathlib import Path
from .settings import DEFAULT_CONFIG


def main():
    parser = argparse.ArgumentParser(description='Train and inspect the MuJoCo Humanoid runner on a curriculum of tracks')
    sub = parser.add_subparsers(dest='command', required=True)
    training = sub.add_parser('train')
    training.add_argument('--episodes', type=int, help='Overrides TRAIN_EPISODES in config.py')
    training.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    training.add_argument('--run', type=Path, help='New output directory; default is a timestamped runs/ folder')
    training.add_argument('--initialize-from', type=Path, help='Load best policy and normalization from this run')
    training.add_argument('--best-by-distance', action='store_true')
    training.add_argument('--video', action='store_true', help='Export best episode after training')
    video = sub.add_parser('video')
    video.add_argument('--run', type=Path, required=True)
    video.add_argument('--output', type=Path)
    video.add_argument('--episodes', type=int, default=None, help='Overrides configured evaluation candidate count')
    video.add_argument('--seed', type=int, default=None)
    video.add_argument('--stage', type=int, default=None,
                       help='Curriculum stage to film; default is the stage of the best checkpoint')
    args = parser.parse_args()
    if args.episodes is not None and args.episodes <= 0:
        parser.error('--episodes must be positive')
    if args.command == 'train':
        from .train import train
        run = train(args.episodes, args.config, args.run, args.initialize_from, args.best_by_distance)
        if args.video:
            from .evaluation import export_best_video
            export_best_video(run)
    else:
        from .evaluation import export_best_video
        export_best_video(args.run, args.output, args.episodes, args.seed, args.stage)


if __name__ == '__main__':
    main()
