# Curriculum Training — David

Clean copy of Grant's current curriculum trainer. Grant's folder is unchanged.
This package keeps the same default training behavior: stock 17-motor humanoid,
track-relative rewards, six curriculum stages, PPO settings, advancement rules,
earlier-stage replay, checkpoint selection, and video export.

Removed: the legacy JSON configuration, alternate reward formulas, disabled
reward terms and their settings, old baseline-comparison tests, and dependencies
on other experiment folders. The current reward still has the same active
formulas and weights; zero-valued legacy terms no longer appear in reward logs.
No training artifacts, caches, or old run folders are included.

## Run from the repository root

Use the existing project environment and root requirements.txt:

```bash
source .venv/bin/activate
python -m Curriculum_Training_David train --episodes 10000 --run Curriculum_Training_David/runs/attempt_01 --video
```

To export a video from an existing run:

```bash
python -m Curriculum_Training_David video --run Curriculum_Training_David/runs/attempt_01
```

To film a particular curriculum stage, add `--stage 3` (stages start at 0).
The run folder must be new for training; omit `--run` to use a timestamped folder.
Training starts fresh. Ctrl-C saves the latest checkpoint; there is no resume
command. Videos select the best candidate from the saved best checkpoint.

## Edit config.py

| Prefix | Settings |
| --- | --- |
| `ENV_` | Simulation, episode limits, terrain grid and observations |
| `CURRICULUM_` | Tracks, advancement, replay and stage evaluation |
| `REWARD_` | Active reward weights and targets |
| `PPO_` | Network and learning parameters |
| `TRAIN_` | Episode budget, seeds and evaluation frequency |

Defaults: 10,000 training episodes, 1,000 actions per episode, 20 m track length,
constant learning rate 3.56987e-5, gamma 0.95, 512-step rollouts, batches of 256,
and five optimization epochs. These are Grant's settings, not the later
reward_3 experiments in Training_run.

## Curriculum

Stages: straight, gentle left curve, S curve, low steps, steps, curve with steps.
The next stage unlocks after at least 500 episodes on the current stage and
80% evaluation success. Later stages replay earlier ones in 20% of episodes.
Advancement can instead be episode-based using config.py. Each stage uses the
same observation layout: 348 stock measurements plus 24 track measurements
under the default configuration (372 total).

Track definitions and terrain parameters are documented beside CURRICULUM_STAGES
in config.py. Progress and heading follow the track direction; height is
measured above the local ground. Touching floor/terrain/walls with a non-foot
body ends the episode. Reaching the track's length ends it successfully;
a time limit truncates it. Falls take precedence over finishing.

## Current reward

| Term | Default |
| --- | --- |
| Forward velocity along track | 1.25 × velocity |
| Root height above ground | Up to 5 near 1.4 m, tolerance 0.15 m; zero on fall |
| Heading along track | Torso/pelvis 0.5 each, feet 0.25 each |
| Motor effort | −0.2 × sum of squared motor commands |
| Contact forces | −min(5e-7 × sum of squared external force/torque components, 10) |
| Forward foot reach | Up to 0.5 per action, gated by upright posture and forward swing |
| Fall | −200 once |
| Finish | +500 once |

Continuous terms are per action, not dt-scaled. These objectives do not guarantee
a natural gait. There is no alternating-footfall or knee-target reward here.

## Files and output

- `config.py`: the settings to edit.
- `track.py`: path geometry, terrain and track-relative measurements.
- `environment.py`: physics, observations and episode rules.
- `rewards.py`: only the current active curriculum reward.
- `settings.py`: Python/JSON loading and validation for this package.
- `train.py`: PPO, curriculum, logs and snapshots.
- `evaluation.py`: per-stage evaluation and video generation.
- `__main__.py`: train/video command-line interface.
- `test_running.py`: retained environment, foot-reach, track and training checks.

Runs save best/latest checkpoints and normalization statistics, per-stage
checkpoints, config/model/reward/source snapshots, episodes.csv,
reward_terms.jsonl, evaluations.jsonl and run.json. Optional video output is
best_run.mp4. Ranking prioritizes stage reached, then success, distance, reward.
Keep model and normalization files together. Evaluation uses saved model/config/
reward files but the installed environment implementation.

Tests are provided for you to run; they were not executed during this cleanup:

```bash
python -m unittest Curriculum_Training_David.test_running
```

## Preview all curriculum environments

From the repository root:

```bash
source .venv/bin/activate
python -m Curriculum_Training_David.preview_curriculum
```

This creates a timestamped folder under `Curriculum_Training_David/previews/`
with one labeled PNG per stage and `overview.png` showing them all. Each stage
image contains a whole-track view and a closer terrain view (or a view of the
start on flat stages). Blue markers show the route; the red line shows the
finish. The humanoid is shown in its reset pose. No policy or training run is
needed, and the script does not advance simulation time.

Optional custom config and new output directory:

```bash
python -m Curriculum_Training_David.preview_curriculum --config Curriculum_Training_David/config.py --output Curriculum_Training_David/previews/my_tracks
```

Run locally with graphics access, just like video export. The destination must
not already exist. The preview script has been prepared but not executed.

## Walls and collision penalty

All six default stages now have 1.5 m side walls following the path, with
3 m between the nominal inside edges. They use the existing terrain heightfield;
the heightfield maximum is increased to 2 m. Wall geometry is discretized at
the configured terrain grid resolution. Preview images must be regenerated to
show the walls.

Any body touching a wall, including a foot, terminates the episode as a fall.
`REWARD_WALL_CONTACT_PENALTY = 100.0` adds a separate -100 `wall_contact` reward
on that terminal action, alongside the -200 fall penalty (-300 combined before
other reward terms). It is charged once per action, not per contact point.
Wall contact wins over reaching the finish. Positive-distance proximity contacts
do not count. Classification uses terrain contact positions in the side-wall
bands, allowing one grid-cell diagonal for rasterized wall slopes. Contacts
near the wall/terrain seam can therefore be classified as wall contact.

Change a stage's `walls` value in config.py to adjust its wall height (0 removes
its walls); keep ENV_TERRAIN_MAX_HEIGHT above the tallest wall/terrain plus
0.02 m. The wall tests are provided for manual execution and were not run.

## Four independently started reward-search rounds

These commands PREPARE/TRAIN/EVALUATE the round when you run them. No round
starts automatically after another round. Run from the repository root:

```bash
source .venv/bin/activate
python -m Curriculum_Training_David.search_rounds --round 1 --workers 4
python -m Curriculum_Training_David.search_rounds --round 2 --workers 4
python -m Curriculum_Training_David.search_rounds --round 3 --workers 4
python -m Curriculum_Training_David.search_rounds --round 4 --workers 4
```

Run only the line for the round you want to start. Defaults are 10,000 episodes
per trial, four simultaneous independent CPU trials, and one PyTorch thread per
trial. Launch rounds separately to avoid exceeding four total workers.

| Round | Search dimensions | Trials |
| --- | --- | --- |
| 1 | Effort [0, 0.1, 0.2, 0.5] × contact [0, 1e-7, 5e-7, 1e-6] | 16 |
| 2 | Fall penalty [100, 200, 500, 1000] × finish bonus [100, 200, 500, 1000] | 16 |
| 3 | Wall penalty [0, 50, 100, 200] × forward velocity weight [0.5, 1.25, 2.5, 5] | 16 |
| 4 | Upright [0, 1, 2, 5, 10] × heading triplets below | 20 |

Heading triplets are (torso, pelvis, each foot): (0,0,0), (0.25,0.25,0.1),
(0.5,0.5,0.25), (1,1,0.5). Round 4 has 20, not 16, combinations because all
five requested upright values are retained. Penalties are positive magnitudes
that the reward function subtracts.

The default output root is `Curriculum_Training_David/searches/reward_rounds_01`.
The first round you launch freezes the current config.py into `baseline.json`.
All rounds use this exact baseline; winners are NOT carried forward. Only the
searched weights change. The runner keeps only curriculum stage zero, with its
walls and finish distance; no promotion/replay to later stages is possible.
Training and evaluation seed settings are identical across combinations.

Each round writes `round_1/` (etc.) containing trial configs, logs, trained runs,
`summary.csv`, `summary.json`, `results.txt`, and `winners.json`. Summaries update
as trials finish; the final console output names separate speed and distance
winners, their weights, their run folders, and finish/fall/wall-hit rates.

For comparison, every final (`latest`) checkpoint gets 20 deterministic episodes
on seeds 30000–30019, stage zero. Speed is the mean of each episode's forward
track displacement divided by its actual simulated duration (m/s). Distance is
the mean forward displacement (m). Speed includes failed episodes, so a fast
fall may win speed: inspect the printed failure rates. Distance saturates near
the 20 m finish, so successful policies may be effectively tied; slight finish
overshoot can affect ranking. Raw reward is not used to compare trials. These
are one-training-seed results, not a robustness claim.

To print the report again without training:

```bash
python -m Curriculum_Training_David.search_rounds --round 1 --report-only
```

Optional `--output` selects a new shared search root. `--config` can set the
baseline only when that root is first created. `--episodes` can set a smaller
budget on first creation, and is then frozen for all four rounds. Changing
config.py later does not alter an existing search. To rerun a round, use a new
output root; existing round folders are never overwritten. `--evaluation-episodes`
and `--evaluation-seed` must match the protocol saved for that root.

Ctrl-C stops active child processes and prevents queued trials from starting.
Partial rounds get an incomplete report; they are not resumable by this script.
Failed trials remain listed, and winners are selected only from completed
post-training evaluations. Inspect `trial_XX.log` for errors.

The runner and its setup/report tests were written but not executed. To run the
non-training search tests yourself:

```bash
python -m unittest Curriculum_Training_David.test_search_rounds
```
