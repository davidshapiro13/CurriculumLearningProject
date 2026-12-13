# Curriculum Training — Nick

Derived from Curriculum_Training_David, which is unchanged. This is an additive Gu-inspired reward experiment, retaining David's curriculum, PPO, native motor controls, and existing reward terms. It is not a reproduction of the paper's PD controller or full reward table.

## Gait experiment

- Fixed clock: 1.4 Hz (cycle 0.714 s), randomized initial phase, then simulation time. Extended observations expose sin/cos plus the existing progress, lateral offset and previous action fields (393 total observations rather than 372).
- Left/right swing alternate by the sign of sin(phase). Both feet are in stance when abs(sin(phase)) <= 0.2. Swing amplitude is smoothly ramped from the threshold to its peak. Hip pitch and knee offsets are -0.25 and -0.5 rad at peak, relative to model qpos0 and clipped to joint limits. These are chosen experimental defaults, not paper-specified values. Farama has no ankle joint; no fictitious ankle is added.
- Joint tracking: 1.5 exp(-2 sum(error^2)) across four joints. Contact pattern: 1.0 for exact left/right stance-mask match, otherwise zero. Both use post-step phase and state.
- Optional fixed-speed matching: weight * exp(-5 ((vx - target_speed)^2 + vy^2)), using existing track-relative COM velocity. Disabled by default; set REWARD_VELOCITY_MATCH_WEIGHT = 1.2 to enable, and REWARD_TARGET_SPEED = 1.5 (m/s) or another fixed value before training. No command sampling or gait changes. Existing forward reward remains active; set REWARD_FORWARD_VELOCITY_WEIGHT = 0 if testing replacement rather than addition. The target is not a hard speed constraint. At 1.5 m/s, a 20 m track takes about 13.3 s, close to the 15 s episode budget.
- Existing standing height 1.4 m is retained for Farama rather than the paper's robot-specific 0.7 m. New bonuses are zero on falls. All reward contributions are logged by the existing pipeline.
- Train new checkpoints; David's observation dimensions differ. Existing search rounds still sweep David's original reward weights, holding new terms fixed.

Run pure reward tests with `python -m unittest Curriculum_Training_Nick.test_gait`. Run environment/training tests with the project dependencies installed. Only pure reward tests and syntax compilation were verified in the authoring environment; MuJoCo/Gymnasium/SB3 were unavailable.

## Run from the repository root

Use the existing project environment and root requirements.txt:

```bash
source .venv/bin/activate
python -m Curriculum_Training_Nick train --episodes 10000 --run Curriculum_Training_Nick/runs/attempt_01 --video
```

To export a video from an existing run:

```bash
python -m Curriculum_Training_Nick video --run Curriculum_Training_Nick/runs/attempt_01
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
same observation layout: 348 stock measurements plus 21 extended measurements and 24 track measurements
under the default configuration (393 total).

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
a natural gait. The additional gait terms described above now explicitly reward alternating footfalls and hip/knee targets.

## Files and output

- `config.py`: the settings to edit.
- `track.py`: path geometry, terrain and track-relative measurements.
- `environment.py`: physics, observations and episode rules.
- `rewards.py`: the original curriculum reward plus gait and optional speed tracking.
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
python -m unittest Curriculum_Training_Nick.test_running
```

## Preview all curriculum environments

From the repository root:

```bash
source .venv/bin/activate
python -m Curriculum_Training_Nick.preview_curriculum
```

This creates a timestamped folder under `Curriculum_Training_Nick/previews/`
with one labeled PNG per stage and `overview.png` showing them all. Each stage
image contains a whole-track view and a closer terrain view (or a view of the
start on flat stages). Blue markers show the route; the red line shows the
finish. The humanoid is shown in its reset pose. No policy or training run is
needed, and the script does not advance simulation time.

Optional custom config and new output directory:

```bash
python -m Curriculum_Training_Nick.preview_curriculum --config Curriculum_Training_Nick/config.py --output Curriculum_Training_Nick/previews/my_tracks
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
python -m Curriculum_Training_Nick.search_rounds --round 1 --workers 4
python -m Curriculum_Training_Nick.search_rounds --round 2 --workers 4
python -m Curriculum_Training_Nick.search_rounds --round 3 --workers 4
python -m Curriculum_Training_Nick.search_rounds --round 4 --workers 4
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

The default output root is `Curriculum_Training_Nick/searches/reward_rounds_01`.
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
python -m Curriculum_Training_Nick.search_rounds --round 1 --report-only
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
python -m unittest Curriculum_Training_Nick.test_search_rounds
```

Inherited search-grid inconsistency repaired: round 4 now includes upright weight 1, as specified by David’s README and test.
