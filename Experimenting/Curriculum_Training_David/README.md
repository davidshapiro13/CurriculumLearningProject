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
per training seed, four independent training seeds per weight combination, four
simultaneous CPU runs total, and one PyTorch thread per run. Launch rounds
separately to avoid exceeding four total workers. Each round has 16 combinations
and 64 training runs: roughly four times the previous single-seed workload.

| Round | Search dimensions | Trials |
| --- | --- | --- |
| 1 | Effort [0, 0.1, 0.2, 0.5] × contact [0, 1e-7, 5e-7, 1e-6] | 16 |
| 2 | Fall penalty [100, 200, 500, 1000] × finish bonus [100, 200, 500, 1000] | 16 |
| 3 | Wall penalty [0, 50, 100, 200] × forward velocity weight [0.5, 1.25, 2.5, 5] | 16 |
| 4 | Upright [0, 2, 5, 10] × heading triplets below | 16 |

Heading triplets are (torso, pelvis, each foot): (0,0,0), (0.25,0.25,0.1),
(0.5,0.5,0.25), (1,1,0.5). Penalties are positive magnitudes
that the reward function subtracts.

The default output root is `Curriculum_Training_David/searches/reward_rounds_4seeds_01`.
This new root keeps previous single-seed searches separate and unchanged.
The first round you launch freezes the current config.py into `baseline.json`.
All rounds use this exact baseline; winners are NOT carried forward. Only the
searched weights change. The runner keeps only curriculum stage zero, with its
walls and finish distance; no promotion/replay to later stages is possible.
The same four training seeds are used across combinations and rounds: the
baseline training seed and its next three integers (0, 1, 2, 3 by default).
Each seed trains a fresh policy, with separate checkpoints and logs.

Each round writes `round_1/` (etc.) containing trial configs, logs, trained runs,
`summary.csv`, `summary.json`, `results.txt`, and `winners.json`. Summaries update
as trials finish; the final console output names separate speed and distance
winners, their weights, their run folders, and finish/fall/wall-hit rates.
`summary.csv` and winners average the four seed-level evaluation means with
equal weight. Speed and distance sample standard deviations across training
seeds are included. Only combinations with all four completed evaluations can
win; incomplete combinations show their completed seed count and blank metrics.
`seed_results.csv` and `seed_results.json` preserve individual seed results.

For comparison, every final (`latest`) checkpoint gets 20 deterministic episodes
on seeds 30000–30019, stage zero. Speed is the mean of each episode's forward
track displacement divided by its actual simulated duration (m/s). Distance is
the mean forward displacement (m). Speed includes failed episodes, so a fast
fall may win speed: inspect the printed failure rates. Distance saturates near
the 20 m finish, so successful policies may be effectively tied; slight finish
overshoot can affect ranking. Raw reward is not used to compare trials. These
four training seeds provide a better estimate of variability than a single run.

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
post-training evaluations for all four seeds. Inspect `trial_XX_seed_N.log` for errors.

The runner and its setup/report tests were written but not executed. To run the
non-training search tests yourself:

```bash
python -m unittest Curriculum_Training_David.test_search_rounds
```

### Videos of grid-search winners

Every newly launched search round automatically exports `best_speed.mp4` and
`best_distance.mp4` after all training runs finish. Videos use the `latest`
checkpoint and normalization that were actually ranked by the search.
For four-seed winners, the training seed closest to the winning mean is filmed,
using its recorded evaluation episode closest to that seed's mean. This shows
representative behavior; a single video cannot depict a four-seed average.
Tied winners get additional `_tie_2`, etc. videos. JSON sidecars identify the
configuration, policy run, and episode seed.

Generate both videos for an existing Round 2 without retraining:

```bash
python -m Curriculum_Training_David.search_rounds --round 2 --videos-only
open Curriculum_Training_David/searches/reward_rounds_4seeds_01/round_2/best_speed.mp4
open Curriculum_Training_David/searches/reward_rounds_4seeds_01/round_2/best_distance.mp4
```

Use `--output` for a different search root. Video export requires local graphics
access and the same imageio/Pillow/FFmpeg dependencies as ordinary video export.
If export fails, training results remain saved; fix the rendering issue and retry
with `--videos-only`. `--report-only` does not render videos. These changes have
not been executed or tested by the assistant.

Videos use an elevated following camera (65 degrees downward) to see over the
side walls. This changes rendering only. Regenerate existing videos with
`--videos-only` to apply the new view; existing MP4 files do not update themselves.

## Round 4 chosen rewards: four-seed threshold experiment

The prepared experiment in `experiments/round_4_threshold_01` freezes the current
`config.py` rewards, trains seeds 0–3 for 10,000 episodes each, and keeps only
stage 0 (`straight`). Start it from the repository root:

```bash
source .venv/bin/activate
python -m Curriculum_Training_David.threshold_experiment run
```

Four CPU workers run concurrently, each with the configured single PyTorch
thread. Each has its own config, checkpoints, evaluation history, and log.
Existing run folders are rejected rather than overwritten. The experiment does
not resume interrupted training. Training is not started by `prepare`.

After all four runs complete, the runner automatically creates:

- `learning_curves.png`: success, distance, and reward; four-seed mean ± sample
  standard deviation. Evaluations are aligned by training episode using the last
  observed evaluation, because rollout boundaries differ across seeds.
- `time_to_threshold.png`: environment steps at each seed's first evaluation
  with at least 80% success. Unreached runs are marked separately at their budget;
  the mean among reached runs is explicitly labeled. No all-run mean is reported
  unless all four reach the threshold. Crossings are measured per run, never
  from the averaged curve.
- `asymptotic_performance.png`: each seed's mean evaluation success, distance,
  and reward over episodes 9,000–10,000, then the equally weighted four-seed mean
  ± sample standard deviation. This is a finite-budget estimate, not proof of
  convergence. The evaluation samples within each seed are equally weighted.
- `seed_metrics.csv` and `summary.json`: the numerical results and protocol.

The existing evaluation protocol is retained: five deterministic episodes every
approximately 100 training episodes, using the same evaluation seeds. Success
therefore changes in increments of 20%; a first crossing can be noisy and does
not require sustained success. Standard-deviation bands describe variation
across training seeds, not confidence intervals. Time here means environment
steps (and episodes in the CSV), not wall-clock duration.

Regenerate the plots without training:

```bash
python -m Curriculum_Training_David.threshold_experiment report
```

To freeze a later config or different threshold/budget, prepare a new directory,
then supply that same `--output` to `run` and `report`:

```bash
python -m Curriculum_Training_David.threshold_experiment prepare --output Curriculum_Training_David/experiments/threshold_02 --threshold 0.8 --episodes 10000
python -m Curriculum_Training_David.threshold_experiment run --output Curriculum_Training_David/experiments/threshold_02
```

Setup, crossing/censoring calculations, and synthetic four-seed plot generation
are covered by `python -m unittest Curriculum_Training_David.test_threshold_experiment`.

### Single-seed check

A separate one-seed setup is prepared in `experiments/round_4_threshold_single_01`,
using seed 0 and the same frozen rewards and 10,000-episode budget:

```bash
python -m Curriculum_Training_David.threshold_experiment run --output Curriculum_Training_David/experiments/round_4_threshold_single_01 --workers 1
```

All three plots are generated for a single seed. Across-seed standard deviation
is unavailable (`null` in JSON); no variability band is plotted. For new setups,
`prepare --seeds 1 --output <new-directory>` selects a single seed. `--workers 1`
alone only controls concurrency; the prepared protocol controls the run count.

## Sequential curriculum versus a fresh hardest-track policy

Prepared setup: `experiments/curriculum_comparison_01`, one training seed (0),
10,000 episodes **per level**, six levels, followed by 10,000 episodes training a
new policy only on the hardest track (70,000 episodes overall). Start when ready:

```bash
source .venv/bin/activate
python -m Curriculum_Training_David.curriculum_experiment run
```

Phases and seeds run sequentially, keeping resource usage to one training
process. Each level trains for its full budget, even if the threshold is reached
or never reached. After that budget, the next level loads the checkpoint with
the highest evaluation mean distance, retaining its PPO parameters, optimizer,
and matching observation/reward normalization statistics. Exact distance ties
keep the earliest checkpoint. The initial evaluation is eligible for best
selection. Counters and evaluation histories restart at zero for each level.
No earlier-level replay occurs. The baseline (`hardest_fresh`) initializes a
new policy and new normalization statistics; it loads nothing from curriculum
training. Reward weights, PPO settings, hardest-track definition, episode budget,
and evaluation seeds match between the final curriculum level and baseline.

Each `level_0/` through `level_5/` and `hardest_fresh/` contains:

- Per-seed configs, logs, checkpoints, and evaluation records.
- `learning_curves.png`, `asymptotic_performance.png`, `time_to_threshold.png`.
- `seed_metrics.csv` and `summary.json`.

Local stage IDs are zero in each phase because its config contains just that
track; the root `protocol.json` records original curriculum indices and names.
The current success threshold is 80%, measured at the first evaluation crossing.
Asymptotic performance is estimated from evaluations in the final 10% of that
phase's episode budget; it does not establish convergence. Transfer selection
uses distance, independently of the success threshold. With one seed, plots
show that run only and no across-seed standard deviation.

The root also contains `comparison_asymptotic_performance.png`,
`comparison_time_to_threshold.png`, and `comparison.json`. The threshold
comparison includes both hardest-level steps alone and total steps including
all previous levels. A policy already meeting threshold on arrival has zero
hardest-level steps to threshold. Unreached runs are labeled at their budgets;
means exclude them and are labeled reached-only. Performance comparisons use
final-window averages, not the best checkpoint's evaluation. The curriculum
agent receives six times the training episodes of the fresh baseline, so this
is a transfer comparison at equal hardest-track exposure, not an equal-total-
compute comparison. Actual environment steps are included in the JSON.

Regenerate every plot without training:

```bash
python -m Curriculum_Training_David.curriculum_experiment report
```

Prepare a new experiment with multiple independent seeds (or a smaller test
budget), then use its output path for `run` and `report`:

```bash
python -m Curriculum_Training_David.curriculum_experiment prepare --seeds 4 --episodes 10000 --output Curriculum_Training_David/experiments/curriculum_comparison_4seeds
python -m Curriculum_Training_David.curriculum_experiment run --output Curriculum_Training_David/experiments/curriculum_comparison_4seeds
```

`--seeds` and `--episodes` apply during preparation. Prepared configs are frozen;
subsequent edits to `config.py` do not change them. Existing run directories are
never overwritten; interrupted experiments require a new output directory.
Multi-seed plots average seed-level results equally and show sample SD where
available. Tests include a short real two-level training transfer followed by
a fresh-policy baseline and plot generation:

```bash
python -m unittest Curriculum_Training_David.test_curriculum_experiment Curriculum_Training_David.test_threshold_experiment
```

### Automatic curriculum videos

New `curriculum_experiment run` launches export `best_run.mp4` for each seed
immediately after each phase completes, including `hardest_fresh`. Videos use
that phase's best-distance checkpoint and its best episode among configured
video evaluation candidates. This is best-case behavior, not a mean trajectory.
Rendering adds runtime and requires local graphics access. Export errors are
logged to `seed_N_video.log` and do not stop subsequent training phases.
Use `run --no-videos` to skip exports. For completed or already-running experiments,
export all videos after training finishes without retraining:

```bash
python -m Curriculum_Training_David.curriculum_experiment videos --output Curriculum_Training_David/experiments/designer_comparison_03
```

The videos command regenerates existing videos. Already-running runner processes
do not pick up the new automatic-export behavior.
