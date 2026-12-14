# Train a MuJoCo Humanoid with PPO

`Training_run` trains Gymnasium's stock 17-motor Humanoid to move forward using
Proximal Policy Optimization (PPO). It includes configurable rewards, episode
logging, policy checkpoints, and video export.

**Edit [config.py](config.py) to change settings. Run all commands below from
the repository root—the folder containing `Training_run/`.**

## 1. Set up Python

If the project environment already exists, activate it:

```bash
source .venv/bin/activate
```

For a fresh environment, use a Python installation compatible with the pinned
packages (this project was tested with Python 3.10):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On an Apple Silicon Mac, use native ARM Python. Verify the active interpreter:

```bash
python -c "import platform, mujoco, stable_baselines3; print(platform.machine()); print('Imports work')"
```

It should print `arm64` on Apple Silicon. An environment created with Intel
Python needs to be recreated with native Python; installing packages again
inside it does not change its architecture.

## 2. Start training

Train for a specified number of episodes:

```bash
python -m Training_run train --episodes 10000 --run Training_run/runs/attempt_01
```

Or use `TRAIN_EPISODES` from `config.py`:

```bash
python -m Training_run train --run Training_run/runs/attempt_02
```

Omit `--run` to create a uniquely timestamped folder under `Training_run/runs/`.
An explicitly named output folder must not already exist.

`--episodes` counts **completed training episodes**, not action steps or
optimization updates. Evaluation trials do not count toward this budget.
Training starts from a randomly initialized policy each time; successful
running is not guaranteed by completing a particular episode count.

Progress prints approximately every 15 seconds, including completed episodes,
training steps, and an estimated remaining time. That ETA can change as episodes
get longer. It estimates the requested training budget, not time until the
humanoid learns to run.

### Stop training

Press **Ctrl-C** to stop and save the latest policy and normalization statistics.
The current CLI has **no resume command**. Interrupted checkpoints can still be
used for evaluation, but starting `train` again starts a fresh policy in another
folder. The video command uses the saved `best` checkpoint, not `latest`.

### PPO rollout detail

PPO updates after collecting full rollouts (`PPO_N_STEPS`, currently 512).
Stopping at exactly the requested episode count can leave a partial rollout;
Stable-Baselines3 discards that partial rollout without an optimization update.
Very short runs may finish before any update, and the script prints a warning.
Use more episodes for learning; shorter rollouts are useful for quick code tests.

## 3. Generate and watch a video

After training, export a video from its best saved policy:

```bash
python -m Training_run video --run Training_run/runs/attempt_01
```

The default output is:

```text
Training_run/runs/attempt_01/best_run.mp4
```

On macOS, open it with:

```bash
open Training_run/runs/attempt_01/best_run.mp4
```

To evaluate more candidates and choose a destination:

```bash
python -m Training_run video \
  --run Training_run/runs/attempt_01 \
  --episodes 10 \
  --seed 20000 \
  --output running.mp4
```

For automatic video export after training:

```bash
python -m Training_run train \
  --episodes 10000 \
  --run Training_run/runs/attempt_03 \
  --video
```

Video generation evaluates the best policy without exploration noise, selects
one candidate, then replays its seed to render it. A successful candidate is
preferred; among successful candidates, fewer steps is better. If all fail,
the candidate with greatest forward distance is selected. A JSON file beside
the video records the candidate results and selected seed.

**A best-case video is not a success-rate measurement.** Check the multi-episode
metrics too. Training does not render, but video export requires working graphics
access on the machine running it.

## 4. Adjust settings in one file

[config.py](config.py) contains plain Python variables. For example:

```python
TRAIN_EPISODES = 10000
ENV_FINISH_DISTANCE = 20.0
ENV_MAX_EPISODE_STEPS = 1000

REWARD_UPRIGHT_WEIGHT = 5.0
REWARD_FORWARD_VELOCITY_WEIGHT = 1.25
REWARD_FALL_PENALTY = 200.0
REWARD_FINISH_BONUS = 500.0
REWARD_FORWARD_REACH_WEIGHT = 0.5
REWARD_FORWARD_REACH_METERS = 0.35

PPO_LEARNING_RATE = 3.56987e-5
PPO_GAMMA = 0.95
```

| Prefix | Controls |
| --- | --- |
| `ENV_` | Finish distance, time limit, reset noise, simulation/control settings |
| `REWARD_` | Reward weights, posture/speed targets, knee and foot-reach shaping |
| `PPO_` | Learning rate, rollout and batch sizes, discounting, network architecture |
| `TRAIN_` | Episode count, seeds, evaluation frequency, CPU thread count |

Changes apply when a run starts. They do not alter an already-running process
or a saved policy. CLI `--episodes` overrides `TRAIN_EPISODES`; video options
can override its saved evaluation count and video seed.

For separate experiment settings:

```bash
cp Training_run/config.py Training_run/config_experiment.py
# Edit config_experiment.py, then:
python -m Training_run train \
  --config Training_run/config_experiment.py \
  --run Training_run/runs/experiment_01
```

Change one setting or a small related group at a time. Compare finish rate,
distance, survival, and videos. Do not compare raw returns as if they meant the
same thing after changing the reward equation. Episode budgets can produce
different training-step counts, so check `run.json` when comparing experiments.

## Episode rules

Each episode resets near the stock standing pose with small position and
velocity perturbations. The humanoid is unsupported and gravity is enabled.

| Ending | Condition | Default terminal reward |
| --- | --- | --- |
| Fall | Any non-foot body touches the floor | −200 |
| Finish | Center of mass advances 20 meters in world +X from the start | +500 |
| Timeout | 1,000 policy actions without a fall or finish | No extra terminal reward |

Contacts and finish distance are checked after each physics substep. Positive-
distance proximity contacts are not falls. A fall takes precedence over a
simultaneous finish. Sideways travel and loops do not accumulate finish distance.
There is no height-based or sideways-angle failure condition.

With the defaults, one action advances up to five 0.003-second physics steps:
about 66.7 actions per simulated second, or 15 seconds for a full episode.
A fall or finish can stop an action early. Falls and finishes are terminal
states; a timeout is reported as truncation.

## Reward components

The default `per_action` mode uses the following components. These are tunable
objectives, not guarantees of a natural gait.

| Component | Default behavior |
| --- | --- |
| Forward velocity | `1.25 ×` forward center-of-mass velocity |
| Standing height | Up to +5 near root height 1.4 m; Gaussian tolerance 0.15 m; zero on a fall |
| Heading | Forward alignment of torso/pelvis weighted 0.5 each, feet 0.25 each |
| Motor effort | Subtract `0.2 × sum(motor_commands²)` |
| External contact | Subtract `min(5e-7 × sum(external_force_and_torque_components²), 10)` |
| Forward foot reach | Small capped bonus for an advancing swing foot ahead of the pelvis |
| Fall / finish | One-off terminal penalty or bonus from the table above |

Core per-action terms are **not multiplied by elapsed time**. The standing-height
term measures root height, not head height or torso tilt.

Forward reach is a secondary objective, capped at 0.5 total per action. It
requires upright posture, forward motion, an unplanted foot with at least 3 cm
clearance, and forward foot motion relative to the pelvis. The reach target is
35 cm; exceeding it earns no extra reward. Both legs use the same formula and
their scores are averaged. Holding a foot out stops earning the bonus once it
stops advancing. This does not itself enforce alternating footfalls.

Additional distance, target-speed, sideways-motion, rhythmic-knee, and action-
change terms default to zero. Their settings are exposed for experiments.
Optional speed, sideways and knee terms are time-scaled, so their numerical
weights are not directly comparable with the core per-action weights.
`REWARD_HEADING_WEIGHT` only applies in `time_scaled` mode; in `per_action` mode,
use the individual torso, pelvis, and foot heading weights.

Enabling knee or action-change shaping automatically expands the observation
from 348 to 369 values so gait phase and previous actions are observable. Start
a fresh run when changing this; checkpoints with different input dimensions
are incompatible. The forward-reach bonus does not change observation size.

## Policy and learning settings

### Flat feet with controlled ankles

To train from scratch with restored_01's settings and flat feet with ankles:

```bash
python -m Training_run train --config Training_run/experiments/ankles_only.json --run Training_run/runs/ankles_only_01 --video
```

This experiment uses `foot_shape = 'ankled'` and
`assets/humanoid_ankle_feet.xml`. Each foot has two motorized hinge joints
with a shared pivot at the base of the shin: pitch (local Y, -30 to +45
degrees) and roll (local X, -20 to +20 degrees). These are initial simulation
limits, not a calibrated anatomical model. Motor gears are 100 for pitch
and 60 for roll, with commands bounded by ±0.4. Joint damping is 2 and
armature is 0.01; these settings are editable in the XML.

There are 21 torque actions and 360 observations. The existing 17 motors
keep their order; the appended controls are right pitch, right roll, left
pitch, left roll. Foot dimensions and mass match the rigid flat-foot model.
The experiment retains restored_01's rewards, constant learning rate, seeds,
and 10,000-episode budget. Relative to restored_01 it changes both foot shape
and ankle articulation; compare with feet_only_01 to isolate articulation.
It requires a fresh policy. Older 17-action checkpoints are incompatible.
These mechanics have smoke-test coverage, but walking performance needs a
full training run.


New runs use `ENV_FOOT_SHAPE = 'sphere'`, the original ball-shaped feet.
Optionally select `ENV_FOOT_SHAPE = 'flat'` for elongated, flat-soled box feet,
26 cm long, 10 cm wide, and 6 cm thick. Each extends 19 cm forward and
7 cm backward from the foot body's origin. The model is in
`assets/humanoid_flat_feet.xml`; MuJoCo box sizes are half dimensions.
This is a simple rigid foot approximation, without articulated ankles or toes.
Foot mass and the nominal sole height match the original spherical feet;
the contact surface and rotational inertia change. Clearance rewards account
for the lowest corner of a rotated foot, and foot-floor contacts remain allowed.
Set `ENV_FOOT_SHAPE = 'sphere'` for the stock model. Start fresh training after
changing the feet. Each run saves its selected geometry in `model.xml`, so
evaluation and videos of existing runs keep their original model.

The default policy sees 348 simulator measurements including joint/root state,
body inertia and velocity, actuator forces, and external forces. It does not
use images. With the default `ENV_CONTROL_MODE = 'delta_position'`, its 17
outputs are in `[-1, 1]`. Each requests an offset from that joint's measured
angle at the start of the action: `-1` requests -10 degrees, `0` holds the current
angle, and `+1` requests +10 degrees. Intermediate values request smaller moves.
Set `ENV_MAX_ACTION_DEGREES` in `config.py` to adjust the maximum offset.
Targets respect joint limits; a joint already outside its limits may hold or
move inward, but cannot request farther outward movement.

A proportional/damping controller tracks the fixed target during each action,
recomputing motor commands every physics step within the existing motor limits.
Tune `ENV_POSITION_KP` and `ENV_POSITION_KD` for its stiffness and damping.
These initial gains have not been validated in a long training run.
The 10-degree bound limits requested targets, not actual physical displacement:
momentum, gravity, and collisions can cause overshoot. Targets are recomputed
from measured angles each action rather than accumulating unreachable targets.

Start a fresh training run after changing control mode: old policies learned
different action meanings. `ENV_CONTROL_MODE = 'native'` restores the original
torque commands in `[-0.4, 0.4]`. Existing run snapshots retain their saved mode.

PPO uses separate actor and critic networks with two 256-unit ReLU layers.
Defaults include 512-step rollouts, batches of 256, five optimization epochs,
peak learning rate `3.56987e-5`, discount `0.95`, and GAE lambda `0.9`. Configuration
also exposes exploration, gradient clipping and loss weights. `PPO_N_STEPS`
must be divisible by `PPO_BATCH_SIZE`, and both must be at least 2.

The default `PPO_LR_SCHEDULE = 'cosine_warmup'` increases the learning rate
linearly from 10% of the peak to the peak over the first 5% of completed
episodes, then follows a half cosine down to 10% by the episode budget.
Tune `PPO_LR_WARMUP_FRACTION`, `PPO_LR_MIN_RATIO`, and `PPO_LEARNING_RATE`
in `config.py`, or select `'constant'` to disable scheduling. Progress uses
completed episodes because the timestep budget is only an upper bound.
PPO samples the rate at each rollout update; short runs may skip the peak
or end before an update at the final rate. Older configurations without
`lr_schedule` retain their constant learning rate. Saved checkpoints retain
the schedule and its episode progress.

Observation and reward statistics are normalized during training. Evaluation
uses frozen observation normalization and reports raw rewards. Always keep a
policy with its matching normalization file.

## Results and checkpoint selection

Evaluation runs before training, periodically at rollout boundaries, and after
normal completion. Defaults are five fixed evaluation seeds and an evaluation
interval of 100 training episodes. These evaluations are separate from training.

Policies are ranked by highest mean success rate, then mean forward distance,
then mean raw reward. The best checkpoint can remain the untrained baseline if
training never improves those metrics. Video evaluation uses a separate seed
range by default.

| Artifact in the run folder | Contents |
| --- | --- |
| `best.zip`, `best_normalization.pkl` | Best evaluated policy and matching statistics |
| `latest.zip`, `latest_normalization.pkl` | Most recently saved policy and matching statistics |
| `best_metrics.json` | Evaluation that selected the best checkpoint |
| `evaluations.jsonl` | Evaluation summaries and individual episode results |
| `episodes.csv` | Training episode length, distance, outcome, and return |
| `reward_terms.jsonl` | Component-by-component reward totals for training episodes |
| `run.json` | Requested/completed episodes, actual training steps, update count, status, package versions |
| `config.py`, `config.json` | Selected Python settings, when supplied, and resolved settings snapshot |
| `model.xml`, `rewards.py`, `source/` | Model, reward implementation, and source snapshots |
| `best_run.mp4`, `best_run.json` | Exported video and its candidate-selection report |

Generated snapshots are not another settings file to maintain. Evaluation loads
the run's saved config, model and reward code. It still uses the installed
`environment.py`; `source/` is an audit snapshot, not an automatically executed
copy. Keep existing run snapshots intact when making other experiments.

Default `runs/` artifacts are ignored by Git; video files are also ignored by
the repository rules. Back up valuable runs separately.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `No module named Training_run` | Run from the repository root using `python -m Training_run ...`. |
| `FileExistsError` for the run folder | Choose an unused `--run` name, or omit it for a timestamped folder. |
| Missing package / import error | Activate `.venv` and install the root `requirements.txt`. |
| MuJoCo reports Intel Python on Apple Silicon | Recreate the environment with a native ARM interpreter. |
| No PPO update occurred | The episode budget was too short to complete a rollout; increase it. |
| Video still shows the same behavior after editing rewards | Edits affect future training, not the weights of an already-saved policy. |
| Graphics-context error during export | Run video generation in a local session with working graphics access. |
| Model input-size mismatch | Use a policy, config and normalization from the same run; do not mix snapshots. |

## Code layout and checks

| File | Responsibility |
| --- | --- |
| `config.py` | User-editable settings |
| `settings.py` | Load and validate settings |
| `environment.py` | MuJoCo dynamics, observations, reset and episode rules |
| `rewards.py` | Reward formulas; edit only to introduce a different formula |
| `train.py` | PPO, episode counting, logging and checkpoint saves |
| `evaluation.py` | Policy evaluation, ranking and video export |
| `__main__.py` | Command-line interface |
| `test_running.py` | Reward, environment and training-pipeline checks |

```bash
python -m Training_run train --help
python -m Training_run video --help
python -m unittest Training_run.test_running
```

Tests check contact/finish precedence, exact episode counting, real PPO updates,
control mapping, rewards, and forward-reach gates. Passing tests verifies the
implementation—not that the agent has learned to run reliably.

## Homework 3 gait reward experiment

```bash
python -m Training_run train --config Training_run/experiments/walking_gait.json --run Training_run/runs/walking_gait_01 --video
```

This starts a fresh 10,000-episode run with original spherical feet, 17 torque
controls, and restored_01 PPO settings (constant learning rate, gamma 0.95).
Episodes end on non-foot ground contact or truncate at 1,500 policy actions
(about 22.5 simulated seconds). There is no distance finish condition or bonus.
The experiment is selected explicitly with `--config`; older configs retain
their episode rules and reward formulas.

The reward matches Homework 3 reward_3: 200 times forward displacement, -200
on falling, the existing Gaussian height reward (maximum 5 at 1.4 m), and
heading weights 0.5 for torso/pelvis and 0.25 for each foot. It adds a step-size
bonus of `clip(abs(left_foot_x - right_foot_x) / 0.6, 0, 1)` per action and
2 per alternating qualifying footfall. Both bonuses require forward speed
strictly above 0.3 m/s and no fall. Step size measures separation, not a
completed stride. Effort/contact penalties are absent.

Footfalls are tracked every physics step. A landing qualifies after at least
0.05 seconds airborne and 0.1 m forward foot travel. The first qualifying
landing establishes the previous foot; subsequent opposite-foot landings earn
bonuses. Simultaneous landings reset that sequence without a bonus. Nine
tracker values (contacts, air times, travel, and previous-foot encoding) are
added to observations, giving 357 inputs. Previous 348-input policies are
incompatible; start fresh training.

Evaluation reports mean distance, episode length in actions, fall rate, and
return. Best checkpoints and video candidates are ranked by reward for this
experiment. The legacy `success` field remains false for compatibility and
is not used to rank this experiment. Saved older runs retain their ranking.

## Gait experiment with knee bending

```bash
python -m Training_run train --config Training_run/experiments/walking_gait_knees.json --run Training_run/runs/walking_gait_knees_01 --video
```

This new configuration copies the current walking_gait settings, including
height tolerance 0.30 and gamma 1, and adds knee shaping. The original gait
configuration is unchanged. Episodes still end on falls or 1,500 actions.

Each knee tracks a sinusoidal target between -10 and -65 degrees, with the
other knee half a cycle out of phase. Frequency is `gait_frequency_hz` (1.4 Hz).
The score is `exp(-mean(((angles - targets) / tolerance)^2))`, with tolerance
25 degrees. It is multiplied by elapsed simulation time, `knee_weight = 30`,
forward-speed scaling (full at 0.5 m/s), torso-up alignment, and the existing
Gaussian height score. The knee bonus is zero on falls or at speeds <= 0.3 m/s.
Its maximum is 0.45 for a normal 0.015-second action. It rewards alternating
bends at a prescribed rhythm, not arbitrary knee velocity; it does not itself
guarantee correct swing/support timing or natural walking.

Enabling knees exposes gait phase and the existing extended state to the
policy, increasing observations from 357 to 378 while retaining 17 torque
actions. Start a fresh run. Tune `knee_weight`, `knee_straight_degrees`,
`knee_bent_degrees`, `knee_tolerance_degrees`, and `knee_speed_gate` in the new
JSON file. Reward logs include a separate `knees` term. Compare distance,
survival, and videos with the original gait run; total rewards now include
an extra bonus.

## Distance-first gait with contact-based knees

```bash
python -m Training_run train --config Training_run/experiments/walking_gait_distance_knees.json --run Training_run/runs/walking_gait_distance_knees_01 --video
```

This experiment uses 300 reward per forward meter, 30 per qualifying alternating
landing, and maximum per-action bonuses of 1 each for step size and contact-based
knee positioning. A supported knee targets -10 degrees; an airborne knee targets
-55 degrees. The knee bonus requires exactly one foot in contact, forward speed
above 0.3 m/s, and no fall. Both nearly straight knees incur a smooth penalty
up to 1 while moving. Height weight is 0.5; torso, pelvis, and each foot have
heading weight 0.1. These initial weights do not guarantee a natural gait.

Other v2 settings remain: 10,000 episodes, 1,500-action timeout, spherical feet,
17 torque actions, height tolerance 0.3, constant learning rate, gamma 1.
`knee_reward_mode = 'contact'` selects the new knee formula. Existing configs
with straight-knee penalty settings also use contact mode; older configs retain
their rhythm formula. Compare distance, alternating landings, and knee angles,
not just return, when judging the resulting policy.

## Uploaded velocity-tracking reward experiment

```bash
python -m Training_run train --config Training_run/experiments/velocity_tracking.json --run Training_run/runs/velocity_tracking_01 --video
```

Formula file: `rewards_velocity_tracking.py`. This separate experiment uses the
nine weights in the uploaded quadruped table, each multiplied by action dt:
linear tracking 1, yaw tracking 0.5, vertical velocity 4, roll/pitch velocity
0.05, joint motion 0.001, joint torque 0.00002, action rate 0.25, collisions
0.001, feet air time 2. Tracking uses exp(-squared error / 0.25).

Explicit adaptation choices (the image is not a complete implementation):
- Two feet, original humanoid torque controls and spherical feet.
- Fixed desired torso-local velocity [1, 0] m/s and yaw rate 0 rad/s.
- Body velocities use torso-local axes; when tilted, local Z differs from
  gravity-aligned world Z. This follows a body-velocity interpretation of v_b.
- Joint acceleration is the finite difference of joint velocities over the
  action; torque is generalized actuator torque at the action's end.
- Action-rate cost uses squared consecutive torque-command differences,
  without dividing by dt. The image instead denotes joint-position targets.
- Air-time bonus sums (completed air time - 0.5 seconds) only on touchdown;
  touchdown detection runs each physics step. No extra speed gate or clipping.
- Collisions count penetrating/touching non-foot floor contact pairs at the
  end of the action; foot-floor and self contacts do not count.

There are no additional height, distance, heading, knee, or fixed fall rewards.
Episodes still end on a fall or truncate at 1,500 actions. The 10,000-episode
budget and PPO settings are copied from the weight-3 experiment. Observations
include foot air times/contact flags and previous actions (369 values total).
Train fresh. New run snapshots include the separate formula file. This is an
adaptation for comparison, not an exact reproduction of the unknown source's
controller, contact rules, or training pipeline.

## Alternating-footfall weight 10: fall/distance grid

`python -m Training_run.reward_search --output Training_run/searches/alternating10_grid_01 --workers 2`

Runs all nine combinations of fall penalty magnitudes [100, 200, 1000]
(subtracted from reward) and distance weights [100, 200, 500], with alternating
footfall weight 10. Other settings come from walking_gait_knees_v2_weight3.json.
The default budget is 10,000 episodes per trial, seed 0, two concurrent CPU
processes. The output folder must be new. Each run has a separate log/config.

After training, each final (`latest`) checkpoint is evaluated on the same 20
fresh seeds 30000–30019. Checkpoint selection during training retains the
experiment's own reward rule, but search evaluation uses latest to avoid
comparing best checkpoints selected under different reward scales. This is
one training seed per combination, not a multi-seed robustness estimate.

Outputs: summary.csv / summary.json, distance_moving_average_100.png / .pdf,
per-trial search_evaluation.json, and completion.json. Plots use trailing full
100-episode windows and do not pad the initial 99 episodes. They show training
episodes (stochastic actions), not deterministic evaluation trials. Panels
share axes, grouping lines by negative fall penalty. Episode budgets imply
different action-step totals; the summary includes training steps.

To refresh a report while the search is running:
`python -m Training_run.reward_search --output Training_run/searches/alternating10_grid_01 --report-only`
