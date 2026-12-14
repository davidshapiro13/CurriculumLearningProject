# Environment Designer

Edit `config.py` here to design new tracks. It starts as an independent copy of
`Curriculum_Training_David/config.py`; changes here do not alter existing runs or
the original config. The simulator and preview layout reuse the original package.

## Make an image

Double-click **Preview.command** in Finder. It generates all levels and opens
`overview.png`. No training is performed. Each run creates a new folder under
`previews/`, with one full-size PNG per level and a combined overview.
The floor is plain light gray, and raised terrain/walls are blue-gray. These
colors are applied only to previews; physics and training visuals are unchanged.

Or, from the repository root:

```bash
source .venv/bin/activate
python -m Environment_Designer.preview
# Preview just the fourth level (indices start at zero):
python -m Environment_Designer.preview --stage 3
```

## Design tracks

Find `CURRICULUM_STAGES` in `config.py`. Add, remove, or reorder entries there.
For example:

```python
dict(name='narrow_stairs', width=2.0, walls=1.5, length=20,
     terrain=[dict(type='steps', start=6, count=6, rise=0.08, run=0.5,
                   top=1.0, down=True)]),
```

- `width`: distance across the corridor in meters; smaller brings walls closer.
- `walls`: wall height in meters; zero removes walls.
- `length`: finish distance along the route.
- Steps: `count` ascending steps, `rise` height per step, `run` depth per step,
  `start` distance along track, `top` landing length, `down` adds descending stairs.
- `path`: straight segments and turns; examples are in the copied config.
- Other terrain: hurdles, blocks, and ramps; syntax is documented in the config.

Keep stairs and their descent inside the track length. The total staircase
height (`count * rise`) and walls must fit beneath `ENV_TERRAIN_MAX_HEIGHT`
with at least 0.02 m clearance. The terrain grid must cover the entire route.
A preview reports validation errors if a supported constraint is violated.

## Train the design later

Prepare a new experiment using this config explicitly:

```bash
python -m Curriculum_Training_David.curriculum_experiment prepare \
  --config Environment_Designer/config.py --seeds 1 \
  --output Curriculum_Training_David/experiments/custom_environments_01
python -m Curriculum_Training_David.curriculum_experiment run \
  --output Curriculum_Training_David/experiments/custom_environments_01
```

Preparation freezes your design. Later design edits require a new preparation
and a new output directory. The last entry is the hardest-track baseline.

## Descending-only stairs

Supported terrain entry:

```python
dict(type='down_steps', start=3, count=4, rise=0.08, run=0.5)
```

The starting platform is `count * rise` meters high (0.32 m here). The first
drop occurs at `start`; each following drop is `run` meters farther along.
The agent spawns on the platform automatically. `count` must be a positive
integer and `start` positive. Walls retain their existing absolute height, so
their clearance above the platform is lower. Features combine by maximum height;
overlapping blocks or stairs can cover the descent. The platform extends back
to the track's run-up boundary. Keep the whole descent before the finish.

A separate ready-to-use example leaves your current curriculum untouched:

```bash
python -m Environment_Designer.preview --config Environment_Designer/down_stairs.py
```

To train only on this track, pass `--config Environment_Designer/down_stairs.py`
to `Curriculum_Training_David.threshold_experiment prepare --seeds 1 --output <new-folder>`,
then run that prepared experiment as usual.

## Ascending-only stairs followed by a flat platform

Use `steps` with `down=False`:

```python
dict(name='up_stairs', width=3.0, walls=1.5,
     terrain=[dict(type='steps', start=3, count=4, rise=0.08, run=0.5,
                   down=False)])
```

The agent begins on the ground, climbs four steps, then stays on the 0.32 m
platform through the finish. With `down=False`, `top` does not limit the platform.
This can be its own curriculum entry, separate from `down_steps`.
A standalone example is available without changing your current curriculum:

```bash
python -m Environment_Designer.preview --config Environment_Designer/up_stairs.py
```

To train only this example, use `--config Environment_Designer/up_stairs.py`
when preparing a single-stage threshold experiment.

## Stable finish requirement

New designer experiments use `ENV_FINISH_HOLD_SECONDS = 1.0`. Crossing the finish
starts a timer; the policy continues acting and must remain beyond the finish
for one simulated second without a detected fall. During this period, torso
vertical-axis alignment must stay at least `ENV_FINISH_MIN_TORSO_UP = 0.7`
(about 45 degrees maximum tilt). Excessive tilt counts as `finish_posture` failure,
uses the existing fall penalty, and receives no finish bonus. Contact failures
still follow the configured contact rule. Retreating behind the line restarts
the timer. The episode time limit still applies: timing out before confirmation
is not success. Terrain should provide safe room beyond the finish.

Set the hold duration to zero for the original immediate-finish behavior.
Saved configs without this option retain immediate finishing, so existing
results/videos are not silently reinterpreted. Prepare a new experiment after
changing these settings; running processes do not pick them up. The torso-angle
rule detects major tipping, not every possible loss of balance.
