"""Adjustable settings for humanoid training and evaluation.

Settings are captured when training starts. Saved runs use their own snapshots.
"""

# Episode rules and simulation.
# Distances are in meters; frame skip is physics steps per policy action.
ENV_FINISH_DISTANCE = 20.0
ENV_MAX_EPISODE_STEPS = 1000
ENV_FRAME_SKIP = 5
ENV_RESET_NOISE = 0.01
ENV_GAIT_FREQUENCY_HZ = 1.4
ENV_OBSERVATION_MODE = 'extended'
ENV_CONTROL_MODE = 'native'
ENV_RESET_STYLE = 'state_noise'  # Perturb starting positions and velocities.

# Terrain heightfield shared by every track. Fixed for a whole run: tracks only
# rewrite its heights. Covers x from -5 to 45 m and y from -25 to 25 m by default.
ENV_TRACK_WIDTH = 3.0  # Default width that terrain features and walls span (m).
ENV_TERRAIN_CENTER = [20.0, 0.0]
ENV_TERRAIN_HALF_SIZE = [25.0, 25.0]
ENV_TERRAIN_CELL = 0.05  # Grid spacing (m); step edges are sharp to about this size.
ENV_TERRAIN_MAX_HEIGHT = 2.0  # Tallest terrain any track may use (m).

# Curriculum: the tracks, easiest first. Each stage is a dict:
#   name     label shown in logs and videos
#   length   finish distance along the path (default ENV_FINISH_DISTANCE)
#   width    terrain/wall width (default ENV_TRACK_WIDTH)
#   path     list of dict(straight=m) and dict(turn=degrees, radius=m);
#            positive turn = left. The path continues straight after the list.
#   terrain  list of features placed by distance along the path (all heights >= 0):
#            dict(type='steps', start, count, rise, run, top=1.0, down=True)
#            dict(type='hurdle', at, height, depth=0.1)
#            dict(type='block', start, length, height)
#            dict(type='ramp', start, length, rise, top=None, down=False)
#   walls    side wall height in meters (0 = none); touching a wall counts as a fall
# CURRICULUM_STAGES = [
#     dict(name='straight', walls=1.5),
#     dict(name='gentle_left', walls=1.5, path=[dict(straight=3), dict(turn=30, radius=30)]),
#     dict(name='s_curve', walls=1.5, path=[dict(straight=3), dict(turn=40, radius=15), dict(turn=-40, radius=15)]),
#     dict(name='low_steps', walls=1.5, terrain=[dict(type='steps', start=6, count=3, rise=0.03, run=0.6)]),
#     dict(name='steps', walls=1.5, terrain=[dict(type='steps', start=6, count=4, rise=0.08, run=0.5)]),
#     dict(name='curve_and_steps', walls=1.5, path=[dict(straight=3), dict(turn=45, radius=20)],
#          terrain=[dict(type='steps', start=10, count=3, rise=0.06, run=0.5)]),
# ]
CURRICULUM_STAGES = [
    dict(name='straight', width=3.0, walls=1.5),
    dict(name='low_steps_up',   width=3.0, walls=1.5, terrain=[dict(type='steps', start=3, count=4, rise=0.03, run=0.6, down=False)]),####
    dict(name='up_stairs',      width=3.0, walls=1.5, terrain=[dict(type='steps', start=3, count=4, rise=0.08, run=0.5, down=False)]),####
    dict(name='s_curve',        width=3.0, walls=1.5, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)]),
    dict(name='low_steps_down', width=3.0, walls=1.5, terrain=[dict(type='down_steps', start=1, count=4, rise=0.03, run=0.6)]),
    dict(name='down_stairs',    width=3.0, walls=1.5, terrain=[dict(type='down_steps', start=1, count=4, rise=0.08, run=0.5)]),####
    dict(name='full_stairs',    width=3.0, walls=1.5, terrain=[dict(type='steps', start=1, count=4, rise=0.08, run=0.5)]),
    dict(name='s_curve_and_steps', width=3.0, walls=1.5, path=[dict(straight=3), dict(turn=30, radius=7.5), dict(turn=-30, radius=7.5)],
         terrain=[dict(type='steps', start=1, count=4, rise=0.08, run=0.5)]),
]
# 'success': advance when evaluation success on the current stage reaches the threshold.
# 'episodes': advance every CURRICULUM_EPISODES_PER_STAGE training episodes.
CURRICULUM_ADVANCE = 'success'
CURRICULUM_SUCCESS_THRESHOLD = 0.8
CURRICULUM_MIN_EPISODES = 500  # Minimum training episodes on a stage before advancing.
CURRICULUM_EPISODES_PER_STAGE = 2000
CURRICULUM_REPLAY_FRACTION = 0.2  # Share of episodes drawn from earlier stages.
CURRICULUM_START_STAGE = 0
CURRICULUM_EVALUATE_EARLIER = True  # Also evaluate earlier stages to spot forgetting.

# Active reward weights and targets. Continuous rewards are per action.
# Fall penalties are subtracted; finish bonuses are added once per episode.
REWARD_FALL_PENALTY = 200.0
REWARD_WALL_CONTACT_PENALTY = 100.0  # Added once on a wall hit; also ends as a fall.
REWARD_FINISH_BONUS = 500.0
REWARD_UPRIGHT_WEIGHT = 5.0
REWARD_STANDING_HEIGHT = 1.4
REWARD_HEIGHT_TOLERANCE = 0.15
REWARD_EFFORT_COST = 0.2
REWARD_FORWARD_VELOCITY_WEIGHT = 1.25
REWARD_CONTACT_COST = 5e-07
REWARD_CONTACT_COST_CAP = 10.0
REWARD_TORSO_HEADING_WEIGHT = 0.5
REWARD_PELVIS_HEADING_WEIGHT = 0.5
REWARD_FOOT_HEADING_WEIGHT = 0.25

# Small secondary bonus for a foot reaching forward during its swing.
# Maximum total bonus per action; compare with the upright reward of 5.0.
REWARD_FORWARD_REACH_WEIGHT = 0.5
REWARD_FORWARD_REACH_METERS = 0.35  # Foot ahead of pelvis; no extra reward beyond this.
REWARD_FORWARD_REACH_CLEARANCE = 0.03  # Minimum foot-bottom height above the floor.
REWARD_FORWARD_REACH_SPEED = 0.5  # Body speed at which the movement gate reaches 1.
REWARD_FORWARD_REACH_SWING_SPEED = 1.0  # Foot speed forward relative to pelvis.
REWARD_FORWARD_REACH_MIN_UP = 0.8  # No bonus when the torso tilts too far.

# PPO learning and neural-network settings.
# N_STEPS is rollout length; N_EPOCHS is optimization passes per rollout.
PPO_LEARNING_RATE = 3.56987e-05
PPO_N_STEPS = 512
PPO_BATCH_SIZE = 256
PPO_N_EPOCHS = 5
PPO_GAMMA = 0.95
PPO_GAE_LAMBDA = 0.9
PPO_CLIP_RANGE = 0.3
PPO_ENT_COEF = 0.00238306
PPO_VF_COEF = 0.431892
PPO_MAX_GRAD_NORM = 2.0
PPO_HIDDEN_LAYERS = [256, 256]
PPO_LOG_STD_INIT = -2.0
PPO_ACTIVATION = 'relu'
PPO_ORTHO_INIT = False

# Run length and evaluation. CLI --episodes overrides TRAIN_EPISODES.
TRAIN_SEED = 0
TRAIN_TORCH_THREADS = 1
TRAIN_EVALUATE_EVERY_EPISODES = 100
TRAIN_EVALUATION_EPISODES = 5
TRAIN_EVALUATION_SEED = 10000
TRAIN_EPISODES = 10000
TRAIN_VIDEO_SEED = 20000

# Gu-inspired gait additions (radians, fixed frequency and speed).
REWARD_JOINT_TRACKING_WEIGHT = 1.5
REWARD_CONTACT_PATTERN_WEIGHT = 1.0
REWARD_HIP_AMPLITUDE = 0.25
REWARD_KNEE_AMPLITUDE = 0.5
REWARD_DOUBLE_SUPPORT_THRESHOLD = 0.2
REWARD_VELOCITY_MATCH_WEIGHT = 0  # Set to 1.2 to enable fixed-speed tracking.
REWARD_TARGET_SPEED = 1.5  # m/s along track; never resampled.
