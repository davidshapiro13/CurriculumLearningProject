"""Physics and episode rules. Reward design lives in rewards.py; tracks live in track.py.

Every measurement the reward sees (progress, speed, heading, height, foot reach) is
taken relative to the current track, so rewards.py works unchanged on any track.
"""
from pathlib import Path
from xml.etree import ElementTree
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from .rewards import calculate_reward
from .track import Grid, Track, normal_of, WALL_THICKNESS, RUNUP

# Flat heightfield cells sit this far below the floor plane, so a flat track
# produces no extra contacts and matches the stock physics exactly.
TERRAIN_SINK = 0.02
# Track observations, present on every track so the observation size never changes.
LOOKAHEAD_METERS = (0.5, 1.0, 2.0, 3.0)  # Centerline points ahead, in the torso's frame.
HEIGHT_SAMPLE_METERS = tuple(round(0.2 * i, 1) for i in range(-1, 11))  # Ground heights along the path.
TRACK_OBSERVATION_SIZE = 4 + 2 * len(LOOKAHEAD_METERS) + len(HEIGHT_SAMPLE_METERS)


def stock_model_path():
    return Path(gym.__file__).parent / 'envs/mujoco/assets/humanoid.xml'


def build_model_xml(config):
    """Stock humanoid plus the run's terrain heightfield (all heights start at zero)."""
    # Edited as XML: MjSpec would write every (zero) height into the file.
    env = config['environment']
    grid = Grid.from_config(env)
    root = ElementTree.parse(stock_model_path()).getroot()
    foot_shape = env.get('foot_shape', 'stock')
    if foot_shape not in ('stock', 'human'):
        raise ValueError('environment.foot_shape must be stock or human')
    if foot_shape == 'human':
        # Flat 26 x 11 x 5 cm soles, extending farther toward the toes (+x).
        # Keep the stock sole elevation and mass; inertia follows the new shape.
        stock = mujoco.MjModel.from_xml_path(str(stock_model_path()))
        for side in ('left', 'right'):
            geom = next(g for g in root.iter('geom') if g.get('name') == f'{side}_foot')
            geom.set('type', 'box')
            geom.set('size', '0.13 0.055 0.025')
            geom.set('pos', '0.055 0 0.05')
            geom.set('mass', str(float(stock.body(f'{side}_foot').mass[0])))
    # Planes collide infinitely; their size only sets how far the floor is drawn.
    floor = next(g for g in root.iter('geom') if g.get('name') == 'floor')
    reach = max(abs(grid.cx) + grid.hx, abs(grid.cy) + grid.hy)
    floor.set('size', f"{reach} {reach} {floor.get('size').split()[2]}")
    ElementTree.SubElement(root.find('asset'), 'hfield', name='terrain', nrow=str(grid.nrow), ncol=str(grid.ncol),
                           size=f"{grid.hx} {grid.hy} {env['terrain_max_height']} 0.1")
    ElementTree.SubElement(root.find('worldbody'), 'geom', name='terrain', type='hfield', hfield='terrain',
                           pos=f'{grid.cx} {grid.cy} {-TERRAIN_SINK}', condim='3', friction='1 .1 .1',
                           rgba='0.62 0.55 0.47 1')
    return ElementTree.tostring(root, encoding='unicode')


class RunningEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 67}

    def __init__(self, config, model_path=None, render_mode=None, reward_function=calculate_reward):
        super().__init__()
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('Only rgb_array rendering is supported')
        self.config = config
        self.task = config['environment']
        self.curriculum = config['curriculum']
        self.reward_function = reward_function
        self.model = (mujoco.MjModel.from_xml_path(str(model_path)) if model_path
                      else mujoco.MjModel.from_xml_string(build_model_xml(config)))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.renderer = None
        self.metadata = dict(self.metadata, render_fps=round(1 / (self.task['frame_skip'] * self.model.opt.timestep)))
        self.floor = self.model.geom('floor').id
        self.terrain = self.model.geom('terrain').id
        self.ground = {self.floor, self.terrain}
        self.grid = Grid.from_config(self.task)
        hfield = self.model.hfield('terrain')
        if (int(hfield.nrow[0]), int(hfield.ncol[0])) != (self.grid.nrow, self.grid.ncol):
            raise ValueError('Model heightfield does not match the terrain settings in config')
        self.feet = {self.model.body(f'{s}_foot').id for s in ('left', 'right')}
        self.mass_fraction = self.model.body_mass / self.model.body_mass.sum()
        self.native_controls = self.task.get('control_mode') == 'native'
        self.extended = self.task.get('observation_mode', 'extended') == 'extended'
        self.action_space = (spaces.Box(self.model.actuator_ctrlrange[:, 0].astype(np.float32),
                                        self.model.actuator_ctrlrange[:, 1].astype(np.float32))
                             if self.native_controls else spaces.Box(-1, 1, (self.model.nu,), dtype=np.float32))
        base_size = self.model.nq - 2 + self.model.nv + 22 * (self.model.nbody - 1) + self.model.nv - 6
        # Extended mode adds progress/lateral offset, gait phase, and previous action for Markov state.
        body_size = base_size + (4 + self.model.nu if self.extended else 0)
        # Saved configs without this option keep their original flat observation.
        self.multi_input = self.task.get('multi_input', False)
        if self.multi_input:
            self.observation_space = spaces.Dict({
                'body': spaces.Box(-np.inf, np.inf, (body_size,), dtype=np.float32),
                'track': spaces.Box(-np.inf, np.inf, (TRACK_OBSERVATION_SIZE,), dtype=np.float32)})
        else:
            self.observation_space = spaces.Box(-np.inf, np.inf, (body_size + TRACK_OBSERVATION_SIZE,),
                                                dtype=np.float32)
        self.tracks = {}
        self.stage = int(self.curriculum.get('start_stage', 0))
        self.track_index = None
        self.track = None
        self.heights = None
        self.previous_action = np.zeros(self.model.nu)
        self.start = np.zeros(3)
        self.start_progress = 0.0
        self.start_lateral = 0.0
        self.phase_offset = 0.0
        self.steps = 0
        self.done = True
        self.use_track(self.stage)

    # ----- Tracks and curriculum -------------------------------------------------

    def set_stage(self, stage):
        """Unlock curriculum stages up to `stage`; takes effect at the next reset."""
        if not 0 <= stage < len(self.curriculum['stages']):
            raise ValueError(f'Stage {stage} does not exist')
        self.stage = int(stage)

    def use_track(self, index):
        if index == self.track_index:
            return
        if not 0 <= index < len(self.curriculum['stages']):
            raise ValueError(f"Stage {index} does not exist; this config has {len(self.curriculum['stages'])}")
        if index not in self.tracks:
            track = Track(self.curriculum['stages'][index], self.task['finish_distance'], self.task['track_width'])
            heights = track.heightfield(self.grid)
            if heights.max() + TERRAIN_SINK > self.task['terrain_max_height']:
                raise ValueError(f'Track {track.name} is taller than ENV_TERRAIN_MAX_HEIGHT allows')
            self.tracks[index] = (track, heights)
        self.track, self.heights = self.tracks[index]
        self.flat = not self.heights.any()
        self.track_index = index
        hfield = self.model.hfield('terrain')
        start, count = int(hfield.adr[0]), self.grid.nrow * self.grid.ncol
        # The geom sits TERRAIN_SINK below the floor: flat cells stay hidden under it,
        # raised cells are lifted back by the same amount to their true height.
        lifted = np.where(self.heights > 0, self.heights + TERRAIN_SINK, 0.0)
        self.model.hfield_data[start:start + count] = (lifted / self.task['terrain_max_height']).ravel()
        if self.renderer is not None:  # The renderer caches terrain; rebuild it.
            self.renderer.close()
            self.renderer = None

    def choose_stage(self):
        """Mostly the newest unlocked stage, sometimes an earlier one to prevent forgetting."""
        replay = self.curriculum.get('replay_fraction', 0.0)
        if self.stage > 0 and replay > 0 and self.np_random.random() < replay:
            return int(self.np_random.integers(0, self.stage))
        return self.stage

    def ground_height(self, xy):
        if self.flat:
            return np.zeros(np.shape(xy)[:-1])
        return self.grid.sample(self.heights, xy)

    # ----- Measurements ---------------------------------------------------------

    def center(self):
        return self.mass_fraction @ self.data.xipos

    def progress(self):
        return self.track.locate(self.center()[:2])[0] - self.start_progress

    def foot_offsets(self, tangent):
        pelvis = self.data.body('pelvis').xpos[:2]
        return [float((self.data.geom(f'{side}_foot').xpos[:2] - pelvis) @ tangent)
                for side in ('left', 'right')]

    def ground_contacts(self):
        """Bodies touching the floor or terrain."""
        bodies = set()
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            other = b if a in self.ground else a if b in self.ground else None
            if other is not None:
                bodies.add(int(self.model.geom_bodyid[other]))
        return bodies

    def swing_feet(self, before_offsets, tangent, dt):
        contacts = self.ground_contacts()
        offsets = self.foot_offsets(tangent)
        feet = []
        for index, side in enumerate(('left', 'right')):
            geom_id = self.model.geom(f'{side}_foot').id
            position = self.data.geom_xpos[geom_id]
            if self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX:
                rotation = self.data.geom_xmat[geom_id].reshape(3, 3)
                extent = np.abs(rotation[2]) @ self.model.geom_size[geom_id]
            else:
                extent = self.model.geom_size[geom_id, 0]
            clearance = float(position[2] - extent - self.ground_height(position[:2]))
            feet.append(dict(ahead=offsets[index], clearance=clearance,
                             contact=self.model.body(f'{side}_foot').id in contacts,
                             relative_vx=(offsets[index] - before_offsets[index]) / dt if dt > 0 else 0.0))
        return feet

    def phase(self):
        return self.phase_offset + 2 * np.pi * self.task['gait_frequency_hz'] * self.data.time

    def track_observation(self):
        com = self.center()[:2]
        s, lateral, tangent = self.track.locate(com)
        forward = self.data.body('torso').xmat.reshape(3, 3)[:2, 0]
        forward = forward / max(np.linalg.norm(forward), 1e-6)
        left = normal_of(forward)
        heading_error = np.arctan2(tangent @ left, tangent @ forward)  # Path direction seen from the torso.
        ahead, _ = self.track.pose_at(s + np.array(LOOKAHEAD_METERS))
        relative = ahead - com
        samples = np.array(HEIGHT_SAMPLE_METERS)
        centers, tangents = self.track.pose_at(s + samples)
        here = float(self.ground_height(com))
        heights = self.ground_height(centers + lateral * normal_of(tangents)) - here
        return np.concatenate(([lateral, np.sin(heading_error), np.cos(heading_error),
                                self.data.qpos[2] - self.ground_height(self.data.qpos[:2])],
                               np.stack((relative @ forward, relative @ left), axis=1).ravel(), heights))

    def observation(self):
        base = np.concatenate((self.data.qpos[2:], self.data.qvel,
            self.data.cinert[1:].ravel(), self.data.cvel[1:].ravel(),
            self.data.qfrc_actuator[6:], self.data.cfrc_ext[1:].ravel()))
        parts = [base]
        if self.extended:
            s, lateral, _ = self.track.locate(self.center()[:2])
            parts += [[(s - self.start_progress) / self.track.length, lateral - self.start_lateral,
                       np.sin(self.phase()), np.cos(self.phase())], self.previous_action]
        body = np.concatenate(parts).astype(np.float32)
        track = self.track_observation().astype(np.float32)
        if self.multi_input:
            return {'body': body, 'track': track}
        return np.concatenate((body, track))

    def contact_causes_failure(self, body):
        """Optional upper-body-only contact rule; default preserves existing runs."""
        if self.task.get('failure_contact_mode', 'non_foot') == 'above_waist':
            return self.model.body(body).name in {
                'torso', 'right_upper_arm', 'right_lower_arm',
                'left_upper_arm', 'left_lower_arm',
            }
        return body not in self.feet

    def wall_contact_body(self):
        """Detect actual terrain contact in the rasterized side-wall bands.

        Walls share the terrain heightfield. A grid-cell diagonal accounts for
        the sloping edge cells; merely leaving the path is not a collision.
        """
        if not self.track.walls:
            return None
        tolerance = np.hypot(self.grid.dx, self.grid.dy)
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            other = b if a == self.terrain else a if b == self.terrain else None
            if other is None or not hasattr(contact, 'pos'):
                continue
            body = int(self.model.geom_bodyid[other])
            if body == 0:
                continue
            if (self.task.get('failure_contact_mode', 'non_foot') == 'above_waist'
                    and not self.contact_causes_failure(body)):
                continue
            s, lateral, _ = self.track.locate(contact.pos[:2])
            if (-RUNUP - tolerance <= s <= self.track.length + RUNUP + tolerance
                    and self.track.width / 2 - tolerance <= abs(lateral)
                    <= self.track.width / 2 + WALL_THICKNESS + tolerance):
                return self.model.body(body).name
        return None

    def fallen_body(self):
        wall_body = self.wall_contact_body()
        if wall_body is not None:
            return wall_body
        for body in self.ground_contacts():
            if self.contact_causes_failure(body):
                return self.model.body(body).name
        return None

    def outcome(self):
        fallen = self.fallen_body()
        crossed = self.progress() >= self.track.length
        hold = self.task.get('finish_hold_seconds', 0.0)
        if hold <= 0:  # Saved configs without this option retain their original rules.
            return fallen, bool(fallen is None and crossed)
        if crossed and self.finish_crossed_at is None:
            self.finish_crossed_at = float(self.data.time)
        if self.finish_crossed_at is not None:
            # Contact alone misses an agent tipping through the finish while airborne.
            torso_up = float(self.data.body('torso').xmat.reshape(3, 3)[2, 2])
            if fallen is None and torso_up < self.task.get('finish_min_torso_up', 0.7):
                fallen = 'finish_posture'
            if not crossed:  # Must remain beyond the line for a continuous interval.
                self.finish_crossed_at = None
        elapsed = (float(self.data.time) - self.finish_crossed_at
                   if self.finish_crossed_at is not None else 0.0)
        success = fallen is None and crossed and elapsed + 1e-9 >= hold
        return fallen, bool(success)

    # ----- Gym API --------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.task.get('reset_style') in ('state_noise', 'original'):
            noise = self.task['reset_noise']
            self.data.qpos[:] += self.np_random.uniform(-noise, noise, self.model.nq)
            self.data.qpos[3:7] /= np.linalg.norm(self.data.qpos[3:7])
            self.data.qvel[:] = self.np_random.uniform(-noise, noise, self.model.nv)
        else:
            joints = self.model.actuator_trnid[:, 0]
            addresses = self.model.jnt_qposadr[joints]
            noise = self.np_random.uniform(-self.task['reset_noise'], self.task['reset_noise'], self.model.nu)
            self.data.qpos[addresses] = np.clip(self.data.qpos[addresses] + noise, *self.model.jnt_range[joints].T)
        # Keep the root upright at its original start; randomize which leg leads.
        self.phase_offset = float(self.np_random.uniform(0, 2 * np.pi))
        # Stage is drawn last so seeded starting poses match the stock environment.
        stage = (options or {}).get('stage')
        self.use_track(self.choose_stage() if stage is None else int(stage))
        # Preserve the normal standing clearance when the track starts raised.
        self.data.qpos[2] += float(self.ground_height(self.data.qpos[:2]))
        self.previous_action[:] = 0
        self.steps = 0
        self.done = False
        self.finish_crossed_at = None
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_rnePostConstraint(self.model, self.data)
        self.start = self.center().copy()
        self.start_progress, self.start_lateral, _ = self.track.locate(self.start[:2])
        return self.observation(), {'distance': 0.0, 'stage': self.track_index, 'track': self.track.name}

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the environment before stepping')
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Expected 17 finite normalized motor commands')
        action = np.clip(action, self.action_space.low, self.action_space.high)
        low, high = self.model.actuator_ctrlrange.T
        self.data.ctrl[:] = action if self.native_controls else low + (action + 1) * 0.5 * (high - low)
        before, start_time = self.center().copy(), float(self.data.time)
        before_progress, _, step_tangent = self.track.locate(before[:2])
        before_feet = self.foot_offsets(step_tangent)
        fallen, success = self.outcome()
        for _ in range(self.task['frame_skip']):
            if fallen is not None or success:
                break
            old_time = float(self.data.time)
            mujoco.mj_step(self.model, self.data)
            if self.data.time <= old_time or not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError('Unstable MuJoCo simulation')
            mujoco.mj_forward(self.model, self.data)
            fallen, success = self.outcome()
        mujoco.mj_rnePostConstraint(self.model, self.data)
        self.steps += 1
        after = self.center()
        after_progress, after_lateral, tangent = self.track.locate(after[:2])
        normal = normal_of(tangent)
        dt = float(self.data.time) - start_time
        velocity = (after - before) / dt if dt > 0 else np.zeros(3)
        torso = self.data.body('torso').xmat.reshape(3, 3)
        # Unnormalized horizontal projection also discourages pointing vertically.
        heading = np.mean([self.data.body(name).xmat.reshape(3, 3)[:2, 0] @ tangent for name in ('torso', 'pelvis')])
        state = dict(dt=dt, dx=after_progress - before_progress,
                     vx=float(velocity[:2] @ tangent), vy=float(velocity[:2] @ normal),
                     height=float(self.data.qpos[2] - self.ground_height(self.data.qpos[:2])),
                     torso_up=float(torso[2, 2]), heading=float(heading),
                     lateral_distance=after_lateral - self.start_lateral, phase=self.phase(),
                     knees=[float(self.data.joint(f'{side}_knee').qpos[0]) for side in ('left', 'right')],
                     action=action, previous_action=self.previous_action.copy(), fell=fallen is not None, success=success)
        body_headings = {}
        for name in ('torso', 'pelvis', 'left_foot', 'right_foot'):
            xy = self.data.body(name).xmat.reshape(3, 3)[:2, 0]
            length = np.linalg.norm(xy)
            body_headings[name] = float(xy @ tangent / length) if length >= 1e-6 else 0.0
        wall_contact = self.wall_contact_body() is not None
        state.update(body_headings=body_headings, motor_controls=self.data.ctrl.copy(),
                     wall_contact=wall_contact,
                     swing_feet=self.swing_feet(before_feet, step_tangent, dt),
                     contact_force_squared=float(np.sum(self.data.cfrc_ext ** 2)))
        reward, terms = self.reward_function(state, self.config['rewards'])
        terminated = fallen is not None or success
        truncated = self.steps >= self.task['max_episode_steps'] and not terminated
        self.done = terminated or truncated
        self.previous_action[:] = action
        info = dict(distance=after_progress - self.start_progress, steps=self.steps, success=success,
                    fallen_body=fallen, end_reason='fall' if fallen is not None else 'finish' if success else 'timeout' if truncated else None,
                    reward_terms=terms, stage=self.track_index, track=self.track.name,
                    wall_contact=wall_contact,
                    finish_pending=self.finish_crossed_at is not None and not self.done)
        return self.observation(), reward, bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode != 'rgb_array':
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, width=640, height=480)
        # Elevated follow view looks over the side walls, including at foot level.
        # This camera affects only rendering, never observations or collisions.
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = self.data.body('torso').xpos
        camera.lookat[2] = max(0.7, float(camera.lookat[2]) - 0.3)
        camera.distance = 5.5
        camera.azimuth = 90
        camera.elevation = -65
        self.renderer.update_scene(self.data, camera=camera)
        self.draw_track_markers(self.renderer.scene)
        return self.renderer.render()

    def draw_track_markers(self, scene):
        """Video-only centerline dots and finish line; they do not exist in the physics."""
        marks = np.arange(0.0, self.track.length + 1e-9, 1.0) + self.start_progress
        points, tangents = self.track.pose_at(marks)
        for index, (point, tangent) in enumerate(zip(points, tangents)):
            if scene.ngeom >= scene.maxgeom:
                return
            finish = index == len(marks) - 1
            z = float(self.ground_height(point)) + 0.003
            yaw = np.arctan2(tangent[1], tangent[0])
            rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            size = [0.06, self.track.width / 2, 0.004] if finish else [0.15, 0.15, 0.004]
            rgba = [0.9, 0.15, 0.15, 1] if finish else [0.1, 0.35, 0.95, 1]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array(size),
                                np.array([point[0], point[1], z]), rotation.ravel(), np.array(rgba, dtype=np.float32))
            scene.ngeom += 1

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
