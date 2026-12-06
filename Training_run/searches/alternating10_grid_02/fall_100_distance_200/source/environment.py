"""Physics and episode rules. Reward design lives in rewards.py."""
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from .rewards_experiments import calculate_reward
from .gait import FootfallTracker


def stock_model_path():
    return Path(gym.__file__).parent / 'envs/mujoco/assets/humanoid.xml'


def configured_model_path(config):
    shape = config['environment'].get('foot_shape', 'sphere')
    if shape == 'ankled':
        return Path(__file__).parent / 'assets' / 'humanoid_ankle_feet.xml'
    if shape == 'flat':
        return Path(__file__).parent / 'assets' / 'humanoid_flat_feet.xml'
    if shape == 'sphere':
        return stock_model_path()
    raise ValueError('environment.foot_shape must be flat, ankled, or sphere')


class RunningEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 67}

    def __init__(self, config, model_path=None, render_mode=None, reward_function=calculate_reward):
        super().__init__()
        if render_mode not in (None, 'rgb_array'):
            raise ValueError('Only rgb_array rendering is supported')
        self.config = config
        self.task = config['environment']
        self.reward_function = reward_function
        self.model = mujoco.MjModel.from_xml_path(str(model_path or configured_model_path(config)))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.renderer = None
        self.metadata = dict(self.metadata, render_fps=round(1 / (self.task['frame_skip'] * self.model.opt.timestep)))
        self.floor = self.model.geom('floor').id
        self.feet = {self.model.body(f'{s}_foot').id for s in ('left', 'right')}
        self.velocity_tracking = config['rewards'].get('mode') == 'velocity_tracking'
        self.air_times = np.zeros(2)
        self.previous_contacts = np.zeros(2, dtype=bool)
        self.native_controls = self.task.get('control_mode') == 'native'
        self.delta_position = self.task.get('control_mode') == 'delta_position'
        self.control_joints = self.model.actuator_trnid[:, 0]
        self.control_qpos = self.model.jnt_qposadr[self.control_joints]
        self.control_dofs = self.model.jnt_dofadr[self.control_joints]
        self.target_angles = np.zeros(self.model.nu)
        if self.delta_position:
            if (np.any(self.model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
                    or np.any(self.model.jnt_type[self.control_joints] != mujoco.mjtJoint.mjJNT_HINGE)
                    or np.any(self.model.actuator_gear[:, 0] == 0)):
                raise ValueError('delta_position requires geared hinge-joint motors')
        self.gait = (FootfallTracker(config['rewards']['footfall_min_air_time'],
                                     config['rewards']['footfall_min_forward_travel'])
                     if config['rewards'].get('mode') == 'homework3' else None)
        self.extended = self.task.get('observation_mode', 'extended') == 'extended'
        # Rhythm/smoothness objectives need their corresponding observable state.
        if config['rewards'].get('knee_weight', 0) or config['rewards'].get('action_change_cost', 0):
            self.extended = True
        self.action_space = (spaces.Box(self.model.actuator_ctrlrange[:, 0].astype(np.float32),
                                        self.model.actuator_ctrlrange[:, 1].astype(np.float32))
                             if self.native_controls else spaces.Box(-1, 1, (self.model.nu,), dtype=np.float32))
        base_size = self.model.nq - 2 + self.model.nv + 22 * (self.model.nbody - 1) + self.model.nv - 6
        # Add distance/lateral offset, gait phase, and previous action for Markov state.
        self.observation_space = spaces.Box(-np.inf, np.inf, (base_size + (4 + self.model.nu if self.extended else 0) + (9 if self.gait else 0) + (4 + self.model.nu if self.velocity_tracking else 0),), dtype=np.float32)
        self.previous_action = np.zeros(self.model.nu)
        self.start = np.zeros(3)
        self.phase_offset = 0.0
        self.steps = 0
        self.done = True

    def center(self):
        return np.average(self.data.xipos, axis=0, weights=self.model.body_mass)

    def foot_positions(self):
        return np.array([self.data.geom(f'{side}_foot').xpos[0] for side in ('left', 'right')])

    def foot_contacts(self):
        touching = set()
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist <= 0:
                a, b = map(int, contact.geom)
                other = b if a == self.floor else a if b == self.floor else None
                if other is not None:
                    touching.add(int(self.model.geom_bodyid[other]))
        return [self.model.body(f'{side}_foot').id in touching for side in ('left', 'right')]

    def foot_offsets(self):
        pelvis_x = float(self.data.body('pelvis').xpos[0])
        return [float(self.data.geom(f'{side}_foot').xpos[0]) - pelvis_x
                for side in ('left', 'right')]

    def swing_feet(self, before_offsets, dt):
        contacts = set()
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist <= 0:
                a, b = int(contact.geom1), int(contact.geom2)
                other = b if a == self.floor else a if b == self.floor else None
                if other is not None:
                    contacts.add(int(self.model.geom_bodyid[other]))
        feet = []
        for index, side in enumerate(('left', 'right')):
            geom_id = self.model.geom(f'{side}_foot').id
            ahead = float(self.data.geom_xpos[geom_id, 0] - self.data.body('pelvis').xpos[0])
            clearance = self.foot_clearance(geom_id)
            feet.append(dict(ahead=ahead, clearance=clearance,
                             contact=self.model.body(f'{side}_foot').id in contacts,
                             relative_vx=(ahead - before_offsets[index]) / dt if dt > 0 else 0.0))
        return feet

    def foot_clearance(self, geom_id):
        """Lowest point above the horizontal floor, including foot rotation."""
        kind = self.model.geom_type[geom_id]
        size = self.model.geom_size[geom_id]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = size[0]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            rotation = self.data.geom_xmat[geom_id].reshape(3, 3)
            extent = np.abs(rotation[2]) @ size
        else:
            raise ValueError('Foot clearance supports sphere and box geometry')
        return float(self.data.geom_xpos[geom_id, 2] - extent - self.data.geom_xpos[self.floor, 2])

    def phase(self):
        return self.phase_offset + 2 * np.pi * self.task['gait_frequency_hz'] * self.data.time

    def observation(self):
        position = self.center() - self.start
        base = np.concatenate((self.data.qpos[2:], self.data.qvel,
            self.data.cinert[1:].ravel(), self.data.cvel[1:].ravel(),
            self.data.qfrc_actuator[6:], self.data.cfrc_ext[1:].ravel()))
        if self.gait:
            base = np.concatenate((base, self.gait.observation(self.foot_positions())))
        if self.velocity_tracking:
            base = np.concatenate((base, self.air_times, self.previous_contacts, self.previous_action))
        if not self.extended:
            return base.astype(np.float32)
        return np.concatenate((base,
            [position[0] / self.task.get('finish_distance', 20.0), position[1], np.sin(self.phase()), np.cos(self.phase())],
            self.previous_action)).astype(np.float32)

    def fallen_body(self):
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist > 0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            other = b if a == self.floor else a if b == self.floor else None
            if other is not None:
                body = int(self.model.geom_bodyid[other])
                if body not in self.feet:
                    return self.model.body(body).name
        return None

    def outcome(self):
        fallen = self.fallen_body()
        # Falls take precedence over a simultaneous finish-line crossing.
        success = self.task.get('terminate_at_finish', True) and fallen is None and self.center()[0] - self.start[0] >= self.task['finish_distance']
        return fallen, bool(success)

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
        self.previous_action[:] = 0
        self.target_angles[:] = self.data.qpos[self.control_qpos]
        self.steps = 0
        self.done = False
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_rnePostConstraint(self.model, self.data)
        self.air_times[:] = 0
        self.previous_contacts = np.asarray(self.foot_contacts(), dtype=bool)
        self.start = self.center().copy()
        if self.gait:
            self.gait.reset(self.foot_contacts(), self.foot_positions())
        return self.observation(), {'distance': 0.0}

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the environment before stepping')
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f'Expected {self.model.nu} finite action values')
        action = np.clip(action, self.action_space.low, self.action_space.high)
        low, high = self.model.actuator_ctrlrange.T
        if self.delta_position:
            angles = self.data.qpos[self.control_qpos]
            self.target_angles[:] = angles + action * np.deg2rad(self.task['max_action_degrees'])
            # Allow holding an already out-of-range angle, but no further
            # outward request. This also preserves the maximum target offset.
            limited = self.model.jnt_limited[self.control_joints].astype(bool)
            bounds = self.model.jnt_range[self.control_joints]
            targets = np.clip(self.target_angles, np.minimum(bounds[:, 0], angles),
                              np.maximum(bounds[:, 1], angles))
            self.target_angles[limited] = targets[limited]
        else:
            self.data.ctrl[:] = action if self.native_controls else low + (action + 1) * 0.5 * (high - low)
        before, start_time = self.center().copy(), float(self.data.time)
        joint_velocity_before = self.data.qvel[6:].copy()
        landing_air_times = []
        before_feet = self.foot_offsets()
        alternating_footfalls = 0
        fallen, success = self.outcome()
        for _ in range(self.task['frame_skip']):
            if fallen is not None or success:
                break
            old_time = float(self.data.time)
            if self.delta_position:
                torque = (self.task['position_kp'] * (self.target_angles - self.data.qpos[self.control_qpos])
                          - self.task['position_kd'] * self.data.qvel[self.control_dofs])
                self.data.ctrl[:] = np.clip(torque / self.model.actuator_gear[:, 0], low, high)
            mujoco.mj_step(self.model, self.data)
            if self.data.time <= old_time or not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError('Unstable MuJoCo simulation')
            mujoco.mj_forward(self.model, self.data)
            if self.velocity_tracking:
                contacts = np.asarray(self.foot_contacts(), dtype=bool)
                self.air_times[~self.previous_contacts] += float(self.data.time) - old_time
                landing = ~self.previous_contacts & contacts
                landing_air_times.extend(self.air_times[landing].tolist())
                self.air_times[contacts] = 0
                self.previous_contacts = contacts
            if self.gait:
                alternating_footfalls += self.gait.update(self.foot_contacts(), self.foot_positions(),
                                                         float(self.data.time) - old_time)
            fallen, success = self.outcome()
        mujoco.mj_rnePostConstraint(self.model, self.data)
        self.steps += 1
        after = self.center()
        dt = float(self.data.time) - start_time
        velocity = (after - before) / dt if dt > 0 else np.zeros(3)
        torso = self.data.body('torso').xmat.reshape(3, 3)
        # Unnormalized horizontal projection also discourages pointing vertically.
        heading = np.mean([self.data.body(name).xmat.reshape(3, 3)[0, 0] for name in ('torso', 'pelvis')])
        state = dict(dt=dt, dx=float(after[0] - before[0]), vx=float(velocity[0]), vy=float(velocity[1]),
                     height=float(self.data.qpos[2]), torso_up=float(torso[2, 2]), heading=float(heading),
                     lateral_distance=float(after[1] - self.start[1]), phase=self.phase(),
                     knees=[float(self.data.joint(f'{side}_knee').qpos[0]) for side in ('left', 'right')],
                     action=action, previous_action=self.previous_action.copy(), fell=fallen is not None, success=success)
        body_headings = {}
        for name in ('torso', 'pelvis', 'left_foot', 'right_foot'):
            xy = self.data.body(name).xmat.reshape(3, 3)[:2, 0]
            length = np.linalg.norm(xy)
            body_headings[name] = float(xy[0] / length) if length >= 1e-6 else 0.0
        state.update(body_headings=body_headings, motor_controls=self.data.ctrl.copy(),
                     swing_feet=self.swing_feet(before_feet, dt),
                     contact_force_squared=float(np.sum(self.data.cfrc_ext ** 2)))
        if self.gait:
            state.update(foot_positions_x=self.foot_positions(), foot_contacts=self.foot_contacts(), alternating_footfalls=alternating_footfalls)
        if self.velocity_tracking:
            spatial_velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                    self.model.body('torso').id, spatial_velocity, 1)
            collisions = 0
            for contact in self.data.contact[:self.data.ncon]:
                a, b = map(int, contact.geom)
                other = b if a == self.floor else a if b == self.floor else None
                if contact.dist <= 0 and other is not None and int(self.model.geom_bodyid[other]) not in self.feet:
                    collisions += 1
            state.update(base_linear_velocity=spatial_velocity[3:].copy(),
                         base_angular_velocity=spatial_velocity[:3].copy(),
                         joint_velocity=self.data.qvel[6:].copy(),
                         joint_acceleration=(self.data.qvel[6:] - joint_velocity_before) / dt if dt > 0 else np.zeros(self.model.nv - 6),
                         joint_torques=self.data.qfrc_actuator[6:].copy(),
                         nonfoot_floor_contacts=collisions, landing_air_times=landing_air_times)
        reward, terms = self.reward_function(state, self.config['rewards'])
        terminated = fallen is not None or success
        truncated = self.steps >= self.task['max_episode_steps'] and not terminated
        self.done = terminated or truncated
        self.previous_action[:] = action
        info = dict(distance=float(after[0] - self.start[0]), steps=self.steps, success=success,
                    fallen_body=fallen, end_reason='fall' if fallen is not None else 'finish' if success else 'timeout' if truncated else None,
                    reward_terms=terms)
        if self.delta_position:
            info['target_angles_degrees'] = np.rad2deg(self.target_angles).copy()
        return self.observation(), reward, bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode != 'rgb_array':
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, width=640, height=480)
        self.renderer.update_scene(self.data, camera='track')
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
