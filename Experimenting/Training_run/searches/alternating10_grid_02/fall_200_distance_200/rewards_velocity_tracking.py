"""Separate adaptation of the uploaded quadruped reward table for our biped.

All coefficients multiply actual policy-step dt. Velocities are torso-local.
Adaptations: two feet; action differences are native torque-command differences
(not joint-position target derivatives); air time is paid on touchdown;
collisions count non-foot/floor contact pairs at the end of the action.
Joint velocity/acceleration/torque arrays exclude the floating root.
No height, distance, heading, knee, finish, or fixed fall rewards are added.
"""
import numpy as np


def calculate_reward(state, weights):
    dt = state['dt']
    linear = np.asarray(state['base_linear_velocity'])
    angular = np.asarray(state['base_angular_velocity'])
    target = np.array([weights['target_forward_speed'], weights['target_lateral_speed']])
    phi = lambda error: np.exp(-np.sum(np.square(error)) / weights['tracking_sigma'])
    terms = {
        'linear_velocity_tracking': weights['linear_tracking_weight'] * dt * phi(target - linear[:2]),
        'angular_velocity_tracking': weights['angular_tracking_weight'] * dt * phi(weights['target_yaw_rate'] - angular[2]),
        'vertical_velocity': -weights['vertical_velocity_weight'] * dt * linear[2] ** 2,
        'angular_velocity': -weights['angular_velocity_weight'] * dt * np.sum(angular[:2] ** 2),
        'joint_motion': -weights['joint_motion_weight'] * dt * (
            np.sum(np.square(state['joint_acceleration'])) + np.sum(np.square(state['joint_velocity']))),
        'joint_torques': -weights['torque_weight'] * dt * np.sum(np.square(state['joint_torques'])),
        'action_rate': -weights['action_rate_weight'] * dt * np.sum(
            np.square(state['action'] - state['previous_action'])),
        'collisions': -weights['collision_weight'] * dt * state['nonfoot_floor_contacts'],
        'feet_air_time': weights['air_time_weight'] * dt * sum(
            duration - weights['air_time_target'] for duration in state['landing_air_times']),
    }
    return float(sum(terms.values())), {key: float(value) for key, value in terms.items()}
