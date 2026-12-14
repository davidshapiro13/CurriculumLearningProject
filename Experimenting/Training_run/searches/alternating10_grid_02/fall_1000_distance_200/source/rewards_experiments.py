"""Historical reward experiments and configuration dispatch.

The current contact-based reward_3 is implemented in rewards.py.
This module preserves older baseline, time-scaled and rhythm-knee experiments.
"""
import numpy as np
from .rewards import (reward_3, walking_base_reward, step_size_reward,
                      alternating_footfall_reward, gait_bonus_enabled, contact_knee_terms)


def calculate_reward(state, weights):
    """Select the experiment formula; return (total, named terms)."""
    mode = weights.get('mode')
    if mode == 'velocity_tracking':
        from .rewards_velocity_tracking import calculate_reward as velocity_reward
        return velocity_reward(state, weights)
    if mode == 'homework3':
        return experimental_gait_reward(state, weights)
    if mode in ('per_action', 'old_baseline'):
        return old_baseline_reward(state, weights)
    return time_scaled_reward(state, weights)


def experimental_gait_reward(state, weights):
    """Current walking reward: base + step size + alternation + knee terms."""
    knee_mode = weights.get('knee_reward_mode',
                            'contact' if 'straight_knees_penalty' in weights else 'rhythm')
    if knee_mode != 'rhythm':
        return reward_3(state, weights)
    baseline, terms = walking_base_reward(state, weights)
    terms['step_size'] = float(step_size_reward(state, weights))
    terms['alternating_footfall'] = float(alternating_footfall_reward(state, weights))

    # Older configs select contact mode by having a straight-knee penalty.
    knee_mode = weights.get('knee_reward_mode',
                            'contact' if 'straight_knees_penalty' in weights else 'rhythm')
    if knee_mode == 'rhythm':
        if weights.get('knee_weight', 0):
            terms['knees'] = (float(optional_rewards(state, weights)['knees'])
                              if gait_bonus_enabled(state, weights) else 0.0)
    else:
        terms.update(contact_knee_terms(state, weights))

    # Preserve historical summation order as well as existing log names.
    total = baseline + terms['step_size'] + terms['alternating_footfall']
    total += terms.get('knees', 0.0)
    total += terms.get('straight_knees', 0.0)
    return float(total), terms


def reward_2(state, weights):
    """Historical name for the walking base reward."""
    return walking_base_reward(state, weights)


def time_scaled_reward(state, weights):
    """Legacy experiment: most continuous terms are multiplied by dt."""
    w = weights
    dt = state['dt']
    upright = max(0.0, state['torso_up']) * np.exp(
        -((state['height'] - w['standing_height']) / w['height_tolerance']) ** 2)
    terms = {
        'upright': dt * w['upright_weight'] * upright,
        'heading': dt * w['heading_weight'] * state['heading'],
        'effort': -dt * w['effort_cost'] * float(np.mean(np.square(state['action']))),
        'fall': -w['fall_penalty'] if state['fell'] else 0.0,
        'finish': w['finish_bonus'] if state['success'] else 0.0,
    }
    terms.update(optional_rewards(state, w))
    return float(sum(terms.values())), {name: float(value) for name, value in terms.items()}


def optional_rewards(state, w):
    """Evaluate only enabled optional terms; omitted weights disable a term."""
    terms = {}
    dt = state['dt']
    if w.get('progress_weight', 0):
        terms['progress'] = w['progress_weight'] * state['dx']
    if w.get('speed_weight', 0):
        terms['speed'] = dt * w['speed_weight'] * np.exp(-((state['vx'] - w['target_speed']) / w['speed_tolerance']) ** 2)
    if w.get('side_velocity_cost', 0):
        terms['side_velocity'] = -dt * w['side_velocity_cost'] * state['vy'] ** 2
    if w.get('side_position_cost', 0):
        terms['side_position'] = -dt * w['side_position_cost'] * state['lateral_distance'] ** 2
    if w.get('knee_weight', 0):
        upright = max(0.0, state['torso_up']) * np.exp(-((state['height'] - w['standing_height']) / w['height_tolerance']) ** 2)
        midpoint = np.deg2rad((w['knee_straight_degrees'] + w['knee_bent_degrees']) / 2)
        amplitude = np.deg2rad((w['knee_straight_degrees'] - w['knee_bent_degrees']) / 2)
        targets = midpoint + amplitude * np.array([np.sin(state['phase']), -np.sin(state['phase'])])
        errors = (np.asarray(state['knees']) - targets) / np.deg2rad(w['knee_tolerance_degrees'])
        moving = np.clip(state['vx'] / w['knee_speed_gate'], 0, 1)
        terms['knees'] = dt * w['knee_weight'] * np.exp(-np.mean(errors ** 2)) * moving * upright
    if w.get('action_change_cost', 0):
        terms['action_change'] = -w['action_change_cost'] * float(np.mean(np.square(state['action'] - state['previous_action'])))
    if w.get('forward_reach_weight', 0):
        terms['forward_reach'] = forward_reach_reward(state, w)
    return terms


def old_baseline_reward(s, w):
    """Original dense scale and formulas, plus separately adjustable finish/fall terms."""
    height = np.exp(-((s['height'] - w['standing_height']) / w['height_tolerance']) ** 2)
    headings = s['body_headings']
    terms = {
        'forward': w['forward_velocity_weight'] * s['vx'],
        'upright': 0.0 if s['fell'] else w['upright_weight'] * height,
        'heading': w['torso_heading_weight'] * headings['torso']
                   + w['pelvis_heading_weight'] * headings['pelvis']
                   + w['foot_heading_weight'] * (headings['left_foot'] + headings['right_foot']),
        'effort': -w['effort_cost'] * float(np.sum(np.square(s['motor_controls']))),
        'contact': -min(w['contact_cost'] * s['contact_force_squared'], w['contact_cost_cap']),
        'fall': -w['fall_penalty'] if s['fell'] else 0.,
        'finish': w['finish_bonus'] if s['success'] else 0.,
    }
    terms.update(optional_rewards(s, w))
    return float(sum(terms.values())), {k: float(v) for k, v in terms.items()}


def forward_reach_reward(s, w):
    """Capped swing reach, subordinate to upright, forward-moving locomotion.

    Both legs receive the same formula. This encourages reach, not alternation;
    a held-out foot earns nothing once it stops advancing relative to the pelvis.
    """
    weight = w.get('forward_reach_weight', 0.0)
    if not weight or s['fell']:
        return 0.0
    min_up = w['forward_reach_min_up']
    upright = np.clip((s['torso_up'] - min_up) / (1 - min_up), 0, 1)
    height = np.exp(-((s['height'] - w['standing_height']) / w['height_tolerance']) ** 2)
    moving = np.clip(s['vx'] / w['forward_reach_speed'], 0, 1)
    heading = np.clip(s['heading'], 0, 1)
    feet = []
    for foot in s['swing_feet']:
        if foot['contact'] or foot['clearance'] < w['forward_reach_clearance']:
            feet.append(0.0)
        else:
            reach = np.clip(foot['ahead'] / w['forward_reach_meters'], 0, 1)
            advancing = np.clip(foot['relative_vx'] / w['forward_reach_swing_speed'], 0, 1)
            feet.append(float(reach * advancing))
    return float(weight * upright * height * moving * heading * np.mean(feet))
