"""Current walking reward: reward_3 and its individual terms.

Weights live in experiment JSON files. Dictionary keys match reward logs.
Distance is rewarded per meter, alternating footfalls per qualifying landing;
height, heading, step size and knee terms are per action (not dt-scaled).
Gait bonuses require forward speed above step_size_min_speed and no fall.
Older formulas and mode selection live in rewards_experiments.py.
"""
import numpy as np


def reward_3(state, weights):
    """Distance + fall + height + heading + step size + alternation + knees."""
    baseline, terms = walking_base_reward(state, weights)
    terms['step_size'] = float(step_size_reward(state, weights))
    terms['alternating_footfall'] = float(alternating_footfall_reward(state, weights))
    terms.update(contact_knee_terms(state, weights))
    total = baseline + terms['step_size'] + terms['alternating_footfall']
    total += terms['knees']
    total += terms['straight_knees']
    return float(total), terms


def total_reward(terms):
    return float(sum(terms.values())), {name: float(value) for name, value in terms.items()}


def height_reward(state, weights):
    """Root height, not head height or torso angle. Tolerance is in meters."""
    error = (state['height'] - weights['standing_height']) / weights['height_tolerance']
    score = np.exp(-error ** 2)
    return 0.0 if state['fell'] else weights['upright_weight'] * score


def heading_reward(state, weights):
    """Each alignment is +1 forward, 0 sideways, -1 backward."""
    headings = state['body_headings']
    return (
        weights['torso_heading_weight'] * headings['torso']
        + weights['pelvis_heading_weight'] * headings['pelvis']
        + weights['foot_heading_weight'] * (headings['left_foot'] + headings['right_foot'])
    )


def walking_base_reward(state, weights):
    """Distance + fall + height + heading; no effort/contact or finish terms."""
    return total_reward({
        'progress': weights['distance_weight'] * state['dx'],
        'fall': -weights['fall_penalty'] if state['fell'] else 0.0,
        'upright': height_reward(state, weights),
        'heading': heading_reward(state, weights),
    })


def gait_bonus_enabled(state, weights):
    return not state['fell'] and state['vx'] > weights['step_size_min_speed']


def step_size_reward(state, weights):
    """Foot separation in world X, not the length of a completed stride."""
    target = weights['step_size_target']
    if target <= 0:
        raise ValueError('step_size_target must be positive')
    separation = abs(state['foot_positions_x'][0] - state['foot_positions_x'][1])
    score = float(np.clip(separation / target, 0.0, 1.0))
    return weights['step_size_weight'] * score if gait_bonus_enabled(state, weights) else 0.0


def alternating_footfall_reward(state, weights):
    """Event count supplied by FootfallTracker at physics-step resolution."""
    if not gait_bonus_enabled(state, weights):
        return 0.0
    return weights['alternating_footfall_weight'] * state['alternating_footfalls']


def contact_knee_terms(state, weights):
    """Bend the airborne knee; keep the supporting knee closer to straight.

    Knee arrays are [left, right], measured in radians by the environment.
    Configured targets/tolerance are degrees. Bonus needs exactly one support
    foot. The straight-knee penalty applies regardless of support count.
    """
    terms = {'knees': 0.0, 'straight_knees': 0.0}
    if not gait_bonus_enabled(state, weights):
        return terms
    contacts = np.asarray(state['foot_contacts'], dtype=bool)
    knees = np.rad2deg(np.asarray(state['knees']))
    if np.count_nonzero(contacts) == 1:
        targets = np.where(contacts, weights['knee_straight_degrees'], weights['knee_bent_degrees'])
        errors = (knees - targets) / weights['knee_tolerance_degrees']
        terms['knees'] = float(weights['knee_weight'] * np.exp(-np.mean(errors ** 2)))

    threshold = weights['straight_knee_threshold_degrees']
    straightness = np.clip((knees + threshold) / threshold, 0.0, 1.0)
    terms['straight_knees'] = -float(weights['straight_knees_penalty'] * np.min(straightness))
    return terms
