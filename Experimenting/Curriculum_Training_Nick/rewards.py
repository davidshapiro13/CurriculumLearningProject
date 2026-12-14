"""Current curriculum reward: forward speed, height, heading, effort, contacts,
forward foot reach, and terminal fall/finish terms. Tune config.py.

Measurements follow the track direction; height is above the terrain.
Continuous terms are per action, not multiplied by elapsed time.
"""
import numpy as np


def calculate_reward(s, w):
    """Return total reward and its named contributions for the current curriculum."""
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
        'wall_contact': -w.get('wall_contact_penalty', 0.0) if s.get('wall_contact', False) else 0.0,
        'finish': w['finish_bonus'] if s['success'] else 0.,
    }
    terms["forward_reach"] = forward_reach_reward(s, w)
    terms.update(gait_reward(s, w))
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


def gait_reference(phase, w):
    """Left/right hip pitch and knee offsets; swing only, with double support."""
    wave = np.sin(phase)
    threshold = w['double_support_threshold']
    swing = np.maximum(np.array([wave, -wave]) - threshold, 0) / (1 - threshold)
    # Farama hip_y flexion and knee flexion are negative joint angles.
    offsets = swing[:, None] * np.array([-w['hip_amplitude'], -w['knee_amplitude']])
    return offsets, swing == 0


def gait_reward(s, w):
    offsets, stance = gait_reference(s['phase'], w)
    target = np.clip(s['gait_default'] + offsets, s['gait_low'], s['gait_high'])
    error = s['gait_positions'] - target
    return dict(
        joint_tracking=0.0 if s['fell'] else w['joint_tracking_weight'] * np.exp(-2 * np.sum(error ** 2)),
        contact_pattern=0.0 if s['fell'] else w['contact_pattern_weight'] * float(np.array_equal(stance, s['foot_contacts'])),
        velocity_match=0.0 if s['fell'] else w['velocity_match_weight'] * np.exp(-5 * ((s['vx'] - w['target_speed']) ** 2 + s['vy'] ** 2)),
    )
