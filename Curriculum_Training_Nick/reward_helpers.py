
    
  
"""Humanoid-Gym-style gait references and reward helpers.

This module is deliberately independent of Gymnasium/MuJoCo environment
internals. The environment/reward wrapper should extract the state arrays and
pass them to humanoid_gym_reward().

Joint indices are model-specific. Configure them from the actual Humanoid XML;
do not assume that indices from another robot/model are interchangeable.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def gait_phase(step: int, dt: float, cycle_time: float) -> float:
    """Return normalized gait phase in [0, 1) for a fixed-period gait."""
    if dt <= 0 or cycle_time <= 0:
        raise ValueError("dt and cycle_time must be positive")
    return (int(step) * float(dt) / float(cycle_time)) % 1.0


def gait_clock(phase: float) -> np.ndarray:
    """Two-element periodic clock: [sin(2*pi*phase), cos(2*pi*phase)]."""
    angle = 2.0 * math.pi * (float(phase) % 1.0)
    return np.asarray([math.sin(angle), math.cos(angle)], dtype=np.float32)


def stance_mask(
    phase: float,
    double_support_fraction: float = 0.2,
) -> np.ndarray:
    """Return expected [left_contact, right_contact] for a simple trot-like walk.

    The gait cycle is split into two alternating single-support intervals.
    A double-support interval is centered on each support exchange. The
    fraction is the *total* cycle fraction spent in double support.

    This is a compact periodic approximation of the paper's contact schedule;
    adjust phase convention/duty factor to match the chosen reference motion.
    """
    ds = float(double_support_fraction)
    if not 0.0 <= ds < 1.0:
        raise ValueError("double_support_fraction must be in [0, 1)")
    p = float(phase) % 1.0

    # Double-support windows around phase 0 and 0.5 (each has width ds/2).
    half_window = ds / 4.0
    distance_to_exchange = min(p, abs(p - 0.5), 1.0 - p)
    if distance_to_exchange < half_window:
        return np.asarray([1.0, 1.0], dtype=np.float32)

    # Away from exchanges, alternate left and right single support.
    if p < 0.5:
        return np.asarray([1.0, 0.0], dtype=np.float32)
    return np.asarray([0.0, 1.0], dtype=np.float32)


def sinusoidal_joint_targets(
    phase: float,
    joint_count: int,
    joint_indices: Mapping[str, int],
    amplitudes: Mapping[str, float],
    offsets: Mapping[str, float],
    phase_offsets: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Build a full joint target vector with selected sinusoidal joints.

    target[name] = offset[name] + amplitude[name] *
                   sin(2*pi*phase + phase_offset[name])

    Unspecified joints remain at their configured offset (or zero). The
    caller supplies model-specific indices, amplitudes and offsets.
    """
    if joint_count <= 0:
        raise ValueError("joint_count must be positive")
    phase_offsets = phase_offsets or {}
    targets = np.zeros(int(joint_count), dtype=np.float64)

    for name, index in joint_indices.items():
        i = int(index)
        if not 0 <= i < joint_count:
            raise IndexError(f"Joint index for {name!r} is out of range: {i}")
        offset = float(offsets.get(name, 0.0))
        amplitude = float(amplitudes.get(name, 0.0))
        shift = float(phase_offsets.get(name, 0.0))
        targets[i] = offset + amplitude * math.sin(
            2.0 * math.pi * (float(phase) % 1.0) + shift
        )
    return targets


def tracking_reward(error: Sequence[float] | np.ndarray, weight: float) -> float:
    """Paper's tracking kernel: exp(-weight * ||error||^2)."""

