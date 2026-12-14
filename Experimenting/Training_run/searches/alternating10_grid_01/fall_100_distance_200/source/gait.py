"""Track actual foot landings at physics-step resolution."""
import numpy as np


class FootfallTracker:
    def __init__(self, min_air_time, min_forward_travel):
        self.min_air_time = min_air_time
        self.min_forward_travel = min_forward_travel

    def reset(self, contacts, positions):
        self.contacts = np.asarray(contacts, dtype=bool).copy()
        self.air_time = np.zeros(2)
        self.takeoff_x = np.asarray(positions, dtype=float).copy()
        self.last_foot = None

    def update(self, contacts, positions, dt):
        contacts = np.asarray(contacts, dtype=bool)
        positions = np.asarray(positions, dtype=float)
        lifting = self.contacts & ~contacts
        self.takeoff_x[lifting] = positions[lifting]
        self.air_time[~contacts] += dt
        landing = ~self.contacts & contacts
        qualified = landing & (self.air_time >= self.min_air_time) & (
            positions - self.takeoff_x >= self.min_forward_travel)
        alternating = 0
        if landing.sum() > 1:
            # Two feet landing together is a hop, not an alternating step.
            self.last_foot = None
        elif qualified.any():
            foot = int(np.flatnonzero(qualified)[0])
            alternating = int(self.last_foot is not None and foot != self.last_foot)
            self.last_foot = foot
        self.air_time[contacts] = 0.0
        self.contacts = contacts.copy()
        return alternating

    def observation(self, positions):
        last = np.zeros(3)
        last[0 if self.last_foot is None else self.last_foot + 1] = 1.0
        travel = np.asarray(positions) - self.takeoff_x
        return np.concatenate((self.contacts, self.air_time, travel, last))
