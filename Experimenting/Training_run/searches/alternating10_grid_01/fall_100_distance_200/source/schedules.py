"""Learning-rate schedules measured against the completed-episode budget."""
from dataclasses import dataclass
import math


@dataclass
class EpisodeCosineWarmup:
    peak: float
    warmup_fraction: float
    min_ratio: float
    progress: float = 0.0

    def __call__(self, progress_remaining):
        # SB3's timestep progress uses an upper bound, not our episode budget.
        progress = min(1.0, max(0.0, self.progress))
        if progress < self.warmup_fraction:
            scale = progress / self.warmup_fraction
        else:
            phase = (progress - self.warmup_fraction) / (1 - self.warmup_fraction)
            scale = 0.5 * (1 + math.cos(math.pi * phase))
        return self.peak * (self.min_ratio + (1 - self.min_ratio) * scale)
