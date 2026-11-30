"""Gate 13 angle replay with a float64 fallback in the director-dot domain."""
import numpy as np

from infrastructure.signatures import require

ANGLE_ATOL = 2e-12
DOT_ATOL = 8 * float(np.finfo(np.float64).eps)


class OrientationReplay:
    def __init__(self):
        self.observations = 0
        self.conditioned = 0
        self.maximum_angle_delta = 0.
        self.maximum_conditioned_dot_delta = 0.

    def check(self, saved, replayed, dot):
        require(saved.shape == replayed.shape == dot.shape and all(
            a.dtype == np.float64 and np.isfinite(a).all() for a in (saved, replayed, dot)),
            'Invalid float64 orientation replay inputs')
        require(all(((a >= 0) & (a <= 90)).all() for a in (saved, replayed)) and
                ((dot >= 0) & (dot <= 1)).all(), 'Invalid unoriented director observation')
        delta = abs(saved - replayed)
        fallback = delta > ANGLE_ATOL
        conditioned = abs(np.cos(np.deg2rad(saved[fallback])) - dot[fallback])
        require((conditioned <= DOT_ATOL).all(), 'Orientation replay differs in the director-dot domain')
        self.observations += saved.size
        self.conditioned += int(fallback.sum())
        self.maximum_angle_delta = max(self.maximum_angle_delta, float(delta.max(initial=0)))
        self.maximum_conditioned_dot_delta = max(self.maximum_conditioned_dot_delta,
                                                 float(conditioned.max(initial=0)))

    def report(self):
        return dict(observations=self.observations, conditioned=self.conditioned,
                    maximum_angle_delta_degrees=self.maximum_angle_delta,
                    maximum_conditioned_dot_delta=self.maximum_conditioned_dot_delta)
