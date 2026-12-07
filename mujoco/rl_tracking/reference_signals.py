"""Smooth scalar reference components with analytic derivatives."""

import numpy as np
from course_project.references import ReferenceSample, _ReferenceBase


class RampedReference(_ReferenceBase):
    def __init__(self, reference, duration):
        self.reference, self.duration = reference, duration

    def sample(self, time):
        x = self.reference.sample(time)
        z = np.clip(time / self.duration, 0.0, 1.0)
        b = 10 * z**3 - 15 * z**4 + 6 * z**5
        db = (30 * z**2 - 60 * z**3 + 30 * z**4) / self.duration
        ddb = (60 * z - 180 * z**2 + 120 * z**3) / self.duration**2
        return ReferenceSample(
            b * x.position,
            b * x.velocity + db * x.position,
            b * x.acceleration + 2 * db * x.velocity + ddb * x.position,
        )


class ChirpReference(_ReferenceBase):
    def __init__(self, amplitude, duration, seed):
        self.amplitude, self.duration = amplitude, duration
        self.phase = np.random.default_rng(seed).uniform(-np.pi, np.pi)

    def sample(self, time):
        # Frequencies 0.03 to 0.18 Hz over the episode, continuous beyond it.
        slope = 0.15 / self.duration
        p = self.phase + 2 * np.pi * (0.03 * time + 0.5 * slope * time * time)
        w = 2 * np.pi * (0.03 + slope * time)
        return ReferenceSample(
            self.amplitude * np.sin(p),
            self.amplitude * w * np.cos(p),
            self.amplitude * (2 * np.pi * slope * np.cos(p) - w * w * np.sin(p)),
        )


class WaypointReference(_ReferenceBase):
    def __init__(self, amplitude, duration, seed):
        self.duration = duration
        self.knots = np.linspace(0, duration, 6)
        self.values = np.random.default_rng(seed).uniform(-amplitude, amplitude, 6)
        self.values[0] = 0.0

    def sample(self, time):
        if time <= 0:
            return ReferenceSample(float(self.values[0]), 0.0, 0.0)
        if time >= self.duration:
            return ReferenceSample(float(self.values[-1]), 0.0, 0.0)
        i = min(int(np.searchsorted(self.knots, time) - 1), 4)
        dt = self.knots[i + 1] - self.knots[i]
        z = (time - self.knots[i]) / dt
        b = 10 * z**3 - 15 * z**4 + 6 * z**5
        d = self.values[i + 1] - self.values[i]
        return ReferenceSample(
            float(self.values[i] + d * b),
            float(d * (30 * z * z - 60 * z**3 + 30 * z**4) / dt),
            float(d * (60 * z - 180 * z * z + 120 * z**3) / dt**2),
        )
