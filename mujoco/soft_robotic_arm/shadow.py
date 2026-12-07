"""Pure helpers for the live digital shadow (NumPy only, no network, no MuJoCo)."""
from __future__ import annotations

import numpy as np

from .robot_data import OPTI_TO_SIM, quat_matrix


def parse_pressures(message):
    """Eight measured pressures A1..A5, B, C, D, or None if incomplete."""
    try:
        if "sensors" in message:
            values = [message["sensors"][str(i)] for i in range(1, 9)]
        elif "pressures" in message:
            values = message["pressures"][:8]
        elif "s1" in message and len(message["s1"]) == 5:
            values = list(message["s1"]) + [message[k] for k in ("s2", "s3", "s4")]
        else:
            return None
        out = np.asarray(values, dtype=float)
        return out if out.shape == (8,) and np.isfinite(out).all() else None
    except (KeyError, TypeError, ValueError):
        return None


class MocapFrame:
    """Express RB003 - RB002 in the simulator frame using RB001's orientation.

    Yaw about vertical cannot be inferred from a hanging arm, so ``yaw_deg``
    must come from a bench test. The first sample registers a translation
    offset so that only *motion* is compared.
    """

    def __init__(self, yaw_deg=0.0):
        a = np.deg2rad(yaw_deg)
        self.yaw = np.array([[np.cos(a), -np.sin(a), 0.0],
                             [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        self.to_sim = None
        self.offset = None

    def register(self, mount_quat_xyzw, base_pos, tip_pos, model_tip_relative):
        self.to_sim = self.yaw @ OPTI_TO_SIM @ quat_matrix(mount_quat_xyzw).T
        self.offset = np.asarray(model_tip_relative, float) - self._raw(base_pos, tip_pos)

    def _raw(self, base_pos, tip_pos):
        return self.to_sim @ (np.asarray(tip_pos, float) - np.asarray(base_pos, float))

    def tip_relative(self, base_pos, tip_pos):
        if self.to_sim is None:
            raise RuntimeError("register the mocap frame first")
        return self._raw(base_pos, tip_pos) + self.offset


class TipObserver:
    """Virtual spring-damper that nudges the model tip toward the measurement.

    Unlike overwriting joint positions, the model keeps its velocities and gas
    state. This is a fixed-gain observer, not a Kalman filter; its gains are
    untuned starting values. It corrects tip position only.
    """

    def __init__(self, stiffness=100.0, damping=1.0, max_force=3.0, velocity_filter=0.2):
        if min(stiffness, damping, max_force) < 0 or not 0 < velocity_filter <= 1:
            raise ValueError("invalid observer gains")
        self.k, self.d, self.max_force, self.alpha = stiffness, damping, max_force, velocity_filter
        self.reset()

    def reset(self):
        self.previous = None
        self.velocity = np.zeros(3)

    def force(self, measured, measured_time, model_tip, model_velocity):
        measured = np.asarray(measured, float)
        if self.previous is not None and measured_time > self.previous[1]:
            raw = (measured - self.previous[0]) / (measured_time - self.previous[1])
            self.velocity += self.alpha * (raw - self.velocity)
        if self.previous is None or measured_time > self.previous[1]:
            self.previous = (measured, measured_time)
        force = (self.k * (measured - np.asarray(model_tip, float))
                 + self.d * (self.velocity - np.asarray(model_velocity, float)))
        norm = np.linalg.norm(force)
        return force if norm <= self.max_force else force * (self.max_force / norm)
