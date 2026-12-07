"""A Cartesian preview policy, trained with complete-episode policy search."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PREVIEW_OFFSETS = np.array([0.05, 0.2, 0.5, 0.8, 1.2])
PARAMETER_NAMES = (
    "gain_x",
    "gain_y",
    "gain_z",
    "velocity_seconds",
    "acceleration_seconds_squared",
    "feedback_gain",
    "integral_gain_per_second",
    "damping_seconds",
    "preview_horizon_seconds",
)
LOWER = np.array([0.5, 0.5, 0.5, 0.0, -0.3, 0.0, 0.0, 0.0, 0.5])
UPPER = np.array([1.5, 1.5, 1.5, 1.8, 0.8, 2.0, 0.5, 0.6, 1.2])
INITIAL_PARAMETERS = np.array([1.0, 1.0, 1.0, 0.9, 0.12, 0.3, 0.05, 0.05, 0.6])

    
@dataclass
class TipPolicy:
    parameters: np.ndarray
    jacobian_m_per_psi: np.ndarray
    neutral_psi: np.ndarray
    integral_limit_m_s: float = 0.006

    def __post_init__(self):
        self.parameters = np.asarray(self.parameters, dtype=float).copy()
        self.jacobian_m_per_psi = np.asarray(self.jacobian_m_per_psi, dtype=float).copy()
        self.neutral_psi = np.asarray(self.neutral_psi, dtype=float).copy()
        if self.parameters.shape != (9,) or not np.all(np.isfinite(self.parameters)):
            raise ValueError("nine finite policy parameters required")
        if np.any(self.parameters < LOWER) or np.any(self.parameters > UPPER):
            raise ValueError("policy parameters outside their contract")
        if (
            self.jacobian_m_per_psi.ndim != 2
            or self.jacobian_m_per_psi.shape[0] != 3
            or self.jacobian_m_per_psi.shape[1] < 3
        ) or not np.all(np.isfinite(self.jacobian_m_per_psi)):
            raise ValueError("finite 3 by N allocation Jacobian required with N >= 3")
        if np.linalg.cond(self.jacobian_m_per_psi) > 100.0:
            raise ValueError("allocation Jacobian is ill-conditioned")
        self.action_size = self.jacobian_m_per_psi.shape[1]
        if self.neutral_psi.shape != (self.action_size,) or not np.all(
            np.isfinite(self.neutral_psi)
        ):
            raise ValueError("one finite neutral pressure per actuator required")
        if not np.isfinite(self.integral_limit_m_s) or self.integral_limit_m_s <= 0:
            raise ValueError("positive finite integral limit required")
        # Preserve the existing square-controller calculation exactly. For
        # redundant actuation use the minimum-norm pressure allocation.
        self.inverse = (
            np.linalg.inv(self.jacobian_m_per_psi)
            if self.action_size == 3
            else np.linalg.pinv(self.jacobian_m_per_psi)
        )
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)
        self.previous_effort = None

    def compute(
        self,
        *,
        position_offset_m,
        velocity_m_s,
        reference_now_m,
        preview_positions_m,
        preview_velocities_m_s,
        preview_accelerations_m_s2,
        previous_applied_psi,
        dt,
    ):
        """Only measured tip state, applied commands, and exposed preview.

        Offsets are relative to the measured settled tip position at reset.
        No reference identity, absolute time, physics state, or randomized
        plant parameters enter the learned policy.
        """
        arrays = [
            np.asarray(a, dtype=float)
            for a in [
                position_offset_m,
                velocity_m_s,
                reference_now_m,
                previous_applied_psi,
            ]
        ]
        previews = [
            np.asarray(a, dtype=float)
            for a in [
                preview_positions_m,
                preview_velocities_m_s,
                preview_accelerations_m_s2,
            ]
        ]
        if any(a.shape != (3,) or not np.all(np.isfinite(a)) for a in arrays[:3]):
            raise ValueError("finite 3-vector state inputs required")
        if arrays[3].shape != (self.action_size,) or not np.all(np.isfinite(arrays[3])):
            raise ValueError("one finite previous applied pressure per actuator required")
        if any(a.shape != (5, 3) or not np.all(np.isfinite(a)) for a in previews):
            raise ValueError("five finite Cartesian preview samples required")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        pos, vel, now, applied = arrays
        gx, gy, gz, fv, fa, kp, ki, kd, horizon = self.parameters
        future = [
            np.array([np.interp(horizon, PREVIEW_OFFSETS, p[:, i]) for i in range(3)])
            for p in previews
        ]
        error = now - pos
        integrate = np.ones(3, dtype=bool)
        if self.previous_effort is not None:
            achieved = self.jacobian_m_per_psi @ (applied - self.neutral_psi)
            integrate = (self.previous_effort - achieved) * error <= 1e-12
        self.integral = np.clip(
            self.integral + np.where(integrate, error * dt, 0.0),
            -self.integral_limit_m_s,
            self.integral_limit_m_s,
        )
        effort = (
            np.array([gx, gy, gz]) * future[0]
            + fv * future[1]
            + fa * future[2]
            + kp * error
            + ki * self.integral
            - kd * vel
        )
        self.previous_effort = effort.copy()
        return self.neutral_psi + self.inverse @ effort

    def save(self, path, metadata):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "algorithm": "cartesian_cross_entropy_episode_policy_search",
                    "parameter_names": PARAMETER_NAMES,
                    "parameters": self.parameters.tolist(),
                    "jacobian_m_per_psi": self.jacobian_m_per_psi.tolist(),
                    "neutral_psi": self.neutral_psi.tolist(),
                    "integral_limit_m_s": self.integral_limit_m_s,
                    "preview_offsets_s": PREVIEW_OFFSETS.tolist(),
                    "metadata": metadata,
                },
                indent=2,
            )
            + "\n"
        )
        return target

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text())
        if (
            state.get("schema_version") != 1
            or state.get("algorithm") != "cartesian_cross_entropy_episode_policy_search"
            or state.get("parameter_names") != list(PARAMETER_NAMES)
            or state.get("preview_offsets_s") != PREVIEW_OFFSETS.tolist()
        ):
            raise ValueError("incompatible Cartesian policy contract")
        return cls(
            state["parameters"],
            state["jacobian_m_per_psi"],
            state["neutral_psi"],
            state["integral_limit_m_s"],
        )
