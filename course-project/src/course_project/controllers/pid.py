"""Constrained signed-angle PID baseline.

The controller emits absolute pressure commands.  A scalar bending effort is
mapped onto opposing segments (and, optionally, all twenty pouches), then sent
through the same deterministic pressure projector used by learned policies.
Back-calculation keeps the integral state from winding up when pressure, slew,
or coupled-pressure constraints alter the requested action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from course_project.plants import ActionMode, action_size, default_neutral_action


def action_basis(
    mode: ActionMode | str,
    *,
    plane: Literal["yz", "xz"] = "yz",
    pouch_profile: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Map positive signed-angle effort to the selected action layout.

    For the default ``yz`` plane, positive effort raises S2 and lowers S4.
    This matches the project convention that positive bending points toward
    S2.  In the ``xz`` plane, positive effort raises S1 and lowers S3.  S1 is
    sealed in ``calibrated_three``, so that mode can create positive-x effort
    only by lowering S3 relative to its neutral command.
    """

    mode = str(mode).lower()
    segment_basis = (
        np.array([0.0, 1.0, 0.0, -1.0])
        if plane == "yz"
        else np.array([1.0, 0.0, -1.0, 0.0])
    )
    if plane not in ("yz", "xz"):
        raise ValueError("plane must be 'yz' or 'xz'")
    if mode == "calibrated_three":
        return segment_basis[1:].copy()  # active segments S2, S3, S4
    if mode == "segments_four":
        return segment_basis
    if mode == "pouches_twenty":
        profile = (
            np.ones(5, dtype=float)
            if pouch_profile is None
            else np.asarray(pouch_profile, dtype=float)
        )
        if profile.shape != (5,) or not np.all(np.isfinite(profile)):
            raise ValueError("pouch_profile must contain five finite values")
        mean = float(np.mean(profile))
        if mean <= 0.0:
            raise ValueError("pouch_profile must have a positive mean")
        profile = profile / mean
        return (segment_basis[:, None] * profile[None, :]).reshape(-1)
    raise ValueError(
        "mode must be 'calibrated_three', 'segments_four', or 'pouches_twenty'"
    )


@dataclass(slots=True)
class PIDConfig:
    """Tunable gains, command allocation, and anti-windup settings."""

    action_mode: ActionMode = "calibrated_three"
    plane: Literal["yz", "xz"] = "yz"
    kp: float = 25.0
    ki: float = 2.0
    kd: float = 1.0
    anti_windup_gain: float = 5.0
    integral_limit: float = 0.5
    derivative_filter_tau_s: float = 0.02
    neutral_pressure_psi: float | None = None
    neutral_action: ArrayLike | None = None
    min_pressure_psi: float | ArrayLike = 0.0
    max_pressure_psi: float | ArrayLike = 9.0
    pouch_profile: ArrayLike = field(
        default_factory=lambda: np.ones(5, dtype=float)
    )

    def __post_init__(self) -> None:
        for name in ("kp", "ki", "kd", "anti_windup_gain"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)
        self.integral_limit = float(self.integral_limit)
        self.derivative_filter_tau_s = float(self.derivative_filter_tau_s)
        if not np.isfinite(self.integral_limit) or self.integral_limit < 0.0:
            raise ValueError("integral_limit must be finite and nonnegative")
        if (
            not np.isfinite(self.derivative_filter_tau_s)
            or self.derivative_filter_tau_s < 0.0
        ):
            raise ValueError("derivative_filter_tau_s must be finite and nonnegative")
        if self.neutral_pressure_psi is not None:
            self.neutral_pressure_psi = float(self.neutral_pressure_psi)
            if (
                not np.isfinite(self.neutral_pressure_psi)
                or self.neutral_pressure_psi < 0.0
            ):
                raise ValueError(
                    "neutral_pressure_psi must be finite and nonnegative"
                )


@dataclass(frozen=True, slots=True)
class PIDStep:
    """One controller update, including the pre-projection request."""

    action: NDArray[np.float64]
    desired_action: NDArray[np.float64]
    effort: float
    achieved_effort: float
    error: float
    error_rate: float
    integral: float
    projection_activity: float
    projection_result: Any | None = field(default=None, repr=False, compare=False)


def _vector(value: float | ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(size, float(array))
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and broadcastable to shape ({size},)")
    return array.copy()


class ConstrainedPIDController:
    """PID controller with action allocation and projection-aware anti-windup."""

    def __init__(self, config: PIDConfig | None = None) -> None:
        self.config = config or PIDConfig()
        self.size = action_size(self.config.action_mode)
        self.basis = action_basis(
            self.config.action_mode,
            plane=self.config.plane,
            pouch_profile=self.config.pouch_profile,
        )
        self.neutral_action = (
            default_neutral_action(
                self.config.action_mode, self.config.neutral_pressure_psi
            )
            if self.config.neutral_action is None
            else _vector(self.config.neutral_action, self.size, "neutral_action")
        )
        self.lower_bounds = _vector(
            self.config.min_pressure_psi, self.size, "min_pressure_psi"
        )
        self.upper_bounds = _vector(
            self.config.max_pressure_psi, self.size, "max_pressure_psi"
        )
        if np.any(self.lower_bounds > self.upper_bounds):
            raise ValueError("minimum pressure exceeds maximum pressure")
        if np.any(self.neutral_action < self.lower_bounds) or np.any(
            self.neutral_action > self.upper_bounds
        ):
            raise ValueError("neutral action lies outside the pressure bounds")
        if float(np.dot(self.basis, self.basis)) <= 0.0:
            raise ValueError("the selected action basis cannot control this plane")
        self.integral = 0.0
        self._filtered_error_rate = 0.0
        self._previous_error: float | None = None
        self.last_step: PIDStep | None = None

    def reset(self) -> None:
        self.integral = 0.0
        self._filtered_error_rate = 0.0
        self._previous_error = None
        self.last_step = None

    @staticmethod
    def _sample_values(reference: Any) -> tuple[float, float]:
        if np.isscalar(reference):
            return float(reference), 0.0
        for position_name in ("position", "value", "angle"):
            if hasattr(reference, position_name):
                position = float(getattr(reference, position_name))
                velocity = float(getattr(reference, "velocity", 0.0))
                return position, velocity
        values = np.asarray(reference, dtype=float).reshape(-1)
        if values.size not in (1, 2):
            raise TypeError("reference must be scalar or expose position and velocity")
        return float(values[0]), float(values[1]) if values.size == 2 else 0.0

    @staticmethod
    def _project(
        projector: Any,
        desired: NDArray[np.float64],
        previous: NDArray[np.float64],
        dt: float,
    ) -> tuple[NDArray[np.float64], Any]:
        if hasattr(projector, "project"):
            result = projector.project(desired, previous, dt)
        else:
            result = projector(desired, previous, dt)
        applied = getattr(result, "applied", result)
        action = np.asarray(applied, dtype=float)
        if action.shape != desired.shape or not np.all(np.isfinite(action)):
            raise ValueError("projector returned an invalid pressure action")
        return action.copy(), result

    def update(
        self,
        measured_angle: float,
        target_angle: float,
        *,
        dt: float,
        measured_rate: float = 0.0,
        target_rate: float = 0.0,
        previous_action: ArrayLike | None = None,
        projector: Any | None = None,
    ) -> PIDStep:
        """Compute and constrain one absolute-pressure action.

        ``target_angle`` should be the target for the state that will result
        after this action (normally the reference at ``t + dt``).
        """

        dt = float(dt)
        values = np.array(
            [measured_angle, target_angle, measured_rate, target_rate, dt], dtype=float
        )
        if not np.all(np.isfinite(values)) or dt <= 0.0:
            raise ValueError("angles, rates, and positive dt must be finite")

        error = float(target_angle - measured_angle)
        supplied_error_rate = float(target_rate - measured_rate)
        if self._previous_error is None:
            finite_difference_rate = supplied_error_rate
        else:
            finite_difference_rate = (error - self._previous_error) / dt
        # Prefer measured/reference rates when callers provide them; the finite
        # difference remains a useful fallback for angle-only observations.
        raw_error_rate = (
            supplied_error_rate
            if measured_rate != 0.0 or target_rate != 0.0
            else finite_difference_rate
        )
        tau = self.config.derivative_filter_tau_s
        alpha = 1.0 if tau == 0.0 else dt / (tau + dt)
        self._filtered_error_rate += alpha * (
            raw_error_rate - self._filtered_error_rate
        )

        candidate_integral = np.clip(
            self.integral + error * dt,
            -self.config.integral_limit,
            self.config.integral_limit,
        )
        effort = (
            self.config.kp * error
            + self.config.ki * candidate_integral
            + self.config.kd * self._filtered_error_rate
        )
        desired = self.neutral_action + self.basis * effort
        previous = (
            self.neutral_action
            if previous_action is None
            else _vector(previous_action, self.size, "previous_action")
        )
        projection_result: Any | None = None
        if projector is None:
            action = np.clip(desired, self.lower_bounds, self.upper_bounds)
        else:
            action, projection_result = self._project(
                projector, desired, previous, dt
            )
            action = np.clip(action, self.lower_bounds, self.upper_bounds)

        denominator = float(np.dot(self.basis, self.basis))
        achieved_effort = float(
            np.dot(self.basis, action - self.neutral_action) / denominator
        )
        if self.config.ki > 0.0:
            candidate_integral += (
                self.config.anti_windup_gain
                * (achieved_effort - effort)
                * dt
                / self.config.ki
            )
        self.integral = float(
            np.clip(
                candidate_integral,
                -self.config.integral_limit,
                self.config.integral_limit,
            )
        )
        correction = action - desired
        span = np.maximum(self.upper_bounds - self.lower_bounds, 1e-12)
        activity = float(np.max(np.abs(correction) / span))
        self._previous_error = error
        step = PIDStep(
            action=action.copy(),
            desired_action=desired.copy(),
            effort=float(effort),
            achieved_effort=achieved_effort,
            error=error,
            error_rate=float(self._filtered_error_rate),
            integral=self.integral,
            projection_activity=activity,
            projection_result=projection_result,
        )
        self.last_step = step
        return step

    def compute(
        self,
        observation: Any,
        reference: Any | None = None,
        *,
        dt: float | None = None,
        previous_action: ArrayLike | None = None,
        projector: Any | None = None,
    ) -> NDArray[np.float64]:
        """Convenience adapter for :class:`course_project.env.TrackingObservation`."""

        angle = float(
            getattr(observation, "bend_angle", getattr(observation, "angle", np.nan))
        )
        angle_rate = float(
            getattr(
                observation,
                "bend_rate",
                getattr(observation, "angular_velocity", 0.0),
            )
        )
        if reference is None:
            reference = getattr(
                observation,
                "next_reference",
                getattr(observation, "reference", None),
            )
        if reference is None:
            raise ValueError("a reference sample is required")
        target, target_rate = self._sample_values(reference)
        resolved_dt = dt if dt is not None else getattr(observation, "dt", None)
        if resolved_dt is None:
            raise ValueError("dt is required")
        if previous_action is None:
            previous_action = getattr(observation, "previous_action", None)
        return self.update(
            angle,
            target,
            dt=float(resolved_dt),
            measured_rate=angle_rate,
            target_rate=target_rate,
            previous_action=previous_action,
            projector=projector,
        ).action


__all__ = [
    "ConstrainedPIDController",
    "PIDConfig",
    "PIDStep",
    "action_basis",
]
