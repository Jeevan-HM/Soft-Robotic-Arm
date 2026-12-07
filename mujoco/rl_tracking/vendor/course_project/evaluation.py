"""Rollout collection and controller-comparison metrics."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from course_project.env import AngleTrackingEnv, TrackingObservation


@dataclass(frozen=True, slots=True)
class RolloutSample:
    time: float
    bend_angle: float
    reference_angle: float
    out_of_plane_angle: float
    desired_action: NDArray[np.float64]
    applied_action: NDArray[np.float64]
    projection_activity: float
    faulted: bool
    fault_count: int
    reward: float

    @property
    def error(self) -> float:
        return self.reference_angle - self.bend_angle


@dataclass(frozen=True, slots=True)
class RolloutMetrics:
    """Scalar summaries used for PID/RL comparisons.

    Angle fields are radians. ``pressure_variation_psi`` is the mean absolute
    per-channel command change between control samples; ``total_pressure_variation_psi``
    is their sum across all transitions and channels.
    """

    angle_rmse_rad: float
    angle_max_error_rad: float
    pressure_variation_psi: float
    total_pressure_variation_psi: float
    projection_activity: float
    projection_step_fraction: float
    out_of_plane_max_rad: float
    fault_count: int
    sample_count: int
    duration_s: float

    @property
    def angle_rmse_deg(self) -> float:
        return float(np.rad2deg(self.angle_rmse_rad))

    @property
    def angle_max_error_deg(self) -> float:
        return float(np.rad2deg(self.angle_max_error_rad))

    @property
    def out_of_plane_max_deg(self) -> float:
        return float(np.rad2deg(self.out_of_plane_max_rad))

    # Concise aliases for reporting code.
    @property
    def rmse(self) -> float:
        return self.angle_rmse_rad

    @property
    def max_error(self) -> float:
        return self.angle_max_error_rad

    @property
    def oop_max(self) -> float:
        return self.out_of_plane_max_rad

    @property
    def faults(self) -> int:
        return self.fault_count

    def as_dict(self) -> dict[str, float | int]:
        return {
            "angle_rmse_rad": self.angle_rmse_rad,
            "angle_rmse_deg": self.angle_rmse_deg,
            "angle_max_error_rad": self.angle_max_error_rad,
            "angle_max_error_deg": self.angle_max_error_deg,
            "pressure_variation_psi": self.pressure_variation_psi,
            "total_pressure_variation_psi": self.total_pressure_variation_psi,
            "projection_activity": self.projection_activity,
            "projection_step_fraction": self.projection_step_fraction,
            "out_of_plane_max_rad": self.out_of_plane_max_rad,
            "out_of_plane_max_deg": self.out_of_plane_max_deg,
            "fault_count": self.fault_count,
            "sample_count": self.sample_count,
            "duration_s": self.duration_s,
        }


@dataclass(frozen=True, slots=True)
class RolloutResult:
    samples: tuple[RolloutSample, ...]
    metrics: RolloutMetrics
    total_reward: float
    terminated: bool
    truncated: bool
    final_observation: TrackingObservation


def compute_rollout_metrics(
    samples: Sequence[RolloutSample],
    *,
    initial_action: ArrayLike | None = None,
) -> RolloutMetrics:
    """Compute all proposal-facing metrics from aligned rollout samples."""

    if not samples:
        raise ValueError("at least one rollout sample is required")
    errors = np.asarray([sample.error for sample in samples], dtype=float)
    oop = np.asarray([sample.out_of_plane_angle for sample in samples], dtype=float)
    activity = np.asarray([sample.projection_activity for sample in samples], dtype=float)
    actions = np.stack([sample.applied_action for sample in samples])
    if initial_action is None:
        differences = np.diff(actions, axis=0)
    else:
        initial = np.asarray(initial_action, dtype=float)
        if initial.shape != actions.shape[1:]:
            raise ValueError("initial_action shape does not match rollout actions")
        differences = np.diff(np.concatenate((initial[None, ...], actions), axis=0), axis=0)
    if differences.size:
        abs_differences = np.abs(differences)
        mean_variation = float(np.mean(abs_differences))
        total_variation = float(np.sum(abs_differences))
    else:
        mean_variation = 0.0
        total_variation = 0.0
    times = np.asarray([sample.time for sample in samples], dtype=float)
    # Environment timestamps are episode-relative and the first logged sample
    # follows one control tick, so duration runs from reset at t=0 to the final
    # sample (rather than from the first sample to the last).
    duration = float(times[-1])
    return RolloutMetrics(
        angle_rmse_rad=float(np.sqrt(np.mean(errors**2))),
        angle_max_error_rad=float(np.max(np.abs(errors))),
        pressure_variation_psi=mean_variation,
        total_pressure_variation_psi=total_variation,
        projection_activity=float(np.mean(activity)),
        projection_step_fraction=float(np.mean(activity > 0.0)),
        out_of_plane_max_rad=float(np.max(np.abs(oop))),
        fault_count=max(sample.fault_count for sample in samples),
        sample_count=len(samples),
        duration_s=duration,
    )


def _controller_action(
    controller: Any,
    observation: TrackingObservation,
    env: AngleTrackingEnv,
) -> NDArray[np.float64]:
    compute = getattr(controller, "compute", controller)
    if not callable(compute):
        raise TypeError("controller must be callable or provide compute(observation)")
    try:
        parameters = inspect.signature(compute).parameters
    except (TypeError, ValueError):
        parameters = {}
    kwargs: dict[str, Any] = {}
    if "projector" in parameters:
        kwargs["projector"] = env.projector
    action = np.asarray(compute(observation, **kwargs), dtype=float)
    # A constrained PID projects internally to update its integral.  Send its
    # original request to the environment so projection is logged exactly once
    # in the authoritative plant path.
    last_step = getattr(controller, "last_step", None)
    if last_step is not None and hasattr(last_step, "desired_action"):
        return np.asarray(last_step.desired_action, dtype=float).copy()
    return action


def rollout(
    env: AngleTrackingEnv,
    controller: Any,
    *,
    duration_s: float | None = None,
    steps: int | None = None,
    reset: bool = True,
    on_sample: Callable[[AngleTrackingEnv, RolloutSample], None] | None = None,
) -> RolloutResult:
    """Run a deterministic sampled-data rollout and compute aligned metrics."""

    if (duration_s is None) == (steps is None):
        raise ValueError("provide exactly one of duration_s or steps")
    if duration_s is not None:
        duration_s = float(duration_s)
        if not np.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        step_count = int(np.ceil(duration_s / env.dt - 1e-12))
    else:
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError("steps must be a positive integer")
        step_count = steps

    if reset:
        observation = env.reset()
        reset_controller = getattr(controller, "reset", None)
        if callable(reset_controller):
            reset_controller()
    else:
        observation = env.observation
    initial_action = observation.previous_action.copy()
    samples: list[RolloutSample] = []
    total_reward = 0.0
    terminated = False
    truncated = False
    for _ in range(step_count):
        desired = _controller_action(controller, observation, env)
        result = env.step(desired)
        observation = result.observation
        total_reward += result.reward
        samples.append(
            RolloutSample(
                time=observation.time,
                bend_angle=observation.bend_angle,
                reference_angle=observation.reference.position,
                out_of_plane_angle=observation.out_of_plane_angle,
                desired_action=np.asarray(result.info["desired_action"], dtype=float).copy(),
                applied_action=np.asarray(result.info["applied_action"], dtype=float).copy(),
                projection_activity=float(result.info["projection_activity"]),
                faulted=bool(result.info["faulted"]),
                fault_count=int(result.info["fault_count"]),
                reward=float(result.reward),
            )
        )
        if on_sample is not None:
            on_sample(env, samples[-1])
        terminated = result.terminated
        truncated = result.truncated
        if terminated or truncated:
            break
    if not samples:
        raise RuntimeError("rollout produced no samples")
    return RolloutResult(
        samples=tuple(samples),
        metrics=compute_rollout_metrics(samples, initial_action=initial_action),
        total_reward=float(total_reward),
        terminated=terminated,
        truncated=truncated,
        final_observation=observation,
    )


evaluate_controller = rollout


__all__ = [
    "RolloutMetrics",
    "RolloutResult",
    "RolloutSample",
    "compute_rollout_metrics",
    "evaluate_controller",
    "rollout",
]
