"""Sampled-data signed-angle tracking environment.

The environment deliberately has no Gym dependency.  Its ``StepResult`` can
still be unpacked as ``observation, reward, terminated, truncated, info``.
Actions are absolute pressure commands; projection and the independent safety
supervisor are applied before the simulator advances.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from course_project.geometry import (
    BendAngles,
    Plane,
    bend_angles_from_chord,
    bend_angles_from_quaternion,
)
from course_project.plants import ArmObservation, SoftArmPlant
from course_project.projection import PressureProjector
from course_project.references import Reference, ReferencePreview, ReferenceSample
from course_project.safety import SafetySupervisor


@dataclass(slots=True)
class RewardConfig:
    """Weights for a negative-cost tracking reward."""

    angle_error: float = 1.0
    out_of_plane: float = 0.1
    pressure_rate: float = 1e-3
    projection: float = 0.1
    fault: float = 10.0

    def __post_init__(self) -> None:
        for name in (
            "angle_error",
            "out_of_plane",
            "pressure_rate",
            "projection",
            "fault",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"reward weight {name} must be finite and nonnegative")
            setattr(self, name, value)


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    angle_error: float
    out_of_plane: float
    pressure_rate: float
    projection: float
    fault: float

    @property
    def total(self) -> float:
        return -float(
            self.angle_error
            + self.out_of_plane
            + self.pressure_rate
            + self.projection
            + self.fault
        )


@dataclass(slots=True)
class AngleTrackingConfig:
    """Geometry, preview, reward, and episode options."""

    plane: Plane = "yz"
    angle_mode: Literal["orientation", "chord"] = "orientation"
    base_position: ArrayLike = field(
        # The packaged simulator's mount is at z=0.576 m and the arm hangs
        # toward -z.  Keep this configurable for alternate XML models.
        default_factory=lambda: np.array([0.0, 0.0, 0.576], dtype=float)
    )
    longitudinal_axis: ArrayLike = (0.0, 0.0, -1.0)
    preview_steps: int | None = None
    preview_offsets_s: ArrayLike | None = None
    max_duration_s: float | None = None
    max_abs_out_of_plane: float | None = None
    terminate_on_fault: bool = True
    default_fill_rate_psi_s: float = 1e6
    default_vent_rate_psi_s: float = 1e6
    total_pressure_cap_psi: float | None = None
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        if self.plane not in ("yz", "xz"):
            raise ValueError("plane must be 'yz' or 'xz'")
        if self.angle_mode not in ("orientation", "chord"):
            raise ValueError("angle_mode must be 'orientation' or 'chord'")
        self.base_position = np.asarray(self.base_position, dtype=float)
        self.longitudinal_axis = np.asarray(self.longitudinal_axis, dtype=float)
        if self.base_position.shape != (3,) or not np.all(
            np.isfinite(self.base_position)
        ):
            raise ValueError("base_position must contain three finite values")
        if self.longitudinal_axis.shape != (3,) or not np.all(
            np.isfinite(self.longitudinal_axis)
        ) or np.linalg.norm(self.longitudinal_axis) == 0.0:
            raise ValueError("longitudinal_axis must be a finite nonzero 3-vector")
        if self.preview_steps is not None and (
            not isinstance(self.preview_steps, int) or self.preview_steps < 1
        ):
            raise ValueError("preview_steps must be a positive integer")
        if self.preview_offsets_s is not None:
            offsets = np.asarray(self.preview_offsets_s, dtype=float)
            if (
                offsets.ndim != 1
                or offsets.size == 0
                or not np.all(np.isfinite(offsets))
                or np.any(offsets <= 0.0)
                or np.any(np.diff(offsets) <= 0.0)
            ):
                raise ValueError(
                    "preview_offsets_s must be a strictly increasing sequence "
                    "of positive finite times"
                )
            self.preview_offsets_s = offsets.copy()
        if self.preview_steps is not None and self.preview_offsets_s is not None:
            raise ValueError(
                "set only one of preview_steps or preview_offsets_s"
            )
        if self.max_duration_s is not None:
            self.max_duration_s = float(self.max_duration_s)
            if not np.isfinite(self.max_duration_s) or self.max_duration_s <= 0.0:
                raise ValueError("max_duration_s must be finite and positive")
        if self.max_abs_out_of_plane is not None:
            self.max_abs_out_of_plane = float(self.max_abs_out_of_plane)
            if (
                not np.isfinite(self.max_abs_out_of_plane)
                or self.max_abs_out_of_plane < 0.0
            ):
                raise ValueError("max_abs_out_of_plane must be finite and nonnegative")
        for name in ("default_fill_rate_psi_s", "default_vent_rate_psi_s"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)

    @property
    def preview_count(self) -> int:
        """Number of future reference positions exposed to a policy."""

        if self.preview_offsets_s is not None:
            return int(np.asarray(self.preview_offsets_s).size)
        if self.preview_steps is not None:
            return self.preview_steps
        return 3

    def resolved_preview_offsets(self, dt: float) -> NDArray[np.float64]:
        """Resolve configured look-ahead horizons to seconds."""

        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self.preview_offsets_s is not None:
            return np.asarray(self.preview_offsets_s, dtype=float).copy()
        if self.preview_steps is not None:
            return dt * np.arange(1, self.preview_steps + 1, dtype=float)
        return np.array([0.05, 0.10, 0.20], dtype=float)


@dataclass(frozen=True, slots=True)
class TrackingObservation:
    """Controller-facing state and correctly aligned reference information."""

    plant: ArmObservation
    bend_angle: float
    out_of_plane_angle: float
    bend_rate: float
    out_of_plane_rate: float
    reference: ReferenceSample
    next_reference: ReferenceSample
    reference_preview: ReferencePreview
    previous_action: NDArray[np.float64]
    dt: float

    @property
    def time(self) -> float:
        return self.plant.time

    @property
    def angle(self) -> float:
        return self.bend_angle

    @property
    def angular_velocity(self) -> float:
        return self.bend_rate

    @property
    def target(self) -> float:
        return self.reference.position

    @property
    def next_target(self) -> float:
        return self.next_reference.position

    @property
    def tracking_error(self) -> float:
        return self.reference.position - self.bend_angle

    def as_vector(self, *, include_pouch_pressures: bool = True) -> NDArray[np.float64]:
        """Flatten the state for a policy without imposing normalization."""

        components = [
            np.array(
                [
                    self.bend_angle,
                    self.bend_rate,
                    self.out_of_plane_angle,
                    self.out_of_plane_rate,
                    self.reference.position,
                    self.reference.velocity,
                ],
                dtype=float,
            ),
            self.reference_preview.positions,
            self.reference_preview.velocities,
            self.previous_action,
        ]
        if include_pouch_pressures:
            components.append(self.plant.pouch_pressures.reshape(-1))
        return np.concatenate(components)


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: TrackingObservation
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]

    def __iter__(self):
        yield self.observation
        yield self.reward
        yield self.terminated
        yield self.truncated
        yield self.info


class AngleTrackingEnv:
    """Closed-loop environment shared by PID and learned controllers."""

    def __init__(
        self,
        plant: SoftArmPlant,
        reference: Reference,
        *,
        projector: Any | None = None,
        safety: Any | None = None,
        config: AngleTrackingConfig | None = None,
    ) -> None:
        self.plant = plant
        self.reference_signal = reference
        self.config = config or AngleTrackingConfig()
        lower, upper = plant.pressure_bounds
        self.projector = projector or PressureProjector(
            lower_bounds=lower,
            upper_bounds=upper,
            fill_rates=self.config.default_fill_rate_psi_s,
            vent_rates=self.config.default_vent_rate_psi_s,
            total_pressure_cap=self.config.total_pressure_cap_psi,
        )
        self.safety = safety
        self.dt = plant.dt
        self._home_quaternion: NDArray[np.float64] | None = None
        self._neutral_bend = 0.0
        self._neutral_oop = 0.0
        self._previous_angles: BendAngles | None = None
        self._observation: TrackingObservation | None = None
        self._last_action = plant.neutral_action.copy()
        self._fault_count = 0
        self._was_latched = False

    @property
    def observation(self) -> TrackingObservation:
        if self._observation is None:
            raise RuntimeError("call reset() before using the environment")
        return self._observation

    @property
    def action_size(self) -> int:
        return self.plant.action_size

    @property
    def fault_count(self) -> int:
        return self._fault_count

    def _angles(self, observation: ArmObservation) -> BendAngles:
        if self.config.angle_mode == "orientation":
            return bend_angles_from_quaternion(
                observation.tip_quaternion,
                plane=self.config.plane,
                longitudinal_axis=self.config.longitudinal_axis,
                reference_quaternion=self._home_quaternion,
            )
        return bend_angles_from_chord(
            self.config.base_position,
            observation.tip_position,
            plane=self.config.plane,
            neutral_bend=self._neutral_bend,
            neutral_out_of_plane=self._neutral_oop,
        )

    def _make_observation(
        self, plant_observation: ArmObservation, angles: BendAngles
    ) -> TrackingObservation:
        if self._previous_angles is None:
            bend_rate = 0.0
            oop_rate = 0.0
        else:
            bend_rate = (angles.bend - self._previous_angles.bend) / self.dt
            oop_rate = (
                angles.out_of_plane - self._previous_angles.out_of_plane
            ) / self.dt
        time = plant_observation.time
        # With no override the policy sees short-, medium-, and longer-horizon
        # intent at 50/100/200 ms. ``preview_steps`` retains the former
        # consecutive-tick behavior for existing callers.
        offsets = self.config.resolved_preview_offsets(self.dt)
        state = TrackingObservation(
            plant=plant_observation,
            bend_angle=angles.bend,
            out_of_plane_angle=angles.out_of_plane,
            bend_rate=float(bend_rate),
            out_of_plane_rate=float(oop_rate),
            reference=self.reference_signal.sample(time),
            next_reference=self.reference_signal.sample(time + self.dt),
            reference_preview=self.reference_signal.preview(time, offsets),
            previous_action=self._last_action.copy(),
            dt=self.dt,
        )
        self._previous_angles = angles
        return state

    def reset(self) -> TrackingObservation:
        plant_observation = self.plant.reset()
        if self.safety is not None and hasattr(self.safety, "reset"):
            self.safety.reset()
        self._last_action = self.plant.neutral_action.copy()
        self._fault_count = 0
        self._was_latched = False
        self._previous_angles = None
        if self.config.angle_mode == "orientation":
            self._home_quaternion = plant_observation.tip_quaternion.copy()
            self._neutral_bend = 0.0
            self._neutral_oop = 0.0
        else:
            self._home_quaternion = None
            neutral = bend_angles_from_chord(
                self.config.base_position,
                plant_observation.tip_position,
                plane=self.config.plane,
            )
            self._neutral_bend = neutral.bend
            self._neutral_oop = neutral.out_of_plane
        angles = self._angles(plant_observation)
        self._observation = self._make_observation(plant_observation, angles)
        return self._observation

    def _projection_activity(self, projection: Any) -> float:
        activity = getattr(projection, "activity", None)
        if activity is None:
            desired = np.asarray(projection.applied, dtype=float)
            correction = np.asarray(getattr(projection, "correction", 0.0), dtype=float)
            return float(np.mean(np.abs(correction) > 1e-10)) if desired.size else 0.0
        if hasattr(activity, "fraction"):
            return float(activity.fraction)
        array = np.asarray(activity)
        return float(np.mean(array))

    def _measured_action_pressures(
        self, observation: ArmObservation
    ) -> NDArray[np.float64]:
        if self.plant.mode == "calibrated_three":
            if observation.actuator_pressures is not None:
                return observation.actuator_pressures.copy()
            return observation.segment_pressures[1:].copy()
        if self.plant.mode == "segments_four":
            return observation.segment_pressures.copy()
        return observation.pouch_pressures.reshape(-1).copy()

    def _apply_safety(
        self,
        action: NDArray[np.float64],
        observation: TrackingObservation,
    ) -> tuple[NDArray[np.float64], Any | None]:
        if self.safety is None:
            return action, None
        recheck_options = (
            {"allow_same_timestamp": True}
            if isinstance(self.safety, SafetySupervisor) else {}
        )
        result = self.safety.apply(
            action,
            timestamp=observation.time,
            bend=observation.bend_angle,
            out_of_plane=observation.out_of_plane_angle,
            pressures=self._measured_action_pressures(observation.plant),
            **recheck_options,
        )
        applied = np.asarray(result.applied_command, dtype=float)
        if applied.shape != (self.action_size,) or not np.all(np.isfinite(applied)):
            raise ValueError("safety supervisor returned an invalid fallback action")
        self._record_safety_status(result.status)
        return applied.copy(), result

    def _record_safety_status(self, status: Any) -> None:
        latched = bool(status.latched)
        if latched and not self._was_latched:
            self._fault_count += 1
        self._was_latched = latched

    def _reward(
        self,
        observation: TrackingObservation,
        action_delta: NDArray[np.float64],
        projection_activity: float,
        faulted: bool,
    ) -> RewardBreakdown:
        weights = self.config.reward
        error = observation.reference.position - observation.bend_angle
        return RewardBreakdown(
            angle_error=weights.angle_error * error * error,
            out_of_plane=(
                weights.out_of_plane * observation.out_of_plane_angle**2
            ),
            pressure_rate=(
                weights.pressure_rate
                * float(np.mean((action_delta / self.dt) ** 2))
            ),
            projection=weights.projection * float(projection_activity),
            fault=weights.fault * float(faulted),
        )

    def step(self, desired_action: ArrayLike) -> StepResult:
        """Project and apply one action, scoring the resulting ``t + dt`` state."""

        current = self.observation
        desired = np.asarray(desired_action, dtype=float)
        if desired.shape != (self.action_size,) or not np.all(np.isfinite(desired)):
            raise ValueError(
                f"desired action must be finite with shape ({self.action_size},)"
            )
        projection = self.projector.project(desired, self._last_action, self.dt)
        projected = np.asarray(projection.applied, dtype=float)
        applied, safety_result = self._apply_safety(projected, current)
        action_delta = applied - self._last_action
        plant_observation = self.plant.step(applied)
        self._last_action = applied.copy()
        angles = self._angles(plant_observation)
        next_observation = self._make_observation(plant_observation, angles)
        self._observation = next_observation

        # An action can move a safe current state beyond the safety envelope.
        # Check that resulting state now, including on the final episode tick.
        post_step_safety = None
        if self.safety is not None and hasattr(self.safety, "check"):
            post_step_safety = self.safety.check(
                timestamp=next_observation.time,
                bend=next_observation.bend_angle,
                out_of_plane=next_observation.out_of_plane_angle,
                pressures=self._measured_action_pressures(next_observation.plant),
            )
            self._record_safety_status(post_step_safety)

        activity = self._projection_activity(projection)
        faulted = bool(
            (safety_result is not None and safety_result.status.latched)
            or (post_step_safety is not None and post_step_safety.latched)
        )
        reward_parts = self._reward(
            next_observation, action_delta, activity, faulted
        )
        oop_terminated = bool(
            self.config.max_abs_out_of_plane is not None
            and abs(next_observation.out_of_plane_angle)
            > self.config.max_abs_out_of_plane
        )
        terminated = oop_terminated or (
            self.config.terminate_on_fault and faulted
        )
        truncated = bool(
            self.config.max_duration_s is not None
            and next_observation.time + 1e-12 >= self.config.max_duration_s
        )
        info: dict[str, Any] = {
            "desired_action": desired.copy(),
            "projected_action": projected.copy(),
            "applied_action": applied.copy(),
            "projection": projection,
            "projection_activity": activity,
            "safety": safety_result,
            "post_step_safety": post_step_safety,
            "faulted": faulted,
            "fault_count": self._fault_count,
            "reward_breakdown": reward_parts,
            "reference_time": next_observation.time,
        }
        return StepResult(
            observation=next_observation,
            reward=reward_parts.total,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def close(self) -> None:
        self.plant.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


SoftArmTrackingEnv = AngleTrackingEnv


__all__ = [
    "AngleTrackingConfig",
    "AngleTrackingEnv",
    "RewardBreakdown",
    "RewardConfig",
    "SoftArmTrackingEnv",
    "StepResult",
    "TrackingObservation",
]
