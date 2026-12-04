"""Stable policy observation and action encoding.

The learned policy only sees signals that can also be supplied by a later
hardware adapter.  Simulator-only state such as MuJoCo generalized coordinates
is intentionally excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector(value: ArrayLike, size: int, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(size, float(array))
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite and broadcastable to ({size},)")
    return array.copy()


@dataclass(frozen=True, slots=True)
class PolicyEncodingConfig:
    """Fixed physical scales exported with every trained policy."""

    angle_scale_rad: float = float(np.deg2rad(5.0))
    angular_rate_scale_rad_s: float = float(np.deg2rad(10.0))
    out_of_plane_scale_rad: float = float(np.deg2rad(5.0))
    normalized_clip: float = 5.0
    include_out_of_plane: bool = True
    include_supply_pressure: bool = True

    def __post_init__(self) -> None:
        for name in (
            "angle_scale_rad",
            "angular_rate_scale_rad_s",
            "out_of_plane_scale_rad",
            "normalized_clip",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")


class PolicyObservationEncoder:
    """Encode tracking state and map normalized actions to pressure setpoints.

    The observation order is deterministic and available through
    :attr:`observation_names`, so a frozen actor can validate its deployment
    contract before it is allowed to command a plant.
    """

    def __init__(
        self,
        action_size: int,
        lower_pressure_bounds: ArrayLike,
        upper_pressure_bounds: ArrayLike,
        *,
        preview_count: int,
        neutral_pressure_action: ArrayLike | None = None,
        config: PolicyEncodingConfig | None = None,
    ) -> None:
        if action_size <= 0:
            raise ValueError("action_size must be positive")
        if preview_count <= 0:
            raise ValueError("preview_count must be positive")
        self.action_size = int(action_size)
        self.preview_count = int(preview_count)
        self.config = config or PolicyEncodingConfig()
        self.lower = _vector(
            lower_pressure_bounds, self.action_size, "lower_pressure_bounds"
        )
        self.upper = _vector(
            upper_pressure_bounds, self.action_size, "upper_pressure_bounds"
        )
        if np.any(self.lower >= self.upper):
            raise ValueError("each lower pressure bound must be below its upper bound")
        self._midpoint = 0.5 * (self.lower + self.upper)
        self._half_span = 0.5 * (self.upper - self.lower)
        self.neutral = (
            self._midpoint.copy()
            if neutral_pressure_action is None
            else _vector(
                neutral_pressure_action,
                self.action_size,
                "neutral_pressure_action",
            )
        )
        if np.any(self.neutral <= self.lower) or np.any(self.neutral >= self.upper):
            raise ValueError(
                "neutral_pressure_action must lie strictly inside the pressure bounds"
            )
        self._lower_span = self.neutral - self.lower
        self._upper_span = self.upper - self.neutral

        names = ["reference_now"]
        names.extend(f"reference_preview_{index}" for index in range(self.preview_count))
        names.extend(("bend_angle", "tracking_error", "bend_rate"))
        if self.config.include_out_of_plane:
            names.append("out_of_plane_angle")
        names.extend(f"measured_pressure_{index}" for index in range(self.action_size))
        if self.config.include_supply_pressure:
            names.append("supply_or_reservoir_pressure")
        names.extend(f"previous_applied_pressure_{index}" for index in range(self.action_size))
        self.observation_names = tuple(names)

    @property
    def observation_dim(self) -> int:
        return len(self.observation_names)

    def normalize_action(self, pressure_action: ArrayLike) -> NDArray[np.float32]:
        """Map an in-bounds physical pressure command to ``[-1, 1]``."""

        pressure = _vector(pressure_action, self.action_size, "pressure_action")
        tolerance = 1e-9
        if np.any(pressure < self.lower - tolerance) or np.any(
            pressure > self.upper + tolerance
        ):
            raise ValueError("pressure_action is outside the configured bounds")
        normalized = np.where(
            pressure >= self.neutral,
            (pressure - self.neutral) / self._upper_span,
            (pressure - self.neutral) / self._lower_span,
        )
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)

    def denormalize_action(self, normalized_action: ArrayLike) -> NDArray[np.float64]:
        """Map a policy action to physical psi before deterministic projection."""

        action = _vector(normalized_action, self.action_size, "normalized_action")
        if np.any(action < -1.000001) or np.any(action > 1.000001):
            raise ValueError("normalized_action must lie in [-1, 1]")
        action = np.clip(action, -1.0, 1.0)
        return np.where(
            action >= 0.0,
            self.neutral + action * self._upper_span,
            self.neutral + action * self._lower_span,
        )

    def _measured_pressures(self, observation: Any) -> NDArray[np.float64]:
        plant = observation.plant
        if self.action_size == 3 and plant.actuator_pressures is not None:
            measured = np.asarray(plant.actuator_pressures, dtype=float)
        elif self.action_size == 4:
            measured = np.asarray(plant.segment_pressures, dtype=float)
        elif self.action_size == 20:
            measured = np.asarray(plant.pouch_pressures, dtype=float).reshape(-1)
        else:
            raise ValueError(
                "cannot infer measured-pressure layout for action size "
                f"{self.action_size}"
            )
        return _vector(measured, self.action_size, "measured pressures")

    def _normalize_pressure(self, pressure: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(
            pressure >= self.neutral,
            (pressure - self.neutral) / self._upper_span,
            (pressure - self.neutral) / self._lower_span,
        )

    def encode(self, observation: Any) -> NDArray[np.float32]:
        """Return the fixed-order, dimensionless policy observation."""

        preview = np.asarray(observation.reference_preview.positions, dtype=float)
        if preview.shape != (self.preview_count,) or not np.all(np.isfinite(preview)):
            raise ValueError(
                f"reference preview must contain {self.preview_count} finite values"
            )
        angle_scale = self.config.angle_scale_rad
        values: list[NDArray[np.float64]] = [
            np.asarray(
                [float(observation.reference.position), *preview.tolist()], dtype=float
            )
            / angle_scale,
            np.asarray(
                [
                    float(observation.bend_angle) / angle_scale,
                    float(observation.tracking_error) / angle_scale,
                    float(observation.bend_rate)
                    / self.config.angular_rate_scale_rad_s,
                ],
                dtype=float,
            ),
        ]
        if self.config.include_out_of_plane:
            values.append(
                np.asarray(
                    [
                        float(observation.out_of_plane_angle)
                        / self.config.out_of_plane_scale_rad
                    ],
                    dtype=float,
                )
            )

        measured = self._measured_pressures(observation)
        values.append(self._normalize_pressure(measured))
        if self.config.include_supply_pressure:
            reservoir = observation.plant.reservoir_pressures
            if reservoir is None:
                supply = float(np.max(self.upper))
            else:
                reservoir_array = np.asarray(reservoir, dtype=float)
                if reservoir_array.size == 0 or not np.all(np.isfinite(reservoir_array)):
                    raise ValueError("reservoir pressures must be finite and nonempty")
                supply = float(np.mean(reservoir_array))
            global_midpoint = 0.5 * (float(np.min(self.lower)) + float(np.max(self.upper)))
            global_half_span = 0.5 * (
                float(np.max(self.upper)) - float(np.min(self.lower))
            )
            values.append(np.asarray([(supply - global_midpoint) / global_half_span]))

        previous = _vector(
            observation.previous_action, self.action_size, "previous_action"
        )
        values.append(self._normalize_pressure(previous))
        encoded = np.concatenate(values)
        if encoded.shape != (self.observation_dim,) or not np.all(np.isfinite(encoded)):
            raise ValueError("encoded policy observation is invalid")
        return np.clip(
            encoded,
            -self.config.normalized_clip,
            self.config.normalized_clip,
        ).astype(np.float32)

    def manifest(self) -> dict[str, Any]:
        """Serializable observation/action contract for checkpoints and export."""

        return {
            "observation_names": list(self.observation_names),
            "action_size": self.action_size,
            "preview_count": self.preview_count,
            "lower_pressure_bounds_psi": self.lower.tolist(),
            "upper_pressure_bounds_psi": self.upper.tolist(),
            "neutral_pressure_action_psi": self.neutral.tolist(),
            "angle_scale_rad": self.config.angle_scale_rad,
            "angular_rate_scale_rad_s": self.config.angular_rate_scale_rad_s,
            "out_of_plane_scale_rad": self.config.out_of_plane_scale_rad,
            "normalized_clip": self.config.normalized_clip,
            "include_out_of_plane": self.config.include_out_of_plane,
            "include_supply_pressure": self.config.include_supply_pressure,
        }


__all__ = ["PolicyEncodingConfig", "PolicyObservationEncoder"]
