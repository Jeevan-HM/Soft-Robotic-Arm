"""Projection of desired pouch pressures onto actuator constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class ProjectionActivity:
    """Diagnostics showing which constraints changed the requested command."""

    lower_bound: np.ndarray
    upper_bound: np.ndarray
    fill_slew: np.ndarray
    vent_slew: np.ndarray
    total_pressure: bool
    projected: np.ndarray

    @property
    def any(self) -> bool:
        return bool(np.any(self.projected))

    @property
    def fraction(self) -> float:
        return float(np.mean(self.projected))


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Applied pressure and differences from the prior and desired commands."""

    applied: np.ndarray
    delta: np.ndarray
    correction: np.ndarray
    activity: ProjectionActivity

    @property
    def command(self) -> np.ndarray:
        """Alias for ``applied``."""

        return self.applied


@dataclass(slots=True)
class PressureProjector:
    """Euclidean projection onto pressure, slew, and optional sum constraints.

    ``fill_rates`` and ``vent_rates`` are nonnegative magnitudes in pressure
    units per second.  Arrays may have any channel layout, including ``(4, 5)``
    for all pouches.  Scalar configuration values are broadcast to the shape of
    the command supplied to :meth:`project`.
    """

    lower_bounds: npt.ArrayLike
    upper_bounds: npt.ArrayLike
    fill_rates: npt.ArrayLike
    vent_rates: npt.ArrayLike
    total_pressure_cap: float | None = None

    def __post_init__(self) -> None:
        lower, upper, fill, vent = np.broadcast_arrays(
            np.asarray(self.lower_bounds, dtype=float),
            np.asarray(self.upper_bounds, dtype=float),
            np.asarray(self.fill_rates, dtype=float),
            np.asarray(self.vent_rates, dtype=float),
        )
        if not all(np.all(np.isfinite(array)) for array in (lower, upper, fill, vent)):
            raise ValueError("pressure bounds and slew rates must be finite")
        if np.any(lower > upper):
            raise ValueError("every lower bound must be at most its upper bound")
        if np.any(fill < 0.0) or np.any(vent < 0.0):
            raise ValueError("fill_rates and vent_rates must be nonnegative")

        self.lower_bounds = np.array(lower, copy=True)
        self.upper_bounds = np.array(upper, copy=True)
        self.fill_rates = np.array(fill, copy=True)
        self.vent_rates = np.array(vent, copy=True)

        if self.total_pressure_cap is not None:
            cap = float(self.total_pressure_cap)
            if not np.isfinite(cap):
                raise ValueError("total_pressure_cap must be finite")
            if cap < 0.0:
                raise ValueError("total_pressure_cap must be nonnegative")
            if lower.ndim > 0 and cap < float(np.sum(lower)):
                raise ValueError("total_pressure_cap is below the sum of lower bounds")
            self.total_pressure_cap = cap

    def _configuration_for_shape(
        self, shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        arrays: list[np.ndarray] = []
        for name in ("lower_bounds", "upper_bounds", "fill_rates", "vent_rates"):
            value = np.asarray(getattr(self, name), dtype=float)
            try:
                broadcast = np.broadcast_to(value, shape)
            except ValueError as error:
                raise ValueError(
                    f"{name} with shape {value.shape} cannot be broadcast to command shape {shape}"
                ) from error
            arrays.append(np.array(broadcast, copy=True))
        return arrays[0], arrays[1], arrays[2], arrays[3]

    def project(
        self,
        desired: npt.ArrayLike,
        previous: npt.ArrayLike,
        dt: float,
    ) -> ProjectionResult:
        """Project ``desired`` and return the feasible command and diagnostics.

        ``delta`` is ``applied - previous`` (the physical command step), while
        ``correction`` is ``applied - desired`` (the projection intervention).
        """

        desired_array = np.asarray(desired, dtype=float)
        previous_array = np.asarray(previous, dtype=float)
        if desired_array.shape != previous_array.shape:
            raise ValueError("desired and previous commands must have the same shape")
        if desired_array.size == 0:
            raise ValueError("pressure commands must contain at least one channel")
        if not np.all(np.isfinite(desired_array)):
            raise ValueError("desired command must contain only finite values")
        if not np.all(np.isfinite(previous_array)):
            raise ValueError("previous command must contain only finite values")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")

        lower, upper, fill, vent = self._configuration_for_shape(desired_array.shape)
        if np.any(previous_array < lower) or np.any(previous_array > upper):
            raise ValueError("previous command must satisfy the static pressure bounds")

        slew_lower = previous_array - vent * dt
        slew_upper = previous_array + fill * dt
        effective_lower = np.maximum(lower, slew_lower)
        effective_upper = np.minimum(upper, slew_upper)
        if np.any(effective_lower > effective_upper):
            raise ValueError("static and slew constraints have no feasible intersection")

        unconstrained_sum_solution = np.clip(
            desired_array, effective_lower, effective_upper
        )
        total_pressure_active = False
        applied = unconstrained_sum_solution
        if self.total_pressure_cap is not None:
            cap = self.total_pressure_cap
            minimum_total = float(np.sum(effective_lower))
            if minimum_total > cap + 1e-12:
                raise ValueError(
                    "total_pressure_cap is infeasible at this step under the vent slew limit"
                )
            if float(np.sum(unconstrained_sum_solution)) > cap + 1e-12:
                total_pressure_active = True
                applied = _project_box_with_sum_cap(
                    desired_array, effective_lower, effective_upper, cap
                )

        correction = applied - desired_array
        tolerance = 1e-10
        projected = np.abs(correction) > tolerance
        activity = ProjectionActivity(
            lower_bound=desired_array < lower - tolerance,
            upper_bound=desired_array > upper + tolerance,
            fill_slew=desired_array > slew_upper + tolerance,
            vent_slew=desired_array < slew_lower - tolerance,
            total_pressure=total_pressure_active,
            projected=projected,
        )
        return ProjectionResult(
            applied=np.array(applied, copy=True),
            delta=np.array(applied - previous_array, copy=True),
            correction=np.array(correction, copy=True),
            activity=activity,
        )


def _project_box_with_sum_cap(
    desired: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    cap: float,
) -> np.ndarray:
    """Project onto ``lower <= x <= upper`` and ``sum(x) <= cap``."""

    low_multiplier = 0.0
    high_multiplier = max(0.0, float(np.max(desired - lower)))
    # Keep the feasible (high) side of the bracket so floating-point error does
    # not return a command just above the total-pressure cap.
    for _ in range(100):
        multiplier = 0.5 * (low_multiplier + high_multiplier)
        candidate = np.clip(desired - multiplier, lower, upper)
        if float(np.sum(candidate)) > cap:
            low_multiplier = multiplier
        else:
            high_multiplier = multiplier
    return np.clip(desired - high_multiplier, lower, upper)


__all__ = ["PressureProjector", "ProjectionActivity", "ProjectionResult"]
