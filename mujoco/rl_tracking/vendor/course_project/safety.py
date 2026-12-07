"""Independent, latched safety checks for simulation controllers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass(slots=True)
class SafetyConfig:
    """Limits used by :class:`SafetySupervisor`.

    Angle limits are absolute values in radians. Pressure arrays are broadcast
    to ``fallback_command`` so a scalar limit can cover all channels. The main
    pressure bounds describe measurements; optional command bounds describe
    regulator setpoints with calibrated gain/bias. ``pressure_tolerance``
    allows sensor noise without relaxing the command bounds.
    """

    max_abs_bend: float
    max_abs_out_of_plane: float
    pressure_lower_bounds: npt.ArrayLike
    pressure_upper_bounds: npt.ArrayLike
    fallback_command: npt.ArrayLike
    max_timestamp_gap: float | None = None
    pressure_tolerance: float = 1e-9
    command_pressure_lower_bounds: npt.ArrayLike | None = None
    command_pressure_upper_bounds: npt.ArrayLike | None = None

    def __post_init__(self) -> None:
        self.max_abs_bend = _finite_nonnegative(
            self.max_abs_bend, "max_abs_bend"
        )
        self.max_abs_out_of_plane = _finite_nonnegative(
            self.max_abs_out_of_plane, "max_abs_out_of_plane"
        )
        self.pressure_tolerance = _finite_nonnegative(
            self.pressure_tolerance, "pressure_tolerance"
        )
        if self.max_timestamp_gap is not None:
            self.max_timestamp_gap = float(self.max_timestamp_gap)
            if not np.isfinite(self.max_timestamp_gap) or self.max_timestamp_gap <= 0.0:
                raise ValueError("max_timestamp_gap must be finite and positive")

        fallback = np.asarray(self.fallback_command, dtype=float)
        if fallback.size == 0:
            raise ValueError("fallback_command must contain at least one channel")
        if not np.all(np.isfinite(fallback)):
            raise ValueError("fallback_command must contain only finite values")
        try:
            lower = np.broadcast_to(
                np.asarray(self.pressure_lower_bounds, dtype=float), fallback.shape
            )
            upper = np.broadcast_to(
                np.asarray(self.pressure_upper_bounds, dtype=float), fallback.shape
            )
        except ValueError as error:
            raise ValueError(
                "pressure bounds must be broadcastable to fallback_command"
            ) from error
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("pressure bounds must contain only finite values")
        if np.any(lower > upper):
            raise ValueError("every lower pressure bound must be at most its upper bound")
        if np.any(fallback < lower) or np.any(fallback > upper):
            raise ValueError("fallback_command must satisfy the pressure bounds")

        self.fallback_command = np.array(fallback, copy=True)
        self.pressure_lower_bounds = np.array(lower, copy=True)
        self.pressure_upper_bounds = np.array(upper, copy=True)
        try:
            command_lower = np.broadcast_to(
                lower if self.command_pressure_lower_bounds is None
                else np.asarray(self.command_pressure_lower_bounds, dtype=float),
                fallback.shape,
            )
            command_upper = np.broadcast_to(
                upper if self.command_pressure_upper_bounds is None
                else np.asarray(self.command_pressure_upper_bounds, dtype=float),
                fallback.shape,
            )
        except ValueError as error:
            raise ValueError("command pressure bounds must match fallback_command") from error
        if (
            not np.all(np.isfinite(command_lower))
            or not np.all(np.isfinite(command_upper))
            or np.any(command_lower > command_upper)
        ):
            raise ValueError("invalid command pressure bounds")
        if np.any(fallback < command_lower) or np.any(fallback > command_upper):
            raise ValueError("fallback_command must satisfy the command pressure bounds")
        self.command_pressure_lower_bounds = np.array(command_lower, copy=True)
        self.command_pressure_upper_bounds = np.array(command_upper, copy=True)


@dataclass(frozen=True, slots=True)
class SafetyStatus:
    safe: bool
    latched: bool
    reasons: tuple[str, ...]
    timestamp: float


@dataclass(frozen=True, slots=True)
class SafetyResult:
    requested_command: np.ndarray
    applied_command: np.ndarray
    status: SafetyStatus

    @property
    def used_fallback(self) -> bool:
        return self.status.latched


@dataclass(slots=True)
class SafetySupervisor:
    """Validate simulated state/commands and latch a known fallback on fault."""

    config: SafetyConfig
    _latched: bool = field(default=False, init=False, repr=False)
    _reasons: tuple[str, ...] = field(default=(), init=False, repr=False)
    _last_timestamp: float | None = field(default=None, init=False, repr=False)

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def fault_reasons(self) -> tuple[str, ...]:
        return self._reasons

    @property
    def fallback_command(self) -> np.ndarray:
        return np.array(self.config.fallback_command, copy=True)

    def reset(self) -> None:
        """Clear a latched fault and timestamp history for a fresh episode."""

        self._latched = False
        self._reasons = ()
        self._last_timestamp = None

    def check(
        self,
        *,
        timestamp: float,
        bend: float,
        out_of_plane: float,
        pressures: npt.ArrayLike,
        command: npt.ArrayLike | None = None,
        allow_same_timestamp: bool = False,
    ) -> SafetyStatus:
        """Check state/command, optionally rechecking an already sampled state.

        ``allow_same_timestamp`` permits the pre-action check to inspect the
        same sample already checked after the previous action. It never permits
        a backwards timestamp or disables gap detection for a new sample.
        """

        timestamp_value = float(timestamp)
        if self._latched:
            return SafetyStatus(False, True, self._reasons, timestamp_value)

        reasons: list[str] = []
        if not np.isfinite(timestamp_value):
            reasons.append("timestamp_nonfinite")
        elif timestamp_value < 0.0:
            reasons.append("timestamp_negative")
        elif self._last_timestamp is not None:
            elapsed = timestamp_value - self._last_timestamp
            if elapsed < 0.0 or (elapsed == 0.0 and not allow_same_timestamp):
                reasons.append("timestamp_not_increasing")
            elif (
                self.config.max_timestamp_gap is not None
                and elapsed > self.config.max_timestamp_gap
            ):
                reasons.append("timestamp_gap")

        bend_value = float(bend)
        if not np.isfinite(bend_value):
            reasons.append("bend_nonfinite")
        elif abs(bend_value) > self.config.max_abs_bend:
            reasons.append("bend_limit")

        out_of_plane_value = float(out_of_plane)
        if not np.isfinite(out_of_plane_value):
            reasons.append("out_of_plane_nonfinite")
        elif abs(out_of_plane_value) > self.config.max_abs_out_of_plane:
            reasons.append("out_of_plane_limit")

        reasons.extend(self._pressure_reasons(pressures, "measured"))
        if command is not None:
            reasons.extend(self._pressure_reasons(command, "command"))

        if reasons:
            self._latched = True
            self._reasons = tuple(dict.fromkeys(reasons))
        else:
            self._last_timestamp = timestamp_value

        return SafetyStatus(
            safe=not self._latched,
            latched=self._latched,
            reasons=self._reasons,
            timestamp=timestamp_value,
        )

    def apply(
        self,
        command: npt.ArrayLike,
        *,
        timestamp: float,
        bend: float,
        out_of_plane: float,
        pressures: npt.ArrayLike,
        allow_same_timestamp: bool = False,
    ) -> SafetyResult:
        """Return ``command`` while safe, otherwise the latched fallback."""

        requested = np.asarray(command, dtype=float)
        status = self.check(
            timestamp=timestamp,
            bend=bend,
            out_of_plane=out_of_plane,
            pressures=pressures,
            command=requested,
            allow_same_timestamp=allow_same_timestamp,
        )
        if status.safe:
            applied = np.array(requested, copy=True)
        else:
            applied = self.fallback_command
        return SafetyResult(
            requested_command=np.array(requested, copy=True),
            applied_command=applied,
            status=status,
        )

    def _pressure_reasons(
        self, pressure_value: npt.ArrayLike, prefix: str
    ) -> list[str]:
        pressures = np.asarray(pressure_value, dtype=float)
        expected_shape = self.config.fallback_command.shape
        if pressures.shape != expected_shape:
            return [f"{prefix}_pressure_shape"]
        if not np.all(np.isfinite(pressures)):
            return [f"{prefix}_pressure_nonfinite"]
        if prefix == "command":
            lower = self.config.command_pressure_lower_bounds
            upper = self.config.command_pressure_upper_bounds
            # Measurement noise tolerance must not enlarge the command envelope.
            tolerance = 1e-9
        else:
            lower = self.config.pressure_lower_bounds
            upper = self.config.pressure_upper_bounds
            tolerance = self.config.pressure_tolerance
        if np.any(pressures < lower - tolerance) or np.any(
            pressures > upper + tolerance
        ):
            return [f"{prefix}_pressure_limit"]
        return []


def _finite_nonnegative(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


__all__ = ["SafetyConfig", "SafetyResult", "SafetyStatus", "SafetySupervisor"]
