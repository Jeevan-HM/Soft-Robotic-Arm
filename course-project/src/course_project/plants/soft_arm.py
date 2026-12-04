"""A small, mode-independent interface to :mod:`soft_robotic_arm`.

The simulator exposes two related plants.  The calibrated plant has a sealed
S1 reservoir and accepts three segment commands, while the coursework plant
can accept four segment commands or twenty independent pouch commands.  This
module keeps that difference at the plant boundary so controllers and
evaluation code can use one observation type.

All actions passed through this interface are **absolute pressures in psi**.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

ActionMode: TypeAlias = Literal[
    "calibrated_three", "segments_four", "pouches_twenty"
]

_ACTION_SIZES: dict[str, int] = {
    "calibrated_three": 3,
    "segments_four": 4,
    "pouches_twenty": 20,
}


def _normalise_mode(mode: str) -> ActionMode:
    value = str(mode).strip().lower()
    aliases = {
        "calibrated": "calibrated_three",
        "three": "calibrated_three",
        "3": "calibrated_three",
        "segments": "segments_four",
        "four": "segments_four",
        "4": "segments_four",
        "pouches": "pouches_twenty",
        "twenty": "pouches_twenty",
        "20": "pouches_twenty",
    }
    value = aliases.get(value, value)
    if value not in _ACTION_SIZES:
        choices = ", ".join(_ACTION_SIZES)
        raise ValueError(f"unknown action mode {mode!r}; expected one of {choices}")
    return value  # type: ignore[return-value]


def action_size(mode: ActionMode | str) -> int:
    """Return the flat controller action size for ``mode``."""

    return _ACTION_SIZES[_normalise_mode(mode)]


def default_neutral_action(
    mode: ActionMode | str, pressure_psi: float | None = None
) -> NDArray[np.float64]:
    """Return the nominal absolute-pressure command for an action mode.

    The calibrated plant's sealed 2 psi S1 reservoir is balanced by the fitted
    ``[S2, S3, S4] = [4.5, 1.8, 4.5]`` operating point.  The fully actuated
    teaching plants use a symmetric 4.5 psi midpoint, leaving equal authority
    to fill or vent.  Passing ``pressure_psi`` explicitly retains the useful
    uniform-pressure override.
    """

    resolved_mode = _normalise_mode(mode)
    if pressure_psi is None:
        if resolved_mode == "calibrated_three":
            return np.array([4.5, 1.8, 4.5], dtype=float)
        return np.full(action_size(resolved_mode), 4.5, dtype=float)
    pressure = float(pressure_psi)
    if not np.isfinite(pressure) or pressure < 0.0:
        raise ValueError("neutral pressure must be finite and nonnegative")
    return np.full(action_size(resolved_mode), pressure, dtype=float)


@dataclass(frozen=True, slots=True)
class ArmObservation:
    """Common plant observation, independent of the command layout.

    Quaternion samples use MuJoCo's ``[w, x, y, z]`` convention.  ``time`` is
    zeroed after the neutral settling/calibration phase, so the first returned
    sample of an episode is at ``t=0``.
    """

    time: float
    tip_position: NDArray[np.float64]
    tip_quaternion: NDArray[np.float64]
    tip_velocity: NDArray[np.float64]
    pouch_pressures: NDArray[np.float64]
    segment_pressures: NDArray[np.float64]
    reservoir_pressures: NDArray[np.float64] | None = None
    actuator_pressures: NDArray[np.float64] | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def tip_pos(self) -> NDArray[np.float64]:
        """Compatibility alias matching the upstream observation key."""

        return self.tip_position

    @property
    def tip_quat(self) -> NDArray[np.float64]:
        """Compatibility alias matching the upstream observation key."""

        return self.tip_quaternion

    @property
    def tip_vel(self) -> NDArray[np.float64]:
        """Compatibility alias matching the upstream observation key."""

        return self.tip_velocity

    @property
    def measured_pressures(self) -> NDArray[np.float64]:
        """All twenty measured pouch pressures, arranged ``(S, P)``."""

        return self.pouch_pressures

    @property
    def tip_pose(self) -> NDArray[np.float64]:
        """Position followed by the ``wxyz`` orientation quaternion."""

        return np.concatenate((self.tip_position, self.tip_quaternion))

    def __getitem__(self, key: str) -> Any:
        """Offer the familiar dictionary keys without giving up typed fields."""

        aliases = {
            "tip_pos": "tip_position",
            "tip_quat": "tip_quaternion",
            "tip_vel": "tip_velocity",
        }
        name = aliases.get(key, key)
        if hasattr(self, name):
            return getattr(self, name)
        return self.raw[key]


@dataclass(slots=True)
class SoftArmPlantConfig:
    """Configuration for :class:`SoftArmPlant`."""

    action_mode: ActionMode = "calibrated_three"
    control_hz: float = 100.0
    seed: int | None = 0
    neutral_pressure_psi: float | None = None
    neutral_action: ArrayLike | None = None
    settle_time_s: float = 1.0
    reservoir_pressure_psi: float = 2.0
    topology: Literal["parallel", "coupled"] = "parallel"
    min_pressure_psi: float = 0.0
    max_pressure_psi: float = 9.0
    simulator_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.action_mode = _normalise_mode(self.action_mode)
        self.control_hz = float(self.control_hz)
        self.settle_time_s = float(self.settle_time_s)
        self.min_pressure_psi = float(self.min_pressure_psi)
        self.max_pressure_psi = float(self.max_pressure_psi)
        if not np.isfinite(self.control_hz) or self.control_hz <= 0.0:
            raise ValueError("control_hz must be positive and finite")
        if not np.isfinite(self.settle_time_s) or self.settle_time_s < 0.0:
            raise ValueError("settle_time_s must be finite and nonnegative")
        if (
            not np.isfinite(self.min_pressure_psi)
            or not np.isfinite(self.max_pressure_psi)
            or self.min_pressure_psi > self.max_pressure_psi
        ):
            raise ValueError("invalid pressure limits")
        if self.neutral_pressure_psi is not None:
            self.neutral_pressure_psi = float(self.neutral_pressure_psi)
            if (
                not np.isfinite(self.neutral_pressure_psi)
                or self.neutral_pressure_psi < 0.0
            ):
                raise ValueError(
                    "neutral_pressure_psi must be finite and nonnegative"
                )


class SoftArmPlant:
    """Uniform adapter around the calibrated and coursework simulators."""

    def __init__(
        self,
        config: SoftArmPlantConfig | None = None,
        *,
        simulator: Any | None = None,
        simulator_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or SoftArmPlantConfig()
        self.mode: ActionMode = _normalise_mode(self.config.action_mode)
        self.dt = 1.0 / self.config.control_hz
        self._simulator_factory = simulator_factory
        self.sim = simulator if simulator is not None else self._make_simulator()
        self._validate_simulator_timestep()
        self.neutral_action = self._validate_action(
            default_neutral_action(self.mode, self.config.neutral_pressure_psi)
            if self.config.neutral_action is None
            else self.config.neutral_action,
            clip=False,
        )
        self._time_origin = 0.0
        self.home_observation: ArmObservation | None = None
        self.last_observation: ArmObservation | None = None
        self.last_action = self.neutral_action.copy()

    @property
    def action_size(self) -> int:
        return action_size(self.mode)

    @property
    def action_shape(self) -> tuple[int, ...]:
        """The controller-facing action shape (always flat)."""

        return (self.action_size,)

    @property
    def pressure_bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Command limits, accounting for calibrated regulator gain and bias.

        A 9 psi setpoint is not a 9 psi chamber pressure in the calibrated
        plant. Invert its live regulator parameters before projecting actions
        so the commanded steady-state chamber pressure stays inside the
        configured physical limit. Sensor noise remains independently checked.
        """

        lower, upper = self.measured_pressure_bounds
        if self.mode == "calibrated_three":
            gain = self._active_calibration_parameter("actuator_pressure_gain", 1.0)
            bias = self._active_calibration_parameter("actuator_pressure_bias", 0.0)
            if np.any(gain <= 0.0):
                raise ValueError("actuator pressure gain must be positive")
            # The simulator applies bias only above zero and clips at zero.
            upper = np.minimum(upper, np.maximum(0.0, (upper - bias) / gain))
            if np.any(lower > upper):
                raise ValueError("calibrated pressure envelope has no feasible commands")
        return lower, upper

    @property
    def measured_pressure_bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Physical chamber/sensor bounds, distinct from regulator setpoints."""

        return (
            np.full(self.action_size, self.config.min_pressure_psi),
            np.full(self.action_size, self.config.max_pressure_psi),
        )

    def _active_calibration_parameter(self, name: str, default: float) -> NDArray[np.float64]:
        value = np.asarray(getattr(self.sim, name, default), dtype=float)
        if value.shape == (4,):
            columns = np.asarray(getattr(self.sim, "actuator_columns", [1, 2, 3]))
            value = value[columns]
        try:
            value = np.broadcast_to(value, (3,))
        except ValueError as error:
            raise ValueError(f"{name} must describe the three active columns") from error
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must contain only finite values")
        return value.copy()

    def _validate_simulator_timestep(self) -> None:
        """Reject rates that upstream rounding cannot execute exactly."""

        if hasattr(self.sim, "n_sub_steps") and hasattr(self.sim, "model"):
            actual_dt = float(self.sim.n_sub_steps) * float(self.sim.model.opt.timestep)
        elif hasattr(self.sim, "dt"):
            actual_dt = float(self.sim.dt)
        elif hasattr(self.sim, "control_dt"):
            actual_dt = float(self.sim.control_dt)
        else:
            return
        if not np.isfinite(actual_dt) or not np.isclose(
            actual_dt, self.dt, rtol=1e-10, atol=1e-12
        ):
            raise ValueError(
                f"simulator timestep {actual_dt:g} s does not match the requested "
                f"control timestep {self.dt:g} s; choose an exactly supported control_hz"
            )

    def _make_simulator(self) -> Any:
        if self._simulator_factory is not None:
            return self._simulator_factory(
                mode=self.mode,
                control_hz=self.config.control_hz,
                seed=self.config.seed,
            )

        from soft_robotic_arm import make_calibrated_sim, make_sim

        overrides = dict(self.config.simulator_overrides)
        if self.mode == "calibrated_three":
            return make_calibrated_sim(
                reservoir_pressure_psi=self.config.reservoir_pressure_psi,
                control_hz=self.config.control_hz,
                topology=self.config.topology,
                seed=self.config.seed,
                **overrides,
            )
        return make_sim(
            control_hz=self.config.control_hz,
            seed=self.config.seed,
            **overrides,
        )

    def _validate_action(
        self, action: ArrayLike, *, clip: bool = False
    ) -> NDArray[np.float64]:
        command = np.asarray(action, dtype=float)
        if self.mode == "pouches_twenty" and command.shape == (4, 5):
            command = command.reshape(-1)
        if command.shape != self.action_shape:
            raise ValueError(
                f"{self.mode} action must have shape {self.action_shape}; "
                f"got {command.shape}"
            )
        if not np.all(np.isfinite(command)):
            raise ValueError("pressure action must contain only finite values")
        lower, upper = self.pressure_bounds
        if clip:
            command = np.clip(command, lower, upper)
        elif np.any(command < lower) or np.any(command > upper):
            raise ValueError(
                "absolute pressure action is outside the configured bounds "
                f"[{self.config.min_pressure_psi}, {self.config.max_pressure_psi}] psi"
            )
        return command.copy()

    def _simulator_action(self, flat_action: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.mode == "pouches_twenty":
            return flat_action.reshape(4, 5)
        return flat_action

    @staticmethod
    def _array(raw: Mapping[str, Any], key: str, shape: tuple[int, ...]) -> NDArray[np.float64]:
        value = np.asarray(raw[key], dtype=float)
        if value.shape != shape:
            raise ValueError(f"simulator observation {key!r} has shape {value.shape}, expected {shape}")
        return value.copy()

    def _convert_observation(self, raw: Mapping[str, Any]) -> ArmObservation:
        pouches = self._array(raw, "pouch_pressures", (4, 5))
        segments = np.asarray(raw.get("segment_pressures", pouches.mean(axis=1)), dtype=float)
        reservoir_raw = raw.get("reservoir_pressures")
        actuator_raw = raw.get("actuator_pressures")
        return ArmObservation(
            time=float(raw["time"]) - self._time_origin,
            tip_position=self._array(raw, "tip_pos", (3,)),
            tip_quaternion=self._array(raw, "tip_quat", (4,)),
            tip_velocity=self._array(raw, "tip_vel", (3,)),
            pouch_pressures=pouches,
            segment_pressures=np.asarray(segments, dtype=float).copy(),
            reservoir_pressures=(
                None if reservoir_raw is None else np.asarray(reservoir_raw, dtype=float).copy()
            ),
            actuator_pressures=(
                None if actuator_raw is None else np.asarray(actuator_raw, dtype=float).copy()
            ),
            raw=dict(raw),
        )

    def reset(
        self,
        *,
        settle_time_s: float | None = None,
        neutral_action: ArrayLike | None = None,
    ) -> ArmObservation:
        """Reset, settle at neutral pressure, and record the zero-angle pose."""

        settle = self.config.settle_time_s if settle_time_s is None else float(settle_time_s)
        if not np.isfinite(settle) or settle < 0.0:
            raise ValueError("settle_time_s must be finite and nonnegative")
        neutral = self.neutral_action if neutral_action is None else self._validate_action(neutral_action)
        raw = self.sim.reset()
        for _ in range(int(np.ceil(settle / self.dt - 1e-12))):
            raw = self.sim.step(self._simulator_action(neutral))
        self._time_origin = float(raw["time"])
        observation = self._convert_observation(raw)
        self.home_observation = observation
        self.last_observation = observation
        self.last_action = neutral.copy()
        return observation

    def step(self, action: ArrayLike) -> ArmObservation:
        """Apply one finite, in-bounds absolute-pressure command."""

        command = self._validate_action(action)
        raw = self.sim.step(self._simulator_action(command))
        observation = self._convert_observation(raw)
        self.last_action = command
        self.last_observation = observation
        return observation

    def observe(self) -> ArmObservation:
        observation = self._convert_observation(self.sim.observe())
        self.last_observation = observation
        return observation

    def render_frame(self, *args: Any, **kwargs: Any) -> Any:
        return self.sim.render_frame(*args, **kwargs)

    def close(self) -> None:
        close = getattr(self.sim, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "ActionMode",
    "ArmObservation",
    "SoftArmPlant",
    "SoftArmPlantConfig",
    "action_size",
    "default_neutral_action",
]
