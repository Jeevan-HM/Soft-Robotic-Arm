"""Episode-level domain randomization for simulation training.

Nominal evaluation should remain deterministic, so this module is deliberately
opt-in.  :class:`RandomizedTrackingEnvironment` rebuilds the upstream
``soft_robotic_arm`` simulator on every reset, then delegates the task wiring
to :func:`course_project.experiment.build_tracking_environment`.

The upstream package is imported only while an episode is being built.  This
keeps configuration, sampling, and unit tests usable without importing MuJoCo.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Self

import numpy as np

from course_project.experiment import (
    SimulationExperimentConfig,
    build_tracking_environment,
)
from course_project.plants import ActionMode

Range = tuple[float, float]
EnvironmentBuilder = Callable[..., Any]
SimulatorBuilder = Callable[[SimulationExperimentConfig, "DomainParameters"], Any]

_ACTION_MODES = frozenset(
    {"calibrated_three", "segments_four", "pouches_twenty"}
)


def _validate_range(
    name: str,
    value: Range,
    *,
    strictly_positive: bool = False,
) -> Range:
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    lower, upper = (float(value[0]), float(value[1]))
    minimum = 0.0 if strictly_positive else -np.inf
    if (
        not np.isfinite(lower)
        or not np.isfinite(upper)
        or lower > upper
        or lower <= minimum
    ):
        qualifier = "positive finite" if strictly_positive else "finite"
        raise ValueError(
            f"{name} must be an ordered pair of {qualifier} values"
        )
    return lower, upper


@dataclass(frozen=True, slots=True)
class DomainRandomizationConfig:
    """Modest multiplicative ranges around the measured simulator.

    ``reservoir_pressure_psi`` is the sealed Segment-1 precharge used only by
    ``calibrated_three``.  The other modes have four fully commanded segments,
    so their sampled :class:`DomainParameters` report ``None`` for that field.
    """

    seed: int = 0
    payload_scale: Range = (0.90, 1.10)
    stiffness_scale: Range = (0.90, 1.10)
    pneumatic_response_scale: Range = (0.85, 1.15)
    sensor_noise_psi: Range = (0.001, 0.004)
    reservoir_pressure_psi: Range = (1.80, 2.20)

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", int(self.seed))
        for name in (
            "payload_scale",
            "stiffness_scale",
            "pneumatic_response_scale",
            "reservoir_pressure_psi",
        ):
            object.__setattr__(
                self,
                name,
                _validate_range(
                    name,
                    getattr(self, name),
                    strictly_positive=True,
                ),
            )
        noise = _validate_range("sensor_noise_psi", self.sensor_noise_psi)
        if noise[0] < 0.0:
            raise ValueError("sensor_noise_psi cannot be negative")
        object.__setattr__(self, "sensor_noise_psi", noise)


@dataclass(frozen=True, slots=True)
class DomainParameters:
    """One fully resolved, reproducible randomized simulation domain."""

    action_mode: ActionMode
    simulator_seed: int
    payload_scale: float
    stiffness_scale: float
    pneumatic_response_scale: float
    sensor_noise_psi: float
    reservoir_pressure_psi: float | None

    def as_dict(self) -> dict[str, str | int | float | None]:
        """Return a JSON-friendly copy suitable for episode metadata."""

        return dict(asdict(self))


def sample_domain_parameters(
    config: DomainRandomizationConfig,
    action_mode: ActionMode,
    rng: np.random.Generator,
) -> DomainParameters:
    """Draw one domain from ``rng`` in a stable, documented order."""

    if action_mode not in _ACTION_MODES:
        choices = ", ".join(sorted(_ACTION_MODES))
        raise ValueError(
            f"unknown action mode {action_mode!r}; expected one of {choices}"
        )

    def uniform(bounds: Range) -> float:
        return float(rng.uniform(bounds[0], bounds[1]))

    # Always draw the common parameters in the same order.  This makes the
    # common mechanics identical across action-mode comparisons for a seed.
    payload_scale = uniform(config.payload_scale)
    stiffness_scale = uniform(config.stiffness_scale)
    pneumatic_scale = uniform(config.pneumatic_response_scale)
    sensor_noise = uniform(config.sensor_noise_psi)
    reservoir_pressure = (
        uniform(config.reservoir_pressure_psi)
        if action_mode == "calibrated_three"
        else None
    )
    simulator_seed = int(rng.integers(0, np.iinfo(np.int32).max))
    return DomainParameters(
        action_mode=action_mode,
        simulator_seed=simulator_seed,
        payload_scale=payload_scale,
        stiffness_scale=stiffness_scale,
        pneumatic_response_scale=pneumatic_scale,
        sensor_noise_psi=sensor_noise,
        reservoir_pressure_psi=reservoir_pressure,
    )


def _build_randomized_simulator(
    experiment: SimulationExperimentConfig,
    parameters: DomainParameters,
) -> Any:
    """Construct one randomized upstream simulator.

    The calibrated factory does not accept a replacement mechanical config,
    so the construction below mirrors its public implementation using the
    package's public ``RobotCalibration``, ``SoftArmSim``, and ``ArmConfig``
    APIs.  This lets mass and stiffness vary without mutating shared state.
    """

    from soft_robotic_arm import RobotCalibration, SoftArmSim

    calibration = RobotCalibration.load()
    arm = calibration.make_arm_config()
    arm.tip_mass *= parameters.payload_scale
    arm.base_stiffness *= parameters.stiffness_scale
    arm.axial_stiffness *= parameters.stiffness_scale
    arm.tau_pneumatic *= parameters.pneumatic_response_scale

    if parameters.action_mode == "calibrated_three":
        reservoir_pressure = parameters.reservoir_pressure_psi
        if reservoir_pressure is None:  # Defensive: sampled modes guarantee it.
            raise ValueError(
                "calibrated_three requires a sampled reservoir pressure"
            )
        kwargs = calibration.simulator_kwargs("parallel", reservoir_pressure)
        kwargs["sensor_noise_psi"] = parameters.sensor_noise_psi
        kwargs["actuator_delay_s"] = (
            float(kwargs["actuator_delay_s"])
            * parameters.pneumatic_response_scale
        )
        simulator = SoftArmSim(
            cfg=arm,
            control_hz=experiment.control_hz,
            seed=parameters.simulator_seed,
            topology="parallel",
            reservoir_column=0,
            reservoir_pressure_psi=reservoir_pressure,
            **kwargs,
        )
        simulator.uses_robot_calibration = True
        simulator.set_pre_inflation(reservoir_pressure)
        return simulator

    # Match ``soft_robotic_arm.make_sim`` for the fully actuated layouts while
    # replacing only the explicitly randomized properties.
    measured = calibration.simulator_kwargs("parallel", 0.0)
    return SoftArmSim(
        cfg=arm,
        control_hz=experiment.control_hz,
        seed=parameters.simulator_seed,
        reservoir_column=None,
        strict_segment_commands=True,
        sensor_noise_psi=parameters.sensor_noise_psi,
        curvature_coupling=measured["curvature_coupling"],
        extension_coupling=measured["extension_coupling"],
    )


class RandomizedTrackingEnvironment:
    """Gym-like episode wrapper for randomized recurrent-policy training.

    Calling ``reset(seed=x)`` restarts the domain-sampling stream, which makes
    that reset and every following unseeded reset reproducible.  ``reset``
    returns ``(observation, info)`` so it can be consumed directly by
    :func:`course_project.rl.train.train`.
    """

    def __init__(
        self,
        experiment: SimulationExperimentConfig | None = None,
        randomization: DomainRandomizationConfig | None = None,
        *,
        environment_builder: EnvironmentBuilder | None = None,
        simulator_builder: SimulatorBuilder | None = None,
    ) -> None:
        self.experiment = experiment or SimulationExperimentConfig()
        self.randomization = randomization or DomainRandomizationConfig(
            seed=self.experiment.seed
        )
        self._environment_builder = (
            build_tracking_environment
            if environment_builder is None
            else environment_builder
        )
        self._simulator_builder = (
            _build_randomized_simulator
            if simulator_builder is None
            else simulator_builder
        )
        self._rng = np.random.default_rng(self.randomization.seed)
        self._environment: Any | None = None
        self._last_parameters: DomainParameters | None = None

    @property
    def environment(self) -> Any:
        if self._environment is None:
            raise RuntimeError("call reset() before using the environment")
        return self._environment

    @property
    def last_parameters(self) -> DomainParameters | None:
        return self._last_parameters

    @property
    def action_size(self) -> int:
        return int(self.environment.action_size)

    @property
    def plant(self) -> Any:
        return self.environment.plant

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Close the prior episode, sample a domain, and build a fresh one."""

        if options:
            unknown = ", ".join(sorted(str(key) for key in options))
            raise ValueError(f"reset options are not supported: {unknown}")
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        self.close()
        parameters = sample_domain_parameters(
            self.randomization,
            self.experiment.action_mode,
            self._rng,
        )
        simulator = self._simulator_builder(self.experiment, parameters)
        episode_experiment = replace(
            self.experiment,
            seed=parameters.simulator_seed,
        )
        try:
            environment = self._environment_builder(
                episode_experiment,
                simulator=simulator,
            )
            observation = environment.reset()
        except BaseException:
            close = getattr(simulator, "close", None)
            if close is not None:
                close()
            raise

        self._environment = environment
        self._last_parameters = parameters
        return observation, {
            "domain_randomization": parameters.as_dict(),
        }

    def step(self, action: Any) -> Any:
        return self.environment.step(action)

    def render_frame(self, *args: Any, **kwargs: Any) -> Any:
        return self.environment.plant.render_frame(*args, **kwargs)

    def close(self) -> None:
        if self._environment is not None:
            self._environment.close()
            self._environment = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_randomized_tracking_environment(
    experiment: SimulationExperimentConfig | None = None,
    randomization: DomainRandomizationConfig | None = None,
) -> RandomizedTrackingEnvironment:
    """Build the opt-in training wrapper without touching nominal evaluation."""

    return RandomizedTrackingEnvironment(experiment, randomization)


__all__ = [
    "DomainParameters",
    "DomainRandomizationConfig",
    "RandomizedTrackingEnvironment",
    "build_randomized_tracking_environment",
    "sample_domain_parameters",
]
