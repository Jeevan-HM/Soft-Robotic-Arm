from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from course_project.experiment import SimulationExperimentConfig
from course_project.randomization import (
    DomainParameters,
    DomainRandomizationConfig,
    RandomizedTrackingEnvironment,
    _build_randomized_simulator,
    sample_domain_parameters,
)


@pytest.mark.parametrize(
    "mode",
    ["calibrated_three", "segments_four", "pouches_twenty"],
)
def test_domain_sampling_is_deterministic_and_mode_aware(mode) -> None:
    config = DomainRandomizationConfig()
    first = sample_domain_parameters(config, mode, np.random.default_rng(81))
    second = sample_domain_parameters(config, mode, np.random.default_rng(81))

    assert first == second
    assert first.action_mode == mode
    assert config.payload_scale[0] <= first.payload_scale <= config.payload_scale[1]
    assert (
        config.stiffness_scale[0]
        <= first.stiffness_scale
        <= config.stiffness_scale[1]
    )
    assert (
        config.pneumatic_response_scale[0]
        <= first.pneumatic_response_scale
        <= config.pneumatic_response_scale[1]
    )
    assert (
        config.sensor_noise_psi[0]
        <= first.sensor_noise_psi
        <= config.sensor_noise_psi[1]
    )
    if mode == "calibrated_three":
        assert first.reservoir_pressure_psi is not None
        assert (
            config.reservoir_pressure_psi[0]
            <= first.reservoir_pressure_psi
            <= config.reservoir_pressure_psi[1]
        )
    else:
        assert first.reservoir_pressure_psi is None


def test_common_samples_match_across_action_layouts() -> None:
    config = DomainRandomizationConfig()
    calibrated = sample_domain_parameters(
        config, "calibrated_three", np.random.default_rng(19)
    )
    pouches = sample_domain_parameters(
        config, "pouches_twenty", np.random.default_rng(19)
    )

    assert calibrated.payload_scale == pouches.payload_scale
    assert calibrated.stiffness_scale == pouches.stiffness_scale
    assert calibrated.pneumatic_response_scale == pouches.pneumatic_response_scale
    assert calibrated.sensor_noise_psi == pouches.sensor_noise_psi


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("payload_scale", (0.0, 1.0)),
        ("stiffness_scale", (1.1, 0.9)),
        ("pneumatic_response_scale", (1.0, np.inf)),
        ("sensor_noise_psi", (-0.1, 0.1)),
        ("reservoir_pressure_psi", (0.0, 2.0)),
    ],
)
def test_randomization_config_rejects_invalid_ranges(field, value) -> None:
    with pytest.raises(ValueError):
        DomainRandomizationConfig(**{field: value})


class FakeSimulator:
    def __init__(self, parameters: DomainParameters) -> None:
        self.parameters = parameters
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeEnvironment:
    def __init__(self, experiment, simulator: FakeSimulator) -> None:
        self.experiment = experiment
        self.simulator = simulator
        self.action_size = {
            "calibrated_three": 3,
            "segments_four": 4,
            "pouches_twenty": 20,
        }[experiment.action_mode]
        self.plant = SimpleNamespace(render_frame=lambda: "frame")
        self.reset_count = 0
        self.steps: list[Any] = []

    def reset(self) -> str:
        self.reset_count += 1
        return f"observation-{self.reset_count}"

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.steps.append(action)
        return "next", 1.0, False, False, {"delegated": True}

    def close(self) -> None:
        self.simulator.close()


def test_wrapper_rebuilds_closes_and_delegates_with_gym_reset() -> None:
    simulators: list[FakeSimulator] = []
    environments: list[FakeEnvironment] = []

    def simulator_builder(experiment, parameters):
        simulator = FakeSimulator(parameters)
        simulators.append(simulator)
        return simulator

    def environment_builder(experiment, *, simulator):
        environment = FakeEnvironment(experiment, simulator)
        environments.append(environment)
        return environment

    wrapper = RandomizedTrackingEnvironment(
        SimulationExperimentConfig(
            action_mode="segments_four",
            settle_time_s=0.0,
        ),
        environment_builder=environment_builder,
        simulator_builder=simulator_builder,
    )

    observation, first_info = wrapper.reset(seed=42)
    assert observation == "observation-1"
    assert first_info["domain_randomization"]["action_mode"] == "segments_four"
    assert first_info["domain_randomization"]["reservoir_pressure_psi"] is None
    assert wrapper.last_parameters is not None
    assert wrapper.action_size == 4
    assert wrapper.render_frame() == "frame"
    assert wrapper.step([1.0] * 4)[-1] == {"delegated": True}

    _, repeated_info = wrapper.reset(seed=42)
    assert simulators[0].closed
    assert first_info == repeated_info
    assert environments[0].steps == [[1.0] * 4]

    _, following_info = wrapper.reset()
    assert simulators[1].closed
    assert following_info != repeated_info

    wrapper.close()
    assert simulators[2].closed
    wrapper.close()  # Idempotent.


def test_wrapper_closes_simulator_when_environment_build_fails() -> None:
    simulator: FakeSimulator | None = None

    def simulator_builder(experiment, parameters):
        nonlocal simulator
        simulator = FakeSimulator(parameters)
        return simulator

    def broken_builder(experiment, *, simulator):
        raise RuntimeError("broken")

    wrapper = RandomizedTrackingEnvironment(
        environment_builder=broken_builder,
        simulator_builder=simulator_builder,
    )
    with pytest.raises(RuntimeError, match="broken"):
        wrapper.reset(seed=2)
    assert simulator is not None and simulator.closed


@pytest.mark.parametrize(
    "mode",
    ["calibrated_three", "segments_four", "pouches_twenty"],
)
def test_upstream_simulator_is_rebuilt_with_sampled_domain(mode) -> None:
    from soft_robotic_arm import RobotCalibration

    nominal = RobotCalibration.load().make_arm_config()
    reservoir = 2.1 if mode == "calibrated_three" else None
    parameters = DomainParameters(
        action_mode=mode,
        simulator_seed=12,
        payload_scale=1.05,
        stiffness_scale=0.95,
        pneumatic_response_scale=1.1,
        sensor_noise_psi=0.003,
        reservoir_pressure_psi=reservoir,
    )
    experiment = SimulationExperimentConfig(
        action_mode=mode,
        settle_time_s=0.0,
    )
    simulator = _build_randomized_simulator(experiment, parameters)
    try:
        assert simulator.cfg.tip_mass == pytest.approx(nominal.tip_mass * 1.05)
        assert simulator.cfg.base_stiffness == pytest.approx(
            nominal.base_stiffness * 0.95
        )
        assert simulator.cfg.axial_stiffness == pytest.approx(
            nominal.axial_stiffness * 0.95
        )
        assert simulator.cfg.tau_pneumatic == pytest.approx(
            nominal.tau_pneumatic * 1.1
        )
        assert simulator.sensor_noise == pytest.approx(0.003)
        if mode == "calibrated_three":
            assert simulator.reservoir_column == 0
            assert simulator.actuator_delay_s == pytest.approx(0.55)
        else:
            assert simulator.reservoir_column is None
            assert simulator.strict_segment_commands
    finally:
        simulator.close()
