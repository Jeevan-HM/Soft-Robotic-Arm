"""Regression checks for calibrated limits and resulting-state safety."""

from types import SimpleNamespace

import numpy as np
import pytest
from course_project.env import AngleTrackingConfig, AngleTrackingEnv, RewardConfig
from course_project.experiment import (
    SimulationExperimentConfig,
    build_tracking_environment,
)
from course_project.plants import SoftArmPlant, SoftArmPlantConfig
from course_project.references import SineReference
from course_project.safety import SafetyConfig, SafetySupervisor
from test_soft_arm_plant import FakeSimulator


def calibrated_fake() -> FakeSimulator:
    simulator = FakeSimulator("calibrated_three")
    simulator.actuator_columns = np.array([1, 2, 3])
    simulator.actuator_pressure_gain = np.array([1.0, 1.11956, 1.0967, 1.16407])
    simulator.actuator_pressure_bias = np.array([0.0, 0.44967, 0.15251, 0.29976])
    return simulator


def test_calibrated_commands_invert_live_regulator_parameters():
    simulator = calibrated_fake()
    env = build_tracking_environment(
        SimulationExperimentConfig(settle_time_s=0.0), simulator=simulator
    )
    lower, upper = env.plant.pressure_bounds
    physical_upper = (
        simulator.actuator_pressure_gain[1:] * upper
        + simulator.actuator_pressure_bias[1:]
    )
    np.testing.assert_allclose(physical_upper, 9.0)
    assert np.all(upper < 9.0)
    np.testing.assert_array_equal(env.plant.measured_pressure_bounds[1], 9.0)

    # A safe 8.8 psi chamber measurement can exceed a regulator setpoint limit.
    status = env.safety.check(
        timestamp=0.0,
        bend=0.0,
        out_of_plane=0.0,
        pressures=np.full(3, 8.8),
        command=upper,
    )
    assert status.safe
    env.safety.reset()
    status = env.safety.check(
        timestamp=0.0,
        bend=0.0,
        out_of_plane=0.0,
        pressures=np.full(3, 8.8),
        command=upper + 0.01,
    )
    assert "command_pressure_limit" in status.reasons
    # Measurement-noise tolerance must never enlarge the command envelope.
    assert env.safety.config.pressure_tolerance == 0.05
    np.testing.assert_array_equal(lower, 0.0)


def test_nominal_mujoco_chambers_remain_below_physical_ceiling_at_max_command():
    with SoftArmPlant(
        SoftArmPlantConfig(
            settle_time_s=0.0, simulator_overrides={"sensor_noise_psi": 0.0}
        )
    ) as plant:
        plant.reset()
        upper = plant.pressure_bounds[1]
        for _ in range(800):
            observation = plant.step(upper)
            assert np.max(observation.actuator_pressures) <= 9.0 + 1e-12
        assert np.min(observation.actuator_pressures) > 8.99
        assert observation.time == pytest.approx(8.0)


def test_explicit_same_sample_recheck_preserves_clock_fault_detection():
    supervisor = SafetySupervisor(
        SafetyConfig(
            max_abs_bend=1.0,
            max_abs_out_of_plane=1.0,
            pressure_lower_bounds=0.0,
            pressure_upper_bounds=9.0,
            fallback_command=np.ones(3),
            max_timestamp_gap=0.02,
        )
    )
    state = {"bend": 0.0, "out_of_plane": 0.0, "pressures": np.ones(3)}
    assert supervisor.check(timestamp=0.01, **state).safe
    assert supervisor.check(timestamp=0.01, allow_same_timestamp=True, **state).safe
    assert supervisor.check(timestamp=0.02, **state).safe
    status = supervisor.check(timestamp=0.019, allow_same_timestamp=True, **state)
    assert "timestamp_not_increasing" in status.reasons


def test_environment_rechecks_do_not_latch_a_timestamp_fault():
    env = build_tracking_environment(
        SimulationExperimentConfig(settle_time_s=0.0),
        simulator=FakeSimulator("calibrated_three"),
    )
    env.reset()
    for _ in range(5):
        result = env.step(env.plant.neutral_action)
        assert not result.info["faulted"]
        assert result.info["post_step_safety"].safe
    assert env.fault_count == 0


class FaultOnStepSimulator(FakeSimulator):
    def __init__(self, fault: str):
        super().__init__("segments_four")
        self.fault = fault

    def _observation(self):
        raw = super()._observation()
        if self.time > 0.0:
            if self.fault == "bend":
                raw["tip_quat"] = np.array([np.cos(0.25), np.sin(0.25), 0.0, 0.0])
            else:
                raw["segment_pressures"][1] = 9.2
        return raw


@pytest.mark.parametrize(
    "fault,reason", [("bend", "bend_limit"), ("pressure", "measured_pressure_limit")]
)
def test_fault_entered_on_final_tick_is_counted_and_penalized_immediately(
    fault, reason
):
    plant = SoftArmPlant(
        SoftArmPlantConfig(action_mode="segments_four", settle_time_s=0.0),
        simulator=FaultOnStepSimulator(fault),
    )
    safety = SafetySupervisor(
        SafetyConfig(
            max_abs_bend=0.2,
            max_abs_out_of_plane=0.2,
            pressure_lower_bounds=0.0,
            pressure_upper_bounds=9.0,
            fallback_command=plant.neutral_action,
            max_timestamp_gap=0.02,
        )
    )
    env = AngleTrackingEnv(
        plant,
        SineReference(0.0, 0.0),
        safety=safety,
        config=AngleTrackingConfig(
            max_duration_s=0.01,
            reward=RewardConfig(
                angle_error=0.0,
                out_of_plane=0.0,
                pressure_rate=0.0,
                projection=0.0,
                fault=17.0,
            ),
        ),
    )
    env.reset()
    result = env.step(plant.neutral_action)
    assert result.terminated and result.truncated
    assert result.info["faulted"]
    assert result.info["fault_count"] == 1
    assert reason in result.info["post_step_safety"].reasons
    assert result.reward == -17.0
    # A latched fallback on the following tick must not count a second fault.
    following = env.step(plant.neutral_action)
    assert following.info["fault_count"] == 1


def test_rejects_rounded_physics_timestep_even_when_nominal_control_dt_matches():
    simulator = FakeSimulator("calibrated_three", control_hz=300.0)
    simulator.control_dt = 1.0 / 300.0
    simulator.n_sub_steps = 3
    simulator.model = SimpleNamespace(opt=SimpleNamespace(timestep=0.001))
    with pytest.raises(ValueError, match="exactly supported control_hz"):
        SoftArmPlant(SoftArmPlantConfig(control_hz=300.0), simulator=simulator)


def test_rejects_supplied_simulator_control_rate_mismatch():
    with pytest.raises(ValueError, match="simulator timestep"):
        SoftArmPlant(
            SoftArmPlantConfig(control_hz=100.0),
            simulator=FakeSimulator("calibrated_three", control_hz=50.0),
        )
