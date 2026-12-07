import numpy as np
import pytest

from course_project.plants import (
    SoftArmPlant,
    SoftArmPlantConfig,
    default_neutral_action,
)


class FakeSimulator:
    def __init__(self, mode: str, control_hz: float = 100.0):
        self.mode = mode
        self.dt = 1.0 / control_hz
        self.time = 0.0
        self.commands = []

    def _observation(self):
        pouches = np.zeros((4, 5))
        if self.commands:
            command = np.asarray(self.commands[-1])
            if command.shape == (3,):
                pouches[0] = 2.0
                pouches[1:] = command[:, None]
            elif command.shape == (4,):
                pouches[:] = command[:, None]
            else:
                pouches[:] = command
        result = {
            "time": self.time,
            "tip_pos": np.array([0.0, 0.0, 0.268]),
            "tip_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "tip_vel": np.zeros(3),
            "pouch_pressures": pouches,
            "segment_pressures": pouches.mean(axis=1),
        }
        if self.mode == "calibrated_three":
            result["reservoir_pressures"] = pouches[0]
            result["actuator_pressures"] = pouches[1:].mean(axis=1)
        return result

    def reset(self):
        self.time = 0.0
        self.commands.clear()
        return self._observation()

    def step(self, action):
        self.commands.append(np.asarray(action).copy())
        self.time += self.dt
        return self._observation()

    def observe(self):
        return self._observation()


@pytest.mark.parametrize(
    ("mode", "controller_size", "simulator_shape"),
    [
        ("calibrated_three", 3, (3,)),
        ("segments_four", 4, (4,)),
        ("pouches_twenty", 20, (4, 5)),
    ],
)
def test_all_action_modes_settle_and_forward_shape(
    mode, controller_size, simulator_shape
):
    simulator = FakeSimulator(mode)
    plant = SoftArmPlant(
        SoftArmPlantConfig(action_mode=mode, settle_time_s=0.02),
        simulator=simulator,
    )
    initial = plant.reset()
    assert initial.time == pytest.approx(0.0)
    assert len(simulator.commands) == 2
    assert simulator.commands[-1].shape == simulator_shape
    assert plant.action_size == controller_size

    action = np.linspace(1.0, 3.0, controller_size)
    observed = plant.step(action)
    assert observed.time == pytest.approx(0.01)
    assert simulator.commands[-1].shape == simulator_shape
    assert observed.tip_pose.shape == (7,)
    assert observed.measured_pressures.shape == (4, 5)


def test_action_validation_rejects_wrong_shape_and_nonfinite_values():
    plant = SoftArmPlant(
        SoftArmPlantConfig(action_mode="segments_four", settle_time_s=0.0),
        simulator=FakeSimulator("segments_four"),
    )
    plant.reset()
    with pytest.raises(ValueError, match="shape"):
        plant.step(np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        plant.step([2.0, 2.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="outside"):
        plant.step([2.0, 2.0, 10.0, 2.0])


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("calibrated_three", [4.5, 1.8, 4.5]),
        ("segments_four", [4.5] * 4),
        ("pouches_twenty", [4.5] * 20),
    ],
)
def test_mode_specific_default_neutral_actions(mode, expected):
    np.testing.assert_allclose(default_neutral_action(mode), expected)
    plant = SoftArmPlant(
        SoftArmPlantConfig(action_mode=mode, settle_time_s=0.0),
        simulator=FakeSimulator(mode),
    )
    np.testing.assert_allclose(plant.neutral_action, expected)


def test_explicit_neutral_pressure_retains_uniform_override():
    np.testing.assert_allclose(
        default_neutral_action("calibrated_three", 2.25), [2.25] * 3
    )
    plant = SoftArmPlant(
        SoftArmPlantConfig(
            action_mode="calibrated_three",
            neutral_pressure_psi=2.25,
            settle_time_s=0.0,
        ),
        simulator=FakeSimulator("calibrated_three"),
    )
    np.testing.assert_allclose(plant.neutral_action, [2.25] * 3)
