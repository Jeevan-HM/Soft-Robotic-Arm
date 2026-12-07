import numpy as np
import pytest

from course_project.controllers import ConstrainedPIDController, PIDConfig, action_basis
from course_project.projection import PressureProjector


def test_default_yz_basis_is_positive_toward_s2():
    np.testing.assert_array_equal(
        action_basis("calibrated_three", plane="yz"), [1.0, 0.0, -1.0]
    )
    np.testing.assert_array_equal(
        action_basis("segments_four", plane="yz"), [0.0, 1.0, 0.0, -1.0]
    )
    pouch_basis = action_basis("pouches_twenty", plane="yz")
    assert pouch_basis.shape == (20,)
    np.testing.assert_array_equal(pouch_basis.reshape(4, 5)[1], np.ones(5))
    np.testing.assert_array_equal(pouch_basis.reshape(4, 5)[3], -np.ones(5))


@pytest.mark.parametrize(
    ("mode", "size"),
    [("calibrated_three", 3), ("segments_four", 4), ("pouches_twenty", 20)],
)
def test_pid_emits_absolute_action_for_every_mode(mode, size):
    controller = ConstrainedPIDController(
        PIDConfig(action_mode=mode, kp=1.0, ki=0.0, kd=0.0)
    )
    result = controller.update(0.0, 0.1, dt=0.01)
    assert result.action.shape == (size,)
    assert np.all(result.action >= 0.0)
    assert np.all(result.action <= 9.0)


def test_projector_drives_anti_windup_from_achievable_effort():
    controller = ConstrainedPIDController(
        PIDConfig(
            action_mode="calibrated_three",
            kp=20.0,
            ki=2.0,
            kd=0.0,
            anti_windup_gain=10.0,
            integral_limit=10.0,
            neutral_pressure_psi=2.0,
            max_pressure_psi=3.0,
        )
    )
    projector = PressureProjector(0.0, 3.0, 1000.0, 1000.0)
    result = controller.update(
        0.0,
        1.0,
        dt=0.1,
        previous_action=np.full(3, 2.0),
        projector=projector,
    )
    assert result.effort > result.achieved_effort
    assert result.projection_activity > 0.0
    assert controller.integral < 0.1  # back-calculation unwinds the candidate integral
    np.testing.assert_allclose(result.action, [3.0, 2.0, 0.0])


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("calibrated_three", [4.5, 1.8, 4.5]),
        ("segments_four", [4.5] * 4),
        ("pouches_twenty", [4.5] * 20),
    ],
)
def test_pid_default_operating_point_matches_plant_mode(mode, expected):
    controller = ConstrainedPIDController(PIDConfig(action_mode=mode))
    np.testing.assert_allclose(controller.neutral_action, expected)
