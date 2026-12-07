"""Independent interpolation checks for the user-supplied Cartesian path API."""

import numpy as np
import pytest

from rl_tracking.follow_path import CartesianCSVReference
from rl_tracking.tip_policy import PREVIEW_OFFSETS


@pytest.mark.parametrize(
    "times,positions",
    [
        ([1.0, 2.0], np.zeros((2, 3))),
        ([0.0, 0.0], np.zeros((2, 3))),
        ([0.0, 1.0, 0.5], np.zeros((3, 3))),
        ([0.0, np.nan], np.zeros((2, 3))),
        ([0.0, np.inf], np.zeros((2, 3))),
        ([0.0, 1.0], [[0.0, 0.0, 0.0], [1.0, np.inf, 0.0]]),
        ([0.0, 1.0], np.zeros((2, 2))),
        ([0.0], np.zeros((1, 3))),
        ([0.0, 1e-200], np.zeros((2, 3))),
        ([0.0, 1e200], np.zeros((2, 3))),
    ],
)
def test_invalid_reference_geometry_or_time_spacing_is_rejected(times, positions):
    with pytest.raises(ValueError):
        CartesianCSVReference(times, positions)


@pytest.mark.parametrize(
    "contents",
    [
        "time_s,x_mm,y_mm\n0,0,0\n1,0,0\n",
        "time_s,x_mm,y_mm,z_mm,x_mm\n0,0,0,0,0\n1,0,0,0,0\n",
        "time_s,x_mm,y_mm,z_mm\n0,0,0,0\n",
        "time_s,x_mm,y_mm,z_mm\n0,0,0,0\n1,bad,0,0\n",
        "time_s,x_mm,y_mm,z_mm\n0,0,0,0\n1,nan,0,0\n",
        "time_s,x_mm,y_mm,z_mm\n0,0,0,0\n1,0,0\n",
    ],
)
def test_malformed_csv_is_rejected(tmp_path, contents):
    path = tmp_path / "reference.csv"
    path.write_text(contents)
    with pytest.raises(ValueError):
        CartesianCSVReference.from_csv(path)


def test_csv_units_and_two_knot_interpolant_match_minimum_jerk(tmp_path):
    path = tmp_path / "reference.csv"
    path.write_text("time_s,x_mm,y_mm,z_mm\n0,0,0,0\n2,1,-2,3\n")
    reference = CartesianCSVReference.from_csv(path)
    displacement = np.array([0.001, -0.002, 0.003])
    t = 0.5
    s = t / 2.0
    position, velocity, acceleration = reference.sample(t)
    np.testing.assert_allclose(
        position, displacement * (10 * s**3 - 15 * s**4 + 6 * s**5)
    )
    np.testing.assert_allclose(
        velocity, displacement * (30 * s**2 - 60 * s**3 + 30 * s**4) / 2.0
    )
    np.testing.assert_allclose(
        acceleration, displacement * (60 * s - 180 * s**2 + 120 * s**3) / 4.0
    )
    for time, expected in [
        (-1.0, np.zeros(3)),
        (0.0, np.zeros(3)),
        (2.0, displacement),
        (4.0, displacement),
    ]:
        position, velocity, acceleration = reference.sample(time)
        np.testing.assert_allclose(position, expected)
        np.testing.assert_array_equal(velocity, np.zeros(3))
        np.testing.assert_array_equal(acceleration, np.zeros(3))


def test_irregular_knots_have_c2_continuity_and_correct_derivatives():
    times = np.array([0.0, 0.4, 1.1, 2.0, 3.7])
    positions = np.random.default_rng(17).normal(size=(5, 3)) * 0.001
    reference = CartesianCSVReference(times, positions)
    for i, time in enumerate(times):
        position, velocity, acceleration = reference.sample(time)
        np.testing.assert_allclose(position, positions[i], atol=1e-14)
        np.testing.assert_allclose(velocity, reference.velocities[i], atol=1e-14)
        np.testing.assert_allclose(acceleration, reference.accelerations[i], atol=1e-14)
    for time in times[1:-1]:
        for left, right in zip(
            reference.sample(time - 1e-8), reference.sample(time + 1e-8)
        ):
            np.testing.assert_allclose(left, right, atol=1e-8)
    for time in [0.2, 0.7, 1.5, 2.8]:
        h = 1e-5
        _, velocity, acceleration = reference.sample(time)
        plus_position, plus_velocity, _ = reference.sample(time + h)
        minus_position, minus_velocity, _ = reference.sample(time - h)
        np.testing.assert_allclose(
            velocity, (plus_position - minus_position) / (2 * h), atol=1e-10
        )
        np.testing.assert_allclose(
            acceleration, (plus_velocity - minus_velocity) / (2 * h), atol=1e-9
        )


def test_five_exposed_previews_use_absolute_time_and_hold_after_endpoint():
    reference = CartesianCSVReference([0.0, 1.0], [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
    preview = reference.preview(0.75)
    expected = [reference.sample(0.75 + offset) for offset in PREVIEW_OFFSETS]
    for i, values in enumerate(preview):
        assert values.shape == (5, 3)
        np.testing.assert_allclose(values, np.stack([sample[i] for sample in expected]))
    np.testing.assert_allclose(preview[0][-1], [0.001, 0.0, 0.0])
    np.testing.assert_array_equal(preview[1][-1], np.zeros(3))
    np.testing.assert_array_equal(preview[2][-1], np.zeros(3))
