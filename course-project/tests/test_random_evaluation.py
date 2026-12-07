"""Independent derivative, reproducibility, envelope, and scoring checks."""

import numpy as np
import pytest

from rl_tracking.follow_path import CartesianCSVReference
from rl_tracking.random_evaluation import (
    TRACE_COLUMNS,
    RandomMultiSineReference,
    generate_reference,
    polynomial_axis_extrema,
    reference_from_manifest,
    trace_metrics,
)
from rl_tracking.tip_experiment import AXIS_LIMITS_M, NEUTRAL


@pytest.mark.parametrize("ramp", [0.0, 2.0])
def test_random_multisine_analytic_derivatives_and_c2_ramp(ramp):
    rng = np.random.default_rng(18341)
    reference = RandomMultiSineReference(
        rng.normal(size=(3, 5)) * 0.0001,
        rng.uniform(0.03, 0.2, (3, 5)),
        rng.uniform(-np.pi, np.pi, (3, 5)),
        ramp,
    )
    for t in [0.4, 1.3, 3.1, 9.5]:
        h = 1e-5
        _p, v, a = reference.sample(t)
        pp, vp, _ = reference.sample(t + h)
        pm, vm, _ = reference.sample(t - h)
        np.testing.assert_allclose(v, (pp - pm) / (2 * h), atol=2e-12)
        np.testing.assert_allclose(a, (vp - vm) / (2 * h), atol=2e-11)
    if ramp:
        for t in [0.0, ramp]:
            for left, right in zip(
                reference.sample(t - 1e-8), reference.sample(t + 1e-8)
            ):
                np.testing.assert_allclose(left, right, atol=1e-9)
        for value in reference.sample(0):
            np.testing.assert_array_equal(value, np.zeros(3))


@pytest.mark.parametrize("family", ["random_multisine", "irregular_waypoints"])
@pytest.mark.parametrize("zero_start", [True, False])
def test_seed_reproducibility_and_continuous_path_envelope(family, zero_start):
    reference, manifest = generate_reference(family, 2026102798, zero_start)
    second, again = generate_reference(family, 2026102798, zero_start)
    _, other = generate_reference(family, 2026102799, zero_start)
    assert manifest == again
    assert manifest != other
    assert manifest["bound_verified"]
    assert 0 < manifest["global_rescaling_factor"] <= 1
    loaded = reference_from_manifest(manifest)
    for t in np.linspace(0, 31.2, 313):
        for a, b, c in zip(reference.sample(t), second.sample(t), loaded.sample(t)):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, c)
        assert np.all(np.abs(reference.sample(t)[0]) <= AXIS_LIMITS_M + 1e-12)
    if family == "irregular_waypoints":
        np.testing.assert_allclose(
            polynomial_axis_extrema(reference) * 1000,
            manifest["axis_max_or_guaranteed_bound_mm"],
            atol=1e-12,
        )
        for t in reference.times:
            for left, right in zip(
                reference.sample(t - 1e-8), reference.sample(t + 1e-8)
            ):
                np.testing.assert_allclose(left, right, atol=1e-8)
    if zero_start:
        np.testing.assert_array_equal(reference.sample(0)[0], np.zeros(3))
    else:
        assert np.linalg.norm(reference.sample(0)[0]) > 0


def test_polynomial_extrema_include_interpolated_overshoot():
    reference = CartesianCSVReference(
        [0, 1, 2, 8], np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]) * 0.001
    )
    exact = polynomial_axis_extrema(reference)
    dense = np.max(
        np.abs([reference.sample(t)[0] for t in np.linspace(0, 8, 20001)]), axis=0
    )
    assert exact[0] > 0.001
    np.testing.assert_allclose(exact, dense, atol=1e-10)


def test_metrics_use_vector_rmse_startup_and_applied_pressure_units():
    trace = np.zeros((4, len(TRACE_COLUMNS)))
    trace[:, 0] = [1, 2, 3, 4]
    trace[:, 1:4] = [[3, 4, 0], [0, 0, 0], [0, 0, 12], [0, 0, 0]]
    trace[:, 11:14] = NEUTRAL + np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
    result = trace_metrics(trace, expected_samples=4, dt=1)
    assert result["completed"]
    assert result["rmse_mm"] == pytest.approx(6.5)
    assert result["steady_rmse_mm"] == pytest.approx(np.sqrt(72))
    assert result["mean_error_mm"] == pytest.approx(17 / 4)
    assert result["max_error_mm"] == 12
    assert result["axis_bias_mm"] == [0.75, 1, 3]
    assert result["command_rms_deviation_from_neutral_psi"] == pytest.approx(
        1 / np.sqrt(3)
    )
    assert result["command_total_variation_psi"] == 1
    assert result["command_max_absolute_slew_psi_s"] == 1
    assert not trace_metrics(trace, expected_samples=5, dt=1)["completed"]
