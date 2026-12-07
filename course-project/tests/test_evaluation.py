import numpy as np
import pytest

from course_project.evaluation import RolloutSample, compute_rollout_metrics, rollout


def _sample(time, error, action, activity=0.0, oop=0.0, faults=0):
    return RolloutSample(
        time=time,
        bend_angle=-error,
        reference_angle=0.0,
        out_of_plane_angle=oop,
        desired_action=np.asarray(action, dtype=float),
        applied_action=np.asarray(action, dtype=float),
        projection_activity=activity,
        faulted=faults > 0,
        fault_count=faults,
        reward=0.0,
    )


def test_rollout_metrics_cover_tracking_pressure_projection_oop_and_faults():
    samples = [
        _sample(0.1, 1.0, [1.0, 2.0], activity=0.0, oop=-0.2),
        _sample(0.2, -1.0, [2.0, 0.0], activity=0.5, oop=0.1, faults=1),
    ]
    metrics = compute_rollout_metrics(samples, initial_action=[0.0, 0.0])
    assert metrics.angle_rmse_rad == pytest.approx(1.0)
    assert metrics.angle_max_error_rad == pytest.approx(1.0)
    assert metrics.pressure_variation_psi == pytest.approx(1.5)
    assert metrics.total_pressure_variation_psi == pytest.approx(6.0)
    assert metrics.projection_activity == pytest.approx(0.25)
    assert metrics.projection_step_fraction == pytest.approx(0.5)
    assert metrics.out_of_plane_max_rad == pytest.approx(0.2)
    assert metrics.fault_count == 1
    assert metrics.duration_s == pytest.approx(0.2)


def test_observational_callback_does_not_change_rollout():
    from test_soft_arm_plant import FakeSimulator

    from course_project.env import AngleTrackingEnv
    from course_project.plants import SoftArmPlant, SoftArmPlantConfig
    from course_project.references import SineReference

    def make_env():
        plant = SoftArmPlant(
            SoftArmPlantConfig(action_mode="segments_four", control_hz=10.0, settle_time_s=0.0),
            simulator=FakeSimulator("segments_four", control_hz=10.0),
        )
        return AngleTrackingEnv(plant, SineReference(0.2, 0.5))

    seen = []
    with make_env() as plain_env, make_env() as observed_env:
        controller = lambda observation: np.full(4, 4.5)
        plain = rollout(plain_env, controller, steps=5)
        observed = rollout(
            observed_env,
            controller,
            steps=5,
            on_sample=lambda env, sample: seen.append((env.observation.time, sample.time)),
        )
    assert plain.metrics == observed.metrics
    assert plain.total_reward == observed.total_reward
    assert len(seen) == 5
    assert all(current == sample for current, sample in seen)
    for expected, actual in zip(plain.samples, observed.samples, strict=True):
        assert expected.time == actual.time
        assert expected.bend_angle == actual.bend_angle
        np.testing.assert_array_equal(expected.applied_action, actual.applied_action)
