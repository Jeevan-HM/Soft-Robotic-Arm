import numpy as np
import pytest
from test_soft_arm_plant import FakeSimulator

from course_project.env import (
    AngleTrackingConfig,
    AngleTrackingEnv,
    RewardConfig,
)
from course_project.plants import SoftArmPlant, SoftArmPlantConfig
from course_project.references import SineReference


def test_step_scores_reference_at_resulting_time_and_preview_starts_next_tick():
    plant = SoftArmPlant(
        SoftArmPlantConfig(
            action_mode="segments_four", control_hz=10.0, settle_time_s=0.0
        ),
        simulator=FakeSimulator("segments_four", control_hz=10.0),
    )
    reference = SineReference(amplitude=0.2, frequency_hz=0.5)
    env = AngleTrackingEnv(
        plant,
        reference,
        config=AngleTrackingConfig(
            preview_steps=3,
            reward=RewardConfig(
                angle_error=1.0,
                out_of_plane=0.0,
                pressure_rate=0.0,
                projection=0.0,
                fault=0.0,
            ),
        ),
    )
    initial = env.reset()
    assert initial.time == pytest.approx(0.0)
    assert initial.next_reference.position == pytest.approx(reference.sample(0.1).position)
    np.testing.assert_allclose(initial.reference_preview.times, [0.1, 0.2, 0.3])

    result = env.step(np.full(4, 2.0))
    assert result.observation.time == pytest.approx(0.1)
    assert result.observation.reference.position == pytest.approx(
        reference.sample(0.1).position
    )
    np.testing.assert_allclose(
        result.observation.reference_preview.times, [0.2, 0.3, 0.4]
    )
    expected_error = reference.sample(0.1).position - result.observation.bend_angle
    assert result.reward == pytest.approx(-(expected_error**2))
    assert result.info["reference_time"] == pytest.approx(0.1)


def test_orientation_reset_calibrates_neutral_angle():
    plant = SoftArmPlant(
        SoftArmPlantConfig(action_mode="calibrated_three", settle_time_s=0.0),
        simulator=FakeSimulator("calibrated_three"),
    )
    env = AngleTrackingEnv(
        plant,
        SineReference(0.0, 0.0),
        config=AngleTrackingConfig(angle_mode="orientation"),
    )
    observation = env.reset()
    assert observation.bend_angle == pytest.approx(0.0)
    assert observation.out_of_plane_angle == pytest.approx(0.0)


def test_default_preview_uses_50_100_and_200_millisecond_horizons():
    plant = SoftArmPlant(
        SoftArmPlantConfig(
            action_mode="segments_four", control_hz=100.0, settle_time_s=0.0
        ),
        simulator=FakeSimulator("segments_four", control_hz=100.0),
    )
    config = AngleTrackingConfig()
    assert config.preview_count == 3
    env = AngleTrackingEnv(
        plant,
        SineReference(0.1, 0.5),
        config=config,
    )
    observation = env.reset()
    np.testing.assert_allclose(
        observation.reference_preview.times, [0.05, 0.10, 0.20]
    )
    assert observation.next_reference.position == pytest.approx(
        env.reference_signal.sample(0.01).position
    )


def test_custom_preview_offsets_and_legacy_preview_steps_are_mutually_exclusive():
    with pytest.raises(ValueError, match="only one"):
        AngleTrackingConfig(preview_steps=3, preview_offsets_s=[0.05, 0.1])
    with pytest.raises(ValueError, match="strictly increasing"):
        AngleTrackingConfig(preview_offsets_s=[0.1, 0.05])
    assert AngleTrackingConfig(preview_steps=7).preview_count == 7
