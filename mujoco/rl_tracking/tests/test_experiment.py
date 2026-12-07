from __future__ import annotations

import numpy as np
import pytest
from test_soft_arm_plant import FakeSimulator

from course_project.experiment import (
    SimulationExperimentConfig,
    build_pid_controller,
    build_policy_encoder,
    build_reference,
    build_tracking_environment,
)


@pytest.mark.parametrize(
    ("mode", "size"),
    [
        ("calibrated_three", 3),
        ("segments_four", 4),
        ("pouches_twenty", 20),
    ],
)
def test_experiment_wires_every_action_layout(mode, size) -> None:
    config = SimulationExperimentConfig(
        action_mode=mode,
        control_hz=100.0,
        settle_time_s=0.0,
        episode_duration_s=0.02,
        reference_kind="sine",
    )
    env = build_tracking_environment(config, simulator=FakeSimulator(mode, control_hz=100.0))
    observation = env.reset()
    encoder = build_policy_encoder(env)
    pid = build_pid_controller(env)

    assert encoder.action_size == size
    assert encoder.observation_dim == 9 + 2 * size
    np.testing.assert_allclose(encoder.denormalize_action(np.zeros(size)), env.plant.neutral_action)
    assert encoder.encode(observation).shape == (encoder.observation_dim,)
    assert pid.compute(observation, projector=env.projector).shape == (size,)


@pytest.mark.parametrize("kind", ["sine", "multisine", "quintic", "complex"])
def test_reference_factory_returns_finite_samples(kind) -> None:
    reference = build_reference(SimulationExperimentConfig(reference_kind=kind, amplitude_deg=3.0))
    sample = reference.sample(1.25)
    assert np.all(np.isfinite([sample.position, sample.velocity, sample.acceleration]))


def test_simulation_configuration_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError, match="episode_duration_s"):
        SimulationExperimentConfig(episode_duration_s=0.0)
