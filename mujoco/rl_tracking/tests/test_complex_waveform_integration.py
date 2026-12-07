"""Integration contract for complex targets, independent of waveform internals."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest
from test_soft_arm_plant import FakeSimulator

from course_project import cli, references
from course_project.experiment import (
    SimulationExperimentConfig,
    build_policy_encoder,
    build_reference,
    build_tracking_environment,
)


@pytest.mark.parametrize("command", ["train", "evaluate", "pid"])
def test_complex_reference_is_available_in_all_controller_commands(command):
    arguments = [command]
    if command == "evaluate":
        arguments.append("policy.zip")
    arguments.extend(["--reference", "complex"])
    parsed = cli.build_parser().parse_args(arguments)
    assert parsed.reference == "complex"
    if command != "evaluate":
        assert cli._simulation_config(parsed).reference_kind == "complex"


def test_factory_and_saved_config_reproduce_a_bounded_seeded_complex_target():
    config = SimulationExperimentConfig(
        reference_kind="complex",
        amplitude_deg=3.5,
        frequency_hz=0.08,
        episode_duration_s=40.0,
        seed=7,
    )
    restored = SimulationExperimentConfig(**asdict(config))
    original = build_reference(config)
    assert isinstance(original, references.ComplexWaveformReference)
    times = np.linspace(0.0, config.episode_duration_s, 4001)

    def samples(reference):
        return np.asarray(
            [tuple(asdict(reference.sample(time)).values()) for time in times],
            dtype=float,
        )

    values = samples(original)
    np.testing.assert_array_equal(samples(build_reference(restored)), values)
    assert np.all(np.isfinite(values))
    assert np.max(np.abs(values[:, 0])) <= np.deg2rad(config.amplitude_deg) + 1e-12
    assert not np.allclose(samples(build_reference(replace(config, seed=8)))[:, 0], values[:, 0])


def test_complex_preview_is_exact_absolute_time_sampling_and_order_independent():
    config = SimulationExperimentConfig(reference_kind="complex", seed=19)
    reference = build_reference(config)
    offsets = np.array([0.05, 0.10, 0.20])
    now = 7.25
    preview = reference.preview(now, offsets)
    expected_times = now + offsets
    np.testing.assert_array_equal(preview.times, expected_times)
    samples = [reference.sample(time) for time in expected_times]
    np.testing.assert_array_equal(preview.positions, [sample.position for sample in samples])
    np.testing.assert_array_equal(preview.velocities, [sample.velocity for sample in samples])
    np.testing.assert_array_equal(
        preview.accelerations, [sample.acceleration for sample in samples]
    )
    # Sampling later or taking another preview must not advance internal state.
    reference.sample(config.episode_duration_s + 5)
    reference.preview(0.0, offsets)
    repeated = reference.preview(now, offsets)
    np.testing.assert_array_equal(repeated.positions, preview.positions)
    np.testing.assert_array_equal(repeated.velocities, preview.velocities)
    np.testing.assert_array_equal(repeated.accelerations, preview.accelerations)


@pytest.mark.parametrize(
    ("mode", "action_size"),
    [("calibrated_three", 3), ("segments_four", 4), ("pouches_twenty", 20)],
)
def test_complex_environment_keeps_policy_contract_and_reset_timing(mode, action_size):
    config = SimulationExperimentConfig(
        reference_kind="complex", action_mode=mode, settle_time_s=0, seed=23
    )
    env = build_tracking_environment(config, simulator=FakeSimulator(mode))
    try:
        encoder = build_policy_encoder(env)
        assert encoder.action_size == action_size
        assert encoder.preview_count == 3
        assert encoder.observation_dim == 9 + 2 * action_size
        initial = env.reset()
        initial_preview = initial.reference_preview.positions.copy()
        observation = initial
        for _ in range(5):
            result = env.step(env.plant.neutral_action)
            observation = result.observation
            encoded = encoder.encode(observation)
            assert encoded.shape == (encoder.observation_dim,)
            assert np.all(np.isfinite(encoded))
            assert np.isfinite(result.reward)
            np.testing.assert_allclose(
                observation.reference_preview.times,
                observation.time + np.array([0.05, 0.10, 0.20]),
            )
            assert observation.reference == env.reference_signal.sample(observation.time)
        assert observation.time == pytest.approx(0.05)
        reset = env.reset()
        assert reset.time == pytest.approx(0.0)
        np.testing.assert_array_equal(reset.reference_preview.positions, initial_preview)
    finally:
        env.close()


def test_complex_ppo_cli_training_checkpoint_and_evaluation_override(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from course_project.rl.ppo import load_ppo_checkpoint

    captured = []
    built_configs = []
    environments = []

    def fake_plant_environment(config):
        built_configs.append(config)
        env = build_tracking_environment(
            config, simulator=FakeSimulator(config.action_mode, config.control_hz)
        )
        environments.append(env)
        return env

    monkeypatch.setattr(cli, "build_tracking_environment", fake_plant_environment)
    monkeypatch.setattr(cli, "_print_json", lambda value: captured.append(value))
    checkpoint = tmp_path / "complex.zip"
    parser = cli.build_parser()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train_arguments = parser.parse_args(
            [
                "train",
                "--algorithm",
                "ppo",
                "--device",
                "cpu",
                "--reference",
                "complex",
                "--steps",
                "12",
                "--duration",
                "0.1",
                "--settle-time",
                "0",
                "--rollout-steps",
                "8",
                "--batch-size",
                "4",
                "--ppo-epochs",
                "1",
                "--hidden-dim",
                "8",
                "--history-steps",
                "3",
                "--history-stride",
                "2",
                "--checkpoint",
                str(checkpoint),
            ]
        )
        assert cli._train(train_arguments) == 0
        model, metadata = load_ppo_checkpoint(checkpoint, device="cpu")
        assert metadata["simulation_config"]["reference_kind"] == "complex"
        assert metadata["training_result"]["total_steps"] == model.num_timesteps == 12
        assert metadata["training_result"]["episode_lengths"] == [10, 2]
        original_weights = {
            name: tensor.clone() for name, tensor in model.policy.state_dict().items()
        }
        evaluate_arguments = parser.parse_args(
            [
                "evaluate",
                str(checkpoint),
                "--device",
                "cpu",
                "--reference",
                "complex",
                "--seed",
                "101",
                "--duration",
                "0.2",
            ]
        )
        assert cli._evaluate(evaluate_arguments) == 0
        assert built_configs[-1].reference_kind == "complex"
        assert built_configs[-1].seed == 101
        assert built_configs[-1].episode_duration_s == 0.2
        assert captured[-1]["algorithm"] == "ppo"
        assert captured[-1]["reference"] == "complex"
        assert np.all(np.isfinite(list(captured[-1]["metrics"].values())))
        reloaded, reloaded_metadata = load_ppo_checkpoint(checkpoint, device="cpu")
        assert reloaded_metadata == metadata
        for name, tensor in reloaded.policy.state_dict().items():
            torch.testing.assert_close(tensor, original_weights[name], rtol=0, atol=0)
    finally:
        torch.set_num_threads(previous_threads)
        for env in environments:
            env.close()
