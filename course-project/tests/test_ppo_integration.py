"""PPO workflow integration and SAC compatibility, independent of training math."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from course_project import cli, visualization


def test_training_parser_keeps_sac_and_offers_ppo_auto_device() -> None:
    parser = cli.build_parser()
    legacy = parser.parse_args(["train"])
    assert legacy.algorithm == "sac"
    assert legacy.device == "auto"
    assert legacy.batch_size is None
    assert legacy.checkpoint is None
    ppo = parser.parse_args(["train", "--algorithm", "ppo"])
    assert ppo.algorithm == "ppo"
    assert ppo.rollout_steps == 2048
    assert ppo.ppo_epochs == 10
    assert ppo.history_steps == 16
    assert ppo.history_stride == 10
    assert ppo.sde_sample_freq == 50
    assert ppo.initial_log_std == -1.0
    assert parser.parse_args(["evaluate", "policy.zip"]).device == "auto"
    assert parser.parse_args(["train", "--device", "cpu"]).device == "cpu"


def test_ppo_training_dispatch_does_not_construct_sac(monkeypatch) -> None:
    arguments = cli.build_parser().parse_args(["train", "--algorithm", "ppo"])
    called = []
    monkeypatch.setattr(cli, "_train_ppo", lambda value: called.append(value) or 0)
    monkeypatch.setattr(
        cli,
        "_import_training_stack",
        lambda: pytest.fail("PPO dispatch constructed the SAC training stack"),
    )
    assert cli._train(arguments) == 0
    assert called == [arguments]


def test_checkpoint_detection_distinguishes_sb3_from_torch_zip(tmp_path) -> None:
    ppo_path = tmp_path / "ppo.zip"
    sac_path = tmp_path / "sac.pt"
    unrelated_path = tmp_path / "unrelated.zip"
    with ZipFile(ppo_path, "w") as archive:
        archive.writestr("data", "{}")
        archive.writestr("policy.pth", b"trusted local test payload")
        archive.writestr("_stable_baselines3_version", "test")
    with ZipFile(sac_path, "w") as archive:
        archive.writestr("archive/data.pkl", b"trusted local test payload")
        archive.writestr("archive/data/0", b"tensor storage")
    unrelated_path.write_bytes(b"not a checkpoint")
    assert cli._is_ppo_checkpoint(ppo_path)
    assert not cli._is_ppo_checkpoint(sac_path)
    assert not cli._is_ppo_checkpoint(unrelated_path)


@pytest.fixture
def ppo_module():
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from course_project.rl import ppo

    return ppo


def test_ppo_training_writes_algorithm_metadata_and_forwards_live_observations(
    tmp_path, monkeypatch, ppo_module
) -> None:
    from course_project import progress
    from course_project.rl.train import TrainingResult

    captured = {}
    env = SimpleNamespace(closed=False)
    encoder = SimpleNamespace(
        observation_dim=21, manifest=lambda: {"contract": "pressure contract"}
    )
    raw_observation = object()
    model = SimpleNamespace(device="cpu")
    result = TrainingResult(
        total_steps=17,
        updates=3,
        episode_returns=[-2.0, -1.0],
        episode_lengths=[10, 7],
        final_metrics={"policy_gradient_loss": -0.1, "value_loss": 0.2},
    )

    def close():
        env.closed = True

    env.close = close

    class FakeProgress:
        def __init__(self, output_dir, metadata):
            self.output_dir = Path(output_dir).resolve()
            captured["progress_metadata"] = metadata
            captured["events"] = []

        def __call__(self, event, payload):
            captured["events"].append((event, payload))

        def on_step(self, step, observation):
            captured["live_sample"] = (step, observation)

        def finish(self, training_result):
            assert training_result is result
            captured["finished"] = True

    def train(environment, policy_encoder, total_steps, config, *, callback, on_step):
        assert environment is env
        assert policy_encoder is encoder
        assert total_steps == 17
        assert config.device == "cpu"
        assert config.rollout_steps == 8
        assert config.batch_size == 4
        assert config.history_steps == 3
        assert config.history_stride == 2
        callback("reset", {"info": {}, "episode": 0})
        on_step(17, raw_observation)
        callback("episode", {"step": 10, "return": -2.0, "length": 10})
        callback("update", {"step": 17, "metrics": result.final_metrics})
        return model, result

    def save(saved_model, path, metadata):
        assert saved_model is model
        captured["checkpoint"] = Path(path)
        captured["checkpoint_metadata"] = metadata
        return path

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "build_tracking_environment", lambda config: env)
    monkeypatch.setattr(cli, "build_policy_encoder", lambda environment: encoder)
    monkeypatch.setattr(progress, "TrainingProgressLogger", FakeProgress)
    monkeypatch.setattr(ppo_module, "train_ppo", train)
    monkeypatch.setattr(ppo_module, "save_ppo_checkpoint", save)
    monkeypatch.setattr(cli, "_print_json", lambda value: captured.update(output=value))
    arguments = cli.build_parser().parse_args(
        [
            "train",
            "--algorithm",
            "ppo",
            "--device",
            "cpu",
            "--steps",
            "17",
            "--rollout-steps",
            "8",
            "--batch-size",
            "4",
            "--history-steps",
            "3",
            "--history-stride",
            "2",
            "--progress-dir",
            str(tmp_path / "progress"),
        ]
    )
    assert cli._train(arguments) == 0
    assert env.closed
    assert captured["finished"]
    assert captured["checkpoint"] == tmp_path / "runs" / "ppo.zip"
    assert captured["live_sample"] == (17, raw_observation)
    assert captured["progress_metadata"]["algorithm"] == "ppo"
    assert captured["progress_metadata"]["training_config"]["total_steps"] == 17
    assert captured["progress_metadata"]["training_config"]["random_steps"] == 0
    metadata = captured["checkpoint_metadata"]
    assert metadata["algorithm"] == "ppo"
    assert metadata["encoding_manifest"] == encoder.manifest()
    assert metadata["ppo_config"]["history_steps"] == 3
    assert metadata["ppo_config"]["history_stride"] == 2
    assert metadata["history_manifest"]["observation_dim"] == 63
    assert metadata["training_result"]["episode_lengths"] == [10, 7]
    assert metadata["training_result"]["updates"] == 3
    assert captured["output"]["requested_steps"] == 17
    assert captured["output"]["environment_steps"] == 17
    assert captured["output"]["algorithm"] == "ppo"


@pytest.mark.parametrize("pid_sample_count", [5, 3])
def test_ppo_evaluation_uses_metadata_and_actual_horizon(
    tmp_path, monkeypatch, ppo_module, pid_sample_count
) -> None:
    checkpoint = tmp_path / "ppo.zip"
    environments = []
    captured = {}
    encoder = SimpleNamespace(manifest=lambda: {"contract": "same physical pressures"})
    model = SimpleNamespace(device="cpu")
    ppo_result = SimpleNamespace(
        samples=(None,) * 5,
        total_reward=-1.0,
        terminated=True,
        truncated=False,
        metrics=SimpleNamespace(as_dict=lambda: {"angle_rmse_deg": 1.0}),
    )
    pid_result = SimpleNamespace(samples=(None,) * pid_sample_count)
    metadata = {
        "algorithm": "ppo",
        "simulation_config": {
            "action_mode": "segments_four",
            "seed": 7,
            "episode_duration_s": 25,
        },
        "encoding_manifest": encoder.manifest(),
        "ppo_config": {"history_steps": 4, "history_stride": 3, "device": "cpu"},
    }

    def load(path, *, device):
        assert Path(path) == checkpoint.resolve()
        assert device == "cpu"
        return model, metadata

    def build_env(config):
        assert config.action_mode == "segments_four"
        assert config.seed == 101
        assert config.episode_duration_s == 40
        env = SimpleNamespace(closed=False)

        def close():
            env.closed = True

        env.close = close
        environments.append(env)
        return env

    def build_controller(saved_model, saved_encoder, config):
        assert saved_model is model
        assert saved_encoder is encoder
        assert config.history_steps == 4
        assert config.history_stride == 3
        assert config.device == "cpu"
        return "ppo"

    def visual_rollout(env, controller, config, arguments):
        assert env is environments[0]
        assert controller == "ppo"
        return ppo_result, {}

    def matched_pid(env, controller, **settings):
        assert env is environments[1]
        assert controller == "pid"
        assert settings == {"steps": len(ppo_result.samples)}
        return pid_result

    def save_plot(result, path, *, title, comparison):
        assert result is ppo_result
        assert "PPO" in title
        assert "SAC" not in title
        captured["comparison"] = comparison
        return path

    monkeypatch.setattr(cli, "_is_ppo_checkpoint", lambda path: True)
    monkeypatch.setattr(
        cli,
        "_load_checkpoint_state",
        lambda *args: pytest.fail("PPO checkpoint was loaded as a SAC checkpoint"),
    )
    monkeypatch.setattr(ppo_module, "load_ppo_checkpoint", load)
    monkeypatch.setattr(ppo_module, "PPOPolicyController", build_controller)
    monkeypatch.setattr(cli, "build_tracking_environment", build_env)
    monkeypatch.setattr(cli, "build_policy_encoder", lambda env: encoder)
    monkeypatch.setattr(cli, "build_pid_controller", lambda env: "pid")
    monkeypatch.setattr(cli, "_visual_rollout", visual_rollout)
    monkeypatch.setattr(cli, "rollout", matched_pid)
    monkeypatch.setattr(visualization, "save_rollout_plot", save_plot)
    monkeypatch.setattr(cli, "_print_json", lambda value: captured.update(output=value))
    arguments = cli.build_parser().parse_args(
        [
            "evaluate",
            str(checkpoint),
            "--device",
            "cpu",
            "--seed",
            "101",
            "--duration",
            "40",
            "--plot",
            str(tmp_path / "plot.png"),
            "--compare-pid",
        ]
    )
    assert cli._evaluate(arguments) == 0
    assert len(environments) == 2
    assert all(env.closed for env in environments)
    assert captured["output"]["controller"] == "ppo"
    assert captured["output"]["algorithm"] == "ppo"
    assert captured["output"]["device"] == "cpu"
    if pid_sample_count == len(ppo_result.samples):
        assert captured["comparison"] is pid_result
        assert "pid_comparison_note" not in captured["output"]["artifacts"]
    else:
        assert captured["comparison"] is None
        assert "omitted" in captured["output"]["artifacts"]["pid_comparison_note"]


def test_ppo_evaluation_rejects_encoder_mismatch_and_closes(tmp_path, monkeypatch, ppo_module):
    env = SimpleNamespace(closed=False)

    def close():
        env.closed = True

    env.close = close
    metadata = {
        "algorithm": "ppo",
        "simulation_config": {},
        "encoding_manifest": {"action_size": 3},
        "ppo_config": {"device": "cpu"},
    }
    monkeypatch.setattr(cli, "_is_ppo_checkpoint", lambda path: True)
    monkeypatch.setattr(
        ppo_module,
        "load_ppo_checkpoint",
        lambda path, *, device: (SimpleNamespace(device="cpu"), metadata),
    )
    monkeypatch.setattr(cli, "build_tracking_environment", lambda config: env)
    monkeypatch.setattr(
        cli,
        "build_policy_encoder",
        lambda environment: SimpleNamespace(manifest=lambda: {"action_size": 4}),
    )
    monkeypatch.setattr(
        cli,
        "_visual_rollout",
        lambda *args: pytest.fail("Mismatched PPO policy commanded the environment"),
    )
    arguments = cli.build_parser().parse_args(
        ["evaluate", str(tmp_path / "ppo.zip"), "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="policy contract"):
        cli._evaluate(arguments)
    assert env.closed


@pytest.mark.parametrize("terminated", [False, True])
def test_real_sb3_bootstraps_time_limits_but_not_true_faults(
    monkeypatch, ppo_module, terminated
) -> None:
    """Numerically verify the bridge all the way into SB3's rollout targets."""
    import torch
    from stable_baselines3.common.policies import ActorCriticPolicy

    class OneStepEnvironment:
        action_size = 1

        def reset(self, *, seed=None):
            return 0.0

        def step(self, action):
            return 0.0, -2.0, terminated, not terminated, {}

    encoder = SimpleNamespace(
        action_size=1,
        observation_dim=1,
        config=SimpleNamespace(normalized_clip=5.0),
        encode=lambda value: np.array([value], dtype=np.float32),
        denormalize_action=lambda action: np.asarray(action, dtype=float),
    )
    config = ppo_module.PPOConfig(
        rollout_steps=2,
        batch_size=2,
        epochs=1,
        hidden_dim=8,
        history_steps=1,
        history_stride=1,
        device="cpu",
    )
    captured = []
    original_train = ppo_module._ProjectPPO.train

    def capture_targets(model):
        captured.extend(model.rollout_buffer.rewards.copy().reshape(-1))
        original_train(model)

    def constant_terminal_value(policy, observations):
        return torch.full((observations.shape[0], 1), 3.0, device=observations.device)

    monkeypatch.setattr(ppo_module._ProjectPPO, "train", capture_targets)
    monkeypatch.setattr(ActorCriticPolicy, "predict_values", constant_terminal_value)
    model, result = ppo_module.train_ppo(OneStepEnvironment(), encoder, 2, config)
    expected_reward = -2.0 if terminated else -2.0 + config.gamma * 3.0
    np.testing.assert_allclose(captured, [expected_reward, expected_reward], atol=1e-6)
    assert result.total_steps == model.num_timesteps == 2
    assert result.episode_lengths == [1, 1]
