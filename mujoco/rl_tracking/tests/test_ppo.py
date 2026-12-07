from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("stable_baselines3")
pytest.importorskip("gymnasium")

from gymnasium.utils.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv
from test_soft_arm_plant import FakeSimulator

from course_project.env import AngleTrackingConfig, AngleTrackingEnv
from course_project.experiment import build_policy_encoder
from course_project.plants import SoftArmPlant, SoftArmPlantConfig
from course_project.references import SineReference
from course_project.rl.ppo import (
    ObservationHistory,
    PPOConfig,
    PPOPolicyController,
    PPOTrackingEnv,
    is_ppo_checkpoint,
    load_ppo_checkpoint,
    save_ppo_checkpoint,
    train_ppo,
)


def make_environment(mode="calibrated_three", *, max_steps=10):
    simulator = FakeSimulator(mode)
    plant = SoftArmPlant(SoftArmPlantConfig(action_mode=mode, settle_time_s=0), simulator=simulator)
    env = AngleTrackingEnv(
        plant,
        SineReference(amplitude=0.05, frequency_hz=0.1),
        config=AngleTrackingConfig(max_duration_s=max_steps * 0.01),
    )
    return env, build_policy_encoder(env)


def small_config(**kwargs):
    kwargs.setdefault("device", "cpu")
    return PPOConfig(
        rollout_steps=8,
        batch_size=4,
        epochs=2,
        hidden_dim=8,
        history_steps=3,
        history_stride=2,
        sde_sample_freq=3,
        **kwargs,
    )


@pytest.fixture(autouse=True, scope="module")
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("mode", ["calibrated_three", "segments_four", "pouches_twenty"])
def test_gym_adapter_all_action_layouts_preserves_pressure_and_observation_contract(mode):
    env, encoder = make_environment(mode)
    wrapper = PPOTrackingEnv(env, encoder, config=small_config())
    observation, info = wrapper.reset(seed=7)
    assert observation.dtype == np.float32
    assert wrapper.observation_space.contains(observation)
    assert info == {}
    action = np.zeros(encoder.action_size, dtype=np.float32)
    observation, reward, terminated, truncated, info = wrapper.step(action)
    np.testing.assert_allclose(info["desired_action"], encoder.neutral)
    assert wrapper.observation_space.contains(observation)
    assert np.isfinite(reward)
    assert not terminated and not truncated
    check_env(wrapper, skip_render_check=True)


def test_history_stride_is_past_only_and_does_not_cross_resets():
    encoder = SimpleNamespace(
        observation_dim=1, encode=lambda value: np.array([value], dtype=np.float32)
    )
    history = ObservationHistory(encoder, history_steps=3, history_stride=2)
    np.testing.assert_array_equal(history.reset(0), [0, 0, 0])
    np.testing.assert_array_equal(history.append(1), [0, 0, 1])
    np.testing.assert_array_equal(history.append(2), [0, 0, 2])
    np.testing.assert_array_equal(history.append(3), [0, 1, 3])
    np.testing.assert_array_equal(history.append(4), [0, 2, 4])
    np.testing.assert_array_equal(history.append(5), [1, 3, 5])
    np.testing.assert_array_equal(history.reset(100), [100, 100, 100])
    np.testing.assert_array_equal(history.append(101), [100, 100, 101])
    history.clear()
    np.testing.assert_array_equal(history.append(200), [200, 200, 200])
    assert history.manifest()["order"] == "oldest_to_newest"


def test_adapter_seed_is_forwarded_and_terminal_sample_precedes_reset():
    env, encoder = make_environment(max_steps=2)
    original_reset = env.reset
    seeds = []

    def reset(*, seed=None):
        seeds.append(seed)
        return original_reset(), {"seed": seed}

    env.reset = reset
    observations = []
    events = []
    wrapper = PPOTrackingEnv(
        env,
        encoder,
        config=small_config(),
        on_step=lambda step, obs: observations.append((step, obs.time, encoder.encode(obs))),
        callback=lambda event, payload: events.append((event, payload)),
    )
    vec_env = DummyVecEnv([lambda: wrapper])
    vec_env.seed(23)
    vec_env.reset()
    vec_env.step(np.zeros((1, encoder.action_size), dtype=np.float32))
    _, _, dones, infos = vec_env.step(np.zeros((1, encoder.action_size), dtype=np.float32))
    assert seeds == [23, None]
    assert [(step, time_s) for step, time_s, _ in observations] == [(1, 0.01), (2, 0.02)]
    assert dones[0]
    assert infos[0]["TimeLimit.truncated"]
    terminal = infos[0]["terminal_observation"]
    np.testing.assert_array_equal(terminal[-encoder.observation_dim :], observations[-1][2])
    assert terminal.shape == wrapper.observation_space.shape
    episode_event = next(payload for event, payload in events if event == "episode")
    assert episode_event["length"] == 2
    assert episode_event["truncated"] and not episode_event["terminated"]


@pytest.mark.parametrize("terminate", [False, True])
def test_time_limit_bootstrap_contract_is_distinct_from_true_termination(terminate):
    env, encoder = make_environment(max_steps=1)
    original_step = env.step

    def step(action):
        result = original_step(action)
        return result.observation, result.reward, terminate, not terminate, dict(result.info)

    env.step = step
    wrapper = PPOTrackingEnv(env, encoder, config=small_config())
    vec_env = DummyVecEnv([lambda: wrapper])
    vec_env.reset()
    _, _, dones, infos = vec_env.step(np.zeros((1, encoder.action_size), dtype=np.float32))
    assert dones[0]
    assert infos[0]["TimeLimit.truncated"] is (not terminate)
    assert "terminal_observation" in infos[0]


@pytest.mark.parametrize("budget", [1, 8, 17, 24])
def test_real_ppo_updates_exact_budget_and_partial_episode_accounting(budget):
    env, encoder = make_environment(max_steps=10)
    events = []
    observed_steps = []
    config = small_config()
    model, result = train_ppo(
        env,
        encoder,
        budget,
        config,
        callback=lambda event, payload: events.append((event, payload)),
        on_step=lambda step, obs: observed_steps.append(step),
    )
    assert model.num_timesteps == result.total_steps == budget
    assert observed_steps == list(range(1, budget + 1))
    assert sum(result.episode_lengths) == budget
    assert result.updates == int(np.ceil(budget / config.rollout_steps))
    assert len([1 for event, _ in events if event == "update"]) == result.updates
    assert len([1 for event, _ in events if event == "episode"]) == budget // 10
    assert result.final_metrics
    assert np.all(np.isfinite(list(result.final_metrics.values())))
    assert "policy_gradient_loss" in result.final_metrics
    assert "value_loss" in result.final_metrics
    assert result.final_metrics["optimization_epochs"] == config.epochs
    assert all(torch.all(torch.isfinite(parameter)) for parameter in model.policy.parameters())
    assert model.policy.squash_output
    for event, payload in events:
        if event == "update":
            assert payload["metrics"]["n_updates"] > 0


def test_single_archive_checkpoint_round_trip_and_deterministic_controller(tmp_path):
    env, encoder = make_environment()
    config = small_config()
    model, result = train_ppo(env, encoder, 8, config)
    metadata = {
        "algorithm": "ppo",
        "encoding_manifest": encoder.manifest(),
        "ppo_config": asdict(config),
        "training_result": asdict(result),
    }
    path = save_ppo_checkpoint(model, tmp_path / "policy.zip", metadata)
    assert is_ppo_checkpoint(path)
    loaded, restored_metadata = load_ppo_checkpoint(path, device="cpu")
    assert restored_metadata == metadata
    original = PPOPolicyController(model, encoder, config)
    restored = PPOPolicyController(loaded, encoder)
    observation = env.reset()
    action = original.compute(observation)
    np.testing.assert_array_equal(restored.compute(observation), action)
    assert np.all(action >= encoder.lower) and np.all(action <= encoder.upper)
    for _ in range(3):
        observation = env.step(action).observation
        np.testing.assert_array_equal(original.compute(observation), restored.compute(observation))
    original.reset()
    restored.reset()
    np.testing.assert_array_equal(original.compute(env.reset()), restored.compute(env.observation))
    assert not hasattr(loaded, "_project_adapter")
    torch.save({"algorithm": "sac"}, tmp_path / "legacy.pt")
    assert not is_ppo_checkpoint(tmp_path / "legacy.pt")
    assert not is_ppo_checkpoint(tmp_path / "missing.zip")
    assert [item.name for item in tmp_path.glob("policy*")] == ["policy.zip"]


def test_invalid_checkpoint_suffix_and_metadata_rejected(tmp_path):
    with pytest.raises(ValueError, match=".zip"):
        save_ppo_checkpoint(None, tmp_path / "policy.pt", {"algorithm": "ppo"})
    with pytest.raises(ValueError, match="algorithm"):
        save_ppo_checkpoint(None, tmp_path / "policy.zip", {})


def test_public_training_and_loading_share_auto_device_selection(monkeypatch, tmp_path):
    from course_project.rl import ppo

    requests = []

    def resolve(request):
        requests.append(request)
        return "cpu"

    monkeypatch.setattr(ppo, "resolve_device", resolve)
    env, encoder = make_environment()
    config = small_config(device="auto")
    model, _ = train_ppo(env, encoder, 1, config)
    path = save_ppo_checkpoint(
        model, tmp_path / "policy.zip", {"algorithm": "ppo", "ppo_config": asdict(config)}
    )
    loaded, _ = load_ppo_checkpoint(path)
    assert requests == ["auto", "auto"]
    assert str(model.device) == str(loaded.device) == "cpu"
    assert PPOConfig().device == "auto"


@pytest.mark.parametrize(
    "values",
    [
        {"rollout_steps": 1},
        {"batch_size": 1},
        {"batch_size": 4096},
        {"history_steps": 0},
        {"history_stride": 0},
        {"epochs": 0},
        {"learning_rate": np.nan},
        {"gamma": 1.1},
        {"gae_lambda": -0.1},
        {"entropy_coef": -1},
        {"log_std_init": np.inf},
    ],
)
def test_invalid_ppo_configuration(values):
    with pytest.raises(ValueError):
        PPOConfig(**values)


def test_adapter_rejects_invalid_actions_and_controller_shape_mismatch():
    env, encoder = make_environment()
    wrapper = PPOTrackingEnv(env, encoder, config=small_config())
    wrapper.reset()
    for action in (np.ones(4), np.array([0, np.nan, 0]), np.full(3, 2)):
        with pytest.raises(ValueError):
            wrapper.step(action)
    mismatched_model = SimpleNamespace(
        observation_space=SimpleNamespace(shape=(1,)),
        action_space=SimpleNamespace(shape=(encoder.action_size,)),
    )
    with pytest.raises(ValueError, match="history"):
        PPOPolicyController(mismatched_model, encoder, small_config())
