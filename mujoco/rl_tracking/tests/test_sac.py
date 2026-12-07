from dataclasses import dataclass

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from course_project.rl import (
    EpisodicSequenceReplay,
    RecurrentSAC,
    RecurrentSACConfig,
    TrainConfig,
    train,
)


def _replay(seed: int = 5) -> EpisodicSequenceReplay:
    rng = np.random.default_rng(seed)
    replay = EpisodicSequenceReplay(5, 3, capacity=500, seed=seed)
    for length in (4, 9, 13):
        observations = rng.normal(size=(length + 1, 5)).astype(np.float32)
        actions = rng.uniform(-1.0, 1.0, size=(length, 3)).astype(np.float32)
        rewards = rng.normal(size=length).astype(np.float32)
        terminated = np.zeros(length, dtype=bool)
        terminated[-1] = True
        replay.add_episode(observations, actions, rewards, terminated=terminated)
    return replay


def _config() -> RecurrentSACConfig:
    return RecurrentSACConfig(
        observation_dim=5,
        action_dim=3,
        hidden_dim=16,
        burn_in=3,
        unroll_length=5,
        device="cpu",
    )


def test_update_has_finite_losses_and_independent_critics() -> None:
    torch.manual_seed(6)
    replay = _replay()
    agent = RecurrentSAC(_config())
    assert agent.critic1 is not agent.critic2
    assert agent.target_critic1 is not agent.target_critic2
    batch = replay.sample(6, burn_in=3, unroll_length=5)
    before = [parameter.detach().clone() for parameter in agent.actor.parameters()]
    metrics = agent.update(batch)
    assert agent.update_steps == 1
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["alpha"] > 0.0
    assert any(
        not torch.equal(old, new) for old, new in zip(before, agent.actor.parameters(), strict=True)
    )


def test_checkpoint_roundtrip_includes_optimizers_counters_and_replay(tmp_path) -> None:
    torch.manual_seed(7)
    replay = _replay()
    agent = RecurrentSAC(_config())
    agent.update(replay.sample(4, burn_in=3, unroll_length=5))
    agent.environment_steps = 123
    expected_action = agent.act(
        np.linspace(-1.0, 1.0, 5, dtype=np.float32),
        deterministic=True,
        reset=True,
    )
    checkpoint = tmp_path / "agent.pt"
    agent.save_checkpoint(checkpoint, replay=replay, extra={"tag": "roundtrip"})

    restored_agent = RecurrentSAC(_config())
    restored_replay = EpisodicSequenceReplay(5, 3, capacity=500, seed=99)
    extra = restored_agent.load_checkpoint(checkpoint, replay=restored_replay)
    actual_action = restored_agent.act(
        np.linspace(-1.0, 1.0, 5, dtype=np.float32),
        deterministic=True,
        reset=True,
    )
    assert extra == {"tag": "roundtrip"}
    assert restored_agent.update_steps == agent.update_steps
    assert restored_agent.environment_steps == 123
    assert len(restored_replay) == len(replay)
    np.testing.assert_allclose(expected_action, actual_action, rtol=0.0, atol=0.0)
    for expected, actual in zip(
        agent.actor.parameters(), restored_agent.actor.parameters(), strict=True
    ):
        torch.testing.assert_close(expected, actual)


@dataclass
class _StructuredObservation:
    values: np.ndarray


@dataclass
class _IterableStepResult:
    observation: _StructuredObservation
    reward: float
    terminated: bool
    truncated: bool
    info: dict

    def __iter__(self):
        yield self.observation
        yield self.reward
        yield self.terminated
        yield self.truncated
        yield self.info


class _TinyEnvironment:
    def __init__(self) -> None:
        self.steps = 0
        self.received_actions: list[np.ndarray] = []

    def reset(self, seed=None):
        self.steps = 0
        observation = _StructuredObservation(np.zeros(5, dtype=np.float32))
        return observation, {"seed": seed}

    def step(self, action):
        self.received_actions.append(np.asarray(action).copy())
        self.steps += 1
        observation = _StructuredObservation(np.full(5, self.steps / 10.0, dtype=np.float32))
        return _IterableStepResult(
            observation,
            -float(np.square(action).sum()),
            False,
            self.steps == 3,
            {},
        )


def test_training_loop_accepts_any_gym_like_environment() -> None:
    torch.manual_seed(8)
    environment = _TinyEnvironment()
    replay = EpisodicSequenceReplay(5, 3, capacity=100, seed=8)
    agent = RecurrentSAC(_config())
    result = train(
        agent,
        environment,
        replay,
        TrainConfig(
            total_steps=6,
            batch_size=2,
            random_steps=2,
            update_after=3,
            updates_per_step=1,
            seed=8,
        ),
        observation_encoder=lambda observation: observation.values,
        action_adapter=lambda action: 5.0 * (action + 1.0),
    )
    assert result.total_steps == 6
    assert result.updates > 0
    assert result.episode_lengths == [3, 3]
    assert len(environment.received_actions) == 6
    assert all(
        np.min(action) >= 0.0 and np.max(action) <= 10.0 for action in environment.received_actions
    )
    replay_batch = replay.sample(8, burn_in=3, unroll_length=5)
    replay_actions = replay_batch.actions[replay_batch.valid_mask[..., 0].astype(bool)]
    assert np.max(np.abs(replay_actions)) <= 1.0


def test_training_update_cadence_is_configurable() -> None:
    torch.manual_seed(9)
    environment = _TinyEnvironment()
    replay = EpisodicSequenceReplay(5, 3, capacity=100, seed=9)
    agent = RecurrentSAC(_config())
    result = train(
        agent,
        environment,
        replay,
        TrainConfig(
            total_steps=9,
            batch_size=2,
            random_steps=0,
            update_after=3,
            updates_per_step=1,
            update_every=3,
            seed=9,
        ),
        observation_encoder=lambda observation: observation.values,
    )
    assert result.updates == 3


def test_step_monitoring_preserves_training_and_observes_all_raw_steps() -> None:
    def run(monitored):
        torch.manual_seed(21)
        environment = _TinyEnvironment()
        replay = EpisodicSequenceReplay(5, 3, capacity=100, seed=21)
        agent = RecurrentSAC(_config())
        events = []
        observed = []
        result = train(
            agent,
            environment,
            replay,
            TrainConfig(
                total_steps=8,
                batch_size=2,
                random_steps=2,
                update_after=3,
                update_every=2,
                seed=21,
            ),
            observation_encoder=lambda observation: observation.values,
            callback=lambda event, payload: events.append((event, payload)),
            on_step=(lambda step, raw: observed.append((step, raw))) if monitored else None,
        )
        weights = {
            name: {
                key: value.detach().clone()
                for key, value in getattr(agent, name).state_dict().items()
            }
            for name in ("actor", "critic1", "critic2", "target_critic1", "target_critic2")
        }
        return result, environment, replay, agent, events, observed, weights

    plain = run(False)
    monitored = run(True)
    assert plain[0] == monitored[0]
    assert monitored[0].episode_lengths == [3, 3, 2]
    assert plain[4] == monitored[4]
    np.testing.assert_array_equal(plain[1].received_actions, monitored[1].received_actions)
    assert plain[3].environment_steps == monitored[3].environment_steps == 8
    assert plain[3].update_steps == monitored[3].update_steps
    assert [step for step, _ in monitored[5]] == list(range(1, 9))
    assert all(isinstance(raw, _StructuredObservation) for _, raw in monitored[5])
    np.testing.assert_allclose(
        [raw.values[0] for _, raw in monitored[5]], [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2]
    )
    for name, expected in plain[6].items():
        for key, value in expected.items():
            torch.testing.assert_close(value, monitored[6][name][key], rtol=0, atol=0)
    torch.testing.assert_close(plain[3].log_alpha, monitored[3].log_alpha, rtol=0, atol=0)
    expected_batch = plain[2].sample(4, burn_in=3, unroll_length=5)
    actual_batch = monitored[2].sample(4, burn_in=3, unroll_length=5)
    for name in ("observations", "actions", "rewards", "terminated", "truncated", "valid_mask"):
        np.testing.assert_array_equal(getattr(expected_batch, name), getattr(actual_batch, name))
