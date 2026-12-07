"""Independent numerical checks for recurrent SAC history and checkpointing."""

from __future__ import annotations

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from course_project.rl import EpisodicSequenceReplay, RecurrentSAC, RecurrentSACConfig
from course_project.rl.networks import RecurrentActor


def _config(**overrides) -> RecurrentSACConfig:
    values = {
        "observation_dim": 5,
        "action_dim": 3,
        "hidden_dim": 16,
        "burn_in": 3,
        "unroll_length": 5,
    }
    return RecurrentSACConfig(**(values | overrides))


def _replay() -> EpisodicSequenceReplay:
    rng = np.random.default_rng(77)
    replay = EpisodicSequenceReplay(5, 3, capacity=100, seed=91)
    for length in (2, 5, 11):
        replay.add_episode(
            rng.normal(size=(length + 1, 5)),
            rng.uniform(-1, 1, size=(length, 3)),
            rng.normal(size=length),
            truncated=np.arange(length) == length - 1,
        )
    return replay


def _assert_same_parameters(first: RecurrentSAC, second: RecurrentSAC) -> None:
    for name in (
        "actor",
        "critic1",
        "critic2",
        "target_critic1",
        "target_critic2",
    ):
        first_state = getattr(first, name).state_dict()
        second_state = getattr(second, name).state_dict()
        assert first_state.keys() == second_state.keys()
        for key in first_state:
            torch.testing.assert_close(first_state[key], second_state[key], rtol=0, atol=0)
    torch.testing.assert_close(first.log_alpha, second.log_alpha, rtol=0, atol=0)


def test_padding_cannot_change_losses_or_parameter_updates() -> None:
    torch.manual_seed(401)
    agent = RecurrentSAC(_config())
    other = copy.deepcopy(agent)
    batch = _replay().sample(8, burn_in=3, unroll_length=5)
    changed = copy.deepcopy(batch)
    invalid = changed.valid_mask[..., 0] == 0
    assert invalid.any(), "the diagnostic must actually exercise padding"
    rng = np.random.default_rng(98)
    for array in (changed.observations, changed.next_observations, changed.actions):
        array[invalid] = rng.uniform(-100, 100, size=array[invalid].shape)
    changed.rewards[changed.valid_mask == 0] = 133
    changed.terminated[changed.valid_mask == 0] = 1

    random_state = torch.get_rng_state()
    expected = agent.update(batch)
    torch.set_rng_state(random_state)
    actual = other.update(changed)

    assert actual == expected
    _assert_same_parameters(agent, other)


def test_target_matches_independently_reconstructed_history() -> None:
    torch.manual_seed(402)
    agent = RecurrentSAC(_config())
    batch = _replay().sample(5, burn_in=3, unroll_length=5)
    data = agent._tensor_batch(batch)
    random_state = torch.get_rng_state()
    actual = agent._target_values(
        data["observations"],
        data["actions"],
        data["rewards"],
        data["next_observations"],
        data["terminated"],
        data["valid_mask"],
        batch.burn_in,
    )
    torch.set_rng_state(random_state)
    expected = []
    with torch.no_grad():
        for step in range(batch.burn_in, batch.sequence_length):
            actor_hidden = agent.actor.initial_hidden(batch.batch_size)
            hidden1 = agent.target_critic1.initial_hidden(batch.batch_size)
            hidden2 = agent.target_critic2.initial_hidden(batch.batch_size)
            # Rebuild the entire available real history from scratch for every
            # target, independently of SAC's rolling hidden-state implementation.
            for prefix in range(step + 1):
                valid = data["valid_mask"][:, prefix].reshape(1, batch.batch_size, 1).bool()
                _, _, candidate = agent.actor(data["observations"][:, prefix], actor_hidden)
                actor_hidden = torch.where(valid, candidate, actor_hidden)
                _, candidate1 = agent.target_critic1(
                    data["observations"][:, prefix],
                    data["actions"][:, prefix],
                    hidden1,
                )
                _, candidate2 = agent.target_critic2(
                    data["observations"][:, prefix],
                    data["actions"][:, prefix],
                    hidden2,
                )
                hidden1 = torch.where(valid, candidate1, hidden1)
                hidden2 = torch.where(valid, candidate2, hidden2)

            next_action, log_probability, _, _ = agent.actor.sample(
                data["next_observations"][:, step], actor_hidden
            )
            q1, _ = agent.target_critic1(data["next_observations"][:, step], next_action, hidden1)
            q2, _ = agent.target_critic2(data["next_observations"][:, step], next_action, hidden2)
            soft_next_value = torch.minimum(q1, q2) - agent.alpha * log_probability
            expected.append(
                data["rewards"][:, step]
                + agent.config.gamma * (1 - data["terminated"][:, step]) * soft_next_value
            )

    torch.testing.assert_close(actual, torch.stack(expected, dim=1), rtol=0, atol=0)


def test_terminal_stops_bootstrap_but_time_limit_preserves_it() -> None:
    torch.manual_seed(403)
    agent = RecurrentSAC(_config())
    batch = _replay().sample(8, burn_in=3, unroll_length=5)
    data = agent._tensor_batch(batch)
    assert np.any(batch.truncated[:, batch.burn_in :] == 1)

    def targets(terminated):
        return agent._target_values(
            data["observations"],
            data["actions"],
            data["rewards"],
            data["next_observations"],
            terminated,
            data["valid_mask"],
            batch.burn_in,
        )

    terminal = targets(torch.ones_like(data["terminated"]))
    rewards = data["rewards"][:, batch.burn_in :]
    torch.testing.assert_close(terminal, rewards, rtol=0, atol=0)
    truncated = targets(data["terminated"])
    time_limits = torch.as_tensor(batch.truncated[:, batch.burn_in :], dtype=torch.bool)
    assert torch.any(torch.abs(truncated[time_limits] - rewards[time_limits]) > 1e-5)


def test_checkpoint_reproduces_next_stochastic_update(tmp_path) -> None:
    torch.manual_seed(404)
    agent = RecurrentSAC(_config())
    replay = _replay()
    for _ in range(3):
        agent.update(replay.sample(4, burn_in=3, unroll_length=5))
    agent.environment_steps = 42
    checkpoint = tmp_path / "continuation.pt"
    agent.save_checkpoint(checkpoint, replay=replay)

    expected_batch = replay.sample(4, burn_in=3, unroll_length=5)
    expected_metrics = agent.update(expected_batch)
    restored = RecurrentSAC(_config())
    restored_replay = EpisodicSequenceReplay(5, 3, capacity=100, seed=123)
    restored.load_checkpoint(checkpoint, replay=restored_replay)
    actual_batch = restored_replay.sample(4, burn_in=3, unroll_length=5)
    for field in (
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "terminated",
        "truncated",
        "valid_mask",
        "loss_mask",
        "learning_starts",
    ):
        np.testing.assert_array_equal(getattr(expected_batch, field), getattr(actual_batch, field))
    actual_metrics = restored.update(actual_batch)

    assert actual_metrics == expected_metrics
    assert restored.update_steps == agent.update_steps
    assert restored.environment_steps == agent.environment_steps
    _assert_same_parameters(agent, restored)


def test_squashed_gaussian_log_probability_matches_jacobian() -> None:
    torch.manual_seed(405)
    actor = RecurrentActor(5, 3, hidden_dim=16)
    observations = torch.randn(4, 7, 5)
    random_state = torch.get_rng_state()
    _, actual, _, _ = actor.sample(observations)
    torch.set_rng_state(random_state)
    mean, log_std, _ = actor(observations)
    pre_tanh = mean + log_std.exp() * torch.randn_like(mean)
    independent = (
        torch.distributions.Normal(mean, log_std.exp()).log_prob(pre_tanh)
        - torch.log(1 - torch.tanh(pre_tanh).square())
    ).sum(-1, keepdim=True)
    torch.testing.assert_close(actual, independent, rtol=1e-5, atol=2e-5)


@pytest.mark.xfail(
    strict=True,
    reason="Known P2: checkpoint loading validates dimensions but not SAC settings",
)
def test_checkpoint_should_reject_incompatible_learning_configuration(tmp_path) -> None:
    torch.manual_seed(406)
    saved = RecurrentSAC(_config(gamma=0.997, target_entropy=-3))
    checkpoint = tmp_path / "incompatible.pt"
    saved.save_checkpoint(checkpoint)
    changed = RecurrentSAC(_config(gamma=0.1, target_entropy=999))
    with pytest.raises(ValueError, match="config|gamma|entropy"):
        changed.load_checkpoint(checkpoint)
