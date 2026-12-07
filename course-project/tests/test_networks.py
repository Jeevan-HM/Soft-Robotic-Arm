import numpy as np
import pytest

torch = pytest.importorskip("torch")

from course_project.rl.networks import RecurrentActor, RecurrentCritic


def test_recurrent_network_shapes_and_finite_outputs() -> None:
    torch.manual_seed(3)
    actor = RecurrentActor(6, 4, hidden_dim=16)
    critic = RecurrentCritic(6, 4, hidden_dim=16)
    observations = torch.randn(5, 7, 6)
    actions, log_probability, means, actor_hidden = actor.sample(observations)
    q_values, critic_hidden = critic(observations, actions)

    assert actions.shape == (5, 7, 4)
    assert log_probability.shape == (5, 7, 1)
    assert means.shape == (5, 7, 4)
    assert actor_hidden.shape == (1, 5, 16)
    assert q_values.shape == (5, 7, 1)
    assert critic_hidden.shape == (1, 5, 16)
    assert torch.isfinite(actions).all()
    assert torch.isfinite(log_probability).all()
    assert torch.isfinite(q_values).all()
    assert torch.all(actions.abs() <= 1.0)


def test_deterministic_actor_and_hidden_reset() -> None:
    torch.manual_seed(4)
    actor = RecurrentActor(3, 2, hidden_dim=12)
    observations = torch.randn(2, 5, 3)
    initial = actor.initial_hidden(2)
    first, _, _, _ = actor.sample(observations, initial, deterministic=True)
    second, _, _, _ = actor.sample(observations, initial, deterministic=True)
    torch.testing.assert_close(first, second)

    observation = np.array([0.3, -0.2, 0.1], dtype=np.float32)
    first_step = actor.act(observation, deterministic=True, reset=True)
    actor.act(observation, deterministic=True)
    reset_step = actor.act(observation, deterministic=True, reset=True)
    np.testing.assert_allclose(first_step, reset_step, rtol=0.0, atol=0.0)

