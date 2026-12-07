import numpy as np
import pytest

from course_project.rl.replay import EpisodicSequenceReplay


def _add_episode(buffer: EpisodicSequenceReplay, offset: float, length: int) -> None:
    observations = np.stack(
        [
            np.arange(offset + step, offset + step + buffer.observation_dim)
            for step in range(length + 1)
        ]
    ).astype(np.float32)
    actions = np.full((length, buffer.action_dim), offset / 100.0, np.float32)
    rewards = np.arange(length, dtype=np.float32)
    terminated = np.zeros(length, dtype=bool)
    terminated[-1] = True
    buffer.add_episode(
        observations,
        actions,
        rewards,
        terminated=terminated,
    )


def test_sampling_is_deterministic_and_never_crosses_episodes() -> None:
    first = EpisodicSequenceReplay(3, 2, capacity=100, seed=17)
    second = EpisodicSequenceReplay(3, 2, capacity=100, seed=17)
    for replay in (first, second):
        _add_episode(replay, 0.0, 4)
        _add_episode(replay, 100.0, 7)

    batch_a = first.sample(32, burn_in=3, unroll_length=5)
    batch_b = second.sample(32, burn_in=3, unroll_length=5)
    for field in (
        "observations",
        "actions",
        "rewards",
        "next_observations",
        "terminated",
        "valid_mask",
        "loss_mask",
        "episode_indices",
        "learning_starts",
    ):
        np.testing.assert_array_equal(getattr(batch_a, field), getattr(batch_b, field))

    valid = batch_a.valid_mask[..., 0].astype(bool)
    np.testing.assert_allclose(
        batch_a.next_observations[..., 0][valid]
        - batch_a.observations[..., 0][valid],
        1.0,
    )
    assert np.all(batch_a.loss_mask[:, : batch_a.burn_in] == 0.0)
    assert np.all(batch_a.loss_mask <= batch_a.valid_mask)
    # Every sequence belongs wholly to either the low-valued or high-valued episode.
    for row in range(batch_a.batch_size):
        values = batch_a.observations[row, valid[row], 0]
        assert np.all(values < 50.0) or np.all(values > 50.0)


def test_open_episode_is_not_sampled_and_roundtrips() -> None:
    replay = EpisodicSequenceReplay(2, 1, capacity=20, seed=9)
    replay.begin_episode([0.0, 1.0])
    replay.append([0.25], 1.0, [1.0, 2.0])
    assert len(replay) == 0
    assert replay.has_open_episode
    replay.append([0.5], 2.0, [2.0, 3.0], truncated=True)
    assert len(replay) == 2
    assert replay.num_episodes == 1

    restored = EpisodicSequenceReplay(2, 1, capacity=20, seed=100)
    restored.load_state_dict(replay.state_dict())
    assert restored.episode_lengths() == (2,)
    original_batch = replay.sample(4, burn_in=2, unroll_length=3)
    restored_batch = restored.sample(4, burn_in=2, unroll_length=3)
    np.testing.assert_array_equal(original_batch.actions, restored_batch.actions)
    np.testing.assert_array_equal(original_batch.loss_mask, restored_batch.loss_mask)


def test_left_and_right_padding_masks_are_explicit() -> None:
    replay = EpisodicSequenceReplay(1, 1, seed=2)
    replay.add_episode(
        np.arange(3, dtype=np.float32).reshape(-1, 1),
        np.zeros((2, 1), dtype=np.float32),
        np.ones(2, dtype=np.float32),
        truncated=[False, True],
    )
    batch = replay.sample(16, burn_in=4, unroll_length=5)
    assert batch.sequence_length == 9
    assert np.all(batch.valid_mask[:, :3] == 0.0)
    assert np.all(batch.loss_mask[:, :4] == 0.0)
    assert np.all(batch.loss_mask <= batch.valid_mask)
    assert np.all(batch.loss_mask.sum(axis=(1, 2)) >= 1.0)


def test_completed_episode_requires_one_final_boundary() -> None:
    replay = EpisodicSequenceReplay(1, 1, seed=3)
    observations = np.arange(4, dtype=np.float32).reshape(-1, 1)
    actions = np.zeros((3, 1), dtype=np.float32)
    rewards = np.zeros(3, dtype=np.float32)
    with pytest.raises(ValueError, match="end at a boundary"):
        replay.add_episode(observations, actions, rewards)
    with pytest.raises(ValueError, match="only at the final step"):
        replay.add_episode(
            observations,
            actions,
            rewards,
            terminated=[False, True, True],
        )
