"""Episode-aware replay for recurrent reinforcement learning.

The buffer stores the normalized action produced by the policy.  Any pressure
mapping, rate limiting, or other safety projection belongs in the environment;
the replayed action must remain the action on which the policy was trained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SequenceBatch:
    """A padded batch with a fixed burn-in prefix and learning suffix."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid_mask: np.ndarray
    loss_mask: np.ndarray
    burn_in: int
    episode_indices: np.ndarray
    learning_starts: np.ndarray

    @property
    def dones(self) -> np.ndarray:
        return np.maximum(self.terminated, self.truncated)

    @property
    def batch_size(self) -> int:
        return int(self.actions.shape[0])

    @property
    def sequence_length(self) -> int:
        return int(self.actions.shape[1])


@dataclass
class _Episode:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])


class EpisodicSequenceReplay:
    """Replay complete episodes and sample sequences without crossing them.

    Samples are aligned so that learning always begins at ``burn_in``.  Missing
    history near the beginning of an episode is left padded and marked invalid;
    short learning suffixes are right padded in the same way.
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        capacity: int = 100_000,
        seed: int | None = 0,
        *,
        strict_continuity: bool = True,
    ) -> None:
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("observation_dim and action_dim must be positive")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.capacity = int(capacity)
        self.strict_continuity = bool(strict_continuity)
        self._episodes: list[_Episode] = []
        self._size = 0
        self._rng = np.random.default_rng(seed)
        self._current_observations: list[np.ndarray] | None = None
        self._current_actions: list[np.ndarray] = []
        self._current_rewards: list[float] = []
        self._current_terminated: list[bool] = []
        self._current_truncated: list[bool] = []

    def __len__(self) -> int:
        """Number of sampleable transitions in completed episodes."""

        return self._size

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def has_open_episode(self) -> bool:
        return self._current_observations is not None

    def _observation(self, value: Any) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (self.observation_dim,):
            raise ValueError(
                f"expected observation shape ({self.observation_dim},), "
                f"got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError("observations must be finite")
        return array.copy()

    def _action(self, value: Any) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (self.action_dim,):
            raise ValueError(
                f"expected action shape ({self.action_dim},), got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError("actions must be finite")
        if np.any(array < -1.00001) or np.any(array > 1.00001):
            raise ValueError("replay actions must be normalized to [-1, 1]")
        return array.copy()

    def begin_episode(self, initial_observation: Any) -> None:
        if self.has_open_episode:
            raise RuntimeError("an episode is already open")
        self._current_observations = [self._observation(initial_observation)]
        self._current_actions = []
        self._current_rewards = []
        self._current_terminated = []
        self._current_truncated = []

    def append(
        self,
        action: Any,
        reward: float,
        next_observation: Any,
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Append to the open episode and commit it when either flag is true."""

        if self._current_observations is None:
            raise RuntimeError("call begin_episode before append")
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            raise ValueError("reward must be finite")
        self._current_actions.append(self._action(action))
        self._current_rewards.append(reward_value)
        self._current_observations.append(self._observation(next_observation))
        self._current_terminated.append(bool(terminated))
        self._current_truncated.append(bool(truncated))
        if terminated or truncated:
            self._commit_current()

    def add(
        self,
        observation: Any,
        action: Any,
        reward: float,
        next_observation: Any,
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> None:
        """Convenience transition API that still enforces episode continuity."""

        observation_array = self._observation(observation)
        if self._current_observations is None:
            self.begin_episode(observation_array)
        elif self.strict_continuity and not np.allclose(
            observation_array,
            self._current_observations[-1],
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError("observation does not match the open episode state")
        self.append(
            action,
            reward,
            next_observation,
            terminated=terminated,
            truncated=truncated,
        )

    def end_episode(self, *, truncated: bool = True) -> None:
        """Commit an externally stopped episode, marking its final transition."""

        if self._current_observations is None:
            raise RuntimeError("there is no open episode")
        if not self._current_actions:
            self.discard_open_episode()
            return
        if not (self._current_terminated[-1] or self._current_truncated[-1]):
            if truncated:
                self._current_truncated[-1] = True
            else:
                self._current_terminated[-1] = True
        self._commit_current()

    def discard_open_episode(self) -> None:
        self._current_observations = None
        self._current_actions = []
        self._current_rewards = []
        self._current_terminated = []
        self._current_truncated = []

    def add_episode(
        self,
        observations: Any,
        actions: Any,
        rewards: Any,
        *,
        terminated: Any | None = None,
        truncated: Any | None = None,
    ) -> None:
        """Add an already collected episode.

        ``observations`` must contain one more item than the transition arrays.
        """

        obs = np.asarray(observations, dtype=np.float32)
        act = np.asarray(actions, dtype=np.float32)
        rew = np.asarray(rewards, dtype=np.float32).reshape(-1)
        if obs.ndim != 2 or obs.shape[1] != self.observation_dim:
            raise ValueError("observations have the wrong shape")
        if act.ndim != 2 or act.shape[1] != self.action_dim:
            raise ValueError("actions have the wrong shape")
        length = act.shape[0]
        if length == 0:
            raise ValueError("an episode must contain at least one transition")
        if obs.shape[0] != length + 1 or rew.shape != (length,):
            raise ValueError("episode arrays have inconsistent lengths")
        if not np.isfinite(obs).all() or not np.isfinite(act).all() or not np.isfinite(rew).all():
            raise ValueError("episode values must be finite")
        if np.any(act < -1.00001) or np.any(act > 1.00001):
            raise ValueError("replay actions must be normalized to [-1, 1]")
        term = self._flag_array(terminated, length)
        trunc = self._flag_array(truncated, length)
        self._store_episode(
            _Episode(obs.copy(), act.copy(), rew.copy(), term, trunc)
        )

    @staticmethod
    def _flag_array(value: Any | None, length: int) -> np.ndarray:
        if value is None:
            return np.zeros(length, dtype=np.bool_)
        array = np.asarray(value, dtype=np.bool_).reshape(-1)
        if array.shape != (length,):
            raise ValueError("termination flags have the wrong length")
        return array.copy()

    def _commit_current(self) -> None:
        assert self._current_observations is not None
        episode = _Episode(
            observations=np.stack(self._current_observations),
            actions=np.stack(self._current_actions),
            rewards=np.asarray(self._current_rewards, dtype=np.float32),
            terminated=np.asarray(self._current_terminated, dtype=np.bool_),
            truncated=np.asarray(self._current_truncated, dtype=np.bool_),
        )
        self.discard_open_episode()
        self._store_episode(episode)

    def _store_episode(self, episode: _Episode) -> None:
        if episode.observations.shape != (episode.length + 1, self.observation_dim):
            raise ValueError("episode observations have the wrong shape")
        if episode.actions.shape != (episode.length, self.action_dim):
            raise ValueError("episode actions have the wrong shape")
        expected_vector_shape = (episode.length,)
        if episode.rewards.shape != expected_vector_shape:
            raise ValueError("episode rewards have the wrong shape")
        if episode.terminated.shape != expected_vector_shape or (
            episode.truncated.shape != expected_vector_shape
        ):
            raise ValueError("episode boundary flags have the wrong shape")
        boundaries = episode.terminated | episode.truncated
        if not bool(boundaries[-1]):
            raise ValueError("a completed episode must end at a boundary")
        if bool(np.any(boundaries[:-1])):
            raise ValueError("episode boundary flags may appear only at the final step")
        if episode.length > self.capacity:
            start = episode.length - self.capacity
            episode = _Episode(
                observations=episode.observations[start:].copy(),
                actions=episode.actions[start:].copy(),
                rewards=episode.rewards[start:].copy(),
                terminated=episode.terminated[start:].copy(),
                truncated=episode.truncated[start:].copy(),
            )
        while self._episodes and self._size + episode.length > self.capacity:
            removed = self._episodes.pop(0)
            self._size -= removed.length
        self._episodes.append(episode)
        self._size += episode.length

    def sample(
        self,
        batch_size: int,
        *,
        burn_in: int,
        unroll_length: int,
    ) -> SequenceBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if burn_in < 0 or unroll_length <= 0:
            raise ValueError("burn_in must be nonnegative and unroll_length positive")
        if not self._episodes:
            raise RuntimeError("cannot sample before a complete episode is stored")

        total_length = burn_in + unroll_length
        obs = np.zeros(
            (batch_size, total_length, self.observation_dim), dtype=np.float32
        )
        next_obs = np.zeros_like(obs)
        actions = np.zeros(
            (batch_size, total_length, self.action_dim), dtype=np.float32
        )
        rewards = np.zeros((batch_size, total_length, 1), dtype=np.float32)
        terminated = np.zeros_like(rewards)
        truncated = np.zeros_like(rewards)
        valid_mask = np.zeros_like(rewards)
        loss_mask = np.zeros_like(rewards)

        cumulative = np.cumsum([episode.length for episode in self._episodes])
        flat_starts = self._rng.integers(0, self._size, size=batch_size)
        episode_indices = np.searchsorted(cumulative, flat_starts, side="right")
        previous = np.concatenate((np.zeros(1, dtype=cumulative.dtype), cumulative[:-1]))
        learning_starts = flat_starts - previous[episode_indices]

        for row, (episode_index, learning_start) in enumerate(
            zip(episode_indices, learning_starts, strict=True)
        ):
            episode = self._episodes[int(episode_index)]
            start = int(learning_start)
            history = min(burn_in, start)
            source_start = start - history
            source_end = min(episode.length, start + unroll_length)
            count = source_end - source_start
            destination_start = burn_in - history
            destination_end = destination_start + count
            source = slice(source_start, source_end)
            destination = slice(destination_start, destination_end)
            obs[row, destination] = episode.observations[source]
            next_obs[row, destination] = episode.observations[
                source_start + 1 : source_end + 1
            ]
            actions[row, destination] = episode.actions[source]
            rewards[row, destination, 0] = episode.rewards[source]
            terminated[row, destination, 0] = episode.terminated[source]
            truncated[row, destination, 0] = episode.truncated[source]
            valid_mask[row, destination, 0] = 1.0
            learning_count = source_end - start
            loss_mask[row, burn_in : burn_in + learning_count, 0] = 1.0

        return SequenceBatch(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            terminated=terminated,
            truncated=truncated,
            valid_mask=valid_mask,
            loss_mask=loss_mask,
            burn_in=burn_in,
            episode_indices=episode_indices.astype(np.int64),
            learning_starts=learning_starts.astype(np.int64),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return replay contents and sampler RNG for exact continuation."""

        return {
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "capacity": self.capacity,
            "strict_continuity": self.strict_continuity,
            "episodes": [
                {
                    "observations": episode.observations.copy(),
                    "actions": episode.actions.copy(),
                    "rewards": episode.rewards.copy(),
                    "terminated": episode.terminated.copy(),
                    "truncated": episode.truncated.copy(),
                }
                for episode in self._episodes
            ],
            "open_episode": None
            if self._current_observations is None
            else {
                "observations": np.stack(self._current_observations),
                "actions": np.asarray(self._current_actions, dtype=np.float32),
                "rewards": np.asarray(self._current_rewards, dtype=np.float32),
                "terminated": np.asarray(self._current_terminated, dtype=np.bool_),
                "truncated": np.asarray(self._current_truncated, dtype=np.bool_),
            },
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["observation_dim"]) != self.observation_dim:
            raise ValueError("replay observation dimension does not match")
        if int(state["action_dim"]) != self.action_dim:
            raise ValueError("replay action dimension does not match")
        self._episodes = []
        self._size = 0
        self.discard_open_episode()
        for item in state["episodes"]:
            self._store_episode(
                _Episode(
                    observations=np.asarray(item["observations"], dtype=np.float32),
                    actions=np.asarray(item["actions"], dtype=np.float32),
                    rewards=np.asarray(item["rewards"], dtype=np.float32),
                    terminated=np.asarray(item["terminated"], dtype=np.bool_),
                    truncated=np.asarray(item["truncated"], dtype=np.bool_),
                )
            )
        current = state.get("open_episode")
        if current is not None:
            current_obs = np.asarray(current["observations"], dtype=np.float32)
            self._current_observations = [row.copy() for row in current_obs]
            self._current_actions = [
                row.copy()
                for row in np.asarray(current["actions"], dtype=np.float32)
            ]
            self._current_rewards = list(
                np.asarray(current["rewards"], dtype=np.float32)
            )
            self._current_terminated = list(
                np.asarray(current["terminated"], dtype=np.bool_)
            )
            self._current_truncated = list(
                np.asarray(current["truncated"], dtype=np.bool_)
            )
        self._rng.bit_generator.state = state["rng_state"]

    def episode_lengths(self) -> tuple[int, ...]:
        return tuple(episode.length for episode in self._episodes)
