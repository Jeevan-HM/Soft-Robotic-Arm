"""Small environment-agnostic orchestration loop for recurrent SAC."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .replay import EpisodicSequenceReplay


@dataclass(frozen=True)
class TrainConfig:
    total_steps: int
    batch_size: int = 32
    random_steps: int = 1_000
    update_after: int = 1_000
    updates_per_step: int = 1
    update_every: int = 1
    max_episode_steps: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.total_steps <= 0 or self.batch_size <= 0:
            raise ValueError("total_steps and batch_size must be positive")
        if self.random_steps < 0 or self.update_after < 0:
            raise ValueError("random_steps and update_after must be nonnegative")
        if self.updates_per_step <= 0:
            raise ValueError("updates_per_step must be positive")
        if self.update_every <= 0:
            raise ValueError("update_every must be positive")
        if self.max_episode_steps is not None and self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive when provided")


@dataclass
class TrainingResult:
    total_steps: int = 0
    updates: int = 0
    episode_returns: list[float] = field(default_factory=list)
    episode_lengths: list[int] = field(default_factory=list)
    final_metrics: dict[str, float] = field(default_factory=dict)


def _reset_environment(environment: Any, seed: int | None) -> tuple[Any, dict[str, Any]]:
    try:
        result = environment.reset(seed=seed)
    except TypeError:
        result = environment.reset()
    if isinstance(result, tuple) and len(result) == 2:
        observation, info = result
        return observation, dict(info)
    return result, {}


def _step_environment(
    environment: Any, action: Any
) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    result = environment.step(action)
    try:
        values = tuple(result)
    except TypeError as exc:
        raise TypeError("environment.step must return or yield four or five values") from exc
    if len(values) == 5:
        observation, reward, terminated, truncated, info = values
    elif len(values) == 4:
        observation, reward, done, info = values
        terminated, truncated = bool(done), False
    else:
        raise ValueError("environment.step must return four or five values")
    return (
        observation,
        float(reward),
        bool(terminated),
        bool(truncated),
        dict(info),
    )


def train(
    agent: Any,
    environment: Any,
    replay: EpisodicSequenceReplay,
    config: TrainConfig,
    *,
    observation_encoder: Callable[[Any], Any] | None = None,
    action_adapter: Callable[[np.ndarray], Any] | None = None,
    callback: Callable[[str, dict[str, Any]], None] | None = None,
    on_step: Callable[[int, Any], None] | None = None,
) -> TrainingResult:
    """Train with any Gym-like environment exposing ``reset`` and ``step``.

    Replay deliberately stores the actor's normalized, unprojected action.  An
    ``action_adapter`` may map that action to physical units before ``step``;
    projection and safety remain environment responsibilities.  Likewise,
    ``observation_encoder`` can flatten and normalize a structured observation.
    ``on_step`` receives the step count and raw resulting observation for
    read-only monitoring; it must not mutate the environment or observation.
    """

    if replay.observation_dim != agent.config.observation_dim:
        raise ValueError("agent and replay observation dimensions differ")
    if replay.action_dim != agent.config.action_dim:
        raise ValueError("agent and replay action dimensions differ")
    if replay.has_open_episode:
        raise RuntimeError("training requires replay with no open episode")

    rng = np.random.default_rng(config.seed)
    raw_observation, reset_info = _reset_environment(environment, config.seed)
    encode = (
        (lambda value: np.asarray(value, dtype=np.float32).reshape(-1))
        if observation_encoder is None
        else observation_encoder
    )
    adapt_action = (lambda value: value) if action_adapter is None else action_adapter
    observation = np.asarray(encode(raw_observation), dtype=np.float32).reshape(-1)
    replay.begin_episode(observation)
    agent.reset_hidden()
    result = TrainingResult()
    episode_return = 0.0
    episode_length = 0
    if callback is not None:
        callback("reset", {"info": reset_info, "episode": 0})

    for local_step in range(config.total_steps):
        global_step = int(agent.environment_steps)
        if global_step < config.random_steps:
            # The actor recurrence depends on observations, so keep its hidden
            # state aligned even while a random action is used for exploration.
            agent.act(observation)
            action = rng.uniform(-1.0, 1.0, replay.action_dim).astype(np.float32)
        else:
            action = np.asarray(agent.act(observation), dtype=np.float32).reshape(-1)
        if action.shape != (replay.action_dim,):
            raise ValueError("agent returned an action with the wrong shape")
        action = np.clip(action, -1.0, 1.0).astype(np.float32, copy=False)

        environment_action = adapt_action(action.copy())
        raw_next_observation, reward, terminated, truncated, info = _step_environment(
            environment, environment_action
        )
        next_observation = np.asarray(encode(raw_next_observation), dtype=np.float32).reshape(-1)
        episode_length += 1
        episode_return += reward
        if (
            config.max_episode_steps is not None
            and episode_length >= config.max_episode_steps
            and not terminated
        ):
            truncated = True
        replay.append(
            action,
            reward,
            next_observation,
            terminated=terminated,
            truncated=truncated,
        )
        observation = next_observation
        agent.environment_steps += 1
        result.total_steps += 1
        if on_step is not None:
            on_step(int(agent.environment_steps), raw_next_observation)

        if (
            agent.environment_steps >= config.update_after
            and agent.environment_steps % config.update_every == 0
            and len(replay) > 0
        ):
            for _ in range(config.updates_per_step):
                batch = replay.sample(
                    config.batch_size,
                    burn_in=agent.config.burn_in,
                    unroll_length=agent.config.unroll_length,
                )
                result.final_metrics = agent.update(batch)
                result.updates += 1
                if callback is not None:
                    callback(
                        "update",
                        {
                            "step": agent.environment_steps,
                            "metrics": dict(result.final_metrics),
                        },
                    )

        if terminated or truncated:
            result.episode_returns.append(episode_return)
            result.episode_lengths.append(episode_length)
            if callback is not None:
                callback(
                    "episode",
                    {
                        "step": agent.environment_steps,
                        "return": episode_return,
                        "length": episode_length,
                        "terminated": terminated,
                        "truncated": truncated,
                        "info": info,
                    },
                )
            if local_step + 1 < config.total_steps:
                raw_observation, reset_info = _reset_environment(environment, None)
                observation = np.asarray(encode(raw_observation), dtype=np.float32).reshape(-1)
                replay.begin_episode(observation)
                agent.reset_hidden()
                episode_return = 0.0
                episode_length = 0

    # Treat stopping the training budget as a time-limit boundary so every
    # collected transition is sampleable and no sequence can cross a reset.
    if replay.has_open_episode:
        replay.end_episode(truncated=True)
        result.episode_returns.append(episode_return)
        result.episode_lengths.append(episode_length)
    return result


__all__ = ["TrainConfig", "TrainingResult", "train"]
