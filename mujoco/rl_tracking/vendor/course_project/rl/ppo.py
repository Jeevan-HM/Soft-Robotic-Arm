"""Stable-Baselines3 PPO with the project's existing pressure/safety contract.

This optional module is imported only by PPO training and evaluation. The
policy uses a past-only observation history rather than a recurrent network.
The underlying simulator still runs at its configured control frequency, and
projection, slew limits, and safety remain responsibilities of that simulator.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, ClassVar
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

try:
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.buffers import RolloutBuffer
except ImportError as exc:  # pragma: no cover - installation boundary.
    raise ImportError(
        "PPO requires the training dependencies; run `uv sync --extra train`."
    ) from exc

from course_project.encoding import PolicyObservationEncoder

from .devices import resolve_device
from .train import TrainingResult, _reset_environment, _step_environment

EventCallback = Callable[[str, dict[str, Any]], None]
StepCallback = Callable[[int, Any], None]


def _gym_info(info: Mapping[str, Any]) -> dict[str, Any]:
    # Gymnasium's reproducibility checker compares nested values. Dataclasses
    # containing arrays have ambiguous Python equality, unlike nested dicts.
    return {
        key: asdict(value) if is_dataclass(value) and not isinstance(value, type) else value
        for key, value in info.items()
    }


@dataclass(frozen=True, slots=True)
class PPOConfig:
    rollout_steps: int = 2_048
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.997
    gae_lambda: float = 0.995
    clip_range: float = 0.2
    entropy_coef: float = 0.0
    hidden_dim: int = 128
    history_steps: int = 16
    history_stride: int = 10
    use_sde: bool = True
    sde_sample_freq: int = 50
    log_std_init: float = -1.0
    device: str = "auto"
    seed: int = 0

    def __post_init__(self) -> None:
        for name in (
            "rollout_steps",
            "batch_size",
            "epochs",
            "hidden_dim",
            "history_steps",
            "history_stride",
            "sde_sample_freq",
        ):
            value = getattr(self, name)
            minimum = 2 if name in ("rollout_steps", "batch_size") else 1
            if isinstance(value, bool) or int(value) != value or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.batch_size > self.rollout_steps:
            raise ValueError("batch_size cannot exceed rollout_steps")
        for name in ("learning_rate", "clip_range"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("gamma", "gae_lambda"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not np.isfinite(self.entropy_coef) or self.entropy_coef < 0:
            raise ValueError("entropy_coef must be nonnegative and finite")
        if not np.isfinite(self.log_std_init):
            raise ValueError("log_std_init must be finite")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty device name")


class ObservationHistory:
    """Oldest-to-newest history sampled at fixed control-step intervals.

    Missing past samples are filled with the initial observation, never with
    future observations or observations from the preceding episode. With
    history_steps=16, stride=10 at 100 Hz the window spans 1.5 simulated seconds.
    """

    def __init__(
        self,
        encoder: PolicyObservationEncoder,
        history_steps: int = 16,
        history_stride: int = 10,
    ) -> None:
        if history_steps < 1 or history_stride < 1:
            raise ValueError("history_steps and history_stride must be positive")
        self.encoder = encoder
        self.history_steps = int(history_steps)
        self.history_stride = int(history_stride)
        self.capacity = (self.history_steps - 1) * self.history_stride + 1
        self._frames: deque[NDArray[np.float32]] = deque(maxlen=self.capacity)
        self._initial: NDArray[np.float32] | None = None

    @property
    def observation_dim(self) -> int:
        return self.history_steps * self.encoder.observation_dim

    def manifest(self) -> dict[str, Any]:
        return {
            "history_steps": self.history_steps,
            "history_stride": self.history_stride,
            "order": "oldest_to_newest",
            "padding": "repeat_episode_initial_observation",
            "observation_dim": self.observation_dim,
        }

    def clear(self) -> None:
        self._frames.clear()
        self._initial = None

    def reset(self, observation: Any) -> NDArray[np.float32]:
        self.clear()
        self._initial = np.asarray(self.encoder.encode(observation), dtype=np.float32).copy()
        self._frames.append(self._initial.copy())
        return self._stack()

    def append(self, observation: Any) -> NDArray[np.float32]:
        if self._initial is None:
            return self.reset(observation)
        self._frames.append(np.asarray(self.encoder.encode(observation), dtype=np.float32).copy())
        return self._stack()

    def _stack(self) -> NDArray[np.float32]:
        if self._initial is None:
            raise RuntimeError("observation history has not been initialized")
        frames = list(self._frames)
        indices = [
            len(frames) - 1 - offset * self.history_stride
            for offset in range(self.history_steps - 1, -1, -1)
        ]
        return np.concatenate(
            [self._initial if index < 0 else frames[index] for index in indices]
        ).astype(np.float32, copy=False)


class PPOTrackingEnv(gym.Env):
    """Gymnasium bridge; normalized actions remain absolute pressure requests."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        environment: Any,
        encoder: PolicyObservationEncoder,
        *,
        config: PPOConfig | None = None,
        callback: EventCallback | None = None,
        on_step: StepCallback | None = None,
    ) -> None:
        super().__init__()
        self.environment = environment
        self.encoder = encoder
        self.config = config or PPOConfig()
        self.history = ObservationHistory(
            encoder, self.config.history_steps, self.config.history_stride
        )
        if environment.action_size != encoder.action_size:
            raise ValueError("environment and encoder action dimensions differ")
        self.action_space = spaces.Box(-1.0, 1.0, (encoder.action_size,), dtype=np.float32)
        limit = float(encoder.config.normalized_clip)
        self.observation_space = spaces.Box(
            -limit, limit, (self.history.observation_dim,), dtype=np.float32
        )
        self.callback = callback
        self.on_step = on_step
        self.result = TrainingResult()
        self.episode_return = 0.0
        self.episode_length = 0
        self.last_info: dict[str, Any] = {}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        observation, info = _reset_environment(self.environment, seed)
        self.episode_return = 0.0
        self.episode_length = 0
        info = _gym_info(info)
        self.last_info = info
        if self.callback is not None:
            self.callback("reset", {"info": info, "episode": len(self.result.episode_lengths)})
        return self.history.reset(observation), info

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        normalized = np.asarray(action, dtype=np.float32)
        if normalized.shape != self.action_space.shape or not np.all(np.isfinite(normalized)):
            raise ValueError("PPO action must have the configured shape and finite values")
        if np.any(normalized < -1.000001) or np.any(normalized > 1.000001):
            raise ValueError("PPO action must lie in [-1, 1]")
        pressure = self.encoder.denormalize_action(np.clip(normalized, -1.0, 1.0))
        observation, reward, terminated, truncated, info = _step_environment(
            self.environment, pressure
        )
        info = _gym_info(info)
        encoded = self.history.append(observation)
        self.result.total_steps += 1
        self.episode_length += 1
        self.episode_return += reward
        self.last_info = info
        # Deliver the terminal observation before DummyVecEnv can reset it.
        if self.on_step is not None:
            self.on_step(self.result.total_steps, observation)
        if terminated or truncated:
            self.result.episode_returns.append(self.episode_return)
            self.result.episode_lengths.append(self.episode_length)
            if self.callback is not None:
                self.callback(
                    "episode",
                    {
                        "step": self.result.total_steps,
                        "return": self.episode_return,
                        "length": self.episode_length,
                        "terminated": terminated,
                        "truncated": truncated,
                        "info": info,
                    },
                )
            self.episode_length = 0
            self.episode_return = 0.0
        return encoded, reward, terminated, truncated, info

    def finish(self) -> TrainingResult:
        """Include a final budget-limited partial episode exactly once."""
        if self.episode_length:
            self.result.episode_returns.append(self.episode_return)
            self.result.episode_lengths.append(self.episode_length)
            self.episode_length = 0
            self.episode_return = 0.0
        return self.result

    def close(self) -> None:
        self.environment.close()


class _ProjectPPO(PPO):
    """Small orchestration hooks around the official PPO implementation.

    No PPO objective or optimizer is replaced. Only the final rollout capacity
    is shortened to honor the requested step budget; SB3 computes its usual GAE
    bootstrap at this boundary. Update events are emitted after optimization,
    not at ``on_rollout_end`` (which occurs before optimization in SB3).
    """

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["_project_adapter", "_project_callback"]

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        remaining = self._total_timesteps - self.num_timesteps
        steps = min(n_rollout_steps, remaining)
        if steps != rollout_buffer.buffer_size:
            rollout_buffer = RolloutBuffer(
                steps,
                self.observation_space,
                self.action_space,
                device=self.device,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                n_envs=self.n_envs,
            )
            self.rollout_buffer = rollout_buffer
        return super().collect_rollouts(env, callback, rollout_buffer, steps)

    def train(self) -> None:
        previous_epochs = self._n_updates
        super().train()
        adapter = getattr(self, "_project_adapter", None)
        if adapter is None:
            return
        metrics = {
            key.removeprefix("train/"): float(value)
            for key, value in self.logger.name_to_value.items()
            if key.startswith("train/")
            and isinstance(value, (int, float, np.number))
            and np.isfinite(value)
        }
        metrics["optimization_epochs"] = float(self._n_updates - previous_epochs)
        adapter.result.updates += 1
        adapter.result.final_metrics = metrics
        if adapter.callback is not None:
            adapter.callback("update", {"step": self.num_timesteps, "metrics": dict(metrics)})


def train_ppo(
    environment: Any,
    encoder: PolicyObservationEncoder,
    total_steps: int,
    config: PPOConfig,
    *,
    callback: EventCallback | None = None,
    on_step: StepCallback | None = None,
) -> tuple[PPO, TrainingResult]:
    """Fresh PPO training; each reported update is one rollout optimization."""
    if isinstance(total_steps, bool) or int(total_steps) != total_steps or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    adapter = PPOTrackingEnv(
        environment, encoder, config=config, callback=callback, on_step=on_step
    )
    model = _ProjectPPO(
        "MlpPolicy",
        adapter,
        n_steps=config.rollout_steps,
        batch_size=config.batch_size,
        n_epochs=config.epochs,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.entropy_coef,
        use_sde=config.use_sde,
        sde_sample_freq=config.sde_sample_freq,
        policy_kwargs={
            "net_arch": {
                "pi": [config.hidden_dim, config.hidden_dim],
                "vf": [config.hidden_dim, config.hidden_dim],
            },
            "log_std_init": config.log_std_init,
            "squash_output": config.use_sde,
        },
        device=resolve_device(config.device),
        seed=config.seed,
        verbose=0,
    )
    model._project_adapter = adapter
    model.learn(total_timesteps=int(total_steps), log_interval=None)
    result = adapter.finish()
    if model.num_timesteps != result.total_steps or result.total_steps != total_steps:
        raise RuntimeError("PPO step accounting does not match the requested budget")
    return model, result


def save_ppo_checkpoint(model: PPO, path: str | Path, metadata: Mapping[str, Any]) -> Path:
    """Save one standard SB3 ZIP, including the deployment/training metadata."""
    destination = Path(path).expanduser().resolve()
    if destination.suffix.lower() != ".zip":
        raise ValueError("PPO checkpoints must use a .zip extension")
    if metadata.get("algorithm") != "ppo":
        raise ValueError("PPO checkpoint metadata must specify algorithm='ppo'")
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.course_project_metadata = dict(metadata)
    model.save(destination)
    return destination


def is_ppo_checkpoint(path: str | Path) -> bool:
    """Identify SB3's layout, not just ZIP format (PyTorch also saves ZIPs)."""
    try:
        with ZipFile(path) as archive:
            return {"data", "policy.pth", "_stable_baselines3_version"}.issubset(archive.namelist())
    except (BadZipFile, OSError):
        return False


def load_ppo_checkpoint(path: str | Path, *, device: str = "auto") -> tuple[PPO, dict[str, Any]]:
    """Load a trusted local checkpoint for frozen evaluation, without a plant."""
    model = PPO.load(Path(path).expanduser().resolve(), device=resolve_device(device))
    metadata = getattr(model, "course_project_metadata", None)
    if not isinstance(metadata, dict) or metadata.get("algorithm") != "ppo":
        raise ValueError("checkpoint does not contain this project's PPO metadata")
    return model, dict(metadata)


class PPOPolicyController:
    """Frozen deterministic PPO evaluation with exactly the training history."""

    def __init__(
        self,
        model: PPO,
        encoder: PolicyObservationEncoder,
        config: PPOConfig | None = None,
    ) -> None:
        if config is None:
            metadata = getattr(model, "course_project_metadata", {})
            config = PPOConfig(**metadata.get("ppo_config", {}))
        self.model = model
        self.encoder = encoder
        self.history = ObservationHistory(encoder, config.history_steps, config.history_stride)
        if model.observation_space.shape != (self.history.observation_dim,):
            raise ValueError("PPO model and observation-history dimensions differ")
        if model.action_space.shape != (encoder.action_size,):
            raise ValueError("PPO model and encoder action dimensions differ")

    def reset(self) -> None:
        self.history.clear()

    def compute(self, observation: Any) -> NDArray[np.float64]:
        encoded = self.history.append(observation)
        action, _ = self.model.predict(encoded, deterministic=True)
        return self.encoder.denormalize_action(np.asarray(action, dtype=np.float32))


__all__ = [
    "ObservationHistory",
    "PPOConfig",
    "PPOPolicyController",
    "PPOTrackingEnv",
    "is_ppo_checkpoint",
    "load_ppo_checkpoint",
    "save_ppo_checkpoint",
    "train_ppo",
]
