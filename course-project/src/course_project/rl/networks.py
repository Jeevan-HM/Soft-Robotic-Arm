"""Recurrent neural networks used by the Soft Actor-Critic controller."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # PyTorch is an optional project dependency.
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR: ImportError | None = exc
else:
    _TORCH_IMPORT_ERROR = None


def require_torch() -> None:
    """Raise a useful error only when an RL neural-network feature is used."""

    if _TORCH_IMPORT_ERROR is not None:
        raise ImportError(
            "The recurrent SAC controller requires PyTorch. Install a PyTorch "
            "build appropriate for this machine before using course_project.rl."
        ) from _TORCH_IMPORT_ERROR


if nn is not None:

    class RecurrentActor(nn.Module):
        """GRU actor with a tanh-squashed diagonal Gaussian policy.

        All returned actions are normalized to ``[-1, 1]``.  The environment is
        responsible for mapping them to physical pressure commands and applying
        safety constraints.
        """

        def __init__(
            self,
            observation_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            *,
            log_std_min: float = -5.0,
            log_std_max: float = 2.0,
        ) -> None:
            super().__init__()
            if observation_dim <= 0 or action_dim <= 0 or hidden_dim <= 0:
                raise ValueError("network dimensions must be positive")
            if log_std_min >= log_std_max:
                raise ValueError("log_std_min must be smaller than log_std_max")
            self.observation_dim = int(observation_dim)
            self.action_dim = int(action_dim)
            self.hidden_dim = int(hidden_dim)
            self.log_std_min = float(log_std_min)
            self.log_std_max = float(log_std_max)

            self.input_layer = nn.Sequential(
                nn.Linear(self.observation_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )
            self.gru = nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
            self.mean_head = nn.Linear(self.hidden_dim, self.action_dim)
            self.log_std_head = nn.Linear(self.hidden_dim, self.action_dim)
            self._inference_hidden: Tensor | None = None
            self._initialize()

        def _initialize(self) -> None:
            for name, parameter in self.gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)
            nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
            nn.init.zeros_(self.mean_head.bias)
            nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
            nn.init.zeros_(self.log_std_head.bias)

        def initial_hidden(
            self,
            batch_size: int,
            *,
            device: torch.device | str | None = None,
        ) -> Tensor:
            if batch_size <= 0:
                raise ValueError("batch_size must be positive")
            parameter = next(self.parameters())
            return torch.zeros(
                1,
                batch_size,
                self.hidden_dim,
                device=parameter.device if device is None else device,
                dtype=parameter.dtype,
            )

        @staticmethod
        def _sequence(value: Tensor) -> tuple[Tensor, bool]:
            if value.ndim == 2:
                return value.unsqueeze(1), True
            if value.ndim != 3:
                raise ValueError("observations must have shape [B, O] or [B, T, O]")
            return value, False

        def forward(
            self, observations: Tensor, hidden: Tensor | None = None
        ) -> tuple[Tensor, Tensor, Tensor]:
            observations, squeeze_time = self._sequence(observations)
            if observations.shape[-1] != self.observation_dim:
                raise ValueError("observations have the wrong final dimension")
            features = self.input_layer(observations)
            recurrent, next_hidden = self.gru(features, hidden)
            mean = self.mean_head(recurrent)
            log_std = self.log_std_head(recurrent).clamp(
                self.log_std_min, self.log_std_max
            )
            if squeeze_time:
                mean = mean[:, 0]
                log_std = log_std[:, 0]
            return mean, log_std, next_hidden

        def sample(
            self,
            observations: Tensor,
            hidden: Tensor | None = None,
            *,
            deterministic: bool = False,
        ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
            """Return action, log probability, squashed mean, and next hidden."""

            mean, log_std, next_hidden = self(observations, hidden)
            if deterministic:
                pre_tanh = mean
            else:
                pre_tanh = mean + log_std.exp() * torch.randn_like(mean)
            action = torch.tanh(pre_tanh)
            # Stable equivalent of log(1 - tanh(x)^2).
            correction = 2.0 * (
                math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh)
            )
            normal_log_prob = -0.5 * (
                ((pre_tanh - mean) / log_std.exp()).square()
                + 2.0 * log_std
                + math.log(2.0 * math.pi)
            )
            log_probability = (normal_log_prob - correction).sum(
                dim=-1, keepdim=True
            )
            mean_action = torch.tanh(mean)
            return action, log_probability, mean_action, next_hidden

        def reset_hidden(self) -> None:
            """Forget state accumulated by :meth:`act` at an episode boundary."""

            self._inference_hidden = None

        def act(
            self,
            observation: Any,
            *,
            deterministic: bool = False,
            reset: bool = False,
        ) -> np.ndarray:
            """Run one stateful inference step and return a NumPy action."""

            if reset:
                self.reset_hidden()
            parameter = next(self.parameters())
            obs = torch.as_tensor(
                observation, device=parameter.device, dtype=parameter.dtype
            ).reshape(1, -1)
            if obs.shape[-1] != self.observation_dim:
                raise ValueError(
                    f"expected {self.observation_dim} observations, got {obs.shape[-1]}"
                )
            if (
                self._inference_hidden is not None
                and self._inference_hidden.device != parameter.device
            ):
                self.reset_hidden()
            with torch.no_grad():
                action, _, _, hidden = self.sample(
                    obs,
                    self._inference_hidden,
                    deterministic=deterministic,
                )
            self._inference_hidden = hidden.detach()
            return action[0].cpu().numpy().astype(np.float32, copy=False)


    class RecurrentCritic(nn.Module):
        """GRU Q-function over observation/action histories."""

        def __init__(
            self,
            observation_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
        ) -> None:
            super().__init__()
            if observation_dim <= 0 or action_dim <= 0 or hidden_dim <= 0:
                raise ValueError("network dimensions must be positive")
            self.observation_dim = int(observation_dim)
            self.action_dim = int(action_dim)
            self.hidden_dim = int(hidden_dim)
            input_dim = self.observation_dim + self.action_dim
            self.input_layer = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )
            self.gru = nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
            self.q_head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, 1),
            )
            self._initialize()

        def _initialize(self) -> None:
            for name, parameter in self.gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(parameter)
                elif "bias" in name:
                    nn.init.zeros_(parameter)
            last_layer = self.q_head[-1]
            assert isinstance(last_layer, nn.Linear)
            nn.init.orthogonal_(last_layer.weight, gain=0.01)
            nn.init.zeros_(last_layer.bias)

        def initial_hidden(
            self,
            batch_size: int,
            *,
            device: torch.device | str | None = None,
        ) -> Tensor:
            if batch_size <= 0:
                raise ValueError("batch_size must be positive")
            parameter = next(self.parameters())
            return torch.zeros(
                1,
                batch_size,
                self.hidden_dim,
                device=parameter.device if device is None else device,
                dtype=parameter.dtype,
            )

        def forward(
            self,
            observations: Tensor,
            actions: Tensor,
            hidden: Tensor | None = None,
        ) -> tuple[Tensor, Tensor]:
            squeeze_time = observations.ndim == 2
            if squeeze_time:
                observations = observations.unsqueeze(1)
                actions = actions.unsqueeze(1)
            if observations.ndim != 3 or actions.ndim != 3:
                raise ValueError("critic inputs must have [B, D] or [B, T, D] shape")
            if observations.shape[:2] != actions.shape[:2]:
                raise ValueError("observation and action sequence shapes do not match")
            if observations.shape[-1] != self.observation_dim:
                raise ValueError("observations have the wrong final dimension")
            if actions.shape[-1] != self.action_dim:
                raise ValueError("actions have the wrong final dimension")
            features = self.input_layer(torch.cat((observations, actions), dim=-1))
            recurrent, next_hidden = self.gru(features, hidden)
            q_value = self.q_head(recurrent)
            if squeeze_time:
                q_value = q_value[:, 0]
            return q_value, next_hidden


else:

    class RecurrentActor:  # pragma: no cover - exercised only without torch.
        def __init__(self, *_: Any, **__: Any) -> None:
            require_torch()


    class RecurrentCritic:  # pragma: no cover - exercised only without torch.
        def __init__(self, *_: Any, **__: Any) -> None:
            require_torch()


__all__ = ["RecurrentActor", "RecurrentCritic", "require_torch"]

