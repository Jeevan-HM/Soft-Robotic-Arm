"""A compact recurrent Soft Actor-Critic implementation."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .networks import RecurrentActor, RecurrentCritic, require_torch
from .replay import EpisodicSequenceReplay, SequenceBatch

try:
    import torch
    from torch import Tensor
except ImportError:  # Kept optional until a controller is instantiated.
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class RecurrentSACConfig:
    observation_dim: int
    action_dim: int
    hidden_dim: int = 128
    gamma: float = 0.997
    tau: float = 0.005
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4
    initial_alpha: float = 0.2
    target_entropy: float | None = None
    burn_in: int = 128
    unroll_length: int = 128
    gradient_clip_norm: float | None = 10.0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.observation_dim <= 0 or self.action_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("network dimensions must be positive")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in (0, 1]")
        if min(
            self.actor_learning_rate,
            self.critic_learning_rate,
            self.alpha_learning_rate,
            self.initial_alpha,
        ) <= 0.0:
            raise ValueError("learning rates and initial_alpha must be positive")
        if self.burn_in < 0 or self.unroll_length <= 0:
            raise ValueError("burn_in must be nonnegative and unroll_length positive")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive when provided")


if torch is not None:

    class RecurrentSAC:
        """Recurrent SAC learner with twin critics and learned temperature."""

        def __init__(self, config: RecurrentSACConfig) -> None:
            self.config = config
            self.device = torch.device(config.device)
            self.actor = RecurrentActor(
                config.observation_dim, config.action_dim, config.hidden_dim
            ).to(self.device)
            self.critic1 = RecurrentCritic(
                config.observation_dim, config.action_dim, config.hidden_dim
            ).to(self.device)
            self.critic2 = RecurrentCritic(
                config.observation_dim, config.action_dim, config.hidden_dim
            ).to(self.device)
            self.target_critic1 = copy.deepcopy(self.critic1).to(self.device)
            self.target_critic2 = copy.deepcopy(self.critic2).to(self.device)
            for target in (self.target_critic1, self.target_critic2):
                target.requires_grad_(False)

            self.actor_optimizer = torch.optim.Adam(
                self.actor.parameters(), lr=config.actor_learning_rate
            )
            self.critic1_optimizer = torch.optim.Adam(
                self.critic1.parameters(), lr=config.critic_learning_rate
            )
            self.critic2_optimizer = torch.optim.Adam(
                self.critic2.parameters(), lr=config.critic_learning_rate
            )
            self.log_alpha = torch.nn.Parameter(
                torch.tensor(
                    np.log(config.initial_alpha),
                    dtype=torch.float32,
                    device=self.device,
                )
            )
            self.alpha_optimizer = torch.optim.Adam(
                [self.log_alpha], lr=config.alpha_learning_rate
            )
            self.target_entropy = float(
                -config.action_dim
                if config.target_entropy is None
                else config.target_entropy
            )
            self.update_steps = 0
            self.environment_steps = 0

        @property
        def alpha(self) -> Tensor:
            return self.log_alpha.exp()

        def reset_hidden(self) -> None:
            self.actor.reset_hidden()

        def act(
            self,
            observation: Any,
            *,
            deterministic: bool = False,
            reset: bool = False,
        ) -> np.ndarray:
            return self.actor.act(
                observation, deterministic=deterministic, reset=reset
            )

        @staticmethod
        def _masked_hidden(
            previous: Tensor, candidate: Tensor, valid: Tensor
        ) -> Tensor:
            condition = valid.reshape(1, valid.shape[0], 1).bool()
            return torch.where(condition, candidate, previous)

        def _burn_actor(
            self, observations: Tensor, valid: Tensor, burn_in: int
        ) -> Tensor:
            hidden = self.actor.initial_hidden(observations.shape[0])
            with torch.no_grad():
                for step in range(burn_in):
                    _, _, candidate = self.actor(observations[:, step], hidden)
                    hidden = self._masked_hidden(
                        hidden, candidate, valid[:, step]
                    )
            return hidden.detach()

        def _burn_critic(
            self,
            critic: RecurrentCritic,
            observations: Tensor,
            actions: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> Tensor:
            hidden = critic.initial_hidden(observations.shape[0])
            with torch.no_grad():
                for step in range(burn_in):
                    _, candidate = critic(
                        observations[:, step], actions[:, step], hidden
                    )
                    hidden = self._masked_hidden(
                        hidden, candidate, valid[:, step]
                    )
            return hidden.detach()

        def _tensor_batch(self, batch: SequenceBatch) -> dict[str, Tensor]:
            if batch.burn_in < 0 or batch.burn_in >= batch.sequence_length:
                raise ValueError("batch has an invalid burn-in boundary")
            if batch.actions.shape[-1] != self.config.action_dim:
                raise ValueError("batch action dimension does not match the agent")
            if batch.observations.shape[-1] != self.config.observation_dim:
                raise ValueError("batch observation dimension does not match the agent")
            tensors = {
                "observations": torch.as_tensor(
                    batch.observations, dtype=torch.float32, device=self.device
                ),
                "actions": torch.as_tensor(
                    batch.actions, dtype=torch.float32, device=self.device
                ),
                "rewards": torch.as_tensor(
                    batch.rewards, dtype=torch.float32, device=self.device
                ),
                "next_observations": torch.as_tensor(
                    batch.next_observations,
                    dtype=torch.float32,
                    device=self.device,
                ),
                "terminated": torch.as_tensor(
                    batch.terminated, dtype=torch.float32, device=self.device
                ),
                "valid_mask": torch.as_tensor(
                    batch.valid_mask, dtype=torch.float32, device=self.device
                ),
                "loss_mask": torch.as_tensor(
                    batch.loss_mask, dtype=torch.float32, device=self.device
                ),
            }
            if float(tensors["loss_mask"].sum().item()) <= 0.0:
                raise ValueError("batch does not contain any learning transitions")
            return tensors

        @staticmethod
        def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
            return (values * mask).sum() / mask.sum().clamp_min(1.0)

        def _target_values(
            self,
            observations: Tensor,
            actions: Tensor,
            rewards: Tensor,
            next_observations: Tensor,
            terminated: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> Tensor:
            actor_hidden = self._burn_actor(observations, valid, burn_in)
            critic1_hidden = self._burn_critic(
                self.target_critic1,
                observations,
                actions,
                valid,
                burn_in,
            )
            critic2_hidden = self._burn_critic(
                self.target_critic2,
                observations,
                actions,
                valid,
                burn_in,
            )
            targets: list[Tensor] = []
            with torch.no_grad():
                for step in range(burn_in, actions.shape[1]):
                    step_valid = valid[:, step]
                    _, _, actor_candidate = self.actor(
                        observations[:, step], actor_hidden
                    )
                    actor_after_current = self._masked_hidden(
                        actor_hidden, actor_candidate, step_valid
                    )
                    next_action, next_log_probability, _, _ = self.actor.sample(
                        next_observations[:, step], actor_after_current
                    )

                    _, critic1_candidate = self.target_critic1(
                        observations[:, step], actions[:, step], critic1_hidden
                    )
                    _, critic2_candidate = self.target_critic2(
                        observations[:, step], actions[:, step], critic2_hidden
                    )
                    critic1_after_current = self._masked_hidden(
                        critic1_hidden, critic1_candidate, step_valid
                    )
                    critic2_after_current = self._masked_hidden(
                        critic2_hidden, critic2_candidate, step_valid
                    )
                    next_q1, _ = self.target_critic1(
                        next_observations[:, step],
                        next_action,
                        critic1_after_current,
                    )
                    next_q2, _ = self.target_critic2(
                        next_observations[:, step],
                        next_action,
                        critic2_after_current,
                    )
                    next_q = torch.minimum(next_q1, next_q2)
                    entropy_adjusted = next_q - self.alpha.detach() * next_log_probability
                    targets.append(
                        rewards[:, step]
                        + self.config.gamma
                        * (1.0 - terminated[:, step])
                        * entropy_adjusted
                    )
                    actor_hidden = actor_after_current
                    critic1_hidden = critic1_after_current
                    critic2_hidden = critic2_after_current
            return torch.stack(targets, dim=1)

        def _critic_values(
            self,
            critic: RecurrentCritic,
            observations: Tensor,
            actions: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> Tensor:
            hidden = self._burn_critic(
                critic, observations, actions, valid, burn_in
            )
            values: list[Tensor] = []
            for step in range(burn_in, actions.shape[1]):
                value, candidate = critic(
                    observations[:, step], actions[:, step], hidden
                )
                hidden = self._masked_hidden(hidden, candidate, valid[:, step])
                values.append(value)
            return torch.stack(values, dim=1)

        def _policy_values(
            self,
            observations: Tensor,
            actions: Tensor,
            valid: Tensor,
            burn_in: int,
        ) -> tuple[Tensor, Tensor]:
            actor_hidden = self._burn_actor(observations, valid, burn_in)
            critic1_hidden = self._burn_critic(
                self.critic1, observations, actions, valid, burn_in
            )
            critic2_hidden = self._burn_critic(
                self.critic2, observations, actions, valid, burn_in
            )
            log_probabilities: list[Tensor] = []
            q_values: list[Tensor] = []
            for step in range(burn_in, actions.shape[1]):
                step_valid = valid[:, step]
                policy_action, log_probability, _, actor_candidate = self.actor.sample(
                    observations[:, step], actor_hidden
                )
                q1, _ = self.critic1(
                    observations[:, step], policy_action, critic1_hidden
                )
                q2, _ = self.critic2(
                    observations[:, step], policy_action, critic2_hidden
                )
                q_values.append(torch.minimum(q1, q2))
                log_probabilities.append(log_probability)
                actor_hidden = self._masked_hidden(
                    actor_hidden, actor_candidate, step_valid
                )
                # Advance critic memory with the replay action, not the newly
                # sampled policy action.  This preserves the sampled history.
                with torch.no_grad():
                    _, critic1_candidate = self.critic1(
                        observations[:, step], actions[:, step], critic1_hidden
                    )
                    _, critic2_candidate = self.critic2(
                        observations[:, step], actions[:, step], critic2_hidden
                    )
                    critic1_hidden = self._masked_hidden(
                        critic1_hidden, critic1_candidate, step_valid
                    )
                    critic2_hidden = self._masked_hidden(
                        critic2_hidden, critic2_candidate, step_valid
                    )
            return (
                torch.stack(q_values, dim=1),
                torch.stack(log_probabilities, dim=1),
            )

        def update(self, batch: SequenceBatch) -> dict[str, float]:
            """Perform one SAC update; burn-in and padding never enter losses."""

            data = self._tensor_batch(batch)
            observations = data["observations"]
            actions = data["actions"]
            valid = data["valid_mask"]
            burn_in = batch.burn_in
            loss_mask = data["loss_mask"][:, burn_in:]

            target = self._target_values(
                observations,
                actions,
                data["rewards"],
                data["next_observations"],
                data["terminated"],
                valid,
                burn_in,
            )
            q1 = self._critic_values(
                self.critic1, observations, actions, valid, burn_in
            )
            q2 = self._critic_values(
                self.critic2, observations, actions, valid, burn_in
            )
            critic1_loss = self._masked_mean((q1 - target).square(), loss_mask)
            critic2_loss = self._masked_mean((q2 - target).square(), loss_mask)
            self._optimizer_step(
                self.critic1_optimizer, critic1_loss, self.critic1.parameters()
            )
            self._optimizer_step(
                self.critic2_optimizer, critic2_loss, self.critic2.parameters()
            )

            self.critic1.requires_grad_(False)
            self.critic2.requires_grad_(False)
            try:
                policy_q, log_probability = self._policy_values(
                    observations, actions, valid, burn_in
                )
                actor_loss = self._masked_mean(
                    self.alpha.detach() * log_probability - policy_q,
                    loss_mask,
                )
                self._optimizer_step(
                    self.actor_optimizer, actor_loss, self.actor.parameters()
                )
            finally:
                self.critic1.requires_grad_(True)
                self.critic2.requires_grad_(True)

            alpha_loss = self._masked_mean(
                -self.log_alpha
                * (log_probability.detach() + self.target_entropy),
                loss_mask,
            )
            self._optimizer_step(
                self.alpha_optimizer, alpha_loss, [self.log_alpha]
            )
            self._polyak_update()
            self.update_steps += 1

            losses = {
                "critic1_loss": float(critic1_loss.detach().cpu()),
                "critic2_loss": float(critic2_loss.detach().cpu()),
                "actor_loss": float(actor_loss.detach().cpu()),
                "alpha_loss": float(alpha_loss.detach().cpu()),
                "alpha": float(self.alpha.detach().cpu()),
                "mean_q": float(
                    self._masked_mean(policy_q.detach(), loss_mask).cpu()
                ),
                "mean_log_probability": float(
                    self._masked_mean(log_probability.detach(), loss_mask).cpu()
                ),
            }
            if not all(np.isfinite(value) for value in losses.values()):
                raise FloatingPointError("SAC update produced a non-finite metric")
            return losses

        def _optimizer_step(
            self,
            optimizer: torch.optim.Optimizer,
            loss: Tensor,
            parameters: Any,
        ) -> None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    list(parameters), self.config.gradient_clip_norm
                )
            optimizer.step()

        @torch.no_grad()
        def _polyak_update(self) -> None:
            tau = self.config.tau
            pairs = (
                (self.critic1, self.target_critic1),
                (self.critic2, self.target_critic2),
            )
            for source, target in pairs:
                for source_parameter, target_parameter in zip(
                    source.parameters(), target.parameters(), strict=True
                ):
                    target_parameter.mul_(1.0 - tau).add_(
                        source_parameter, alpha=tau
                    )

        def checkpoint_state(
            self,
            *,
            replay: EpisodicSequenceReplay | None = None,
            extra: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            state: dict[str, Any] = {
                "version": 1,
                "config": asdict(self.config),
                "actor": self.actor.state_dict(),
                "critic1": self.critic1.state_dict(),
                "critic2": self.critic2.state_dict(),
                "target_critic1": self.target_critic1.state_dict(),
                "target_critic2": self.target_critic2.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic1_optimizer": self.critic1_optimizer.state_dict(),
                "critic2_optimizer": self.critic2_optimizer.state_dict(),
                "alpha_optimizer": self.alpha_optimizer.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "update_steps": self.update_steps,
                "environment_steps": self.environment_steps,
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                },
                "extra": {} if extra is None else extra,
            }
            if torch.cuda.is_available():
                state["rng"]["torch_cuda"] = torch.cuda.get_rng_state_all()
            if self.device.type == "mps" and torch.backends.mps.is_available():
                state["rng"]["torch_mps"] = torch.mps.get_rng_state().cpu()
            if replay is not None:
                state["replay"] = replay.state_dict()
            return state

        def save_checkpoint(
            self,
            path: str | Path,
            *,
            replay: EpisodicSequenceReplay | None = None,
            extra: dict[str, Any] | None = None,
        ) -> None:
            torch.save(
                self.checkpoint_state(replay=replay, extra=extra), Path(path)
            )

        def load_checkpoint(
            self,
            path: str | Path,
            *,
            replay: EpisodicSequenceReplay | None = None,
            restore_rng: bool = True,
        ) -> dict[str, Any]:
            try:
                state = torch.load(
                    Path(path), map_location=self.device, weights_only=False
                )
            except TypeError:  # PyTorch versions before weights_only was added.
                state = torch.load(Path(path), map_location=self.device)
            saved_config = state["config"]
            if int(saved_config["observation_dim"]) != self.config.observation_dim:
                raise ValueError("checkpoint observation dimension does not match")
            if int(saved_config["action_dim"]) != self.config.action_dim:
                raise ValueError("checkpoint action dimension does not match")
            if int(saved_config["hidden_dim"]) != self.config.hidden_dim:
                raise ValueError("checkpoint hidden dimension does not match")
            self.actor.load_state_dict(state["actor"])
            self.critic1.load_state_dict(state["critic1"])
            self.critic2.load_state_dict(state["critic2"])
            self.target_critic1.load_state_dict(state["target_critic1"])
            self.target_critic2.load_state_dict(state["target_critic2"])
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.critic1_optimizer.load_state_dict(state["critic1_optimizer"])
            self.critic2_optimizer.load_state_dict(state["critic2_optimizer"])
            self.log_alpha.data.copy_(state["log_alpha"].to(self.device))
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
            self._optimizers_to_device()
            self.update_steps = int(state["update_steps"])
            self.environment_steps = int(state["environment_steps"])
            self.reset_hidden()
            if replay is not None and "replay" in state:
                replay.load_state_dict(state["replay"])
            if restore_rng:
                rng = state.get("rng", {})
                if "python" in rng:
                    random.setstate(rng["python"])
                if "numpy" in rng:
                    np.random.set_state(rng["numpy"])
                if "torch" in rng:
                    torch.set_rng_state(rng["torch"].cpu())
                if "torch_cuda" in rng and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(
                        [state.cpu() for state in rng["torch_cuda"]]
                    )
                if "torch_mps" in rng and torch.backends.mps.is_available():
                    torch.mps.set_rng_state(rng["torch_mps"].cpu())
            return dict(state.get("extra", {}))

        def _optimizers_to_device(self) -> None:
            optimizers = (
                self.actor_optimizer,
                self.critic1_optimizer,
                self.critic2_optimizer,
                self.alpha_optimizer,
            )
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    device_step = group.get("capturable", False) or group.get(
                        "fused", False
                    )
                    for parameter in group["params"]:
                        state = optimizer.state.get(parameter, {})
                        for key, value in state.items():
                            if torch.is_tensor(value):
                                # Ordinary Adam deliberately keeps scalar step
                                # counters on CPU to avoid per-parameter device
                                # synchronization. Moments follow the parameter.
                                device = (
                                    "cpu"
                                    if key == "step" and not device_step
                                    else parameter.device
                                )
                                state[key] = value.to(device)


else:

    class RecurrentSAC:  # pragma: no cover - exercised only without torch.
        def __init__(self, *_: Any, **__: Any) -> None:
            require_torch()


SACTrainer = RecurrentSAC

__all__ = ["RecurrentSAC", "RecurrentSACConfig", "SACTrainer"]
