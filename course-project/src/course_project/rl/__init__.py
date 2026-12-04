"""PPO and recurrent Soft Actor-Critic tools for the simulated arm controller.

PyTorch remains optional for the base simulator package.  Replay utilities can
be imported without it; neural-network objects report a focused installation
error only when constructed.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .replay import EpisodicSequenceReplay, SequenceBatch
from .train import TrainConfig, TrainingResult, train

_EXPORTS = {
    "RecurrentActor": (".networks", "RecurrentActor"),
    "RecurrentCritic": (".networks", "RecurrentCritic"),
    "require_torch": (".networks", "require_torch"),
    "RecurrentSAC": (".sac", "RecurrentSAC"),
    "RecurrentSACConfig": (".sac", "RecurrentSACConfig"),
    "SACTrainer": (".sac", "SACTrainer"),
    "PPOConfig": (".ppo", "PPOConfig"),
    "PPOPolicyController": (".ppo", "PPOPolicyController"),
    "PPOTrackingEnv": (".ppo", "PPOTrackingEnv"),
    "ObservationHistory": (".ppo", "ObservationHistory"),
    "train_ppo": (".ppo", "train_ppo"),
    "resolve_device": (".devices", "resolve_device"),
}

__all__ = [
    "EpisodicSequenceReplay",
    "ObservationHistory",
    "PPOConfig",
    "PPOPolicyController",
    "PPOTrackingEnv",
    "RecurrentActor",
    "RecurrentCritic",
    "RecurrentSAC",
    "RecurrentSACConfig",
    "SACTrainer",
    "SequenceBatch",
    "TrainConfig",
    "TrainingResult",
    "require_torch",
    "resolve_device",
    "train",
    "train_ppo",
]


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *_EXPORTS))
