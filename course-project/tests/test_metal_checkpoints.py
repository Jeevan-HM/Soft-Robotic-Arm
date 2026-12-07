"""Portable checkpoint behavior and optional real Metal regression checks."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from course_project.rl import EpisodicSequenceReplay, RecurrentSAC, RecurrentSACConfig


def _agent(device: str = "cpu") -> RecurrentSAC:
    return RecurrentSAC(
        RecurrentSACConfig(
            observation_dim=5,
            action_dim=3,
            hidden_dim=8,
            burn_in=2,
            unroll_length=3,
            device=device,
        )
    )


def _unexpected_metal_call(*args, **kwargs):
    pytest.fail("CPU-only checkpoint must not query or initialize Metal RNG")


def test_cpu_checkpoint_needs_no_metal_backend(tmp_path, monkeypatch) -> None:
    agent = _agent()
    restored = _agent()
    monkeypatch.setattr(torch.backends.mps, "is_available", _unexpected_metal_call)
    monkeypatch.setattr(torch.mps, "get_rng_state", _unexpected_metal_call)
    monkeypatch.setattr(torch.mps, "set_rng_state", _unexpected_metal_call)
    assert "torch_mps" not in agent.checkpoint_state()["rng"]
    path = tmp_path / "cpu.pt"
    agent.save_checkpoint(path)
    restored.load_checkpoint(path)


def test_metal_rng_is_saved_and_restored_with_cpu_byte_state(tmp_path, monkeypatch) -> None:
    agent = _agent()
    restored = _agent()
    expected = torch.tensor([3, 5, 8, 13], dtype=torch.uint8)
    captured = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: expected.clone())
    monkeypatch.setattr(torch.mps, "set_rng_state", captured.append)
    # Mock the selected backend without allocating an actual Metal tensor.
    agent.device = torch.device("mps")
    path = tmp_path / "metal-rng.pt"
    agent.save_checkpoint(path)
    restored.load_checkpoint(path)

    assert len(captured) == 1
    assert captured[0].device.type == "cpu"
    assert captured[0].dtype == torch.uint8
    torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)


def test_metal_rng_checkpoint_loads_when_metal_is_unavailable(tmp_path, monkeypatch) -> None:
    agent = _agent()
    restored = _agent()
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: torch.tensor([1, 2], dtype=torch.uint8))
    agent.device = torch.device("mps")
    path = tmp_path / "portable.pt"
    agent.save_checkpoint(path)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.mps, "set_rng_state", _unexpected_metal_call)
    restored.load_checkpoint(path)
    for expected, actual in zip(agent.actor.parameters(), restored.actor.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


def test_restore_rng_false_does_not_touch_metal_rng(tmp_path, monkeypatch) -> None:
    agent = _agent()
    restored = _agent()
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: torch.tensor([1, 2], dtype=torch.uint8))
    agent.device = torch.device("mps")
    path = tmp_path / "evaluation.pt"
    agent.save_checkpoint(path)
    monkeypatch.setattr(torch.mps, "set_rng_state", _unexpected_metal_call)
    restored.load_checkpoint(path, restore_rng=False)


@pytest.mark.parametrize(
    ("capturable", "fused", "step_device"),
    [(False, False, "cpu"), (True, False, "meta"), (False, True, "meta")],
)
def test_optimizer_step_counter_follows_adam_policy(capturable, fused, step_device) -> None:
    agent = _agent()
    # Meta tensors let a CPU test distinguish parameter storage from host scalar
    # storage without requiring any accelerator or evaluating an optimizer step.
    parameter = torch.nn.Parameter(torch.empty(3, device="meta"))
    optimizer = torch.optim.Adam([parameter], capturable=capturable, fused=fused)
    optimizer.state[parameter] = {
        "step": torch.tensor(7.0),
        "exp_avg": torch.zeros(3),
        "exp_avg_sq": torch.ones(3),
    }
    agent.actor_optimizer = optimizer
    agent.device = torch.device("meta")
    agent._optimizers_to_device()
    state = optimizer.state[parameter]
    assert state["step"].device.type == step_device
    assert state["exp_avg"].device.type == "meta"
    assert state["exp_avg_sq"].device.type == "meta"
    if step_device == "cpu":
        assert state["step"].item() == 7


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal GPU unavailable")
def test_real_metal_checkpoint_restores_rng_and_can_update(tmp_path) -> None:
    torch.manual_seed(420)
    agent = _agent("mps")
    rng = np.random.default_rng(420)
    replay = EpisodicSequenceReplay(5, 3, seed=420)
    replay.add_episode(
        rng.normal(size=(7, 5)),
        rng.uniform(-1, 1, size=(6, 3)),
        rng.normal(size=6),
        truncated=[False] * 5 + [True],
    )
    batch = replay.sample(2, burn_in=2, unroll_length=3)
    metrics = agent.update(batch)
    assert all(np.isfinite(list(metrics.values())))
    checkpoint = tmp_path / "actual-metal.pt"
    agent.save_checkpoint(checkpoint)
    expected_random = torch.randn(16, device="mps").cpu()

    restored = _agent("mps")
    restored.load_checkpoint(checkpoint)
    actual_random = torch.randn(16, device="mps").cpu()
    torch.testing.assert_close(actual_random, expected_random, rtol=0, atol=0)
    for optimizer in (
        restored.actor_optimizer,
        restored.critic1_optimizer,
        restored.critic2_optimizer,
        restored.alpha_optimizer,
    ):
        for state in optimizer.state.values():
            assert state["step"].device.type == "cpu"
            assert state["exp_avg"].device.type == "mps"
            assert state["exp_avg_sq"].device.type == "mps"
    metrics = restored.update(batch)
    assert all(np.isfinite(list(metrics.values())))
