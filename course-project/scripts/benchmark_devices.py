"""Measure the current recurrent controller on CPU and Apple Metal.

This benchmarks the actual stepwise recurrent implementation, not a synthetic
large matrix multiply. It does not train a tracking policy or benchmark MuJoCo.
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from course_project.rl import EpisodicSequenceReplay, RecurrentSAC, RecurrentSACConfig


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/device-benchmark.json"))
    parser.add_argument("--updates", type=int, default=3)
    args = parser.parse_args()
    if args.updates <= 0:
        parser.error("--updates must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    config = RecurrentSACConfig(observation_dim=15, action_dim=3)
    replay = EpisodicSequenceReplay(15, 3, capacity=4096, seed=17)
    for _ in range(3):
        replay.add_episode(
            rng.normal(size=(513, 15)).astype(np.float32),
            rng.uniform(-1, 1, size=(512, 3)).astype(np.float32),
            rng.normal(size=512).astype(np.float32),
            truncated=np.arange(512) == 511,
        )
    batch = replay.sample(32, burn_in=config.burn_in, unroll_length=config.unroll_length)
    observation = rng.normal(size=15).astype(np.float32)
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    measurements = []
    for device in devices:
        agent = RecurrentSAC(RecurrentSACConfig(**(asdict(config) | {"device": device})))
        for _ in range(20):
            agent.act(observation, deterministic=True)
        synchronize(device)
        inference = []
        for _ in range(100):
            start = perf_counter()
            action = agent.act(observation, deterministic=True)
            synchronize(device)
            inference.append((perf_counter() - start) * 1000)
            assert np.isfinite(action).all()
        warmup = agent.update(batch)
        assert all(np.isfinite(value) for value in warmup.values())
        synchronize(device)
        updates = []
        for _ in range(args.updates):
            synchronize(device)
            start = perf_counter()
            metrics = agent.update(batch)
            synchronize(device)
            updates.append(perf_counter() - start)
            assert all(np.isfinite(value) for value in metrics.values())
        assert all(parameter.device.type == device for parameter in agent.actor.parameters())
        measurements.append(
            {
                "device": device,
                "inference_samples": len(inference),
                "inference_median_ms": float(np.median(inference)),
                "inference_p95_ms": float(np.percentile(inference, 95)),
                "learner_update_samples": len(updates),
                "learner_update_median_s": float(np.median(updates)),
                "learner_update_times_s": updates,
                "finite_actions_and_losses": True,
            }
        )
        print(json.dumps(measurements[-1]), flush=True)
        del agent
        if device == "mps":
            torch.mps.empty_cache()
    result = {
        "machine": platform.machine(),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "network_config": asdict(config),
        "batch_size": 32,
        "measurements": measurements,
        "scope": "Actual recurrent SAC; actor inference includes CPU action return. "
        "Learner timings include device synchronization, exclude simulator physics, "
        "and follow one warmup update. Small local diagnostic, not a convergence test.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
