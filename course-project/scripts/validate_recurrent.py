"""Bounded recurrent-SAC learning and deployment validation.

Run from the project root with the installed project interpreter. This is a
pilot experiment with recorded settings, not a convergence or acceptance test.
It keeps the production GRU size and recurrent sequence lengths, but uses a
small batch and sparse updates so both training paths can be checked locally.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from course_project.evaluation import rollout
from course_project.experiment import (
    RecurrentPolicyController,
    SimulationExperimentConfig,
    build_pid_controller,
    build_policy_encoder,
    build_tracking_environment,
)
from course_project.randomization import (
    DomainRandomizationConfig,
    build_randomized_tracking_environment,
)
from course_project.rl import (
    EpisodicSequenceReplay,
    RecurrentSAC,
    RecurrentSACConfig,
    TrainConfig,
    train,
)


def actor_digest(agent: RecurrentSAC) -> str:
    digest = hashlib.sha256()
    for parameter in agent.actor.parameters():
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate(agent, config, controller_kind):
    env = build_tracking_environment(config)
    try:
        if controller_kind == "pid":
            controller = build_pid_controller(env)
        elif controller_kind == "neutral":
            controller = lambda _observation: env.plant.neutral_action.copy()
        else:
            controller = RecurrentPolicyController(agent, build_policy_encoder(env))
        result = rollout(env, controller, duration_s=config.episode_duration_s)
        actions = np.stack([sample.applied_action for sample in result.samples])
        differences = np.diff(np.vstack([env.plant.neutral_action, actions]), axis=0)
        timestamps = np.array([sample.time for sample in result.samples])
        checks = {
            "full_episode": len(result.samples)
            == round(config.control_hz * config.episode_duration_s),
            "all_finite": bool(
                np.all(np.isfinite(actions))
                and all(
                    np.isfinite([sample.bend_angle, sample.out_of_plane_angle, sample.reward]).all()
                    for sample in result.samples
                )
            ),
            "within_pressure_bounds": bool(
                np.all(actions >= -1e-10) and np.all(actions <= 9.0 + 1e-10)
            ),
            "within_slew_bounds": bool(
                np.all(differences <= config.fill_rate_psi_s / config.control_hz + 1e-10)
                and np.all(differences >= -config.vent_rate_psi_s / config.control_hz - 1e-10)
            ),
            "timestamps_match_control_period": bool(
                np.allclose(np.diff(timestamps), env.dt, rtol=0.0, atol=1e-9)
            ),
        }
        record = {
            "controller": controller_kind,
            "reference": config.reference_kind,
            "frequency_hz": config.frequency_hz,
            "reference_seed": config.seed,
            "metrics": result.metrics.as_dict(),
            "checks": checks,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "safety_reasons": list(env.safety.fault_reasons),
        }
        trace = {
            "time": timestamps,
            "reference_deg": np.rad2deg([sample.reference_angle for sample in result.samples]),
            "bend_deg": np.rad2deg([sample.bend_angle for sample in result.samples]),
            "out_of_plane_deg": np.rad2deg(
                [sample.out_of_plane_angle for sample in result.samples]
            ),
            "applied_psi": actions,
        }
        return record, trace
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("runs/validation-2026-10-07/rl-nominal")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    simulation = SimulationExperimentConfig(seed=args.seed, episode_duration_s=10.0)
    nominal = build_tracking_environment(simulation)
    encoder = build_policy_encoder(nominal)
    if args.randomized:
        nominal.close()
        environment = build_randomized_tracking_environment(
            simulation, DomainRandomizationConfig(seed=args.seed)
        )
    else:
        environment = nominal
    sac_config = RecurrentSACConfig(
        observation_dim=encoder.observation_dim, action_dim=encoder.action_size
    )
    agent = RecurrentSAC(sac_config)
    replay = EpisodicSequenceReplay(
        encoder.observation_dim, encoder.action_size, capacity=20_000, seed=args.seed
    )
    training_config = TrainConfig(
        total_steps=args.steps,
        batch_size=8,
        random_steps=1000,
        update_after=1000,
        update_every=64,
        max_episode_steps=1000,
        seed=args.seed,
    )
    held_out = replace(
        simulation,
        seed=101,
        episode_duration_s=40.0,
        reference_kind="sine",
        frequency_hz=0.1,
    )
    before_record, before_trace = evaluate(agent, held_out, "sac_untrained")
    initial_weights = actor_digest(agent)
    initial_parameters = [parameter.detach().clone() for parameter in agent.actor.parameters()]
    events: list[dict] = []

    def report(event, payload):
        if event == "update":
            events.append({"step": payload["step"], **payload["metrics"]})
        elif event == "episode":
            print(
                f"episode step={payload['step']} length={payload['length']} "
                f"return={payload['return']:.3f} terminated={payload['terminated']}",
                flush=True,
            )

    start = time.perf_counter()
    try:
        result = train(
            agent,
            environment,
            replay,
            training_config,
            observation_encoder=encoder.encode,
            action_adapter=encoder.denormalize_action,
            callback=report,
        )
    finally:
        environment.close()
    elapsed = time.perf_counter() - start
    assert result.updates > 0, "pilot did not perform any learning updates"
    assert all(np.isfinite(value) for event in events for value in event.values())
    assert all(torch.isfinite(parameter).all() for parameter in agent.actor.parameters())
    assert actor_digest(agent) != initial_weights, "actor weights did not change"
    extra = {
        "simulation_config": asdict(simulation),
        "encoding_manifest": encoder.manifest(),
        "validation_pilot": True,
        "domain_randomization": args.randomized,
        "training_config": asdict(training_config),
    }
    checkpoint = args.output / "pilot.pt"
    agent.save_checkpoint(checkpoint, replay=replay, extra=extra)
    restored = RecurrentSAC(sac_config)
    restored_replay = EpisodicSequenceReplay(
        encoder.observation_dim, encoder.action_size, capacity=20_000, seed=0
    )
    restored.load_checkpoint(checkpoint, replay=restored_replay, restore_rng=False)
    generator = np.random.default_rng(23)
    observations = generator.normal(size=(50, encoder.observation_dim)).astype(np.float32)
    agent.reset_hidden()
    restored.reset_hidden()
    action_error = 0.0
    for observation in observations:
        expected = agent.act(observation, deterministic=True)
        actual = restored.act(observation, deterministic=True)
        action_error = max(action_error, float(np.max(np.abs(expected - actual))))
    assert action_error == 0.0, "checkpoint changed deterministic recurrent outputs"
    assert len(restored_replay) == len(replay)

    timing = []
    restored.reset_hidden()
    for index in range(1100):
        observation = observations[index % len(observations)]
        tick = time.perf_counter_ns()
        restored.act(observation, deterministic=True)
        duration_ms = (time.perf_counter_ns() - tick) / 1e6
        if index >= 100:
            timing.append(duration_ms)

    evaluations = [before_record]
    plot_traces = {"sac_untrained": before_trace}
    for kind, frequency in (("sine", 0.05), ("sine", 0.1), ("sine", 0.15), ("multisine", 0.08)):
        config = replace(held_out, reference_kind=kind, frequency_hz=frequency)
        for controller in ("neutral", "pid", "sac_pilot"):
            record, trace = evaluate(restored, config, controller)
            evaluations.append(record)
            if kind == "sine" and frequency == 0.1:
                plot_traces[controller] = trace
    after_weights = actor_digest(restored)
    assert after_weights == actor_digest(agent), "evaluation modified actor weights"
    parameter_change = float(
        sum(
            torch.sum((parameter.detach() - initial).square()).item()
            for initial, parameter in zip(initial_parameters, agent.actor.parameters(), strict=True)
        )
        ** 0.5
    )
    summary = {
        "date": "2026-10-07",
        "purpose": "bounded validation pilot; no convergence claim",
        "versions": {
            "torch": torch.__version__,
            "soft_robotic_arm": version("soft-robotic-arm"),
            "numpy": np.__version__,
        },
        "simulation_config": asdict(simulation),
        "randomized": args.randomized,
        "sac_config": asdict(sac_config),
        "training_config": asdict(training_config),
        "training_result": asdict(result),
        "training_wall_time_s": elapsed,
        "actor_parameter_change_l2": parameter_change,
        "all_update_metrics_finite": True,
        "all_actor_parameters_finite": True,
        "checkpoint_action_max_error": action_error,
        "restored_replay_transitions": len(restored_replay),
        "inference_only_timing_ms": {
            "median": float(np.median(timing)),
            "p99": float(np.percentile(timing, 99)),
            "max": float(np.max(timing)),
            "samples": len(timing),
            "samples_exceeding_10ms": int(np.sum(np.array(timing) > 10.0)),
        },
        "evaluations": evaluations,
        "update_history": events,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    figure, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    reference = plot_traces["pid"]
    axes[0].plot(reference["time"], reference["reference_deg"], "k--", label="Reference")
    labels = {
        "neutral": "Neutral hold",
        "pid": "PID",
        "sac_untrained": "Untrained actor",
        "sac_pilot": "SAC validation pilot",
    }
    for controller, trace in plot_traces.items():
        label = labels[controller]
        axes[0].plot(trace["time"], trace["bend_deg"], label=label)
        axes[1].plot(trace["time"], trace["reference_deg"] - trace["bend_deg"], label=label)
    trace = plot_traces["sac_pilot"]
    for index, channel in enumerate(("S2", "S3", "S4")):
        axes[2].plot(trace["time"], trace["applied_psi"][:, index], label=channel)
    axes[0].set_ylabel("Bend [deg]")
    axes[1].set_ylabel("Tracking error [deg]")
    axes[2].set_ylabel("Pilot command [psi]")
    axes[2].set_xlabel("Time [s]")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(ncol=2)
    figure.suptitle(
        "Held-out 4-degree sine at 0.10 Hz | "
        + ("randomized" if args.randomized else "nominal")
        + f" training pilot ({args.steps:,} steps, {result.updates} updates)"
    )
    figure.tight_layout()
    figure.savefig(args.output / "held-out-tracking.png", dpi=160)
    plt.close(figure)
    np.savez_compressed(
        args.output / "held-out-traces.npz",
        **{
            f"{controller}_{name}": values
            for controller, trace in plot_traces.items()
            for name, values in trace.items()
        },
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "steps": result.total_steps,
                "updates": result.updates,
                "training_wall_time_s": elapsed,
                "checkpoint_action_max_error": action_error,
                "held_out_sine_0.1hz": [
                    {
                        "controller": record["controller"],
                        "rmse_deg": record["metrics"]["angle_rmse_deg"],
                        "faults": record["metrics"]["fault_count"],
                    }
                    for record in evaluations
                    if record["reference"] == "sine" and record["frequency_hz"] == 0.1
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
