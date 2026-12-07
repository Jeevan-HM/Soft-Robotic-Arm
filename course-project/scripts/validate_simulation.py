"""Run matched, reproducible PID and neutral-hold simulation validation.

Run with the project's installed environment, for example:
    .venv/bin/python scripts/validate_simulation.py

Tracking quality is reported without inventing pass/fail thresholds. Integrity
checks cover completed horizons, finite signals, pressure bounds and slew.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from course_project.evaluation import RolloutSample, compute_rollout_metrics
from course_project.experiment import (
    SimulationExperimentConfig,
    build_pid_controller,
    build_policy_encoder,
    build_tracking_environment,
)
from course_project.randomization import (
    DomainRandomizationConfig,
    RandomizedTrackingEnvironment,
)
from course_project.references import QuinticReference


@dataclass(frozen=True)
class Scenario:
    name: str
    reference_kind: str
    seed: int
    frequency_hz: float = 0.10
    sign: int = 1
    randomized: bool = False


def scenarios() -> list[Scenario]:
    return [
        *[
            Scenario(f"sine_{frequency:.2f}Hz", "sine", 719, frequency)
            for frequency in (0.05, 0.10, 0.15)
        ],
        Scenario("quintic_positive", "quintic", 719),
        Scenario("quintic_negative", "quintic", 719, sign=-1),
        *[Scenario(f"multisine_seed_{seed}", "multisine", seed) for seed in (101, 202, 303)],
    ]


def finite_observation(observation, encoder) -> bool:
    plant = observation.plant
    values = [
        observation.as_vector(),
        encoder.encode(observation),
        plant.tip_position,
        plant.tip_quaternion,
        plant.tip_velocity,
        plant.segment_pressures,
        [observation.time, observation.reference.acceleration],
        observation.reference_preview.accelerations,
    ]
    for optional in (plant.reservoir_pressures, plant.actuator_pressures):
        if optional is not None:
            values.append(optional)
    return all(np.isfinite(value).all() for value in values)


def run_case(mode: str, scenario: Scenario, controller_name: str, duration: float):
    config = SimulationExperimentConfig(
        action_mode=mode,
        control_hz=100.0,
        seed=scenario.seed,
        settle_time_s=3.0,
        episode_duration_s=duration,
        reference_kind=scenario.reference_kind,
        amplitude_deg=4.0,
        frequency_hz=scenario.frequency_hz,
    )
    wrapper = None
    domain = None
    if scenario.randomized:
        wrapper = RandomizedTrackingEnvironment(
            config, DomainRandomizationConfig(seed=scenario.seed)
        )
        observation, info = wrapper.reset(seed=scenario.seed)
        env = wrapper.environment
        domain = info["domain_randomization"]
    else:
        env = build_tracking_environment(config)
        observation = env.reset()
    if scenario.reference_kind == "quintic":
        env.reference_signal = QuinticReference(
            0.0, np.deg2rad(4.0 * scenario.sign), duration=8.0, start_time=3.0
        )
        # Reference changed at t=0; rebuild reset observation before control.
        observation = env.reset()
    controller = build_pid_controller(env) if controller_name == "pid" else None
    if controller is not None:
        controller.reset()
    encoder = build_policy_encoder(env)
    lower, upper = env.plant.pressure_bounds
    initial_action = observation.previous_action.copy()
    previous = initial_action.copy()
    all_finite = finite_observation(observation, encoder)
    fault_reasons: set[str] = set()
    requested_bound_steps = applied_bound_steps = requested_slew_steps = 0
    applied_slew_steps = 0
    samples = []
    measured_pressures = []
    projected_actions = []
    terminated = truncated = False
    expected_steps = round(duration / env.dt)
    try:
        for _ in range(expected_steps):
            if controller is None:
                desired = env.plant.neutral_action.copy()
            else:
                controller.compute(observation, projector=env.projector)
                desired = controller.last_step.desired_action.copy()
            result = env.step(desired)
            observation = result.observation
            applied = np.asarray(result.info["applied_action"])
            projected = np.asarray(result.info["projected_action"])
            all_finite &= bool(
                finite_observation(observation, encoder)
                and np.isfinite(result.reward)
                and np.isfinite(desired).all()
                and np.isfinite(applied).all()
                and np.isfinite(projected).all()
            )
            tolerance = 1e-9
            requested_bound_steps += int(
                np.any(desired < lower - tolerance) or np.any(desired > upper + tolerance)
            )
            applied_bound_steps += int(
                np.any(applied < lower - tolerance) or np.any(applied > upper + tolerance)
            )
            fill_step = config.fill_rate_psi_s * env.dt
            vent_step = config.vent_rate_psi_s * env.dt
            requested_slew_steps += int(
                np.any(desired - previous > fill_step + tolerance)
                or np.any(previous - desired > vent_step + tolerance)
            )
            applied_slew_steps += int(
                np.any(applied - previous > fill_step + tolerance)
                or np.any(previous - applied > vent_step + tolerance)
            )
            safety = result.info["safety"]
            if safety is not None:
                fault_reasons.update(safety.status.reasons)
            samples.append(
                RolloutSample(
                    time=observation.time,
                    bend_angle=observation.bend_angle,
                    reference_angle=observation.reference.position,
                    out_of_plane_angle=observation.out_of_plane_angle,
                    desired_action=desired.copy(),
                    applied_action=applied.copy(),
                    projection_activity=result.info["projection_activity"],
                    faulted=result.info["faulted"],
                    fault_count=result.info["fault_count"],
                    reward=result.reward,
                )
            )
            measured_pressures.append(env._measured_action_pressures(observation.plant))
            projected_actions.append(projected.copy())
            previous = applied.copy()
            terminated, truncated = result.terminated, result.truncated
            if terminated or truncated:
                break
        metrics = compute_rollout_metrics(samples, initial_action=initial_action)
        applied = np.stack([sample.applied_action for sample in samples])
        desired = np.stack([sample.desired_action for sample in samples])
        changes = np.diff(np.vstack([initial_action, applied]), axis=0)
        trace = {
            "time_s": np.array([sample.time for sample in samples]),
            "reference_rad": np.array([sample.reference_angle for sample in samples]),
            "bend_rad": np.array([sample.bend_angle for sample in samples]),
            "out_of_plane_rad": np.array([sample.out_of_plane_angle for sample in samples]),
            "desired_psi": desired,
            "applied_psi": applied,
            "projected_psi": np.stack(projected_actions),
            "measured_psi": np.stack(measured_pressures),
            "reward": np.array([sample.reward for sample in samples]),
        }
        complete = len(samples) == expected_steps and abs(metrics.duration_s - duration) < 1e-8
        integrity = bool(
            complete
            and all_finite
            and not terminated
            and not applied_bound_steps
            and not applied_slew_steps
            and not metrics.fault_count
        )
        report = {
            "action_mode": mode,
            "scenario": asdict(scenario),
            "controller": controller_name,
            "experiment": asdict(config),
            "domain_parameters": domain,
            **metrics.as_dict(),
            "expected_steps": expected_steps,
            "completed_horizon": complete,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "finite_observations_actions_rewards": all_finite,
            "safety_reasons": sorted(fault_reasons),
            "desired_bound_violation_steps": requested_bound_steps,
            "desired_slew_violation_steps": requested_slew_steps,
            "applied_bound_violation_steps": applied_bound_steps,
            "applied_slew_violation_steps": applied_slew_steps,
            "desired_min_per_channel_psi": desired.min(axis=0).tolist(),
            "desired_max_per_channel_psi": desired.max(axis=0).tolist(),
            "applied_min_per_channel_psi": applied.min(axis=0).tolist(),
            "applied_max_per_channel_psi": applied.max(axis=0).tolist(),
            "max_fill_rate_per_channel_psi_s": (changes.max(axis=0) / env.dt).tolist(),
            "max_vent_rate_per_channel_psi_s": (-changes.min(axis=0) / env.dt).tolist(),
            "pressure_total_variation_per_channel_psi": np.abs(changes).sum(axis=0).tolist(),
            "total_reward": float(trace["reward"].sum()),
            "integrity_pass": integrity,
        }
        return report, trace
    finally:
        if wrapper is not None:
            wrapper.close()
        else:
            env.close()


def plot_examples(pairs, destination: Path, *, randomized: bool):
    selected = [pair for pair in pairs if pair[0]["scenario"]["randomized"] == randomized]
    if not randomized:
        selected = [pair for pair in selected if pair[0]["scenario"]["name"] == "sine_0.10Hz"]
    figure, axes = plt.subplots(len(selected), 3, figsize=(15, 3.0 * len(selected)), squeeze=False)
    for row, (report, pid, neutral_report, neutral) in enumerate(selected):
        time = pid["time_s"]
        label = report["scenario"]["name"] if randomized else report["action_mode"]
        axes[row, 0].plot(time, np.rad2deg(pid["reference_rad"]), "k--", label="Reference")
        axes[row, 0].plot(time, np.rad2deg(pid["bend_rad"]), label="PID")
        axes[row, 0].plot(
            neutral["time_s"], np.rad2deg(neutral["bend_rad"]), label="Neutral hold", alpha=0.8
        )
        axes[row, 0].set_title(label)
        axes[row, 0].set_ylabel("Bend (deg)")
        axes[row, 1].plot(
            time,
            np.rad2deg(pid["reference_rad"] - pid["bend_rad"]),
            label=f"PID RMSE {report['angle_rmse_deg']:.3f}°",
        )
        axes[row, 1].plot(
            neutral["time_s"],
            np.rad2deg(neutral["reference_rad"] - neutral["bend_rad"]),
            label=f"Hold RMSE {neutral_report['angle_rmse_deg']:.3f}°",
            alpha=0.7,
        )
        axes[row, 1].set_ylabel("Tracking error (deg)")
        for channel in range(pid["applied_psi"].shape[1]):
            # Identical pouch commands overlap; plot all channels without a large legend.
            axes[row, 2].plot(time, pid["applied_psi"][:, channel], alpha=0.7)
        axes[row, 2].set_ylabel("Applied pressure (psi)")
        for column in range(3):
            axes[row, column].set_xlabel("Episode time (s)")
            axes[row, column].grid(alpha=0.25)
        axes[row, 0].legend(fontsize=8)
        axes[row, 1].legend(fontsize=8)
    figure.suptitle(
        "Matched randomized domains"
        if randomized
        else "Matched nominal sine tracking, 4° at 0.10 Hz"
    )
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/validation-2026-10-07"))
    parser.add_argument("--duration", type=float, default=30.0)
    args = parser.parse_args()
    if args.duration < 15.0:
        parser.error("duration must be at least 15 seconds for the quintic hold")
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    records = []
    pairs = []
    jobs = [
        (mode, scenario)
        for mode in ("calibrated_three", "segments_four", "pouches_twenty")
        for scenario in scenarios()
    ]
    jobs.extend(
        (
            "calibrated_three",
            Scenario(f"randomized_seed_{seed}", "multisine", seed, randomized=True),
        )
        for seed in (401, 402, 403, 404, 405)
    )
    for mode, scenario in jobs:
        pair = []
        for controller_name in ("pid", "neutral"):
            report, trace = run_case(mode, scenario, controller_name, args.duration)
            stem = f"{mode}__{scenario.name}__{controller_name}"
            np.savez_compressed(args.output / f"{stem}.npz", **trace)
            report["trace_path"] = f"{stem}.npz"
            records.append(report)
            pair.extend((report, trace))
            print(
                f"{stem}: RMSE={report['angle_rmse_deg']:.4f} deg; max={report['angle_max_error_deg']:.4f}; integrity={report['integrity_pass']}",
                flush=True,
            )
        pid_report, pid_trace, neutral_report, neutral_trace = pair
        matching = bool(
            pid_report["domain_parameters"] == neutral_report["domain_parameters"]
            and np.array_equal(pid_trace["time_s"], neutral_trace["time_s"])
            and np.array_equal(pid_trace["reference_rad"], neutral_trace["reference_rad"])
        )
        pid_report["matched_domain_reference_horizon"] = matching
        pid_report["rmse_improvement_over_neutral_percent"] = 100.0 * (
            1.0 - pid_report["angle_rmse_deg"] / neutral_report["angle_rmse_deg"]
        )
        pairs.append((pid_report, pid_trace, neutral_report, neutral_trace))
        # Persist intermediate output so interrupted runs remain reviewable.
        (args.output / "results.json").write_text(json.dumps({"records": records}, indent=2) + "\n")
    plot_examples(pairs, args.output / "nominal_tracking_error_pressure.png", randomized=False)
    plot_examples(pairs, args.output / "randomized_tracking_error_pressure.png", randomized=True)
    figure, axis = plt.subplots(figsize=(14, 6))
    labels = [f"{record['action_mode']}\n{record['scenario']['name']}" for record, _, _, _ in pairs]
    x = np.arange(len(pairs))
    axis.bar(
        x - 0.2, [record["angle_rmse_deg"] for record, _, _, _ in pairs], width=0.4, label="PID"
    )
    axis.bar(
        x + 0.2,
        [record["angle_rmse_deg"] for _, _, record, _ in pairs],
        width=0.4,
        label="Neutral hold",
    )
    axis.set_xticks(x, labels, rotation=90, fontsize=7)
    axis.set_ylabel("Tracking RMSE (deg)")
    axis.set_title("Matched controller comparison across 29 simulation scenarios")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output / "all_scenarios_rmse.png", dpi=160)
    plt.close(figure)
    summary = {
        "episode_count": len(records),
        "scenario_pairs": len(pairs),
        "duration_per_episode_s": args.duration,
        "control_hz": 100.0,
        "settle_time_s": 3.0,
        "simulated_control_time_s": sum(record["duration_s"] for record in records),
        "wall_time_s": perf_counter() - started,
        "all_integrity_checks_pass": all(record["integrity_pass"] for record in records),
        "all_comparisons_matched": all(
            record["matched_domain_reference_horizon"] for record, _, _, _ in pairs
        ),
        "tracking_acceptance_threshold": None,
        "tracking_acceptance_note": "No project-approved accuracy target supplied; report measurements without declaring tracking success.",
    }
    (args.output / "results.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
