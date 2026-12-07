"""Train and evaluate a four-column Cartesian controller with no sealed reservoir.

This uses the declared coursework plant: measured mechanical parameters,
identity regulator gains, zero transport delay, and pneumatic lag. S1--S4 are
all active absolute-pressure channels. No pre-inflation offset is added.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from soft_robotic_arm import RobotCalibration, SoftArmSim

from course_project.experiment import SimulationExperimentConfig, build_tracking_environment
from course_project.references import ConstantReference

from .follow_path import CartesianCSVReference
from .random_evaluation import generate_reference, polynomial_axis_extrema, reference_from_manifest
from .tip_experiment import (
    AXIS_LIMITS_M,
    TipCase,
    VectorReference,
    source_snapshot,
    test_cases,
    training_cases,
    validation_cases,
)
from .tip_policy import LOWER, UPPER, TipPolicy

NEUTRAL = np.full(4, 4.5)
# An informed starting controller for a .6 s lag with no transport delay.
# Preview is at least .5 s, so velocity feedforward starts smaller than the
# sealed-S1 controller's .9 s value. Both initial and learned use this design.
INITIAL = np.array([1.0, 1.0, 1.0, 0.1, 0.02, 0.3, 0.05, 0.05, 0.5])
CONTROLLERS = ("learned", "initial", "pid", "neutral")
TRACE_COLUMNS = [
    "time_s",
    "ref_x_mm",
    "ref_y_mm",
    "ref_z_mm",
    "tip_x_mm",
    "tip_y_mm",
    "tip_z_mm",
    *[f"requested_s{i}_psi" for i in range(1, 5)],
    *[f"applied_s{i}_psi" for i in range(1, 5)],
    *[f"measured_s{i}_psi" for i in range(1, 5)],
    "faulted",
    "command_delta_squared",
    "bend_deg",
    "out_of_plane_deg",
]


def make_environment(case, *, noise_override=None):
    cal = RobotCalibration.load()
    cfg = cal.make_arm_config()
    rng = np.random.default_rng(case.domain_seed)
    domain = {
        "mass_scale": 1.0,
        "stiffness_scale": 1.0,
        "pneumatic_scale": 1.0,
        "pressure_noise_psi": 0.002,
        "reservoir_column": None,
        "transport_delay_s": 0.0,
        "regulator_gain": 1.0,
        "regulator_bias_psi": 0.0,
        "preinflation_offset_psi": 0.0,
    }
    if case.randomized:
        domain.update(
            mass_scale=float(rng.uniform(0.9, 1.1)),
            stiffness_scale=float(rng.uniform(0.9, 1.1)),
            pneumatic_scale=float(rng.uniform(0.85, 1.15)),
            pressure_noise_psi=float(rng.uniform(0.001, 0.004)),
        )
    cfg.mass *= domain["mass_scale"]
    cfg.tip_mass *= domain["mass_scale"]
    cfg.base_stiffness *= domain["stiffness_scale"]
    cfg.tau_pneumatic *= domain["pneumatic_scale"]
    coupling = cal.simulator_kwargs("parallel", 0.0)
    sim = SoftArmSim(
        cfg=cfg,
        control_hz=100.0,
        seed=case.domain_seed,
        reservoir_column=None,
        strict_segment_commands=True,
        actuator_delay_s=0.0,
        actuator_pressure_gain=1.0,
        actuator_pressure_bias_psi=0.0,
        sensor_noise_psi=(
            domain["pressure_noise_psi"] if noise_override is None else noise_override
        ),
        curvature_coupling=coupling["curvature_coupling"],
        extension_coupling=coupling["extension_coupling"],
    )
    env = build_tracking_environment(
        SimulationExperimentConfig(
            action_mode="segments_four",
            seed=case.domain_seed,
            settle_time_s=5.0,
            episode_duration_s=case.duration_s,
        ),
        simulator=sim,
    )
    env.reference_signal = ConstantReference(0.0)
    return env, domain


def identify_jacobian():
    env, _ = make_environment(TipCase("identification", "constant", 2, 2), noise_override=0.0)
    sim = env.plant.sim
    columns = []
    try:
        for channel in range(4):
            tips = []
            for sign in (-1, 1):
                sim.reset()
                for _ in range(1000):
                    sim.step(NEUTRAL)
                pressure = NEUTRAL.copy()
                pressure[channel] += 0.5 * sign
                for _ in range(1000):
                    tip = sim.step(pressure)["tip_pos"].copy()
                tips.append(tip)
            columns.append(tips[1] - tips[0])
    finally:
        env.close()
    return np.stack(columns, axis=1)


def run_case(
    case,
    parameters,
    jacobian,
    kind="learned",
    pid_gains=(1.5, 0.5, 0.5),
    reference_manifest=None,
    trace_path=None,
):
    env, domain = make_environment(case)
    policy = TipPolicy(parameters, jacobian, NEUTRAL)
    reference = (
        VectorReference(case)
        if reference_manifest is None
        else reference_from_manifest(reference_manifest)
    )
    integral = np.zeros(3)
    rows = []
    faults = bounds = slews = projected = 0
    count = round(case.duration_s / env.dt)
    started = time.perf_counter()
    try:
        obs = env.reset()
        home = obs.plant.tip_position.copy()
        lo, hi = env.plant.pressure_bounds
        for _ in range(count):
            now = reference.sample(obs.time)
            pos = obs.plant.tip_position - home
            vel = obs.plant.tip_velocity
            previous = obs.previous_action.copy()
            if kind == "neutral":
                command = NEUTRAL.copy()
            elif kind == "pid":
                kp, ki, kd = pid_gains
                error = now[0] - pos
                integral = np.clip(integral + error * env.dt, -0.006, 0.006)
                command = NEUTRAL + policy.inverse @ (
                    kp * error + ki * integral + kd * (now[1] - vel)
                )
            else:
                preview = reference.preview(obs.time)
                command = policy.compute(
                    position_offset_m=pos,
                    velocity_m_s=vel,
                    reference_now_m=now[0],
                    preview_positions_m=preview[0],
                    preview_velocities_m_s=preview[1],
                    preview_accelerations_m_s2=preview[2],
                    previous_applied_psi=previous,
                    dt=env.dt,
                )
            result = env.step(command)
            obs = result.observation
            target = reference.sample(obs.time)[0]
            actual = obs.plant.tip_position - home
            applied = np.asarray(result.info["applied_action"])
            delta = applied - previous
            bounds += int(np.any(applied < lo - 1e-8) or np.any(applied > hi + 1e-8))
            slews += int(np.any(delta > 0.06 + 1e-8) or np.any(delta < -0.08 - 1e-8))
            projected += int(np.any(np.abs(command - applied) > 1e-8))
            faults = int(result.info["fault_count"])
            rows.append(
                [
                    obs.time,
                    *(target * 1000),
                    *(actual * 1000),
                    *command,
                    *applied,
                    *env._measured_action_pressures(obs.plant),
                    float(result.info["faulted"]),
                    float(delta @ delta),
                    np.rad2deg(obs.bend_angle),
                    np.rad2deg(obs.out_of_plane_angle),
                ]
            )
            if result.terminated or result.truncated:
                break
    finally:
        env.close()
    trace = np.asarray(rows)
    squared = np.sum((trace[:, 1:4] - trace[:, 4:7]) ** 2, axis=1)
    steady = trace[:, 0] >= 3.0
    cost = (
        float(squared.sum() / count + 0.002 * trace[:, 20].sum() / count)
        + 1000 * (count - len(trace)) / count
        + 1000 * faults
    )
    metrics = {
        "case": asdict(case),
        "controller": kind,
        "domain": domain,
        "home_m": home.tolist(),
        "cost": cost,
        "rmse_mm": float(np.sqrt(np.mean(squared))),
        "steady_rmse_mm": float(np.sqrt(np.mean(squared[steady]))) if np.any(steady) else None,
        "max_error_mm": float(np.sqrt(np.max(squared))),
        "p95_error_mm": float(np.percentile(np.sqrt(squared), 95)),
        "axis_rmse_mm": np.sqrt(np.mean((trace[:, 1:4] - trace[:, 4:7]) ** 2, axis=0)).tolist(),
        "samples": len(trace),
        "expected_samples": count,
        "completed": len(trace) == count,
        "faults": faults,
        "command_bound_violations": bounds,
        "command_slew_violations": slews,
        "projected_step_fraction": projected / len(trace),
        "max_measured_pressure_psi": float(trace[:, 15:19].max()),
        "command_span_psi": np.ptp(trace[:, 11:15], axis=0).tolist(),
        "wall_s": time.perf_counter() - started,
    }
    if trace_path:
        np.savez_compressed(trace_path, trace=trace, columns=np.asarray(TRACE_COLUMNS))
    return metrics


def candidate(job):
    parameters, cases, jacobian = job
    results = [run_case(c, parameters, jacobian) for c in cases]
    return float(np.mean([r["cost"] for r in results])), results


def train(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "policy.json").exists():
        raise ValueError("Use a fresh output directory to preserve the earlier training run")
    source_hash = source_snapshot(output)
    jacobian = identify_jacobian()
    rng = np.random.default_rng(args.seed)
    mean = INITIAL.copy()
    std = np.array([0.12, 0.12, 0.12, 0.18, 0.08, 0.15, 0.04, 0.05, 0.12])
    best = mean.copy()
    best_cost = candidate((best, validation_cases(), jacobian))[0]
    history, steps = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for generation in range(args.generations):
            cases = training_cases(1000 + args.seed * 100 + generation)
            population = np.clip(rng.normal(mean, std, (args.population, 9)), LOWER, UPPER)
            population[0], population[1] = mean, best
            scores = list(pool.map(candidate, [(p, cases, jacobian) for p in population]))
            idx = np.argsort([score[0] for score in scores])[: max(3, args.population // 4)]
            elite = population[idx]
            mean = 0.25 * mean + 0.75 * elite.mean(axis=0)
            std = np.maximum(
                0.25 * std + 0.75 * elite.std(axis=0),
                [0.015, 0.015, 0.015, 0.015, 0.008, 0.012, 0.004, 0.006, 0.012],
            )
            proposals = [population[idx[0]], mean, best]
            valid = list(
                pool.map(candidate, [(p, validation_cases(), jacobian) for p in proposals])
            )
            winner = int(np.argmin([v[0] for v in valid]))
            if valid[winner][0] < best_cost:
                best, best_cost = proposals[winner].copy(), valid[winner][0]
            steps += sum(r["samples"] for _, rs in scores for r in rs)
            metadata = {
                "action_mode": "segments_four",
                "reservoir_column": None,
                "training_seed": args.seed,
                "generation": generation + 1,
                "training_steps": steps,
                "validation_cost": best_cost,
                "source_manifest_sha256": source_hash,
                "test_used_for_selection": False,
                "training_families": ["sine", "multisine", "constant"],
                "amplitude_axis_limits_mm": (AXIS_LIMITS_M * 1000).tolist(),
                "plant": "coursework four-active model; identity regulators; zero transport delay; pneumatic lag retained",
                "initial_parameters": INITIAL.tolist(),
            }
            TipPolicy(best, jacobian, NEUTRAL).save(output / "policy.json", metadata)
            history.append(
                {
                    "generation": generation + 1,
                    "training_steps": steps,
                    "training_cost": min(s[0] for s in scores),
                    "validation_cost": best_cost,
                    "best": best.tolist(),
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                }
            )
            (output / "training.json").write_text(
                json.dumps(
                    {
                        "args": vars(args),
                        "source_hash": source_hash,
                        "initial_parameters": INITIAL.tolist(),
                        "jacobian_m_per_psi": jacobian.tolist(),
                        "history": history,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(history[-1]), flush=True)


def evaluate_job(job):
    case, parameters, jacobian, kind, pid_gains, manifest, path = job
    return run_case(case, parameters, jacobian, kind, pid_gains, manifest, path)


def summarize(results):
    summary = {}
    for kind in CONTROLLERS:
        rows = [r for r in results if r["controller"] == kind]
        summary[kind] = {
            "episodes": len(rows),
            "completed": sum(r["completed"] for r in rows),
            "mean_rmse_mm": float(np.mean([r["rmse_mm"] for r in rows])),
            "pooled_rmse_mm": float(
                np.sqrt(
                    np.average(
                        [r["rmse_mm"] ** 2 for r in rows], weights=[r["samples"] for r in rows]
                    )
                )
            ),
            "mean_steady_rmse_mm": float(np.mean([r["steady_rmse_mm"] for r in rows])),
            "worst_rmse_mm": max(r["rmse_mm"] for r in rows),
            "worst_sample_error_mm": max(r["max_error_mm"] for r in rows),
            "faults": sum(r["faults"] for r in rows),
            "command_bound_violations": sum(r["command_bound_violations"] for r in rows),
            "command_slew_violations": sum(r["command_slew_violations"] for r in rows),
        }
    return summary


def evaluate(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise ValueError("Use a fresh evaluation output directory")
    (output / "traces").mkdir(exist_ok=True)
    policy_path = Path(args.policy)
    policy_bytes = policy_path.read_bytes()
    policy = TipPolicy.load(policy_path)
    if policy.action_size != 4 or not np.array_equal(policy.neutral_psi, NEUTRAL):
        raise ValueError("four-output policy and four 4.5 psi neutral commands required")
    policy_hash = hashlib.sha256(policy_bytes).hexdigest()
    source_hash = source_snapshot(output)
    (output / "frozen-policy.json").write_bytes(policy_bytes)
    # Tune PID on validation only, before opening any test episodes.
    choices = [(kp, ki, kd) for kp in (0.7, 1.5, 2.5) for ki in (0.15, 0.5) for kd in (0.1, 0.5)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            (c, INITIAL, policy.jacobian_m_per_psi, "pid", g, None, None)
            for g in choices
            for c in validation_cases()
        ]
        tuned = list(pool.map(evaluate_job, jobs))
        costs = [
            np.mean([r["cost"] for r in tuned[i * 6 : (i + 1) * 6]]) for i in range(len(choices))
        ]
        gains = choices[int(np.argmin(costs))]
        print(json.dumps({"pid_validation_cost": min(costs), "pid_gains": gains}), flush=True)
        cases = [(case, None, "held-out") for case in test_cases()]
        manifests = []
        for family_index, family in enumerate(("random_multisine", "irregular_waypoints")):
            for i in range(12):
                seed = 2026102800 + family_index * 100 + i
                _, manifest = generate_reference(family, seed, i % 2 == 0)
                manifest["name"] = f"{family}-{i:02d}"
                manifests.append(manifest)
                for randomized in (False, True):
                    name = manifest["name"] + ("-randomized" if randomized else "-nominal")
                    case = TipCase(
                        name,
                        family,
                        seed,
                        2027102800 + 1000 * family_index + 2 * i + int(randomized),
                        duration_s=30.0,
                        randomized=randomized,
                    )
                    cases.append((case, manifest, "fresh-random"))
        jobs = []
        for case, manifest, suite in cases:
            for kind in CONTROLLERS:
                params = INITIAL if kind == "initial" else policy.parameters
                path = str(output / "traces" / f"{case.name}-{kind}.npz")
                jobs.append((case, params, policy.jacobian_m_per_psi, kind, gains, manifest, path))
        results = []
        for idx, result in enumerate(pool.map(evaluate_job, jobs)):
            result["suite"] = cases[idx // 4][2]
            result["trace"] = f"traces/{result['case']['name']}-{result['controller']}.npz"
            results.append(result)
            if idx % 4 == 3:
                print(
                    json.dumps(
                        {
                            "case": result["case"]["name"],
                            "rmse": {r["controller"]: r["rmse_mm"] for r in results[-4:]},
                        }
                    ),
                    flush=True,
                )
    if policy_path.read_bytes() != policy_bytes:
        raise RuntimeError("Policy changed during evaluation")
    report = {
        "task": "3D Cartesian tip tracking with four active columns and no PRC",
        "policy": str(policy_path.resolve()),
        "frozen_policy_sha256": policy_hash,
        "evaluation_source_manifest_sha256": source_hash,
        "pid_gains": gains,
        "pid_validation_cost": min(costs),
        "policy_metadata": json.loads(policy_bytes)["metadata"],
        "reference_axis_limits_mm": (AXIS_LIMITS_M * 1000).tolist(),
        "control_hz": 100,
        "startup_included": True,
        "steady_from_s": 3.0,
        "ideal_cartesian_sensing": True,
        "no_test_training_or_selection": True,
        "held_out_scenarios": 42,
        "fresh_random_unique_paths": 24,
        "fresh_random_scenarios": 48,
        "trace_columns": TRACE_COLUMNS,
        "reference_manifests": manifests,
        "summary": {
            suite: summarize([r for r in results if r["suite"] == suite])
            for suite in ("held-out", "fresh-random")
        },
        "results": results,
        "interpretation": "Different plant from sealed-S1 digital twin. Same measured mechanics; no sealed reservoir, identity regulators and zero transport delay. No hardware or universal-reference claim.",
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("results", "reference_manifests")},
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(report["summary"]), flush=True)


def follow(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise ValueError("Use a fresh output directory")
    policy_bytes = Path(args.policy).read_bytes()
    policy = TipPolicy.load(args.policy)
    if policy.action_size != 4 or not np.array_equal(policy.neutral_psi, NEUTRAL):
        raise ValueError("four-column checkpoint required")
    reference = CartesianCSVReference.from_csv(args.reference)
    reference_hash = hashlib.sha256(Path(args.reference).read_bytes()).hexdigest()
    reference_maximum = polynomial_axis_extrema(reference)
    # Preserve the exact path interpolation used by the CSV runner.
    manifest = {
        "family": "irregular_waypoints",
        "times_s": reference.times.tolist(),
        "positions_m": reference.positions.tolist(),
    }
    duration = np.ceil(reference.duration_s * 100 - 1e-10) / 100
    case = TipCase(
        "custom-csv",
        "waypoints",
        0,
        args.seed,
        duration_s=float(duration),
        randomized=args.randomized,
    )
    metrics = run_case(
        case,
        policy.parameters,
        policy.jacobian_m_per_psi,
        reference_manifest=manifest,
        trace_path=output / "trace.npz",
    )
    if Path(args.policy).read_bytes() != policy_bytes:
        raise RuntimeError("Policy changed during control run")
    if hashlib.sha256(Path(args.reference).read_bytes()).hexdigest() != reference_hash:
        raise RuntimeError("Reference changed during control run")
    metrics.update(
        policy_sha256=hashlib.sha256(policy_bytes).hexdigest(),
        reference=str(Path(args.reference).resolve()),
        reference_duration_s=reference.duration_s,
        reference_sha256=reference_hash,
        maximum_reference_axis_offsets_mm=(1000 * reference_maximum).tolist(),
        within_trained_position_envelope=bool(np.all(reference_maximum <= AXIS_LIMITS_M + 1e-12)),
        trace_columns=TRACE_COLUMNS,
        reference_modified_online=False,
    )
    (output / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("evaluate")
    p.add_argument("--policy", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("follow")
    p.add_argument("--policy", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--randomized", action="store_true")
    args = parser.parse_args()
    {"train": train, "evaluate": evaluate, "follow": follow}[args.command](args)


if __name__ == "__main__":
    main()
