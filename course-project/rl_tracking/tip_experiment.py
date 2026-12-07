"""Simulation-only 3D tip tracking with train/validation/test separation."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soft_robotic_arm as soft_arm_package
from course_project.experiment import (
    SimulationExperimentConfig,
    build_tracking_environment,
)
from course_project.references import (
    ComplexWaveformReference,
    ConstantReference,
    QuinticReference,
    SineReference,
    SmoothMultiSineReference,
)

from soft_robotic_arm import RobotCalibration, SoftArmSim, make_calibrated_sim

from .reference_signals import ChirpReference, RampedReference, WaypointReference
from .tip_policy import INITIAL_PARAMETERS, LOWER, PREVIEW_OFFSETS, UPPER, TipPolicy

NEUTRAL = np.array([4.5, 1.8, 4.5])
AXIS_LIMITS_M = np.array([0.0015, 0.0025, 0.0006])


@dataclass(frozen=True)
class TipCase:
    name: str
    family: str
    reference_seed: int
    domain_seed: int
    frequency_hz: float = 0.08
    duration_s: float = 24.0
    randomized: bool = False
    amplitude_scale: float = 1.0
    ramp_s: float = 0.0


class VectorReference:
    def __init__(self, case):
        self.case = case
        rng = np.random.default_rng(case.reference_seed)
        self.components = []
        a = AXIS_LIMITS_M * case.amplitude_scale
        for i in range(3):
            seed = case.reference_seed * 10 + i
            f = case.frequency_hz
            phase = float(rng.uniform(-np.pi, np.pi))
            if case.family == "sine":
                r = SineReference(a[i], f * (0.8 + 0.2 * i), phase_rad=phase)
            elif case.family == "multisine":
                r = SmoothMultiSineReference.from_seed(
                    a[i] * rng.dirichlet([3.0, 3.0, 3.0]),
                    f * np.array([0.55, 1.0, 1.7]),
                    seed=seed,
                )
            elif case.family == "constant":
                r = ConstantReference(float(a[i] * rng.choice([-1.0, 1.0])))
            elif case.family == "complex":
                r = ComplexWaveformReference(a[i], f, case.duration_s, seed)
            elif case.family == "chirp":
                r = ChirpReference(a[i], case.duration_s, seed)
            elif case.family == "waypoints":
                r = WaypointReference(a[i], case.duration_s, seed)
            elif case.family == "quintic":
                r = QuinticReference(
                    0.0,
                    a[i] * (-1 if (seed + case.reference_seed) % 2 else 1),
                    0.35 * case.duration_s,
                    0.1 * case.duration_s,
                )
            elif case.family == "ellipse":
                r = SineReference(
                    a[i] if i < 2 else 0.5 * a[i],
                    f if i < 2 else 0.5 * f,
                    phase_rad=np.pi / 2 if i == 0 else 0.0,
                )
            else:
                raise ValueError(case.family)
            self.components.append(
                RampedReference(r, case.ramp_s) if case.ramp_s else r
            )

    def sample(self, t):
        s = [r.sample(float(t)) for r in self.components]
        return tuple(
            np.array([getattr(x, k) for x in s])
            for k in ["position", "velocity", "acceleration"]
        )

    def preview(self, t):
        s = [self.sample(t + offset) for offset in PREVIEW_OFFSETS]
        return tuple(np.stack([x[i] for x in s]) for i in range(3))


def identify_jacobian():
    sim = make_calibrated_sim(seed=2, sensor_noise_psi=0.0)
    columns = []
    for i in range(3):
        tips = []
        for sign in [-1, 1]:
            sim.reset()
            for _ in range(1000):
                sim.step(NEUTRAL)
            u = NEUTRAL.copy()
            u[i] += 0.5 * sign
            for _ in range(1000):
                tip = sim.step(u)["tip_pos"].copy()
            tips.append(tip)
        columns.append(tips[1] - tips[0])
    sim.close()
    return np.stack(columns, axis=1)


def make_environment(case):
    cal = RobotCalibration.load()
    cfg = cal.make_arm_config()
    rng = np.random.default_rng(case.domain_seed)
    domain = {
        "mass_scale": 1.0,
        "stiffness_scale": 1.0,
        "pneumatic_scale": 1.0,
        "precharge_psi": 2.0,
        "pressure_noise_psi": 0.002,
    }
    if case.randomized:
        domain = {
            "mass_scale": float(rng.uniform(0.9, 1.1)),
            "stiffness_scale": float(rng.uniform(0.9, 1.1)),
            "pneumatic_scale": float(rng.uniform(0.85, 1.15)),
            "precharge_psi": float(rng.uniform(1.8, 2.2)),
            "pressure_noise_psi": float(rng.uniform(0.001, 0.004)),
        }
    cfg.mass *= domain["mass_scale"]
    cfg.tip_mass *= domain["mass_scale"]
    cfg.base_stiffness *= domain["stiffness_scale"]
    cfg.tau_pneumatic *= domain["pneumatic_scale"]
    kwargs = cal.simulator_kwargs("parallel", domain["precharge_psi"])
    kwargs["actuator_delay_s"] *= domain["pneumatic_scale"]
    kwargs["sensor_noise_psi"] = domain["pressure_noise_psi"]
    sim = SoftArmSim(
        cfg=cfg,
        control_hz=100.0,
        seed=case.domain_seed,
        reservoir_column=0,
        reservoir_pressure_psi=domain["precharge_psi"],
        **kwargs,
    )
    sim.uses_robot_calibration = True
    sim.set_pre_inflation(domain["precharge_psi"])
    env = build_tracking_environment(
        SimulationExperimentConfig(
            seed=case.domain_seed, settle_time_s=5.0, episode_duration_s=case.duration_s
        ),
        simulator=sim,
    )
    # The scalar bend reference is irrelevant to Cartesian scoring. The same
    # independent angle/pressure protection still guards every resulting state.
    env.reference_signal = ConstantReference(0.0)
    return env, domain


class CartesianPID:
    def __init__(self, jacobian, gains):
        self.inverse = np.linalg.inv(jacobian)
        self.kp, self.ki, self.kd = gains
        self.integral = np.zeros(3)

    def compute(self, pos, vel, reference, dt):
        error = reference[0] - pos
        self.integral = np.clip(self.integral + error * dt, -0.006, 0.006)
        return NEUTRAL + self.inverse @ (
            self.kp * error + self.ki * self.integral + self.kd * (reference[1] - vel)
        )


def run_case(
    case, parameters, jacobian, kind="learned", retain=False, pid_gains=(1.0, 0.2, 0.1)
):
    env, domain = make_environment(case)
    obs = env.reset()
    home = obs.plant.tip_position.copy()
    reference = VectorReference(case)
    policy = TipPolicy(np.asarray(parameters), jacobian, NEUTRAL)
    baseline = CartesianPID(jacobian, pid_gains)
    rows = []
    count = round(case.duration_s / env.dt)
    violations = 0
    lo, hi = env.plant.pressure_bounds
    started = time.perf_counter()
    for _ in range(count):
        now = reference.sample(obs.time)
        pos = obs.plant.tip_position - home
        vel = obs.plant.tip_velocity
        previous = obs.previous_action.copy()
        if kind == "neutral":
            command = NEUTRAL
        elif kind == "pid":
            command = baseline.compute(pos, vel, now, env.dt)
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
        applied = result.info["applied_action"]
        delta = applied - previous
        violations += int(
            np.any(applied < lo - 1e-8)
            or np.any(applied > hi + 1e-8)
            or np.any(delta > 0.06 + 1e-8)
            or np.any(delta < -0.08 - 1e-8)
        )
        measured = env._measured_action_pressures(obs.plant)
        rows.append(
            [
                obs.time,
                *(target * 1000),
                *(actual * 1000),
                *applied,
                *measured,
                float(result.info["faulted"]),
                np.sum(delta**2),
                np.rad2deg(obs.bend_angle),
                np.rad2deg(obs.out_of_plane_angle),
            ]
        )
        if result.terminated:
            break
    env.close()
    trace = np.asarray(rows)
    error = trace[:, 1:4] - trace[:, 4:7]
    squared = np.sum(error**2, axis=1)
    steady = trace[:, 0] >= 3.0
    cost = float(
        np.sum(squared) / count
        + 0.002 * np.sum(trace[:, 14]) / count
        + 1000.0 * (count - len(rows)) / count
        + 1000.0 * env.fault_count
    )
    metrics = {
        "case": asdict(case),
        "controller": kind,
        "domain": domain,
        "home_m": home.tolist(),
        "rmse_mm": float(np.sqrt(np.mean(squared))),
        "steady_rmse_mm": float(np.sqrt(np.mean(squared[steady])))
        if np.any(steady)
        else None,
        "mean_error_mm": float(np.mean(np.sqrt(squared))),
        "p95_error_mm": float(np.percentile(np.sqrt(squared), 95)),
        "max_error_mm": float(np.sqrt(np.max(squared))),
        "axis_rmse_mm": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "max_oop_deg": float(np.max(np.abs(trace[:, 16]))),
        "faults": env.fault_count,
        "completed": len(rows) == count,
        "samples": len(rows),
        "expected_samples": count,
        "command_slew_violations": violations,
        "max_measured_pressure_psi": float(np.max(trace[:, 10:13])),
        "cost": cost,
        "wall_s": time.perf_counter() - started,
    }
    return (metrics, trace) if retain else metrics


def _candidate(job):
    parameters, cases, jacobian = job
    rs = [run_case(c, parameters, jacobian) for c in cases]
    return float(np.mean([r["cost"] for r in rs])), rs


def training_cases(seed):
    rng = np.random.default_rng(seed)
    return [
        TipCase(
            f"train-{seed}-{i}",
            ["sine", "multisine", "constant"][i % 3],
            seed * 100 + i,
            seed * 100 + i + 50,
            float(rng.uniform(0.03, 0.12)),
            20.0,
            True,
            float(rng.uniform(0.5, 1.0)),
            2.0 if i % 3 != 1 else 0.0,
        )
        for i in range(6)
    ]


def validation_cases():
    return [
        TipCase(
            f"validation-{i}",
            ["sine", "multisine", "constant"][i % 3],
            50000 + i,
            51000 + i,
            [0.05, 0.10, 0.12][i % 3],
            24.0,
            i >= 3,
            1.0,
            2.0 if i % 3 == 2 else 0.0,
        )
        for i in range(6)
    ]


def source_snapshot(output):
    root = Path(__file__).resolve().parents[1]
    simulator_root = Path(soft_arm_package.__file__).resolve().parent
    paths = list(simulator_root.glob("*.py")) + list(
        (simulator_root / "data").glob("*.json")
    )
    paths += list((root / "src/course_project").rglob("*.py"))
    paths += list((root / "rl_tracking").glob("*.py"))
    manifest = {}
    for p in paths:
        if p.is_relative_to(root):
            rel = p.relative_to(root)
        else:
            rel = Path("dependencies/soft_robotic_arm") / p.relative_to(simulator_root)
        manifest[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
        dest = output / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    (output / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def train(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    source_hash = source_snapshot(output)
    jacobian = identify_jacobian()
    rng = np.random.default_rng(args.seed)
    mean = INITIAL_PARAMETERS.copy()
    std = np.array([0.12, 0.12, 0.12, 0.25, 0.10, 0.15, 0.04, 0.05, 0.15])
    history = []
    best = mean.copy()
    best_cost = _candidate((best, validation_cases(), jacobian))[0]
    steps = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for generation in range(args.generations):
            cases = training_cases(1000 + args.seed * 100 + generation)
            population = np.clip(
                rng.normal(mean, std, (args.population, 9)), LOWER, UPPER
            )
            population[0] = mean
            population[1] = best
            evaluated = list(
                pool.map(_candidate, [(p, cases, jacobian) for p in population])
            )
            costs = np.array([r[0] for r in evaluated])
            idx = np.argsort(costs)[: max(3, args.population // 4)]
            elites = population[idx]
            mean = 0.25 * mean + 0.75 * np.mean(elites, axis=0)
            std = np.maximum(
                0.25 * std + 0.75 * np.std(elites, axis=0),
                np.array(
                    [0.015, 0.015, 0.015, 0.015, 0.008, 0.012, 0.004, 0.006, 0.012]
                ),
            )
            candidates = [population[idx[0]], mean, best]
            valid = list(
                pool.map(
                    _candidate, [(p, validation_cases(), jacobian) for p in candidates]
                )
            )
            winner = int(np.argmin([r[0] for r in valid]))
            if valid[winner][0] < best_cost:
                best, best_cost = candidates[winner].copy(), valid[winner][0]
            steps += sum(r["samples"] for _, rs in evaluated for r in rs)
            metadata = {
                "training_seed": args.seed,
                "generation": generation + 1,
                "training_steps": steps,
                "validation_cost": best_cost,
                "source_manifest_sha256": source_hash,
                "test_used_for_selection": False,
                "training_families": ["sine", "multisine", "constant"],
                "amplitude_axis_limits_mm": (AXIS_LIMITS_M * 1000).tolist(),
                "base_frequency_hz": [0.03, 0.12],
                "domain_randomization": "mass/stiffness ±10%, pneumatic lag/delay ±15%, sealed precharge1.8–2.2psi",
            }
            TipPolicy(best, jacobian, NEUTRAL).save(output / "policy.json", metadata)
            entry = {
                "generation": generation + 1,
                "training_cost": float(np.min(costs)),
                "validation_cost": best_cost,
                "training_steps": steps,
                "best": best.tolist(),
                "mean": mean.tolist(),
                "std": std.tolist(),
            }
            history.append(entry)
            (output / "training.json").write_text(
                json.dumps(
                    {
                        "args": vars(args),
                        "source_hash": source_hash,
                        "initial_parameters": INITIAL_PARAMETERS.tolist(),
                        "jacobian_m_per_psi": jacobian.tolist(),
                        "history": history,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(entry), flush=True)


def test_cases():
    return [
        TipCase(
            f"test-{family}-{j}",
            family,
            80000 + i * 100 + j % 3,
            90000 + i * 100 + j,
            [0.05, 0.09, 0.12][j % 3],
            30.0,
            j >= 3,
        )
        for i, family in enumerate(
            ["sine", "multisine", "complex", "chirp", "waypoints", "quintic", "ellipse"]
        )
        for j in range(6)
    ]


def tune_pid(jacobian):
    choices = [
        (kp, ki, kd)
        for kp in [0.7, 1.5, 2.5]
        for ki in [0.15, 0.5]
        for kd in [0.1, 0.5]
    ]
    best = None
    for gains in choices:
        rs = [
            run_case(c, INITIAL_PARAMETERS, jacobian, "pid", pid_gains=gains)
            for c in validation_cases()
        ]
        cost = float(np.mean([r["cost"] for r in rs]))
        if best is None or cost < best[0]:
            best = (cost, gains)
    return best


def evaluate(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    policy_bytes = Path(args.policy).read_bytes()
    policy = TipPolicy.load(args.policy)
    policy_hash = hashlib.sha256(policy_bytes).hexdigest()
    # This experiment's fixed neutral and integral contract must match the
    # saved controller. Custom-policy deployment uses follow_path instead.
    if (
        not np.array_equal(policy.neutral_psi, NEUTRAL)
        or policy.integral_limit_m_s != 0.006
    ):
        raise ValueError(
            "checkpoint neutral/integral settings do not match this fixed benchmark"
        )
    evaluation_source_hash = source_snapshot(output)
    pid_cost, pid_gains = tune_pid(policy.jacobian_m_per_psi)
    print("PID validation selection", pid_cost, pid_gains, flush=True)
    results = []
    for case in test_cases():
        for kind in ["learned", "initial", "pid", "neutral"]:
            parameters = INITIAL_PARAMETERS if kind == "initial" else policy.parameters
            metrics, trace = run_case(
                case, parameters, policy.jacobian_m_per_psi, kind, True, pid_gains
            )
            results.append(metrics)
            np.savez_compressed(output / f"{case.name}-{kind}.npz", trace=trace)
        print(
            json.dumps(
                {
                    "case": case.name,
                    "rmse_mm": [r["rmse_mm"] for r in results[-4:]],
                    "completed": [r["completed"] for r in results[-4:]],
                }
            ),
            flush=True,
        )
    grouped = {
        k: [r for r in results if r["controller"] == k]
        for k in ["learned", "initial", "pid", "neutral"]
    }
    avg = lambda k: float(np.mean([r["rmse_mm"] for r in grouped[k]]))
    learned = grouped["learned"]
    acceptance = {
        "all_full_horizon": all(r["completed"] for r in learned),
        "no_faults": all(r["faults"] == 0 for r in learned),
        "no_command_or_slew_violations": all(
            r["command_slew_violations"] == 0 for r in learned
        ),
        "every_case_rmse_below_1mm": all(r["rmse_mm"] < 1.0 for r in learned),
        "every_case_steady_rmse_below_1mm": all(
            r["steady_rmse_mm"] is not None and r["steady_rmse_mm"] < 1.0
            for r in learned
        ),
        "mean_rmse_reduction_vs_neutral_at_least_50_percent": avg("learned")
        < 0.5 * avg("neutral"),
        "mean_rmse_better_than_pid": avg("learned") < avg("pid"),
    }
    if Path(args.policy).read_bytes() != policy_bytes:
        raise RuntimeError("policy changed during frozen evaluation")
    report = {
        "task": "3D Cartesian tip-position tracking",
        "frozen_policy_sha256": policy_hash,
        "policy": str(Path(args.policy).resolve()),
        "evaluation_source_manifest_sha256": evaluation_source_hash,
        "pid_validation_cost": pid_cost,
        "pid_gains": pid_gains,
        "startup_included": True,
        "steady_from_s": 3.0,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
        "summary": {
            **{k + "_mean_rmse_mm": avg(k) for k in grouped},
            "learned_worst_rmse_mm": max(r["rmse_mm"] for r in learned),
            "learned_worst_max_error_mm": max(r["max_error_mm"] for r in learned),
            "learned_worst_steady_rmse_mm": max(r["steady_rmse_mm"] for r in learned),
        },
        "results": results,
        "trace_columns": [
            "time_s",
            "ref_x_mm",
            "ref_y_mm",
            "ref_z_mm",
            "tip_x_mm",
            "tip_y_mm",
            "tip_z_mm",
            "cmd_s2_psi",
            "cmd_s3_psi",
            "cmd_s4_psi",
            "measured_s2_psi",
            "measured_s3_psi",
            "measured_s4_psi",
            "faulted",
            "command_delta_squared",
            "bend_deg",
            "out_of_plane_deg",
        ],
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "acceptance": acceptance,
                "passed": report["passed"],
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--output", default="runs/cartesian-training")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("evaluate")
    p.add_argument("--policy", required=True)
    p.add_argument("--output", default="runs/cartesian-held-out")
    args = parser.parse_args()
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
