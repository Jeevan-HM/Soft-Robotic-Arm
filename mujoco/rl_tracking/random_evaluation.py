"""Frozen, matched random-reference Cartesian tracking evaluation.

This evaluates the existing policy; it performs no training or gain selection.
The default benchmark contains 24 independently generated 30-second paths, each
run in nominal and randomized plants with four matched controllers. References
are five-component random multisines or irregular C2 quintic waypoint curves.
Half of each family starts at a random reference offset, and half at zero.
Every path is globally scaled once before evaluation to the existing axis
envelope. No position clipping or online reference projection is performed.

Run with the project's Python environment::

    python -m rl_tracking.random_evaluation --workers 4

All controller traces are retained at the 100 Hz control rate as compressed
NumPy files; column labels and units are stored alongside each trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .follow_path import CartesianCSVReference
from .tip_experiment import (
    AXIS_LIMITS_M,
    NEUTRAL,
    CartesianPID,
    TipCase,
    make_environment,
    source_snapshot,
)
from .tip_policy import INITIAL_PARAMETERS, PREVIEW_OFFSETS, TipPolicy

REFERENCE_SEED_BASE = 2026102700
DOMAIN_SEED_BASE = 2027102700
PID_GAINS = (1.5, 0.5, 0.5)
CONTROLLERS = ("learned", "initial", "pid", "neutral")
TRACE_COLUMNS = (
    "time_s",
    "ref_x_mm",
    "ref_y_mm",
    "ref_z_mm",
    "tip_x_mm",
    "tip_y_mm",
    "tip_z_mm",
    "error_norm_mm",
    "requested_s2_psi",
    "requested_s3_psi",
    "requested_s4_psi",
    "cmd_s2_psi",
    "cmd_s3_psi",
    "cmd_s4_psi",
    "measured_s2_psi",
    "measured_s3_psi",
    "measured_s4_psi",
    "bend_deg",
    "out_of_plane_deg",
    "faulted",
)


class RandomMultiSineReference:
    """Analytic random 3D multisine, optionally with a C2 zero-start ramp."""

    def __init__(self, amplitudes_m, frequencies_hz, phases_rad, ramp_s=0.0):
        self.amplitudes = np.asarray(amplitudes_m, dtype=float)
        self.omega = 2.0 * np.pi * np.asarray(frequencies_hz, dtype=float)
        self.phases = np.asarray(phases_rad, dtype=float)
        self.ramp_s = float(ramp_s)
        if any(a.shape != (3, 5) for a in (self.amplitudes, self.omega, self.phases)):
            raise ValueError(
                "five finite sinusoid parameters per Cartesian axis required"
            )
        if not all(
            np.all(np.isfinite(a)) for a in (self.amplitudes, self.omega, self.phases)
        ):
            raise ValueError("finite sinusoid parameters required")
        if np.any(self.omega <= 0) or not np.isfinite(self.ramp_s) or self.ramp_s < 0:
            raise ValueError(
                "positive frequencies and nonnegative finite ramp required"
            )

    def sample(self, time_s):
        t = float(time_s)
        if not np.isfinite(t):
            raise ValueError("finite sample time required")
        phase = self.omega * t + self.phases
        p = np.sum(self.amplitudes * np.sin(phase), axis=1)
        v = np.sum(self.amplitudes * self.omega * np.cos(phase), axis=1)
        a = np.sum(-self.amplitudes * self.omega**2 * np.sin(phase), axis=1)
        if self.ramp_s and t < self.ramp_s:
            if t <= 0:
                return np.zeros(3), np.zeros(3), np.zeros(3)
            z = t / self.ramp_s
            s = 10 * z**3 - 15 * z**4 + 6 * z**5
            ds = (30 * z**2 - 60 * z**3 + 30 * z**4) / self.ramp_s
            dds = (60 * z - 180 * z**2 + 120 * z**3) / self.ramp_s**2
            return s * p, ds * p + s * v, dds * p + 2 * ds * v + s * a
        return p, v, a

    def preview(self, time_s):
        samples = [self.sample(float(time_s) + offset) for offset in PREVIEW_OFFSETS]
        return tuple(np.stack([s[i] for s in samples]) for i in range(3))


def polynomial_axis_extrema(reference):
    """Exact extrema of the interpolated quintics, including interior overshoot."""
    maximum = np.zeros(3)
    for coefficients in reference.coefficients:
        for axis in range(3):
            c = coefficients[:, axis]
            roots = np.polynomial.polynomial.polyroots(np.arange(1, 6) * c[1:])
            interior = [
                float(r.real) for r in roots if abs(r.imag) < 1e-10 and 0 < r.real < 1
            ]
            values = np.polynomial.polynomial.polyval([0.0, 1.0, *interior], c)
            maximum[axis] = max(maximum[axis], float(np.max(np.abs(values))))
    return maximum


def reference_from_manifest(manifest):
    if manifest["family"] == "random_multisine":
        return RandomMultiSineReference(
            manifest["amplitudes_m"],
            manifest["frequencies_hz"],
            manifest["phases_rad"],
            manifest["ramp_s"],
        )
    if manifest["family"] == "irregular_waypoints":
        return CartesianCSVReference(manifest["times_s"], manifest["positions_m"])
    raise ValueError(manifest["family"])


def generate_reference(family, seed, zero_start, duration_s=30.0):
    """Generate once, record all parameters, and globally bound the whole curve."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("positive finite duration required")
    rng = np.random.default_rng(seed)
    manifest = {
        "family": family,
        "reference_seed": int(seed),
        "duration_s": float(duration_s),
        "start_mode": "zero" if zero_start else "random_offset",
        "axis_envelope_mm": (AXIS_LIMITS_M * 1000).tolist(),
        "global_scale_margin": 0.98,
        "online_reference_projection": False,
    }
    if family == "random_multisine":
        frequencies = rng.uniform(0.025, 0.20, size=(3, 5))
        phases = rng.uniform(-np.pi, np.pi, size=(3, 5))
        weights = rng.dirichlet(np.full(5, 2.0), size=3)
        raw_amplitudes = (
            AXIS_LIMITS_M[:, None] * rng.uniform(0.65, 1.35, (3, 1)) * weights
        )
        raw_bounds = np.sum(np.abs(raw_amplitudes), axis=1)
        scale = min(1.0, float(np.min(0.98 * AXIS_LIMITS_M / raw_bounds)))
        manifest.update(
            {
                "frequencies_hz": frequencies.tolist(),
                "phases_rad": phases.tolist(),
                "weights": weights.tolist(),
                "amplitudes_m": (raw_amplitudes * scale).tolist(),
                "ramp_s": 2.0 if zero_start else 0.0,
                "bound_method": "analytic sum of absolute sinusoid amplitudes; C2 ramp in [0,1]",
            }
        )
    elif family == "irregular_waypoints":
        intervals = rng.uniform(1.7, 3.6, size=11)
        times = np.concatenate([[0.0], np.cumsum(intervals)])
        times *= duration_s / times[-1]
        raw_positions = rng.uniform(-1.15, 1.15, size=(len(times), 3)) * AXIS_LIMITS_M
        if zero_start:
            raw_positions[0] = 0.0
        raw_bounds = polynomial_axis_extrema(
            CartesianCSVReference(times, raw_positions)
        )
        scale = min(1.0, float(np.min(0.98 * AXIS_LIMITS_M / raw_bounds)))
        manifest.update(
            {
                "times_s": times.tolist(),
                "positions_m": (raw_positions * scale).tolist(),
                "raw_positions_m": raw_positions.tolist(),
                "interpolation": "existing CartesianCSVReference C2 quintic Hermite with gradient knot derivatives and zero endpoint derivatives",
                "bound_method": "all polynomial derivative roots plus endpoints on every interpolated segment",
            }
        )
    else:
        raise ValueError(family)
    manifest["global_rescaling_factor"] = scale
    manifest["raw_axis_max_or_guaranteed_bound_mm"] = (raw_bounds * 1000).tolist()
    manifest["axis_max_or_guaranteed_bound_mm"] = (raw_bounds * scale * 1000).tolist()
    reference = reference_from_manifest(manifest)
    sample_times = np.linspace(0, duration_s, round(duration_s * 100) + 1)
    samples = [reference.sample(t) for t in sample_times]
    positions = np.stack([s[0] for s in samples])
    manifest.update(
        {
            "initial_reference_mm": (reference.sample(0)[0] * 1000).tolist(),
            "sampled_max_axis_offsets_mm": (
                np.max(np.abs(positions), axis=0) * 1000
            ).tolist(),
            "sampled_max_radius_mm": float(
                np.max(np.linalg.norm(positions, axis=1)) * 1000
            ),
            "sampled_max_speed_mm_s": float(
                max(np.linalg.norm(s[1]) for s in samples) * 1000
            ),
            "sampled_max_acceleration_mm_s2": float(
                max(np.linalg.norm(s[2]) for s in samples) * 1000
            ),
            "bound_verified": bool(np.all(raw_bounds * scale <= AXIS_LIMITS_M + 1e-12)),
        }
    )
    return reference, manifest


def trace_metrics(
    trace, *, expected_samples, dt, neutral_psi=NEUTRAL, steady_from_s=3.0
):
    """Score every observed sample, including startup, with explicit units."""
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 2 or trace.shape[1] != len(TRACE_COLUMNS) or not len(trace):
        raise ValueError("a nonempty trace with the documented columns is required")
    error = trace[:, 1:4] - trace[:, 4:7]
    distance = np.linalg.norm(error, axis=1)
    steady = trace[:, 0] >= steady_from_s
    pressure = trace[:, 11:14]
    delta = np.diff(np.vstack([neutral_psi, pressure]), axis=0)

    def tracking(mask):
        e = error[mask]
        if not len(e):
            return None
        d = np.linalg.norm(e, axis=1)
        return {
            "rmse_mm": float(np.sqrt(np.mean(np.sum(e**2, axis=1)))),
            "axis_rmse_mm": np.sqrt(np.mean(e**2, axis=0)).tolist(),
            "mean_error_mm": float(np.mean(d)),
            "p95_error_mm": float(np.percentile(d, 95)),
            "p99_error_mm": float(np.percentile(d, 99)),
            "max_error_mm": float(np.max(d)),
            "axis_bias_mm": np.mean(e, axis=0).tolist(),
        }

    full = tracking(np.ones(len(trace), dtype=bool))
    settled = tracking(steady)
    return {
        **full,
        "steady_from_s": steady_from_s,
        "steady_samples": int(np.sum(steady)),
        "steady_rmse_mm": settled["rmse_mm"] if settled else None,
        "steady": settled,
        "samples": len(trace),
        "expected_samples": expected_samples,
        "completed": len(trace) == expected_samples,
        "duration_completed_s": float(trace[-1, 0]),
        "fraction_below_0_5mm": float(np.mean(distance < 0.5)),
        "fraction_below_1mm": float(np.mean(distance < 1.0)),
        "command_rms_deviation_from_neutral_psi": float(
            np.sqrt(np.mean((pressure - neutral_psi) ** 2))
        ),
        "command_axis_rms_deviation_from_neutral_psi": np.sqrt(
            np.mean((pressure - neutral_psi) ** 2, axis=0)
        ).tolist(),
        "command_total_variation_psi": float(np.sum(np.abs(delta))),
        "command_axis_total_variation_psi": np.sum(np.abs(delta), axis=0).tolist(),
        "command_mean_absolute_slew_psi_s": float(np.mean(np.abs(delta)) / dt),
        "command_max_absolute_slew_psi_s": float(np.max(np.abs(delta)) / dt),
        "max_command_pressure_psi": float(np.max(pressure)),
        "min_command_pressure_psi": float(np.min(pressure)),
        "max_measured_pressure_psi": float(np.max(trace[:, 14:17])),
        "min_measured_pressure_psi": float(np.min(trace[:, 14:17])),
        "max_bend_deg": float(np.max(np.abs(trace[:, 17]))),
        "max_out_of_plane_deg": float(np.max(np.abs(trace[:, 18]))),
    }


def run_scenario(job):
    """Run matched plants with identical seeds and no changes to reference or gains."""
    manifest, randomized, domain_seed, policy_path, policy_hash, output_path = job
    policy_bytes = Path(policy_path).read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != policy_hash:
        raise RuntimeError("frozen checkpoint changed before evaluation")
    reference = reference_from_manifest(manifest)
    scenario_name = manifest["name"] + ("-randomized" if randomized else "-nominal")
    case = TipCase(
        scenario_name,
        "constant",
        manifest["reference_seed"],
        domain_seed,
        duration_s=manifest["duration_s"],
        randomized=randomized,
    )
    results = []
    for controller in CONTROLLERS:
        started = time.perf_counter()
        policy = TipPolicy.load(policy_path)
        if controller == "initial":
            policy.parameters = INITIAL_PARAMETERS.copy()
        pid = CartesianPID(policy.jacobian_m_per_psi, PID_GAINS)
        env, domain = make_environment(case)
        rows = []
        faults = bound_violations = slew_violations = projected_steps = 0
        terminated = truncated = False
        try:
            obs = env.reset()
            home = obs.plant.tip_position.copy()
            expected = round(case.duration_s / env.dt)
            lower, upper = env.plant.pressure_bounds
            fill = np.asarray(env.projector.fill_rates)
            vent = np.asarray(env.projector.vent_rates)
            for _ in range(expected):
                now = reference.sample(obs.time)
                pos = obs.plant.tip_position - home
                previous = obs.previous_action.copy()
                if controller == "neutral":
                    command = policy.neutral_psi.copy()
                elif controller == "pid":
                    command = pid.compute(pos, obs.plant.tip_velocity, now, env.dt)
                else:
                    preview = reference.preview(obs.time)
                    command = policy.compute(
                        position_offset_m=pos,
                        velocity_m_s=obs.plant.tip_velocity,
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
                bound_violations += int(
                    np.any(applied < lower - 1e-8) or np.any(applied > upper + 1e-8)
                )
                slew_violations += int(
                    np.any(delta > fill * env.dt + 1e-8)
                    or np.any(delta < -vent * env.dt - 1e-8)
                )
                projected_steps += int(np.any(np.abs(command - applied) > 1e-8))
                measured = env._measured_action_pressures(obs.plant)
                rows.append(
                    [
                        obs.time,
                        *(target * 1000),
                        *(actual * 1000),
                        np.linalg.norm(target - actual) * 1000,
                        *command,
                        *applied,
                        *measured,
                        np.rad2deg(obs.bend_angle),
                        np.rad2deg(obs.out_of_plane_angle),
                        float(result.info["faulted"]),
                    ]
                )
                faults = int(result.info["fault_count"])
                terminated, truncated = result.terminated, result.truncated
                if terminated or truncated:
                    break
        finally:
            env.close()
        trace = np.asarray(rows, dtype=float)
        trace_path = Path(output_path) / "traces" / f"{scenario_name}-{controller}.npz"
        np.savez_compressed(trace_path, trace=trace, columns=np.asarray(TRACE_COLUMNS))
        results.append(
            {
                "scenario": scenario_name,
                "reference_name": manifest["name"],
                "family": manifest["family"],
                "start_mode": manifest["start_mode"],
                "reference_seed": manifest["reference_seed"],
                "domain_seed": domain_seed,
                "randomized": randomized,
                "domain": domain,
                "controller": controller,
                "policy_sha256": policy_hash,
                "home_m": home.tolist(),
                "control_hz": 1 / env.dt,
                "duration_requested_s": case.duration_s,
                **trace_metrics(trace, expected_samples=expected, dt=env.dt),
                "faults": faults,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "command_bound_violations": bound_violations,
                "command_slew_violations": slew_violations,
                "projected_step_fraction": projected_steps / len(rows),
                "command_lower_bounds_psi": lower.tolist(),
                "command_upper_bounds_psi": upper.tolist(),
                "fill_rates_psi_s": fill.tolist(),
                "vent_rates_psi_s": vent.tolist(),
                "trace": str(trace_path.relative_to(Path(output_path))),
                "wall_s": time.perf_counter() - started,
            }
        )
    return results


def summarize(results, trace_root=None):
    """Trial-weighted summaries; mean trial RMSE is not pooled sample RMSE."""
    summary = {}
    for kind in CONTROLLERS:
        group = [r for r in results if r["controller"] == kind]
        rmse = np.array([r["rmse_mm"] for r in group])
        sample_count = np.array([r["samples"] for r in group])
        steady_count = np.array([r["steady_samples"] for r in group])
        summary[kind] = {
            "episodes": len(group),
            "completed_episodes": sum(r["completed"] for r in group),
            "faults": sum(r["faults"] for r in group),
            "mean_trial_rmse_mm": float(np.mean(rmse)),
            "median_trial_rmse_mm": float(np.median(rmse)),
            "std_trial_rmse_mm": float(np.std(rmse)),
            "worst_trial_rmse_mm": float(np.max(rmse)),
            "pooled_rmse_mm": float(
                np.sqrt(np.sum(rmse**2 * sample_count) / np.sum(sample_count))
            ),
            "pooled_steady_rmse_mm": float(
                np.sqrt(
                    np.sum(
                        np.array([r["steady_rmse_mm"] for r in group]) ** 2
                        * steady_count
                    )
                    / np.sum(steady_count)
                )
            ),
            "pooled_mean_error_mm": float(
                np.sum(np.array([r["mean_error_mm"] for r in group]) * sample_count)
                / np.sum(sample_count)
            ),
            "pooled_fraction_below_0_5mm": float(
                np.sum(
                    np.array([r["fraction_below_0_5mm"] for r in group]) * sample_count
                )
                / np.sum(sample_count)
            ),
            "pooled_fraction_below_1mm": float(
                np.sum(
                    np.array([r["fraction_below_1mm"] for r in group]) * sample_count
                )
                / np.sum(sample_count)
            ),
            "mean_trial_steady_rmse_mm": float(
                np.mean([r["steady_rmse_mm"] for r in group])
            ),
            "mean_trial_mean_error_mm": float(
                np.mean([r["mean_error_mm"] for r in group])
            ),
            "mean_trial_p95_error_mm": float(
                np.mean([r["p95_error_mm"] for r in group])
            ),
            "mean_trial_p99_error_mm": float(
                np.mean([r["p99_error_mm"] for r in group])
            ),
            "worst_sample_error_mm": max(r["max_error_mm"] for r in group),
            "mean_axis_rmse_mm": np.mean(
                [r["axis_rmse_mm"] for r in group], axis=0
            ).tolist(),
            "mean_axis_bias_mm": np.mean(
                [r["axis_bias_mm"] for r in group], axis=0
            ).tolist(),
            "mean_command_rms_deviation_from_neutral_psi": float(
                np.mean([r["command_rms_deviation_from_neutral_psi"] for r in group])
            ),
            "mean_command_total_variation_psi": float(
                np.mean([r["command_total_variation_psi"] for r in group])
            ),
            "mean_projected_step_fraction": float(
                np.mean([r["projected_step_fraction"] for r in group])
            ),
            "bound_violations": sum(r["command_bound_violations"] for r in group),
            "slew_violations": sum(r["command_slew_violations"] for r in group),
        }
        if trace_root is not None:
            distances, steady_distances = [], []
            for r in group:
                with np.load(Path(trace_root) / r["trace"]) as saved:
                    trace = saved["trace"]
                    distances.append(trace[:, 7])
                    steady_distances.append(trace[trace[:, 0] >= 3.0, 7])
            d = np.concatenate(distances)
            sd = np.concatenate(steady_distances)
            summary[kind].update(
                {
                    "pooled_p95_error_mm": float(np.percentile(d, 95)),
                    "pooled_p99_error_mm": float(np.percentile(d, 99)),
                    "pooled_steady_p95_error_mm": float(np.percentile(sd, 95)),
                    "pooled_steady_p99_error_mm": float(np.percentile(sd, 99)),
                }
            )
    learned = {r["scenario"]: r for r in results if r["controller"] == "learned"}
    paired = {}
    for kind in CONTROLLERS[1:]:
        group = [r for r in results if r["controller"] == kind]
        relative = (
            np.array(
                [1 - learned[r["scenario"]]["rmse_mm"] / r["rmse_mm"] for r in group]
            )
            * 100
        )
        paired[kind] = {
            "learned_lower_rmse_scenarios": int(np.sum(relative > 0)),
            "scenarios": len(group),
            "reduction_of_mean_trial_rmse_percent": float(
                100
                * (
                    1
                    - summary["learned"]["mean_trial_rmse_mm"]
                    / summary[kind]["mean_trial_rmse_mm"]
                )
            ),
            "mean_paired_relative_reduction_percent": float(np.mean(relative)),
            "min_paired_relative_reduction_percent": float(np.min(relative)),
        }
    return {"controllers": summary, "matched_comparisons": paired}


def evaluate(policy_path, output_path, workers=4):
    output = Path(output_path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise ValueError(
            "output already contains a completed evaluation; use a fresh directory"
        )
    (output / "traces").mkdir(exist_ok=True)
    (output / "references").mkdir(exist_ok=True)
    policy_path = Path(policy_path).resolve()
    policy_bytes = policy_path.read_bytes()
    policy_hash = hashlib.sha256(policy_bytes).hexdigest()
    policy = TipPolicy.load(policy_path)
    if (
        not np.array_equal(policy.neutral_psi, NEUTRAL)
        or policy.integral_limit_m_s != 0.006
    ):
        raise ValueError(
            "checkpoint neutral/integral contract differs from this benchmark"
        )
    source_hash = source_snapshot(output)
    (output / "frozen-policy.json").write_bytes(policy_bytes)
    frozen_path = output / "frozen-policy.json"
    manifests, jobs = [], []
    for family_index, family in enumerate(("random_multisine", "irregular_waypoints")):
        for index in range(12):
            seed = REFERENCE_SEED_BASE + 100 * family_index + index
            reference, manifest = generate_reference(family, seed, index % 2 == 0)
            manifest["name"] = f"{family}-{index:02d}"
            manifests.append(manifest)
            prefix = output / "references" / manifest["name"]
            prefix.with_suffix(".json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            if family == "irregular_waypoints":
                np.savetxt(
                    prefix.with_suffix(".csv"),
                    np.column_stack([reference.times, reference.positions * 1000]),
                    delimiter=",",
                    header="time_s,x_mm,y_mm,z_mm",
                    comments="",
                    fmt="%.15g",
                )
            for randomized in (False, True):
                # Same path; a separate fresh plant seed per nominal/randomized scenario.
                domain_seed = (
                    DOMAIN_SEED_BASE + 1000 * family_index + 2 * index + int(randomized)
                )
                jobs.append(
                    (
                        manifest,
                        randomized,
                        domain_seed,
                        str(frozen_path),
                        policy_hash,
                        str(output),
                    )
                )
    protocol = {
        "task": "frozen Cartesian tip-position controller on fresh random references",
        "policy": str(policy_path),
        "frozen_policy_sha256": policy_hash,
        "evaluation_source_manifest_sha256": source_hash,
        "pid_gains": list(PID_GAINS),
        "pid_gain_source": "previous validation selection; fixed before new tests",
        "reference_seed_base": REFERENCE_SEED_BASE,
        "domain_seed_base": DOMAIN_SEED_BASE,
        "unique_paths": len(manifests),
        "scenarios": len(jobs),
        "controllers": list(CONTROLLERS),
        "episodes": len(jobs) * len(CONTROLLERS),
        "duration_s": 30.0,
        "control_hz": 100,
        "startup_included": True,
        "steady_from_s": 3.0,
        "preview_offsets_s": PREVIEW_OFFSETS.tolist(),
        "no_new_test_training_or_selection": True,
        "start_modes": "six zero-start and six random-offset starts per family; plant always starts at measured settled home",
        "reference_scaling": "one recorded global factor per path before any controller evaluation; axis bounds guaranteed over continuous interpolation",
        "illustrative_scenarios_fixed_before_evaluation": [
            "random_multisine-00-randomized",
            "irregular_waypoints-01-randomized",
        ],
        "measurement_assumptions": "Policy/PID receive ideal simulator tip position and velocity; randomized sensor noise is applied to pressure measurement only, not Cartesian state.",
        "metric_definitions": {
            "rmse_mm": "sqrt(mean over time of error_x^2+error_y^2+error_z^2)); no division by Cartesian dimension",
            "pooled_rmse_mm": "sqrt(sum of squared 3D errors over every retained sample divided by sample count)",
            "mean_trial_rmse_mm": "arithmetic mean of individual scenario 3D RMSE values",
            "steady": "samples at time>=3s; full metrics retain startup",
            "pressure_effort": "RMS of applied command minus neutral across all times and three channels, in psi; not energy",
            "pressure_variation": "sum of absolute applied pressure command increments across three channels, including initial increment from neutral, in psi",
        },
        "interpretation": "Simulation evidence in a small relative workspace and stated reference bandwidth; no universal-reference or hardware guarantee. Learned and initial use preview; PID uses current reference position and analytic velocity.",
        "trace_columns": list(TRACE_COLUMNS),
        "reference_manifests": manifests,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(run_scenario, jobs):
            results.extend(group)
            print(
                json.dumps(
                    {
                        "scenario": group[0]["scenario"],
                        "rmse_mm": {r["controller"]: r["rmse_mm"] for r in group},
                        "completed": all(r["completed"] for r in group),
                        "faults": sum(r["faults"] for r in group),
                    }
                ),
                flush=True,
            )
            (output / "partial-results.json").write_text(
                json.dumps(results, indent=2) + "\n"
            )
    if (
        policy_path.read_bytes() != policy_bytes
        or frozen_path.read_bytes() != policy_bytes
    ):
        raise RuntimeError("policy changed during frozen evaluation")
    report = {
        **protocol,
        **summarize(results, output),
        "results": results,
        "wall_s": time.perf_counter() - started,
    }
    report["by_family"] = {
        family: summarize([r for r in results if r["family"] == family], output)
        for family in ("random_multisine", "irregular_waypoints")
    }
    report["by_domain"] = {
        name: summarize([r for r in results if r["randomized"] == randomized], output)
        for name, randomized in (("nominal", False), ("randomized", True))
    }
    report["by_start_mode"] = {
        mode: summarize([r for r in results if r["start_mode"] == mode], output)
        for mode in ("zero", "random_offset")
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "summary.json").write_text(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("results", "reference_manifests")
            },
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# Fresh random-reference evaluation",
        "",
        report["interpretation"],
        "",
        "24 unique random 30-second paths × nominal/randomized plant = 48 matched scenarios, each evaluated with four frozen controllers (192 episodes). Half the paths per family start at zero; half start at random reference offsets. Plant starts at its measured settled home.",
        "",
        "| Controller | Mean trial RMSE (mm) | Pooled RMSE (mm) | Pooled steady RMSE (mm) | Pooled P95 (mm) | Pooled P99 (mm) | Worst error (mm) | Complete | Faults |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in CONTROLLERS:
        s = report["controllers"][kind]
        lines.append(
            f"| {kind} | {s['mean_trial_rmse_mm']:.4f} | {s['pooled_rmse_mm']:.4f} | {s['pooled_steady_rmse_mm']:.4f} | {s['pooled_p95_error_mm']:.4f} | {s['pooled_p99_error_mm']:.4f} | {s['worst_sample_error_mm']:.4f} | {s['completed_episodes']}/{s['episodes']} | {s['faults']} |"
        )
    lines.extend(
        [
            "",
            "Learned-vs-baseline reductions compare the arithmetic mean of scenario RMSE values:",
            "",
        ]
    )
    for kind, comparison in report["matched_comparisons"].items():
        lines.append(
            f"- Versus {kind}: {comparison['reduction_of_mean_trial_rmse_percent']:.2f}% reduction; lower error in {comparison['learned_lower_rmse_scenarios']}/{comparison['scenarios']} scenarios."
        )
    lines.extend(
        [
            "",
            "All path parameters, the single global path scaling factor, exact interpolated waypoint bounds, domains, policy/source hashes, per-axis errors, bias, pressure metrics, and full 100 Hz traces are retained in this directory.",
            "",
            report["measurement_assumptions"],
            "",
            "PID gains were fixed at (1.5, 0.5, 0.5) from the previous validation set. No new test was used for training, tuning, or selecting the policy. Learned and initial controllers receive five future reference samples; PID receives the current reference and its analytic velocity. This is a comparison of complete controller designs, not an isolated proof of RL superiority.",
            "",
            "Pressure effort is command RMS deviation from neutral in psi; variation is summed absolute command changes in psi, not physical energy. Metrics include startup; steady metrics begin at 3 s. Pooled RMSE takes the square root only after pooling all squared 3D errors.",
            "",
            f"Frozen policy SHA-256: `{policy_hash}`",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "controllers": report["controllers"],
                "matched_comparisons": report["matched_comparisons"],
                "wall_s": report["wall_s"],
            }
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--policy", default="rl_tracking/runs/tip-cem-seed7/policy.json"
    )
    parser.add_argument(
        "--output", default="rl_tracking/runs/random-references-2026-10-27"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    evaluate(args.policy, args.output, args.workers)


if __name__ == "__main__":
    main()
