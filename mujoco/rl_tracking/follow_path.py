"""Follow a user-supplied Cartesian CSV path in the calibrated simulation.

The CSV header is ``time_s,x_mm,y_mm,z_mm``. Positions are offsets from the
measured tip position after neutral settling, not absolute world coordinates.
Times must start at zero and increase strictly. Knot velocities and
accelerations are estimated with NumPy gradients; a quintic Hermite polynomial
joins each pair of knots with continuous position, velocity, and acceleration.
Both endpoint derivatives are zero and the endpoint positions are held outside
the supplied time interval. The interpolated path can overshoot its knots.

Example (using the project's existing Python environment)::

    python -m rl_tracking.follow_path \
      --policy rl_tracking/runs/tip-cem-seed7/policy.json \
      --reference rl_tracking/examples/ellipse.csv \
      --output rl_tracking/runs/custom-ellipse

The controller receives only measured tip state and the five reference preview
samples in its saved contract. The same calibrated pressure, slew, and safety
checks used for training apply. A custom path is a simulation experiment; this
interface does not guarantee tracking of paths outside the tested workspace or
bandwidth. Results include full-horizon 3D errors, constraint checks, and CSV
traces. ``examples/ellipse.csv`` is an API example, not held-out test evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .tip_experiment import AXIS_LIMITS_M, TipCase, make_environment
from .tip_policy import PREVIEW_OFFSETS, TipPolicy


class CartesianCSVReference:
    """C2 quintic interpolation of Cartesian offsets, expressed internally in m."""

    def __init__(self, times_s, positions_m):
        self.times = np.asarray(times_s, dtype=float).copy()
        self.positions = np.asarray(positions_m, dtype=float).copy()
        if self.times.ndim != 1 or self.times.size < 2:
            raise ValueError("the reference needs at least two time samples")
        if self.positions.shape != (self.times.size, 3):
            raise ValueError("each time sample requires x_mm, y_mm, and z_mm")
        if not np.all(np.isfinite(self.times)) or not np.all(
            np.isfinite(self.positions)
        ):
            raise ValueError("reference times and positions must all be finite")
        if self.times[0] != 0.0:
            raise ValueError("reference time_s must start at zero")
        spacing = np.diff(self.times)
        if np.any(spacing <= 0.0):
            raise ValueError("reference time_s must increase strictly")
        with np.errstate(over="ignore", under="ignore"):
            squared_spacing = spacing**2
        if np.any(squared_spacing == 0.0) or not np.all(np.isfinite(squared_spacing)):
            raise ValueError("reference time spacing is outside the numerical range")

        edge_order = 2 if self.times.size >= 3 else 1
        self.velocities = np.gradient(
            self.positions, self.times, axis=0, edge_order=edge_order
        )
        self.accelerations = np.gradient(
            self.velocities, self.times, axis=0, edge_order=edge_order
        )
        self.velocities[[0, -1]] = 0.0
        self.accelerations[[0, -1]] = 0.0
        h = np.diff(self.times)[:, None]
        c0 = self.positions[:-1]
        c1 = h * self.velocities[:-1]
        c2 = 0.5 * h**2 * self.accelerations[:-1]
        displacement = self.positions[1:] - c0 - c1 - c2
        velocity = h * self.velocities[1:] - c1 - 2.0 * c2
        acceleration = h**2 * self.accelerations[1:] - 2.0 * c2
        self.coefficients = np.stack(
            [
                c0,
                c1,
                c2,
                10.0 * displacement - 4.0 * velocity + 0.5 * acceleration,
                -15.0 * displacement + 7.0 * velocity - acceleration,
                6.0 * displacement - 3.0 * velocity + 0.5 * acceleration,
            ],
            axis=1,
        )
        if not all(
            np.all(np.isfinite(value))
            for value in (self.velocities, self.accelerations, self.coefficients)
        ):
            raise ValueError("reference time spacing creates non-finite derivatives")

    @property
    def duration_s(self):
        return float(self.times[-1])

    @classmethod
    def from_csv(cls, path):
        required = ("time_s", "x_mm", "y_mm", "z_mm")
        rows = []
        with Path(path).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or any(
                k not in reader.fieldnames for k in required
            ):
                raise ValueError("CSV requires the header time_s,x_mm,y_mm,z_mm")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError("CSV column names must be unique")
            for line, row in enumerate(reader, start=2):
                try:
                    rows.append([float(row[k]) for k in required])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"invalid reference value on CSV line {line}"
                    ) from error
        if len(rows) < 2:
            raise ValueError("CSV requires at least two data rows")
        values = np.asarray(rows, dtype=float)
        return cls(values[:, 0], values[:, 1:4] / 1000.0)

    def sample(self, time_s):
        """Return position, velocity, and acceleration as three metre vectors."""
        t = float(time_s)
        if not np.isfinite(t):
            raise ValueError("reference sample time must be finite")
        if t <= self.times[0]:
            return self.positions[0].copy(), np.zeros(3), np.zeros(3)
        if t >= self.times[-1]:
            return self.positions[-1].copy(), np.zeros(3), np.zeros(3)
        segment = int(np.searchsorted(self.times, t, side="right") - 1)
        h = self.times[segment + 1] - self.times[segment]
        z = (t - self.times[segment]) / h
        c = self.coefficients[segment]
        position = c[0] + z * (c[1] + z * (c[2] + z * (c[3] + z * (c[4] + z * c[5]))))
        velocity = (
            c[1]
            + z * (2.0 * c[2] + z * (3.0 * c[3] + z * (4.0 * c[4] + z * 5.0 * c[5])))
        ) / h
        acceleration = (
            2.0 * c[2] + z * (6.0 * c[3] + z * (12.0 * c[4] + z * 20.0 * c[5]))
        ) / h**2
        return position, velocity, acceleration

    def preview(self, time_s):
        """Expose the five position/derivative samples required by TipPolicy."""
        samples = [self.sample(float(time_s) + offset) for offset in PREVIEW_OFFSETS]
        return tuple(np.stack([sample[i] for sample in samples]) for i in range(3))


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


def follow_path(
    policy_path, reference_path, output_path, *, seed=123, steady_from_s=3.0
):
    """Evaluate a frozen policy on a CSV reference without learning or selection."""
    if not np.isfinite(steady_from_s) or steady_from_s < 0.0:
        raise ValueError("steady_from_s must be finite and nonnegative")
    policy_path, reference_path = Path(policy_path), Path(reference_path)
    policy_bytes = policy_path.read_bytes()
    reference_bytes = reference_path.read_bytes()
    policy = TipPolicy.load(policy_path)
    reference = CartesianCSVReference.from_csv(reference_path)
    output = Path(output_path)
    input_paths = {policy_path.resolve(), reference_path.resolve()}
    if output.resolve() in input_paths or any(
        (output / name).resolve() in input_paths
        for name in ("trace.csv", "results.json")
    ):
        raise ValueError("output must be a directory separate from the input files")
    output.mkdir(parents=True, exist_ok=True)
    case = TipCase(
        name="user-csv",
        family="constant",
        reference_seed=0,
        domain_seed=seed,
        duration_s=reference.duration_s,
    )
    env, domain = make_environment(case)
    rows = []
    bound_violations = slew_violations = projected_steps = 0
    fault_count = 0
    terminated = truncated = False
    try:
        if not np.allclose(
            policy.neutral_psi, env.plant.neutral_action, atol=1e-12, rtol=0.0
        ):
            raise ValueError("saved policy neutral pressures do not match this plant")
        obs = env.reset()
        home = obs.plant.tip_position.copy()
        policy.reset()
        count = max(1, int(np.ceil(reference.duration_s / env.dt - 1e-12)))
        lower, upper = env.plant.pressure_bounds
        fill_rates = np.asarray(env.projector.fill_rates)
        vent_rates = np.asarray(env.projector.vent_rates)
        for _ in range(count):
            now = reference.sample(obs.time)
            preview = reference.preview(obs.time)
            previous = obs.previous_action.copy()
            command = policy.compute(
                position_offset_m=obs.plant.tip_position - home,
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
                np.any(delta > fill_rates * env.dt + 1e-8)
                or np.any(delta < -vent_rates * env.dt - 1e-8)
            )
            projected_steps += int(np.any(np.abs(command - applied) > 1e-8))
            measured = env._measured_action_pressures(obs.plant)
            rows.append(
                [
                    obs.time,
                    *(target * 1000.0),
                    *(actual * 1000.0),
                    np.linalg.norm(target - actual) * 1000.0,
                    *command,
                    *applied,
                    *measured,
                    np.rad2deg(obs.bend_angle),
                    np.rad2deg(obs.out_of_plane_angle),
                    float(result.info["faulted"]),
                ]
            )
            fault_count = int(result.info["fault_count"])
            terminated, truncated = result.terminated, result.truncated
            if terminated or truncated:
                break
    finally:
        env.close()

    trace = np.asarray(rows, dtype=float)
    error = trace[:, 1:4] - trace[:, 4:7]
    squared = np.sum(error**2, axis=1)
    steady = trace[:, 0] >= steady_from_s
    # Report the actually interpolated path, not only its knots. A reference
    # can leave the trained envelope between its supplied samples.
    reference_times = np.arange(count + 1, dtype=float) * env.dt
    reference_samples = [reference.sample(t) for t in reference_times]
    requested = np.stack([sample[0] for sample in reference_samples])
    velocities = np.stack([sample[1] for sample in reference_samples])
    metrics = {
        "task": "user CSV Cartesian tip-position tracking",
        "policy": str(policy_path.resolve()),
        "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
        "reference": str(reference_path.resolve()),
        "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "interpolation": "C2 quintic Hermite; gradient knot derivatives; endpoint derivatives zero; endpoint holds",
        "reference_units": "millimetre offsets relative to measured settled home",
        "home_m": home.tolist(),
        "domain": domain,
        "control_hz": 1.0 / env.dt,
        "preview_offsets_s": PREVIEW_OFFSETS.tolist(),
        "duration_requested_s": reference.duration_s,
        "duration_completed_s": float(trace[-1, 0]),
        "samples": len(rows),
        "expected_samples": count,
        "completed": len(rows) == count,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "faults": fault_count,
        "rmse_mm": float(np.sqrt(np.mean(squared))),
        "steady_from_s": steady_from_s,
        "steady_rmse_mm": float(np.sqrt(np.mean(squared[steady])))
        if np.any(steady)
        else None,
        "axis_rmse_mm": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "mean_error_mm": float(np.mean(np.sqrt(squared))),
        "p95_error_mm": float(np.percentile(np.sqrt(squared), 95.0)),
        "max_error_mm": float(np.sqrt(np.max(squared))),
        "command_bound_violations": bound_violations,
        "command_slew_violations": slew_violations,
        "command_lower_bounds_psi": lower.tolist(),
        "command_upper_bounds_psi": upper.tolist(),
        "fill_rates_psi_s": fill_rates.tolist(),
        "vent_rates_psi_s": vent_rates.tolist(),
        "projected_step_fraction": projected_steps / len(rows),
        "max_measured_pressure_psi": float(np.max(trace[:, 14:17])),
        "max_bend_deg": float(np.max(np.abs(trace[:, 17]))),
        "max_out_of_plane_deg": float(np.max(np.abs(trace[:, 18]))),
        "reference_max_axis_offsets_mm": (
            np.max(np.abs(requested), axis=0) * 1000.0
        ).tolist(),
        "reference_max_radius_mm": float(
            np.max(np.linalg.norm(requested, axis=1)) * 1000.0
        ),
        "reference_max_speed_mm_s": float(
            np.max(np.linalg.norm(velocities, axis=1)) * 1000.0
        ),
        "trained_axis_envelope_mm": (AXIS_LIMITS_M * 1000.0).tolist(),
        "reference_within_trained_axis_envelope_at_control_samples": bool(
            np.all(np.abs(requested) <= AXIS_LIMITS_M + 1e-12)
        ),
        "interpretation": "Custom simulation result; tracking and generalization are established only for the evaluated path and domain.",
        "trace_columns": list(TRACE_COLUMNS),
    }
    np.savetxt(
        output / "trace.csv",
        trace,
        delimiter=",",
        header=",".join(TRACE_COLUMNS),
        comments="",
        fmt="%.10g",
    )
    if (
        policy_path.read_bytes() != policy_bytes
        or reference_path.read_bytes() != reference_bytes
    ):
        raise RuntimeError(
            "an input file changed during evaluation; rerun with frozen inputs"
        )
    (output / "results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--steady-from-s", type=float, default=3.0)
    args = parser.parse_args()
    try:
        metrics = follow_path(
            args.policy,
            args.reference,
            args.output,
            seed=args.seed,
            steady_from_s=args.steady_from_s,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(metrics, indent=2))
    return (
        0
        if (
            metrics["completed"]
            and metrics["faults"] == 0
            and metrics["command_bound_violations"] == 0
            and metrics["command_slew_violations"] == 0
        )
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
