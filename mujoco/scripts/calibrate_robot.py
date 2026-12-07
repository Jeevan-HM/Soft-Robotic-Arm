"""Reproduce the initial v1 eight-regulator fit without touching the hardware.

Use a Python environment with NumPy and SciPy. All supplied complete runs
are calibration data; this older model is retained as a baseline fit.
Use refine_robot.py for the newer hysteresis/interaction calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.signal import cont2discrete, lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soft_robotic_arm.robot_data import REGULATORS, hold, load_robot_trial

DT = .05


def pressure_replay(time, command, initial, zero, gain, delay, tau):
    """Exact first-order state update on the actual, irregular sample clock."""
    pressure = zero+(initial-zero)*np.exp(-(time-time[0])/tau)
    changes = np.diff(np.r_[0., command])
    for i in np.flatnonzero(changes):
        elapsed = np.maximum(time-time[i]-delay, 0.)
        pressure += gain*changes[i]*(-np.expm1(-elapsed/tau))
    return pressure


def fit_pneumatics(trials):
    zeros = np.median([a.initial_pressure for a in trials], axis=0)
    gains, delays, taus = [], [], []
    for j in range(8):
        active = [a for a in trials if a.command[:, j].max() > 1.]
        def residual(v):
            gain, delay, tau = v
            errors = []
            for a in active:
                pred = pressure_replay(a.time, a.command[:, j], a.pressure[0, j],
                                       zeros[j], gain, delay, tau)
                mask = a.pressure_valid & (a.time < a.time[-1]-.1)
                errors.append(pred[mask]-a.pressure[mask, j])
            return np.concatenate(errors)
        result = least_squares(residual, [.9, .3, 1.],
                               bounds=([.2, 0., .05], [1.5, 3., 8.]),
                               diff_step=.01, loss="soft_l1", f_scale=.15,
                               max_nfev=120)
        gains.append(result.x[0]); delays.append(result.x[1]); taus.append(result.x[2])
    return zeros.tolist(), gains, delays, taus


def sampled(trial):
    time = trial.onset+np.arange(int((trial.time[-1]-trial.onset)/DT)+1)*DT
    pressure = hold(trial.time[trial.pressure_valid], trial.pressure[trial.pressure_valid], time)
    pose = hold(trial.time[trial.valid], trial.pose[trial.valid], time)
    mask = time < trial.time[-1]-.15
    return {"trial": trial, "time": time, "pressure": pressure, "pose": pose, "mask": mask}


def features(record, parameters, deadband=.1):
    omega = np.exp(parameters[0])
    power = np.r_[np.repeat(parameters[1], 5), parameters[2:5]]
    initial = record["trial"].initial_pressure
    pressure = record["pressure"]
    u = (np.maximum(pressure, 0.)+.15)**power-(np.maximum(initial, 0.)+.15)**power
    u[np.abs(pressure-initial) < deadband] = 0.
    num, den, _ = cont2discrete(([omega**2], [1., 2*omega, omega**2]), DT)
    return lfilter(num[0], den, u, axis=0)


def fit_response(trials):
    records = [sampled(a) for a in trials]
    y = np.concatenate([a["pose"][a["mask"]] for a in records])
    def objective(parameters, coefficients=False):
        x = np.concatenate([features(a, parameters)[a["mask"]] for a in records])
        # A modest ridge discourages very large, opposing pouch coefficients.
        coef = np.linalg.solve(x.T@x+.2*np.eye(8), x.T@y)
        if coefficients:
            return coef
        return float(np.mean(((x@coef-y)[:, :3]*1000.)**2))
    bounds = [(np.log(.5), np.log(30.))]+[(.35, 1.5)]*4
    result = minimize(objective, [np.log(8.), .65, .65, .65, .65],
                      bounds=bounds, method="Nelder-Mead",
                      options={"maxiter": 800, "xatol": 1e-5, "fatol": 1e-7})
    return result, objective(result.x, coefficients=True)


def audit_prc_archive(path):
    """Inspect the separate historical plumbing setup; never pool its targets.

    Its sealed A column is deliberately kept out of the active-A regression.
    The original packaged PRC model is still supplied for that experiment.
    """
    result = {"archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "conditions": [], "role": "separate historical sealed-reservoir setup; not pooled with active-A calibration"}
    with zipfile.ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist()
                           if n.endswith(".csv") and not n.startswith("__MACOSX/")):
            raw = archive.read(name)
            data = np.genfromtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", names=True)
            t = data["time"]
            active = np.column_stack([data[f"Measured_pressure_Segment_{k}"] for k in (2, 3, 4)])
            finite = active[np.isfinite(active).all(axis=1)]
            result["conditions"].append({"name": name, "sha256": hashlib.sha256(raw).hexdigest(),
                "rows": len(data), "duration_s": float(t[-1]-t[0]),
                "active_pressure_min_max_psi": [float(finite.min()), float(finite.max())],
                "missing_pressure_rows": int(len(data)-len(finite))})
    result["condition_count"] = len(result["conditions"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=ROOT/"data/experiments")
    parser.add_argument("--output", type=Path, default=ROOT/"output/robot_calibration_refined/v1-refit.json")
    parser.add_argument("--prc-archive", type=Path)
    parser.add_argument("--audit-output", type=Path, default=ROOT/"output/robot_calibration_2026-11-19/prc_archive_audit.json")
    args = parser.parse_args()
    from refine_robot import calibration_trials
    train, baselines = calibration_trials()
    zero, gain, delay, tau = fit_pneumatics(train)
    fit, coef = fit_response(train)
    payload = {
        "schema_version": 1, "regulators": list(REGULATORS),
        "model": "identified six-mode tip-pose response; native mass-spring dynamics; estimated interior backbone",
        "calibration_date": "2026-11-19", "timestep_s": .005,
        "command_max_psi": 10., "pressure_zero_psi": zero,
        "pressure_gain": gain, "pressure_delay_s": delay,
        "pressure_tau_fill_s": tau, "pressure_tau_vent_s": tau,
        "pressure_power": np.r_[np.repeat(fit.x[1], 5), fit.x[2:5]].tolist(),
        "pressure_softening_psi": .15, "pressure_deadband_psi": .1,
        "modal_omega_rad_s": float(np.exp(fit.x[0])), "compliance": coef.tolist(),
        "rest_tip_m": np.median([a.initial_tip for a in train], axis=0).tolist(),
        "source": {"training": [{"path": str(a.path.relative_to(ROOT)), **a.quality} for a in train],
                   "calibration": [{"path": str(a.path.relative_to(ROOT)), "data_role": "dynamic_calibration", **a.quality} for a in train],
                   "baseline_calibration": [{"path": str(a.path.relative_to(ROOT)), "data_role": "baseline_calibration", **a.quality} for a in baselines],
                   "data_role": "calibration_only", "validation": [], "testing": [],
                   "coordinate_frame": "RB003 minus RB002, rotated by baseline RB001 quaternion, then proper Y-up to Z-up rotation",
                   "fit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "fit": {"success": bool(fit.success), "objective_mse_mm2_per_axis": float(fit.fun),
                "translation_first": True, "orientation_fitted_after_pressure_features": True,
                "modal_omega_bounds_rad_s": [.5, 30.],
                "pressure_power_bounds": [.35, 1.5]},
        "limitations": [
            "Eight active regulators; do not substitute for historical sealed-A PRC plumbing.",
            "Actuator calibration covers zero and 10 psi commands; intermediate setpoints are interpolations.",
            "November training stages have no exhaust recovery interval; vent tau equals fill tau as an explicit unvalidated assumption.",
            "Combined-actuator coupling and exhaust hysteresis are not identifiable from single-actuator training alone.",
            "Native modes predict tip pose. Displayed backbone is interpolated, not a calibrated FEM strain/contact solution.",
            "Modal mass normalisation and stiffness are effective response parameters, not identified material properties.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+"\n")
    if args.prc_archive:
        audit = audit_prc_archive(args.prc_archive)
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(audit, indent=2)+"\n")
        print(f"Audited {audit['condition_count']} separate historical PRC conditions")
    print(f"Saved {args.output}")
    print("gain", np.round(gain, 3), "delay", np.round(delay, 3), "tau", np.round(tau, 3))
    print("omega", payload["modal_omega_rad_s"], "power", np.round(payload["pressure_power"], 3))


if __name__ == "__main__":
    main()
