"""Calibrate pressure, recovery, interactions and initial deformation.

All supplied complete robot runs are calibration data. None are reserved as
tests. Baseline-only logs calibrate setup registration/offsets, not actuation.
Recording setups use baseline RB002-RB001 geometry rather than filenames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, minimize

try:
    from numba import njit
except ImportError:
    # Optional acceleration only. The numerical model is the same in NumPy.
    def njit(function):
        return function

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soft_robotic_arm.robot_data import hold, load_robot_trial, rotation_vector

DT = .05
PAIRS = [(i, j) for i in range(4) for j in range(i+1, 4)]


def calibration_trials():
    singles = [load_robot_trial(p) for p in sorted((ROOT/"data/experiments").rglob("*.csv"))]
    combined = [load_robot_trial(p) for p in sorted((ROOT/"scripts/kai-ra/Holdout Results").rglob("*.csv"))]
    complete = singles+[a for a in combined if a.complete]
    baselines = [a for a in combined if not a.complete]
    if not complete:
        raise ValueError("no complete calibration recordings")
    return complete, baselines


def recording_contexts(trials, radius=.03):
    centers = []
    for a in trials:
        g = np.array(a.quality["base_mount_vector_m"])
        if not centers or min(np.linalg.norm(g-c) for c in centers) > radius:
            centers.append(g)
    centers = np.array(centers)
    # Use robust static marker geometry, not a moving tip, to identify setups.
    for _ in range(3):
        assignments = [int(np.argmin(np.linalg.norm(centers-a.quality["base_mount_vector_m"], axis=1))) for a in trials]
        centers = np.array([np.median([a.quality["base_mount_vector_m"] for a, j in zip(trials, assignments) if j == i], axis=0)
                            for i in range(len(centers))])
    return centers


def context_of(trial, centers):
    distances = np.linalg.norm(centers-trial.quality["base_mount_vector_m"], axis=1)
    return int(np.argmin(distances)), bool(distances.min() <= .03)


def sample(trial, centers):
    time = trial.onset+np.arange(int((trial.time[-1]-trial.onset)/DT)+1)*DT
    context, supported = context_of(trial, centers)
    return {"trial": trial, "time": time,
            "pressure": hold(trial.time[trial.pressure_valid], trial.pressure[trial.pressure_valid], time),
            "command": hold(trial.time, trial.command, time),
            "pose": hold(trial.time, trial.pose, time),
            "mask": hold(trial.time, trial.valid & trial.pressure_valid, time).astype(bool) & (time < trial.time[-1]-.15),
            "context": context, "supported": supported,
            "initial_pose": np.r_[trial.initial_tip, rotation_vector(trial.initial_rotation)]}


@njit
def pressure_trace(time, events, values, gain, fill_tau, vent_tau):
    out = np.zeros(len(time))
    state, goal, last, event = 0., 0., time[0], 0
    for i in range(len(time)):
        while event < len(events) and events[event] <= time[i]:
            tau = fill_tau if goal > state else vent_tau
            state = goal+(state-goal)*np.exp(-(events[event]-last)/tau)
            last = events[event]
            goal = gain*values[event]
            event += 1
        tau = fill_tau if goal > state else vent_tau
        state = goal+(state-goal)*np.exp(-(time[i]-last)/tau)
        last = time[i]
        out[i] = state
    return out


def fit_pressure(trials, centers):
    n = len(centers)
    gains, delays, fills, vents, vent_delays, observed = [], [], [], [], [], []
    for channel in range(8):
        records = []
        vent_observed = False
        for a in trials:
            if a.command[:, channel].max() <= 1.:
                continue
            mask = a.pressure_valid & (a.time >= a.onset-.1) & (a.time < a.time[-1]-.15)
            changes = np.diff(np.r_[0., a.command[:, channel]])
            ix = np.flatnonzero(changes)
            events, values, rising = a.time[ix], a.command[ix, channel], changes[ix] > 0
            vent_observed |= bool(np.any((~rising) & (events < a.time[-1]-1.)))
            records.append((a.time[mask], a.pressure[mask, channel]-a.initial_pressure[channel],
                            events, values, rising, context_of(a, centers)[0]))
        seen = sorted({r[-1] for r in records})
        def residual(v):
            gain = dict(zip(seen, v[:len(seen)]))
            delay, fill, vent_delay, vent = v[len(seen):]
            errors = []
            for time, measured, events, values, rising, context in records:
                shifted = events+np.where(rising, delay, vent_delay)
                order = np.argsort(shifted)
                prediction = pressure_trace(time, shifted[order], values[order], gain[context], fill, vent)
                errors.append(prediction-measured)
            return np.concatenate(errors)
        initial = np.r_[np.repeat(.9, len(seen)), .6, .7, .05, 1.]
        low = np.r_[np.repeat(.2, len(seen)), 0., .02, 0., .05]
        high = np.r_[np.repeat(1.5, len(seen)), 3., 8., 2., 15.]
        result = least_squares(residual, initial, bounds=(low, high), diff_step=.01,
                               loss="soft_l1", f_scale=.1, max_nfev=150)
        v = result.x
        row = np.full(n, np.median(v[:len(seen)]))
        row[seen] = v[:len(seen)]
        delay, fill, vent_delay, vent = v[len(seen):]
        if not vent_observed:
            vent_delay, vent = .05, fill
        gains.append(row); delays.append(delay); fills.append(fill)
        vent_delays.append(vent_delay); vents.append(vent); observed.append(vent_observed)
    return {"context_pressure_gain": np.array(gains).T.tolist(),
            "pressure_gain": np.median(np.array(gains), axis=1).tolist(),
            "pressure_delay_s": delays, "pressure_tau_fill_s": fills,
            "pressure_delay_vent_s": vent_delays, "pressure_tau_vent_s": vents,
            "vent_response_identified": observed}


@njit
def feature_trace(pressure, initial_pressure, scale, theta, dt, substeps, context, contexts):
    """Features integrated through the same implicit-damping MuJoCo modes.

    Returns the linear response basis and filtered initial-state relaxation.
    This makes the final coefficient fit reproduce native physics at 5 ms,
    rather than fitting an output curve and substituting it for the solver.
    """
    count = len(pressure)
    out = np.zeros((count, 22+contexts))
    filtered_g = np.zeros(count)
    h, creep = np.zeros(8), np.zeros(8)
    position, velocity = np.zeros(22+contexts+1), np.zeros(22+contexts+1)
    drive = np.zeros(22+contexts+1)
    rise, fall = np.exp(theta[4:6]), np.exp(theta[6:8])
    creep_tau, initial_tau = np.exp(theta[8]), np.exp(theta[9])
    step = dt/substeps
    time = 0.
    for i in range(count-1):
        for _ in range(substeps):
            for j in range(8):
                power = theta[0] if j < 5 else theta[j-4]
                u = (max(pressure[i, j]-initial_pressure[j], 0.)/scale[j]+.015)**power-.015**power
                bank = 0 if j < 5 else 1
                tau = rise[bank] if u > h[j] else fall[bank]
                h[j] += -np.expm1(-step/tau)*(u-h[j])
                creep[j] += -np.expm1(-step/creep_tau)*(h[j]-creep[j])
                drive[j], drive[j+8] = h[j], creep[j]
            columns = np.array([h[:5].mean(), h[5], h[6], h[7]])
            k = 16
            for a in range(4):
                for b in range(a+1, 4):
                    drive[k] = columns[a]*columns[b]
                    k += 1
            time += step
            g = -np.expm1(-time/initial_tau)
            if context >= 0:
                drive[22+context] = g
            drive[-1] = g
            velocity = (velocity+step*900.*(drive-position))/(1+60.*step)
            position += step*velocity
        out[i+1] = position[:-1]
        filtered_g[i+1] = position[-1] if context >= 0 else 0.
    return out, filtered_g


@njit
def command_feature_trace(command, theta, dt, substeps, context, contexts):
    """Causal command-to-motion basis, separate from gauge telemetry timing.

    The calibration pulses exceed the largest fitted delay. Runtime event
    ordering for arbitrary commands is handled by PressureResponse's queue.
    Theta: four powers, eight fill delays, four log rise constants, four log
    vent constants, log creep/initial constants, four vent delays.
    """
    count = len(command)
    out = np.zeros((count, 22+contexts)); gs = np.zeros(count)
    position = np.zeros(23+contexts); velocity = position.copy(); drive = position.copy()
    activation = np.zeros(8); creep = np.zeros(8); deformation = np.zeros(8)
    goals = np.zeros(8); last_command = np.zeros(8)
    due = np.full(8, 1e10); pending = np.zeros(8)
    time = 0.; step = dt/substeps
    for i in range(count-1):
        for _ in range(substeps):
            for j in range(8):
                bank = 0 if j < 5 else j-4
                if command[i, j] != last_command[j]:
                    delay = theta[4+j] if command[i, j] > last_command[j] else theta[22+bank]
                    due[j] = time+delay; pending[j] = command[i, j]
                    last_command[j] = command[i, j]
                if time+1e-12 >= due[j]:
                    goals[j] = pending[j]; due[j] = 1e10
                rise_log = theta[26+j] if len(theta) > 26 and j < 4 else theta[12+bank]
                tau = np.exp(rise_log) if goals[j] > activation[j] else np.exp(theta[16+bank])
                activation[j] += -np.expm1(-step/tau)*(goals[j]-activation[j])
                u = (max(activation[j], 0.)/10.+.015)**theta[bank]-.015**theta[bank]
                deformation[j] += -np.expm1(-step/.02)*(u-deformation[j])
                creep[j] += -np.expm1(-step/np.exp(theta[20]))*(deformation[j]-creep[j])
                drive[j] = deformation[j]; drive[j+8] = creep[j]
            columns = np.array([deformation[:5].mean(), deformation[5], deformation[6], deformation[7]])
            k = 16
            for a in range(4):
                for b in range(a+1, 4):
                    drive[k] = columns[a]*columns[b]; k += 1
            time += step; g = -np.expm1(-time/np.exp(theta[21]))
            drive[22+context] = g; drive[-1] = g
            velocity = (velocity+step*900.*(drive-position))/(1+60.*step)
            position += step*velocity
        out[i+1] = position[:-1]; gs[i+1] = position[-1]
    return out, gs


def fit_coefficients(records, centers, scale, theta, substeps=1, interactions=True, memory=True):
    xs, ys, weights, basis = [], [], [], []
    for a in records:
        context = a["context"] if a["supported"] else -1
        x, g = feature_trace(a["pressure"], a["trial"].initial_pressure, scale, theta, DT, substeps, context, len(centers))
        if not interactions:
            x[:, 16:22] = 0.
        if not memory:
            x[:, 8:16] = 0.
        basis.append((x, g))
        mask = a["mask"]
        xs.append(x[mask]); ys.append((a["pose"]+g[:, None]*a["initial_pose"])[mask])
        weights.append(np.full(mask.sum(), np.sqrt(500/mask.sum())))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    x, y = x*w[:, None], y*w[:, None]
    penalty = np.r_[np.repeat(.1, 8), np.repeat(1., 8), np.repeat(1., 6), np.repeat(.1, len(centers))]
    coef = np.linalg.solve(x.T@x+np.diag(penalty), x.T@y)
    loss = float(np.mean(((x@coef-y)[:, :3]*1000)**2))
    return coef, loss, basis


def score(records, centers, scale, theta, coef, substeps=10):
    values = []
    for a in records:
        context = a["context"] if a["supported"] else -1
        x, g = feature_trace(a["pressure"], a["trial"].initial_pressure, scale, theta, DT, substeps, context, len(centers))
        predicted = x@coef-g[:, None]*a["initial_pose"]
        e = predicted[a["mask"], :3]-a["pose"][a["mask"], :3]
        values.append({"file": str(a["trial"].path.relative_to(ROOT)),
                       "tip_rmse_mm": float(np.sqrt(np.mean(np.sum(e*e, axis=1)))*1000),
                       "samples": int(a["mask"].sum()), "setup_supported": a["supported"]})
    return values


def fit_model(train, previous, maxiter=700):
    centers = recording_contexts(train)
    records = [sample(a, centers) for a in train]
    scale = np.array(previous["pressure_gain"])*10.
    initial = np.r_[.3, .5, .25, .4, np.log([.025, .025, 1.5, .7, 25., 2.])]
    bounds = [(.2, 1.5)]*4+[(np.log(.02), np.log(1.5))]*2+[(np.log(.1), np.log(20.))]*2+[(np.log(1.), np.log(30.)), (np.log(.2), np.log(30.))]
    result = minimize(lambda theta: fit_coefficients(records, centers, scale, theta)[1],
                      initial, method="Nelder-Mead", bounds=bounds,
                      options={"maxiter": maxiter, "xatol": .001, "fatol": 1e-4})
    initial_iterations = int(result.nit)
    polished = minimize(lambda theta: fit_coefficients(records, centers, scale, theta)[1],
                        result.x, method="L-BFGS-B", jac="3-point", bounds=bounds,
                        options={"maxiter": 250, "ftol": 1e-8, "gtol": 1e-4,
                                 "finite_diff_rel_step": 1e-5})
    if polished.fun <= result.fun:
        result = polished
    coef, loss, _ = fit_coefficients(records, centers, scale, result.x, substeps=10)
    pressure = fit_pressure(train, centers)
    # Prefer the setup containing the most recent combined-actuation repeats
    # for examples that do not supply an initial measured mount geometry.
    combined_counts = [sum("Holdout" in a.path.name and context_of(a, centers)[0] == j for a in train) for j in range(len(centers))]
    default = int(np.argmax(combined_counts))
    rest = coef[22:]
    payload = dict(previous)
    payload.update(pressure)
    payload.update({
        "schema_version": 2, "model": "six native tip-pose modes with pressure hysteresis, creep, pair loading and baseline setup registration",
        "pressure_power": np.r_[np.repeat(result.x[0], 5), result.x[1:4]].tolist(),
        "pressure_softening_psi": .015, "pressure_deadband_psi": 0.,
        "feature_pressure_scale_psi": scale.tolist(),
        "deformation_tau_rise_s": np.r_[np.repeat(np.exp(result.x[4]), 5), np.repeat(np.exp(result.x[5]), 3)].tolist(),
        "deformation_tau_fall_s": np.r_[np.repeat(np.exp(result.x[6]), 5), np.repeat(np.exp(result.x[7]), 3)].tolist(),
        "creep_tau_s": float(np.exp(result.x[8])), "initial_relaxation_tau_s": float(np.exp(result.x[9])),
        "modal_omega_rad_s": 30., "compliance": coef[:22].tolist(),
        "mount_contexts_m": centers.tolist(), "mount_context_radius_m": .03,
        "context_rest_pose": rest.tolist(), "default_context": default,
        "rest_tip_m": rest[default, :3].tolist(),
        "fallback_calibration": previous,
        "pressure_zero_psi": np.median([a.initial_pressure for a in train if context_of(a, centers)[0] == default], axis=0).tolist(),
        "source": {"training": [{"path": str(a.path.relative_to(ROOT)), **a.quality} for a in train],
                   "calibration": [{"path": str(a.path.relative_to(ROOT)), "data_role": "dynamic_calibration", **a.quality} for a in train],
                   "data_role": "calibration_only", "validation": [], "testing": [],
                   "fit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "setup_registration": "nearest baseline RB002-minus-RB001 vector; no filename, future tracking, scale or time-shift fitting"},
        "fit": {"optimizer": "bounded Nelder-Mead plus L-BFGS-B with regularized variable projection", "initial_iterations": initial_iterations, "iterations": int(result.nit),
                "optimizer_success": bool(result.success), "training_position_mse_mm2_per_axis": loss,
                "final_coefficients_fit_at_native_timestep_s": .005,
                "theta": result.x.tolist(), "feature_order": ["8 fast", "8 creep", "6 column pairs"]},
        "limitations": [
            "Every supplied complete run is used for calibration; no independent robot test set exists.",
            "Reported recording residuals measure calibration fit, not predictive accuracy on new experiments.",
            "A3/A4 have no observed exhaust intervals; their vent time constants remain fill-time assumptions.",
            "Pressure gains are calibrated per measured static recording setup; an unsupported setup uses the prior model with baseline sensor-offset registration instead of extrapolating a fitted rest pose.",
            "The calibration covers zero/10 psi commands and the recorded temporal bandwidth; accuracy outside them is unknown.",
            "Displayed interior shape is a tip-constrained estimate; FEM material strain and contact forces remain unidentified.",
        ],
    })
    return payload, (centers, records, scale, result.x, coef)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=ROOT/"output/robot_calibration_refined/robot_response_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT/"output/robot_calibration_all_runs/mechanics_candidate.json")
    parser.add_argument("--maxiter", type=int, default=700)
    args = parser.parse_args()
    train, baselines = calibration_trials()
    previous = json.loads(args.previous.read_text())
    payload, (centers, records, scale, theta, coef) = fit_model(train, previous, args.maxiter)
    payload["source"]["baseline_calibration"] = [{"path": str(a.path.relative_to(ROOT)), "data_role": "baseline_calibration", **a.quality} for a in baselines]
    audit = {"data_role": "calibration_only", "dynamic_runs": len(train), "baseline_only_runs": len(baselines),
             "diagnostic_note": "Fit residuals on calibration data, not robot tests or predictive validation.",
             "conditional_calibration_residuals": score(records, centers, scale, theta, coef), "ablations": {}}
    for label, pairs, memory in (("without_interactions", False, True), ("without_creep", True, False)):
        cc, _, _ = fit_coefficients(records, centers, scale, theta, substeps=10, interactions=pairs, memory=memory)
        audit["ablations"][label] = score(records, centers, scale, theta, cc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+"\n")
    args.output.with_suffix(".fit-audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit, indent=2), flush=True)
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
