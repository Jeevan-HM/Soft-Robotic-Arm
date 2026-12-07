"""Refit the calibrated tip-pose response on the 2026-12-04 limit-cycle runs.

Reuses refine_robot.fit_model (measured-pressure mechanics, pressure observation)
and calibrate_all_robot.fit_motion (command-to-motion chain) unchanged, with
two adaptations for these recordings:

1. Only the tip rigid body (3) was tracked. The tip displacement is taken in the
   OptiTrack world frame (OPTI_TO_SIM), relative to each run's baseline median,
   with one setup context. The absolute rest pose comes from the prior model.
2. The command feature trace applies regulator delays through an event queue
   that matches PressureResponse at runtime. The original single-slot version
   never applies a goal when the command changes every sample (smooth sines).

Runs are split into train and held-out test sets (TEST below); flagged runs are
not used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import refine_robot  # noqa: E402
import calibrate_all_robot as CA  # noqa: E402
from refine_robot import njit  # noqa: E402
from soft_robotic_arm.robot_data import OPTI_TO_SIM, RobotTrial, mean_quaternion, quat_matrix, rotation_vector  # noqa: E402

DATA = ROOT / "data" / "limit_cycle_runs"
ANALYSIS = ROOT / "output" / "limit_cycle_analysis_2026-12-04" / "analyze_all.py"
FLAGGED = {"line_S2_1.5-5psi_0.1Hz_20261204_134954", "line_S2_1.5-5psi_0.1Hz_pulse10_20261204_135402",
           "circle_1.5-5psi_0.1Hz_20261204_145644", "s1_wave_1.5-5psi_0.1Hz_20261204_151246"}
TEST = {"line_S1_1.5-7psi_0.1Hz_20261204_144300", "line_S2_1.5-7psi_0.1Hz_20261204_135803",
        "line_S3_1.5-7psi_0.1Hz_20261204_125147", "line_S4_1.5-7psi_0.1Hz_20261204_142047",
        "circle_reverse_1.5-9psi_0.1Hz_20261204_152428", "figure_eight_1.5-5psi_0.1Hz_20261204_150827",
        "all_in_phase_1.5-5psi_0.1Hz_20261204_151636"}


def stems():
    import re
    return re.findall(r'"((?:line|circle|figure|s1_wave|all_in)[^"]*_20261204_\d{6})"', ANALYSIS.read_text())[:30]


def load_tip_only(path, rest_tip, mount_vector):
    with path.open(newline="", encoding="utf-8-sig") as s:
        rows = list(csv.DictReader(s))
    col = lambda names: np.array([[float(r.get(k, "") or "nan") for k in names] for r in rows])
    t = col(["timestamp_s"])[:, 0]
    command = col([f"desired_regulator_{i}_psi" for i in range(1, 9)])
    pressure = col([f"measured_regulator_{i}_psi" for i in range(1, 9)])
    pos = col([f"rigid_body_3_{a}_m" for a in "xyz"])
    quat = col([f"rigid_body_3_q{a}" for a in "xyzw"])
    age = col(["rigid_body_3_sample_age_s"])[:, 0]
    p_age = col(["pressure_sample_age_s"])[:, 0]
    valid = np.isfinite(pos).all(1) & np.isfinite(quat).all(1) & (np.linalg.norm(quat, axis=1) > .5) & (age >= 0) & (age <= .15)
    pvalid = np.isfinite(pressure).all(1) & np.isfinite(p_age) & (p_age >= 0) & (p_age <= .25)
    onset = float(t[np.flatnonzero((command > 1.).any(1))[0]])
    base = (t >= onset - 2.) & (t < onset) & valid & pvalid
    tip = pos @ OPTI_TO_SIM.T
    r0 = OPTI_TO_SIM @ quat_matrix(mean_quaternion(quat[base])) @ OPTI_TO_SIM.T
    angles = np.full_like(tip, np.nan)
    for i in np.flatnonzero(valid):
        angles[i] = rotation_vector(OPTI_TO_SIM @ quat_matrix(quat[i]) @ OPTI_TO_SIM.T @ r0.T)
    quality = {"rows": len(t), "stale_or_invalid_pose_rows": int((~valid).sum()),
               "stale_or_invalid_pressure_rows": int((~pvalid).sum()), "baseline_window_s": [onset - 2., onset],
               "base_mount_vector_m": list(mount_vector), "tracking": "tip body only, OptiTrack world frame",
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return RobotTrial(path, t, command, pressure, np.column_stack([tip - np.median(tip[base], 0), angles]),
                      valid, pvalid, np.array([r.get("phase", "") for r in rows]), onset,
                      np.asarray(rest_tip, float), np.median(pressure[base], 0), r0, quality)


@njit
def command_feature_trace_queued(command, theta, dt, substeps, context, contexts):
    count = len(command)
    out = np.zeros((count, 22 + contexts)); gs = np.zeros(count)
    position = np.zeros(23 + contexts); velocity = position.copy(); drive = position.copy()
    activation = np.zeros(8); creep = np.zeros(8); deformation = np.zeros(8)
    goals = np.zeros(8); last_command = np.zeros(8)
    ev_due = np.zeros((8, count)); ev_val = np.zeros((8, count)); n_ev = np.zeros(8, np.int64)
    applied = np.full(8, -1, np.int64)
    time = 0.; step = dt / substeps
    for i in range(count - 1):
        for j in range(8):
            if command[i, j] != last_command[j]:
                bank = 0 if j < 5 else j - 4
                delay = theta[4 + j] if command[i, j] > last_command[j] else theta[22 + bank]
                k = n_ev[j]
                ev_due[j, k] = time + delay; ev_val[j, k] = command[i, j]; n_ev[j] = k + 1
                last_command[j] = command[i, j]
        for _ in range(substeps):
            for j in range(8):
                # newest event already due wins (PressureResponse sequence rule)
                for k in range(n_ev[j] - 1, applied[j], -1):
                    if ev_due[j, k] <= time + 1e-12:
                        goals[j] = ev_val[j, k]; applied[j] = k
                        break
                bank = 0 if j < 5 else j - 4
                rise_log = theta[26 + j] if len(theta) > 26 and j < 4 else theta[12 + bank]
                tau = np.exp(rise_log) if goals[j] > activation[j] else np.exp(theta[16 + bank])
                activation[j] += -np.expm1(-step / tau) * (goals[j] - activation[j])
                u = (max(activation[j], 0.) / 10. + .015) ** theta[bank] - .015 ** theta[bank]
                deformation[j] += -np.expm1(-step / .02) * (u - deformation[j])
                creep[j] += -np.expm1(-step / np.exp(theta[20])) * (deformation[j] - creep[j])
                drive[j] = deformation[j]; drive[j + 8] = creep[j]
            columns = np.array([deformation[:5].mean(), deformation[5], deformation[6], deformation[7]])
            k = 16
            for a in range(4):
                for b in range(a + 1, 4):
                    drive[k] = columns[a] * columns[b]; k += 1
            time += step; g = -np.expm1(-time / np.exp(theta[21]))
            drive[22 + context] = g; drive[-1] = g
            velocity = (velocity + step * 900. * (drive - position)) / (1 + 60. * step)
            position += step * velocity
        out[i + 1] = position[:-1]; gs[i + 1] = position[-1]
    return out, gs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous", type=Path, default=ROOT / "soft_robotic_arm/data/robot_response.json")
    ap.add_argument("--output", type=Path, default=ROOT / "output/robot_calibration_2026-12-06/robot_response_dec.json")
    ap.add_argument("--maxiter", type=int, default=600)
    ap.add_argument("--mech-maxiter", type=int, default=500)
    ap.add_argument("--lbfgs-iter", type=int, default=6)
    ap.add_argument("--progress-every", type=int, default=10,
                    help="print the objective every N evaluations (0 = quiet)")
    args = ap.parse_args()
    previous = json.loads(args.previous.read_text())
    previous.pop("fallback_calibration", None)
    mount = np.array(previous["mount_contexts_m"][previous["default_context"]])
    train_stems = [s for s in stems() if s not in FLAGGED and s not in TEST]
    trials = [load_tip_only(DATA / f"{s}.csv", previous["rest_tip_m"], mount) for s in train_stems]
    print(f"train {len(trials)} runs, test {len(TEST)} runs", flush=True)

    if not hasattr(refine_robot.pressure_trace, "py_func"):   # already compiled when numba is installed
        refine_robot.pressure_trace = njit(refine_robot.pressure_trace)
    # Cap optimiser budgets: one objective call is ~1 s (coarse) / ~10 s (native
    # timestep) on these long recordings, so the original budgets take >15 h.
    from scipy.optimize import minimize as _minimize
    caps = {"L-BFGS-B": args.lbfgs_iter, "Powell": 5}
    t_start = time.time()
    stage = {"n": 0}

    def capped(fun, x0, method=None, **kw):
        opts = dict(kw.pop("options", {}))
        if method in caps:
            opts["maxiter"] = min(opts.get("maxiter", caps[method]), caps[method])
        stage["n"] += 1
        calls = {"n": 0, "best": np.inf}
        tag = f"[optimiser {stage['n']}: {method}, {len(np.atleast_1d(x0))} parameters, maxiter {opts.get('maxiter', 'default')}]"
        print(f"{tag} start  (elapsed {(time.time() - t_start) / 60:.1f} min)", flush=True)

        def watched(x, *a):
            value = fun(x, *a)
            calls["n"] += 1
            v = float(value[0] if isinstance(value, tuple) else value)
            calls["best"] = min(calls["best"], v)
            if args.progress_every and calls["n"] % args.progress_every == 0:
                print(f"{tag} eval {calls['n']:5d}  objective {v:.6g}  best {calls['best']:.6g}  "
                      f"elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
            return value
        res = _minimize(watched, x0, method=method, options=opts, **kw)
        print(f"{tag} done after {calls['n']} evaluations, best {calls['best']:.6g}  "
              f"(elapsed {(time.time() - t_start) / 60:.1f} min)", flush=True)
        return res
    refine_robot.minimize = capped
    CA.minimize = capped
    CA.command_feature_trace = command_feature_trace_queued
    print("stage 1/2: mechanics (measured pressure -> tip)", flush=True)
    mechanics, (centers, records, _, _, _) = refine_robot.fit_model(trials, previous, args.mech_maxiter)
    print("mechanics fitted:", mechanics["fit"]["training_position_mse_mm2_per_axis"], flush=True)
    print("stage 2/2: command response (command -> pressure -> tip)", flush=True)
    result, coef, loss = CA.fit_motion(records, centers, previous, args.maxiter)
    command = CA.build_command_response(mechanics, centers, result.x, coef)
    payload = dict(mechanics)
    payload.pop("fallback_calibration", None)
    command.pop("fallback_calibration", None)
    payload.update({"schema_version": 3, "calibration_date": "2026-12-06",
                    "model": "December limit-cycle refit: command-to-motion and pressure-observation dynamics; native tip-pose modes",
                    "command_response": command, "rest_tip_m": command["rest_tip_m"],
                    "command_fit": {"optimizer_success": bool(result.success), "iterations": int(result.nit),
                                    "native_timestep_position_mse_mm2_per_axis": loss,
                                    "calibration_search": getattr(result, "search", {}), "theta": result.x.tolist(),
                                    "fit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}})
    payload["source"] = dict(payload["source"])
    payload["source"].update({"data_role": "train", "train": train_stems, "testing": sorted(TEST),
                              "excluded_flagged": sorted(FLAGGED)})
    payload["limitations"] = [
        f"Optimiser budgets capped for run time (Nelder-Mead {args.maxiter}/{args.mech_maxiter}, L-BFGS-B {args.lbfgs_iter}, Powell 5 iterations); a local, not exhaustive, fit.",
        "Fitted on 19 December limit-cycle runs (0.1 Hz sines, 5/9 psi); 7 runs held out as a test set.",
        "Tip body only: displacements are in the OptiTrack world frame; absolute rest pose is taken from the November model.",
        "Only 0.1 Hz periodic drives were recorded; behaviour at other frequencies is not identified.",
    ]
    command["source"] = payload["source"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print("Saved", args.output, "command-fit MSE mm^2/axis", loss, "converged", result.success, flush=True)


if __name__ == "__main__":
    main()
