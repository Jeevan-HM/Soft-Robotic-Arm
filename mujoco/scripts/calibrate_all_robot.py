"""Minimise calibration mismatch using every supplied complete robot run.

No recorded run is a test or holdout. Fit residuals are not an independent
estimate of the real-to-simulation gap on new physical experiments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from refine_robot import calibration_trials, command_feature_trace, fit_model, sample
from soft_robotic_arm.robot_data import hold


def coefficients(records, centers, theta, substeps=1):
    xs, ys, weights = [], [], []
    for a in records:
        x, g = command_feature_trace(a["command"], theta, .05, substeps, a["context"], len(centers))
        mask = hold(a["trial"].time, a["trial"].valid, a["time"]).astype(bool) & (a["time"] < a["trial"].time[-1]-.15)
        xs.append(x[mask]); ys.append((a["pose"]+g[:, None]*a["initial_pose"])[mask])
        weights.append(np.full(mask.sum(), np.sqrt(500/mask.sum())))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    x, y = x*w[:, None], y*w[:, None]
    penalty = np.r_[np.repeat(.1, 8), np.repeat(1., 8), np.repeat(1., 6), np.repeat(.1, len(centers))]
    coef = np.linalg.solve(x.T@x+np.diag(penalty), x.T@y)
    error = (x@coef-y)[:, :3]*1000.
    return coef, float(np.mean(error**2))


def fit_motion(records, centers, previous, maxiter=1500):
    initial = np.r_[np.repeat(.7, 4), np.maximum(np.array(previous["pressure_delay_s"])-.4, 0.),
                    np.log([.3, 1., 1., .8]), np.log([2., 4., 4., 4.]), np.log([20., 2.]), np.repeat(.05, 4)]
    bounds = [(.2, 1.5)]*4+[(0., 2.)]*8+[(np.log(.03), np.log(6.))]*4
    bounds += [(np.log(.1), np.log(20.))]*4+[(np.log(1.), np.log(60.)), (np.log(.2), np.log(20.))]+[(0., 1.5)]*4
    objective = lambda theta: coefficients(records, centers, theta)[1]
    first = minimize(objective, initial, method="Nelder-Mead", bounds=bounds,
                     options={"maxiter": maxiter, "fatol": 1e-5, "xatol": 1e-4})
    polished = minimize(objective, first.x, method="Powell", bounds=bounds,
                        options={"maxiter": 20, "ftol": 1e-5, "xtol": .002})
    result = polished if polished.fun < first.fun else first
    base_coef, base_loss = coefficients(records, centers, result.x, substeps=10)
    # Pouches A1--A5 need not share the same material fill response. Add four
    # separate A-pouch constants and finish on the exact native physics clock.
    full = np.r_[result.x, np.repeat(result.x[12], 4)]
    full_bounds = bounds+[(np.log(.03), np.log(6.))]*4
    free = np.array(list(range(4))+list(range(12, 22))+list(range(26, 30)))
    def exact_objective(values):
        theta = full.copy(); theta[free] = values
        return coefficients(records, centers, theta, substeps=10)[1]
    exact = minimize(exact_objective, full[free], method="L-BFGS-B", jac="3-point",
                     bounds=[full_bounds[i] for i in free],
                     options={"maxiter": 150, "ftol": 1e-9, "gtol": 1e-4, "finite_diff_rel_step": 1e-5})
    candidate = full.copy(); candidate[free] = exact.x
    coef, loss = coefficients(records, centers, candidate, substeps=10)
    if loss <= base_loss:
        exact.x = candidate
        exact.search = {"shared_A_tau_native_loss": base_loss, "separate_A_tau_native_loss": loss,
                        "native_fine_evaluations": int(exact.nfev)}
        return exact, coef, loss
    result.search = {"shared_A_tau_native_loss": base_loss, "separate_A_tau_native_loss": loss}
    return result, base_coef, base_loss


def build_command_response(mechanics, centers, theta, coef):
    result = dict(mechanics)
    bank = np.r_[np.repeat(0, 5), 1, 2, 3]
    default = mechanics["default_context"]
    result.update({"schema_version": 2,
                   "model": "latent command-to-motion activation; not a measurement of chamber pressure",
                   "compliance": coef[:22].tolist(), "context_rest_pose": coef[22:].tolist(),
                   "rest_tip_m": coef[22+default, :3].tolist(),
                   "pressure_zero_psi": [0.]*8, "pressure_gain": [1.]*8,
                   "context_pressure_gain": np.ones((len(centers), 8)).tolist(),
                   "pressure_delay_s": theta[4:12].tolist(),
                   "pressure_delay_vent_s": theta[22:26][bank].tolist(),
                   "pressure_tau_fill_s": np.exp(theta[12:16])[bank].tolist(),
                   "pressure_tau_vent_s": np.exp(theta[16:20])[bank].tolist(),
                   "feature_pressure_scale_psi": [10.]*8, "pressure_power": theta[:4][bank].tolist(),
                   "deformation_tau_rise_s": [.02]*8, "deformation_tau_fall_s": [.02]*8,
                   "creep_tau_s": float(np.exp(theta[20])), "initial_relaxation_tau_s": float(np.exp(theta[21])),
                   "fit": {"command_theta": theta.tolist(), "feature_order": ["8 fast", "8 creep", "6 column pairs"]}})
    if len(theta) > 26:
        result["pressure_tau_fill_s"][:4] = np.exp(theta[26:30]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=ROOT/"output/robot_calibration_refined/robot_response_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT/"output/robot_calibration_all_runs/candidate.json")
    parser.add_argument("--maxiter", type=int, default=1500)
    parser.add_argument("--prc-archive", type=Path)
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text())
    previous["source"] = dict(previous["source"])
    previous["source"].update({"data_role": "historical_calibration_prior", "validation": [], "testing": []})
    trials, baselines = calibration_trials()
    mechanics, (centers, records, _, _, _) = fit_model(trials, previous)
    print(f"Fitted measured-pressure mechanics on all {len(trials)} complete calibration runs", flush=True)
    result, coef, loss = fit_motion(records, centers, previous, args.maxiter)
    command = build_command_response(mechanics, centers, result.x, coef)
    payload = dict(mechanics)
    payload.update({"schema_version": 3,
                    "model": "all-run calibrated command-to-motion and pressure-observation dynamics; native tip-pose modes",
                    "command_response": command,
                    "rest_tip_m": command["rest_tip_m"],
                    "command_fit": {"optimizer": "bounded Nelder-Mead plus Powell, variable-projection coefficients",
                                    "optimizer_success": bool(result.success), "iterations": int(result.nit),
                                    "native_timestep_position_mse_mm2_per_axis": loss,
                                    "calibration_search": result.search,
                                    "theta": result.x.tolist(),
                                    "fit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}})
    payload["source"].update({"data_role": "calibration_only", "validation": [], "testing": [],
                              "baseline_calibration": [{"path": str(a.path.relative_to(ROOT)), "data_role": "baseline_calibration", **a.quality} for a in baselines],
                              "independent_physical_accuracy_estimate": False})
    command["source"] = dict(payload["source"])
    # Baseline-only recordings inform setup geometry and zero offsets. They do
    # not invent motion responses for runs that stopped before actuation.
    for a in baselines:
        geometry = np.array(a.quality["base_mount_vector_m"])
        context = int(np.argmin(np.linalg.norm(centers-geometry, axis=1)))
        same = [b.initial_pressure for b in trials if np.linalg.norm(np.array(b.quality["base_mount_vector_m"])-centers[context]) < .03]
        same += [b.initial_pressure for b in baselines if np.linalg.norm(np.array(b.quality["base_mount_vector_m"])-centers[context]) < .03]
        if context == payload["default_context"] and same:
            payload["pressure_zero_psi"] = np.median(same, axis=0).tolist()
    payload["limitations"] = [
        "All supplied current-robot runs are calibration data; no run is a test, holdout, or independent validation set.",
        "Calibration residuals quantify fit to supplied data; they do not guarantee predictive accuracy on new experiments or a global minimum physical gap.",
        "Command-to-motion dynamics and pressure-sensor dynamics are identified separately; latent motion activation is not a pressure measurement.",
        "A3/A4 have no observed exhaust recovery; their vent responses are inferred/shared assumptions.",
        "Only recorded command levels, temporal bandwidth, setups and unloaded configurations are calibrated.",
        "The six native pose modes do not identify full FEM material strain, interior shape, or contact forces; the visible backbone is an estimate.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+"\n")
    if args.prc_archive:
        from calibrate_robot import audit_prc_archive
        audit = audit_prc_archive(args.prc_archive)
        audit["data_role"] = "historical_calibration_only"
        audit["role"] = "36 historical sealed-reservoir calibration conditions; separate plumbing from the active-eight runs"
        (args.output.parent/"prc_archive_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print("Saved", args.output, "calibration-only objective", loss, "optimizer converged", result.success, flush=True)


if __name__ == "__main__":
    main()
