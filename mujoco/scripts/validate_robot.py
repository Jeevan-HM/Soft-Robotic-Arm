"""Replay real robot logs through native MuJoCo and/or SOFA, without hardware.

No validation pose is fed to either model after the pre-actuation baseline.
Both desired-command prediction and measured-pressure diagnostics are scored.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
from soft_robotic_arm.robot_data import hold, load_robot_trial, rotation_matrix, rotation_vector
from soft_robotic_arm.robot_response import ResponseCalibration, regulators_to_pouches

DT = .05


def make_engine(name, calibration_path=None):
    if name == "mujoco":
        from soft_robotic_arm.robot_simulator import RobotArmSim
    else:
        sofa = REPO/"soft-arm-sofa"
        os.environ.setdefault("SOFA_ROOT", str(sofa/"SOFA"))
        sys.path.insert(0, str(sofa/"SOFA/plugins/SofaPython3/lib/python3/site-packages"))
        sys.path.insert(0, str(sofa))
        try:
            from calibrated_arm import RobotArmSim
            import Sofa.Core
        except ImportError as exc:
            raise RuntimeError("SOFA needs its Python 3.12 bindings. Use soft-arm-sofa/run_calibrated.sh --validate.") from exc
    return RobotArmSim(calibration_path=calibration_path, control_hz=1/DT, visuals=False)


def replay(trial, sim, measured=False):
    time = trial.onset+np.arange(int((trial.time[-1]-trial.onset)/DT)+1)*DT
    command = hold(trial.time, trial.command, time)
    pressure = hold(trial.time[trial.pressure_valid], trial.pressure[trial.pressure_valid], time)
    sim.reset(initial_tip=trial.initial_tip, measured_pressures=trial.initial_pressure,
              initial_rotation=trial.initial_rotation, mount_geometry=trial.quality["base_mount_vector_m"])
    pose, pressures = [np.zeros(6)], [trial.initial_pressure.copy()]
    method = sim.step_measured if measured else sim.step
    for i in range(len(time)-1):
        obs = method(pressure[i] if measured else command[i])
        pose.append(obs["pose_delta"])
        pressures.append(obs["regulator_pressures"])
    actual = hold(trial.time, trial.pose, time)
    valid = hold(trial.time, trial.valid, time).astype(bool) & (time < trial.time[-1]-.15)
    if measured:
        valid &= hold(trial.time, trial.pressure_valid, time).astype(bool)
    return {"time": time, "pose": np.array(pose), "pressure": np.array(pressures),
            "actual": actual, "actual_pressure": pressure, "valid": valid,
            "phase": hold(trial.time, trial.phase, time), "trial": trial}


def errors(result, mask=None):
    m = result["valid"] if mask is None else result["valid"] & mask
    if not m.any():
        return None
    error = (result["pose"][m, :3]-result["actual"][m, :3])*1000
    angular = np.array([np.linalg.norm(rotation_vector(rotation_matrix(p)@rotation_matrix(a).T))
                        for p, a in zip(result["pose"][m, 3:], result["actual"][m, 3:])])*180/np.pi
    radius = np.linalg.norm(error, axis=1)
    return {"samples": int(m.sum()), "tip_rmse_3d_mm": float(np.sqrt(np.mean(radius**2))),
            "tip_rmse_xyz_mm": np.sqrt(np.mean(error**2, axis=0)).tolist(),
            "tip_p95_error_mm": float(np.percentile(radius, 95)),
            "tip_max_error_mm": float(radius.max()),
            "orientation_rmse_deg": float(np.sqrt(np.mean(angular**2))),
            "pressure_rmse_psi": float(np.sqrt(np.mean((result['pressure'][m]-result['actual_pressure'][m])**2)))}


def pooled(items):
    count = sum(x["samples"] for x in items)
    return {"trials": len(items), "samples": count,
            **{key: float(np.sqrt(sum(x["samples"]*x[key]**2 for x in items)/count))
               for key in ("tip_rmse_3d_mm", "orientation_rmse_deg", "pressure_rmse_psi")}}


def previous_mujoco(trial):
    """Closest old unsealed model, with the same eight-channel wiring.

    The default historical sealed model cannot accept the active-A holdouts.
    Only a pre-actuation translation is registered, with no fitted rotation,
    scale, time shift, or validation trajectory correction.
    """
    from soft_robotic_arm import ArmConfig, SoftArmSim
    sim = SoftArmSim(cfg=ArmConfig(), control_hz=20., sensor_noise_psi=0.)
    try:
        sim.reset()
        for _ in range(100):
            initial = sim.step(np.zeros((4, 5)))
        initial_pos = initial["tip_pos"].copy()
        initial_r = np.empty(9)
        import mujoco
        mujoco.mju_quat2Mat(initial_r, initial["tip_quat"])
        time = trial.onset+np.arange(int((trial.time[-1]-trial.onset)/DT)+1)*DT
        commands = hold(trial.time, trial.command, time)
        pose = [np.zeros(6)]
        for command in commands[:-1]:
            obs = sim.step(regulators_to_pouches(command))
            r = np.empty(9)
            mujoco.mju_quat2Mat(r, obs["tip_quat"])
            angle = rotation_vector(r.reshape(3, 3)@initial_r.reshape(3, 3).T)
            pose.append(np.r_[obs["tip_pos"]-initial_pos, angle])
        return {"time": time, "pose": np.array(pose), "actual": hold(trial.time, trial.pose, time),
                "valid": hold(trial.time, trial.valid, time).astype(bool) & (time < trial.time[-1]-.15),
                "phase": hold(trial.time, trial.phase, time), "trial": trial,
                "pressure": np.zeros((len(time), 8)), "actual_pressure": np.zeros((len(time), 8))}
    finally:
        sim.close()


def save_replay(path, result):
    labels = ["dx_m", "dy_m", "dz_m", "rx_rad", "ry_rad", "rz_rad"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "valid", "phase"]+[f"real_{x}" for x in labels]
                        +[f"sim_{x}" for x in labels]
                        +[f"sim_regulator_{j}_psi" for j in range(1, 9)])
        for i, t in enumerate(result["time"]):
            writer.writerow([t, int(result["valid"][i]), result["phase"][i],
                             *result["actual"][i], *result["pose"][i], *result["pressure"][i]])


def plots(output, replays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, constrained_layout=True)
    for row, position in enumerate(("Position-01", "Position-02", "Position-03")):
        # The second repeat is deterministic; all nine repeats are scored.
        candidates = [r for (engine, mode, _), r in replays.items()
                      if engine == "mujoco" and mode == "command"
                      and position in str(r["trial"].path) and "Run-02" in str(r["trial"].path)]
        if not candidates:
            candidates = [r for (engine, mode, _), r in replays.items()
                          if mode == "command" and position in str(r["trial"].path)][:1]
        if not candidates:
            continue
        result = candidates[0]
        name = result["trial"].path.name
        t = result["time"]-result["trial"].onset
        for k, axis in enumerate(axes[row]):
            axis.plot(t, result["actual"][:, k]*1000, color="black", lw=2., label="Robot")
            for engine, mode, color, style, label in [
                ("previous", "command", "#ca6363", ":", "Previous MuJoCo"),
                ("mujoco", "command", "#2563eb", "-", "MuJoCo · desired pressure"),
                ("sofa", "command", "#d97706", "--", "SOFA · desired pressure"),
                ("mujoco", "measured", "#059669", "-.", "MuJoCo · measured pressure"),
            ]:
                r = replays.get((engine, mode, name))
                if r is not None:
                    axis.plot(t, r["pose"][:, k]*1000, style, color=color, lw=1.5, label=label)
            axis.axvline(30., color=".65", lw=1.)
            axis.grid(alpha=.15)
            if row == 0:
                axis.set_title(["X displacement", "Y displacement", "Z displacement"][k])
            if k == 0:
                axis.set_ylabel(f"Position {row+1}\nmm")
            if row == 2:
                axis.set_xlabel("Seconds after actuation")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Real robot vs pressure-only simulations · repeat 2 of each holdout\n"
                 "Initial baseline registration only; vertical line marks exhaust", fontsize=15)
    fig.savefig(output/"holdout_comparison.png", dpi=170)
    plt.close(fig)


def report_text(summary):
    lines = ["# Robot calibration and validation — 19 November 2026", "",
        "The active robot now has a shared, identified eight-regulator **tip-pose response model** in native MuJoCo and native SOFA. "
        "The original articulated MuJoCo and tetrahedral SOFA FEM models remain available. "
        "The new model predicts six effective pose modes; its displayed interior shape is a Hermite estimate, not an identified FEM deformation field.", "",
        "## Data and validation", "",
        "- Fit: twelve single-column stages from Run-01, Run-03 and Run-04 (13 November), including sequential fills of the five A pouches.",
        "- Validation: four untouched Run-02 stages and nine complete combined-actuator trials (18 November).",
        "- Three interrupted baseline-only holdout recordings are excluded explicitly.",
        "- The holdout logger's `_mm` fields contain raw metres; the loader records that correction. Genuine millimetre logs are also supported.",
        "- Use RB003−RB002, baseline RB001 orientation, and a proper Y-up→Z-up rotation. Only the two-second initial baseline sets registration; there is no later mocap correction, fitted scale, time shift, per-trial gain or centering of the scored trajectory.",
        "- Drop stale/invalid tracking (>150 ms) and stale pressure (>250 ms) from the relevant diagnostic. Desired commands use causal zero-order hold.",
        "- Validation includes inflation, steady hold and exhaust, from actuation to the final available sample. Errors are baseline-registered 3D tip errors, not absolute world-placement or centered-cycle errors.",
        "- Model structure was developed while inspecting these recordings. These are parameter-held-out replay results, not a preregistered blind experiment.", "",
        "## Native engine results", "",
        "| Engine/input | Single-column validation RMSE (mm) | Combined holdout RMSE (mm) | Holdout orientation RMSE (deg) |",
        "|---|---:|---:|---:|"]
    for key, groups in summary["aggregate"].items():
        if key.startswith("previous"):
            continue
        single, combined = groups.get("single_validation"), groups.get("combined_holdout")
        if single and combined:
            lines.append(f"| {key.replace('_', ' ')} | {single['tip_rmse_3d_mm']:.2f} | {combined['tip_rmse_3d_mm']:.2f} | {combined['orientation_rmse_deg']:.2f} |")
    old = summary["aggregate"].get("previous_command", {}).get("combined_holdout")
    if old:
        lines += ["", f"The previous MuJoCo unsealed mechanics, wired to the same eight regulators, gives {old['tip_rmse_3d_mm']:.2f} mm combined-holdout RMSE. "
                  "The historical default seals A and cannot execute these active-A trials; it is not silently treated as the same setup."]
    lines += ["", "Desired-command replay is the end-to-end prediction. Measured-pressure replay bypasses the fitted regulator delay/gain/lag and is a conditional diagnostic, not the same accuracy claim.", "",
        "## What changed", "",
        "1. Added explicit A1–A5/B/C/D regulator mapping. A's five pouches are independent; B, C and D each share a regulator across their five pouches.",
        "2. Fitted per-regulator zero offsets, gains, delay and fill response from measured pressures. Fitted nonlinear pressure compliance and asymmetric spatial directions from the training robot trajectories.",
        "3. Fitted orientation response from RB003 quaternions after freezing the position-driven pressure features. Both engines integrate the same six mass-spring pose modes using their own native solvers.",
        "4. Added a pressure-driven estimated backbone constrained by predicted tip position and orientation. It supports visual whole-arm motion; intermediate strain and contact are not measured by these logs. Corrected the full SOFA FEM's rest length from 0.220 to 0.296 m, scaling the volume mesh and all cavity surfaces consistently; its 0.6 s lag remains the historical PRC prior.",
        "5. Added repeatable calibration, native-engine replay, per-trial CSVs, metrics, data quality records and plots. The fitted calibration and source hashes are packaged alongside the original PRC calibration.", "",
        "The calibrated model is selected with `make_robot_sim()` in MuJoCo. SOFA's standard `run.sh` now opens the calibrated scene; `run.sh --fem` retains the full continuum scene.", "",
        "## PRC experiments", "",
        "The supplied Data.zip contains 36 historical parallel/coupled conditions. Its data are audited in `prc_archive_audit.json`. "
        "Those experiments seal the A column and excite the other three columns at a different operating condition. "
        "They remain supported by the existing `make_calibrated_sim(topology=..., reservoir_pressure_psi=...)` model and its packaged PRC calibration. "
        "They are not pooled with the November active-A trials or cited as validation of the new model. Existing PRC replay checks still run separately.", "",
        "## Limits that remain", "",
        "- Exact matching is not achieved. See phase metrics, especially combined actuation and exhaust. Training contains no exhaust recovery interval, so using fill tau for venting is an explicit assumption.",
        "- Zero and 10 psi command levels identify these actuator fits. Intermediate pressures, loads, faster commands and operating conditions outside these recordings need new validation. Several compliance powers reach the 0.35 regularization bound and the effective modal frequency reaches its upper bound; these parameters are not unique physical material measurements.",
        "- Six effective pose modes do not identify Young's modulus, pressure-dependent material strain, pouch volumes, inter-pouch contact or distributed curvature. The original full FEM is retained as an exploratory model, not relabeled calibrated.",
        "- To calibrate and validate full shape, record intermediate centerline markers or reconstructed pouch surfaces, synchronized with pressure, plus tip load/force data if contact forces matter. The present base/tip poses admit many interior shapes.",
        "- The higher-rate pilot session is incomplete and is not used as successful calibration data.", "",
        "## Run", "", "From the repository root:", "", "```bash",
        "mujoco/.venv/bin/python mujoco/scripts/validate_robot.py --engine mujoco",
        "soft-arm-sofa/run_calibrated.sh --validate",
        "soft-arm-sofa/run_calibrated.sh",
        "```", "", "The SOFA launcher uses the installed SOFA Python 3.12 runtime. "
        "Calibration additionally needs SciPy (`mujoco`'s `calibration` extra). "
        "See `calibration.json` for the historical PRC setup and `robot_response.json` for this active-regulator setup.", ""]
    return "\n".join(lines)


def main():
    """Legacy command name; all provided runs now have calibration role."""
    from calibration_report import main as calibration_main
    calibration_main()


if __name__ == "__main__":
    main()
