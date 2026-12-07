"""Report fit residuals on all supplied calibration runs, using native engines.

This is a calibration diagnostic, not an independent robot accuracy test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from refine_robot import calibration_trials
from validate_robot import errors, make_engine, pooled, replay, save_replay


def calibration_fit(path, engine, trials, output, label, measured=False):
    sim = make_engine(engine, path)
    rows, results, radial = [], {}, []
    try:
        for trial in trials:
            result = replay(trial, sim, measured=measured)
            metric = errors(result)
            group = "combined_calibration" if "Holdout" in trial.path.name else "single_column_calibration"
            rows.append({"file": str(trial.path.relative_to(ROOT)), "data_role": "calibration", "model": label,
                         "group": group, "engine": engine, "input": "measured" if measured else "command",
                         "fit_residuals": metric,
                         "phases": {str(p): errors(result, result["phase"] == p) for p in np.unique(result["phase"])},
                         "quality": trial.quality})
            results[trial.path.name] = result
            valid = result["valid"]
            radial.append(np.linalg.norm(result["pose"][valid, :3]-result["actual"][valid, :3], axis=1)*1000.)
            if output is not None:
                mode = "measured" if measured else "command"
                save_replay(output/f"{label}_{engine}_{mode}_{trial.path.stem}.csv", result)
            print("calibration fit", label, engine, trial.path.name, round(metric["tip_rmse_3d_mm"], 3), flush=True)
    finally:
        sim.close()
    aggregate = {"all_calibration": pooled([r["fit_residuals"] for r in rows])}
    for group in ("single_column_calibration", "combined_calibration"):
        aggregate[group] = pooled([r["fit_residuals"] for r in rows if r["group"] == group])
    all_errors = np.concatenate(radial)
    aggregate["all_calibration"].update({"p95_3d_error_mm": float(np.percentile(all_errors, 95)),
                                         "max_3d_error_mm": float(all_errors.max())})
    return rows, results, aggregate


TASK_LABELS = {
    (0, 1, 2, 3, 4): "Uniform A-side inflation (A1-A5)",
    (5,): "B-column bending",
    (6,): "C-column bending",
    (7,): "D-column bending",
    (5, 6): "B + C combined bending",
    (0, 1, 6): "A1 + A2 + C combined motion",
    (4, 5, 7): "A5 + B + D combined motion",
}


def task_key(result):
    """Identify an experiment by its physical actuation, never its filename."""
    return tuple(np.flatnonzero(result["trial"].command.max(axis=0) > 1.0))


def plots(output, current, sofa):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    groups = {key: [name for name, result in current.items() if task_key(result) == key]
              for key in TASK_LABELS}

    # The three combined motions are shown as clean task-level traces. The line
    # is the repeat mean; the grey envelope shows real-robot repeat variation.
    combined = {
        (5, 6): "robot_vs_sim_bc_bending.png",
        (0, 1, 6): "robot_vs_sim_a1_a2_c_motion.png",
        (4, 5, 7): "robot_vs_sim_a5_b_d_motion.png",
    }
    for key, filename in combined.items():
        names = groups[key]
        duration = min(current[name]["time"][-1] - current[name]["time"][0] for name in names)
        grid = np.arange(0.0, duration + 1e-9, 0.05)
        actual, mujoco_fit, sofa_fit = [], [], []
        for name in names:
            result = current[name]
            time = result["time"] - result["time"][0]
            valid = result["valid"]
            actual.append(np.column_stack([
                np.interp(grid, time[valid], result["actual"][valid, j]) for j in range(3)]))
            mujoco_fit.append(np.column_stack([
                np.interp(grid, time, result["pose"][:, j]) for j in range(3)]))
            if sofa:
                other = sofa[name]
                other_time = other["time"] - other["time"][0]
                sofa_fit.append(np.column_stack([
                    np.interp(grid, other_time, other["pose"][:, j]) for j in range(3)]))
        actual = np.asarray(actual) * 1000.0
        mujoco_fit = np.asarray(mujoco_fit) * 1000.0
        sofa_fit = np.asarray(sofa_fit) * 1000.0 if sofa_fit else None
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True, constrained_layout=True)
        for j, axis in enumerate(axes):
            axis.fill_between(grid, actual[:, :, j].min(axis=0), actual[:, :, j].max(axis=0),
                              color="black", alpha=.10, linewidth=0, label="Robot repeat range")
            axis.plot(grid, actual[:, :, j].mean(axis=0), color="black", lw=2.2, label="Real robot")
            axis.plot(grid, mujoco_fit[:, :, j].mean(axis=0), color="#2563eb", lw=1.8,
                      label="MuJoCo current fit")
            if sofa_fit is not None:
                axis.plot(grid, sofa_fit[:, :, j].mean(axis=0), color="#d97706", lw=1.8, ls="--",
                          label="SOFA current fit")
            axis.axvline(30.0, color=".55", lw=1.0, ls=":")
            axis.set_title(("X-axis motion", "Y-axis motion", "Z-axis motion")[j])
            axis.set_xlabel("Time after pressure applied (s)")
            axis.grid(alpha=.18)
        axes[0].set_ylabel("Robot-tip displacement (mm)")
        axes[-1].text(30.2, axes[-1].get_ylim()[1], "Pressure released", color=".35",
                      fontsize=8, va="top", ha="left")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
        fig.suptitle(f"{TASK_LABELS[key]}: real robot vs current simulation fit\n"
                     "Mean of three calibration recordings", fontsize=13)
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)

    # Compact task-level physical comparison. Peak displacement gives the real
    # robot a directly comparable value instead of treating it as zero error.
    keys = list(TASK_LABELS)
    y = np.arange(len(keys)); height = .34
    def peak_motion(result, field):
        values = result[field][result["valid"], :3]
        return float(np.linalg.norm(values, axis=1).max() * 1000.0)
    robot_values = [[peak_motion(current[name], "actual") for name in groups[key]] for key in keys]
    mujoco_values = [[peak_motion(current[name], "pose") for name in groups[key]] for key in keys]
    sofa_values = [[peak_motion(sofa[name], "pose") for name in groups[key]] for key in keys] if sofa else []
    fig, ax = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    offsets = (-height, 0.0, height) if sofa else (-height/2, height/2)
    ax.barh(y + offsets[0], [np.mean(v) for v in robot_values], height=height,
            xerr=[np.std(v) for v in robot_values], color="#222222", capsize=3, label="Real robot")
    ax.barh(y + offsets[1], [np.mean(v) for v in mujoco_values], height=height,
            xerr=[np.std(v) for v in mujoco_values], color="#2563eb", capsize=3, label="MuJoCo current fit")
    if sofa:
        ax.barh(y + offsets[2], [np.mean(v) for v in sofa_values], height=height,
                xerr=[np.std(v) for v in sofa_values], color="#d97706", capsize=3, label="SOFA current fit")
    ax.set_yticks(y, [TASK_LABELS[key] for key in keys]); ax.invert_yaxis(); ax.legend(frameon=False)
    ax.set_xlabel("Peak 3D robot-tip displacement (mm; mean +/- SD)")
    ax.grid(axis="x", alpha=.18)
    ax.set_title("Real robot and simulation motion by actuation task")
    fig.savefig(output / "robot_vs_sim_task_motion.png", dpi=180)
    plt.close(fig)


def report(summary):
    rows = ["# All-run robot calibration", "",
            "**Every supplied current-robot run is calibration data. There is no robot test set or holdout in this workflow.** "
            "The input filenames containing `Holdout` do not change that role. Earlier development test/holdout claims are superseded.", "",
            "The calibration uses all 25 complete actuation recordings and three baseline-only recordings for setup/offset registration. "
            "Only synthetic inputs are used for software checks. The following numbers are residuals on the data used for fitting, not an independent estimate of physical prediction accuracy.", "",
            "## Calibration mismatch", "", "| Model | All 25 runs: 3D tip RMSE (mm) | 16 single-column runs (mm) | 9 combined runs (mm) | Orientation RMSE (deg) |",
            "|---|---:|---:|---:|---:|"]
    for name, groups in summary["calibration_fit"].items():
        a = groups["all_calibration"]
        rows.append(f"| {name} | {a['tip_rmse_3d_mm']:.3f} | {groups['single_column_calibration']['tip_rmse_3d_mm']:.3f} | {groups['combined_calibration']['tip_rmse_3d_mm']:.3f} | {a['orientation_rmse_deg']:.3f} |")
    current = summary["calibration_fit"]["MuJoCo"]["all_calibration"]
    rows += ["", f"MuJoCo's calibration residual has a 95th percentile of {current['p95_3d_error_mm']:.2f} mm and maximum of {current['max_3d_error_mm']:.2f} mm. "
             "RMSE is not an upper bound or a guarantee that each point matches exactly.", "",
             "## Changes", "",
             "- Removed run-number splits and repeat cross-validation. All complete runs fit the dynamics; no supplied run is withheld or reported as a test.",
             "- Calibrated command-to-motion timing separately from pressure-sensor timing. The latent activation state represents the observed actuator response, not a measured chamber pressure.",
             "- Kept separately identified regulator gain, offset, fill/exhaust delay and pressure time constants for predicted pressure readings. Measured-pressure replay uses its own all-run mechanics fit.",
             "- Calibrated per-pouch response, asymmetric recovery, slow creep, column interactions and relaxing initial deformation. Static setup registration uses pre-actuation marker geometry.",
             "- Minimized a regularized, recording-balanced position residual, then refined on the exact 5 ms native integration clock. No record-index lookup, stored motion playback, future mocap correction, per-run fitted scale or test-trajectory alignment drives the simulation.", "",
             "## What these results establish", "",
             "This is the smallest calibration mismatch found by this fit procedure in its model family. It is not proof of a global minimum or of the gap on future physical experiments. "
             "Accurate calibration does not by itself establish predictive accuracy. Fresh robot recordings would be required for a separate independent assessment, and none of the supplied runs are assigned that role.", "",
             "The calibrated models predict six effective tip-pose modes in native MuJoCo and SOFA. Interior shape is estimated from tip position/orientation; full FEM material strain, distributed deformation and contact forces remain unidentified. "
             "The original tetrahedral FEM retains its corrected 0.296 m geometry as a separate exploratory model.", "",
             "A3/A4 have no observed exhaust recovery intervals. New loads, other command levels, faster inputs and new marker/mount setups remain outside the supplied calibration coverage.", "",
             "## Data provenance", "",
             "`metrics.json` records every calibration source, source hashes, quality masks, per-run/per-phase fit residuals and numerical agreement between engines. "
             "The three baseline-only logs do not invent an actuation response. Stale or invalid tracking is excluded using receipt-age/finite-value checks, with counts retained. "
             "The known `_mm` headings containing raw metres are corrected explicitly.", "",
             "The 36 supplied PRC archive conditions use historical sealed-reservoir plumbing. They remain a separate historical calibration source and are not pooled with the active-eight-regulator dynamics or used as a test set for this model.", "",
             "## Reproduce", "", "```bash",
             "mujoco/.venv/bin/python mujoco/scripts/calibrate_all_robot.py",
             "soft-arm-sofa/run.sh --calibration-report",
             "```", "", "The fitter writes a candidate. The deployed package calibration is updated after fitting and software/numerical checks; it is byte-matched to the calibration recorded in this report.", ""]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=ROOT/"soft_robotic_arm/data/robot_response.json")
    parser.add_argument("--output", type=Path, default=ROOT/"output/robot_calibration_all_runs")
    parser.add_argument("--engine", choices=("mujoco", "both"), default="both")
    parser.add_argument("--include-measured", action="store_true")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    trials, baselines = calibration_trials()
    actual_paths = {str(a.path.relative_to(ROOT)) for a in trials}
    listed_paths = {r["path"] for r in calibration["source"].get("calibration", [])}
    if actual_paths != listed_paths or calibration["source"].get("validation") or calibration["source"].get("testing"):
        raise ValueError("the deployed calibration must include all supplied complete runs and no test/holdout roles; refit with calibrate_all_robot.py")
    args.output.mkdir(parents=True, exist_ok=True)
    fits, all_rows = {}, []
    rows, current, aggregate = calibration_fit(args.calibration, "mujoco", trials, args.output, "calibrated")
    fits["MuJoCo"] = aggregate; all_rows += rows
    summary = {"data_role": "calibration_only", "independent_robot_test_runs": 0,
               "dynamic_calibration_runs": len(trials), "baseline_calibration_runs": len(baselines),
               "metric_semantics": "fit residual on supplied calibration data, not independent test accuracy",
               "calibration_fit": fits, "per_run_calibration_residuals": all_rows,
               "calibration": calibration, "solver_consistency": {},
               "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
               "runtime": {"python": platform.python_version(), "numpy": np.__version__}}
    sofa = {}
    if args.engine == "both":
        rows, sofa, aggregate = calibration_fit(args.calibration, "sofa", trials, args.output, "calibrated")
        fits["SOFA"] = aggregate; all_rows += rows
        delta = np.concatenate([current[name]["pose"]-sofa[name]["pose"] for name in current])
        summary["solver_consistency"] = {"max_tip_difference_mm": float(np.linalg.norm(delta[:, :3], axis=1).max()*1000),
                                          "max_rotation_vector_difference_deg": float(np.linalg.norm(delta[:, 3:], axis=1).max()*180/np.pi)}
    if args.include_measured:
        summary["conditional_measured_pressure_fit"] = {}
        for engine in (("mujoco", "sofa") if args.engine == "both" else ("mujoco",)):
            rows, _, aggregate = calibration_fit(args.calibration, engine, trials, args.output, "conditional", measured=True)
            summary["conditional_measured_pressure_fit"][engine] = aggregate; all_rows += rows
    (args.output/"metrics.json").write_text(json.dumps(summary, indent=2)+"\n")
    (args.output/"report.md").write_text(report(summary))
    plots(args.output, current, sofa)
    print(json.dumps({"data_role": summary["data_role"], "independent_robot_test_runs": 0,
                      "calibration_fit": fits, "solver_consistency": summary["solver_consistency"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
