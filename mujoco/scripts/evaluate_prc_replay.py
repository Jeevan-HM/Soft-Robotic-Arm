"""Reproduce a parallel PRC trial with frozen MuJoCo parameters.

Run from the MuJoCo directory:
    MPLCONFIGDIR=/tmp/prc-mpl .venv/bin/python scripts/evaluate_prc_replay.py

No hardware is contacted. Logged desired S2--S4 setpoints drive the primary
prediction. A second, explicitly conditional diagnostic drives the mechanics
with measured pressures, bypassing the pneumatic model. Neither prediction
uses motion capture. Only a fixed yaw and translation are estimated from the
early registration interval; no scale, reflection, or time shift is fitted.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import html
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soft_robotic_arm import RobotCalibration, SoftArmSim, make_calibrated_sim

SOURCE_COMMIT = "dcd376e4522874306cab820016e93c8c21a2974e"
SOURCE_BLOB = "7711ca8ecb212fa9b42db1834bed292562e1797b"
SOURCE_URL = (
    "https://github.com/Jeevan-HM/Soft-Robotic-Arm/blob/"
    f"{SOURCE_COMMIT}/data/_data_extract/parallel/circular_2-10_parallel.csv"
)
OPTI_TO_MJ = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
DT = .01


def columns(data, names):
    return np.column_stack([data[n] for n in names])


def last_unique_indices(t):
    """Keep the last logged observation for each timestamp, in time order."""
    t = np.asarray(t)
    _, reverse_i = np.unique(t[::-1], return_index=True)
    return np.sort(len(t) - 1 - reverse_i)


def linear(t, x, target):
    x = np.asarray(x)
    if x.ndim == 1:
        return np.interp(target, t, x)
    return np.column_stack([np.interp(target, t, c) for c in x.T])


def hold(t, x, target):
    return x[np.clip(np.searchsorted(t, target, side="right") - 1, 0, len(t)-1)]


def span(t, lo, hi):
    return (t >= lo - 1e-8) & (t < hi - 1e-8)


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def fit_yaw_translation(predicted, actual):
    """Map predicted row vectors into the observed frame; preserve gravity."""
    a = predicted[:, :2] - predicted[:, :2].mean(axis=0)
    b = actual[:, :2] - actual[:, :2].mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    fix = np.diag([1., np.linalg.det(u @ vt)])
    rotation = np.eye(3)
    rotation[:2, :2] = u @ fix @ vt
    translation = actual.mean(axis=0) - predicted.mean(axis=0) @ rotation
    return rotation, translation


def motion_metrics(predicted, actual):
    e = (predicted - actual) * 1000
    ec = e - e.mean(axis=0)
    radial = np.linalg.norm(e, axis=1)
    pc = predicted - predicted.mean(axis=0)
    ac = actual - actual.mean(axis=0)
    actual_radius = np.sqrt(np.mean(np.sum(ac[:, :2]**2, axis=1)))
    predicted_radius = np.sqrt(np.mean(np.sum(pc[:, :2]**2, axis=1)))
    return {
        "samples": len(e),
        "rmse_3d_mm": float(np.sqrt(np.mean(np.sum(e**2, axis=1)))),
        "rmse_lateral_mm": float(np.sqrt(np.mean(np.sum(e[:, :2]**2, axis=1)))),
        "rmse_axial_mm": rmse(e[:, 2]),
        "rmse_xyz_mm": np.sqrt(np.mean(e**2, axis=0)).tolist(),
        "mean_error_xyz_mm": e.mean(axis=0).tolist(),
        "p95_3d_error_mm": float(np.percentile(radial, 95)),
        "max_3d_error_mm": float(radial.max()),
        "centered_rmse_3d_mm": float(np.sqrt(np.mean(np.sum(ec**2, axis=1)))),
        "centered_rmse_lateral_mm": float(np.sqrt(np.mean(np.sum(ec[:, :2]**2, axis=1)))),
        "centered_rmse_axial_mm": rmse(ec[:, 2]),
        "real_lateral_rms_radius_mm": float(actual_radius * 1000),
        "sim_lateral_rms_radius_mm": float(predicted_radius * 1000),
        "lateral_amplitude_ratio": float(predicted_radius / actual_radius),
        "correlation_xyz": [float(np.corrcoef(predicted[:, k], actual[:, k])[0, 1]) for k in range(3)],
    }


def load_trial(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = data["time"]
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) < 0):
        raise ValueError("Control timestamps must be finite and nondecreasing")
    desired = columns(data, [f"Desired_pressure_segment_{s}" for s in range(1, 5)])
    isolation = np.flatnonzero((desired[:-1, 0] > .1) & (desired[1:, 0] <= .1)) + 1
    if len(isolation) != 1:
        raise ValueError("Expected exactly one S1 isolation transition")
    start = float(t[isolation[0]])
    charge = float(np.median(desired[:isolation[0], 0]))
    if not np.all(np.isfinite(desired)):
        raise ValueError("Desired pressures must be finite")
    active_end = start + 180.
    if active_end > t[-1]:
        raise ValueError("Log does not cover the complete 180 s trial")
    # Pressure samples have no independent sensor acquisition timestamps.
    p = columns(data, [f"Measured_pressure_Segment_1_pouch_{k}" for k in range(1, 6)]
                + [f"Measured_pressure_Segment_{s}" for s in range(2, 5)])
    pi = last_unique_indices(t)
    pi = pi[np.all(np.isfinite(p[pi]), axis=1)]
    mt = data["mocap_time_rel_s"]
    rb = [columns(data, [f"Rigid_body_{r}_{axis}" for axis in "xyz"]) for r in (1, 2, 3)]
    q1 = columns(data, [f"Rigid_body_1_q{axis}" for axis in "xyzw"])
    finite = np.isfinite(mt) & np.all(np.isfinite(np.column_stack(rb + [q1])), axis=1)
    mi = np.flatnonzero(finite)
    mi = mi[last_unique_indices(mt[mi])]
    mi = mi[np.argsort(mt[mi], kind="stable")]
    # Express base-to-tip vector in the fixed mount's physical coordinates,
    # then convert Y-up to Z-up. Mount pose is a measurement, not a fitted pose.
    real = np.empty((len(mi), 3))
    for j, i in enumerate(mi):
        q = q1[i, [3, 0, 1, 2]].copy()
        q /= np.linalg.norm(q)
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, q)
        real[j] = OPTI_TO_MJ @ matrix.reshape(3, 3).T @ (rb[2][i] - rb[1][i])
    ci = last_unique_indices(t)
    return {
        "data": data, "start": start, "charge": charge,
        "control_t": t[ci] - start, "commands": desired[ci, 1:],
        "pressure_t": t[pi] - start, "pressures": p[pi],
        "mocap_t": mt[mi] - start, "real_tip": real,
        "quality": {
            "raw_rows": len(data), "control_duplicate_timestamps": int(len(t)-len(ci)),
            "missing_pressure_rows": int(np.sum(~np.all(np.isfinite(p), axis=1))),
            "unique_valid_mocap_frames": len(mi),
            "mocap_median_interval_s": float(np.median(np.diff(mt[mi]))),
            "mocap_max_interval_s": float(np.max(np.diff(mt[mi]))),
            "mocap_gaps_over_100ms": int(np.sum(np.diff(mt[mi]) > .1)),
            "control_max_interval_s": float(np.max(np.diff(t))),
            "isolation_log_time_s": start,
            "pressure_timestamp_limitation": "Latest measured values are logged at control time; sensor acquisition times/ages are unavailable.",
        },
    }


def make_replay_sim(charge, measured=False):
    if measured:
        # Conditional mechanics diagnostic: measured chamber pressures become
        # force inputs. No actuator lag/gain/bias and no empirical S1 sensor
        # coupling are applied again. This is not an end-to-end prediction.
        cal = RobotCalibration.load()
        cfg = replace(cal.make_arm_config(), tau_pneumatic=.001)
        sim = SoftArmSim(cfg=cfg, control_hz=100., sensor_noise_psi=0., seed=0)
        sim.set_pre_inflation(charge)
        # Match calibrated stiffness/damping while keeping measured pressures
        # absolute: the unsealed API otherwise adds p_pre to every input.
        sim.p_pre = 0.
    else:
        sim = make_calibrated_sim(topology="parallel", reservoir_pressure_psi=charge,
                                  control_hz=100., seed=0, sensor_noise_psi=0.)
    return sim


def replay(trial, measured=False):
    sim = make_replay_sim(trial["charge"], measured)
    sim.reset()
    mount = sim.data.body("mount").xpos.copy()
    # Replay the available preparation (~10 s) so active chambers and mechanics
    # settle. S1 is already charged in the model; recharge/reseal at isolation.
    warmup_steps = int(round(-trial["control_t"][0] / DT))
    prep_t = np.arange(-warmup_steps, 0) * DT
    if measured:
        prep = linear(trial["pressure_t"], trial["pressures"], prep_t)
        commands = linear(trial["pressure_t"], trial["pressures"], np.arange(18000)*DT)
        def command(p):
            return np.vstack([p[:5], np.repeat(p[5:, None], 5, axis=1)])
    else:
        prep = hold(trial["control_t"], trial["commands"], prep_t)
        commands = hold(trial["control_t"], trial["commands"], np.arange(18000)*DT)
        command = lambda p: p
    for p in prep:
        sim.step(command(p))
    if not measured:
        sim.set_reservoir_pressure(trial["charge"], column=0)
    sim.clear_pressure_log()
    obs = sim.observe()
    tip = [obs["tip_pos"] - mount]
    pressure = [np.r_[obs["pouch_pressures"][0], obs["pouch_pressures"][1:].mean(axis=1)]]
    for p in commands:
        obs = sim.step(command(p))
        tip.append(obs["tip_pos"] - mount)
        pressure.append(np.r_[obs["pouch_pressures"][0], obs["pouch_pressures"][1:].mean(axis=1)])
    sim.close()
    return np.arange(18001)*DT, np.array(tip), np.array(pressure)


def save_csv(path, names, arrays):
    values = np.column_stack(arrays)
    np.savetxt(path, values, delimiter=",", header=",".join(names), comments="", fmt="%.9g")


def make_plot(output, mt, actual, predicted, mechanics, t, observed_p, predicted_p, summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14, 12), layout="constrained")
    gs = fig.add_gridspec(5, 3, height_ratios=[1.25, 1, 1, 1, .9])
    colors = {"real": "#152e47", "sim": "#e27135", "mechanics": "#338a86"}
    m = span(mt, 160, 170)
    actual_c = actual[m] - actual[m].mean(axis=0)
    sim_c = predicted[m] - predicted[m].mean(axis=0)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(actual_c[:, 0]*1000, actual_c[:, 1]*1000, color=colors["real"], label="Robot")
    ax.plot(sim_c[:, 0]*1000, sim_c[:, 1]*1000, color=colors["sim"], label="MuJoCo")
    ax.set(xlabel="Centered X (mm)", ylabel="Centered Y (mm)", title="Late cycle: 160–170 s")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False)
    ax = fig.add_subplot(gs[0, 1:])
    err = np.linalg.norm(predicted-actual, axis=1)*1000
    ax.plot(mt, err, lw=.9, color=colors["sim"])
    ax.axvspan(20, 50, color="#dce8f1", alpha=.8, label="Alignment only")
    ax.axvspan(60, 180, color="#e6f1e6", alpha=.5, label="Scored interval")
    ax.set(xlabel="Time after S1 isolation (s)", ylabel="3D tip error (mm)", xlim=(0,180),
           title="Fixed early alignment; no time shift or scale adjustment")
    ax.legend(frameon=False, loc="upper left")
    m = span(mt, 60, 180)
    origin = actual[span(mt, 20, 50)].mean(axis=0)
    for k, axis in enumerate("XYZ"):
        ax = fig.add_subplot(gs[1, k])
        detail = span(mt, 160, 180)
        ax.plot(mt[detail], (actual[detail,k]-origin[k])*1000, color=colors["real"], label="Robot")
        ax.plot(mt[detail], (predicted[detail,k]-origin[k])*1000, color=colors["sim"], label="Command replay")
        ax.plot(mt[detail], (mechanics[detail,k]-origin[k])*1000, color=colors["mechanics"], lw=.9, alpha=.8, label="Measured-pressure diagnostic")
        ax.set(xlabel="Time after isolation (s)", ylabel=f"{axis} relative to early mean (mm)")
        if k == 0:
            ax.legend(frameon=False, fontsize=8)
    for k in range(3):
        ax = fig.add_subplot(gs[2, k])
        detail = span(t, 160, 180)
        ax.plot(t[detail], observed_p[detail, 5+k], color=colors["real"], label="Robot")
        ax.plot(t[detail], predicted_p[detail, 5+k], color=colors["sim"], label="MuJoCo")
        ax.set(xlabel="Time after isolation (s)", ylabel="Pressure (psi)", title=f"Active segment S{k+2}")
    ax = fig.add_subplot(gs[3, :2])
    for k in range(5):
        line, = ax.plot(t, observed_p[:, k], lw=.7, label=f"P{k+1}")
        ax.plot(t, predicted_p[:,k], ls="--", lw=.8, color=line.get_color())
    ax.set(xlabel="Time after isolation (s)", ylabel="Pressure (psi)", xlim=(0,180),
           title="S1 sealed pouches: robot solid, MuJoCo dashed")
    ax.legend(frameon=False, ncols=5, fontsize=8)
    ax = fig.add_subplot(gs[3, 2])
    cycles = summary["cycles"]
    ax.plot([c["start_s"]+5 for c in cycles], [c["rmse_3d_mm"] for c in cycles], "o-", color=colors["sim"], label="Registered")
    ax.plot([c["start_s"]+5 for c in cycles], [c["centered_rmse_3d_mm"] for c in cycles], "o-", color=colors["mechanics"], label="Centered diagnostic")
    ax.set(xlabel="Cycle midpoint (s)", ylabel="3D RMSE (mm)", title="Cycle-by-cycle consistency")
    ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(gs[4,:])
    ax.axis("off")
    s = summary["motion"]["evaluation_60_180"]
    p = summary["pressure"]["evaluation_60_180"]
    ax.text(0, .85, f"Later-interval 3D RMSE: {s['rmse_3d_mm']:.2f} mm    |    Lateral: {s['rmse_lateral_mm']:.2f} mm    |    Axial: {s['rmse_axial_mm']:.2f} mm", fontsize=14, weight="bold")
    ax.text(0, .49, f"Centered dynamic 3D RMSE: {s['centered_rmse_3d_mm']:.2f} mm    |    Lateral amplitude: {s['lateral_amplitude_ratio']:.0%} of robot    |    Active pressure RMSE: {p['active_rmse_psi']:.3f} psi")
    ax.text(0, .12, "One historical calibration/validation trial; later samples reserved from coordinate alignment. Registration removes fixed offsets.\nThis measures reproduction of the old run, not unseen-run generalization or absolute global positioning.", color="#475569")
    fig.suptitle("PRC parallel circular trial · 2 psi sealed S1 · 10 psi active peak · 0.1 Hz", fontsize=17, weight="bold")
    fig.savefig(output/"comparison.png", dpi=170)
    fig.savefig(output/"comparison.pdf")
    plt.close(fig)
    # A compact preview keeps the two central findings legible in chat.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axes[0]
    ax.plot(actual_c[:, 0]*1000, actual_c[:, 1]*1000, color=colors["real"], lw=2, label="Robot")
    ax.plot(sim_c[:, 0]*1000, sim_c[:, 1]*1000, color=colors["sim"], lw=2, label="MuJoCo")
    ax.set(xlabel="Centered X (mm)", ylabel="Centered Y (mm)", title="Later cycle: simulated motion is too large")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.axvspan(20, 50, color="#dce8f1", label="Alignment interval")
    ax.axvspan(60, 180, color="#e6f1e6", alpha=.5, label="Scored interval")
    ax.plot(mt, err, color=colors["sim"], lw=.8)
    ax.set(xlabel="Time after S1 isolation (s)", ylabel="3D tip error (mm)",
           title=f"Later 3D RMSE: {s['rmse_3d_mm']:.2f} mm", xlim=(0,180))
    ax.legend(frameon=False, fontsize=8, ncols=2)
    fig.suptitle("Parallel PRC circular replay · fixed early coordinate alignment", fontsize=14, weight="bold")
    fig.savefig(output/"summary.png", dpi=160)
    plt.close(fig)


def write_report(output, summary):
    s = summary["motion"]["evaluation_60_180"]
    d = summary["motion"]["measured_pressure_diagnostic_60_180"]
    p = summary["pressure"]["evaluation_60_180"]
    b = summary["base_to_tip_length"]["evaluation_60_180"]
    rows = [
        ("3D tip RMSE, fixed early registration", f"{s['rmse_3d_mm']:.3f} mm"),
        ("Lateral vector RMSE", f"{s['rmse_lateral_mm']:.3f} mm"),
        ("Axial RMSE", f"{s['rmse_axial_mm']:.3f} mm"),
        ("95th-percentile / maximum 3D error", f"{s['p95_3d_error_mm']:.3f} / {s['max_3d_error_mm']:.3f} mm"),
        ("Centered dynamic 3D RMSE (diagnostic)", f"{s['centered_rmse_3d_mm']:.3f} mm"),
        ("Simulated / real lateral RMS amplitude", f"{s['lateral_amplitude_ratio']:.1%}"),
        ("Active chamber pressure RMSE, all S2–S4", f"{p['active_rmse_psi']:.3f} psi"),
        ("Sealed S1 pressure RMSE, all five pouches", f"{p['reservoir_rmse_psi']:.3f} psi"),
        ("Base-to-tip length RMSE, no translation correction", f"{b['rmse_mm']:.3f} mm"),
        ("Mechanics given measured pressures: 3D RMSE", f"{d['rmse_3d_mm']:.3f} mm"),
    ]
    table = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k,v in rows)
    align = summary["registration"]
    body = f"""<!doctype html><html><head><meta charset="utf-8"><title>PRC parallel sim-to-real evaluation</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#172f46}}h1{{line-height:1.2}}table{{border-collapse:collapse;width:100%}}td{{padding:9px 12px;border-bottom:1px solid #ddd}}td:last-child{{font-variant-numeric:tabular-nums;text-align:right}}img{{width:100%}}code{{font-size:13px}}.note{{background:#eef3f6;padding:16px;border-radius:8px}}</style></head><body>
<h1>PRC parallel circular trial: MuJoCo versus the robot</h1>
<p>Replayed <a href="{SOURCE_URL}">circular_2-10_parallel.csv</a>: 2 psi nominal sealed S1 charge, 10 psi active-command peak, 0.1 Hz, 180 s after isolation. Model physics and calibration parameters were frozen.</p>
<p class="note"><strong>Result:</strong> {s['rmse_3d_mm']:.2f} mm registered 3D tip RMSE over 60–180 s. The model produces {s['lateral_amplitude_ratio']:.0%} of the robot’s lateral motion amplitude. This is a replay of a dataset already referenced by the model calibration, not an independent new-run validation.</p>
<table>{table}</table><p>The 3D value is the RMS Euclidean error; lateral is the RMS XY-vector error. These are not averages of per-axis RMSEs.</p>
<h2>Comparison</h2><img src="comparison.png" alt="Simulation versus robot motion and pressure comparison">
<h2>How the comparison was made</h2><ol>
<li>Located S1 isolation at log time {summary['data_quality']['isolation_log_time_s']:.6f} s. Replayed the available preparation with active baseline commands, then recharged/resealed simulated S1 at isolation. The model approximates preparation with an already charged S1; initial transients are not part of the headline score.</li>
<li>Applied logged desired S2–S4 commands with zero-order hold at 100 Hz. Kept the packaged actuator gains, biases, 0.5 s transport delay, 0.6 s pneumatic lag, reservoir leakage and mechanics. Only random sensor noise was disabled (2 mpsi in the packaged model).</li>
<li>Deduplicated motion capture by acquisition timestamp, used RB003 minus RB002, and expressed it in RB001’s mount frame before converting Y-up to Z-up. Interpolated simulated predictions to the observed frame times. No mocap data changed the simulated state.</li>
<li>Fitted yaw ({align['yaw_degrees']:.3f}°) and a constant translation on 20–50 s only, then froze both. Translation in mm: {np.round(align['translation_mm'],3).tolist()}. No time shift, scale, reflection, or physical parameter was fitted. The later scoring interval is 60–180 s, containing {s['samples']} unique observed mocap frames.</li>
<li>Reported centered motion separately; subtracting an evaluation-period mean removes bias and therefore makes a more permissive diagnostic. Base-to-tip length is compared without translating either vector.</li>
<li>For a conditional mechanics diagnostic, fed measured pressures directly to the same mechanics while bypassing pneumatic delay/gain/bias and reservoir sensing. Applied the primary replay’s same fixed registration. This diagnostic uses information unavailable to command-only prediction; it is not a replacement headline score.</li></ol>
<h2>Interpretation and limits</h2>
<p>The largest motion mismatch is lateral amplitude: the simulation’s lateral RMS radius is {s['sim_lateral_rms_radius_mm']:.2f} mm versus {s['real_lateral_rms_radius_mm']:.2f} mm for the robot ({(s['lateral_amplitude_ratio']-1)*100:.0f}% larger). Replacing predicted chamber pressures with measured pressures does not close this gap: the conditional mechanics diagnostic has {d['rmse_3d_mm']:.2f} mm 3D RMSE and a {d['lateral_amplitude_ratio']:.0%} lateral amplitude ratio. This points to a pressure-to-motion mismatch beyond actuator-pressure prediction alone; it does not identify a unique physical parameter to change.</p>
<p>Fixed registration removes coordinate-origin and mean-shape differences present in the early interval. Thus registered tip errors assess later trajectory reproduction and drift, not global positioning accuracy. The uncorrected mean base-to-tip lengths are {b['real_mean_mm']:.2f} mm (robot) and {b['sim_mean_mm']:.2f} mm (simulation); the mean simulated-minus-real discrepancy is {b['mean_error_mm']:.2f} mm. Marker-center offsets, rest geometry, and mean mechanics cannot be separated from this trial alone.</p>
<p>Pressure acquisition timestamps/ages were not recorded separately, so pressure comparison uses the latest measurement at the logged control time. Motion capture has {summary['data_quality']['mocap_gaps_over_100ms']} gaps longer than 100 ms across the full log, with a maximum gap of {summary['data_quality']['mocap_max_interval_s']:.3f} s. Motion scores use only unique observed frames, without generating extra measurement samples. The log has no validity flags to audit tracking confidence.</p>
<p>Cycle scores describe variation within this single recording. They are not independent robot repeats. A new parallel-topology run, withheld from calibration and independently registered to the model, is needed to establish present-day transfer accuracy. This experiment evaluates the pressure-to-motion plant, not a closed-loop PRC controller on hardware.</p>
<h2>Reproduce and inspect</h2><pre>{html.escape(summary['reproduce_command'])}</pre>
<p><a href="metrics.json">All metrics and provenance</a> · <a href="native_mocap_comparison.csv">Paired unique mocap frames</a> · <a href="replay_signals.csv">100 Hz predicted signals and pressure comparison</a> · <a href="cycle_metrics.csv">Cycle metrics</a> · <a href="comparison.pdf">Vector figure PDF</a></p>
<p>Source commit: <code>{SOURCE_COMMIT}</code>. Input SHA-256: <code>{summary['provenance']['csv_sha256']}</code>. Full model and calibration settings are recorded in metrics.json.</p>
</body></html>"""
    (output/"report.html").write_text(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT/"data/prc_parallel/circular_2-10_parallel.csv")
    parser.add_argument("--output", type=Path, default=ROOT/"output/prc_parallel_circular_2-10")
    args = parser.parse_args()
    if args.csv.name.lower() != "circular_2-10_parallel.csv":
        parser.error("This protocol and source manifest are specific to circular_2-10_parallel.csv")
    raw = args.csv.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if blob != SOURCE_BLOB:
        parser.error("CSV differs from the pinned public PRC recording; verify its provenance first")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    trial = load_trial(args.csv)
    t, tip, pressure = replay(trial)
    _, conditional_tip, _ = replay(trial, measured=True)
    m = span(trial["mocap_t"], 0, 180)
    mt = trial["mocap_t"][m]
    actual = trial["real_tip"][m]
    pred = linear(t, tip, mt)
    conditional = linear(t, conditional_tip, mt)
    alignment = span(mt, 20, 50)
    rotation, translation = fit_yaw_translation(pred[alignment], actual[alignment])
    registered = pred @ rotation + translation
    registered_conditional = conditional @ rotation + translation
    real_p = linear(trial["pressure_t"], trial["pressures"], t)
    windows = {"alignment_20_50": (20,50), "early_cycle_60_70": (60,70),
               "late_cycle_160_170": (160,170), "evaluation_60_180": (60,180),
               "startup_0_20_diagnostic": (0,20)}
    motion, pressure_metrics, length_metrics = {}, {}, {}
    for label, (lo, hi) in windows.items():
        mi = span(mt, lo, hi)
        ti = span(t, lo, hi)
        motion[label] = motion_metrics(registered[mi], actual[mi])
        pe = pressure[ti] - real_p[ti]
        pressure_metrics[label] = {
            "active_rmse_psi": rmse(pe[:, 5:]), "reservoir_rmse_psi": rmse(pe[:, :5]),
            "rmse_per_channel_psi": np.sqrt(np.mean(pe**2,axis=0)).tolist(),
            "bias_per_channel_psi": pe.mean(axis=0).tolist(),
        }
        real_length, sim_length = np.linalg.norm(actual[mi], axis=1), np.linalg.norm(pred[mi],axis=1)
        length_metrics[label] = {"rmse_mm": rmse((sim_length-real_length)*1000),
                                 "mean_error_mm": float(np.mean(sim_length-real_length)*1000),
                                 "real_mean_mm": float(real_length.mean()*1000),
                                 "sim_mean_mm": float(sim_length.mean()*1000)}
    eval_i = span(mt, 60, 180)
    motion["measured_pressure_diagnostic_60_180"] = motion_metrics(registered_conditional[eval_i], actual[eval_i])
    motion["unregistered_coordinate_discrepancy_60_180"] = {
        **motion_metrics(pred[eval_i], actual[eval_i]),
        "interpretation": "Includes unknown segment-axis yaw and marker-origin offsets; not a pure model error.",
    }
    cycles = []
    for lo in range(60, 180, 10):
        ci = span(mt, lo, lo+10)
        cycles.append({"start_s": lo, "end_s": lo+10, **motion_metrics(registered[ci], actual[ci])})
    calibration_path = ROOT/"soft_robotic_arm/data/calibration.json"
    summary = {
        "trial": "circular_2-10_parallel", "topology": "parallel",
        "nominal_charge_psi": trial["charge"], "duration_s": 180.,
        "interpretation": "Reproduction of a dataset previously used for calibration/validation, not independent sim-to-real validation.",
        "data_quality": trial["quality"], "motion": motion, "pressure": pressure_metrics,
        "base_to_tip_length": length_metrics, "cycles": cycles,
        "registration": {"fit_interval_s": [20,50], "evaluation_interval_s": [60,180],
                         "row_vector_rotation": rotation.tolist(), "determinant": float(np.linalg.det(rotation)),
                         "yaw_degrees": float(np.rad2deg(np.arctan2(rotation[0,1],rotation[0,0]))),
                         "translation_mm": (translation*1000).tolist(), "scale": 1., "time_shift_s": 0.,
                         "scope": "Fixed yaw and translation only; do not interpret as absolute global positioning accuracy."},
        "provenance": {"source_url": SOURCE_URL, "source_commit": SOURCE_COMMIT,
                       "csv_path": str(args.csv.resolve()), "csv_sha256": hashlib.sha256(raw).hexdigest(),
                       "csv_git_blob_sha1": blob, "calibration_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
                       "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "model_sha256": hashlib.sha256((ROOT/"soft_robotic_arm/model.py").read_bytes()).hexdigest(),
                       "simulator_sha256": hashlib.sha256((ROOT/"soft_robotic_arm/simulator.py").read_bytes()).hexdigest()},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "mujoco": mujoco.__version__,
                    "matplotlib": matplotlib.__version__, "control_hz": 100., "physics_hz": 1000.,
                    "sensor_noise_psi": 0., "seed": 0},
        "mechanics_diagnostic": {
            "inputs": "All eight measured pressures at control log timestamps; active values broadcast to their five pouches.",
            "pneumatic_model": "Bypassed: gain=1, bias=0, delay=0, tau=physics timestep.",
            "stiffness": "Same nominal-charge stiffness/damping as the primary calibrated replay; additive command baseline=0.",
            "limitation": "S1 sensor pressures include deformation effects; using them as force inputs is a conditional diagnostic, not exact physical ground truth.",
            "mocap_sampling": "Main motion scores are frame-weighted at unique acquisition timestamps, not interpolated measurement ticks.",
        },
        "frozen_calibration": json.loads(calibration_path.read_text()),
        "reproduce_command": "MPLCONFIGDIR=/tmp/prc-mpl .venv/bin/python scripts/evaluate_prc_replay.py",
    }
    # Strict JSON disallows silently serializing numerical failures as NaN.
    (output/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    axis_names = lambda prefix: [f"{prefix}_{axis}_m" for axis in "xyz"]
    save_csv(output/"native_mocap_comparison.csv", ["time_after_isolation_s", "evaluation_mask"]
             +axis_names("robot")+axis_names("sim_registered")+axis_names("mechanics_registered")
             +axis_names("sim_unregistered")+axis_names("error"),
             [mt, eval_i.astype(int), actual, registered, registered_conditional, pred, registered-actual])
    pressure_names = [f"S1_P{k}" for k in range(1,6)]+[f"S{s}" for s in range(2,5)]
    save_csv(output/"replay_signals.csv", ["time_after_isolation_s"]
             +[f"desired_S{s}_psi" for s in range(2,5)]
             +[f"robot_{n}_psi" for n in pressure_names]+[f"sim_{n}_psi" for n in pressure_names]
             +axis_names("sim_mount_relative")+axis_names("mechanics_mount_relative"),
             [t, hold(trial["control_t"], trial["commands"], t), real_p, pressure, tip, conditional_tip])
    cycle_keys = ["start_s", "end_s", "samples", "rmse_3d_mm", "rmse_lateral_mm", "rmse_axial_mm",
                  "centered_rmse_3d_mm", "centered_rmse_lateral_mm", "centered_rmse_axial_mm", "lateral_amplitude_ratio"]
    with (output/"cycle_metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, cycle_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cycles)
    make_plot(output, mt, actual, registered, registered_conditional, t, real_p, pressure, summary)
    write_report(output, summary)
    print(json.dumps({"motion":motion["evaluation_60_180"], "pressure":pressure_metrics["evaluation_60_180"],
                      "length":length_metrics["evaluation_60_180"], "registration":summary["registration"],
                      "output":str(output.resolve())},indent=2))


if __name__ == "__main__":
    main()
