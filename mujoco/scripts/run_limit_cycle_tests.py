"""Offline periodic-orbit, disturbance and equilibrium tests in native engines.

Use the Python 3.12 environment configured by soft-arm-sofa/run_calibrated.sh
for --engine both/sofa. No hardware interface or network client is imported.
The calibrated active-eight response is tested, not the exploratory SOFA FEM.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mujoco"))
sys.path.insert(0, str(ROOT / "soft-arm-sofa"))
from soft_robotic_arm.robot_response import ResponseCalibration

HZ = 20
TAIL_CYCLES = 5
LIMITS = {
    "cycle_tip_rms_mm": 0.1,
    "cycle_tip_max_mm": 0.5,
    "cycle_relative_rms": 0.01,
    "cycle_rotation_rms_deg": 0.1,
    "cycle_pressure_max_psi": 0.01,
    "cycle_memory_relative": 0.001,
    "cycle_tip_velocity_rms_mm_s": 0.01,
    "cycle_rotation_velocity_rms_deg_s": 0.01,
    "minimum_orbit_rms_mm": 0.1,
    "recovery_tip_mm": 0.1,
    "recovery_rotation_deg": 0.1,
    "recovery_pressure_psi": 0.01,
    "equilibrium_tail_rms_mm": 0.01,
    "equilibrium_speed_mm_s": 0.01,
    "engine_tip_rms_mm": 0.1,
    "engine_tip_max_mm": 0.5,
    "engine_rotation_rms_deg": 0.1,
}
REPRESENTATIVES = {"B", "circular_columns", "traveling_A", "A5_B_D"}


@dataclass(frozen=True)
class Case:
    profile: str
    frequency_hz: float
    peak_psi: float
    channels: tuple[int, ...]
    phases: tuple[float, ...]

    @property
    def name(self):
        return f"{self.profile}_{self.frequency_hz:g}Hz_{self.peak_psi:g}psi"

    @property
    def period(self):
        return 1 / self.frequency_hz

    def waveform(self):
        count = round(HZ * self.period)
        if not np.isclose(count / HZ, self.period):
            raise ValueError("Choose periods with an integer number of control ticks")
        theta = 2 * np.pi * np.arange(count) / count
        command = np.zeros((count, 8))
        for channel, phase in zip(self.channels, self.phases):
            command[:, channel] = self.peak_psi * (1 - np.cos(theta + phase)) / 2
        return command


def cases():
    result = []
    for channel, name in enumerate(("A1", "A2", "A3", "A4", "A5", "B", "C", "D")):
        for peak in (5., 10.):
            result.append(Case(name, .1, peak, (channel,), (0.,)))
    profiles = {
        "uniform_A": (tuple(range(5)), (0.,) * 5),
        "BC_quadrature": ((5, 6), (0., np.pi / 2)),
        "circular_columns": (tuple(range(8)), (0.,) * 5 + (np.pi / 2, np.pi, 3 * np.pi / 2)),
        "traveling_A": (tuple(range(5)), tuple(2 * np.pi * np.arange(5) / 5)),
    }
    for name, (channels, phases) in profiles.items():
        for frequency in (.05, .1, .2, .25):
            for peak in (5., 10.):
                result.append(Case(name, frequency, peak, channels, phases))
    for name, channels, phases in (
        ("A1_A2_C", (0, 1, 6), (0., 0., np.pi / 2)),
        ("A5_B_D", (4, 5, 7), (0., 2 * np.pi / 3, 4 * np.pi / 3)),
    ):
        for peak in (5., 10.):
            result.append(Case(name, .1, peak, channels, phases))
    return result


def make_engine(name):
    if name == "mujoco":
        from soft_robotic_arm.robot_simulator import RobotArmSim
    else:
        from calibrated_arm import RobotArmSim
    return RobotArmSim(control_hz=HZ, visuals=False)


def velocity(sim, engine):
    return sim.data.qvel.copy() if engine == "mujoco" else np.asarray(sim.dofs.velocity.value).reshape(6).copy()


def memory_state(sim):
    """Include both sensor and latent motion memories, beyond visible tip pose."""
    arrays = []
    response = sim.response
    while response is not None:
        for name in ("pressure", "deformation", "creep", "delayed_command"):
            if hasattr(response, name):
                arrays.append(np.asarray(getattr(response, name)).ravel())
        response = getattr(response, "_command_response", None)
    return np.concatenate(arrays)


def kick(sim, engine):
    displacement = np.array([.010, -.010, .005, .06, -.04, .03])
    speed = np.array([.05, -.03, .02, .1, -.1, .05])
    if engine == "mujoco":
        import mujoco
        sim.data.qpos[:] += displacement
        sim.data.qvel[:] += speed
        mujoco.mj_forward(sim.model, sim.data)
    else:
        sim.dofs.position.value = (np.asarray(sim.dofs.position.value) + displacement.reshape(2, 3)).tolist()
        sim.dofs.velocity.value = (np.asarray(sim.dofs.velocity.value) + speed.reshape(2, 3)).tolist()


def trace(sim, engine, commands):
    n = len(commands)
    result = {"time_s": np.empty(n), "command_psi": np.asarray(commands),
              "pose": np.empty((n, 6)), "velocity": np.empty((n, 6)),
              "pressure_psi": np.empty((n, 8))}
    for i, command in enumerate(commands):
        obs = sim.step(command)
        result["time_s"][i] = obs["time"]
        result["pose"][i] = obs["pose_delta"]
        result["velocity"][i] = velocity(sim, engine)
        result["pressure_psi"][i] = obs["regulator_pressures"]
    return result


def rms_vector(values):
    return float(np.sqrt(np.mean(np.sum(np.asarray(values) ** 2, axis=-1))))


def finite_trace(result):
    return all(np.isfinite(value).all() for value in result.values())


def save_json(destination, value):
    destination.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(destination, rows):
    import csv
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row if not isinstance(row[key], (dict, list, tuple))))
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def periodic_test(engine, case, output, warmup_s):
    sim = make_engine(engine)
    try:
        wave = case.waveform()
        n_warmup = max(12, math.ceil(warmup_s / case.period))
        n_cycles = n_warmup + TAIL_CYCLES
        signals = []
        memory = []
        for _ in range(n_cycles):
            signals.append(trace(sim, engine, wave))
            memory.append(memory_state(sim))
        result = {key: np.concatenate([part[key] for part in signals]) for key in signals[0]}
        poses = result["pose"].reshape(n_cycles, len(wave), 6)
        pressures = result["pressure_psi"].reshape(n_cycles, len(wave), 8)
        memory = np.asarray(memory)
        delta = poses[1:] - poses[:-1]
        tip_rms = np.sqrt(np.mean(np.sum(delta[:, :, :3] ** 2, axis=2), axis=1)) * 1000
        tip_max = np.linalg.norm(delta[:, :, :3], axis=2).max(axis=1) * 1000
        rotation_rms = np.sqrt(np.mean(np.sum(delta[:, :, 3:] ** 2, axis=2), axis=1)) * 180 / np.pi
        pressure_max = np.abs(pressures[1:] - pressures[:-1]).max(axis=(1, 2))
        memory_relative = np.linalg.norm(memory[1:] - memory[:-1], axis=1) / np.maximum(1., np.linalg.norm(memory[1:], axis=1))
        orbit_rms = rms_vector(poses[-1, :, :3] - poses[-1, :, :3].mean(axis=0)) * 1000
        relative = tip_rms / max(orbit_rms, 1e-12)
        checks = ((tip_rms <= LIMITS["cycle_tip_rms_mm"]) & (tip_max <= LIMITS["cycle_tip_max_mm"])
                  & (relative <= LIMITS["cycle_relative_rms"])
                  & (rotation_rms <= LIMITS["cycle_rotation_rms_deg"])
                  & (pressure_max <= LIMITS["cycle_pressure_max_psi"])
                  & (memory_relative <= LIMITS["cycle_memory_relative"]))
        stays_good = np.logical_and.accumulate(checks[::-1])[::-1]
        candidates = np.flatnonzero(stays_good[:-(TAIL_CYCLES - 2)])
        rows = [{"engine": engine, "case": case.name, "cycle": i + 2,
                 "end_s": (i + 2) * case.period, "tip_rms_mm": float(tip_rms[i]),
                 "tip_max_mm": float(tip_max[i]), "relative_rms": float(relative[i]),
                 "rotation_rms_deg": float(rotation_rms[i]), "pressure_max_psi": float(pressure_max[i]),
                 "memory_relative": float(memory_relative[i]), "within_limits": bool(checks[i])}
                for i in range(len(delta))]
        tail = slice(-(TAIL_CYCLES - 1), None)
        summary = {"engine": engine, "case": case.name, **asdict(case),
                   "cycles": n_cycles, "duration_s": n_cycles * case.period,
                   "orbit_rms_mm": orbit_rms,
                   "axis_peak_to_peak_mm": (np.ptp(poses[-1, :, :3], axis=0) * 1000).tolist(),
                   "last_cycles_tip_rms_mm": float(tip_rms[tail].max()),
                   "last_cycles_tip_max_mm": float(tip_max[tail].max()),
                   "last_cycles_relative_rms": float(relative[tail].max()),
                   "last_cycles_rotation_rms_deg": float(rotation_rms[tail].max()),
                   "last_cycles_pressure_max_psi": float(pressure_max[tail].max()),
                   "last_cycles_memory_relative": float(memory_relative[tail].max()),
                   "settled_by_s": float((candidates[0] + 2) * case.period) if len(candidates) else None,
                   "finite": finite_trace(result) and bool(np.isfinite(memory).all()),
                   "passed": bool(checks[tail].all() and orbit_rms >= LIMITS["minimum_orbit_rms_mm"] and finite_trace(result))}
        np.savez_compressed(output / f"{engine}_{case.name}.npz", **result, memory_at_cycle_end=memory)
        shutdown = None
        if case.profile in REPRESENTATIVES and case.frequency_hz == .1 and case.peak_psi == 10:
            shutdown_trace = trace(sim, engine, np.zeros((round(warmup_s * HZ), 8)))
            tail_pose = shutdown_trace["pose"][-20 * HZ:]
            tail_speed = np.linalg.norm(shutdown_trace["velocity"][-20 * HZ:, :3], axis=1) * 1000
            residual = float(np.linalg.norm(tail_pose[-1, :3]) * 1000)
            stationary = rms_vector(tail_pose[:, :3] - tail_pose[:, :3].mean(axis=0)) * 1000
            shutdown = {"engine": engine, "case": case.name, "duration_s": warmup_s,
                        "final_tip_from_rest_mm": residual, "tail_rms_mm": stationary,
                        "tail_max_speed_mm_s": float(tail_speed.max()),
                        "passed": bool(residual <= LIMITS["recovery_tip_mm"] and stationary <= LIMITS["equilibrium_tail_rms_mm"]
                                       and tail_speed.max() <= LIMITS["equilibrium_speed_mm_s"] and finite_trace(shutdown_trace))}
            shutdown_trace["time_s"] -= result["time_s"][-1]
            np.savez_compressed(output / f"shutdown_{engine}_{case.name}.npz", **shutdown_trace)
        return summary, rows, shutdown
    finally:
        sim.close()


def constant_test(engine, name, command, output, warmup_s):
    sim = make_engine(engine)
    try:
        kick(sim, engine)
        result = trace(sim, engine, np.tile(command, (round(warmup_s * HZ), 1)))
        tail = result["pose"][-20 * HZ:]
        tail_rms = rms_vector(tail[:, :3] - tail[:, :3].mean(axis=0)) * 1000
        speed = np.linalg.norm(result["velocity"][-20 * HZ:, :3], axis=1) * 1000
        rotation_speed = np.linalg.norm(result["velocity"][-20 * HZ:, 3:], axis=1) * 180 / np.pi
        summary = {"engine": engine, "case": name, "duration_s": warmup_s,
                   "tail_rms_mm": tail_rms, "tail_max_speed_mm_s": float(speed.max()),
                   "tail_max_rotation_speed_deg_s": float(rotation_speed.max()),
                   "final_pose": result["pose"][-1].tolist(),
                   "passed": bool(tail_rms <= LIMITS["equilibrium_tail_rms_mm"]
                                  and speed.max() <= LIMITS["equilibrium_speed_mm_s"]
                                  and rotation_speed.max() <= .01 and finite_trace(result))}
        np.savez_compressed(output / f"constant_{engine}_{name}.npz", **result)
        return summary
    finally:
        sim.close()


def recovery_test(engine, case, kind, output, warmup_s):
    nominal, disturbed = make_engine(engine), make_engine(engine)
    try:
        wave = case.waveform()
        n_warmup = max(12, math.ceil(warmup_s / case.period))
        for i in range(n_warmup * len(wave)):
            nominal.step(wave[i % len(wave)])
            disturbed.step(wave[i % len(wave)])
        pre_error = float(np.linalg.norm(nominal.observe()["pose_delta"] - disturbed.observe()["pose_delta"]))
        if kind == "mechanical":
            kick(disturbed, engine)
        duration = 120.
        n = round(duration * HZ)
        times = np.arange(n + 1) / HZ
        tip_error = np.empty(n + 1)
        rotation_error = np.empty(n + 1)
        pressure_error = np.empty(n + 1)
        command_trace = np.empty((n, 8))
        def record(i, first, second):
            difference = first["pose_delta"] - second["pose_delta"]
            tip_error[i] = np.linalg.norm(difference[:3]) * 1000
            rotation_error[i] = np.linalg.norm(difference[3:]) * 180 / np.pi
            pressure_error[i] = np.abs(first["regulator_pressures"] - second["regulator_pressures"]).max()
        record(0, nominal.observe(), disturbed.observe())
        for i in range(n):
            command = wave[i % len(wave)]
            changed = command.copy()
            if kind == "pressure_pulse" and i < HZ:
                # A one-second full-inflation command only on this pattern's active regulators.
                changed[list(case.channels)] = case.peak_psi
            command_trace[i] = changed
            record(i + 1, nominal.step(command), disturbed.step(changed))
        last_disturbance_s = 0. if kind == "mechanical" else 1.
        good = ((tip_error <= LIMITS["recovery_tip_mm"])
                & (rotation_error <= LIMITS["recovery_rotation_deg"])
                & (pressure_error <= LIMITS["recovery_pressure_psi"]))
        stays_good = np.logical_and.accumulate(good[::-1])[::-1]
        possible = np.flatnonzero(stays_good & (times >= last_disturbance_s) & (times <= duration - 20))
        recovered = float(times[possible[0]] - last_disturbance_s) if len(possible) else None
        result = {"time_s": times, "tip_error_mm": tip_error, "rotation_error_deg": rotation_error,
                  "pressure_error_psi": pressure_error, "disturbed_command_psi": command_trace}
        np.savez_compressed(output / f"recovery_{engine}_{case.name}_{kind}.npz", **result)
        return {"engine": engine, "case": case.name, "kind": kind,
                "recovery_after_disturbance_s": recovered,
                "peak_tip_error_mm": float(tip_error.max()),
                "final_tip_error_mm": float(tip_error[-1]),
                "final_rotation_error_deg": float(rotation_error[-1]),
                "final_pressure_error_psi": float(pressure_error[-1]),
                "initial_pair_error": pre_error, "duration_s": duration,
                "passed": bool(recovered is not None and finite_trace(result) and pre_error < 1e-12)}
    finally:
        nominal.close()
        disturbed.close()


def compare_engines(test_cases, output):
    rows = []
    for case in test_cases:
        with np.load(output / f"mujoco_{case.name}.npz") as m, np.load(output / f"sofa_{case.name}.npz") as s:
            # Baseline-relative modes avoid the different world-frame mount offsets.
            difference = m["pose"] - s["pose"]
            tip_rms = rms_vector(difference[:, :3]) * 1000
            tip_max = float(np.linalg.norm(difference[:, :3], axis=1).max() * 1000)
            rotation_rms = rms_vector(difference[:, 3:]) * 180 / np.pi
            pressure_max = float(np.abs(m["pressure_psi"] - s["pressure_psi"]).max())
            matching = bool(np.array_equal(m["command_psi"], s["command_psi"]))
            rows.append({"case": case.name, "tip_rms_mm": tip_rms, "tip_max_mm": tip_max,
                         "rotation_rms_deg": rotation_rms, "pressure_max_psi": pressure_max,
                         "commands_identical": matching,
                         "passed": bool(tip_rms <= LIMITS["engine_tip_rms_mm"] and tip_max <= LIMITS["engine_tip_max_mm"]
                                        and rotation_rms <= LIMITS["engine_rotation_rms_deg"] and pressure_max <= 1e-12 and matching)})
    return rows


def audit_phase_space(output, summary):
    """Check velocity recurrence as well as position and pneumatic memory."""
    by_name = {case.name: case for case in cases()}
    for metric in summary["periodic"]:
        case = by_name[metric["case"]]
        with np.load(output / f"{metric['engine']}_{case.name}.npz") as result:
            v = result["velocity"].reshape(-1, len(case.waveform()), 6)
        difference = v[1:] - v[:-1]
        translation = np.sqrt(np.mean(np.sum(difference[:, :, :3] ** 2, axis=2), axis=1)) * 1000
        rotation = np.sqrt(np.mean(np.sum(difference[:, :, 3:] ** 2, axis=2), axis=1)) * 180 / np.pi
        good = ((translation <= LIMITS["cycle_tip_velocity_rms_mm_s"])
                & (rotation <= LIMITS["cycle_rotation_velocity_rms_deg_s"]))
        tail = slice(-(TAIL_CYCLES - 1), None)
        metric["last_cycles_tip_velocity_rms_mm_s"] = float(translation[tail].max())
        metric["last_cycles_rotation_velocity_rms_deg_s"] = float(rotation[tail].max())
        metric["phase_space_passed"] = bool(good[tail].all())
        metric["passed"] = metric["passed"] and metric["phase_space_passed"]
        rows = [row for row in summary["cycle_metrics"] if row["engine"] == metric["engine"] and row["case"] == case.name]
        for i, row in enumerate(rows):
            row["tip_velocity_rms_mm_s"] = float(translation[i])
            row["rotation_velocity_rms_deg_s"] = float(rotation[i])
            row["within_limits"] = bool(row["within_limits"] and good[i])
        stays_good = np.logical_and.accumulate(np.array([row["within_limits"] for row in rows])[::-1])[::-1]
        candidates = np.flatnonzero(stays_good[:-(TAIL_CYCLES - 2)])
        metric["settled_by_s"] = float(rows[candidates[0]]["end_s"]) if len(candidates) else None
    summary["limits"].update({key: LIMITS[key] for key in ("cycle_tip_velocity_rms_mm_s", "cycle_rotation_velocity_rms_deg_s")})
    summary["provenance"]["analysis_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary["signal_units"] = {"pose": "baseline-relative translation (m), rotation-vector increment (rad)",
                               "velocity": "translation (m/s), rotation-vector rate (rad/s)",
                               "command_psi": "regulator setpoints in A1 A2 A3 A4 A5 B C D order",
                               "pressure_psi": "predicted sensor pressure in the same regulator order",
                               "memory_at_cycle_end": "sensor pressure, deformation, creep, delayed command (8 each); then the same latent-motion fields"}
    archive = output / "executed_runner.py"
    if archive.exists():
        summary["provenance"]["executed_runner_archive"] = archive.name
        summary["provenance"]["executed_runner_archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()


def plots(output, summary):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/soft-arm-limit-cycle-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.grid": True, "grid.alpha": .18})
    colors = {"mujoco": "#137c8b", "sofa": "#db7133"}
    selected = [case for case in cases() if case.profile in REPRESENTATIVES and case.frequency_hz == .1 and case.peak_psi == 10]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, case in zip(axes.flat, selected):
        for engine in summary["engines"]:
            with np.load(output / f"{engine}_{case.name}.npz") as result:
                points = result["pose"][-len(case.waveform()):, :3] * 1000
                points = np.vstack([points, points[0]])
            ax.plot(points[:, 0], points[:, 1], color=colors[engine], label=engine.upper(),
                    linestyle="-" if engine == "mujoco" else "--", linewidth=2)
            ax.plot(points[0, 0], points[0, 1], "o", color=colors[engine], markersize=4)
        ax.set(title=case.profile.replace("_", " "), xlabel="Tip X displacement (mm)", ylabel="Tip Y displacement (mm)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend()
    fig.suptitle("Settled pressure-driven orbits · 0.1 Hz · 0–10 psi", fontsize=16, weight="bold")
    fig.savefig(output / "orbits.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for ax, case in zip(axes.flat, selected):
        with np.load(output / f"{summary['engines'][0]}_{case.name}.npz") as result:
            axis = int(np.argmax(np.ptp(result["pose"][-len(case.waveform()):, :3], axis=0)))
        for engine in summary["engines"]:
            with np.load(output / f"{engine}_{case.name}.npz") as result:
                position = result["pose"][-len(case.waveform()):, axis] * 1000
                speed = result["velocity"][-len(case.waveform()):, axis] * 1000
            position, speed = np.r_[position, position[0]], np.r_[speed, speed[0]]
            ax.plot(position, speed, color=colors[engine], label=engine.upper(), linewidth=2,
                    linestyle="-" if engine == "mujoco" else "--")
            ax.plot(position[-1], speed[-1], "o", color=colors[engine], markersize=5)
        coordinate = "XYZ"[axis]
        ax.set(title=case.profile.replace("_", " "), xlabel=f"Tip {coordinate} displacement (mm)",
               ylabel=f"Tip {coordinate} velocity (mm/s)")
        ax.legend()
    fig.suptitle("Phase portraits · repeated state at the same drive phase", fontsize=16, weight="bold")
    fig.savefig(output / "phase_space.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for engine in summary["engines"]:
        for case in selected:
            name = case.name
            rows = [row for row in summary["cycle_metrics"] if row["engine"] == engine and row["case"] == name]
            axes[0].semilogy([row["end_s"] for row in rows], [max(row["tip_rms_mm"], 1e-10) for row in rows],
                             label=f"{engine}: {case.profile}", alpha=.85,
                             linestyle="-" if engine == "mujoco" else "--")
        rows = [row for row in summary["periodic"] if row["engine"] == engine]
        axes[1].scatter(np.arange(len(rows)), [max(row["last_cycles_tip_rms_mm"], 1e-10) for row in rows],
                        color=colors[engine], label=engine.upper(), s=18, alpha=.8)
    axes[0].axhline(LIMITS["cycle_tip_rms_mm"], color="#a0313d", linestyle=":", label="0.1 mm limit")
    axes[0].set(xlabel="Simulated time (s)", ylabel="Consecutive-cycle tip RMS difference (mm)", title="Decay of initial transients")
    axes[0].legend(fontsize=7)
    axes[1].set(yscale="log", xlabel="Periodic test case", ylabel="Worst final-cycle tip RMS difference (mm)", title="All 52 pressure patterns / settings")
    axes[1].axhline(LIMITS["cycle_tip_rms_mm"], color="#a0313d", linestyle=":")
    axes[1].text(.03, .09, "Values below 10⁻¹⁰ mm shown at the display floor",
                 transform=axes[1].transAxes, fontsize=8)
    axes[1].legend()
    fig.savefig(output / "convergence.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for engine in summary["engines"]:
        for kind, ax in zip(("mechanical", "pressure_pulse"), axes):
            case = next(case for case in selected if case.profile == "circular_columns")
            with np.load(output / f"recovery_{engine}_{case.name}_{kind}.npz") as result:
                ax.semilogy(result["time_s"], np.maximum(result["tip_error_mm"], 1e-12), label=engine.upper(),
                            color=colors[engine], linestyle="-" if engine == "mujoco" else "--", linewidth=2)
            ax.axhline(LIMITS["recovery_tip_mm"], color="#a0313d", linestyle=":")
            ax.set(xlabel="Time after disturbance starts (s)", ylabel="Tip difference from undisturbed orbit (mm)",
                   title="15 mm position + velocity / rotation kick" if kind == "mechanical" else "One-second inflation command pulse")
            ax.set_xlim(0., 1. if kind == "mechanical" else 60.)
            ax.set_ylim(1e-6, 50.)
            ax.legend()
    fig.suptitle("Return to the same driven orbit", fontsize=16, weight="bold")
    fig.savefig(output / "recovery.png", dpi=160)
    plt.close(fig)


def report(output, summary):
    groups = (("Periodic orbits", "periodic"), ("Disturbance recovery", "recovery"),
              ("Constant-input equilibria", "constant"), ("Shutdown to rest", "shutdown"),
              ("Native engine agreement", "engine_comparison"))
    counts = [(label, sum(row["passed"] for row in summary[key]), len(summary[key])) for label, key in groups]
    periodic = summary["periodic"]
    comparison = summary["engine_comparison"]
    maximum_cycle = max(row["last_cycles_tip_rms_mm"] for row in periodic)
    mechanical = [row["recovery_after_disturbance_s"] for row in summary["recovery"] if row["kind"] == "mechanical"]
    pneumatic = [row["recovery_after_disturbance_s"] for row in summary["recovery"] if row["kind"] == "pressure_pulse"]
    def maximum(values):
        finite = [value for value in values if value is not None]
        return f"{max(finite):.3g}" if finite else "not recovered"
    rows = "".join(f"<tr><td>{label}</td><td>{passed} / {total}</td></tr>" for label, passed, total in counts if total)
    failed = [{"group": key, **row} for _, key in groups for row in summary[key] if not row["passed"]]
    summary["result_counts"] = {key: {"passed": sum(row["passed"] for row in summary[key]), "total": len(summary[key])} for _, key in groups}
    summary["all_passed"] = not failed
    summary["failed_cases"] = failed
    comparison_text = (f"Worst MuJoCo–SOFA RMS tip difference: <strong>{max(row['tip_rms_mm'] for row in comparison):.5g} mm</strong>; "
                       f"maximum instantaneous difference: <strong>{max(row['tip_max_mm'] for row in comparison):.5g} mm</strong>."
                       if comparison else "One engine selected; no cross-engine comparison.")
    table_rows = "".join(f"<tr><td>{html.escape(row['engine'])}</td><td>{html.escape(row['case'])}</td>"
                         f"<td>{row['orbit_rms_mm']:.3f}</td><td>{row['last_cycles_tip_rms_mm']:.3g}</td>"
                         f"<td>{row['settled_by_s'] if row['settled_by_s'] is not None else '—'}</td>"
                         f"<td>{'PASS' if row['passed'] else 'FAIL'}</td></tr>" for row in periodic)
    verification_note = ("<p>The local run also records <a href=\"verification.json\">the existing model checks</a>. "
                         "SOFA printed first-iteration CG denominator-threshold warnings during this run. Solver settings were kept unchanged; "
                         "the convergence and native-engine comparison results above quantify the observed numerical behavior.</p>"
                         if (output / "verification.json").exists() else "")
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Soft arm limit cycle tests</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;max-width:1120px;margin:40px auto;padding:0 24px;color:#183240;background:#fafcfc}}h1,h2{{line-height:1.2}}h2{{margin-top:38px}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #dce4e7;text-align:left;padding:8px}}img{{width:100%;height:auto}}.card{{background:white;border:1px solid #dce4e7;border-radius:12px;padding:22px;margin:20px 0}}code{{font-size:12px;overflow-wrap:anywhere}}a{{color:#087486}}</style></head><body>
<h1>Soft arm limit cycle tests</h1><p>Active-eight calibrated robot · Native MuJoCo and SOFA · Run date: 23 November 2026</p>
<div class="card"><strong>{'All checks passed' if not failed else 'Some checks failed'}.</strong>
<p>The tested periodic pressure inputs approach repeatable, attracting <strong>forced periodic orbits</strong>.
Constant inputs approach stationary equilibria, and the robot returns to rest after cycling stops.
These tests do not establish an autonomous, self-sustained limit cycle.</p>
<table><tr><th>Check</th><th>Passed / total</th></tr>{rows}</table></div>
<p>Worst final consecutive-cycle RMS tip difference: <strong>{maximum_cycle:.5g} mm</strong>.
Mechanical disturbances recovered within <strong>{maximum(mechanical)} s</strong>; pressure pulses recovered within <strong>{maximum(pneumatic)} s</strong> of pulse end.
{comparison_text}</p>
<h2>Settled paths</h2><p>Baseline-relative tip displacements; each engine advances its own native mechanics.
“Circular columns” describes quadrature pressure commands; it does not prescribe a geometrically circular tip path.</p><img src="orbits.png" alt="Final periodic orbits in MuJoCo and SOFA">
<h2>Phase portraits</h2><p>Position and velocity repeat together. Dots mark the same pressure-drive phase on the settled orbit.
The velocity recurrence checks use ≤0.01 mm/s translation RMS and ≤0.01°/s rotation-vector RMS.</p>
<img src="phase_space.png" alt="Tip position versus velocity in both native engines">
<h2>Convergence</h2><p>Differences below 10⁻¹⁰ mm are shown at the logarithmic display floor.
This shows numerical repeatability, not physical robot accuracy.</p>
<img src="convergence.png" alt="Cycle convergence and all-case closure differences">
<h2>Disturbance recovery</h2><img src="recovery.png" alt="Mechanical and pressure disturbance recovery">
<h2>Protocol and criteria</h2><p>52 settings per engine: individual A1–A5/B/C/D at 0.1 Hz; uniform A,
B/C quadrature, four-column quadrature and a traveling A-pouch wave at 0.05, 0.1, 0.2 and 0.25 Hz;
and A1+A2+C / A5+B+D phased combinations at 0.1 Hz. Peaks are 5 and 10 psi with a zero minimum.
Each waveform is precomputed and tiled exactly at 20 Hz. Native integration uses 5 ms steps.
Each case receives at least 12 warmup cycles and eight times the longest calibrated memory constant
({summary['warmup_s']:.0f} s), followed by five evaluated cycles.</p>
<p>All four comparisons between the last five cycles must meet: tip RMS ≤0.1 mm, tip maximum ≤0.5 mm,
RMS / orbit RMS ≤1%, rotation-vector RMS ≤0.1°, pressure maximum ≤0.01 psi,
and relative full-memory change ≤0.001. Orbit RMS must exceed 0.1 mm.
Velocity recurrence must also meet the phase-space limits above.
Full-memory closure includes pressure, deformation, creep and delayed commands in both sensor and latent motion responses.</p>
<p>Four representative 0.1 Hz / 10 psi patterns receive a 15 mm position displacement plus velocity and rotation kick,
or a one-second full-inflation pulse on active channels. Each disturbed run is compared against a separately advanced,
initially identical undisturbed run for 120 s. Recovery means tip error ≤0.1 mm, rotation-vector error ≤0.1° and
sensor pressure error ≤0.01 psi for every remaining sample, with at least 20 s of confirmation.</p>
<p>Five constant-input cases (zero, A=5, B=5, B+C=5 and all=5 psi) start with the same mechanical kick.
The last 20 s must have tip RMS about the mean ≤0.01 mm, tip speed ≤0.01 mm/s and rotation-vector speed ≤0.01°/s.
Shutdown tests use four settled paths and require final tip position within 0.1 mm of rest plus the same tip stationarity limits.</p>
<h2>Scope</h2><p>This is a numerical stability and consistency test of the current calibrated, six-mode tip-pose models,
using the default registered mounting context. The engines share the identified pressure-response law and calibration,
so close agreement is an implementation check, not independent physical validation. The exploratory tetrahedral SOFA FEM,
the historical sealed-A PRC plant, closed-loop controllers, hardware, continuum strain and contact are outside this test.
The periodic waveforms are new simulation excitations; the available robot recordings were calibration data.
Finite perturbations demonstrate recovery for the tested cases; no global stability or Floquet-multiplier claim is made.</p>
<h2>All periodic cases</h2><table><tr><th>Engine</th><th>Case</th><th>Orbit RMS (mm)</th><th>Final cycle RMS (mm)</th><th>Settled by (s)</th><th>Result</th></tr>{table_rows}</table>
<h2>Data and reproduction</h2><p><a href="metrics.json">Full metrics and provenance</a> · <a href="periodic_metrics.csv">Periodic metrics</a> ·
<a href="cycle_metrics.csv">Every cycle</a> · <a href="recovery_metrics.csv">Recovery metrics</a> ·
<a href="constant_metrics.csv">Constant-input metrics</a> · <a href="shutdown_metrics.csv">Shutdown metrics</a> ·
<a href="engine_comparison.csv">Engine comparison</a> · <a href="reproduce.sh">Reproduce</a>.</p>
{verification_note}
<p>Compressed NPZ files contain full-rate 20 Hz command, pose, velocity and pressure traces; each periodic file also
contains memory snapshots at cycle boundaries. Pose uses metres and rotation-vector radians; velocity uses metres/second
and radians/second. Recovery files contain explicitly labelled millimetre, degree and psi errors.</p>
<p>Calibration SHA-256: <code>{summary['provenance']['calibration_sha256']}</code></p></body></html>"""
    (output / "report.html").write_text(document)
    for _, key in groups:
        filename = "engine_comparison.csv" if key == "engine_comparison" else f"{key}_metrics.csv"
        write_csv(output / filename, summary[key])
    write_csv(output / "cycle_metrics.csv", summary["cycle_metrics"])
    save_json(output / "metrics.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("mujoco", "sofa", "both"), default="both")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "limit_cycles")
    parser.add_argument("--analyze-only", action="store_true", help="Rebuild figures/report from completed metrics")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        summary = json.loads((output / "metrics.json").read_text())
        audit_phase_space(output, summary)
        plots(output, summary)
        report(output, summary)
        return 0 if summary["all_passed"] else 1
    if (output / "metrics.json").exists():
        parser.error("Output already contains results; choose a fresh directory or --analyze-only")
    engines = ["mujoco", "sofa"] if args.engine == "both" else [args.engine]
    calibration = ResponseCalibration.load()
    def longest_memory(c):
        values = [c.creep_tau, c.initial_tau, *c.tau_fill, *c.tau_vent, *c.shape_rise, *c.shape_fall]
        return max(max(values), longest_memory(c.command_response) if c.schema == 3 else 0.)
    warmup_s = math.ceil(8 * longest_memory(calibration))
    source_files = [Path(__file__).resolve(), ROOT / "mujoco/soft_robotic_arm/robot_simulator.py",
                    ROOT / "mujoco/soft_robotic_arm/robot_response.py", ROOT / "soft-arm-sofa/calibrated_arm.py"]
    import mujoco
    summary = {"schema_version": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
               "engines": engines, "control_hz": HZ, "integration_dt_s": calibration.dt,
               "warmup_s": warmup_s, "limits": LIMITS,
               "provenance": {"python": platform.python_version(), "platform": platform.platform(),
                              "mujoco_version": mujoco.__version__, "sofa_distribution": "26.06.00 (local bundled distribution)",
                              "calibration_sha256": hashlib.sha256((ROOT / "mujoco/soft_robotic_arm/data/robot_response.json").read_bytes()).hexdigest(),
                              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}},
               "periodic": [], "cycle_metrics": [], "constant": [], "shutdown": [], "recovery": [], "engine_comparison": []}
    started = time.perf_counter()
    test_cases = cases()
    progress = output / "progress.json"
    def checkpoint():
        save_json(progress, {"elapsed_wall_s": time.perf_counter() - started,
                            "completed": {key: len(summary[key]) for key in ("periodic", "constant", "shutdown", "recovery")},
                            "failed": [row for key in ("periodic", "constant", "shutdown", "recovery") for row in summary[key] if not row["passed"]]})
    for engine in engines:
        for index, case in enumerate(test_cases):
            metric, cycle_rows, shutdown = periodic_test(engine, case, output, warmup_s)
            summary["periodic"].append(metric)
            summary["cycle_metrics"].extend(cycle_rows)
            if shutdown is not None:
                summary["shutdown"].append(shutdown)
            checkpoint()
            print(f"{engine} periodic {index + 1}/{len(test_cases)} {case.name}: {'PASS' if metric['passed'] else 'FAIL'} "
                  f"closure={metric['last_cycles_tip_rms_mm']:.3g} mm", flush=True)
        constants = {"zero": np.zeros(8), "A_5psi": np.r_[np.full(5, 5.), np.zeros(3)],
                     "B_5psi": np.array([0., 0., 0., 0., 0., 5., 0., 0.]),
                     "BC_5psi": np.array([0., 0., 0., 0., 0., 5., 5., 0.]), "all_5psi": np.full(8, 5.)}
        for name, command in constants.items():
            metric = constant_test(engine, name, command, output, warmup_s)
            summary["constant"].append(metric)
            checkpoint()
            print(f"{engine} constant {name}: {'PASS' if metric['passed'] else 'FAIL'}", flush=True)
        for case in test_cases:
            if case.profile in REPRESENTATIVES and case.frequency_hz == .1 and case.peak_psi == 10:
                for kind in ("mechanical", "pressure_pulse"):
                    metric = recovery_test(engine, case, kind, output, warmup_s)
                    summary["recovery"].append(metric)
                    checkpoint()
                    print(f"{engine} recovery {case.name} {kind}: {'PASS' if metric['passed'] else 'FAIL'} "
                          f"recovered={metric['recovery_after_disturbance_s']} s", flush=True)
    if len(engines) == 2:
        summary["engine_comparison"] = compare_engines(test_cases, output)
    audit_phase_space(output, summary)
    summary["elapsed_wall_s"] = time.perf_counter() - started
    summary["completed_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(output / "metrics.json", summary)
    import shlex
    reproduce = ("#!/bin/zsh\nset -eu\n" + f"cd {shlex.quote(str(ROOT))}\n"
                 + f"export SOFA_ROOT={shlex.quote(str(ROOT / 'soft-arm-sofa/SOFA'))}\n"
                 + f"export PYTHONPATH=\"$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages:{ROOT / 'mujoco'}:{ROOT / 'soft-arm-sofa'}\"\n"
                 + "export DYLD_FRAMEWORK_PATH=/Library/Frameworks\n"
                 + f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} --engine {args.engine} --output \"${{1:?Pass a fresh output directory}}\"\n")
    (output / "reproduce.sh").write_text(reproduce)
    plots(output, summary)
    report(output, summary)
    print(json.dumps({"all_passed": summary["all_passed"], "counts": summary["result_counts"],
                      "elapsed_wall_s": summary["elapsed_wall_s"], "report": str(output / "report.html")}, indent=2), flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
