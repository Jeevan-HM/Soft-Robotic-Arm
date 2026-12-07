"""Replay the 2026-12-04 robot limit-cycle drives in the calibrated MuJoCo or SOFA model.

For every analysed robot run, the logged regulator setpoints (command mode) or
the logged raw sensor pressures (measured mode) are resampled onto a 20 Hz grid
and fed to RobotArmSim.  The tip displacement (mm, sim frame, minus the median
over the baseline phase) is saved next to the matching robot tip for comparison.

MuJoCo:  mujoco/.venv/bin/python mujoco/scripts/sim_limit_cycle_replay.py --engine mujoco
SOFA:    PYTHONPATH as in soft-arm-sofa/run_calibrated.sh, then python3.12 ... --engine sofa
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mujoco"))
sys.path.insert(0, str(ROOT / "mujoco" / "scripts"))
sys.path.insert(0, str(ROOT / "soft-arm-sofa"))
import analyze_limit_cycle as A  # noqa: E402

DATA = ROOT / "mujoco" / "data" / "limit_cycle_runs"
ANALYSIS = ROOT / "mujoco" / "output" / "limit_cycle_analysis_2026-12-04" / "analyze_all.py"
HZ = 20
PHASES = ("baseline", "drive", "perturb", "ramp_down", "rest")


def stems():
    return re.findall(r'"((?:line|circle|figure|s1_wave|all_in)[^"]*_20261204_\d{6})"', ANALYSIS.read_text())[:30]


def make_engine(name, calibration=None):
    if name == "mujoco":
        from soft_robotic_arm.robot_simulator import RobotArmSim
    else:
        from calibrated_arm import RobotArmSim
    return RobotArmSim(calibration_path=calibration, control_hz=HZ, visuals=False)


def resample(stem):
    t, des, meas, body, ph, _ = A.load(DATA / f"{stem}.csv")
    grid = np.arange(t[0], t[-1], 1 / HZ)
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    command = des[idx]                                   # zero-order hold, like the Pi
    measured = np.empty_like(command)
    for j in range(8):
        ok = np.isfinite(meas[:, j])
        measured[:, j] = np.interp(grid, t[ok], meas[ok, j])
    phase = np.array([PHASES.index(p) for p in ph[idx]])
    robot = np.full((len(grid), 3), np.nan)
    tip = A.tip_mm(body, ph == "baseline")
    ok = np.isfinite(tip).all(1)
    for j in range(3):
        robot[:, j] = np.interp(grid, t[ok], tip[ok, j])
    return grid - grid[0], command, measured, phase, robot


def run(sim, inputs, mode, baseline_pressure):
    sim.reset(measured_pressures=baseline_pressure)
    step = sim.step if mode == "command" else sim.step_measured
    tip = np.empty((len(inputs), 3))
    pressure = np.empty((len(inputs), 8))
    for i, u in enumerate(inputs):
        obs = step(u)
        tip[i] = obs["tip_relative"]
        pressure[i] = obs["regulator_pressures"]
    return tip * 1000.0, pressure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("mujoco", "sofa"), required=True)
    ap.add_argument("--out", default=str(ROOT / "mujoco" / "output" / "sim_limit_cycle_2026-12-06" / "traces"))
    ap.add_argument("--only", default="")
    ap.add_argument("--calibration", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = make_engine(args.engine, args.calibration)
    for stem in stems():
        if args.only and args.only not in stem:
            continue
        t, command, measured, phase, robot = resample(stem)
        base = phase == 0
        p0 = np.median(measured[base], axis=0)
        result = {}
        for mode, inputs in (("command", command), ("measured", measured)):
            t0 = time.time()
            tip, pressure = run(sim, inputs, mode, p0)
            result[f"{mode}_tip"] = tip - np.median(tip[base], axis=0)
            result[f"{mode}_pressure"] = pressure
            print(f"{args.engine} {mode:8s} {stem}: {len(t)} steps in {time.time() - t0:.1f} s", flush=True)
        np.savez_compressed(out / f"{args.engine}__{stem}.npz", t=t, command=command, measured=measured,
                            phase=phase, robot=robot, **result)
    sim.close()


if __name__ == "__main__":
    main()
