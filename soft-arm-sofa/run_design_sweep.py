"""Vary the SOFA FEM arm design and measure how its driven limit cycle changes.

Offline only. Uses the exploratory FEM (soft_arm_sim.SoftArmSim). That model is
NOT fitted to the robot: compare variants with the baseline, and do not read
the millimetre values as predictions of the hardware.

    python run_design_sweep.py --plan
    python run_design_sweep.py --output DIR --variants baseline      # time it
    python run_design_sweep.py --output DIR                          # all
    python run_design_sweep.py --output DIR --summarize-only

Each variant runs in its own process, so one diverging design does not stop
the sweep. Finished variants are skipped when the command is repeated.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
CONTROL_HZ = 20
# FEM columns 0..3 are at 0, 90, 180, 270 degrees. Column 0 is the passive
# (optionally sealed) one; columns 1 and 2 are adjacent and driven in quadrature.
DRIVE = {1: 0.0, 2: np.pi / 2}

# name: (design axis, ArmConfig overrides, scenario overrides)
VARIANTS = {
    "baseline": ("baseline", {}, {}),
    "stiffness_half": ("stiffness", {"young_modulus": 1.5e6}, {}),
    "stiffness_double": ("stiffness", {"young_modulus": 6.0e6}, {}),
    "length_short": ("length", {"arm_length": 0.237}, {}),
    "length_long": ("length", {"arm_length": 0.355}, {}),
    "arm_mass_light": ("arm mass", {"arm_mass": 0.25}, {}),
    "arm_mass_heavy": ("arm mass", {"arm_mass": 0.50}, {}),
    "tip_mass_none": ("tip mass", {"tip_mass": 1e-4}, {}),
    "tip_mass_double": ("tip mass", {"tip_mass": 0.16}, {}),
    "damping_low": ("damping", {"ode_solver_rayleigh_stiffness": 0.05, "ode_solver_rayleigh_mass": 0.05}, {}),
    "damping_high": ("damping", {"ode_solver_rayleigh_stiffness": 0.2, "ode_solver_rayleigh_mass": 0.2}, {}),
    "actuators_base_levels": ("actuator placement", {}, {"levels": [0, 1]}),
    "actuators_tip_levels": ("actuator placement", {}, {"levels": [3, 4]}),
    "sealed_column_1psi": ("passive column", {}, {"seal_psi": 1.0}),
    "sealed_column_2psi": ("passive column", {}, {"seal_psi": 2.0}),
    "sealed_column_3psi": ("passive column", {}, {"seal_psi": 3.0}),
    # Numerical checks, not designs: the conclusions should not depend on them.
    "check_half_timestep": ("numerics", {}, {"dt_factor": 0.5}),
}


def command_at(t, frequency, peak, levels):
    command = np.zeros((4, 5))
    for column, phase in DRIVE.items():
        command[column, levels] = peak * (1 - np.cos(2 * np.pi * frequency * t + phase)) / 2
    return command


def loop_metrics(tip_m, per_cycle, frequency):
    """Metrics of the last cycle, with repeatability against the one before."""
    last, previous = tip_m[-per_cycle:] * 1000, tip_m[-2 * per_cycle:-per_cycle] * 1000
    centred = last - last.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ vt.T
    spectrum = np.linalg.norm(np.abs(np.fft.rfft(centred, axis=0)) * 2 / per_cycle, axis=1)
    x, y = projected[:, 0], projected[:, 1]
    return {
        "size_major_mm": float(np.ptp(x)), "size_minor_mm": float(np.ptp(y)),
        "axis_ratio": float(s[1] / s[0]) if s[0] > 0 else 0.0,
        "enclosed_area_mm2": float(abs(0.5 * np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))),
        "out_of_plane_rms_mm": float(np.sqrt(np.mean(projected[:, 2] ** 2))),
        "harmonic1_mm": float(spectrum[1]), "harmonic2_mm": float(spectrum[2]),
        "harmonic3_mm": float(spectrum[3]),
        "harmonic2_over_1": float(spectrum[2] / spectrum[1]) if spectrum[1] > 0 else 0.0,
        "cycle_repeat_rms_mm": float(np.sqrt(np.mean(np.sum((last - previous) ** 2, axis=1)))),
    }


def run_variant(name, args):
    sys.path.insert(0, str(HERE))
    from arm_config import ArmConfig
    from soft_arm_sim import SoftArmSim

    axis, overrides, scenario = VARIANTS[name]
    dt = args.dt * scenario.get("dt_factor", 1.0)
    cfg = ArmConfig(timestep=dt, **overrides)
    levels = scenario.get("levels", [0, 1, 2, 3, 4])
    sim = SoftArmSim(cfg, control_hz=CONTROL_HZ)
    sim.reset()
    zero = np.zeros((4, 5))
    started = time.time()
    if "seal_psi" in scenario:
        sim.charge_and_seal(scenario["seal_psi"], columns=(0,), settle_s=args.settle)
    else:
        for _ in range(int(round(args.settle * CONTROL_HZ))):
            sim.step(zero)
    per_step = (time.time() - started) / (args.settle * CONTROL_HZ)
    per_cycle = int(round(CONTROL_HZ / args.frequency))
    steps = per_cycle * args.cycles
    print(f"{name}: settled; about {per_step * steps / 60:.1f} min left", flush=True)
    rest = sim.observe()
    tip, volume_ratio = np.empty((steps, 3)), 1.0
    for k in range(steps):
        obs = sim.step(command_at(k / CONTROL_HZ, args.frequency, args.peak, levels))
        tip[k] = obs["tip_pos"]
        volume_ratio = max(volume_ratio, float((obs["pouch_volumes"] / rest["pouch_volumes"]).max()))
    metrics = loop_metrics(tip, per_cycle, args.frequency)
    metrics.update(name=name, design_axis=axis, status="ok", max_pouch_volume_ratio=volume_ratio,
                   rest_tip_mm=(rest["tip_pos"] * 1000).tolist(), wall_minutes=(time.time() - started) / 60,
                   timestep_s=dt, frequency_hz=args.frequency, peak_psi=args.peak, cycles=args.cycles,
                   config_overrides=overrides, scenario=scenario)
    np.savez_compressed(args.output / f"{name}.npz", tip_m=tip, per_cycle=per_cycle)
    (args.output / f"{name}.json").write_text(json.dumps(metrics, indent=2) + "\n")


def summarize(args):
    rows = [json.loads(path.read_text()) for name in VARIANTS
            if (path := args.output / f"{name}.json").exists()]
    if not rows:
        print("no results yet")
        return
    base = next((r for r in rows if r["name"] == "baseline" and r["status"] == "ok"), None)
    for row in rows:
        if base and row["status"] == "ok":
            for key in ("size_major_mm", "size_minor_mm", "enclosed_area_mm2", "harmonic1_mm"):
                if base[key] > 0:
                    row[key.rsplit("_", 1)[0] + "_vs_baseline"] = row[key] / base[key]
    keys = list(dict.fromkeys(k for r in rows for k, v in r.items() if not isinstance(v, (dict, list))))
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    good = [r for r in rows if r["status"] == "ok"]
    if good:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        columns = 4
        lines = int(np.ceil(len(good) / columns))
        figure, axes = plt.subplots(lines, columns, figsize=(4 * columns, 3.6 * lines), squeeze=False)
        # one shared projection (the baseline's loop plane) so shapes compare fairly
        reference = np.load(args.output / f"{(base or good[0])['name']}.npz")
        n = int(reference["per_cycle"])
        points = reference["tip_m"][-n:] * 1000
        basis = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2]
        limit = 0.55 * max(r["size_major_mm"] for r in good)
        for ax, row in zip(axes.flat, good):
            data = np.load(args.output / f"{row['name']}.npz")
            loop = data["tip_m"][-int(data["per_cycle"]):] * 1000
            loop = (loop - loop.mean(axis=0)) @ basis.T
            ax.plot(*np.vstack([loop, loop[:1]])[:, :2].T)
            ax.set(title=row["name"], xlim=(-limit, limit), ylim=(-limit, limit),
                   xlabel="mm", aspect="equal")
        for ax in axes.flat[len(good):]:
            ax.axis("off")
        figure.suptitle("Exploratory SOFA FEM (unfitted): last driven cycle, baseline loop plane")
        figure.tight_layout()
        figure.savefig(args.output / "orbits_by_design.png", dpi=140)
    print(f"{'variant':24s} {'status':7s} {'major':>7s} {'minor':>7s} {'h2/h1':>6s} {'repeat':>7s}")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['name']:24s} FAILED")
            continue
        print(f"{r['name']:24s} ok      {r['size_major_mm']:7.2f} {r['size_minor_mm']:7.2f} "
              f"{r['harmonic2_over_1']:6.2f} {r['cycle_repeat_rms_mm']:7.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--frequency", type=float, default=0.2, help="drive frequency, Hz")
    parser.add_argument("--peak", type=float, default=5.0, help="peak command, psi")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--settle", type=float, default=5.0, help="seconds at zero command first")
    parser.add_argument("--dt", type=float, default=0.005, help="FEM timestep, s")
    parser.add_argument("--plan", action="store_true", help="list variants; SOFA not needed")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.plan:
        for name, (axis, overrides, scenario) in VARIANTS.items():
            print(f"{name:24s} {axis:20s} {overrides or ''} {scenario or ''}")
        return
    if args.output is None:
        parser.error("--output is required")
    if args.cycles < 2 or not np.isclose(CONTROL_HZ / args.frequency, round(CONTROL_HZ / args.frequency)):
        parser.error("need at least 2 cycles and a whole number of 20 Hz samples per cycle")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.one:
        run_variant(args.one, args)
        return
    if not args.summarize_only:
        for name in args.variants:
            result = args.output / f"{name}.json"
            if result.exists() and json.loads(result.read_text())["status"] == "ok":
                print(f"{name}: already done")
                continue
            command = [sys.executable, str(Path(__file__).resolve()), "--one", name, "--output", str(args.output)]
            for option in ("frequency", "peak", "cycles", "settle", "dt"):
                command += [f"--{option}", str(getattr(args, option))]
            if subprocess.run(command).returncode != 0:
                result.write_text(json.dumps({"name": name, "design_axis": VARIANTS[name][0],
                                              "status": "failed"}) + "\n")
    summarize(args)


if __name__ == "__main__":
    main()
