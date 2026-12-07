"""Generate pressure trajectories the calibrated model has never seen, and predict them.

The December refit was trained on 0.1 Hz sines (1.5 to 5/7/9 psi; some with one 2 s pulse) only. These files test
everything else: steps and holds, sharp edges, asymmetric ramps, other frequencies,
incommensurate (non-periodic) mixes, smooth random signals, and single S1 pouches.

Each file is a setpoint CSV for `robot_limit_cycle.py --trajectory FILE` (header
t_s,reg1..reg8; regulator order S1 pouch 1-5, S2, S3, S4). Every file starts at 0 psi,
ramps the driven channels to their first value over 5 s and stays within 0..7 psi. At the end
the driver ramps to zero and records 10 s of rest.

Usage (from mujoco/):
    .venv/bin/python scripts/make_unseen_trajectories.py            # write CSVs + sim predictions
    .venv/bin/python scripts/make_unseen_trajectories.py --no-sim   # CSVs only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HZ = 20.0
LEAD_S, BASE_PSI, MAX_PSI = 5.0, 1.5, 7.0
S1, S2, S3, S4 = [0, 1, 2, 3, 4], [5], [6], [7]
DEFAULT_CAL = ROOT / "output" / "robot_calibration_2026-12-06" / "robot_response_dec.json"


def grid(duration):
    return np.arange(0, duration + 1e-9, 1 / HZ)


def smooth_random(n, cutoff_hz, rng):
    """Zero-mean, unit-peak band-limited noise (brick-wall in the frequency domain)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    spec[np.fft.rfftfreq(n, 1 / HZ) > cutoff_hz] = 0
    x = np.fft.irfft(spec, n)
    return x / np.max(np.abs(x))


def to_range(x, lo, hi):
    """Map a signal in [-1, 1] onto [lo, hi] psi."""
    return lo + (hi - lo) * (x + 1) / 2


def build():
    """name -> (description, {channel_group: signal after the lead-in})."""
    rng = np.random.default_rng(20261207)
    out = {}

    t = grid(105)
    levels = [1.5, 3, 5, 7, 5, 3, 1.5]
    out["staircase_S3"] = ("S3 steps 1.5-3-5-7-5-3-1.5 psi, 15 s holds: step response, settling, creep, hysteresis",
                           {"S3": np.array(levels)[np.minimum((t // 15).astype(int), len(levels) - 1)]})

    t = grid(100)
    out["square_S2"] = ("S2 square wave 1.5 <-> 6 psi, 20 s period: sharp fill and vent edges",
                        {"S2": np.where((t % 20) < 10, 6.0, 1.5)})

    t = grid(120)
    ph = t % 10
    up = 1.5 + 4.5 * np.where(ph < 9, ph / 9, (10 - ph) / 1)          # slow fill, fast vent
    dn = 1.5 + 4.5 * np.where(ph < 1, ph / 1, (10 - ph) / 9)           # fast fill, slow vent
    out["sawtooth_S4"] = ("S4 sawtooth 1.5-6 psi, 10 s: 6 cycles slow-fill/fast-vent, then 6 fast-fill/slow-vent",
                          {"S4": np.where(t < 60, up, dn)})

    t = grid(150)
    f0, f1 = 0.03, 0.4
    phase = 2 * np.pi * f0 * 150 / np.log(f1 / f0) * ((f1 / f0) ** (t / 150) - 1)
    out["chirp_S2"] = ("S2 sine 1.5-6 psi, frequency swept 0.03 -> 0.4 Hz (log) over 150 s: the frequency response",
                       {"S2": to_range(-np.cos(phase), 1.5, 6.0)})

    t = grid(180)
    freqs = {"S1": 0.07, "S2": 0.11, "S3": 0.13, "S4": 0.17}
    out["multisine_all"] = ("All four columns, sines at 0.07/0.11/0.13/0.17 Hz, 1.5-5.5 psi: never repeats",
                            {k: to_range(-np.cos(2 * np.pi * f * t), 1.5, 5.5) for k, f in freqs.items()})

    t = grid(180)
    out["random_all"] = ("All four columns, independent smooth random pressure (< 0.25 Hz), 1.5-7 psi",
                         {k: to_range(smooth_random(len(t), 0.25, rng), 1.5, 7.0) for k in ("S1", "S2", "S3", "S4")})

    t = grid(180)
    out["random_slow_all"] = ("All four columns, independent smooth random pressure (< 0.08 Hz), 1.5-7 psi",
                              {k: to_range(smooth_random(len(t), 0.08, rng), 1.5, 7.0) for k in ("S1", "S2", "S3", "S4")})

    t = grid(100)
    pouches = {}
    for i in range(5):
        pouches[f"A{i + 1}"] = np.where((t >= 20 * i) & (t < 20 * i + 10), 6.0, 1.5)
    out["s1_pouch_steps"] = ("S1 pouches 1-5 one at a time, 6 psi for 10 s then 10 s at 1.5: single-pouch response",
                             pouches)
    return out


def assemble(groups):
    """Full (t, 8) setpoint array, with the 5 s lead-in from 0 to the first value."""
    n = len(next(iter(groups.values())))
    body = np.zeros((n, 8))
    for k, sig in groups.items():
        chans = {"S1": S1, "S2": S2, "S3": S3, "S4": S4}.get(k, [int(k[1:]) - 1] if k.startswith("A") else None)
        for c in chans:
            body[:, c] = sig
    lead_t = grid(LEAD_S)[:-1]
    lead = np.outer(lead_t / LEAD_S, body[0])
    sp = np.vstack([lead, body])
    t = np.arange(len(sp)) / HZ
    assert sp.min() >= 0 and sp.max() <= MAX_PSI + 1e-9
    return t, sp


def write(path, t, sp):
    header = "t_s," + ",".join(f"reg{i + 1}" for i in range(8))
    np.savetxt(path, np.column_stack([t, sp]), delimiter=",", header=header, comments="", fmt="%.4f")


def predict(t, sp, calibration):
    from soft_robotic_arm.robot_simulator import RobotArmSim
    sim = RobotArmSim(calibration_path=str(calibration), control_hz=HZ, visuals=False)
    sim.reset(measured_pressures=np.zeros(8))
    tip, pres = np.empty((len(t), 3)), np.empty((len(t), 8))
    for i, u in enumerate(sp):
        obs = sim.step(u)
        tip[i], pres[i] = obs["tip_relative"], obs["regulator_pressures"]
    return tip * 1000.0, pres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "unseen_trajectories")
    ap.add_argument("--pred", type=Path, default=ROOT / "output" / "unseen_trajectories_2026-12-07")
    ap.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    ap.add_argument("--no-sim", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    specs = build()
    lines = ["# Unseen trajectories", "", "| File | Duration | What it tests |", "|---|---|---|"]
    made = {}
    for name, (desc, groups) in specs.items():
        t, sp = assemble(groups)
        write(a.out / f"{name}.csv", t, sp)
        made[name] = (desc, t, sp)
        lines.append(f"| `{name}.csv` | {t[-1]:.0f} s | {desc} |")
        print(f"{name:18s} {t[-1]:5.0f} s  peak {sp.max():.1f} psi")
    lines += ["", "The December refit was trained only on 0.1 Hz sines (1.5 to 5/7/9 psi; some with one 2 s, +2 psi pulse).",
              "None of these is a 0.1 Hz sine, so the robot runs test the model outside what it was fitted on. All stay within 0..7 psi.", "",
              "Run each on the robot from `mujoco/` (same safety checks and log format as the sine runs; one command",
              "per file, leave a few minutes between runs so creep from the last one dies down):", ""]
    lines += [f"    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/{n}.csv"
              for n in made]
    lines += ["", "Add `--dry-run` first to print the plan without touching the robot. Logs go to",
              "`data/limit_cycle_runs/traj_<name>_<timestamp>.csv`. Simulator predictions are in",
              "`output/unseen_trajectories_2026-12-07/`."]
    (a.out / "README.md").write_text("\n".join(lines) + "\n")
    if a.no_sim:
        return 0

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a.pred.mkdir(parents=True, exist_ok=True)
    cols = {"S1": "#1b9e77", "S2": "#d95f02", "S3": "#7570b3", "S4": "#e7298a"}
    fig, axs = plt.subplots(len(made), 2, figsize=(15, 2.3 * len(made)), gridspec_kw={"width_ratios": [3, 1]})
    for row, (name, (desc, t, sp)) in enumerate(made.items()):
        tip_mount, pres = predict(t, sp, a.calibration)
        tip = tip_mount - tip_mount[0]                     # relative to the sim's rest at 0 psi
        np.savez(a.pred / f"{name}_mujoco_pred.npz", t=t, command=sp, tip=tip, tip_from_mount=tip_mount,
                 pressure=pres, calibration=str(a.calibration))
        ax = axs[row, 0]
        per_pouch = np.ptp(sp[:, :5] - sp[:, :1], axis=0).max() > 0
        if per_pouch:
            for j in range(5):
                ax.plot(t, sp[:, j], lw=1, color=plt.cm.Greens(.4 + .12 * j), label=f"S1 pouch {j + 1}")
        for k, c in (("S1", 0), ("S2", 5), ("S3", 6), ("S4", 7)):
            if np.ptp(sp[:, c]) > 0 and not (k == "S1" and per_pouch):
                ax.plot(t, sp[:, c], color=cols[k], lw=1, label=f"{k} command")
        ax.set_ylabel("psi"); ax.set_title(f"{name}: {desc}", fontsize=9, loc="left"); ax.grid(alpha=.3)
        ax.legend(fontsize=7, loc="lower right" if per_pouch else "upper right", ncol=5 if per_pouch else 4)
        a2 = ax.twinx(); a2.plot(t, tip[:, 0], "k-", lw=.8, alpha=.6); a2.plot(t, tip[:, 1], "k--", lw=.8, alpha=.6)
        a2.set_ylabel("sim tip from rest\nx (—), y (--) mm", fontsize=8)
        b = axs[row, 1]
        b.plot(tip[:, 0], tip[:, 1], color="#8c1d40", lw=.8); b.plot(0, 0, "k+", ms=8); b.set_aspect("equal", "datalim")
        b.set_title("predicted tip from above (+ = rest)", fontsize=9); b.grid(alpha=.3)
        b.set_xlabel("x (mm)", fontsize=8); b.set_ylabel("y (mm)", fontsize=8)
    axs[-1, 0].set_xlabel("time (s)")
    fig.suptitle("Unseen trajectories: commands and the refitted MuJoCo prediction (Dec calibration)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .985)); fig.savefig(a.pred / "fig_unseen_predictions.png", dpi=110); plt.close(fig)
    print("predictions in", a.pred)
    return 0


if __name__ == "__main__":
    sys.exit(main())
