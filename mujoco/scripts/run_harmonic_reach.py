"""Harmonic reach of the calibrated soft arm used as a physical reservoir.

Offline only: no hardware interface or network client is imported.

Definition (from the 2026-11 VT-ASU meeting): drive the arm with one
sinusoidal input u(t) = peak (1 - cos 2 pi f t)/2. Train a linear readout
(ridge, with bias) on the arm's state to reproduce the input's k-th harmonic.
A harmonic is reached when its held-out R^2 is at least 0.95, and the
harmonic reach is the largest K for which harmonics 1..K are all reached.
Three target conventions are scored:
  aligned   cos(2 pi k f t), phase-locked to the input (primary)
  any       best of 12 phase shifts of the k-th harmonic
  both      sine AND cosine; needs a state that spans the harmonic's plane,
            which a back-and-forth (line) orbit never does

Measurement noise is added to every readout feature before training. Without
it, a linear readout can amplify a harmonic of any size, however small, and
the reach would only measure floating-point precision.

Readout feature sets
  tip          tip pose (3 translations + 3 rotations): what motion capture sees
  observable   tip pose + 8 regulator pressure sensors: what the robot measures
  full_state   + velocities and every latent memory of the model: an upper
               bound that no sensor on the robot gives today

Caveat: the calibration used only 0/10 psi step recordings, so sinusoidal
responses are extrapolations until the same test is run on the robot.

    python run_harmonic_reach.py --engine mujoco --output DIR
    python run_harmonic_reach.py --summarize DIR     # after both engines
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mujoco"))
sys.path.insert(0, str(ROOT / "soft-arm-sofa"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

HZ = 20
NAMES = ("A1", "A2", "A3", "A4", "A5", "B", "C", "D")
INPUTS = {"A1": (0,), "A5": (4,), "B": (5,), "C": (6,), "D": (7,), "uniform_A": (0, 1, 2, 3, 4)}
FREQUENCIES = (0.05, 0.1, 0.2, 0.5, 1.0)
PEAKS = (5.0, 10.0)
MAX_HARMONIC = 10
THRESHOLD = 0.95
WASHOUT_S = 60.0
COLLECT_S = 400.0
MIN_CYCLES = 30
TRAIN_FRACTION = 0.7
RIDGE = 1e-4
NOISE = {"pose_mm": 0.07, "rotation_deg": 0.05, "pressure_psi": 0.01,
         "velocity_mm_s": 1.0, "rotation_rate_deg_s": 0.5, "latent_relative": 0.01}


def make_engine(name):
    if name == "mujoco":
        from soft_robotic_arm.robot_simulator import RobotArmSim
    else:
        from calibrated_arm import RobotArmSim
    return RobotArmSim(control_hz=HZ, visuals=False)


def velocity(sim, engine):
    return sim.data.qvel.copy() if engine == "mujoco" else np.asarray(sim.dofs.velocity.value).reshape(6).copy()


def latent_state(sim):
    from run_limit_cycle_tests import memory_state
    return memory_state(sim)


def run_case(engine, channels, frequency, peak):
    sim = make_engine(engine)
    try:
        period = int(round(HZ / frequency))
        cycles = max(MIN_CYCLES, int(np.ceil(COLLECT_S * frequency)))
        n_wash, n = int(WASHOUT_S * HZ), cycles * period
        t = np.arange(n_wash + n) / HZ
        u = peak * (1 - np.cos(2 * np.pi * frequency * t)) / 2
        command = np.zeros(8)
        pose, vel, pres, lat = [], [], [], []
        for i, value in enumerate(u):
            command[list(channels)] = value
            obs = sim.step(command)
            if i >= n_wash:
                pose.append(obs["pose_delta"])
                vel.append(velocity(sim, engine))
                pres.append(obs["regulator_pressures"])
                lat.append(latent_state(sim))
        return t[n_wash:], u[n_wash:], np.array(pose), np.array(vel), np.array(pres), np.array(lat), period
    finally:
        sim.close()


def features(pose, vel, pres, lat, rng):
    """Physical units scaled so the noise level is comparable across channels."""
    pos_mm = pose[:, :3] * 1000 + rng.normal(0, NOISE["pose_mm"], pose[:, :3].shape)
    rot_deg = np.degrees(pose[:, 3:]) + rng.normal(0, NOISE["rotation_deg"], pose[:, 3:].shape)
    p = pres + rng.normal(0, NOISE["pressure_psi"], pres.shape)
    v_mm = vel[:, :3] * 1000 + rng.normal(0, NOISE["velocity_mm_s"], vel[:, :3].shape)
    w_deg = np.degrees(vel[:, 3:]) + rng.normal(0, NOISE["rotation_rate_deg_s"], vel[:, 3:].shape)
    scale = np.maximum(np.abs(lat).max(axis=0), 1e-9)
    z = lat + rng.normal(0, 1, lat.shape) * NOISE["latent_relative"] * scale
    tip = np.hstack([pos_mm, rot_deg])
    observable = np.hstack([tip, p])
    return {"tip": tip, "observable": observable, "full_state": np.hstack([observable, v_mm, w_deg, z])}


def r2(y, yhat):
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def readout_scores(X, t, frequency, period):
    """Held-out R^2 for harmonics 1..MAX_HARMONIC (contiguous split, whole cycles)."""
    cycles = len(t) // period
    split = int(round(cycles * TRAIN_FRACTION)) * period
    mu, sd = X[:split].mean(axis=0), X[:split].std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    A, B = Z[:split], Z[split:]
    gram = A.T @ A + RIDGE * len(A) * np.diag(np.r_[np.ones(Z.shape[1] - 1), 0.])
    out = {"aligned": [], "any": [], "both": []}
    for k in range(1, MAX_HARMONIC + 1):
        phase = 2 * np.pi * k * frequency * t
        scores = []
        for shift in np.arange(12) * np.pi / 12:   # cos(phase+pi/2) = -sin: covers all phases
            target = np.cos(phase + shift)
            w = np.linalg.solve(gram, A.T @ target[:split])
            scores.append(r2(target[split:], B @ w))
        out["aligned"].append(scores[0])
        out["any"].append(max(scores))
        out["both"].append(min(scores[0], scores[6]))
    return out


def reach(scores):
    k = 0
    for score in scores:
        if score < THRESHOLD:
            break
        k += 1
    return k


def tip_spectrum(pose, period):
    """Amplitude (mm) of tip-position harmonics 1..MAX_HARMONIC over the last 10 cycles."""
    tail = pose[-10 * period:, :3] * 1000
    spectrum = np.abs(np.fft.rfft(tail - tail.mean(axis=0), axis=0)) * 2 / len(tail)
    norm = np.linalg.norm(spectrum, axis=1)
    return [float(norm[10 * k]) for k in range(1, MAX_HARMONIC + 1)]


def run_engine(engine, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    for name, channels in INPUTS.items():
        for frequency in FREQUENCIES:
            for peak in PEAKS:
                t, u, pose, vel, pres, lat, period = run_case(engine, channels, frequency, peak)
                rng = np.random.default_rng(0)
                feats = features(pose, vel, pres, lat, rng)
                row = {"engine": engine, "input": name, "frequency_hz": frequency, "peak_psi": peak,
                       "orbit_rms_mm": float(np.sqrt(np.mean(np.sum((pose[:, :3] - pose[:, :3].mean(0)) ** 2, 1))) * 1000)}
                spectrum = tip_spectrum(pose, period)
                row.update({f"tip_h{k}_mm": spectrum[k - 1] for k in range(1, MAX_HARMONIC + 1)})
                for set_name, X in feats.items():
                    scores = readout_scores(X, t, frequency, period)
                    for convention, values in scores.items():
                        suffix = "" if convention == "aligned" else f"_{convention}"
                        row[f"reach_{set_name}{suffix}"] = reach(values)
                    row.update({f"r2_{set_name}_h{k}": scores["aligned"][k - 1] for k in range(1, MAX_HARMONIC + 1)})
                rows.append(row)
                print(f"{engine} {name:10s} {frequency:5.2f} Hz {peak:4.1f} psi  reach tip/obs/full = "
                      f"{row['reach_tip']}/{row['reach_observable']}/{row['reach_full_state']}  "
                      f"({time.time() - started:.0f} s)", flush=True)
                np.savez_compressed(output / f"{engine}_{name}_{frequency:g}Hz_{peak:g}psi.npz",
                                    time_s=t, command_psi=u, pose=pose, velocity=vel, pressure_psi=pres, latent=lat)
    with (output / f"{engine}_reach.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / f"{engine}_settings.json").write_text(json.dumps({
        "threshold_r2": THRESHOLD, "max_harmonic": MAX_HARMONIC, "washout_s": WASHOUT_S,
        "collect_s_min": COLLECT_S, "min_cycles": MIN_CYCLES, "train_fraction": TRAIN_FRACTION,
        "ridge": RIDGE, "noise": NOISE, "control_hz": HZ,
        "input_waveform": "peak*(1-cos(2 pi f t))/2 psi on every listed regulator"}, indent=2) + "\n")


def summarize(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for path in sorted(output.glob("*_reach.csv")):
        with path.open() as stream:
            rows += list(csv.DictReader(stream))
    engines = sorted({r["engine"] for r in rows})
    sets = ("tip", "observable", "full_state")
    # Figure 1: reach vs frequency per input (10 psi), one panel per feature set
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True, layout="constrained")
    for ax, s in zip(axes, sets):
        for name in INPUTS:
            for engine, style in zip(engines, ("-", "--")):
                sel = [r for r in rows if r["engine"] == engine and r["input"] == name and float(r["peak_psi"]) == 10]
                sel.sort(key=lambda r: float(r["frequency_hz"]))
                ax.plot([float(r["frequency_hz"]) for r in sel], [int(r[f"reach_{s}"]) for r in sel],
                        style, marker="o", label=f"{name} ({engine})" if s == "tip" else None)
        ax.set(xscale="log", title=f"readout: {s}", xlabel="drive frequency (Hz)")
    axes[0].set_ylabel(f"harmonic reach (R² ≥ {THRESHOLD})")
    fig.legend(loc="outside right", fontsize=8)
    fig.suptitle("Harmonic reach of the calibrated arm, 10 psi single-input drive")
    fig.savefig(output / "reach_vs_frequency.png", dpi=150)
    # Figure 2: R^2 by harmonic for one representative input
    fig, axes = plt.subplots(1, len(FREQUENCIES), figsize=(18, 3.8), sharey=True, layout="constrained")
    ref = engines[0]
    for ax, f in zip(axes, FREQUENCIES):
        r = next(r for r in rows if r["engine"] == ref and r["input"] == "C"
                 and float(r["frequency_hz"]) == f and float(r["peak_psi"]) == 10)
        for s in sets:
            ax.plot(range(1, MAX_HARMONIC + 1), [max(-.2, float(r[f"r2_{s}_h{k}"])) for k in range(1, MAX_HARMONIC + 1)],
                    marker="o", label=s)
        ax.axhline(THRESHOLD, color="k", lw=.8, ls=":")
        ax.set(title=f"input C, {f:g} Hz", xlabel="harmonic k", ylim=(-.2, 1.02))
    axes[0].set_ylabel("held-out R²")
    axes[-1].legend()
    fig.savefig(output / "r2_by_harmonic_C.png", dpi=150)
    # Engine agreement table
    agree = []
    if len(engines) == 2:
        key = lambda r: (r["input"], r["frequency_hz"], r["peak_psi"])
        other = {key(r): r for r in rows if r["engine"] == engines[1]}
        for r in rows:
            if r["engine"] == engines[0] and key(r) in other:
                agree.append(all(r[f"reach_{s}"] == other[key(r)][f"reach_{s}"] for s in sets))
    summary = {"cases": len(rows), "engines": engines,
               "engine_reach_agreement": f"{sum(agree)}/{len(agree)}" if agree else None}
    for s in sets:
        for suffix in ("", "_any", "_both"):
            values = [int(r[f"reach_{s}{suffix}"]) for r in rows]
            summary[f"reach_{s}{suffix}"] = {"min": min(values), "median": float(np.median(values)), "max": max(values)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=("mujoco", "sofa"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summarize", type=Path, metavar="DIR")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    elif args.engine and args.output:
        run_engine(args.engine, args.output)
    else:
        parser.error("give --engine and --output, or --summarize DIR")


if __name__ == "__main__":
    main()
