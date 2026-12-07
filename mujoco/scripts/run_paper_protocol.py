"""Paper-matched limit-cycle study on the 15-DOF MuJoCo arm (arXiv 2609.02157).

Offline only: no hardware interface or network client is imported.

Segment 1 is charged to P0 and sealed (parallel) or closed on one line
(coupled); Segments 2-4 take the paper's drives at 100 Hz.

  E0  paper grid: 3 patterns x P0 {1,2,3} x p_max {5,10} x 2 topologies,
      the paper's readout and metrics, for comparison with its Table 2
  E1  limit cycles of every E0 trial (tip and reservoir space), plus
      recovery after a kick and a 1 s pressure pulse
  E2  drive variations on Segments 2-4: phases, amplitude ratio, frequency
  E4  self-sustained cycle: a readout of the Segment 1 pressures replaces
      the sine generator

    python run_paper_protocol.py --output DIR [--parts e0 e2 e4]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import mujoco  # noqa: E402
from soft_robotic_arm.simulator import SoftArmSim  # noqa: E402
import paper_protocol as pp  # noqa: E402

HZ = pp.CONTROL_HZ
P0S = (1.0, 2.0, 3.0)
PMAXS = (5.0, 10.0)
TOPOLOGIES = ("parallel", "coupled")


def make(topology, p0, seed=0, **kw):
    return SoftArmSim(control_hz=HZ, topology=topology, reservoir_column=0,
                      reservoir_pressure_psi=p0, seed=seed, **kw)


def bend_deg(quat):
    return np.degrees(2 * np.arccos(np.clip(np.abs(quat[..., 0]), 0, 1)))


def run(sim, U, kick_at=None, pulse=None):
    n = len(U)
    tip, S, theta = np.empty((n, 3)), np.empty((n, 5)), np.empty(n)
    for k in range(n):
        u = U[k]
        if pulse is not None and pulse[0] <= k < pulse[1]:
            u = np.where(U.max(0) > 0, pulse[2], 0.0)
        if kick_at is not None and k == kick_at:
            sim.data.qvel[:] += 0.5 * np.sign(np.arange(len(sim.data.qvel)) % 2 - .5)
            mujoco.mj_forward(sim.model, sim.data)
        o = sim.step(u)
        tip[k], S[k], theta[k] = o["tip_pos"] * 1000, o["reservoir_pressures"], bend_deg(o["tip_quat"])
    return tip, S, theta


def trial(pattern, p0, p_max, topology, seed, output, **drive_kw):
    t = np.arange(int(pp.TRIAL_S * HZ)) / HZ
    U = pp.drive(pattern, p_max, t, **drive_kw)
    tip, S, theta = run(make(topology, p0, seed), U)
    keep = slice(int(pp.TRIM_S * HZ), len(t) - int(pp.TRIM_S * HZ))
    frequency = drive_kw.get("frequency", pp.FREQUENCY_HZ)
    period = int(round(HZ / frequency))
    row = {"pattern": pattern, "p0_psi": p0, "p_max_psi": p_max, "topology": topology,
           **pp.reservoir_metrics(S[keep], theta[keep], U[keep]),
           **pp.cycle_metrics(tip[keep], S[keep], period)}
    return row, dict(t=t, u=U, tip_mm=tip, reservoir_psi=S, theta_deg=theta)


def part_e0(output):
    rows, seed = [], 0
    for topology in TOPOLOGIES:
        for pattern in pp.PATTERNS:
            for p0 in P0S:
                for p_max in PMAXS:
                    seed += 1
                    row, data = trial(pattern, p0, p_max, topology, seed, output)
                    rows.append(row)
                    np.savez_compressed(output / f"e0_{topology}_{pattern}_P0{p0:g}_pmax{p_max:g}.npz", **data)
                    print(f"E0 {topology:8s} {pattern:10s} P0={p0:g} pmax={p_max:g}  NMSE={row['nmse']:.3f} "
                          f"MC={row['mc']:.1f} r={row['pearson_mean']:.3f}  closure={row['tip_closure_mm']:.3g} mm", flush=True)
    write_csv(output / "e0_e1_trials.csv", rows)
    summary = {}
    for topology in TOPOLOGIES:
        sel = [r for r in rows if r["topology"] == topology]
        summary[topology] = {
            "median_nmse": float(np.median([r["nmse"] for r in sel])),
            "mean_mc": float(np.mean([r["mc"] for r in sel])), "sd_mc": float(np.std([r["mc"] for r in sel])),
            "mean_pearson": float(np.mean([r["pearson_mean"] for r in sel])),
            "mean_ccc": float(np.mean([r["ccc_mean"] for r in sel])),
            "median_nmse_by_pattern": {p: float(np.median([r["nmse"] for r in sel if r["pattern"] == p])) for p in pp.PATTERNS},
            "median_nmse_by_p0": {f"{p:g}": float(np.median([r["nmse"] for r in sel if r["p0_psi"] == p])) for p in P0S},
            "all_cycles_closed_0p1mm": all(r["tip_closure_mm"] < 0.1 for r in sel),
        }
    summary["paper_table2"] = {"parallel": {"median_nmse": 0.148, "mean_mc": 22.9, "sd_mc": 6.5, "mean_pearson": 0.931, "mean_ccc": 0.112},
                               "coupled": {"median_nmse": 0.842, "mean_mc": 5.1, "sd_mc": 5.1, "mean_pearson": 0.992, "mean_ccc": 0.902}}
    return summary


def part_recovery(output):
    """E1 recovery: kick and 1 s full-pressure pulse, against an undisturbed twin."""
    rows = []
    t = np.arange(int(120 * HZ)) / HZ
    U = pp.drive("circular", 10.0, t)
    for topology in TOPOLOGIES:
        ref_tip, ref_S, _ = run(make(topology, 2.0, seed=7), U)
        for kind in ("kick", "pulse"):
            k0 = 60 * HZ
            tip, S, _ = run(make(topology, 2.0, seed=7), U,
                            kick_at=k0 if kind == "kick" else None,
                            pulse=(k0, k0 + HZ, 10.0) if kind == "pulse" else None)
            err = np.linalg.norm(tip - ref_tip, axis=1)
            perr = np.abs(S - ref_S).max(1)
            end = k0 + (HZ if kind == "pulse" else 0)
            good = (err < 0.1) & (perr < 0.01)
            after = np.flatnonzero(np.logical_and.accumulate(good[::-1])[::-1][end:])
            rows.append({"topology": topology, "disturbance": kind, "peak_tip_error_mm": float(err[k0:].max()),
                         "recovered_after_s": float(after[0] / HZ) if len(after) else None,
                         "final_tip_error_mm": float(err[-1])})
            print("E1 recovery", rows[-1], flush=True)
    write_csv(output / "e1_recovery.csv", rows)
    return rows


E2_CASES = {
    "paper_0_120_240": dict(phases=pp.PHASES),
    "phases_0_90_180": dict(phases=(0.0, np.pi / 2, np.pi)),
    "quadrature_S2_S3": dict(phases=(0.0, np.pi / 2, None)),
    "amplitude_1_0.5_0.5": dict(phases=pp.PHASES, amplitudes=(1.0, 0.5, 0.5)),
    "amplitude_1_1_0.5": dict(phases=pp.PHASES, amplitudes=(1.0, 1.0, 0.5)),
    "freq_0.05Hz": dict(phases=pp.PHASES, frequency=0.05),
    "freq_0.2Hz": dict(phases=pp.PHASES, frequency=0.2),
}


def part_e2(output):
    rows = []
    for topology in TOPOLOGIES:
        for name, kw in E2_CASES.items():
            row, data = trial("custom", 2.0, 10.0, topology, 100, output, **kw)
            row.update(case=name, topology=topology)
            rows.append(row)
            np.savez_compressed(output / f"e2_{topology}_{name}.npz", **data)
            print(f"E2 {topology:8s} {name:22s} major={row['tip_orbit_major_mm']:.1f} minor={row['tip_orbit_minor_mm']:.1f} "
                  f"mm NMSE={row['nmse']:.3f} closure={row['tip_closure_mm']:.3g}", flush=True)
    write_csv(output / "e2_drives.csv", rows)
    return rows


# ---- E4: self-sustained cycle from Segment 1 pressures ---------------------
FEATURE_SETS = {"paper_0.2s": list(range(20)), "long_0_0.5_1_2s": [0, 50, 100, 200]}


def taps(history, lags):
    n = len(history)
    return np.concatenate([history[max(n - 1 - lag, 0)] for lag in lags])


def slow_pneumatics(sim, scale):
    """Scale the fill/vent time constant and transport delay of Segments 2-4."""
    import dataclasses
    sim.cfg = dataclasses.replace(sim.cfg, tau_pneumatic=sim.cfg.tau_pneumatic * scale)
    queue = sim._actuator_delay_queue
    extra = int(round(sim.actuator_delay_steps * scale)) - sim.actuator_delay_steps
    if queue and extra > 0:
        for _ in range(extra):
            queue.appendleft(queue[0].copy())
        sim.actuator_delay_steps += extra


def e4_case(topology, lags, output, noise_psi=0.3):
    rng = np.random.default_rng(3)
    t = np.arange(int(300 * HZ)) / HZ
    clean = pp.drive("circular", 10.0, t)
    sim = make(topology, 2.0, seed=11)
    hist, X, Y, noise = [], [], [], np.zeros(3)
    for k in range(len(t)):
        noise = .995 * noise + .1 * noise_psi * rng.standard_normal(3)
        u = np.clip(clean[k] + noise, 0, 10)
        if k >= 60 * HZ:
            X.append(taps(hist, lags))
            Y.append(u)
        hist.append(sim.step(u)["reservoir_pressures"])
    predict = pp.ridge_fit(np.array(X), np.array(Y))
    teacher_tip = run(make(topology, 2.0, seed=11), clean[:int(120 * HZ)])[0][-10 * HZ:]
    results = {}
    for test in ("after_warmup", "from_rest", "kicked", "timing_+20%"):
        sim = make(topology, 2.0, seed=12)
        if test == "timing_+20%":
            slow_pneumatics(sim, 1.2)
        hist, tip = [], []
        warm = 60 * HZ if test != "from_rest" else 0
        for k in range(int(180 * HZ)):
            if k < warm:
                u = clean[k]
            else:
                u = np.clip(predict(taps(hist, lags)[None])[0], 0, 10) if hist else np.zeros(3)
            if test == "kicked" and k == 120 * HZ:
                sim.data.qvel[:] += 0.5 * np.sign(np.arange(len(sim.data.qvel)) % 2 - .5)
                mujoco.mj_forward(sim.model, sim.data)
            o = sim.step(u)
            hist.append(o["reservoir_pressures"])
            tip.append(o["tip_pos"] * 1000)
        tip = np.array(tip)
        last = tip[-20 * HZ:]
        d = np.sqrt(((last[:, None, :] - teacher_tip[None, :, :]) ** 2).sum(-1)).min(1)
        lateral = last[:, :2] - last[:, :2].mean(0)
        spectrum = np.abs(np.fft.rfft(lateral[:, 0]))
        spectrum[0] = 0
        results[test] = {"distance_to_driven_orbit_rms_mm": float(np.sqrt(np.mean(d ** 2))),
                         "orbit_rms_radius_mm": float(np.sqrt(np.mean(np.sum(lateral ** 2, 1)))),
                         "driven_orbit_rms_radius_mm": float(np.sqrt(np.mean(np.sum((teacher_tip[:, :2] - teacher_tip[:, :2].mean(0)) ** 2, 1)))),
                         "dominant_frequency_hz": float(np.argmax(spectrum) * HZ / len(lateral))}
        np.save(output / f"e4_{topology}_{'_'.join(map(str, lags[:3]))}_{test}.npy", tip[::5])
    return results


def part_e4(output):
    out = {}
    for topology in TOPOLOGIES:
        for name, lags in FEATURE_SETS.items():
            out[f"{topology}|{name}"] = e4_case(topology, lags, output)
            print("E4", topology, name, json.dumps(out[f"{topology}|{name}"]), flush=True)
    return out


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as s:
        w = csv.DictWriter(s, keys)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["e0", "e1", "e2", "e4"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    summary_path = args.output / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["model"] = "MuJoCo 15-DOF SoftArmSim, fitted to circular_2-10_parallel (not independent validation)"
    summary["protocol"] = {"control_hz": HZ, "trial_s": pp.TRIAL_S, "trim_s": pp.TRIM_S, "taps": pp.TAPS,
                           "ridge_alpha": pp.RIDGE_ALPHA, "mc_lags": pp.MC_LAGS, "frequency_hz": pp.FREQUENCY_HZ,
                           "bending_angle": "rotation angle of the tip frame, 2 arccos|qw|"}
    if "e0" in args.parts:
        summary["e0"] = part_e0(args.output)
    if "e1" in args.parts:
        summary["e1_recovery"] = part_recovery(args.output)
    if "e2" in args.parts:
        part_e2(args.output)
    if "e4" in args.parts:
        summary["e4"] = part_e4(args.output)
    summary["wall_s"] = time.time() - started
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"done in {summary['wall_s']:.0f} s")


if __name__ == "__main__":
    main()
