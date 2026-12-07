"""
analyze_limit_cycle.py: is the arm's driven motion a stable closed orbit?

Reads a robot log in the November 8-regulator format written by
robot_limit_cycle.py (desired/measured_regulator_1..8_psi, rigid_body_*), or
the paper's 36-column format of the earlier PRC recordings
(data/prc_parallel/*.csv).

For each drive cycle (period 1/f from the start of the drive) the tip path
and the eight measured pressures (S1 pouches 1-5, S2, S3, S4) are averaged
into phase bins. Then:

  closure   RMS distance between one cycle and the previous, over phase.
            A limit cycle (stable periodic orbit) shows closure falling to
            the measurement noise floor and staying there.
  settled   first cycle after which closure stays under the threshold,
            by default 5 % of the orbit's long axis (--threshold-frac)
  drift     slow movement of the orbit's centre (creep), mm per cycle
  orbit     size and shape of the last cycle, in tip and pressure space
  recovery  if the run was perturbed: each later cycle's distance from the
            mean orbit before the perturbation, and how many cycles it took
            to fall back under the threshold (an attracting orbit recovers)

    python analyze_limit_cycle.py LOG.csv [--frequency 0.1] [--threshold-frac 0.05]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soft_robotic_arm.robot_data import OPTI_TO_SIM, mean_quaternion, quat_matrix  # noqa: E402

BINS = 50


def load(path):
    """Return t, desired (n, 8), measured (n, 8), body {j: (pos, quat)}, phase, fresh-frame mask."""
    with Path(path).open(newline="", encoding="utf-8-sig") as s:
        rows = list(csv.DictReader(s))

    def col(name):
        return np.array([float(r.get(name) or "nan") for r in rows])

    if "timestamp_s" in rows[0]:                                   # November / robot_limit_cycle format
        t = col("timestamp_s")
        desired = np.column_stack([col(f"desired_regulator_{i}_psi") for i in range(1, 9)])
        measured = np.column_stack([col(f"measured_regulator_{i}_psi") for i in range(1, 9)])
        body = {j: (np.column_stack([col(f"rigid_body_{j}_{a}_m") for a in "xyz"]),
                    np.column_stack([col(f"rigid_body_{j}_q{a}") for a in "xyzw"])) for j in (1, 2, 3)}
    else:                                                           # paper format: S1 desired is one column
        t = col("time")
        d = np.column_stack([col(f"Desired_pressure_segment_{i}") for i in range(1, 5)])
        desired = np.column_stack([np.repeat(d[:, :1], 5, 1), d[:, 1:]])
        measured = np.column_stack([col(f"Measured_pressure_Segment_1_pouch_{i}") for i in range(1, 6)]
                                   + [col(f"Measured_pressure_Segment_{i}") for i in range(2, 5)])
        body = {j: (np.column_stack([col(f"Rigid_body_{j}_{a}") for a in "xyz"]),
                    np.column_stack([col(f"Rigid_body_{j}_q{a}") for a in "xyzw"])) for j in (1, 2, 3)}
    phase = np.array([r.get("phase", "") for r in rows])
    tip_raw = body[3][0] - body[2][0] if np.isfinite(body[2][0]).any() else body[3][0]
    # one sample per new motion-capture frame (logs repeat a frame between updates)
    if "rigid_body_3_sample_age_s" in rows[0]:
        age = col("rigid_body_3_sample_age_s")
        new = np.r_[True, np.diff(age) < 0] | (age < 0.02)
    else:
        new = np.r_[True, np.any(np.diff(tip_raw, axis=0) != 0, axis=1)]
    fresh = np.isfinite(tip_raw).all(1) & new
    return t, desired, measured, body, phase, fresh


def drive_window(t, desired, phase):
    """Start/end of the drive. New logs carry a phase column; old ones do not."""
    driving = np.isin(phase, ("drive", "perturb"))
    if driving.any():
        idx = np.flatnonzero(driving)
        return t[idx[0]], t[idx[-1]]
    # Earlier recordings: the drive starts when Segment 1's regulator is zeroed
    # and ends when Segments 2-4 return to the constant hold they end on.
    charged = np.flatnonzero(desired[:, 0] > 0.5)
    hold = desired[-1, 5:]
    active = np.flatnonzero(np.abs(desired[:, 5:] - hold).max(1) > 0.05)
    start = t[charged[-1] + 1] if len(charged) else t[active[0]]
    return start, t[active[-1]]


def tip_mm(body, baseline):
    """Tip relative to its rest position, mm, in simulator axes (x, y bend plane; z along the arm).

    With mount and base tracked: tip minus base, rotated into the mount frame.
    Tip-only logs: the tip's world position in OptiTrack axes mapped to simulator axes.
    """
    if np.isfinite(body[1][1]).any() and np.isfinite(body[2][0]).any():
        ok = baseline & np.isfinite(body[1][1]).all(1)
        to_frame = OPTI_TO_SIM @ quat_matrix(mean_quaternion(body[1][1][ok])).T
        tip = (body[3][0] - body[2][0]) @ to_frame.T
        scale = 1000.0 if np.nanmedian(np.linalg.norm(tip, axis=1)) < 5 else 1.0   # metres -> mm
    else:
        tip = body[3][0] @ OPTI_TO_SIM.T
        scale = 1000.0 if np.nanmedian(np.linalg.norm(tip, axis=1)) < 20 else 1.0  # world position, metres -> mm
    tip = tip * scale
    ok = baseline & np.isfinite(tip).all(1)
    return tip - np.nanmedian(tip[ok], axis=0)


def per_cycle(t, x, start, period, n_cycles):
    """(n_cycles, BINS, dims) phase-binned means; NaN where a bin is empty."""
    out = np.full((n_cycles, BINS, x.shape[1]), np.nan)
    rel = t - start
    for k in range(n_cycles):
        sel = (rel >= k * period) & (rel < (k + 1) * period) & np.isfinite(x).all(1)
        bins = ((rel[sel] - k * period) / period * BINS).astype(int).clip(0, BINS - 1)
        for b in range(BINS):
            hit = bins == b
            if hit.any():
                out[k, b] = x[sel][hit].mean(0)
    return out


def closure(cycles):
    d = np.linalg.norm(cycles[1:] - cycles[:-1], axis=2)
    return np.sqrt(np.nanmean(d ** 2, axis=1))


def orbit_shape(cycle):
    c = cycle[np.isfinite(cycle).all(1)]
    c = c - c.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    rms = s / np.sqrt(len(c))
    return {"major_pp": float(2 * np.sqrt(2) * rms[0]), "minor_pp": float(2 * np.sqrt(2) * rms[1]),
            "axis_ratio": float(s[1] / s[0]) if s[0] > 0 else 0.0}


def settled_after(c, thr):
    for k in range(len(c)):
        if np.all(c[k:] < thr):
            return k + 1
    return None


def recovery(tip_cycles, tip_close, k_p, threshold, pre=4):
    """Recovery from a perturbation in cycle index k_p (0-based), allowing for slow creep.

    expected  pre-perturbation loop shape (mean of the `pre` cycles before k_p,
              each centred) placed at the centre the pre-perturbation creep
              predicts (straight-line fit through those cycles' centres)
    back      first cycle from which consecutive cycles repeat again
              (closure under the threshold for the rest of the run)
    offset    how far that cycle's centre is from the creep prediction:
              a lasting shift the perturbation left behind
    """
    n = len(tip_cycles)
    lo = max(1, k_p - pre)
    centres = np.nanmean(tip_cycles, axis=1)
    shape = np.nanmean(tip_cycles[lo:k_p] - centres[lo:k_p, None, :], axis=0)
    ks = np.arange(lo, k_p)
    fit = np.polyfit(ks, centres[lo:k_p], 1) if len(ks) >= 2 else np.vstack([np.zeros(3), centres[k_p - 1]])
    predicted = np.outer(np.arange(n), fit[0]) + fit[1]
    dist = np.sqrt(np.nanmean(np.sum((tip_cycles - (shape + predicted[:, None, :])) ** 2, axis=2), axis=1))
    shape_dist = np.sqrt(np.nanmean(np.sum((tip_cycles - centres[:, None, :] - shape) ** 2, axis=2), axis=1))
    back = None
    for j in range(k_p, len(tip_close)):          # tip_close[j] compares cycles j and j+1
        if np.all(tip_close[j:] < threshold):
            back = j
            break
    offset = None if back is None else float(np.linalg.norm(centres[back] - predicted[back]))
    return {"perturbed_cycle": int(k_p + 1),
            "distance_from_expected_mm_per_cycle": [round(float(v), 4) for v in dist],
            "shape_distance_mm_per_cycle": [round(float(v), 4) for v in shape_dist],
            "peak_distance_mm": float(np.nanmax(dist[k_p:k_p + 2])),
            "back_on_orbit_from_cycle": None if back is None else int(back + 1),
            "recovery_cycles": None if back is None else int(back - k_p),
            "lasting_offset_mm": offset,
            "creep_mm_per_cycle_before": float(np.linalg.norm(fit[0]))}


def analyze(path, frequency=0.1, threshold_frac=0.05, threshold_mm=None, plot=True):
    path = Path(path)
    t, desired, measured, body, phase, fresh = load(path)
    start, end = drive_window(t, desired, phase)
    baseline = (t < start) & (t > start - 5.0)
    if (phase == "baseline").any():
        baseline = phase == "baseline"
    period = 1.0 / frequency
    n_cycles = int((end - start) // period)
    if n_cycles < 3:
        raise ValueError(f"only {n_cycles} complete cycles in {path.name}")
    tip = tip_mm(body, baseline)
    tip_cycles = per_cycle(t[fresh], tip[fresh], start, period, n_cycles)
    p_cycles = per_cycle(t, measured, start, period, n_cycles)
    tip_close, p_close = closure(tip_cycles), closure(p_cycles)
    last_tip = orbit_shape(tip_cycles[-1])
    last_p = orbit_shape(p_cycles[-1])
    if threshold_mm is None:
        threshold_mm = threshold_frac * last_tip["major_pp"]
    threshold_psi = threshold_frac * last_p["major_pp"]
    rest = tip[baseline & fresh & np.isfinite(tip).all(1)]
    noise = float(np.sqrt(np.mean(np.sum((rest - rest.mean(0)) ** 2, 1)))) if len(rest) > 3 else None

    perturbed = phase == "perturb"
    k_p = int((t[perturbed][0] - start) // period) if perturbed.any() else None
    rec = recovery(tip_cycles, tip_close, k_p, threshold_mm) if k_p is not None else None
    # settling is judged before the perturbation; drift on the cycles not disturbed by it
    pre = slice(0, k_p - 1) if k_p is not None else slice(None)     # closures between cycles before k_p
    undisturbed = np.arange(n_cycles)
    if rec is not None:
        back = rec["back_on_orbit_from_cycle"]
        undisturbed = undisturbed[(undisturbed < k_p) | ((undisturbed >= back - 1) if back else False)]
    centres = np.nanmean(tip_cycles, axis=1)
    k = undisturbed[len(undisturbed) // 2:]
    drift = float(np.linalg.norm(np.polyfit(k, centres[k], 1)[0])) if len(k) >= 2 else None
    result = {
        "log": path.name, "frequency_hz": frequency, "drive_start_s": float(start), "complete_cycles": n_cycles,
        "rest_tip_jitter_rms_mm": noise,
        "tip_closure_mm_per_cycle": [round(float(v), 4) for v in tip_close],
        "pressure_closure_psi_per_cycle": [round(float(v), 5) for v in p_close],
        "tip_settled_after_cycle": settled_after(tip_close[pre], threshold_mm),
        "pressure_settled_after_cycle": settled_after(p_close[pre], threshold_psi),
        "thresholds": {"tip_mm": threshold_mm, "pressure_psi": threshold_psi, "fraction_of_orbit": threshold_frac},
        "tip_closure_over_orbit_last3": float(np.nanmax(tip_close[-3:]) / last_tip["major_pp"]),
        "pressure_closure_over_orbit_last3": float(np.nanmax(p_close[-3:]) / last_p["major_pp"]),
        "last_cycles_tip_closure_mm": float(np.nanmax(tip_close[-3:])),
        "last_cycles_pressure_closure_psi": float(np.nanmax(p_close[-3:])),
        "orbit_centre_drift_mm_per_cycle": drift,
        "tip_orbit_mm": last_tip, "pressure_orbit_psi": last_p,
        "pressure_channels": ["S1 pouch 1", "S1 pouch 2", "S1 pouch 3", "S1 pouch 4", "S1 pouch 5", "S2", "S3", "S4"],
        "perturbation": rec,
    }
    stable = result["tip_settled_after_cycle"] is not None and (drift is None or drift < threshold_mm)
    if rec is not None:
        stable = stable and rec["recovery_cycles"] is not None
    result["verdict"] = (("stable periodic orbit" + (", returns after the perturbation" if rec else ""))
                         if stable else "no stable orbit within the threshold: see closure, drift and recovery")
    out = path.with_name(path.stem + "_limit_cycle.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    if plot:
        make_plot(path, t, desired, tip, tip_cycles, p_cycles, tip_close, p_close, start, result)
    print(f"\n{path.name}: {n_cycles} cycles. Tip closure last 3 cycles <= {result['last_cycles_tip_closure_mm']:.3f} mm "
          f"(rest jitter {noise if noise is None else round(noise, 3)} mm), settled after cycle "
          f"{result['tip_settled_after_cycle']}, drift {drift if drift is None else round(drift, 3)} mm/cycle.")
    if rec:
        print(f"Perturbed in cycle {rec['perturbed_cycle']}: peak {rec['peak_distance_mm']:.2f} mm off the orbit, "
              f"repeating again (closure < {threshold_mm:.2f} mm) after {rec['recovery_cycles']} cycle(s), "
              f"lasting offset {rec['lasting_offset_mm'] if rec['lasting_offset_mm'] is None else round(rec['lasting_offset_mm'], 2)} mm "
              f"(creep before: {rec['creep_mm_per_cycle_before']:.2f} mm/cycle).")
    print(f"Orbit {last_tip['major_pp']:.1f} x {last_tip['minor_pp']:.1f} mm. Verdict: {result['verdict']}")
    print(f"Saved {out.name} and {path.stem}_limit_cycle.png")
    return result


def make_plot(path, t, desired, tip, tip_cycles, p_cycles, tip_close, p_close, start, result):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/limit-cycle-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 11), layout="constrained")
    cmap = plt.get_cmap("viridis")
    n = len(tip_cycles)
    for k, c in enumerate(tip_cycles):
        ok = np.isfinite(c).all(1)
        ax[0, 0].plot(c[ok, 0], c[ok, 1], color=cmap(k / max(n - 1, 1)), lw=1.2)
    ax[0, 0].set(title="Tip path per cycle, top view (early = purple, late = yellow)", xlabel="x (mm)", ylabel="y (mm)")
    ax[0, 0].set_aspect("equal")
    cyc = np.arange(2, n + 1)
    ax[0, 1].semilogy(cyc, tip_close, "o-", label="tip (mm)")
    ax[0, 1].semilogy(cyc, p_close, "s-", label="8 pressures (psi)")
    if result["perturbation"]:
        rec = result["perturbation"]
        ax[0, 1].semilogy(np.arange(1, n + 1), rec["distance_from_expected_mm_per_cycle"], "^-", color="C3",
                          label="tip distance from expected orbit (mm)")
        ax[0, 1].axvline(rec["perturbed_cycle"], color="C3", ls=":", lw=1)
    ax[0, 1].axhline(result["thresholds"]["tip_mm"], color="C0", ls=":", lw=1)
    ax[0, 1].axhline(result["thresholds"]["pressure_psi"], color="C1", ls=":", lw=1)
    if result["rest_tip_jitter_rms_mm"]:
        ax[0, 1].axhline(result["rest_tip_jitter_rms_mm"], color="gray", ls="--", lw=1, label="tip jitter at rest")
    ax[0, 1].set(title="Closure: change from the previous cycle", xlabel="cycle")
    ax[0, 1].legend()
    p = p_cycles.reshape(-1, p_cycles.shape[2])
    ok = np.isfinite(p).all(1)
    centre = p[ok].mean(0)
    basis = np.linalg.svd(p[ok] - centre, full_matrices=False)[2][:2]
    for k, c in enumerate(p_cycles):
        good = np.isfinite(c).all(1)
        pc = (c[good] - centre) @ basis.T
        ax[1, 0].plot(pc[:, 0], pc[:, 1], color=cmap(k / max(n - 1, 1)), lw=1.2)
    ax[1, 0].set(title="8 measured pressures per cycle (first two principal components)", xlabel="PC1 (psi)", ylabel="PC2 (psi)")
    rel = t - start
    sel = (rel > -15) & (rel < 60)
    for j, name in ((0, "S1 pouch 1"), (5, "S2"), (6, "S3"), (7, "S4")):
        ax[1, 1].plot(rel[sel], desired[sel, j], label=f"{name} command (psi)")
    ax2 = ax[1, 1].twinx()
    ax2.plot(rel[sel], tip[sel, 0], color="k", lw=1, label="tip x (mm)")
    ax2.set_ylabel("tip x (mm)")
    ax[1, 1].set(title="First minute of the drive", xlabel="time from drive start (s)")
    ax[1, 1].legend(loc="upper left", fontsize=9)
    fig.suptitle(f"{path.name}: {result['verdict']}")
    fig.savefig(path.with_name(path.stem + "_limit_cycle.png"), dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", type=Path)
    p.add_argument("--frequency", type=float, default=0.1)
    p.add_argument("--threshold-frac", type=float, default=0.05, help="closure threshold as a fraction of orbit size")
    p.add_argument("--threshold-mm", type=float, help="fixed tip threshold instead")
    a = p.parse_args()
    analyze(a.log, a.frequency, a.threshold_frac, a.threshold_mm)


if __name__ == "__main__":
    main()
