"""Compare MuJoCo / SOFA replays of the 2026-12-04 limit-cycle drives with the robot.

Every metric is computed the same way on the robot tip and on each simulated tip
(all resampled to 20 Hz, mm, sim frame, minus the baseline-phase median).
"""
import json
import sys
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
TR = OUT / "traces"
OUT.mkdir(parents=True, exist_ok=True)
HZ, T = 20, 10.0
N = int(HZ * T)
FLAGGED = {"line_S2_1.5-5psi_0.1Hz_20261204_134954", "line_S2_1.5-5psi_0.1Hz_pulse10_20261204_135402",
           "circle_1.5-5psi_0.1Hz_20261204_145644", "s1_wave_1.5-5psi_0.1Hz_20261204_151246"}
SOURCES = [("robot", "mujoco", "robot"), ("MuJoCo cmd", "mujoco", "command_tip"), ("SOFA cmd", "sofa", "command_tip"),
           ("MuJoCo meas", "mujoco", "measured_tip"), ("SOFA meas", "sofa", "measured_tip")]
COL = {"robot": "k", "MuJoCo cmd": "#d95f02", "SOFA cmd": "#7570b3", "MuJoCo meas": "#1b9e77", "SOFA meas": "#e7298a"}


def cycles(x, start, ncyc=20):
    return np.stack([x[start + k * N: start + (k + 1) * N] for k in range(ncyc)])   # (20, N, 3)


def harmonic_power(x):
    x = x - x.mean(0)
    p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(1)
    f = np.fft.rfftfreq(len(x), 1 / HZ)
    h = np.isclose((f / 0.1) % 1, 0, atol=1e-6) | np.isclose((f / 0.1) % 1, 1, atol=1e-6)
    half = np.isclose((f / 0.05) % 2, 1, atol=1e-6)
    return float(p[h][1:].sum() / p[1:].sum()), float(p[half].sum() / p[1:].sum())


def swing(c):
    c = c - c.mean(0)
    u = np.linalg.svd(c, full_matrices=False)[2][0]
    return float(np.ptp(c @ u))


def metrics(x, start, pulse):
    cy = cycles(x, start)
    keep = [k for k in range(4, 18) if pulse is None or not (pulse - 1 <= k <= pulse + 1)]
    mean = cy[keep].mean(0)
    rms = lambda a: float(np.sqrt(np.mean(np.sum(a ** 2, -1))))
    shape = lambda c: c - c.mean(0)
    m = dict(mean=mean, swing_mm=swing(mean), swing_xy_mm=swing(mean[:, :2]),
             offset_mm=mean.mean(0).tolist(),
             late_closure_mm=float(np.mean([rms(cy[k + 1] - cy[k]) for k in range(14, 18)])),
             cycle3_shape_err_mm=rms(shape(cy[2]) - shape(mean)),
             creep_mm=float(np.linalg.norm(cy[17].mean(0) - cy[4].mean(0))))
    m["harmonic_frac"], m["half_harmonic_frac"] = harmonic_power(cy[4:18].reshape(-1, 3))
    if pulse is not None:
        pre = cy[4:pulse - 1].mean(0)
        m["pulse_dev_mm"] = [rms(shape(cy[k]) - shape(pre)) for k in range(pulse - 1, min(pulse + 4, 20))]
        m["pulse_offset_mm"] = [float(np.linalg.norm(cy[k].mean(0) - pre.mean(0))) for k in range(pulse - 1, min(pulse + 4, 20))]
    return m


def main():
    stems = sorted({p.name.split("__", 1)[1][:-4] for p in TR.glob("*.npz")})
    rows, means = [], {}
    for stem in stems:
        d = {e: np.load(TR / f"{e}__{stem}.npz") for e in ("mujoco", "sofa")}
        ph = d["mujoco"]["phase"]
        start = int(np.argmax(np.isin(ph, (1, 2))))
        pulse = 10 if "pulse10" in stem else None
        row = dict(stem=stem, flagged=stem in FLAGGED, pmax=float(re.search(r"1\.5-(\d)psi", stem).group(1)),
                   pattern=stem.split("_1.5")[0])
        rob = None
        for name, eng, key in SOURCES:
            m = metrics(d[eng][key], start, pulse)
            means[(stem, name)] = m.pop("mean")
            if name == "robot":
                rob = means[(stem, name)]
            else:
                s = means[(stem, name)]
                c, rc = s - s.mean(0), rob - rob.mean(0)
                m["abs_rmse_mm"] = float(np.sqrt(np.mean(np.sum((s - rob) ** 2, -1))))
                m["shape_rmse_mm"] = float(np.sqrt(np.mean(np.sum((c - rc) ** 2, -1))))
                m["shape_r2"] = float(1 - np.sum((c - rc) ** 2) / np.sum(rc ** 2))
                m["swing_ratio"] = m["swing_mm"] / row["robot"]["swing_mm"]
                drive = slice(start, start + 20 * N)
                m["full_rmse_mm"] = float(np.sqrt(np.nanmean(np.sum((d[eng][key][drive] - d["mujoco"]["robot"][drive]) ** 2, -1))))
            row[name] = m
        mj, so = d["mujoco"], d["sofa"]
        row["engine_gap_mm"] = {k: float(np.max(np.abs(mj[k] - so[k]))) for k in ("command_tip", "measured_tip")}
        # pressure model: late-cycle trough/peak of predicted vs measured raw sensor pressure
        late = slice(start + 14 * N, start + 18 * N)
        row["p_meas_min"] = mj["measured"][late].min(0).round(2).tolist()
        row["p_meas_max"] = mj["measured"][late].max(0).round(2).tolist()
        row["p_sim_min"] = mj["command_pressure"][late].min(0).round(2).tolist()
        row["p_sim_max"] = mj["command_pressure"][late].max(0).round(2).tolist()
        rows.append(row)
    (OUT / "sim_results.json").write_text(json.dumps(rows, indent=1))
    figures(rows, means)
    table(rows)


def table(rows):
    names = [s[0] for s in SOURCES[1:]]
    lines = ["| run | robot swing | " + " | ".join(f"{n} swing ratio / shape R²" for n in names) + " |",
             "|---|---|" + "---|" * len(names)]
    for r in rows:
        cells = [f"{r[n]['swing_ratio']:.2f} / {r[n]['shape_r2']:.2f}" for n in names]
        lines.append(f"| {r['stem'][:-16]}{' (flag)' if r['flagged'] else ''} | {r['robot']['swing_mm']:.1f} | " + " | ".join(cells) + " |")
    (OUT / "sim_table.md").write_text("\n".join(lines) + "\n")


def figures(rows, means):
    sel = [r for r in rows if r["pattern"].startswith("line") and r["pmax"] == 9 and "pulse" not in r["stem"]]
    sel += [r for r in rows if r["pattern"] in ("circle", "circle_reverse", "figure_eight") and "pulse" not in r["stem"]
            and not r["flagged"]]
    fig, ax = plt.subplots(2, len(sel), figsize=(3.1 * len(sel), 6.2))
    for i, r in enumerate(sel):
        for name, _, _ in SOURCES:
            if name.startswith("SOFA"):
                continue                                    # identical to MuJoCo to <1e-6 mm
            m = means[(r["stem"], name)]
            ls = "-" if name == "robot" else ("--" if "cmd" in name else ":")
            ax[0, i].plot(*np.vstack([m, m[:1]])[:, :2].T, ls, color=COL[name], lw=2 if name == "robot" else 1.5,
                          label=name.replace("MuJoCo", "sim"))
            ax[1, i].plot(np.arange(N) / HZ, m[:, 2], ls, color=COL[name], lw=2 if name == "robot" else 1.5)
        ax[0, i].set_title(r["stem"].split("_0.1Hz")[0].replace("_1.5-", " ") , fontsize=9)
        ax[0, i].set_aspect("equal", "datalim")
        ax[0, i].set_xlabel("x (mm)")
        ax[1, i].set_xlabel("time in cycle (s)")
    ax[0, 0].set_ylabel("y (mm)")
    ax[1, 0].set_ylabel("z (mm)")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Mean steady loop: robot vs calibrated sim (MuJoCo shown; SOFA identical)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_sim_1_loops.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lines = [r for r in rows if r["pattern"].startswith("line") and "pulse" not in r["stem"]]
    for seg, c in zip("1234", ("#1b9e77", "#d95f02", "#7570b3", "#e7298a")):
        rr = sorted([r for r in lines if r["pattern"] == f"line_S{seg}"], key=lambda r: r["pmax"])
        p = [r["pmax"] for r in rr]
        for j, (name, ls) in enumerate((("robot", "-o"), ("MuJoCo cmd", "--s"), ("MuJoCo meas", ":^"))):
            ax[0].plot(p, [r[name]["swing_mm"] for r in rr], ls, color=c, label=f"S{seg}" if j == 0 else None)
            ax[1].plot(p, [r[name]["swing_mm"] / (q - 1.5) for r, q in zip(rr, p)], ls, color=c)
    ax[0].set_ylabel("loop swing, 3D principal axis (mm)")
    ax[1].set_ylabel("swing per commanded psi (mm/psi)")
    for a in ax:
        a.set_xlabel("commanded max pressure (psi)")
    ax[0].legend(title="solid robot, dashed sim cmd, dotted sim meas", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sim_2_gain.png", dpi=130)
    plt.close(fig)

    pul = [r for r in rows if "pulse" in r["stem"] and not r["flagged"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ("robot", "MuJoCo cmd", "MuJoCo meas"):
        dev = np.array([r[name]["pulse_dev_mm"] for r in pul])
        ax.plot(range(dev.shape[1]), dev.T, color=COL[name], alpha=.35, lw=1)
        ax.plot(range(dev.shape[1]), np.median(dev, 0), "o-", color=COL[name], lw=2.5, label=f"{name} (median)")
    ax.set_xticks(range(5), ["pulse cycle", "+1", "+2", "+3", "+4"])
    ax.set_ylabel("loop-shape deviation from pre-pulse loop (mm)")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_sim_3_pulse.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
