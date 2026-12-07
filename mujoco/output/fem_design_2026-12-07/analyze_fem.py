"""Limit-cycle metrics and figures for the SOFA FEM design sweep (traces/*.npz)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ORDER = ["baseline", "soft_E0.5", "stiff_E2", "short_L0.8", "long_L1.2", "heavy_tip_x3",
         "fast_valve_tau0.3", "slow_valve_tau1.2", "damped_x10", "nu0.49"]
LABEL = {"baseline": "Baseline", "soft_E0.5": "Softer (E ×0.5)", "stiff_E2": "Stiffer (E ×2)",
         "short_L0.8": "Shorter (L ×0.8)", "long_L1.2": "Longer (L ×1.2)",
         "heavy_tip_x3": "Tip mass ×3", "fast_valve_tau0.3": "Faster valves (τ 0.3 s)",
         "slow_valve_tau1.2": "Slower valves (τ 1.2 s)", "damped_x10": "Damping ×10",
         "nu0.49": "Poisson 0.49"}
# runs whose tip sits on a hard stop for >20% of the steady cycle (pouch volume-growth cap reached)
SAT = {"soft_E0.5__line_S2_5psi", "soft_E0.5__line_S2_9psi", "soft_E0.5__circle_5psi"}


def cycles(d):
    t, f, ramp = d["t"], float(d["freq"]), float(d["ramp"])
    P = 1 / f
    n = int(round((t[-1] - ramp) / P + 1e-6))
    out = []
    for k in range(n):
        m = (t > ramp + k * P + 1e-9) & (t <= ramp + (k + 1) * P + 1e-9)
        out.append(m)
    return out


def metrics(d):
    cyc = cycles(d)
    tip, cmd = d["tip"], d["command"]
    last = tip[cyc[-1]]
    xy = last[:, :2]
    c = xy.mean(0)
    w, v = np.linalg.eigh(np.cov((xy - c).T))
    major, minor = v[:, 1], v[:, 0]
    pm, pn = (xy - c) @ major, (xy - c) @ minor
    swing = np.ptp(pm)
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    dp = float(d["pmax"] - d["pmin"])
    # phase lag of the tip along its major axis against the driven-column command, at the drive frequency
    driven = np.argmax(np.ptp(cmd[cyc[-1]], axis=0))
    u = cmd[cyc[-1], driven] - cmd[cyc[-1], driven].mean()
    s = pm if np.corrcoef(pm, u)[0, 1] >= 0 else -pm
    Fu, Fs = np.fft.rfft(u), np.fft.rfft(s - s.mean())
    lag = float(np.degrees(np.angle(Fu[1]) - np.angle(Fs[1])) % 360)
    lag = lag - 360 if lag > 180 else lag
    harm2 = float(abs(Fs[2]) / abs(Fs[1]))
    # settling: first full cycle after the ramp versus the last, and the last two cycles
    first = tip[cyc[0]]
    settle = float(np.max(np.linalg.norm(first - last, axis=1)))
    closure = float(np.max(np.linalg.norm(tip[cyc[-2]] - last, axis=1)))
    return dict(swing_mm=float(swing), gain_mm_per_psi=float(swing / dp), opening=float(np.ptp(pn) / swing),
                area_mm2=float(area), lag_deg=lag, harmonic2=harm2, settle_mm=settle, closure_mm=closure,
                centre_mm=[float(c[0]), float(c[1]), float(last[:, 2].mean())],
                peak_pressure_psi=float(d["pressure"][cyc[-1]].max()))


def main():
    runs = {}
    for f in sorted((HERE / "traces").glob("*.npz")):
        d = dict(np.load(f))
        runs[f.stem] = (d, metrics(d))
    res = {k: m for k, (d, m) in runs.items()}
    (HERE / "fem_results.json").write_text(json.dumps(res, indent=1))

    # table
    rows = ["| Design | Pattern | Swing mm | mm/psi | Opening | Lag ° | 2nd harm | Settle mm | Closure mm | Axial z mm |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for des in ORDER:
        for pat in ["line_S2_5psi", "line_S2_9psi", "circle_5psi", "figure_eight_5psi"]:
            k = f"{des}__{pat}"
            if k in res:
                m = res[k]
                rows.append(f"| {LABEL[des]} | {pat} | {m['swing_mm']:.1f} | {m['gain_mm_per_psi']:.2f} | "
                            f"{m['opening']:.3f} | {m['lag_deg']:.1f} | {m['harmonic2']:.3f} | {m['settle_mm']:.2f} | "
                            f"{m['closure_mm']:.3f} | {m['centre_mm'][2]:.1f} |")
    (HERE / "fem_table.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))

    des_present = [d for d in ORDER if f"{d}__line_S2_5psi" in res]
    cols = plt.cm.tab10(np.linspace(0, 1, 10))

    # fig 1: lines as tip bend vs command pressure (hysteresis view); circle from above
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    for ax, p in zip(axs[:2], ["line_S2_5psi", "line_S2_9psi"]):
        for i, des in enumerate(ORDER):
            k = f"{des}__{p}"
            if k not in runs:
                continue
            d = runs[k][0]
            m = cycles(d)[-1]
            ax.plot(d["command"][m, 1], np.linalg.norm(d["tip"][m, :2], axis=1), color=cols[i],
                    lw=2.4 if des == "baseline" else 1.2, ls=":" if k in SAT else "-",
                    label=LABEL[des] + (" (saturated)" if k in SAT else ""), zorder=3 if des == "baseline" else 2)
        ax.set_title(p.replace("_", " ") + ": tip bend vs command", fontsize=12)
        ax.set_xlabel("command, column B (psi)"); ax.set_ylabel("tip bend |xy| (mm)"); ax.grid(alpha=.3)
    ax = axs[2]
    for i, des in enumerate(ORDER):
        k = f"{des}__circle_5psi"
        if k not in runs:
            continue
        d = runs[k][0]
        last = d["tip"][cycles(d)[-1]]
        ax.plot(last[:, 0], last[:, 1], color=cols[i], lw=2.4 if des == "baseline" else 1.2, ls=":" if k in SAT else "-",
                label=LABEL[des] + (" (saturated)" if k in SAT else ""))
    ax.set_title("circle 5 psi, from above", fontsize=12)
    ax.set_aspect("equal", "datalim"); ax.grid(alpha=.3); ax.set_xlabel("tip x (mm)"); ax.set_ylabel("tip y (mm)")
    ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, .5))
    fig.suptitle("SOFA FEM: steady limit cycle (last cycle) for each design", fontsize=13)
    fig.tight_layout(); fig.savefig(HERE / "fig_fem_1_loops.png", dpi=150); plt.close(fig)

    # fig 2: metric bars relative to baseline (line_S2 5 psi, plus circle opening)
    specs = [("line_S2_5psi", "gain_mm_per_psi", "Swing per psi (line S2, 5 psi)", "mm/psi"),
             ("line_S2_5psi", "lag_deg", "Phase lag behind command", "degrees"),
             ("line_S2_9psi", "closure_mm", "Last two cycles apart (line S2, 9 psi)", "mm"),
             ("line_S2_5psi", "settle_mm", "First cycle vs steady cycle", "mm"),
             ("circle_5psi", "swing_mm", "Circle size (major axis)", "mm"),
             ("line_S2_9psi", "gain_mm_per_psi", "Swing per psi (line S2, 9 psi)", "mm/psi")]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, (p, key, title, unit) in zip(axs.flat, specs):
        names = [d for d in ORDER if f"{d}__{p}" in res]
        vals = [res[f"{d}__{p}"][key] for d in names]
        bars = ax.barh(range(len(names)), vals, color=[cols[ORDER.index(d)] for d in names])
        for b, d in zip(bars, names):
            if f"{d}__{p}" in SAT:
                b.set_hatch("///"); b.set_alpha(.35)
        if "baseline" in names:
            ax.axvline(vals[names.index("baseline")], color="k", ls="--", lw=1)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([LABEL[d] for d in names], fontsize=9)
        ax.invert_yaxis(); ax.set_title(title, fontsize=11); ax.set_xlabel(unit); ax.grid(axis="x", alpha=.3)
        for j, v in enumerate(vals):
            sat = " (saturated)" if f"{names[j]}__{p}" in SAT else ""
            ax.text(v, j, (f" {v:.2f}" if abs(v) < 100 else f" {v:.0f}") + sat, va="center", fontsize=8)
    fig.suptitle("SOFA FEM design sweep (dashed = baseline; hatched = tip hit the pouch-growth cap). Unfitted FEM: read relative changes only.",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(HERE / "fig_fem_2_metrics.png", dpi=150); plt.close(fig)

    # fig 3: time traces of line_S2 5 psi along the bend axis for a few contrasting designs
    pick = [d for d in ["baseline", "soft_E0.5", "stiff_E2", "slow_valve_tau1.2", "fast_valve_tau0.3"]
            if f"{d}__line_S2_5psi" in runs]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for des in pick:
        d = runs[f"{des}__line_S2_5psi"][0]
        ax.plot(d["t"], np.linalg.norm(d["tip"][:, :2], axis=1), color=cols[ORDER.index(des)], label=LABEL[des])
    if pick:
        d = runs[f"{pick[0]}__line_S2_5psi"][0]
        ax2 = ax.twinx(); ax2.plot(d["t"], d["command"][:, 1], color="0.6", ls=":", label="command (psi)")
        ax2.set_ylabel("command, column B (psi)", color="0.4")
    ax.set_xlabel("time (s)"); ax.set_ylabel("tip bend |xy| (mm)"); ax.grid(alpha=.3)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_title("Line S2, 5 psi: tip bend over time (5 s ramp, then 0.1 Hz cycles)")
    fig.tight_layout(); fig.savefig(HERE / "fig_fem_3_traces.png", dpi=150); plt.close(fig)
    heatmap(res)


def heatmap(res):
    cols_ = [("line_S2_5psi", "gain_mm_per_psi", "Swing/psi\nline 5 psi", "pct"),
             ("line_S2_9psi", "gain_mm_per_psi", "Swing/psi\nline 9 psi", "pct"),
             ("circle_5psi", "swing_mm", "Circle size\n5 psi", "pct"),
             ("line_S2_5psi", "lag_deg", "Lag, line\n(deg change)", "abs"),
             ("circle_5psi", "lag_deg", "Lag, circle\n(deg change)", "abs"),
             ("line_S2_9psi", "closure_mm", "Cycle-to-cycle\nclosure 9 psi (mm)", "raw")]
    des = [d for d in ORDER if d != "baseline"]
    M = np.full((len(des), len(cols_)), np.nan); txt = [[""] * len(cols_) for _ in des]
    for i, d in enumerate(des):
        for j, (p, k, _, mode) in enumerate(cols_):
            key, b = f"{d}__{p}", res[f"baseline__{p}"][k]
            v = res[key][k]
            if mode == "pct":
                M[i, j] = 100 * (v / b - 1); txt[i][j] = f"{M[i, j]:+.0f}%"
            elif mode == "abs":
                M[i, j] = v - b; txt[i][j] = f"{M[i, j]:+.0f}°"
            else:
                M[i, j] = 0; txt[i][j] = f"{v:.3f}"
            if key in SAT:
                M[i, j] = np.nan; txt[i][j] += "\nsaturated"
    fig, ax = plt.subplots(figsize=(12, 6.2))
    show = np.clip(np.where(np.isnan(M), 0, M) / np.array([100, 100, 100, 40, 40, 1]), -1.5, 1.5)
    show[:, -1] = np.nan
    ax.imshow(show, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    for i in range(len(des)):
        for j in range(len(cols_)):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=9.5)
    ax.set_xticks(range(len(cols_))); ax.set_xticklabels([c[2] for c in cols_], fontsize=10)
    ax.set_yticks(range(len(des))); ax.set_yticklabels([LABEL[d] for d in des], fontsize=10)
    ax.xaxis.tick_top()
    b = res["baseline__line_S2_5psi"]; c = res["baseline__circle_5psi"]
    ax.set_title(f"Change vs baseline (baseline: line 5 psi {b['gain_mm_per_psi']:.2f} mm/psi, lag {b['lag_deg']:.0f}°; "
                 f"circle {c['swing_mm']:.1f} mm, lag {c['lag_deg']:.0f}°). Red = more, blue = less.", fontsize=10.5, pad=40)
    fig.tight_layout(); fig.savefig(HERE / "fig_fem_4_heatmap.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
