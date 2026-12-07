"""Extra explanatory figures for the simulation deck (robot vs November sim vs December refit)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import calibrate_december as CD  # noqa: E402

HZ, N = 20, 200
OLD, NEW = HERE / "traces", HERE / "refit" / "traces"
OUT = HERE / "refit"
C_ROB, C_OLD, C_NEW, C_SOFA = "k", "#aaaaaa", "#8C1D40", "#1b9e77"
PHASE_COL = {0: "#e8f0fb", 3: "#fdf1dc", 4: "#eeeeee"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(folder, engine, stem):
    return np.load(folder / f"{engine}__{stem}.npz")


def start_of(d):
    return int(np.argmax(np.isin(d["phase"], (1, 2))))


def cyc(x, s):
    return np.stack([x[s + k * N: s + (k + 1) * N] for k in range(20)])


def label(stem):
    return stem.split("_0.1Hz")[0].replace("_1.5-", " ").replace("psi", " psi").replace("_", " ")


def shade(ax, d):
    t, ph = d["t"], d["phase"]
    for code, col in PHASE_COL.items():
        m = ph == code
        if m.any():
            ax.axvspan(t[m][0], t[m][-1], color=col, lw=0, zorder=0)


STEMS = sorted({p.name.split("__", 1)[1][:-4] for p in NEW.glob("mujoco__*.npz")})
OLDR = {r["stem"]: r for r in json.load(open(HERE / "sim_results.json"))}
NEWR = {r["stem"]: r for r in json.load(open(OUT / "sim_results.json"))}

# 5. one run end to end ----------------------------------------------------------
stem = "line_S2_1.5-7psi_0.1Hz_20261204_135803"
o, n = load(OLD, "mujoco", stem), load(NEW, "mujoco", stem)
fig, ax = plt.subplots(4, 1, figsize=(12, 4.9), sharex=True)
shade(ax[0], n)
ax[0].plot(n["t"], n["command"][:, 5], color="#d95f02", lw=1, label="commanded (regulator 6, S2)")
ax[0].plot(n["t"], n["measured"][:, 5], color="k", lw=1, label="measured sensor")
ax[0].plot(n["t"], n["command_pressure"][:, 5], color=C_NEW, lw=1, ls="--", label="sim predicted (Dec refit)")
ax[0].set_ylabel("pressure (psi)")
for i, a in enumerate(ax[1:]):
    shade(a, n)
    a.plot(n["t"], n["robot"][:, i], color=C_ROB, lw=1.3, label="robot")
    a.plot(o["t"], o["command_tip"][:, i], color=C_OLD, lw=1, label="sim, Nov calibration")
    a.plot(n["t"], n["command_tip"][:, i], color=C_NEW, lw=1, label="sim, Dec refit")
    a.set_ylabel(f"tip {'xyz'[i]} (mm)")
ax[-1].set_xlabel("time (s)")
for x, txt in ((2, "baseline"), (120, "drive: 20 cycles of 10 s"), (n["t"][n["phase"] == 3][0] + 1, "ramp\ndown"),
               (n["t"][n["phase"] == 4][0] + 4, "\n\nrest")):
    ax[0].text(x, ax[0].get_ylim()[1] * .92, txt, fontsize=8, color="#555555", va="top")
h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax[1].get_legend_handles_labels()
fig.legend(h0 + h1, ["pressure: " + x for x in l0] + ["tip: " + x for x in l1], loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, .9))
fig.savefig(OUT / "fig_sim_5_one_run.png", dpi=150)
plt.close(fig)

# 6. held-out gallery ---------------------------------------------------------------
test = sorted(CD.TEST)
fig, ax = plt.subplots(2, len(test), figsize=(16, 4.8))
for i, stem in enumerate(test):
    o, n = load(OLD, "mujoco", stem), load(NEW, "mujoco", stem)
    s = start_of(n)
    keep = list(range(4, 18))
    for d, key, col, lw, lab in ((n, "robot", C_ROB, 2, "robot"), (o, "command_tip", C_OLD, 1.2, "sim, Nov"),
                                 (n, "command_tip", C_NEW, 1.5, "sim, Dec refit")):
        m = cyc(d[key], s)[keep].mean(0)
        ax[0, i].plot(*np.vstack([m, m[:1]])[:, :2].T, color=col, lw=lw, label=lab)
        ax[1, i].plot(np.arange(N) / HZ, m[:, 2], color=col, lw=lw)
    r = NEWR[stem]["MuJoCo cmd"]
    ax[0, i].set_title(f"{label(stem)}\nR² {r['shape_r2']:.2f}, swing {r['swing_ratio']:.2f}×", fontsize=9)
    ax[0, i].set_aspect("equal", "datalim")
    ax[0, i].set_xlabel("x (mm)")
    ax[1, i].set_xlabel("time in cycle (s)")
ax[0, 0].set_ylabel("y (mm)")
ax[1, 0].set_ylabel("z (mm)")
ax[0, 0].legend(fontsize=7)
fig.suptitle("All 7 held-out runs: mean steady loop (top: seen from above, bottom: height over one cycle). Titles: Dec refit scores.", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_sim_6_heldout_gallery.png", dpi=150)
plt.close(fig)

# 7. scoreboard ---------------------------------------------------------------------
order = sorted(STEMS, key=lambda s: (s in CD.FLAGGED, s in CD.TEST, label(s)))
fig, ax = plt.subplots(figsize=(12, 4.6))
x = np.arange(len(order))
oldv = np.clip([OLDR[s]["MuJoCo cmd"]["shape_r2"] for s in order], -1.5, 1)
newv = np.clip([NEWR[s]["MuJoCo cmd"]["shape_r2"] for s in order], -1.5, 1)
ax.bar(x - .2, oldv, .4, color=C_OLD, label="Nov calibration")
ax.bar(x + .2, newv, .4, color=C_NEW, label="Dec refit")
names = [label(s).replace(" psi", "") + (" +pulse" if "pulse" in s else "") for s in order]
ax.set_xticks(x, names, rotation=55, ha="right", fontsize=8.5)
for t, s in zip(ax.get_xticklabels(), order):
    t.set_color("#8C1D40" if s in CD.TEST else ("#999999" if s in CD.FLAGGED else "k"))
    t.set_fontweight("bold" if s in CD.TEST else "normal")
ax.axhline(0, color="k", lw=.6)
ax.axhline(1, color="k", lw=.6, ls=":")
nt, nh = sum(s not in CD.TEST and s not in CD.FLAGGED for s in order), len(CD.TEST)
ax.axvspan(nt - .5, nt + nh - .5, color="#f6e9ee", zorder=0)
ax.text(nt + nh / 2 - .5, -1.35, "HELD OUT", ha="center", color="#8C1D40", fontweight="bold")
ax.text(nt + nh + 1.5, -1.35, "FLAGGED", ha="center", color="#999999", fontweight="bold")
ax.text(nt / 2, -1.35, "FITTED", ha="center", color="k", fontweight="bold")
ax.set_ylim(-1.55, 1.08)
ax.set_xlim(-.7, len(order) - .3)
ax.set_ylabel("loop-shape R² vs robot\n(1 = perfect; clipped at −1.5)")
ax.legend(loc="lower left", bbox_to_anchor=(0, .12), fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig_sim_7_scoreboard.png", dpi=150)
plt.close(fig)

# 8. pressure model ---------------------------------------------------------------
stem = "circle_1.5-9psi_0.1Hz_20261204_152035"
o, n = load(OLD, "mujoco", stem), load(NEW, "mujoco", stem)
s = start_of(n)
fig, ax = plt.subplots(1, 4, figsize=(12, 3.3), sharey=True)
tt = np.arange(2 * N) / HZ
for i, (ch, name) in enumerate(((0, "S1 (regulator 1)"), (5, "S2 (regulator 6)"), (6, "S3 (regulator 7)"), (7, "S4 (regulator 8)"))):
    seg = slice(s + 15 * N, s + 17 * N)
    ax[i].plot(tt, n["command"][seg, ch], color="#d95f02", lw=1, ls=":", label="commanded")
    ax[i].plot(tt, n["measured"][seg, ch], color=C_ROB, lw=1.8, label="measured on robot")
    ax[i].plot(tt, o["command_pressure"][seg, ch], color=C_OLD, lw=1.4, label="sim, Nov calibration")
    ax[i].plot(tt, n["command_pressure"][seg, ch], color=C_NEW, lw=1.4, ls="--", label="sim, Dec refit")
    ax[i].set_title(name)
    ax[i].set_xlabel("time (s), cycles 16–17")
ax[0].set_ylabel("pressure (psi)")
ax[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Why the November calibration failed: its pressure model is too low for S2–S4 (circle, 1.5–9 psi)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_sim_8_pressure.png", dpi=150)
plt.close(fig)

# 9. settling and creep -------------------------------------------------------------
runs = [s for s in STEMS if s not in CD.FLAGGED and "pulse" not in s]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for key, col, lab, eng in (("robot", C_ROB, "robot", "mujoco"), ("command_tip", C_NEW, "MuJoCo, Dec refit", "mujoco"),
                           ("command_tip", C_SOFA, "SOFA, Dec refit", "sofa")):
    errs, drift = [], []
    for stem in runs:
        d = load(NEW, eng, stem)
        c = cyc(d[key], start_of(d))
        final = c[14:18].mean(0)
        sh = lambda a: a - a.mean(0)
        errs.append([np.sqrt(np.mean(np.sum((sh(c[k]) - sh(final)) ** 2, -1))) for k in range(20)])
        drift.append([np.linalg.norm(c[k].mean(0) - c[4].mean(0)) for k in range(20)])
    errs, drift = np.array(errs), np.array(drift)
    k = np.arange(1, 21)
    sofa = eng == "sofa"
    if not sofa:
        ax[0].plot(k, errs.T, color=col, alpha=.15, lw=.8)
        ax[1].plot(k[4:], drift[:, 4:].T, color=col, alpha=.15, lw=.8)
    st = dict(ls="--", marker="x", lw=1.5, ms=5) if sofa else dict(ls="-", marker="o", lw=2.5, ms=3)
    ax[0].plot(k, np.median(errs, 0), color=col, label=f"{lab} (median of {len(runs)} runs)", **st)
    ax[1].plot(k[4:], np.median(drift[:, 4:], 0), color=col, label=lab, **st)
ax[0].set_yscale("log")
ax[0].set_xlabel("cycle number")
ax[0].set_ylabel("loop-shape distance from final loop (mm)")
ax[0].set_title("Settling: how fast each cycle reaches the final loop shape")
ax[0].legend(fontsize=8)
ax[1].set_xlabel("cycle number")
ax[1].set_ylabel("loop-centre shift since cycle 5 (mm)")
ax[1].set_title("Creep: slow drift of the loop centre")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_sim_9_settling_creep.png", dpi=150)
plt.close(fig)

# 10. spectrum ---------------------------------------------------------------------
stem = "circle_1.5-9psi_0.1Hz_20261204_152035"
d = load(NEW, "mujoco", stem)
s = start_of(d)
fig, ax = plt.subplots(figsize=(10, 3.6))
for key, col, lab in (("robot", C_ROB, "robot"), ("command_tip", C_NEW, "sim, Dec refit")):
    x = d[key][s + 4 * N: s + 18 * N]
    x = x - x.mean(0)
    p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(1)
    f = np.fft.rfftfreq(len(x), 1 / HZ)
    ax.semilogy(f, p / p[1:].sum(), color=col, lw=1.2, label=lab)
for h in range(1, 10):
    ax.axvline(.1 * h, color="#cccccc", lw=.6, zorder=0)
ax.axvline(.05, color="#d95f02", lw=1, ls="--", zorder=0)
ax.text(.055, 1e-8, "half the drive frequency:\nperiod doubling would show here", fontsize=8, color="#d95f02", va="top")
ax.set_xlim(0, .9)
ax.set_ylim(1e-10, 3)
ax.set_xlabel("frequency (Hz); grey lines = drive frequency 0.1 Hz and its harmonics")
ax.set_ylabel("share of tip motion power")
ax.set_title("Spectrum of the tip motion, cycles 5–18 (circle, 1.5–9 psi): energy only at the drive and its harmonics", fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "fig_sim_10_spectrum.png", dpi=150)
plt.close(fig)

# 11. MuJoCo vs SOFA ----------------------------------------------------------------
stem = "circle_1.5-9psi_0.1Hz_20261204_152035"
m, so = load(NEW, "mujoco", stem), load(NEW, "sofa", stem)
fig, ax = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True)
ax[0].plot(m["t"], m["command_tip"][:, 1], color=C_NEW, lw=2.5, label="MuJoCo")
ax[0].plot(so["t"], so["command_tip"][:, 1], color=C_SOFA, lw=1, ls="--", label="SOFA")
ax[0].set_ylabel("tip y (mm)")
ax[0].legend(loc="upper right")
ax[1].plot(m["t"], 1000 * np.linalg.norm(m["command_tip"] - so["command_tip"], axis=1), color="k", lw=.8)
ax[1].set_ylabel("|MuJoCo − SOFA| (µm)")
ax[1].set_xlabel("time (s)")
fig.suptitle("MuJoCo and SOFA on the same drive (circle, 1.5–9 psi, Dec refit): the curves lie on top of each other", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_sim_11_engines.png", dpi=150)
plt.close(fig)

# 12. MuJoCo vs SOFA, per run, every metric ---------------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(13, 3.5))
for a, (k, name) in zip(ax, (("shape_r2", "loop-shape R²"), ("swing_ratio", "swing ratio (sim / robot)"),
                              ("abs_rmse_mm", "mean-loop error (mm)"), ("creep_mm", "loop-centre drift, cycles 5–18 (mm)"))):
    for R, col, lab in ((OLDR, C_OLD, "Nov calibration"), (NEWR, C_NEW, "Dec refit")):
        xs = np.array([R[s]["MuJoCo cmd"][k] for s in STEMS]); ys = np.array([R[s]["SOFA cmd"][k] for s in STEMS])
        if k == "shape_r2":
            xs, ys = np.clip(xs, -1.5, 1), np.clip(ys, -1.5, 1)
        a.scatter(xs, ys, s=22, color=col, label=lab, edgecolor="white", lw=.5, zorder=3)
    lo, hi = a.get_xlim()
    a.plot([lo, hi], [lo, hi], color="k", lw=.7, ls=":", zorder=1)
    a.set_xlabel(f"MuJoCo: {name}")
    a.set_ylabel(f"SOFA: {name}")
ax[0].legend(fontsize=8)
fig.suptitle("Every run scored in both engines: each dot is one of the 30 runs; on the dotted line = identical score", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_sim_12_engines_per_run.png", dpi=150)
plt.close(fig)

# 13. SOFA held-out gallery --------------------------------------------------------------
fig, ax = plt.subplots(2, len(test), figsize=(16, 4.8))
for i, stem in enumerate(test):
    o, n = load(OLD, "sofa", stem), load(NEW, "sofa", stem)
    s = start_of(n)
    for d, key, col, lw, lab in ((n, "robot", C_ROB, 2, "robot"), (o, "command_tip", C_OLD, 1.2, "SOFA, Nov"),
                                 (n, "command_tip", C_SOFA, 1.5, "SOFA, Dec refit")):
        m = cyc(d[key], s)[4:18].mean(0)
        ax[0, i].plot(*np.vstack([m, m[:1]])[:, :2].T, color=col, lw=lw, label=lab)
        ax[1, i].plot(np.arange(N) / HZ, m[:, 2], color=col, lw=lw)
    r = NEWR[stem]["SOFA cmd"]
    ax[0, i].set_title(f"{label(stem)}\nR² {r['shape_r2']:.2f}, swing {r['swing_ratio']:.2f}×", fontsize=9)
    ax[0, i].set_aspect("equal", "datalim")
    ax[0, i].set_xlabel("x (mm)")
    ax[1, i].set_xlabel("time in cycle (s)")
ax[0, 0].set_ylabel("y (mm)")
ax[1, 0].set_ylabel("z (mm)")
ax[0, 0].legend(fontsize=7)
fig.suptitle("SOFA, all 7 held-out runs: mean steady loop (top: from above, bottom: height over one cycle). Titles: SOFA Dec refit scores.", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_sim_13_sofa_heldout.png", dpi=150)
plt.close(fig)
print("figures written")
