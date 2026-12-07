"""In-depth analysis of the 2026-12-04 robot limit-cycle runs.

    cd mujoco && .venv/bin/python output/limit_cycle_analysis_2026-12-04/analyze_all.py

Writes results.json and fig_*.png next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_limit_cycle as A  # noqa: E402
import robot_limit_cycle as R  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = ROOT / "data" / "limit_cycle_runs"
F, T = 0.1, 10.0
GAIN, OFF = R.load_sensor_cal(R.DEFAULT_SENSOR_CAL)
SEGCH = {1: [0, 1, 2, 3, 4], 2: [5], 3: [6], 4: [7]}
COL = {1: "#1b9e77", 2: "#d95f02", 3: "#7570b3", 4: "#e7298a"}
# best run per condition (frozen 131702, aborted runs, the 5-cycle trial and the stalled 133543 repeat excluded)
RUNS = {
    ("line", 3, 5, None): "line_S3_1.5-5psi_0.1Hz_20261204_123720",
    ("line", 3, 5, 3): "line_S3_1.5-5psi_0.1Hz_pulse10_20261204_124320",
    ("line", 3, 5, 2): "line_S3_1.5-5psi_0.1Hz_pulse10_20261204_132730",
    ("line", 3, 7, None): "line_S3_1.5-7psi_0.1Hz_20261204_125147",
    ("line", 3, 9, None): "line_S3_1.5-9psi_0.1Hz_20261204_125651",
    ("line", 3, 9, 3): "line_S3_1.5-9psi_0.1Hz_pulse10_20261204_130048",
    ("line", 2, 5, None): "line_S2_1.5-5psi_0.1Hz_20261204_134954",
    ("line", 2, 5, 2): "line_S2_1.5-5psi_0.1Hz_pulse10_20261204_135402",
    ("line", 2, 7, None): "line_S2_1.5-7psi_0.1Hz_20261204_135803",
    ("line", 2, 9, None): "line_S2_1.5-9psi_0.1Hz_20261204_140504",
    ("line", 2, 9, 2): "line_S2_1.5-9psi_0.1Hz_pulse10_20261204_140857",
    ("line", 4, 5, None): "line_S4_1.5-5psi_0.1Hz_20261204_141246",
    ("line", 4, 5, 4): "line_S4_1.5-5psi_0.1Hz_pulse10_20261204_141657",
    ("line", 4, 7, None): "line_S4_1.5-7psi_0.1Hz_20261204_142047",
    ("line", 4, 9, None): "line_S4_1.5-9psi_0.1Hz_20261204_142649",
    ("line", 4, 9, 4): "line_S4_1.5-9psi_0.1Hz_pulse10_20261204_143118",
    ("line", 1, 5, None): "line_S1_1.5-5psi_0.1Hz_20261204_143513",
    ("line", 1, 5, 1): "line_S1_1.5-5psi_0.1Hz_pulse10_20261204_143902",
    ("line", 1, 7, None): "line_S1_1.5-7psi_0.1Hz_20261204_144300",
    ("line", 1, 9, None): "line_S1_1.5-9psi_0.1Hz_20261204_144732",
    ("line", 1, 9, 1): "line_S1_1.5-9psi_0.1Hz_pulse10_20261204_145134",
    ("circle", 0, 5, None): "circle_1.5-5psi_0.1Hz_20261204_145644",
    ("circle_reverse", 0, 5, None): "circle_reverse_1.5-5psi_0.1Hz_20261204_150040",
    ("circle", 0, 5, 3): "circle_1.5-5psi_0.1Hz_pulse10_20261204_150434",
    ("figure_eight", 0, 5, None): "figure_eight_1.5-5psi_0.1Hz_20261204_150827",
    ("s1_wave", 0, 5, None): "s1_wave_1.5-5psi_0.1Hz_20261204_151246",
    ("all_in_phase", 0, 5, None): "all_in_phase_1.5-5psi_0.1Hz_20261204_151636",
    ("circle", 0, 9, None): "circle_1.5-9psi_0.1Hz_20261204_152035",
    ("circle_reverse", 0, 9, None): "circle_reverse_1.5-9psi_0.1Hz_20261204_152428",
    ("circle", 0, 9, 3): "circle_1.5-9psi_0.1Hz_pulse10_20261204_152901",
}
FLAGGED = {"line_S2_1.5-5psi_0.1Hz_20261204_134954", "line_S2_1.5-5psi_0.1Hz_pulse10_20261204_135402",
           "circle_1.5-5psi_0.1Hz_20261204_145644", "s1_wave_1.5-5psi_0.1Hz_20261204_151246"}
GLOBAL_REST = None   # world tip at rest before the first run, mm


def load(stem):
    global GLOBAL_REST
    t, des, meas, body, ph, fresh = A.load(D / f"{stem}.csv")
    meta = json.loads((D / f"{stem}.json").read_text())
    res = json.loads((D / f"{stem}_limit_cycle.json").read_text())
    true = (meas - OFF) / GAIN
    base = ph == "baseline"
    world = body[3][0] @ A.OPTI_TO_SIM.T * 1000.0                 # mm, x/y horizontal, z up
    if GLOBAL_REST is None:
        first = D / "line_S3_1.5-5psi_0.1Hz_20261204_123431.csv"
        _, _, _, b0, ph0, _ = A.load(first)
        GLOBAL_REST = np.nanmedian(b0[3][0][ph0 == "baseline"] @ A.OPTI_TO_SIM.T * 1000.0, axis=0)
    drive = np.isin(ph, ("drive", "perturb"))
    start = t[drive][0]
    k = ((t - start) // T).astype(int)
    pert = meta.get("perturbation")
    steady = drive & (k >= 5) & (k < 19) & np.isfinite(world).all(1) & np.isfinite(true).all(1)
    if pert:
        kp = pert["cycle"] - 1
        steady &= ~((k >= kp) & (k <= kp + 2))
    return dict(t=t, des=des, true=true, world=world - GLOBAL_REST, rel=world - np.nanmedian(world[base], 0),
                ph=ph, start=start, k=k, steady=steady, meta=meta, res=res, base=base, stem=stem)


def lag_s(a, b, dt, max_s=4.0):
    """Delay of b behind a (s), from cross-correlation of the mean-removed signals."""
    a, b = a - a.mean(), b - b.mean()
    n = int(max_s / dt)
    c = [np.dot(a[: len(a) - L], b[L:]) for L in range(n)]
    return int(np.argmax(c)) * dt


def mean_cycle(r, x):
    sel = r["steady"]
    ph = ((r["t"][sel] - r["start"]) % T) / T
    bins = (ph * 50).astype(int).clip(0, 49)
    return np.array([x[sel][bins == b].mean(0) for b in range(50)])


def loop_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


results = {"segments": {}, "perturbations": [], "patterns": {}, "superposition": {}, "sensing": {}, "venting": {}}
cache = {key: load(stem) for key, stem in RUNS.items()}

# ---------- 1. single segments: amplitude, static bend, direction, gain, lags, hysteresis
seg_rows = []
for (kind, seg, pmax, pert), r in cache.items():
    if kind != "line" or pert is not None:
        continue
    st = r["steady"]
    dt = np.median(np.diff(r["t"]))
    p = r["true"][:, SEGCH[seg]].mean(1)
    cmd = r["des"][:, SEGCH[seg]].mean(1)
    xy = r["world"][:, :2]
    c = xy[st] - xy[st].mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    s = (xy - xy[st].mean(0)) @ axis
    if np.corrcoef(s[st], p[st])[0, 1] < 0:
        axis, s = -axis, -s
    mc = mean_cycle(r, np.column_stack([p, s]))
    pp_p, pp_s = np.ptp(mc[:, 0]), np.ptp(mc[:, 1])
    hyst = abs(loop_area(mc)) / (pp_p * pp_s)            # 0: single-valued; ~0.785: ellipse at 90 deg
    static = r["world"][st].mean(0)
    rest_end = r["rel"][r["ph"] == "rest"][-1]
    row = dict(segment=seg, p_max=pmax, stem=r["stem"], flagged=r["stem"] in FLAGGED,
               cmd_pp=float(np.ptp(cmd[st])), meas_pp=float(pp_p), meas_min=float(np.percentile(p[st], 2)),
               meas_max=float(np.percentile(p[st], 98)), tip_pp_mm=float(pp_s), gain_mm_per_psi=float(pp_s / pp_p),
               static_xy_mm=[float(v) for v in static[:2]], static_z_mm=float(static[2]),
               static_bend_mm=float(np.linalg.norm(static[:2])),
               bend_azimuth_deg=float(np.degrees(np.arctan2(static[1], static[0]))),
               swing_azimuth_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))),
               lag_cmd_to_pressure_s=lag_s(cmd[st], p[st], dt), lag_pressure_to_tip_s=lag_s(p[st], s[st], dt),
               hysteresis_index=float(hyst), settled_after=r["res"]["tip_settled_after_cycle"],
               closure_last3_mm=r["res"]["last_cycles_tip_closure_mm"], creep_mm_per_cycle=r["res"]["orbit_centre_drift_mm_per_cycle"],
               rest_jitter_mm=r["res"]["rest_tip_jitter_rms_mm"], start_offset_mm=float(np.linalg.norm(r["world"][r["base"]].mean(0))),
               tip_after_10s_rest_mm=float(np.linalg.norm(rest_end)))
    seg_rows.append(row)
    r["mc"], r["axis"] = mc, axis
results["segments"] = seg_rows

# ---------- 2. perturbations
for (kind, seg, pmax, pert), r in cache.items():
    if pert is None:
        continue
    pr = r["res"]["perturbation"]
    results["perturbations"].append(dict(pattern=kind, driven=seg, pushed=pert, p_max=pmax, stem=r["stem"],
                                         flagged=r["stem"] in FLAGGED, peak_mm=pr["peak_distance_mm"],
                                         recovery_cycles=pr["recovery_cycles"], lasting_offset_mm=pr["lasting_offset_mm"],
                                         swing_mm=r["res"]["tip_orbit_mm"]["major_pp"],
                                         dist=pr["distance_from_expected_mm_per_cycle"]))

# ---------- 3. whole-arm patterns
for (kind, seg, pmax, pert), r in cache.items():
    if kind == "line" or pert is not None:
        continue
    mc = mean_cycle(r, r["world"][:, :2])
    res = r["res"]
    results["patterns"][f"{kind}_{pmax}"] = dict(
        stem=r["stem"], flagged=r["stem"] in FLAGGED, loop_area_mm2=float(loop_area(mc)),
        size_mm=[res["tip_orbit_mm"]["major_pp"], res["tip_orbit_mm"]["minor_pp"]],
        centre_xy_mm=[float(v) for v in mc.mean(0)], settled_after=res["tip_settled_after_cycle"],
        closure_last3_mm=res["last_cycles_tip_closure_mm"], creep=res["orbit_centre_drift_mm_per_cycle"])
    r["mc_xy"] = mc

# ---------- 4. superposition: linear map from the 4 segment pressures (with lags) to tip, fitted on single-segment runs
LAGS = (0.0, 0.5, 1.0, 2.0)


def features(r):
    dt = np.median(np.diff(r["t"]))
    P = np.column_stack([r["true"][:, SEGCH[s]].mean(1) for s in (1, 2, 3, 4)])
    cols = []
    for L in LAGS:
        n = int(round(L / dt))
        cols.append(np.vstack([np.repeat(P[:1], n, 0), P[: len(P) - n]]) if n else P)
    return np.column_stack(cols)


def dyn(r, x):
    st = r["steady"]
    return x[st] - x[st].mean(0)


Xtr, Ytr = [], []
for (kind, seg, pmax, pert), r in cache.items():
    if kind == "line" and pert is None and r["stem"] not in FLAGGED:
        Xtr.append(dyn(r, features(r)))
        Ytr.append(dyn(r, r["world"][:, :2]))
Xtr, Ytr = np.vstack(Xtr), np.vstack(Ytr)
W = np.linalg.lstsq(Xtr, Ytr, rcond=None)[0]
for (kind, seg, pmax, pert), r in cache.items():
    if pert is not None:
        continue
    X, Y = dyn(r, features(r)), dyn(r, r["world"][:, :2])
    pred = X @ W
    r2 = 1 - np.sum((Y - pred) ** 2) / np.sum(Y ** 2)
    results["superposition"][f"{kind}_S{seg}_{pmax}" if kind == "line" else f"{kind}_{pmax}"] = dict(
        r2=float(r2), in_training=kind == "line" and r["stem"] not in FLAGGED, flagged=r["stem"] in FLAGGED)
    r["pred"] = pred

# ---------- 5. sensing: can the UNDRIVEN sensors read the tip motion? (5-fold blocked CV, ridge)
def cv_r2(X, Y, folds=5, lam=1e-3):
    n = len(X)
    idx = np.array_split(np.arange(n), folds)
    num = den = 0.0
    for te in idx:
        tr = np.setdiff1d(np.arange(n), te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xa = (X[tr] - mu) / sd
        Wr = np.linalg.solve(Xa.T @ Xa + lam * len(tr) * np.eye(X.shape[1]), Xa.T @ (Y[tr] - Y[tr].mean(0)))
        p = ((X[te] - mu) / sd) @ Wr + Y[tr].mean(0)
        num += np.sum((Y[te] - p) ** 2)
        den += np.sum((Y[te] - Y[tr].mean(0)) ** 2)
    return float(1 - num / den)


for (kind, seg, pmax, pert), r in cache.items():
    if kind != "line" or pert is not None:
        continue
    st = r["steady"]
    undriven = [c for c in range(8) if c not in SEGCH[seg]]
    Y = r["world"][st][:, :2]
    results["sensing"][f"S{seg}_{pmax}"] = dict(
        undriven_sensors_r2=cv_r2(r["true"][st][:, undriven], Y),
        undriven_sensor_swing_psi=float(np.max(np.ptp(mean_cycle(r, r["true"][:, undriven]), axis=0))),
        all_sensors_r2=cv_r2(r["true"][st], Y))

# ---------- 6. venting after zero_all: time for the driven segment to fall to 1/e of its start
for (kind, seg, pmax, pert), r in cache.items():
    if kind != "line" or pert is not None:
        continue
    p = r["true"][:, SEGCH[seg]].mean(1)
    z = np.flatnonzero(r["ph"] == "rest")
    if not len(z):
        continue
    tt, pz = r["t"][z] - r["t"][z[0]], p[z]
    target = pz[-1] + (pz[0] - pz[-1]) / np.e
    below = np.flatnonzero(pz <= target)
    results["venting"].setdefault(f"S{seg}", []).append(dict(p_max=pmax, start_psi=float(pz[0]), end_psi_after_10s=float(pz[-1]),
                                                               tau_s=float(tt[below[0]]) if len(below) else None))

(OUT / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")

# ---------- figures
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6"})
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
for s in (1, 2, 3, 4):
    rows = sorted([r for r in seg_rows if r["segment"] == s], key=lambda r: r["p_max"])
    x = [r["p_max"] for r in rows]
    ax[0].plot(x, [r["tip_pp_mm"] for r in rows], "o-", color=COL[s], label=f"S{s}")
    ax[1].plot(x, [r["static_bend_mm"] for r in rows], "o-", color=COL[s])
    ax[2].plot(x, [r["gain_mm_per_psi"] for r in rows], "o-", color=COL[s])
    for r in rows:
        if r["flagged"]:
            for a, key in zip(ax, ("tip_pp_mm", "static_bend_mm", "gain_mm_per_psi")):
                a.plot(r["p_max"], r[key], "x", color="k", ms=10)
ax[0].set(title="Swing per cycle (peak to peak)", xlabel="p_max (psi)", ylabel="mm")
ax[1].set(title="Mean bend from original rest", xlabel="p_max (psi)", ylabel="mm")
ax[2].set(title="Swing per psi of measured swing", xlabel="p_max (psi)", ylabel="mm / psi")
ax[0].legend(frameon=False)
fig.savefig(OUT / "fig_1_segment_response.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 7.5), layout="constrained")
ax.plot(0, 0, "k+", ms=14, mew=2)
for (kind, seg, pmax, pert), r in cache.items():
    if kind == "line" and pert is None:
        mc = mean_cycle(r, r["world"][:, :2])
        ax.plot(*np.vstack([mc, mc[:1]]).T, color=COL[seg], lw=1 + pmax / 3, alpha=0.9,
                label=f"S{seg}" if pmax == 9 else None)
        ax.annotate(f"{pmax}", mc.mean(0), color=COL[seg], fontsize=9)
for key, r in cache.items():
    if key[0] in ("circle", "circle_reverse") and key[3] is None:
        mc = r["mc_xy"]
        ax.plot(*np.vstack([mc, mc[:1]]).T, color="0.3", ls="-" if key[0] == "circle" else "--", lw=1)
ax.set(title="Tip in the horizontal plane, steady cycle, from original rest (+)\n"
             "coloured: one segment at 5/7/9 psi; grey: circle (solid) and reverse (dashed)", xlabel="x (mm)", ylabel="y (mm)")
ax.set_aspect("equal")
ax.legend(frameon=False)
fig.savefig(OUT / "fig_2_workspace_map.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(17, 4.2), layout="constrained")
for i, s in enumerate((1, 2, 3, 4)):
    for pmax, ls in ((5, ":"), (7, "--"), (9, "-")):
        r = cache[("line", s, pmax, None)]
        mc = r["mc"]
        ax[i].plot(*np.vstack([mc, mc[:1]]).T, ls=ls, color=COL[s], label=f"{pmax} psi")
    ax[i].set(title=f"S{s}: tip along swing vs pressure", xlabel="measured pressure (psi, calibrated)", ylabel="tip (mm)")
    ax[i].legend(frameon=False, fontsize=9)
fig.savefig(OUT / "fig_3_hysteresis.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
for p in results["perturbations"]:
    d = np.array(p["dist"])
    k = np.arange(1, len(d) + 1) - 10
    ax.semilogy(k[8:], d[8:], "o-", ms=3, label=f"{p['pattern']} S{p['driven'] or ''} {p['p_max']}psi push S{p['pushed']}",
                alpha=0.4 if p["flagged"] else 1)
ax.axvline(0, color="k", ls=":")
ax.set(title="Distance from expected orbit after the push (cycle 0 = pushed cycle)", xlabel="cycles after push", ylabel="mm")
ax.legend(frameon=False, fontsize=7, ncol=2)
fig.savefig(OUT / "fig_4_perturbation_recovery.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), layout="constrained")
for a, key in zip(ax, [("circle", 0, 5, None), ("circle_reverse", 0, 5, None), ("circle", 0, 9, None), ("circle_reverse", 0, 9, None)]):
    r = cache[key]
    Y = dyn(r, r["world"][:, :2])
    a.plot(*Y[::5].T, color="0.75", lw=0.6, label="measured")
    a.plot(*r["pred"][::5].T, color="C3", lw=0.8, alpha=0.7, label="sum of single segments")
    a.set(title=f"{key[0]} {key[2]} psi  R² {results['superposition'][f'{key[0]}_{key[2]}']['r2']:.2f}", xlabel="x (mm)", ylabel="y (mm)")
    a.set_aspect("equal")
ax[0].legend(frameon=False, fontsize=9)
fig.savefig(OUT / "fig_5_superposition.png", dpi=120)
plt.close(fig)
print(json.dumps({k: v for k, v in results.items() if k != "perturbations"}, indent=1, default=float)[:9000])
for p in results["perturbations"]:
    print({k: v for k, v in p.items() if k != "dist"})
