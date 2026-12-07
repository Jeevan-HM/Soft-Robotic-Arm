"""Limit-cycle-specific analysis of the 2026-12-04 runs: convergence rate, Poincare
return map (Floquet multipliers), period locking, harmonics, period-2 test,
phase-resolved spread, phase portraits, perturbation decay.

    cd mujoco && .venv/bin/python output/limit_cycle_analysis_2026-12-04/limit_cycle_deep.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ns = {"__file__": str(HERE / "analyze_all.py")}
exec((HERE / "analyze_all.py").read_text().split("results = {")[0], ns)   # RUNS, load, FLAGGED, T, plt
RUNS, load, FLAGGED, T, plt, COL = ns["RUNS"], ns["load"], ns["FLAGGED"], ns["T"], ns["plt"], ns["COL"]
NB = 100                       # phase bins per cycle
NC = 20


def cycles(r, x):
    """x resampled on a phase grid for every complete drive cycle: (NC, NB, dim)."""
    drive = np.isin(r["ph"], ("drive", "perturb"))
    out = np.full((NC, NB, x.shape[1]), np.nan)
    grid = (np.arange(NB) + 0.5) / NB
    for k in range(NC):
        sel = drive & (r["k"] == k) & np.isfinite(x).all(1)
        if sel.sum() < NB // 4:
            continue
        ph = ((r["t"][sel] - r["start"]) % T) / T
        for d in range(x.shape[1]):
            out[k, :, d] = np.interp(grid, ph, x[sel][:, d], period=1.0)
    return out


def fit_rate(d, k0=0):
    """Per-cycle contraction factor mu from d_k ~ floor + a mu^k (log-linear on excess)."""
    d = np.asarray(d, float)
    floor = np.nanmedian(d[-6:])
    ex = d[k0:] - floor
    ok = np.flatnonzero(ex > 2 * floor)                      # use the part clearly above the noise floor
    if len(ok) < 2 or ok[0] != 0:
        return None, float(floor)
    n = ok[np.flatnonzero(np.diff(np.r_[ok, 10 ** 6]) > 1)[0]] + 1   # first contiguous run
    if n < 2:
        return None, float(floor)
    slope = np.polyfit(np.arange(n), np.log(ex[:n]), 1)[0]
    return float(np.exp(slope)), float(floor)


out, store = {}, {}
for key, stem in RUNS.items():
    kind, seg, pmax, pert = key
    r = load(stem)
    xy = r["rel"][:, :2]
    C = cycles(r, xy)
    good = np.isfinite(C).all((1, 2))
    kp = r["meta"]["perturbation"]["cycle"] - 1 if pert else None
    clean = np.array([k >= 5 and (kp is None or not kp <= k <= kp + 2) for k in range(NC)]) & good
    ref = np.nanmean(C[clean & (np.arange(NC) >= 12)], 0)
    # major swing axis of the reference orbit
    ax = np.linalg.svd(ref - ref.mean(0), full_matrices=False)[2][0]
    major = np.ptp((ref - ref.mean(0)) @ ax)
    # 1. convergence: shape distance (centre removed, so creep does not count) and centre distance
    shape = np.array([np.sqrt(np.mean(np.sum(((C[k] - C[k].mean(0)) - (ref - ref.mean(0))) ** 2, 1))) for k in range(NC)])
    centre = np.array([np.linalg.norm(C[k].mean(0) - ref.mean(0)) for k in range(NC)])
    mu_start, floor = fit_rate(shape[: (kp if kp else NC)])
    # 2. Poincare: section points at 4 phases; remove each section's linear creep; pooled 2x2 return map
    secs = [0, 25, 50, 75]
    ks = np.flatnonzero(clean)
    dev = []
    for s in secs:
        P = C[ks, s, :]
        trend = np.polyval(np.polyfit(ks, P, 1), ks[:, None]) if False else \
            np.column_stack([np.polyval(np.polyfit(ks, P[:, d], 1), ks) for d in range(2)])
        dev.append((ks, P - trend))
    X, Y = [], []
    for kk, D in dev:
        for i in range(len(kk) - 1):
            if kk[i + 1] == kk[i] + 1:
                X.append(D[i]), Y.append(D[i + 1])
    X, Y = np.array(X), np.array(Y)
    M = np.linalg.lstsq(X, Y, rcond=None)[0].T
    floq = np.abs(np.linalg.eigvals(M))
    sec_spread = float(np.sqrt(np.mean(np.concatenate([np.sum(D ** 2, 1) for _, D in dev]))))
    # 3. period locking and harmonics along the major axis, steady window
    st = r["steady"]
    s = (xy - np.nanmean(xy[st], 0)) @ ax
    tt = r["t"][st]
    sg = s[st]
    tg = np.arange(tt[0], tt[-1], 0.02)
    sg = np.interp(tg, tt, sg)
    sg = sg - sg.mean()
    win = np.hanning(len(sg))
    Fq = np.fft.rfftfreq(len(sg), 0.02)
    Pw = np.abs(np.fft.rfft(sg * win)) ** 2
    def band(f, w=0.012):
        return Pw[(Fq > f - w) & (Fq < f + w)].sum()
    h = [band(0.1 * n) for n in (1, 2, 3, 4, 5)]
    sub = band(0.05) + band(0.15)
    total = Pw[Fq > 0.02].sum()
    # fundamental phase per cycle (period locking)
    ph = []
    for k in ks:
        z = C[k] @ ax
        ph.append(np.angle(np.sum((z - z.mean()) * np.exp(-2j * np.pi * (np.arange(NB) + 0.5) / NB))))
    ph = np.unwrap(np.array(ph))
    # 4. period-2 test: mean of odd vs even clean cycles, compared with half-sample spread
    odd, even = C[[k for k in ks if k % 2]], C[[k for k in ks if not k % 2]]
    p2 = float(np.sqrt(np.mean(np.sum(((odd.mean(0) - odd.mean((0, 1))) - (even.mean(0) - even.mean((0, 1)))) ** 2, 1))))
    split = [np.sqrt(np.mean(np.sum(((C[a].mean(0) - C[a].mean((0, 1))) - (C[b].mean(0) - C[b].mean((0, 1)))) ** 2, 1)))
             for a, b in ((ks[: len(ks) // 2], ks[len(ks) // 2:]),)]
    # 5. phase-resolved spread (shape only)
    Csh = C[ks] - C[ks].mean(1, keepdims=True)
    spread = np.sqrt(np.sum(np.std(Csh, 0) ** 2, 1))
    # 6. perturbation: excess shape distance decay after push
    pd = None
    if kp is not None:
        e = shape[kp: kp + 6] - floor
        pd = dict(shape_mm=[float(v) for v in shape[kp - 1: kp + 6]], centre_mm=[float(v) for v in centre[kp - 1: kp + 6]],
                  mu_after_push=float(e[2] / e[1]) if e[1] > 2 * floor and e[2] > 0 else None)
    name = (f"{kind}_S{seg}_{pmax}" if kind == "line" else f"{kind}_{pmax}") + (f"_push{pert}" if pert else "")
    out[name] = dict(
        stem=stem, flagged=stem in FLAGGED, major_mm=float(major),
        start_shape_mm=float(shape[0]), mu_fast=float((shape[2] / shape[0]) ** 0.5),
        mu_slow=None if kp else float(np.exp(np.polyfit(np.arange(3, 13), np.log(shape[3:13]), 1)[0])), shape_floor_mm=floor, mu_start=mu_start,
        cycles_to_floor=int(np.argmax(shape[: (kp if kp else NC)] < 2 * floor)),
        centre_drift_total_mm=float(np.linalg.norm(C[ks[-1]].mean(0) - C[ks[0]].mean(0))),
        poincare_multipliers=[float(v) for v in sorted(floq, reverse=True)], poincare_spread_mm=sec_spread,
        harmonics_frac=[float(v / total) for v in h], subharmonic_frac=float(sub / total),
        thd=float(np.sqrt(sum(h[1:]) / h[0])), locked_frac=float(sum(h) / total),
        phase_jitter_deg=float(np.degrees(np.std(ph - np.polyval(np.polyfit(ks, ph, 1), ks)))),
        phase_drift_deg_per_cycle=float(np.degrees(np.polyfit(ks, ph, 1)[0])),
        period2_mm=p2, halves_mm=float(split[0]),
        spread_mean_mm=float(spread.mean()), spread_max_mm=float(spread.max()),
        spread_max_phase=float((np.argmax(spread) + 0.5) / NB), perturbation=pd)
    store[name] = dict(C=C, ks=ks, ref=ref, shape=shape, spread=spread, s=s, t=r["t"], st=st, Fq=Fq, Pw=Pw, seg=seg,
                       pmax=pmax, kind=kind, kp=kp)

(HERE / "limit_cycle_deep.json").write_text(json.dumps(out, indent=1) + "\n")

# ---------- figures
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), layout="constrained")
for n, v in store.items():
    if v["kp"] is not None:
        continue
    c = COL.get(v["seg"], "0.3")
    ax[0].semilogy(np.arange(1, NC + 1), v["shape"], "-", color=c, alpha=0.35 if out[n]["flagged"] else 0.9,
                   lw=0.8 + v["pmax"] / 6, label=n if v["pmax"] == 9 else None)
ax[0].set(title="Convergence onto the orbit: shape distance from the final orbit (centre removed)", xlabel="cycle",
          ylabel="mm")
ax[0].legend(frameon=False, fontsize=7, ncol=2)
for n in ("line_S1_9", "line_S2_9", "line_S3_9", "line_S4_9", "circle_9"):
    v = store[n]
    ax[1].semilogy(v["Fq"], v["Pw"] / v["Pw"].max(), color=COL.get(v["seg"], "0.3"), lw=0.8, label=n)
for f in (0.1, 0.2, 0.3, 0.4, 0.5):
    ax[1].axvline(f, color="k", ls=":", lw=0.6)
ax[1].set(xlim=(0, 0.6), ylim=(1e-7, 2), title="Tip spectrum (major axis, steady cycles); dotted: drive harmonics",
          xlabel="Hz", ylabel="relative power")
ax[1].legend(frameon=False, fontsize=8)
fig.savefig(HERE / "fig_6_convergence_spectrum.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
for i, s in enumerate((1, 2, 3, 4)):
    v = store[f"line_S{s}_9"]
    a = ax[0, i]
    for k in range(2, NC):
        z = v["C"][k] - np.nanmean(v["C"][k], 0)
        zz = z @ np.linalg.svd(v["ref"] - v["ref"].mean(0))[2][0]
        vel = np.gradient(np.r_[zz, zz[:1]], 1.0 / NB * T)[:-1]
        a.plot(np.r_[zz, zz[:1]], np.r_[vel, vel[:1]], color=matplotlib_c if (matplotlib_c := COL[s]) else "k",
               alpha=0.15 + 0.85 * (k >= 5), lw=0.7)
    a.set(title=f"S{s} 9 psi phase portrait (20 cycles)", xlabel="tip along swing (mm)", ylabel="velocity (mm/s)")
    b = ax[1, i]
    for k in v["ks"]:
        P = v["C"][k, [0, 25, 50, 75], :]
        b.scatter(*P.T, c=[0, 1, 2, 3], cmap="viridis", s=12, alpha=0.4 + 0.6 * k / NC)
    b.plot(*np.vstack([v["ref"], v["ref"][:1]]).T, color="0.7", lw=0.6)
    b.set(title=f"S{s} 9 psi Poincare points at 4 phases", xlabel="x (mm)", ylabel="y (mm)")
    b.set_aspect("equal")
fig.savefig(HERE / "fig_7_phase_portraits_poincare.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
for n in ("line_S1_9", "line_S2_9", "line_S3_9", "line_S4_9", "circle_9", "circle_reverse_9"):
    ax.plot((np.arange(NB) + 0.5) / NB, store[n]["spread"], color=COL.get(store[n]["seg"], "0.3"),
            ls="-" if "line" in n else "--", label=n)
ax.set(title="Cycle-to-cycle spread of the orbit along the cycle (phase 0 = pressure rising through mid)",
       xlabel="phase in cycle", ylabel="RMS spread (mm)")
ax.legend(frameon=False, fontsize=8)
fig.savefig(HERE / "fig_8_phase_spread.png", dpi=120)
plt.close(fig)

for n, v in out.items():
    print(f"{n:24s}{'x' if v['flagged'] else ' '} maj {v['major_mm']:5.1f} start {v['start_shape_mm']:5.2f} floor {v['shape_floor_mm']:.3f} "
          f"fast {v['mu_fast']:.2f} slow {v['mu_slow'] or 0:.2f} tofloor {v['cycles_to_floor']:2d} "
          f"floq {v['poincare_multipliers'][0]:.2f}/{v['poincare_multipliers'][1]:.2f} psec {v['poincare_spread_mm']:.3f} "
          f"lock {v['locked_frac']:.4f} h2 {v['harmonics_frac'][1]:.4f} h3 {v['harmonics_frac'][2]:.4f} sub {v['subharmonic_frac']:.5f} "
          f"thd {v['thd']:.3f} phj {v['phase_jitter_deg']:.2f} phd {v['phase_drift_deg_per_cycle']:+.2f} "
          f"p2 {v['period2_mm']:.3f}/{v['halves_mm']:.3f} spr {v['spread_mean_mm']:.3f}/{v['spread_max_mm']:.3f}@{v['spread_max_phase']:.2f}"
          + (f" pert {v['perturbation']}" if v["perturbation"] else ""))
