"""Drives and metrics of arXiv 2609.02157 (MECC 2026), shared by both engines.

Robot: Segment 1 is a passive sensing column, charged to P0 and sealed
(``parallel``) or closed on one shared line (``coupled``). Segments 2-4 are
driven, one regulator each. Everything here is pure NumPy.
"""
from __future__ import annotations

import numpy as np

CONTROL_HZ = 100
FREQUENCY_HZ = 0.1
TRIAL_S = 200.0
TRIM_S = 10.0
TRAIN_FRACTION = 0.7
TAPS = 20             # 0.2 s at 100 Hz
RIDGE_ALPHA = 0.01
MC_LAGS = 40          # 0.4 s
PHASES = (0.0, 2 * np.pi / 3, 4 * np.pi / 3)
PATTERNS = ("axial", "circular", "triangular")


def tri_wave(x):
    """Triangle wave with the phase convention of sin: tri(0)=0, rising."""
    return 2 / np.pi * np.arcsin(np.sin(x))


def drive(pattern, p_max, t, frequency=FREQUENCY_HZ, phases=PHASES, amplitudes=(1., 1., 1.)):
    """Segment 2-4 setpoints (psi), shape (len(t), 3)."""
    t = np.asarray(t, float)
    u = np.zeros((len(t), 3))
    x = 2 * np.pi * frequency * t
    if pattern == "axial":                  # Segment 3 alone
        u[:, 1] = p_max / 2 * (1 + np.sin(x))
    elif pattern in ("circular", "triangular", "custom"):
        wave = tri_wave if pattern == "triangular" else np.sin
        for j, (phi, a) in enumerate(zip(phases, amplitudes)):
            if phi is None:
                continue
            u[:, j] = a * p_max / 2 * (1 + wave(x + phi))
    else:
        raise ValueError(pattern)
    return u


def delay_embed(S, taps=TAPS):
    """Rows k hold S[k], S[k-1], ..., S[k-taps+1] (first rows padded)."""
    S = np.asarray(S, float)
    padded = np.vstack([np.repeat(S[:1], taps - 1, axis=0), S])
    return np.hstack([padded[taps - 1 - j: taps - 1 - j + len(S)] for j in range(taps)])


def ridge_fit(X, Y, alpha=RIDGE_ALPHA):
    """Standardised ridge with unpenalised intercept (sklearn Ridge convention)."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    ym = Y.mean(0)
    W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ W + ym


def split(n):
    return int(round(n * TRAIN_FRACTION))


def nmse(y, yhat):
    return float(np.mean((y - yhat) ** 2) / np.var(y))


def r2(y, yhat):
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def reservoir_metrics(S, theta, u):
    """Paper metrics on the trimmed window. S (n,5) psi, theta (n,) deg, u (n,3) psi."""
    X = delay_embed(S)
    k = split(len(X))
    predict = ridge_fit(X[:k], theta[:k, None])
    out = {"nmse": nmse(theta[k:], predict(X[k:])[:, 0])}
    # Memory-capacity proxy: reconstruct u(t - lag) from the readout state.
    # "mc" uses the 20-tap readout state; "mc_instant" uses S(t) alone.
    active = [j for j in range(u.shape[1]) if np.ptp(u[:, j]) > 1e-9]
    for name, F in (("mc", X), ("mc_instant", np.asarray(S, float))):
        mc = 0.0
        for lag in range(1, MC_LAGS + 1):
            Xl, Ul = F[lag:], u[:-lag][:, active]
            kl = split(len(Xl))
            P = ridge_fit(Xl[:kl], Ul[:kl])(Xl[kl:])
            mc += max(0.0, float(np.mean([r2(Ul[kl:, i], P[:, i]) for i in range(len(active))])))
        out[name] = mc
    C = np.corrcoef(S.T)
    off = ~np.eye(S.shape[1], dtype=bool)
    out["pearson_mean"] = float(C[off].mean())
    ccc = []
    for i in range(S.shape[1]):
        for j in range(i + 1, S.shape[1]):
            a, b = S[:, i], S[:, j]
            ccc.append(2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))
    out["ccc_mean"] = float(np.mean(ccc))
    lam = np.clip(np.linalg.eigvalsh(np.cov(S.T)), 0, None)
    out["participation_ratio"] = float(lam.sum() ** 2 / np.sum(lam ** 2))
    out["pc1_share"] = float(lam.max() / lam.sum())
    out["pressure_sd_psi"] = float(S.std(0).mean())
    out["theta_sd_deg"] = float(theta.std())
    return out


def cycle_metrics(tip_mm, S, period, cycles=5):
    """Limit-cycle closure over the last cycles, in tip space and reservoir space."""
    n = len(tip_mm) // period
    T = tip_mm[-n * period:].reshape(n, period, 3)
    P = S[-n * period:].reshape(n, period, S.shape[1])
    tip_close = np.sqrt(np.mean(np.sum((T[1:] - T[:-1]) ** 2, axis=2), axis=1))
    p_close = np.sqrt(np.mean(np.sum((P[1:] - P[:-1]) ** 2, axis=2), axis=1))
    last = T[-1] - T[-1].mean(0)
    sv = np.linalg.svd(last, compute_uv=False)
    lastp = P[-1] - P[-1].mean(0)
    svp = np.linalg.svd(lastp, compute_uv=False)
    settled_tip = next((i + 1 for i in range(len(tip_close)) if (tip_close[i:] < 0.1).all()), None)
    return {
        "tip_closure_mm": float(tip_close[-(cycles - 1):].max()),
        "reservoir_closure_psi": float(p_close[-(cycles - 1):].max()),
        "settled_after_cycles": settled_tip,
        "tip_orbit_major_mm": float(2 * np.sqrt(2) * sv[0] / np.sqrt(period)),
        "tip_orbit_minor_mm": float(2 * np.sqrt(2) * sv[1] / np.sqrt(period)),
        "tip_orbit_axis_ratio": float(sv[1] / sv[0]) if sv[0] > 0 else 0.0,
        "reservoir_orbit_rms_psi": float(np.sqrt(np.mean(np.sum(lastp ** 2, axis=1)))),
        "reservoir_orbit_axis_ratio": float(svp[1] / svp[0]) if svp[0] > 0 else 0.0,
    }


def tip_vector_angle_deg(tip, base, rest_dir):
    """Bending angle from the base-to-tip vector (for models with no tip orientation)."""
    v = tip - base
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(v @ rest_dir, -1, 1)))
