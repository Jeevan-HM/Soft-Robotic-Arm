"""Independent tests of the identified planar pressure-to-tip map J.

Run from the course-project folder:
    PYTHONPATH=. .venv/bin/python studies/j_tests.py [--quick] [--mock]
Writes studies/results/j_tests/j_tests.json. Does not change any existing file.
Plant: same coursework plant used for training (identity regulator, no delay,
tau_pneumatic = 0.6 s, pressure noise off), exactly as in identify_jacobian().
"""
import argparse, json, os, time
os.environ.setdefault("MUJOCO_GL", "disable")
import numpy as np

DT = 0.01
N0 = 4.5
K_DEPLOYED = 0.0018102327726200842  # m/psi, value used by the controller


# ----------------------------------------------------------------- plant ---
class MockSim:
    """Linear stand-in (first-order pressure lag + J + 2nd-order tip) used only to test the analysis code."""
    def __init__(self):
        self.reset()
    def reset(self):
        self.p = np.full(4, 4.5); self.z = np.zeros(2); self.v = np.zeros(2); self.t = 0
    def step(self, u):
        u = np.clip(np.asarray(u, float), 0, 9)
        self.p += (1 - np.exp(-DT / 0.6)) * (u - self.p)
        J = 1.81e-3 * np.array([[1, 0, -1, 0], [0, 1, 0, -1]])
        target = J @ (self.p - 4.5)
        w, zeta = 6.0, 1.1
        for _ in range(10):
            a = w * w * (target - self.z) - 2 * zeta * w * self.v
            self.v += a * DT / 10; self.z += self.v * DT / 10
        return {"tip_pos": np.array([self.z[0], self.z[1], 0.24]), "p_actual": np.repeat(self.p[:, None], 5, 1)}
    def close(self): pass


def make_plant(mock):
    if mock:
        return MockSim()
    from rl_tracking.full_actuation import make_environment
    from rl_tracking.tip_experiment import TipCase
    env, _ = make_environment(TipCase("identification", "constant", 2, 2), noise_override=0.0)
    return env.plant.sim


def hold(sim, u, steps):
    """Hold command u for `steps` control ticks; return (tip xyz, seg pressures) after the hold."""
    for _ in range(steps):
        obs = sim.step(u)
    return obs["tip_pos"].copy(), np.asarray(obs["p_actual"]).mean(axis=1)


def settle_neutral(sim, p0, steps=1000):
    sim.reset()
    return hold(sim, np.full(4, p0), steps)


def central_J(sim, p0, channels=range(4), amp=0.5, steps=1000):
    cols = []
    for ch in channels:
        tips = []
        for sgn in (-1, 1):
            settle_neutral(sim, p0)
            u = np.full(4, p0); u[ch] += amp * sgn
            tips.append(hold(sim, u, steps)[0])
        cols.append((tips[1] - tips[0]) / (2 * amp))
    return np.stack(cols, axis=1)  # (3, n_ch) in m/psi


# ------------------------------------------------------------ dynamics ----
def lag(u, tau, y0):
    """Exact first-order lag of sequence u (sampled at DT), starting at y0."""
    if tau <= 1e-9:
        return np.array(u, float)
    a = np.exp(-DT / tau); y = np.empty_like(u, float); s = np.array(y0, float)
    for k in range(len(u)):
        s = a * s + (1 - a) * u[k]; y[k] = s
    return y


def second_order(u, wn, zeta, y0):
    y = np.empty_like(u, float); z = np.array(y0, float); v = np.zeros_like(z); n = 5
    for k in range(len(u)):
        for _ in range(n):
            acc = wn * wn * (u[k] - z) - 2 * zeta * wn * v
            v = v + acc * DT / n; z = z + v * DT / n
        y[k] = z
    return y


def fit_pressure_tau(p, step_size):
    """p: pressure trace after a command step of size step_size starting at p[0]-ish."""
    p = np.asarray(p, float); t = (np.arange(len(p)) + 1) * DT
    best = None
    for tau in np.arange(0.05, 2.0, 0.002):
        model = (1 - np.exp(-t / tau)) * step_size
        r = np.sqrt(np.mean((p - model) ** 2))
        best = (r, tau) if best is None or r < best[0] else best
    return best[1], best[0]


def fit_tip_dynamics(segments, J):
    """Fit extra tip dynamics y = G(s) J p. segments: list of (p_dev (T,4) psi, tip (T,2) m), each starting from rest."""
    def total_rmse(fn):
        se = 0.0; n = 0
        for p, tip in segments:
            e = fn(p @ J.T) - tip; se += float(np.sum(e ** 2)); n += e.size
        return float(np.sqrt(se / n))
    out = {"static": {"rmse_mm": 1e3 * total_rmse(lambda b: b)}}
    best = None
    for tau in np.arange(0.02, 2.0, 0.01):
        r = total_rmse(lambda b: lag(b, tau, np.zeros(2)))
        best = (r, tau) if best is None or r < best[0] else best
    out["first_order"] = {"tau_s": float(best[1]), "rmse_mm": 1e3 * float(best[0])}
    best = None
    for wn in np.arange(1.0, 20.01, 1.0):
        for zeta in np.arange(0.4, 3.01, 0.2):
            r = total_rmse(lambda b: second_order(b, wn, zeta, np.zeros(2)))
            best = (r, wn, zeta) if best is None or r < best[0] else best
    out["second_order"] = {"wn_rad_s": float(best[1]), "zeta": float(best[2]), "rmse_mm": 1e3 * float(best[0])}
    return out


def metrics(y, yhat):
    e = yhat - y
    rmse = float(np.sqrt(np.mean(e ** 2)))
    fit = 100 * (1 - np.linalg.norm(e) / np.linalg.norm(y - y.mean(axis=0)))
    return {"rmse_mm": 1e3 * rmse, "fit_percent": float(fit), "peak_err_mm": 1e3 * float(np.max(np.linalg.norm(e, axis=1))),
            "signal_rms_mm": 1e3 * float(np.sqrt(np.mean((y - y.mean(axis=0)) ** 2) * 2))}


# ------------------------------------------------------------- main -------
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default="studies/results/j_tests"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); t_start = time.time()
    sim = make_plant(a.mock); R = {"mock": a.mock, "k_deployed_mm_per_psi": 1e3 * K_DEPLOYED}
    Jdep = K_DEPLOYED * np.array([[1, 0, -1, 0], [0, 1, 0, -1]])

    # T0 re-identification (as in the deployed procedure)
    J3 = central_J(sim, N0); R["T0_reidentified_J_mm_per_psi"] = (1e3 * J3).tolist()
    print("T0 done", J3[:2] * 1e3, flush=True)

    # T1 amplitude linearity and odd symmetry
    amps = [0.5, 1, 2, 3, 4] if not a.quick else [1, 3]
    rows = []
    for ch in range(4):
        for amp in amps:
            tips = {}
            n0 = settle_neutral(sim, N0)[0]
            for sgn in (-1, 1):
                settle_neutral(sim, N0)
                u = np.full(4, N0); u[ch] += sgn * amp
                tips[sgn] = hold(sim, u, 1000)[0] - n0
            pred = Jdep[:, ch] * amp
            rows.append({"channel": ch + 1, "amp_psi": amp,
                         "pred_xy_mm": (1e3 * pred).tolist(),
                         "meas_plus_xy_mm": (1e3 * tips[1][:2]).tolist(),
                         "meas_minus_xy_mm": (1e3 * tips[-1][:2]).tolist(),
                         "meas_plus_z_mm": 1e3 * float(tips[1][2]), "meas_minus_z_mm": 1e3 * float(tips[-1][2])})
    R["T1_amplitude"] = rows; print("T1 done", flush=True)

    # T2 operating point dependence
    ops = [3.0, 4.5, 6.0] if not a.quick else [4.5]
    R["T2_operating_point"] = {str(p0): (1e3 * central_J(sim, p0, channels=[0, 1])).tolist() for p0 in ops}
    print("T2 done", flush=True)

    # T3 superposition / held-out static prediction (random 4-vectors incl. common mode)
    rng = np.random.default_rng(20261201); n = 30 if not a.quick else 6
    sim.reset(); n0 = hold(sim, np.full(4, N0), 1000)[0]
    rows = []
    for i in range(n):
        d = rng.uniform(-3, 3, 4)
        if i == 0: d = np.full(4, 2.0)          # pure common mode, should move z only
        if i == 1: d = np.array([2.0, 2.0, -2.0, -2.0])  # diagonal x+y
        tip = hold(sim, N0 + d, 1000)[0] - n0
        rows.append({"delta_psi": d.tolist(), "pred_xy_mm": (1e3 * (Jdep @ d)).tolist(), "meas_xy_mm": (1e3 * tip[:2]).tolist(),
                     "meas_z_mm": 1e3 * float(tip[2])})
    R["T3_static_holdout"] = rows; print("T3 done", flush=True)

    # T4 step responses (system-identification data for the dynamics)
    steps = {"x": np.array([1.0, 0, -1.0, 0]) * 1.5, "y": np.array([0, 1.0, 0, -1.0]) * 1.5}
    ST = {}
    for name, d in steps.items():
        n0, _ = settle_neutral(sim, N0)
        tips, ps = [], []
        for _ in range(1000):
            obs = sim.step(N0 + d); tips.append(obs["tip_pos"][:2] - n0[:2]); ps.append(np.asarray(obs["p_actual"]).mean(axis=1) - N0)
        ST[name] = (np.array(tips), np.array(ps))
    # pressure time constant from the actuated column (channel 1 for x)
    p1 = ST["x"][1][:, 0]; tau_p, rp = fit_pressure_tau(p1, 1.5)
    R["T4_pressure_step"] = {"tau_p_s": float(tau_p), "fit_rmse_psi": float(rp), "time_to_63pct_s": float(np.argmax(p1 >= 0.632 * 1.5) * DT + DT)}
    R["T4_tip_dynamics_fit"] = fit_tip_dynamics([(ST[k][1], ST[k][0]) for k in ST], Jdep)
    R["T4_traces"] = {k: {"tip_mm": (1e3 * ST[k][0][::2]).tolist(), "p_dev": ST[k][1][::2].tolist()} for k in ST}
    print("T4 done", R["T4_pressure_step"], R["T4_tip_dynamics_fit"], flush=True)

    # T5 held-out dynamic validation: random multisine, tracking-sized (peak 2.8 psi ~ 10 mm)
    rng = np.random.default_rng(777); T = 2500 if not a.quick else 1200; tt = np.arange(T) * DT
    dxy = np.zeros((T, 2))
    for ax in range(2):
        f = rng.uniform(0.08, 0.7, 4); ph = rng.uniform(0, 2 * np.pi, 4); w = rng.dirichlet(np.ones(4) * 2)
        dxy[:, ax] = sum(w[i] * np.sin(2 * np.pi * f[i] * tt + ph[i]) for i in range(4))
    dxy *= 2.8 / np.max(np.abs(dxy))
    cmd = N0 + np.stack([dxy[:, 0], dxy[:, 1], -dxy[:, 0], -dxy[:, 1]], axis=1)
    n0, _ = settle_neutral(sim, N0)
    tips, ps = [], []
    for k in range(T):
        obs = sim.step(cmd[k]); tips.append(obs["tip_pos"][:2] - n0[:2]); ps.append(np.asarray(obs["p_actual"]).mean(axis=1))
    tips, ps = np.array(tips), np.array(ps); dcmd = cmd - N0
    s0 = 100  # skip first second
    fo = R["T4_tip_dynamics_fit"]["first_order"]; so = R["T4_tip_dynamics_fit"]["second_order"]
    p_hat = lag(dcmd, tau_p, np.zeros(4))
    R["T5_pressure_prediction_rmse_psi"] = float(np.sqrt(np.mean((p_hat[s0:] + N0 - ps[s0:]) ** 2)))
    cand = {
        "A_static_J_on_command": dcmd @ Jdep.T,
        "B_J_on_lagged_pressure": p_hat @ Jdep.T,
        "C_B_plus_fitted_tip_lag": lag(p_hat @ Jdep.T, fo["tau_s"], np.zeros(2)),
        "D_B_plus_fitted_2nd_order": second_order(p_hat @ Jdep.T, so["wn_rad_s"], so["zeta"], np.zeros(2)),
    }
    R["T5_dynamic_validation"] = {k: metrics(tips[s0:], v[s0:]) for k, v in cand.items()}
    R["T5_traces"] = {"t": tt[::5].tolist(), "meas_mm": (1e3 * tips[::5]).tolist(),
                      **{k: (1e3 * v[::5]).tolist() for k, v in cand.items()}}
    print("T5 done", R["T5_dynamic_validation"], flush=True)
    R["runtime_s"] = time.time() - t_start
    json.dump(R, open(os.path.join(a.out, "j_tests.json"), "w"))
    sim.close() if hasattr(sim, "close") else None
    print("saved", a.out, "runtime", R["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
