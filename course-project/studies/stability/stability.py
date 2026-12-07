"""Local stability analysis of all six controllers on the linearised course plant.

Each controller is linearised by central finite differences of its own runtime code (the same
classes the evaluation uses) around the closed-loop equilibrium with a zero reference:

    xi[k+1] = Ac xi[k] + Bc o[k]       dc[k] = Cc xi[k] + Dc o[k]

xi is the controller's internal state (integrator, pressure filter, anti-windup memory, and for
the RL policies their action and position histories). Combined with the plant model
(plant_linear.py) this gives the closed-loop matrix for any actuator delay n (in 10 ms ticks)
and actuator gain k. Outputs:

  * closed-loop spectral radius (stable if < 1) and the dominant pole
  * delay margin: largest delay (ticks) with spectral radius < 1
  * gain margins: range of actuator gain k with spectral radius < 1
  * loop-at-a-time margins of the x axis (y loop closed), loop broken at the plant input
  * frequency responses for Bode plots, and spectral radius against delay

Run from course-project/:  .venv/bin/python studies/stability/stability.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent/"rl")]

import numpy as np                                                   # noqa: E402

import plant_linear as PL                                            # noqa: E402
from rl_features import (CEM_GAINS, EFFORT_SCALE, J, J_INV, RES_HISTORY,  # noqa: E402
                         RES_LAGS, Features, NumpyPolicy, ResidualFeatures, ShadowCEM,
                         command_from_action, executed_action)

DT = 0.01
RL = HERE.parent/"rl"/"runs"
PHASE2 = json.loads((HERE.parent/"results"/"study"/"phase2.json").read_text())["searches"]
ZERO = lambda t: np.zeros(2)                                          # noqa: E731


# ----------------------------------------------------------------------------- controllers
class LinearLaw:
    """PID, PID+FF and the CEM law: the seven-gain law with given gains."""

    def __init__(self, gains):
        self.gains = np.asarray(gains, float)

    def state_dim(self):
        return 8

    def step(self, xi, o):
        s = ShadowCEM(self.gains)
        s.integral, s.filtered = xi[0:2].copy(), xi[2:4].copy()
        s.previous_unbounded, s.previous_bounded = xi[4:6].copy(), xi[6:8].copy()
        effort = s.update(np.zeros(2), np.zeros(2), o[0:2], o[2:4], o[4:8])
        c = np.clip(4.5+J_INV@effort, 0.0, 9.0)
        return np.concatenate([s.integral, s.filtered, s.previous_unbounded,
                               s.previous_bounded]), c


class RLPolicy:
    """RL stage 1 (direct) or stage 2 / no-delay (residual on the CEM action)."""

    def __init__(self, path, residual):
        self.policy, self.residual = NumpyPolicy.load(path), residual
        self.hist = RES_HISTORY if residual else 8
        self.npos = max(RES_LAGS)+1 if residual else 0

    def state_dim(self):
        return 8+2*self.hist+2*self.npos

    def step(self, xi, o):
        f = ResidualFeatures() if self.residual else Features()
        s = f.shadow
        s.integral, s.filtered = xi[0:2].copy(), xi[2:4].copy()
        s.previous_unbounded, s.previous_bounded = xi[4:6].copy(), xi[6:8].copy()
        f.actions = xi[8:8+2*self.hist].reshape(self.hist, 2).copy()
        if self.residual:
            f.positions = xi[8+2*self.hist:].reshape(self.npos, 2).copy()
        obs, teacher = f.observe(ZERO, 0.0, o[0:2], o[2:4], o[4:8])
        out = self.policy(obs)
        a = executed_action(teacher, out) if self.residual else np.clip(out, -1, 1)
        a = np.clip(a, -1.0, 1.0)
        f.record(a)
        parts = [s.integral, s.filtered, s.previous_unbounded, s.previous_bounded,
                 f.actions.ravel()]
        if self.residual:
            parts.append(f.positions.ravel())
        return np.concatenate(parts), command_from_action(a)


def controllers():
    return {
        "PID": LinearLaw(PHASE2["pid_s20261113"]["design"]["gains"]),
        "PID+FF": LinearLaw(PHASE2["pidff_s20261113"]["design"]["gains"]),
        "CEM": LinearLaw(CEM_GAINS),
        "RL stage 1": RLPolicy(RL/"final"/"rl_policy.npz", residual=False),
        "RL stage 2": RLPolicy(RL/"stage2"/"rl_policy.npz", residual=True),
        "RL no-delay": RLPolicy(RL/"nodelay_w01"/"rl_policy.npz", residual=True),
    }


# ----------------------------------------------------------------------------- analysis
class Loop:
    def __init__(self, lin, ctrl):
        self.As, self.Bs = PL.augmented(lin)
        self.o0, self.c0 = lin["o0"], lin["c0"]
        self.ctrl = ctrl
        self.ns, self.m = self.As.shape[0], ctrl.state_dim()
        self.find_equilibrium()
        self.linearise_controller()

    def find_equilibrium(self, steps=8000):
        """Simulate the nonlinear controller on the linear plant (no delay) to rest."""
        s, xi = np.zeros(self.ns), np.zeros(self.m)
        if isinstance(self.ctrl, RLPolicy) and self.ctrl.residual:
            xi[8+2*self.ctrl.hist:] = np.tile(self.o0[:2], self.ctrl.npos)
        hist = []
        for k in range(steps):
            o = self.o0+s[-8:]
            xi_new, c = self.ctrl.step(xi, o)
            s = self.As@s + self.Bs@(c-self.c0)
            change = np.abs(xi_new-xi).max()
            xi = xi_new
            hist.append(change)
        self.s_eq, self.xi_eq = s, xi
        self.o_eq = self.o0+s[-8:]
        _, self.c_eq = self.ctrl.step(xi, self.o_eq)
        self.converged = bool(max(hist[-500:]) < 1e-9)
        self.integral_eq = xi[0:2].copy()

    def linearise_controller(self, h=1e-7):
        m = self.m
        Ac, Bc = np.zeros((m, m)), np.zeros((m, 8))
        Cc, Dc = np.zeros((4, m)), np.zeros((4, 8))
        scale_o = np.array([1, 1, 1, 1, 1e3, 1e3, 1e3, 1e3])*1.0   # pressures in psi
        for i in range(m):
            p, q = self.xi_eq.copy(), self.xi_eq.copy()
            p[i] += h
            q[i] -= h
            xp, cp = self.ctrl.step(p, self.o_eq)
            xq, cq = self.ctrl.step(q, self.o_eq)
            Ac[:, i], Cc[:, i] = (xp-xq)/(2*h), (cp-cq)/(2*h)
        for i in range(8):
            hh = h*scale_o[i]
            p, q = self.o_eq.copy(), self.o_eq.copy()
            p[i] += hh
            q[i] -= hh
            xp, cp = self.ctrl.step(self.xi_eq, p)
            xq, cq = self.ctrl.step(self.xi_eq, q)
            Bc[:, i], Dc[:, i] = (xp-xq)/(2*hh), (cp-cq)/(2*hh)
        self.Ac, self.Bc, self.Cc, self.Dc = Ac, Bc, Cc, Dc

    def closed_loop(self, delay=0, gain=1.0):
        ns, m = self.ns, self.m
        Co = np.zeros((8, ns))
        Co[:, -8:] = np.eye(8)
        nb = 4*delay
        N = ns+nb+m
        M = np.zeros((N, N))
        ctrl_out = np.hstack([self.Dc@Co, np.zeros((4, nb)), self.Cc])   # dc as fn of state
        M[ns+nb:, :ns] = self.Bc@Co
        M[ns+nb:, ns+nb:] = self.Ac
        M[:ns, :ns] = self.As
        if delay == 0:
            M[:ns, :] += gain*self.Bs@ctrl_out
        else:
            M[:ns, ns:ns+4] += gain*self.Bs                               # oldest command
            for j in range(delay-1):
                M[ns+4*j:ns+4*j+4, ns+4*(j+1):ns+4*(j+2)] = np.eye(4)
            M[ns+nb-4:ns+nb, :] = ctrl_out
        return M

    def radius(self, delay=0, gain=1.0):
        return float(np.abs(np.linalg.eigvals(self.closed_loop(delay, gain))).max())

    def open_loop_planar(self):
        """2x2 loop broken at the plant input, planar effort units: u_out = G(z) u_in."""
        ns, m = self.ns, self.m
        Co = np.zeros((8, ns))
        Co[:, -8:] = np.eye(8)
        A = np.block([[self.As, np.zeros((ns, m))], [self.Bc@Co, self.Ac]])
        B = np.vstack([self.Bs@J_INV, np.zeros((m, 2))])
        C = J@np.hstack([self.Dc@Co, self.Cc])
        return A, B, C

    def loop_x(self, w):
        """Negative-feedback loop gain of the x channel with the y loop closed, at freq w."""
        A, B, C = self.open_loop_planar()
        I = np.eye(A.shape[0])
        out = []
        for wk in w:
            z = np.exp(1j*wk*DT)
            G = C@np.linalg.solve(z*I-A, B)
            T = G[0, 0]+G[0, 1]*G[1, 0]/(1-G[1, 1])
            out.append(-T)
        return np.array(out)


def margins(w, L):
    mag, ph = np.abs(L), np.unwrap(np.angle(L))
    res = {"gm_db": None, "w180": None, "pm_deg": None, "wc": None, "delay_margin_s": None,
           "ms_db": None}
    cross = np.where(np.diff(np.sign(mag-1.0)) != 0)[0]
    pms = []
    for i in cross:
        f = (1-mag[i])/(mag[i+1]-mag[i])
        wc = w[i]+f*(w[i+1]-w[i])
        p = ph[i]+f*(ph[i+1]-ph[i])
        pm = (np.degrees(p)+180) % 360
        pm = pm-360 if pm > 180 else pm
        pms.append((pm, wc))
    if pms:
        pm, wc = min(pms)
        res.update(pm_deg=float(pm), wc=float(wc), delay_margin_s=float(np.radians(pm)/wc))
    # phase crossover: L crosses the negative real axis (phase = -180 deg mod 360)
    gms = []
    for i in np.where((np.sign(L.imag[:-1]) != np.sign(L.imag[1:])) & (L.real[:-1] < 0))[0]:
        f = L.imag[i]/(L.imag[i]-L.imag[i+1])
        mg = abs(L.real[i]+f*(L.real[i+1]-L.real[i]))
        gms.append((-20*np.log10(mg), w[i]+f*(w[i+1]-w[i])))
    if gms:
        gm, w180 = min(gms)
        res.update(gm_db=float(gm), w180=float(w180))
    res["ms_db"] = float(-20*np.log10(np.abs(1+L).min()))     # peak sensitivity |S| = 1/min|1+L|
    return res


def gain_range(loop, lo=0.0, hi=20.0):
    """Smallest and largest actuator gain multipliers around 1 that keep the loop stable."""
    def stable(k):
        return loop.radius(0, k) < 1.0
    if not stable(1.0):
        return None, None
    def search(a, b):          # a stable, b unstable
        for _ in range(30):
            mid = 0.5*(a+b)
            if stable(mid):
                a = mid
            else:
                b = mid
        return a
    upper = search(1.0, hi) if not stable(hi) else float("inf")
    lower = search(1.0, lo) if not stable(lo+1e-6) else 0.0
    return lower, upper


def main():
    lin = dict(np.load(HERE/"plant_linear.npz"))
    out = HERE/"results"
    out.mkdir(exist_ok=True)
    w = np.logspace(-2, np.log10(np.pi/DT*0.999), 400)
    summary, bode_rows, delay_rows, pole_rows = {}, [], [], []
    for name, ctrl in controllers().items():
        loop = Loop(lin, ctrl)
        M = loop.closed_loop(0)
        ev = np.linalg.eigvals(M)
        dom = ev[np.argmax(np.abs(ev))]
        radii = [loop.radius(n) for n in range(0, 31)]
        unstable = [n for n, r in enumerate(radii) if r >= 1.0]
        delay_margin = (unstable[0]-1)*10 if unstable else None
        L = loop.loop_x(w)
        mg = margins(w, L)
        lo, hi = gain_range(loop)
        s_dom = np.log(dom)/DT
        summary[name] = {
            "converged": loop.converged, "integral_at_rest": loop.integral_eq.tolist(),
            "tip_at_rest_mm": (1000*loop.o_eq[:2]).tolist(), "command_at_rest": loop.c_eq.tolist(),
            "spectral_radius": radii[0], "dominant_pole": [float(dom.real), float(dom.imag)],
            "dominant_tau_s": float(-1/s_dom.real), "dominant_freq_hz": float(abs(s_dom.imag)/2/np.pi),
            "delay_margin_ms": delay_margin, "first_unstable_delay_ms": unstable[0]*10 if unstable else None,
            "gain_range": [lo, hi], **mg, "states": int(M.shape[0])}
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in summary[name].items()
                                if k not in ("integral_at_rest", "command_at_rest")}))
        for wk, Lk in zip(w[::4], L[::4]):
            bode_rows.append([name, round(wk/(2*np.pi), 5), round(20*np.log10(abs(Lk)), 3),
                              round(float(np.degrees(np.angle(Lk))), 2)])
        for n, r in enumerate(radii):
            delay_rows.append([name, n*10, round(r, 5)])
        for e in ev:
            if abs(e) > 0.9:
                pole_rows.append([name, round(float(e.real), 5), round(float(e.imag), 5)])
    (out/"summary.json").write_text(json.dumps(summary, indent=1))
    for fname, header, rows in (("bode_x.csv", ["controller", "freq_hz", "mag_db", "phase_deg"], bode_rows),
                                ("radius_vs_delay.csv", ["controller", "delay_ms", "radius"], delay_rows),
                                ("poles.csv", ["controller", "re", "im"], pole_rows)):
        with open(out/fname, "w", newline="") as f:
            wtr = csv.writer(f)
            wtr.writerow(header)
            wtr.writerows(rows)


if __name__ == "__main__":
    main()
