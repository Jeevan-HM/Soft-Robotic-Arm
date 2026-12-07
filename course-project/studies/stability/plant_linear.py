"""Linear model of the course plant around the neutral operating point (all columns 4.5 psi).

One control tick (10 ms, ten 1 ms MuJoCo substeps with the pneumatic lag) is linearised by
central finite differences of the real simulator step:

    x[k+1] = A x[k] + B c[k]          x = (qpos, qvel, pouch pressures)  (15 + 15 + 20)
    o[k+1] = Cx x[k] + Dx c[k]        o = (tip x, y; tip vx, vy; four segment pressures)

The measurement returned by a step depends on the state at the start of that step (MuJoCo
evaluates sensors before integrating), so o is carried as part of the state, s = (x, o).
Sensor noise is switched off. Commands c are absolute column pressures in psi.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent/"rl")]

import study_lib                                   # noqa: E402

NEUTRAL = 4.5
NX, NO = 50, 8


class Plant:
    def __init__(self, seed=0):
        self.sim = study_lib.build_sim(None, 100.0, seed)
        self.sim.sensor_noise = 0.0
        self.sim.reset()

    def get(self):
        d = self.sim.data
        return np.concatenate([d.qpos, d.qvel, self.sim.p_actual.ravel()])

    def set(self, x):
        import mujoco
        d = self.sim.data
        d.qpos[:] = x[:15]
        d.qvel[:] = x[15:30]
        self.sim.p_actual[:] = x[30:].reshape(4, 5)
        d.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.sim.model, d)

    @staticmethod
    def outputs(obs):
        return np.concatenate([obs["tip_pos"][:2], obs["tip_vel"][:2], obs["segment_pressures"]])

    def step_from(self, x, c):
        self.set(x)
        obs = self.sim.step(np.asarray(c, dtype=float))
        return self.get(), self.outputs(obs)


def equilibrium(plant, seconds=30.0):
    plant.sim.reset()
    c = np.full(4, NEUTRAL)
    obs = None
    for _ in range(int(seconds*100)):
        obs = plant.sim.step(c)
    return plant.get(), Plant.outputs(obs)


def linearise(seed=0, eps_x=1e-6, eps_c=1e-3):
    plant = Plant(seed)
    x0, o0 = equilibrium(plant)
    c0 = np.full(4, NEUTRAL)
    xs, os_ = plant.step_from(x0, c0)
    A, Cx = np.zeros((NX, NX)), np.zeros((NO, NX))
    for i in range(NX):
        h = eps_x if i < 30 else 1e-4          # pressures in psi
        dp, dm = x0.copy(), x0.copy()
        dp[i] += h
        dm[i] -= h
        xp, op = plant.step_from(dp, c0)
        xm, om = plant.step_from(dm, c0)
        A[:, i], Cx[:, i] = (xp-xm)/(2*h), (op-om)/(2*h)
    B, Dx = np.zeros((NX, 4)), np.zeros((NO, 4))
    for j in range(4):
        cp, cm = c0.copy(), c0.copy()
        cp[j] += eps_c
        cm[j] -= eps_c
        xp, op = plant.step_from(x0, cp)
        xm, om = plant.step_from(x0, cm)
        B[:, j], Dx[:, j] = (xp-xm)/(2*eps_c), (op-om)/(2*eps_c)
    plant.sim.close()
    return {"A": A, "B": B, "Cx": Cx, "Dx": Dx, "x0": x0, "o0": o0, "c0": c0,
            "rest_residual": float(np.abs(xs-x0).max())}


def augmented(lin):
    """s = (x, o): s[k+1] = As s[k] + Bs dc[k]  (deviations from the equilibrium)."""
    A, B, Cx, Dx = lin["A"], lin["B"], lin["Cx"], lin["Dx"]
    As = np.block([[A, np.zeros((NX, NO))], [Cx, np.zeros((NO, NO))]])
    Bs = np.vstack([B, Dx])
    return As, Bs


def validate(lin, amplitude_psi=0.8, seconds=30.0, seed=0):
    """Drive the nonlinear simulator and the linear model with the same multisine column
    commands; return the tip-position error of the linear model and the variance accounted for."""
    rng = np.random.default_rng(seed)
    n = int(seconds*100)
    t = np.arange(n)*0.01
    freqs = np.array([0.05, 0.11, 0.23, 0.41, 0.73, 1.3, 2.1])
    dc = np.zeros((n, 4))
    for j in range(4):
        ph = rng.uniform(0, 2*np.pi, len(freqs))
        dc[:, j] = np.sum(np.sin(2*np.pi*freqs[None]*t[:, None]+ph), axis=1)
    dc *= amplitude_psi/np.abs(dc).max()
    plant = Plant(seed)
    x0, o0 = equilibrium(plant)
    plant.set(x0)
    As, Bs = augmented(lin)
    s = np.zeros(NX+NO)
    y_nl, y_lin = [], []
    for k in range(n):
        obs = plant.sim.step(lin["c0"]+dc[k])
        s = As@s + Bs@dc[k]
        y_nl.append(Plant.outputs(obs)[:2]-o0[:2])
        y_lin.append(s[NX:NX+2])
    plant.sim.close()
    y_nl, y_lin = 1000*np.array(y_nl), 1000*np.array(y_lin)
    err = y_lin-y_nl
    vaf = 1-np.var(err, axis=0)/np.var(y_nl, axis=0)
    return {"amplitude_psi": amplitude_psi, "rms_tip_mm": float(np.sqrt(np.mean(y_nl**2))),
            "rms_error_mm": float(np.sqrt(np.mean(err**2))), "vaf_x": float(vaf[0]),
            "vaf_y": float(vaf[1]), "t": t, "y_nl": y_nl, "y_lin": y_lin}


if __name__ == "__main__":
    lin = linearise()
    np.savez(HERE/"plant_linear.npz", **lin)
    ev = np.linalg.eigvals(lin["A"])
    print("rest residual", lin["rest_residual"], "tip at rest (mm)", 1000*lin["o0"][:2])
    print("open-loop spectral radius", np.abs(ev).max())
    for amp in (0.3, 0.8, 2.0):
        v = validate(lin, amp)
        print({k: round(v[k], 4) for k in ("amplitude_psi", "rms_tip_mm", "rms_error_mm",
                                           "vaf_x", "vaf_y")})
