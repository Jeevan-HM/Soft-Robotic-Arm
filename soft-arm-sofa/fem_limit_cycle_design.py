"""Drive the SOFA FEM arm with the robot's limit-cycle waveforms for a set of design variants.

The FEM is not fitted to the robot, so only differences between designs are meaningful.

Timestep note: the force SurfacePressureConstraint applies scales as
sofa_pressure_scale / timestep (checked: dt 0.02/scale 0.16, 0.01/0.08 and 0.005/0.04 give
the same static tip). We run at dt = 0.02 s with scale 0.16, which reproduces the
dt = 0.01 s / 0.08 force level (about 21 mm tip bend at 5 psi on one column).

Usage: python fem_limit_cycle_design.py --design baseline --pattern line_S2 --pmax 5 --out DIR
"""
import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path

import numpy as np

from arm_config import ArmConfig
from soft_arm_sim import SoftArmSim

DT, SCALE = 0.02, 0.16
BASE = dict(timestep=DT, sofa_pressure_scale=SCALE)

DESIGNS = {
    "baseline": {},
    "soft_E0.5": {"young_modulus": 1.5e6},
    "stiff_E2": {"young_modulus": 6e6},
    "short_L0.8": {"arm_length": 0.296 * 0.8},
    "long_L1.2": {"arm_length": 0.296 * 1.2},
    "heavy_tip_x3": {"tip_mass": 0.24},
    "fast_valve_tau0.3": {"tau_pneumatic": 0.3},
    "slow_valve_tau1.2": {"tau_pneumatic": 1.2},
    "damped_x10": {"ode_solver_rayleigh_stiffness": 1.0, "ode_solver_rayleigh_mass": 1.0},
    "nu0.49": {"poisson_ratio": 0.49},
}

# Same pattern definitions as mujoco/scripts/robot_limit_cycle.py (S1 = column A per level, S2-S4 = B, C, D).
PATTERNS = {
    "line_S2": {2: (0, 1)},
    "circle": {1: (0, 1), 2: (90, 1), 3: (180, 1), 4: (270, 1)},
    "figure_eight": {1: (0, 1), 3: (180, 1), 2: (0, 2), 4: (180, 2)},
}


def command(pattern, p_min, p_max, t, f, ramp_s):
    """(4,) column pressures in psi; columns without a drive stay at 0."""
    env = min(1.0, t / ramp_s)
    out = np.zeros(4)
    for seg, (phi, m) in PATTERNS[pattern].items():
        w = math.sin(2 * math.pi * f * m * t + math.radians(phi))
        out[seg - 1] = env * (p_min + (p_max - p_min) / 2 * (1 + w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=list(DESIGNS))
    ap.add_argument("--pattern", required=True, choices=list(PATTERNS))
    ap.add_argument("--pmax", type=float, default=5.0)
    ap.add_argument("--pmin", type=float, default=1.5)
    ap.add_argument("--freq", type=float, default=0.1)
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--ramp", type=float, default=5.0)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = dataclasses.replace(ArmConfig(), **BASE, **DESIGNS[a.design])
    sim = SoftArmSim(cfg, control_hz=a.hz)
    sim.set_pre_inflation(0.0)
    obs = sim.reset()
    tip0 = obs["tip_pos"].copy()

    n = int(round((a.ramp + a.cycles / a.freq) * a.hz))
    T, CMD, TIP, P = [], [], [], []
    t0 = time.time()
    for k in range(n):
        t = k / a.hz
        c = command(a.pattern, a.pmin, a.pmax, t, a.freq, a.ramp)
        obs = sim.step(c)
        T.append(t + 1 / a.hz); CMD.append(c); TIP.append((obs["tip_pos"] - tip0) * 1e3)
        P.append(obs["p_actual"].mean(axis=1))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = f"{a.design}__{a.pattern}_{a.pmax:g}psi"
    np.savez(out / f"{name}.npz", t=np.array(T), command=np.array(CMD), tip=np.array(TIP),
             pressure=np.array(P), tip0=tip0 * 1e3, design=a.design, pattern=a.pattern,
             pmax=a.pmax, pmin=a.pmin, freq=a.freq, ramp=a.ramp,
             params=str({**BASE, **DESIGNS[a.design]}))
    print(f"{name}: {n} steps in {time.time() - t0:.0f} s, rest tip {np.round(tip0 * 1e3, 1)} mm", flush=True)


if __name__ == "__main__":
    sys.exit(main())
