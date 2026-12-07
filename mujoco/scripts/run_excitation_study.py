"""How to excite the calibrated arm to get different limit cycles.

Offline only: no hardware interface or network client is imported.

Engines
  mujoco / sofa  native calibrated models (same fitted pressure law)
  replica        NumPy copy of that law plus the 30 rad/s mode integrator.
                 It reproduced the saved native traces of 23 Nov 2026, but it
                 is NOT a native engine run. Label its results as such.

Parts
  recipes     open-loop (forced) loops: line, circles, figure-eight, 2:3
  harmonics   which tip harmonics each regulator produces on its own
  mixing      do two drive frequencies create sum/difference frequencies?
  autonomous  a linear readout of the arm's own state replaces the clock

Caveat for every part: the calibration used only 0/10 psi step recordings, so
all sinusoidal results are extrapolations until tested on the robot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mujoco"))
sys.path.insert(0, str(ROOT / "soft-arm-sofa"))
from soft_robotic_arm.robot_response import PressureResponse, ResponseCalibration

HZ = 20
NAMES = ("A1", "A2", "A3", "A4", "A5", "B", "C", "D")
A1, A5, B, C, D = 0, 4, 5, 6, 7
# name: (window s, [(channel, frequency Hz, peak psi, command delay s)])
RECIPES = {
    "line": (10., [(C, .10, 10, 0.)]),
    "circle_top_view_BCD": (10., [(B, .10, 10, 0.), (C, .10, 10, 6.8), (D, .10, 10, 3.2)]),
    "circle_top_view_CD": (10., [(C, .10, 5, 0.), (D, .10, 10, 7.4)]),
    "circle_vertical_BD": (10., [(B, .10, 10, 0.), (D, .10, 10, 8.0)]),
    "figure_eight_BC": (20., [(B, .05, 10, 0.), (C, .10, 10, 3.5)]),
    "lissajous_2to3_BC": (20., [(B, .10, 10, 0.), (C, .15, 10, 3.9)]),
    "old_BC_quadrature": (10., [(B, .10, 10, 0.), (C, .10, 10, -2.5)]),
}
LAGS = (0, 10, 20, 40)                 # readout taps: 0, 0.5, 1, 2 s
POSITION_NOISE_MM = 0.07               # per axis; from baseline log jitter
PRESSURE_NOISE_PSI = 0.01


def commands(drives, window_s):
    t = np.arange(int(round(window_s * HZ))) / HZ
    u = np.zeros((len(t), 8))
    for channel, f, peak, delay in drives:
        u[:, channel] = peak * (1 - np.cos(2 * np.pi * f * (t - delay))) / 2
    return np.clip(u, 0., 10.)


class ReplicaSim:
    """Same discrete update as the native calibrated models, in NumPy."""

    def __init__(self, integrator="mujoco"):
        self.calibration = c = ResponseCalibration.load()
        self.response = PressureResponse(c)
        self.k, d = c.omega ** 2, 2 * c.omega
        self.den = 1 + c.dt * d + (c.dt * c.dt * self.k if integrator == "sofa" else 0.)
        self.substeps = int(round(1 / HZ / c.dt))
        self.reset()

    def reset(self):
        c = self.calibration
        self.response.reset(None, c.rest_tip, c.rest_rotation, None)
        self.q, self.v = np.zeros(6), np.zeros(6)

    def step(self, command):
        dt = self.calibration.dt
        for _ in range(self.substeps):
            target = self.response.target(command, dt)
            self.v = (self.v + dt * self.k * (target - self.q)) / self.den
            self.q = self.q + dt * self.v
        return {"pose_delta": self.q.copy(), "regulator_pressures": self.response.pressure.copy()}

    def close(self):
        pass


def make_engine(name, integrator="mujoco"):
    if name == "replica":
        return ReplicaSim(integrator)
    if name == "mujoco":
        from soft_robotic_arm.robot_simulator import RobotArmSim
    else:
        from calibrated_arm import RobotArmSim
    return RobotArmSim(control_hz=HZ, visuals=False)


def mechanical_kick(sim, name, displacement_m=(.008, -.008, 0.)):
    shift = np.r_[displacement_m, 0., 0., 0.]
    if name == "replica":
        sim.q = sim.q + shift
    elif name == "mujoco":
        import mujoco
        sim.data.qpos[:] += shift
        mujoco.mj_forward(sim.model, sim.data)
    else:
        sim.dofs.position.value = (np.asarray(sim.dofs.position.value) + shift.reshape(2, 3)).tolist()


def drive(sim, u):
    pose = np.empty((len(u), 6))
    for i, command in enumerate(u):
        pose[i] = sim.step(command)["pose_delta"]
    return pose


def run_open_loop(engine, drives, window_s, total_s=160.):
    sim = make_engine(engine)
    try:
        cycles = int(np.ceil(total_s / window_s))
        wave = commands(drives, window_s)
        pose = drive(sim, np.tile(wave, (cycles, 1)))
    finally:
        sim.close()
    return pose.reshape(cycles, len(wave), 6), wave


def principal(points):
    centred = points - points.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ vt.T, s, vt


def shape_metrics(tip_mm):
    projected, s, vt = principal(tip_mm)
    top = tip_mm[:, :2] - tip_mm[:, :2].mean(axis=0)
    top_s = np.linalg.svd(top, full_matrices=False)[1]
    return {
        "best_plane_size_mm": np.ptp(projected, axis=0)[:2].tolist(),
        "best_plane_axis_ratio": float(s[1] / s[0]),
        "out_of_plane_rms_mm": float(np.sqrt(np.mean(projected[:, 2] ** 2))),
        "plane_tilt_from_horizontal_deg": float(np.degrees(np.arccos(min(1., abs(vt[2, 2]))))),
        "top_view_size_mm": np.ptp(top, axis=0).tolist(),
        "top_view_axis_ratio": float(top_s[1] / top_s[0]),
    }


def part_recipes(engine, output):
    result, traces = {}, {}
    for name, (window, drives) in RECIPES.items():
        cycles, wave = run_open_loop(engine, drives, window)
        tip = cycles[:, :, :3] * 1000
        repeat = [float(np.sqrt(np.mean(np.sum((tip[i] - tip[i - 1]) ** 2, axis=1))))
                  for i in range(1, len(tip))]
        settled = next((i + 2 for i in range(len(repeat)) if max(repeat[i:]) <= 0.1), None)
        result[name] = dict(
            window_s=window,
            drives=[[NAMES[c], f, p, d] for c, f, p, d in drives],
            last_repeat_rms_mm=repeat[-1], first_window_within_0p1mm=settled,
            **shape_metrics(tip[-1]))
        traces[name + "_pose"], traces[name + "_command"] = cycles[-1], wave
    np.savez_compressed(output / "recipes.npz", **traces)
    return result


def spectrum_mm(pose, window_s):
    tip = (pose[:, :3] - pose[:, :3].mean(axis=0)) * 1000
    amplitude = np.linalg.norm(np.abs(np.fft.rfft(tip, axis=0)) * 2 / len(tip), axis=1)
    return amplitude, 1 / window_s


def part_harmonics(engine, output):
    rows = []
    for frequency in (.05, .1, .2):
        for peak in (5., 10.):
            for channel in range(8):
                window = round(1 / frequency, 6)
                cycles, _ = run_open_loop(engine, [(channel, frequency, peak, 0.)], window)
                amplitude, _ = spectrum_mm(cycles[-1], window)
                rows.append(dict(regulator=NAMES[channel], frequency_hz=frequency, peak_psi=peak,
                                 harmonic_amplitude_mm=amplitude[1:7].tolist()))
    return rows


def part_mixing(engine, output):
    result = {}
    for label, a, b in (("A1+A2", 0, 1), ("A1+B", 0, 5), ("B+C", 5, 6), ("A5+D", 4, 7)):
        cycles, _ = run_open_loop(engine, [(a, .10, 10, 0.), (b, .15, 10, 0.)], 20.)
        amplitude, step = spectrum_mm(cycles[-1], 20.)
        at = lambda f: float(amplitude[int(round(f / step))])
        result[label] = {"drive_0.10Hz_mm": at(.10), "drive_0.15Hz_mm": at(.15),
                         "difference_0.05Hz_mm": at(.05), "sum_0.25Hz_mm": at(.25)}
    return result


class Loop:
    """An engine plus the state history that the readout sees."""

    def __init__(self, engine, mode, integrator="mujoco", timing_scale=1., noise_seed=None):
        self.name, self.mode = engine, mode
        self.sim = make_engine(engine, integrator)
        if timing_scale != 1.:
            chain = self.sim.calibration.command_response
            for key in ("delay", "delay_vent", "tau_fill", "tau_vent"):
                setattr(chain, key, getattr(chain, key) * timing_scale)
        self.sim.reset()
        self.rng = None if noise_seed is None else np.random.default_rng(noise_seed)
        self.history, self.tip = [], np.zeros(3)

    def step(self, command):
        obs = self.sim.step(command)
        pose, pressure = np.array(obs["pose_delta"]), np.array(obs["regulator_pressures"])
        self.tip = pose[:3] * 1000
        position, rotation = self.tip.copy(), pose[3:] * 100
        if self.rng is not None:       # rotation is left noise-free
            position += POSITION_NOISE_MM * self.rng.standard_normal(3)
            pressure += PRESSURE_NOISE_PSI * self.rng.standard_normal(8)
        parts = [position, rotation] + ([pressure] if self.mode == "pose+pressure" else [])
        self.history.append(np.concatenate(parts))

    def features(self):
        n = len(self.history)
        return np.r_[np.concatenate([self.history[max(n - 1 - lag, 0)] for lag in LAGS]), 1.]


def train_readout(engine, target, mode, ridge=1e-6, noise_psi=.3, seed=0, total_s=600., washout_s=60.):
    window, drives = RECIPES[target]
    channels = sorted({c for c, *_ in drives})
    rng = np.random.default_rng(seed)
    steps = int(total_s * HZ)
    clean = np.tile(commands(drives, window), (steps // int(window * HZ) + 2, 1))
    loop, noise = Loop(engine, mode), np.zeros(8)
    x, y = [], []
    for k in range(steps):
        noise[channels] = .8 * noise[channels] + .6 * noise_psi * rng.standard_normal(len(channels))
        loop.step(np.clip(clean[k] + noise, 0, 10))
        if k >= washout_s * HZ:
            x.append(loop.features())
            y.append(clean[k + 1, channels])
    loop.sim.close()
    x, y = np.array(x), np.array(y)
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-9
    mean[-1], scale[-1] = 0, 1
    z = (x - mean) / scale
    weights = np.linalg.solve(z.T @ z + ridge * len(z) * np.eye(z.shape[1]), z.T @ y)
    return dict(target=target, mode=mode, channels=channels, mean=mean, scale=scale, weights=weights,
                train_rmse_psi=float(np.sqrt(np.mean((z @ weights - y) ** 2))))


def run_closed_loop(engine, model, warmup_s=60., total_s=300., disturb_at=None, **loop_options):
    window, drives = RECIPES[model["target"]]
    channels = model["channels"]
    wave = commands(drives, window)
    loop = Loop(engine, model["mode"], **loop_options)
    warm = int(warmup_s * HZ)
    for k in range(warm):
        loop.step(wave[k % len(wave)])
    if not warm:
        loop.step(np.zeros(8))
    tip, limited = np.empty((int(total_s * HZ), 3)), 0
    for k in range(len(tip)):          # no clock and no reference from here on
        y = ((loop.features() - model["mean"]) / model["scale"]) @ model["weights"]
        limited += bool(np.any((y < 0) | (y > 10)))
        command = np.zeros(8)
        command[channels] = np.clip(y, 0, 10)
        if disturb_at is not None:
            if disturb_at <= k / HZ < disturb_at + 3:
                command[channels[0]] = min(command[channels[0]] + 4, 10)
            if k == int((disturb_at + 40) * HZ):
                mechanical_kick(loop.sim, engine)
        loop.step(command)
        tip[k] = loop.tip
    loop.sim.close()
    return tip, limited / len(tip)


def distance_to(points, orbit):
    return np.sqrt(((points[:, None, :] - orbit[None, :, :]) ** 2).sum(axis=2).min(axis=1))


def describe(tip, teacher, limited):
    last = tip[-100 * HZ:]
    projected, _, vt = principal(last)
    signal = (last - last.mean(axis=0)) @ vt[0]
    frequency = float(np.argmax(np.abs(np.fft.rfft(signal, n=1 << 17))) * HZ / (1 << 17))
    size = np.ptp(projected, axis=0)[:2]
    return dict(size_mm=size.tolist(), frequency_hz=frequency if size[0] > .1 else None,
                distance_to_teacher_orbit_rms_mm=float(np.sqrt(np.mean(distance_to(last, teacher) ** 2))),
                fraction_of_steps_at_pressure_limit=float(limited))


def autonomous_case(engine, target, mode, teacher, traces):
    model = train_readout(engine, target, mode)
    tests = {
        "after_60s_warmup": dict(),
        "from_rest": dict(warmup_s=0),
        "disturbed": dict(disturb_at=100.),
        "sensor_noise": dict(noise_seed=1),
        "pneumatic_timing_minus_20pct": dict(warmup_s=0, timing_scale=.8),
        "pneumatic_timing_plus_20pct": dict(warmup_s=0, timing_scale=1.2),
    }
    if engine == "replica":
        tests["sofa_style_integrator"] = dict(integrator="sofa")
    rows, steady = {}, None
    for label, options in tests.items():
        tip, limited = run_closed_loop(engine, model, **options)
        rows[label] = describe(tip, teacher, limited)
        traces[f"{target}|{mode}|{label}"] = tip
        if label == "after_60s_warmup":
            steady = tip[-60 * HZ:]
        own = distance_to(tip[-100 * HZ:], steady)
        rows[label]["distance_to_own_steady_orbit_rms_mm"] = float(np.sqrt(np.mean(own ** 2)))
        if label == "disturbed":
            distance = distance_to(tip, steady)
            outside = np.flatnonzero(distance[140 * HZ:] > .5)
            rows[label]["seconds_to_return_within_0p5mm_after_last_disturbance"] = (
                float((outside[-1] + 1) / HZ) if len(outside) else 0.)
    return dict(train_rmse_psi=model["train_rmse_psi"], ridge=1e-6, training_noise_psi=.3, tests=rows)


def part_autonomous(engine, output, targets, modes):
    result, traces = {}, {}
    for target in targets:
        window, drives = RECIPES[target]
        cycles, _ = run_open_loop(engine, drives, window)
        teacher = cycles[-1][:, :3] * 1000
        traces[f"{target}|teacher"] = teacher
        result[target] = {"teacher": shape_metrics(teacher)}
        for mode in modes:
            result[target][mode] = autonomous_case(engine, target, mode, teacher, traces)
            print(f"  autonomous {target} {mode} done", flush=True)
    stem = "autonomous_" + "_".join(targets)
    np.savez_compressed(output / f"{stem}.npz", **traces)
    return result


def part_grid(engine, output):
    """Readout settings tried on the B+D target; 1e-6 / 0.3 was then chosen."""
    window, drives = RECIPES["circle_vertical_BD"]
    teacher = run_open_loop(engine, drives, window)[0][-1][:, :3] * 1000
    rows = []
    for mode in ("pose", "pose+pressure"):
        for ridge in (1e-6, 1e-4, 1e-2):
            for noise in (.3, 1.):
                model = train_readout(engine, "circle_vertical_BD", mode, ridge, noise)
                tip, limited = run_closed_loop(engine, model, total_s=400.)
                rows.append(dict(mode=mode, ridge=ridge, training_noise_psi=noise,
                                 **describe(tip, teacher, limited)))
                print("  grid", mode, ridge, noise, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=("mujoco", "sofa", "replica"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["recipes", "harmonics", "mixing", "autonomous"],
                        choices=("recipes", "harmonics", "mixing", "autonomous", "grid"))
    parser.add_argument("--targets", nargs="+", default=["circle_vertical_BD", "circle_top_view_BCD"],
                        choices=tuple(RECIPES))
    parser.add_argument("--modes", nargs="+", default=["pose", "pose+pressure"],
                        choices=("pose", "pose+pressure"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    functions = {"recipes": part_recipes, "harmonics": part_harmonics, "mixing": part_mixing,
                 "grid": part_grid}
    for part in args.parts:
        print(f"{args.engine}: {part}", flush=True)
        if part == "autonomous":
            value = part_autonomous(args.engine, args.output, args.targets, args.modes)
            stem = "autonomous_" + "_".join(args.targets)
        else:
            value, stem = functions[part](args.engine, args.output), part
        report = {"engine": args.engine, "python": platform.python_version(),
                  "note": ("NumPy replica, not a native engine run" if args.engine == "replica"
                           else "native engine run"),
                  "result": value}
        (args.output / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    print("finished:", args.output)


if __name__ == "__main__":
    main()
