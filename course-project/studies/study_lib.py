"""Post-submission studies for the 7-gain planar soft-arm controller (Phases 1-4 and final test).

The submitted controller, training cases and evaluator are loaded from the untouched
notebook copy, studies/soft-arm-cem.submitted.ipynb. Every rule below is fixed in code
before results exist. Run through soft-arm-studies.ipynb.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
SUBMITTED_NOTEBOOK = HERE / "soft-arm-cem.submitted.ipynb"
SUBMITTED_SHA256 = "4e516aaddd5b971d386fe35539ff2a124cc8d47c4c6c7bfd134661585afa9b8e"
LIB_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

CASE_SEED = 20261113            # training/validation cases never change
BASE_SEED = 20261113            # sampling seed that produced the submitted gains
FULL_SEEDS = [20261113, 1, 2, 3, 4]
SHORT_SEEDS = [20261113, 1, 2]
SLEW_WEIGHT = 0.0015

# Success rule for a design change (means over the six development conditions,
# relative to the submitted controller rerun in the same environment).
RULE = {"max_slew_ratio": 0.70, "max_after2s_ratio": 1.10, "max_push_peak_ratio": 1.10}
# C4 (delay compensation) is built only if 0.1 s delay raises after-2 s RMSE by over 25 %.
C4_TRIGGER = {"delay_s": 0.1, "after2s_ratio": 1.25}

# Report Table IV (initial RMSE, CEM RMSE), used as the preflight gate.
REPORT_RMSE = {"eight_slow": (.997, .872), "eight_fast": (1.293, .880), "eight_push": (1.069, .919),
               "square_slow": (.858, .706), "square_fast": (1.209, .734), "square_push": (.971, .760)}

ABLATIONS = {  # name: (indices fixed at zero, anti-windup on)
    "no_lead": ([2], True), "no_pressure_feedback": ([6], True), "no_integral": ([4], True),
    "no_damping": ([5], True), "no_feedforward": ([0, 1], True), "no_antiwindup": ([], False),
}

# --------------------------------------------------------------------------- submitted code
_NB = None


def nb():
    """Namespace holding the submitted controller, training code and evaluator."""
    global _NB
    if _NB is None:
        from soft_robotic_arm import make_sim
        cells = ["".join(c["source"]) for c in json.loads(SUBMITTED_NOTEBOOK.read_text())["cells"]
                 if c["cell_type"] == "code"]
        core = next(s for s in cells if "class GeneralPlanarPolicy" in s)
        evaluator = next(s for s in cells if "def evaluate_controller" in s)
        space = {"np": np, "make_sim": make_sim, "__name__": "submitted_notebook"}
        exec(core, space)
        exec(evaluator.split("EVALUATION_RESULTS =")[0], space)
        space["_real_make_sim"] = make_sim
        _NB = space
    return _NB


# --------------------------------------------------------------------------- controller
def design(gains, anti_windup=True, rate_limit=None, blend_s=None, delay_comp_s=None):
    return {"gains": [float(g) for g in gains], "anti_windup": bool(anti_windup),
            "rate_limit": rate_limit, "blend_s": blend_s, "delay_comp_s": delay_comp_s}


class StudyPolicy:
    """Submitted policy plus switches. With default switches it is numerically identical."""

    def __init__(self, spec):
        space = nb()
        self.J, self.Jinv = space["PLANAR_JACOBIAN"], space["PLANAR_INVERSE"]
        self.dt = space["PLANAR_DT"]
        self.gains = np.array(spec["gains"], dtype=float)
        self.anti_windup = spec["anti_windup"]
        self.rate_limit = spec["rate_limit"]
        self.reset()

    def reset(self):
        self.integral = np.zeros(2)
        self.filtered_pressure_xy = np.zeros(2)
        self.previous_unbounded = np.zeros(2)
        self.previous_bounded = np.zeros(2)
        self.previous_command = np.full(4, 4.5)

    def compute(self, target, target_velocity, position, velocity, pressures):
        gx, gy, lead, kp, ki, kd, beta = self.gains
        error = target-position
        blocked = (self.previous_unbounded-self.previous_bounded)*error > 1e-12
        if not self.anti_windup:
            blocked = np.zeros(2, dtype=bool)
        self.integral = np.clip(self.integral+np.where(blocked, 0.0, error*self.dt), -0.012, 0.012)
        pressure_xy = self.J @ (pressures-4.5)
        self.filtered_pressure_xy += (self.dt/(0.025+self.dt))*(pressure_xy-self.filtered_pressure_xy)
        desired = (np.array([gx, gy])*target + lead*target_velocity + kp*error
                   + ki*self.integral - kd*velocity)
        effort = desired + beta*(desired-self.filtered_pressure_xy)
        command = np.clip(4.5+self.Jinv@effort, 0.0, 9.0)
        if self.rate_limit is not None:        # limit starts from the 4.5 psi neutral command
            step = self.rate_limit*self.dt
            command = np.clip(command, self.previous_command-step, self.previous_command+step)
        self.previous_command = command.copy()
        self.previous_unbounded = effort.copy()
        self.previous_bounded = self.J@(command-4.5)   # anti-windup sees the limited command
        return np.repeat(command[:, None], 5, axis=1)


def blended(reference, start, blend_s):
    """Internal reference that moves from the measured start onto the true path."""
    def internal(time_s):
        t = np.asarray(time_s, dtype=float)
        u = np.clip(t/blend_s, 0.0, 1.0)
        weight = (u*u*(3.0-2.0*u))[..., None]
        return start + weight*(np.asarray(reference(t), dtype=float)-start)
    return internal


def make_controller(spec, tip_noise=None):
    """(controller, reset) for the submitted evaluator. tip_noise only affects what the controller sees."""
    state = {}

    def reset():
        state.clear()
        state["policy"] = StudyPolicy(spec)
        if tip_noise:
            state["rng"] = np.random.default_rng(tip_noise["seed"])

    def controller(reference, obs):
        t = float(obs["time"])
        position, velocity = obs["tip_pos"][:2].copy(), obs["tip_vel"][:2].copy()
        if tip_noise:
            position += state["rng"].normal(0.0, tip_noise.get("pos_std_m", 0.0), 2)
            velocity += state["rng"].normal(0.0, tip_noise.get("vel_std_m_s", 0.0), 2)
        if spec["blend_s"]:
            if "start" not in state:
                state["start"] = position.copy()
            reference = blended(reference, state["start"], spec["blend_s"])
        preview = spec["delay_comp_s"] or 0.0
        target, target_velocity = nb()["reference_features"](reference, t+preview)
        predicted = position + preview*velocity
        command = state["policy"].compute(target, target_velocity, predicted, velocity,
                                          obs["segment_pressures"])
        return np.clip(command, 0.0, 9.0)

    return controller, reset


# --------------------------------------------------------------------------- training
def rollout_cost(spec, case, slew_weight):
    """Training rollout; same order of operations as the submitted run_planar_rollout."""
    space = nb()
    reference, duration_s, seed, disturbed = case
    dt = space["PLANAR_DT"]
    sim = space["_real_make_sim"](control_hz=100.0, seed=seed)
    policy = StudyPolicy(spec)
    count = int(round(duration_s/dt))
    grid = np.arange(count)*dt
    expected = reference(grid+dt)
    tip_site = sim.model.site("tip").id
    tip_body = int(sim.model.site_bodyid[tip_site])
    errors, commands = [], []
    try:
        obs = sim.reset()
        internal = reference
        if spec["blend_s"]:
            internal = blended(reference, obs["tip_pos"][:2].copy(), spec["blend_s"])
        preview = spec["delay_comp_s"] or 0.0
        targets, velocities = space["reference_features"](internal, grid+preview)
        for i in range(count):
            position, velocity = obs["tip_pos"][:2], obs["tip_vel"][:2]
            command = policy.compute(targets[i], velocities[i], position+preview*velocity,
                                     velocity, obs["segment_pressures"])
            if disturbed:
                force = reference.disturbance(grid[i])
                sim.data.xfrc_applied[:] = 0.0
                sim.data.xfrc_applied[tip_body, :3] = force
                lever = sim.data.site_xpos[tip_site]-sim.data.xipos[tip_body]
                sim.data.xfrc_applied[tip_body, 3:] = np.cross(lever, force)
            obs = sim.step(command)
            errors.append(expected[i]-obs["tip_pos"][:2])
            commands.append(command)
    finally:
        sim.close()
    commands = np.asarray(commands)
    rmse = float(np.sqrt(np.mean(np.linalg.norm(1000.0*np.asarray(errors), axis=1)**2)))
    slew = float(np.sqrt(np.mean(np.diff(commands, axis=0)**2))/dt)
    saturation = float(np.mean((commands <= 1e-9) | (commands >= 9-1e-9)))
    effort = float(np.sqrt(np.mean((commands-4.5)**2)))
    return rmse + slew_weight*slew + 0.025*effort + 0.04*saturation


def search_setup(job):
    """Bounds, start, spread and the map from search vector to the 7 gains."""
    space = nb()
    if job["kind"] == "pid":
        lower = np.zeros(3)
        upper = np.array(job["upper"], dtype=float)
        start = np.array([1.4, 0.3, 0.15])
        std = np.array([0.8, 0.3, 0.13])
        floor = np.array([0.12, 0.06, 0.02])
        ff = job["feedforward"]
        to_gains = lambda v: [ff, ff, v[2], v[0], v[1], v[2], 0.0]
    else:
        lower, upper = space["PLANAR_LOWER"].copy(), space["PLANAR_UPPER"].copy()
        start = space["PLANAR_INITIAL"].copy()
        std = np.array([0.06, 0.06, 0.10, 0.8, 0.3, 0.13, 1.7])
        floor = np.array([0.008, 0.008, 0.02, 0.12, 0.06, 0.02, 0.25])
        for index in job.get("zeroed", []):
            lower[index] = upper[index] = start[index] = 0.0
        to_gains = lambda v: list(v)
    return lower, upper, start, std, floor, to_gains


def run_cem(job):
    """Submitted CEM with the case seed and sampling seed separated."""
    space = nb()
    started = time.time()
    lower, upper, mean, std, floor, to_gains = search_setup(job)
    train_set = space["make_planar_cases"](CASE_SEED, duration_s=8.0)
    validation_set = space["make_planar_cases"](CASE_SEED, duration_s=10.0, validation=True)
    spec_of = lambda v: design(to_gains(v), anti_windup=job.get("anti_windup", True),
                               rate_limit=job.get("rate_limit"), blend_s=job.get("blend_s"))
    score = lambda v, cases: float(np.mean([rollout_cost(spec_of(v), case, job["slew_weight"])
                                            for case in cases]))
    generations, population = job["generations"], job["population"]
    rng = np.random.default_rng(job["sample_seed"])
    best = mean.copy()
    best_cost = score(best, validation_set)
    history = []
    for generation in range(generations):
        samples = np.clip(rng.normal(mean, std, (population, len(mean))), lower, upper)
        samples[0], samples[1] = mean, best
        costs = np.array([score(candidate, train_set) for candidate in samples])
        elite = samples[np.argsort(costs)[:max(4, population//4)]]
        mean = 0.2*mean + 0.8*elite.mean(axis=0)
        std = np.maximum(0.2*std + 0.8*elite.std(axis=0), floor)
        candidates = [samples[np.argmin(costs)], mean]
        validation_costs = [score(candidate, validation_set) for candidate in candidates]
        selected = int(np.argmin(validation_costs))
        if validation_costs[selected] < best_cost:
            best, best_cost = candidates[selected].copy(), validation_costs[selected]
        history.append({"generation": generation+1, "training_cost": float(costs.min()),
                        "validation_cost": best_cost})
    return {"design": spec_of(best), "search_vector": best.tolist(), "validation_cost": best_cost,
            "history": history, "minutes": (time.time()-started)/60}


# --------------------------------------------------------------------------- paths and plants
def figure_eight_points(n=200001):
    phi = np.linspace(0.0, 2*np.pi, n)
    return np.column_stack([np.cos(phi), 0.75*np.sin(2*phi)])


def rounded_square_points(radius=0.3, n=20001):
    c = 1.0-radius
    line = lambda a, b: np.linspace(a, b, n)

    def arc(cx, cy, a0, a1):
        a = np.linspace(a0, a1, n)
        return np.column_stack([cx+radius*np.cos(a), cy+radius*np.sin(a)])
    return np.vstack([line((1, 0), (1, c)), arc(c, c, 0, np.pi/2),
                      line((c, 1), (-c, 1)), arc(-c, c, np.pi/2, np.pi),
                      line((-1, c), (-1, -c)), arc(-c, -c, np.pi, 1.5*np.pi),
                      line((-c, -1), (c, -1)), arc(c, -c, 1.5*np.pi, 2*np.pi),
                      line((1, -c), (1, 0))])


def rose_points(n=200001):
    a = np.linspace(0.0, np.pi, n)
    r = np.cos(3*a)
    return np.column_stack([r*np.cos(a), r*np.sin(a)])


def rounded_pentagon_points(radius=0.2, n=20001):
    half = np.deg2rad(36.0)
    centre_distance = 1.0 - radius/np.sin(np.deg2rad(54.0))

    def arc(k, a0, a1):
        axis = 2*np.pi*k/5
        centre = centre_distance*np.array([np.cos(axis), np.sin(axis)])
        a = axis + np.linspace(a0, a1, n)
        return centre + radius*np.column_stack([np.cos(a), np.sin(a)])
    parts = [arc(0, 0.0, half)]
    for k in range(1, 5):
        nxt = arc(k, -half, half)
        parts += [np.linspace(parts[-1][-1], nxt[0], n), nxt]
    last = arc(0, -half, 0.0)
    parts += [np.linspace(parts[-1][-1], last[0], n), last]
    return np.vstack(parts)


def fourier_points(n=200001):
    c = np.random.default_rng(20271129).standard_normal((2, 3, 2))
    a = np.linspace(0.0, 2*np.pi, n)
    return np.column_stack([sum((c[j, k-1, 0]*np.cos(k*a)+c[j, k-1, 1]*np.sin(k*a))/k
                                for k in (1, 2, 3)) for j in (0, 1)])


PATHS = {"eight": figure_eight_points, "square": rounded_square_points,
         "rose": rose_points, "pentagon": rounded_pentagon_points, "fourier": fourier_points}
_PATH_CACHE = {}


class ClosedPath:
    def __init__(self, name, speed_m_s, radius_m=0.008):
        if name not in _PATH_CACHE:
            _PATH_CACHE[name] = PATHS[name]()
        points = _PATH_CACHE[name]
        self.points = radius_m*points/np.max(np.linalg.norm(points, axis=1))
        self.arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.length, self.speed = float(self.arc[-1]), float(speed_m_s)

    def __call__(self, time_s):
        s = np.mod(np.asarray(time_s, dtype=float)*self.speed, self.length)
        return np.stack([np.interp(s, self.arc, self.points[:, k]) for k in range(2)], axis=-1)


def push_force(newtons, angle_deg):
    vector = newtons*np.array([np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg)), 0.0])
    return lambda t: vector.copy() if 10.0 <= t < 10.5 else np.zeros(3)


def build_sim(plant, control_hz=100.0, seed=0, force_rebuild=False):
    """make_sim with optional plant changes. The controller is never told about them."""
    make_sim = nb()["_real_make_sim"]
    plant = plant or {}
    overrides = dict(plant.get("overrides", {}))
    changes = plant.get("arm", {})
    if not changes and not overrides and not force_rebuild:
        return make_sim(control_hz=control_hz, seed=seed)
    # Every perturbed plant uses this path; preflight checks that it matches make_sim.
    from soft_robotic_arm.calibration import RobotCalibration
    from soft_robotic_arm.simulator import SoftArmSim
    calibration = RobotCalibration.load()
    measured = calibration.simulator_kwargs("parallel", 0.0)
    defaults = {key: measured[key] for key in
                ("sensor_noise_psi", "curvature_coupling", "extension_coupling")}
    defaults.update(overrides)
    cfg = calibration.make_arm_config()
    cfg = dataclasses.replace(cfg, **{field: getattr(cfg, field)*scale
                                      for field, scale in changes.items()})
    return SoftArmSim(cfg=cfg, control_hz=control_hz, seed=seed, reservoir_column=None,
                      strict_segment_commands=True, **defaults)


# --------------------------------------------------------------------------- evaluation
def evaluate(spec, path, speed, push=None, plant=None, seed=2, tip_noise=None):
    space = nb()
    controller, reset = make_controller(spec, tip_noise)
    space["make_sim"] = lambda control_hz=100.0, seed=0: build_sim(plant, control_hz, seed)
    try:
        return space["evaluate_controller"](controller, ClosedPath(path, speed), reset=reset,
                                            duration_s=20.0, seed=seed, disturbance=push)
    finally:
        space["make_sim"] = space["_real_make_sim"]


def metrics(result):
    error = result["errors_mm"]
    return {"rmse_mm": result["rmse_mm"],
            "after2s_mm": float(np.sqrt(np.mean(error[200:]**2))),
            "max_mm": result["max_error_mm"], "max_after2s_mm": float(error[200:].max()),
            "Jp_psi2_s": result["effort_psi2_s"], "tv_psi": result["command_tv_psi"],
            "slew_psi_s": result["command_slew_rms_psi_s"], "limits_pct": result["at_limits_pct"],
            "peak_step_psi": float(np.abs(np.diff(result["commands"], axis=0)).max()),
            "finite": bool(np.all(np.isfinite(result["tips"])))}


def push_metrics(pushed, slow):
    times = np.round(pushed["times"], 6)
    separation = 1000*np.linalg.norm(pushed["tips"]-slow["tips"], axis=1)
    delay = None
    for i in np.flatnonzero(times >= 10.5):
        window = separation[i:i+51]
        if len(window) == 51 and np.all(window <= 0.5):
            delay = float(times[i]-10.5)
            break
    return {"peak_mm": float(separation[times > 10.0].max()), "recovery_s": delay,
            "extra_Jp_psi2_s": pushed["effort_psi2_s"]-slow["effort_psi2_s"]}


def condition_set(spec, which="dev", plant=None, seed=2, tip_noise=None):
    """All development (report) or final-test conditions for one controller and plant."""
    if which == "dev":
        shapes, slow, fast = ("eight", "square"), 0.005, 0.010
        pushes = {"push": (0.05, 0.0)}
    else:
        shapes, slow, fast = ("rose", "pentagon", "fourier"), 0.0075, 0.0125
        pushes = {"push_minus_y": (0.05, 270.0), "push_diagonal": (0.05, 45.0)}
    rows, pushed_rows = {}, {}
    for shape in shapes:
        base = evaluate(spec, shape, slow, None, plant, seed, tip_noise)
        rows[f"{shape}_slow"] = metrics(base)
        rows[f"{shape}_fast"] = metrics(evaluate(spec, shape, fast, None, plant, seed, tip_noise))
        for name, (newtons, angle) in pushes.items():
            run = evaluate(spec, shape, slow, push_force(newtons, angle), plant, seed, tip_noise)
            rows[f"{shape}_{name}"] = metrics(run)
            pushed_rows[f"{shape}_{name}"] = push_metrics(run, base)
    values = list(rows.values())
    mean = lambda key: float(np.mean([r[key] for r in values]))
    summary = {"rmse_mm": mean("rmse_mm"), "after2s_mm": mean("after2s_mm"),
               "slew_psi_s": mean("slew_psi_s"), "Jp_psi2_s": mean("Jp_psi2_s"),
               "limits_pct": mean("limits_pct"),
               "push_peak_mm": float(np.mean([p["peak_mm"] for p in pushed_rows.values()])),
               "unrecovered": sum(p["recovery_s"] is None for p in pushed_rows.values()),
               "all_finite": all(r["finite"] for r in values)}
    return {"summary": summary, "conditions": rows, "push": pushed_rows}


def push_sweep(spec, newtons, angle):
    rows = {}
    for shape in ("eight", "square"):
        base = evaluate(spec, shape, 0.005)
        rows[shape] = push_metrics(evaluate(spec, shape, 0.005, push_force(newtons, angle)), base)
    return rows


def run_job(job):
    task = job["task"]
    if task == "cem":
        return run_cem(job)
    if task == "set":
        return condition_set(job["design"], job.get("which", "dev"), job.get("plant"),
                             job.get("seed", 2), job.get("tip_noise"))
    if task == "sweep":
        return push_sweep(job["design"], job["newtons"], job["angle"])
    raise ValueError(task)


# --------------------------------------------------------------------------- job runner
class Study:
    def __init__(self, root=None, generations=16, population=24, workers=None, check_report=True):
        self.root = Path(root or HERE/"results"/"study")
        (self.root/"jobs").mkdir(parents=True, exist_ok=True)
        self.generations, self.population = generations, population
        self.workers = workers or max(1, (os.cpu_count() or 4)-2)
        self.check_report = check_report
        self.started = time.time()

    def status(self, stage, **extra):
        (self.root/"progress.json").write_text(json.dumps(
            {"stage": stage, "updated": time.strftime("%H:%M:%S"),
             "hours_this_session": round((time.time()-self.started)/3600, 3), **extra}, indent=1))

    def run(self, stage, jobs):
        """Run {name: job} in parallel. Finished jobs are saved and reused after a restart."""
        results, pending = {}, {}
        for name, job in jobs.items():
            path = self.root/"jobs"/f"{name}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["job"] == json.loads(json.dumps(job)) and saved["lib_sha256"] == LIB_SHA256:
                    results[name] = saved["result"]
                    continue
            pending[name] = job
        total, done = len(jobs), len(results)
        print(f"{stage}: {total} jobs, {done} already saved, {self.workers} workers", flush=True)
        self.status(stage, done=done, total=total)
        if pending:
            with ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn")) as pool:
                futures = {pool.submit(run_job, job): name for name, job in pending.items()}
                for future in as_completed(futures):
                    name = futures[future]
                    result = future.result()
                    (self.root/"jobs"/f"{name}.json").write_text(json.dumps(
                        {"job": pending[name], "lib_sha256": LIB_SHA256, "result": result}))
                    results[name] = result
                    done += 1
                    self.status(stage, done=done, total=total, last=name)
                    if done % 10 == 0 or done == total or pending[name]["task"] == "cem":
                        print(f"  {done}/{total}  {name}  ({(time.time()-self.started)/60:.1f} min)",
                              flush=True)
        return results

    def save(self, name, data):
        (self.root/f"{name}.json").write_text(json.dumps(data, indent=1))

    def load(self, name):
        return json.loads((self.root/f"{name}.json").read_text())

    def cem_job(self, sample_seed, kind="full", slew_weight=SLEW_WEIGHT, **extra):
        return {"task": "cem", "kind": kind, "sample_seed": sample_seed, "slew_weight": slew_weight,
                "generations": self.generations, "population": self.population, **extra}


def set_job(spec, **extra):
    return {"task": "set", "design": spec, **extra}


# --------------------------------------------------------------------------- preflight
def plant_effects():
    """Build every perturbed plant once and confirm that it changes the simulator output."""
    def trace(plant, seed=2):
        sim = build_sim(plant, seed=seed)
        rng = np.random.default_rng(0)
        out = []
        try:
            sim.reset()
            for i in range(150):
                if i % 25 == 0:
                    command = np.repeat(rng.uniform(1, 8, 4)[:, None], 5, axis=1)
                obs = sim.step(command)
                out.append(np.r_[obs["tip_pos"], obs["segment_pressures"]])
        finally:
            sim.close()
        return np.array(out)
    nominal = trace(None)
    effects = {}
    for name, extra in perturbations().items():
        label = name.split("#")[0]
        if "plant" in extra and label not in effects:
            effects[label] = not np.allclose(trace(extra["plant"]), nominal, atol=1e-12, rtol=0)
    return effects


def preflight(study):
    study.status("preflight")
    space = nb()
    checks = {}
    digest = hashlib.sha256(SUBMITTED_NOTEBOOK.read_bytes()).hexdigest()
    checks["submitted notebook unchanged"] = digest == SUBMITTED_SHA256
    submitted = design(space["PLANAR_TRAINED"])
    cases = space["make_planar_cases"](CASE_SEED, duration_s=10.0, validation=True)[:2]
    checks["training rollout matches submitted code"] = all(
        abs(rollout_cost(submitted, case, SLEW_WEIGHT)
            - space["run_planar_rollout"](space["PLANAR_TRAINED"], *case)["cost"]) < 1e-12
        for case in cases)
    original = build_sim(None, seed=2)
    rebuilt = build_sim(None, seed=2, force_rebuild=True)
    try:
        original.reset(), rebuilt.reset()
        same = True
        rng = np.random.default_rng(0)
        for _ in range(200):
            command = np.repeat(rng.uniform(0, 9, 4)[:, None], 5, axis=1)
            a, b = original.step(command), rebuilt.step(command)
            same &= all(np.allclose(a[k], b[k], atol=1e-12, rtol=0)
                        for k in ("tip_pos", "segment_pressures"))
    finally:
        original.close(), rebuilt.close()
    checks["rebuilt simulator matches make_sim"] = bool(same)
    effects = plant_effects()
    jobs = {"base_initial": set_job(design(space["PLANAR_INITIAL"])),
            "base_submitted": set_job(submitted)}
    base = study.run("preflight baselines", jobs)
    direct = condition_set(submitted)
    checks["worker process matches main process"] = abs(
        direct["summary"]["rmse_mm"] - base["base_submitted"]["summary"]["rmse_mm"]) < 1e-12
    if study.check_report:
        checks["report Table IV reproduced"] = all(
            abs(base[key]["conditions"][condition]["rmse_mm"]-values[i]) <= 0.0005+1e-9
            for i, key in enumerate(("base_initial", "base_submitted"))
            for condition, values in REPORT_RMSE.items())
    import mujoco
    import soft_robotic_arm
    versions = {"python": platform.python_version(), "mujoco": mujoco.__version__,
                "numpy": np.__version__, "soft_robotic_arm": soft_robotic_arm.__version__,
                "platform": platform.platform()}
    ineffective = [name for name, changed in effects.items() if not changed]
    study.save("preflight", {"checks": checks, "versions": versions, "lib_sha256": LIB_SHA256,
                             "plant_tests_without_effect": ineffective})
    print("Plant settings with no effect on the simulator:", ineffective or "none")
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ")+name)
    if not all(checks.values()):
        study.status("FAILED preflight", checks=checks)
        raise RuntimeError("Preflight failed; stop and investigate before running any study.")
    return base


# --------------------------------------------------------------------------- phases 1 and 2
def phase1(study):
    space = nb()
    jobs = {f"cem_full_s{s}": study.cem_job(s) for s in FULL_SEEDS}
    for name, (zeroed, anti_windup) in ABLATIONS.items():
        for s in SHORT_SEEDS:
            jobs[f"cem_{name}_s{s}"] = study.cem_job(s, zeroed=zeroed, anti_windup=anti_windup)
    searches = study.run("phase 1 optimizer runs", jobs)
    reproduced = np.allclose(searches[f"cem_full_s{BASE_SEED}"]["design"]["gains"],
                             space["PLANAR_TRAINED"], atol=1e-9, rtol=0)
    if study.check_report and not reproduced:
        study.status("FAILED: seed 20261113 did not reproduce submitted gains")
        raise RuntimeError("Study CEM does not reproduce the submitted gains.")
    evaluations = {f"dev_{name}": set_job(result["design"]) for name, result in searches.items()}
    for name, (zeroed, anti_windup) in ABLATIONS.items():
        gains = space["PLANAR_TRAINED"].copy()
        gains[zeroed] = 0.0
        evaluations[f"dev_noretune_{name}"] = set_job(design(gains, anti_windup=anti_windup))
    dev = study.run("phase 1 evaluations", evaluations)
    study.save("phase1", {"searches": searches, "dev": dev, "reproduced_submitted": bool(reproduced)})


def phase2(study):
    """Matched PID searches. A search that ends within 2 % of an upper bound is widened and rerun."""
    active = {f"{label}_s{s}": study.cem_job(s, kind="pid", feedforward=ff, upper=[20.0, 30.0, 3.0])
              for label, ff in (("pid", 0.0), ("pidff", 1.0)) for s in FULL_SEEDS}
    final = {}
    for widening in range(4):
        results = study.run(f"phase 2 PID search, round {widening+1}",
                            {f"cem_{key}_w{widening}": job for key, job in active.items()})
        again = {}
        for key, job in active.items():
            result = results[f"cem_{key}_w{widening}"]
            upper = np.array(job["upper"])
            near = np.array(result["search_vector"]) > 0.98*upper
            final[key] = {**result, "upper": job["upper"], "widenings": widening,
                          "at_upper_bound": bool(near.any())}
            if near.any() and widening < 3:
                again[key] = {**job, "upper": np.where(near, 2*upper, upper).tolist()}
        active = again
        if not active:
            break
    dev = study.run("phase 2 evaluations",
                    {f"dev_{key}": set_job(result["design"]) for key, result in final.items()})
    study.save("phase2", {"searches": final, "dev": dev})


# --------------------------------------------------------------------------- phase 3
def perturbations():
    items = {"nominal": {}}
    for scale in (0.75, 1.25, 1.5):
        items[f"tip_mass_x{scale}"] = {"plant": {"arm": {"tip_mass": scale}}}
    for tau in (0.4, 0.8, 1.0):
        items[f"lag_{tau}s"] = {"plant": {"arm": {"tau_pneumatic": tau/0.6}}}
    for delay in (0.05, 0.1, 0.2, 0.5):
        items[f"delay_{delay}s"] = {"plant": {"overrides": {"actuator_delay_s": delay}}}
    for label, gain in (("all_x0.85", 0.85), ("all_x1.15", 1.15), ("col1_x0.8", [0.8, 1, 1, 1])):
        items[f"gain_{label}"] = {"plant": {"overrides": {"actuator_pressure_gain": gain}}}
    for bias in (-0.25, 0.25):
        items[f"bias_col1_{bias}psi"] = {"plant": {"overrides": {
            "actuator_pressure_bias_psi": [bias, 0.0, 0.0, 0.0]}}}
    for scale in (0.8, 1.2):
        items[f"stiffness_x{scale}"] = {"plant": {"arm": {"base_stiffness": scale}}}
    for noise in (0.02, 0.1):
        for k in range(5):
            items[f"pouch_noise_{noise}psi#{k}"] = {
                "plant": {"overrides": {"sensor_noise_psi": noise}}, "seed": 2+k}
    for label, key, std in (("tip_pos_0.1mm", "pos_std_m", 1e-4), ("tip_pos_0.5mm", "pos_std_m", 5e-4),
                            ("tip_vel_1mm_s", "vel_std_m_s", 1e-3), ("tip_vel_5mm_s", "vel_std_m_s", 5e-3)):
        for k in range(5):
            items[f"{label}#{k}"] = {"tip_noise": {key: std, "seed": 100+k}}
    return items


def robustness(study, stage, designs):
    jobs = {f"rob_{who}__{name}": set_job(spec, **extra)
            for who, spec in designs.items() for name, extra in perturbations().items()}
    sets = study.run(stage+" plant and noise tests", jobs)
    sweep_jobs = {f"sweep_{who}__{newtons}N_{angle}deg":
                  {"task": "sweep", "design": spec, "newtons": newtons, "angle": angle}
                  for who, spec in designs.items()
                  for newtons in (0.025, 0.05, 0.1, 0.15) for angle in range(0, 360, 45)}
    sweeps = study.run(stage+" push sweep", sweep_jobs)
    return {"sets": sets, "sweeps": sweeps}


def reference_designs(study):
    space = nb()
    p2 = study.load("phase2")["searches"]
    return {"initial": design(space["PLANAR_INITIAL"]), "submitted": design(space["PLANAR_TRAINED"]),
            "pid": p2[f"pid_s{BASE_SEED}"]["design"], "pidff": p2[f"pidff_s{BASE_SEED}"]["design"]}


def phase3(study):
    study.save("phase3", robustness(study, "phase 3", reference_designs(study)))


# --------------------------------------------------------------------------- phase 4 and selection
def screen(summary, base):
    checks = {
        "slew": summary["slew_psi_s"] <= RULE["max_slew_ratio"]*base["slew_psi_s"],
        "after2s": summary["after2s_mm"] <= RULE["max_after2s_ratio"]*base["after2s_mm"],
        "push_peak": summary["push_peak_mm"] <= RULE["max_push_peak_ratio"]*base["push_peak_mm"],
        "finite": summary["all_finite"]}
    return {**checks, "passes": all(checks.values())}


def select(candidates, base):
    """Pre-set choice: among passing designs, lowest after-2 s RMSE, then lowest slew."""
    passing = [name for name, c in candidates.items() if screen(c["summary"], base)["passes"]]
    if not passing:
        return None
    return min(passing, key=lambda n: (candidates[n]["summary"]["after2s_mm"],
                                       candidates[n]["summary"]["slew_psi_s"]))


def phase4(study):
    space = nb()
    variants = {}
    for weight in (0.006, 0.015, 0.05):
        variants[f"C1_slew_weight_{weight}"] = {"slew_weight": weight}
    for limit in (100.0, 50.0, 25.0, 10.0):
        variants[f"C2_rate_limit_{limit:g}"] = {"rate_limit": limit}
    for blend in (0.25, 0.5, 1.0, 2.0):
        variants[f"C3_startup_blend_{blend:g}s"] = {"blend_s": blend}
    jobs = {f"cem_{name}_s{s}": study.cem_job(s, **extra)
            for name, extra in variants.items() for s in SHORT_SEEDS}
    searches = study.run("phase 4 optimizer runs", jobs)
    dev = study.run("phase 4 evaluations",
                    {f"dev_{name}": set_job(r["design"]) for name, r in searches.items()})
    # The design version of each variant uses the same sampling seed as the submission.
    candidates = {name: {"design": searches[f"cem_{name}_s{BASE_SEED}"]["design"],
                         "summary": dev[f"dev_cem_{name}_s{BASE_SEED}"]["summary"],
                         "seed_passes": None} for name in variants}

    robust = study.load("phase3")["sets"]
    base = robust["rob_submitted__nominal"]["summary"]
    delayed = robust[f"rob_submitted__delay_{C4_TRIGGER['delay_s']}s"]["summary"]
    c4_ratio = delayed["after2s_mm"]/base["after2s_mm"]
    c4 = {"ratio": c4_ratio, "triggered": bool(c4_ratio > C4_TRIGGER["after2s_ratio"])}
    if c4["triggered"]:
        specs = {f"C4_delay_comp_{td:g}s": design(space["PLANAR_TRAINED"], delay_comp_s=td)
                 for td in (0.05, 0.1, 0.2)}
        nominal = study.run("phase 4 delay compensation",
                            {f"dev_{n}": set_job(s) for n, s in specs.items()})
        delays = (0.05, 0.1, 0.2, 0.5)
        under_delay = study.run("phase 4 delay compensation under delay", {
            f"c4_{n}__delay_{d}s": set_job(s, plant={"overrides": {"actuator_delay_s": d}})
            for n, s in specs.items() for d in delays})
        for n, s in specs.items():
            candidates[n] = {"design": s, "summary": nominal[f"dev_{n}"]["summary"],
                             "seed_passes": None}
        c4["under_delay"] = {n: v["summary"] for n, v in under_delay.items()}

    for name, extra in variants.items():
        candidates[name]["seed_passes"] = sum(
            screen(dev[f"dev_cem_{name}_s{s}"]["summary"], base)["passes"] for s in SHORT_SEEDS)
    study.save("phase4", {"searches": searches, "dev": dev, "candidates": candidates,
                          "base": base, "c4": c4})

    # Freeze the choice before the final test is run. An existing choice is never changed.
    frozen = study.root/"selection.json"
    if not frozen.exists():
        chosen = select(candidates, base)
        study.save("selection", {
            "rule": RULE, "base_summary": base, "chosen": chosen,
            "design": candidates[chosen]["design"] if chosen else design(space["PLANAR_TRAINED"]),
            "screen": {n: {**screen(c["summary"], base), "seed_passes": c["seed_passes"]}
                       for n, c in candidates.items()},
            "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    selection = study.load("selection")
    print("Selected change:", selection["chosen"] or "none passed; keep the submitted controller")
    if selection["chosen"]:
        study.save("final_robustness",
                   robustness(study, "selected design", {"selected": selection["design"]}))


# --------------------------------------------------------------------------- final test
def final_test(study):
    target = study.root/"final_test.json"
    if target.exists():
        print("The final test has already run; saved results are kept.")
        return
    selection = study.load("selection")
    designs = reference_designs(study)
    if selection["chosen"]:
        designs["selected"] = selection["design"]
    results = study.run("final test", {f"final_{who}": set_job(spec, which="final", seed=3)
                                       for who, spec in designs.items()})
    study.save("final_test", {"designs": designs, "results": results,
                              "selection_frozen_at": selection["frozen_at"]})
