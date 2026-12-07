"""Gymnasium environment for planar tip tracking, with the randomization the CEM controller lacked.

Each episode: a random training signal from the submitted notebook (multisine, chirp or
waypoints; never a test path), an optional random tip push, and, when randomize=True, random
actuator delay (0-120 ms), tip-measurement noise, pouch-pressure noise and plant changes
(tip mass, pressure lag, stiffness, actuator gain and bias). The policy is never told the
condition. Reward = -(per-step version of the CEM training cost), so RL and CEM optimise the
same objective; only the conditions differ.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

STUDIES = Path(__file__).resolve().parents[1]
if str(STUDIES) not in sys.path:
    sys.path.insert(0, str(STUDIES))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import gymnasium as gym                               # noqa: E402
from gymnasium import spaces                          # noqa: E402

import study_lib                                      # noqa: E402
from rl_features import (DT, OBS_DIM, RES_OBS_DIM, Features, NumpyPolicy,  # noqa: E402
                         ResidualFeatures, command_from_action, executed_action)

KINDS = ("multisine", "chirp", "waypoints")
SLEW_WEIGHT = 0.0015          # same weights as the CEM training cost
EFFORT_WEIGHT, SATURATION_WEIGHT = 0.025, 0.04
FAIL_MM, FAIL_PENALTY = 40.0, 50.0
TRAIN_SEEDS = (30_000_000, 2_000_000_000)   # disjoint from CEM case seeds and validation seeds
VALIDATION_SEED = 900_000
RESIDUAL_WEIGHT = 0.5         # stage 2: cost per unit squared correction, keeps it near zero
STAGE1_DELAY = (0.6, 0.12)    # (probability, max s) of a random actuator delay
STAGE2_DELAY = (0.7, 0.15)
NO_DELAY = (0.0, 0.0)          # --no-delay: the course plant, which has no actuator delay


def sample_condition(rng, randomize=True, delay=STAGE1_DELAY):
    condition = {"kind": str(rng.choice(KINDS)),
                 "ref_seed": int(rng.integers(*TRAIN_SEEDS)),
                 "sim_seed": int(rng.integers(0, 2**31-1)),
                 "push": bool(rng.random() < 0.5), "plant": {}, "tip_noise": None}
    if not randomize:
        return condition
    arm, overrides = {}, {}
    if rng.random() < delay[0]:
        overrides["actuator_delay_s"] = float(rng.uniform(0.0, delay[1]))
    if rng.random() < 0.3:
        arm["tip_mass"] = float(rng.uniform(0.75, 1.5))
    if rng.random() < 0.3:
        arm["tau_pneumatic"] = float(rng.uniform(0.4, 1.0)/0.6)
    if rng.random() < 0.3:
        arm["base_stiffness"] = float(rng.uniform(0.8, 1.2))
    if rng.random() < 0.3:
        overrides["actuator_pressure_gain"] = [float(g) for g in rng.uniform(0.8, 1.2, 4)]
    if rng.random() < 0.2:
        overrides["actuator_pressure_bias_psi"] = [float(b) for b in rng.uniform(-0.3, 0.3, 4)]
    if rng.random() < 0.3:
        overrides["sensor_noise_psi"] = float(rng.uniform(0.0, 0.1))
    if arm or overrides:
        condition["plant"] = {"arm": arm, "overrides": overrides}
    if rng.random() < 0.4:
        condition["tip_noise"] = {"pos_std_m": float(rng.uniform(0.0, 2e-4)),
                                  "vel_std_m_s": float(rng.uniform(0.0, 2e-3))}
    return condition


def validation_conditions(include_delay=True):
    """Fixed model-selection set (training-style signals, new seeds; not the test set).
    include_delay=False drops the delayed episodes (no-delay training)."""
    out = []
    for i in range(6):
        base = {"kind": KINDS[i % 3], "ref_seed": VALIDATION_SEED+i, "sim_seed": VALIDATION_SEED+i,
                "push": i % 2 == 1, "plant": {}, "tip_noise": None}
        out.append({**base, "label": f"nominal_{i}"})
        if i < 4:
            for delay in ((0.05, 0.1) if include_delay else ()):
                out.append({**base, "plant": {"overrides": {"actuator_delay_s": delay}},
                            "label": f"delay{int(delay*1000)}ms_{i}"})
            out.append({**base, "tip_noise": {"pos_std_m": 1e-4, "vel_std_m_s": 0.0},
                        "label": f"tipnoise_{i}"})
    return out


class SoftArmTrackEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, duration_s=8.0, randomize=True, residual=False, delay=None,
                 residual_weight=RESIDUAL_WEIGHT):
        """residual=True (stage 2): the action is a correction added to the CEM action.
        delay: (probability, max s) of a random actuator delay; None = the stage default."""
        self.duration_s, self.randomize, self.residual = float(duration_s), randomize, residual
        self.delay = delay if delay is not None else (STAGE2_DELAY if residual else STAGE1_DELAY)
        self.residual_weight = float(residual_weight)
        self.obs_dim = RES_OBS_DIM if residual else OBS_DIM
        self.observation_space = spaces.Box(-50.0, 50.0, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.sim = None
        self.features = ResidualFeatures() if residual else Features()

    # ------------------------------------------------------------------ helpers
    def _close_sim(self):
        if self.sim is not None:
            try:
                self.sim.close()
            finally:
                self.sim = None

    def _observe(self, obs):
        position = np.asarray(obs["tip_pos"], dtype=float)[:2].copy()
        velocity = np.asarray(obs["tip_vel"], dtype=float)[:2].copy()
        noise = self.condition["tip_noise"]
        if noise:
            position += self.noise_rng.normal(0.0, noise.get("pos_std_m", 0.0), 2)
            velocity += self.noise_rng.normal(0.0, noise.get("vel_std_m_s", 0.0), 2)
        observation, teacher = self.features.observe(self.reference, float(obs["time"]), position,
                                                     velocity, obs["segment_pressures"])
        self.teacher = teacher
        return observation

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._close_sim()
        condition = (options or {}).get("condition")
        self.condition = condition or sample_condition(self.np_random, self.randomize, self.delay)
        space = study_lib.nb()
        self.reference = space["GeneralTrainingReference"](self.condition["kind"],
                                                           self.condition["ref_seed"],
                                                           self.duration_s)
        self.sim = study_lib.build_sim(self.condition["plant"] or None, 100.0,
                                       self.condition["sim_seed"])
        site = self.sim.model.site("tip").id
        self.tip_site, self.tip_body = site, int(self.sim.model.site_bodyid[site])
        self.noise_rng = np.random.default_rng(self.condition["sim_seed"]+7)
        self.count = int(round(self.duration_s/DT))
        self.index, self.previous_command = 0, None
        self.features.reset()
        self.last_obs = self.sim.reset()
        observation = self._observe(self.last_obs)
        return observation, {"teacher_action": self.teacher.copy(), "condition": self.condition}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        correction = 0.0
        if self.residual:
            correction = float(np.sum(action**2))
            action = executed_action(self.teacher, action)
        self.features.record(action)
        command = command_from_action(action)
        time_s = self.index*DT
        if self.condition["push"]:
            force = self.reference.disturbance(time_s)
            self.sim.data.xfrc_applied[:] = 0.0
            self.sim.data.xfrc_applied[self.tip_body, :3] = force
            lever = self.sim.data.site_xpos[self.tip_site]-self.sim.data.xipos[self.tip_body]
            self.sim.data.xfrc_applied[self.tip_body, 3:] = np.cross(lever, force)
        failed = False
        try:
            obs = self.sim.step(np.repeat(command[:, None], 5, axis=1))
            tip = np.asarray(obs["tip_pos"], dtype=float)[:2]
            error_mm = float(1000.0*np.linalg.norm(np.asarray(self.reference(time_s+DT))-tip))
            if np.isfinite(error_mm):
                failed = error_mm > FAIL_MM
            else:
                obs, error_mm, failed = self.last_obs, FAIL_MM, True
        except Exception:                      # simulator blow-up counts as a failure
            obs, error_mm, failed = self.last_obs, FAIL_MM, True
        slew = 0.0 if self.previous_command is None else \
            float(np.sqrt(np.mean((command-self.previous_command)**2))/DT)
        effort = float(np.sqrt(np.mean((command-4.5)**2)))
        saturation = float(np.mean((command <= 1e-9) | (command >= 9-1e-9)))
        cost = error_mm + SLEW_WEIGHT*slew + EFFORT_WEIGHT*effort + SATURATION_WEIGHT*saturation
        reward_cost = cost + self.residual_weight*correction   # reported cost stays the CEM cost
        self.previous_command, self.last_obs = command, obs
        self.index += 1
        reward = -reward_cost - (FAIL_PENALTY if failed else 0.0)
        truncated = (not failed) and self.index >= self.count
        observation = self._observe(obs) if not failed else \
            np.zeros(self.obs_dim, dtype=np.float32)
        info = {"teacher_action": self.teacher.copy() if not failed else np.zeros(2),
                "error_mm": error_mm, "slew": slew, "cost": cost, "command": command}
        if failed or truncated:
            self._close_sim()
        return observation, float(reward), failed, truncated, info

    def close(self):
        self._close_sim()


# ---------------------------------------------------------------------- worker functions
def _make_policy(layers):
    return None if layers is None else NumpyPolicy(layers["layers"], layers["activation"])


def collect_episode(task):
    """DAgger data: states visited by a teacher/student mix, labelled with the teacher's action.

    task: {"seed", "layers" (None = teacher only), "beta" (prob. of executing the teacher),
           "action_noise" (Gaussian std on executed actions), "duration_s", "randomize"}
    """
    rng = np.random.default_rng(task["seed"])
    env = SoftArmTrackEnv(task.get("duration_s", 8.0), task.get("randomize", True),
                          delay=task.get("delay"))
    policy = _make_policy(task.get("layers"))
    observations, labels = [], []
    observation, info = env.reset(seed=int(task["seed"]))
    teacher, done, total = info["teacher_action"], False, 0.0
    while not done:
        observations.append(observation)
        labels.append(teacher)
        use_teacher = policy is None or rng.random() < task.get("beta", 1.0)
        action = teacher if use_teacher else policy(observation)
        action = np.clip(action + rng.normal(0.0, task.get("action_noise", 0.0), 2), -1, 1)
        observation, reward, terminated, truncated, info = env.step(action)
        teacher, total, done = info["teacher_action"], total+reward, terminated or truncated
    env.close()
    return {"obs": np.asarray(observations, np.float32), "act": np.asarray(labels, np.float32),
            "return": total, "steps": len(labels), "failed": bool(terminated)}


def run_episode(task):
    """Deterministic episode on a fixed condition. task: {"condition", "layers" or "teacher"}."""
    residual = task.get("residual", False)
    env = SoftArmTrackEnv(task.get("duration_s", 8.0), randomize=False, residual=residual)
    policy = "teacher" if task.get("layers") == "teacher" else _make_policy(task["layers"])
    observation, info = env.reset(options={"condition": task["condition"]})
    teacher, done = info["teacher_action"], False
    costs, errors, slews, commands = [], [], [], []
    while not done:
        if policy == "teacher":
            action = np.zeros(2) if residual else teacher
        else:
            action = policy(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        teacher, done = info["teacher_action"], terminated or truncated
        costs.append(info["cost"] + (FAIL_PENALTY if terminated else 0.0))
        errors.append(info["error_mm"])
        slews.append(info["slew"])
        commands.append(info["command"])
    env.close()
    errors, commands = np.asarray(errors), np.asarray(commands)
    at_limits = float(np.mean((commands <= 1e-9) | (commands >= 9-1e-9)))
    return {"label": task["condition"].get("label", ""), "cost": float(np.mean(costs)),
            "rmse_mm": float(np.sqrt(np.mean(errors**2))),
            "after2s_mm": float(np.sqrt(np.mean(errors[200:]**2))) if len(errors) > 200 else None,
            "slew_psi_s": float(np.sqrt(np.mean(np.diff(commands, axis=0)**2))/DT)
            if len(commands) > 1 else 0.0,
            "limits_pct": 100*at_limits, "failed": bool(terminated)}
