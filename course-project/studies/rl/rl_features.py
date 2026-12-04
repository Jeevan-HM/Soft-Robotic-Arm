"""Observation features, CEM teacher and a NumPy-only deployable RL controller.

Needs only NumPy. Shared by training (rl_env.py, train_rl.py), evaluation and deployment, so
the policy sees exactly the same features everywhere.

Action: a in [-1, 1]^2, the planar effort u = a * EFFORT_SCALE (metres of pressure-implied tip
displacement). The fixed kinematic allocation c = clip(4.5 + J+ u, 0, 9) psi is the same one the
seven-gain controller uses; |u_x| or |u_y| = EFFORT_SCALE drives a column pair to 0 and 9 psi, so
clipping a to [-1, 1] loses nothing.

Observation (36 values, hand-scaled to roughly unit size):
  target r (mm/10), target velocity v_r (mm/s / 20), error e = r - p (mm),
  CEM integrator state I (/0.012), tip velocity v (mm/s / 20),
  filtered pressure-implied position f (mm/10), tip position p (mm/10),
  preview errors r(t+h) - p for h = 0.05, 0.1, 0.2 s (mm/5), last 8 actions.
I and f come from running the seven-gain law in shadow mode on the measurements: they are a
deterministic function of the measurement history, so the deployed policy can compute them too.
With these inputs the teacher action is an exact function of the observation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

K = 0.0018102327726200842
J = np.array([[K, 0.0, -K, 0.0], [0.0, 0.0018102327726200844, 0.0, -0.0018102327726200842]])
J_INV = np.linalg.pinv(J)
DT, WINDOW = 0.01, 0.08
EFFORT_SCALE = 9.0*K                     # m; beyond this a column pair is at 0 / 9 psi
CEM_GAINS = np.array([0.9594914757364872, 0.9967148526240908, 0.4768526684561184,
                      2.401216951686087, 0.5830760863534512, 0.24609695719934505,
                      5.966712640687534])   # gx, gy, lead, Kp, Ki, Kd, beta (submitted)
HISTORY = 8
PREVIEW_S = (0.05, 0.1, 0.2)
OBS_DIM = 14 + 2*len(PREVIEW_S) + 2*HISTORY


def reference_features(reference, time_s):
    """Same as the submitted notebook: r(t+dt) and an 80 ms central difference."""
    target = np.asarray(reference(time_s+DT), dtype=float)
    before = np.asarray(reference(time_s+DT-WINDOW), dtype=float)
    after = np.asarray(reference(time_s+DT+WINDOW), dtype=float)
    return target, (after-before)/(2*WINDOW)


def command_from_action(action):
    """(4,) column pressures in psi from a planar action in [-1, 1]^2."""
    effort = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)*EFFORT_SCALE
    return np.clip(4.5+J_INV@effort, 0.0, 9.0)


class ShadowCEM:
    """The submitted seven-gain law (anti-windup on, no rate limit/blend/preview)."""

    def __init__(self, gains=CEM_GAINS):
        self.gains = np.asarray(gains, dtype=float)
        self.reset()

    def reset(self):
        self.integral = np.zeros(2)
        self.filtered = np.zeros(2)
        self.previous_unbounded = np.zeros(2)
        self.previous_bounded = np.zeros(2)

    def update(self, target, target_velocity, position, velocity, pressures):
        """Advance the state one step; return the effort u (m) the CEM controller would apply."""
        gx, gy, lead, kp, ki, kd, beta = self.gains
        error = target-position
        blocked = (self.previous_unbounded-self.previous_bounded)*error > 1e-12
        self.integral = np.clip(self.integral+np.where(blocked, 0.0, error*DT), -0.012, 0.012)
        self.filtered += (DT/(0.025+DT))*(J@(pressures-4.5)-self.filtered)
        desired = (np.array([gx, gy])*target + lead*target_velocity + kp*error
                   + ki*self.integral - kd*velocity)
        effort = desired + beta*(desired-self.filtered)
        command = np.clip(4.5+J_INV@effort, 0.0, 9.0)
        self.previous_unbounded = effort.copy()
        self.previous_bounded = J@(command-4.5)
        return effort


class Features:
    """Builds the observation; returns it with the CEM teacher's action for the same state."""

    def __init__(self):
        self.shadow = ShadowCEM()
        self.reset()

    def reset(self):
        self.shadow.reset()
        self.actions = np.zeros((HISTORY, 2))

    def observe(self, reference, time_s, position, velocity, pressures):
        position = np.asarray(position, dtype=float)[:2]
        velocity = np.asarray(velocity, dtype=float)[:2]
        pressures = np.asarray(pressures, dtype=float)
        target, target_velocity = reference_features(reference, time_s)
        effort = self.shadow.update(target, target_velocity, position, velocity, pressures)
        teacher = np.clip(effort/EFFORT_SCALE, -1.0, 1.0)
        mm = 1000.0
        preview = [(np.asarray(reference(time_s+DT+h), dtype=float)-position)*mm/5.0
                   for h in PREVIEW_S]
        obs = np.concatenate([
            target*mm/10.0, target_velocity*mm/20.0, (target-position)*mm,
            self.shadow.integral/0.012, velocity*mm/20.0, self.shadow.filtered*mm/10.0,
            position*mm/10.0, *preview, self.actions[::-1].ravel()])
        return np.clip(obs, -50.0, 50.0).astype(np.float32), teacher

    def record(self, action):
        self.actions = np.roll(self.actions, -1, axis=0)
        self.actions[-1] = np.clip(action, -1.0, 1.0)


RES_HISTORY = 24                         # executed actions: 240 ms, longer than the delays seen
RES_LAGS = (4, 8, 12, 16, 20)            # past tip positions p(t - k dt) - p(t)
RES_SCALE = 1.0                          # executed = clip(teacher + RES_SCALE * residual, -1, 1)
RES_OBS_DIM = 14 + 2*len(PREVIEW_S) + 2*RES_HISTORY + 2*len(RES_LAGS) + 2


class ResidualFeatures(Features):
    """Stage-2 observation: the stage-1 signals with 240 ms of executed actions, recent tip
    positions (so a memoryless policy can infer actuator delay) and the CEM action itself.
    The policy outputs a correction added to the CEM action."""

    def reset(self):
        self.shadow.reset()
        self.actions = np.zeros((RES_HISTORY, 2))
        self.positions = None

    def observe(self, reference, time_s, position, velocity, pressures):
        position = np.asarray(position, dtype=float)[:2]
        base, teacher = super().observe(reference, time_s, position, velocity, pressures)
        if self.positions is None:
            self.positions = np.repeat(position[None], max(RES_LAGS)+1, axis=0)
        self.positions = np.roll(self.positions, -1, axis=0)
        self.positions[-1] = position
        lags = [(self.positions[-1-k]-position)*1000.0/2.0 for k in RES_LAGS]
        head = base[:14+2*len(PREVIEW_S)]
        obs = np.concatenate([head, self.actions[::-1].ravel(), *lags, teacher])
        return np.clip(obs, -50.0, 50.0).astype(np.float32), teacher


def executed_action(teacher, residual):
    """Action applied in residual mode: CEM action plus the learned correction."""
    return np.clip(np.asarray(teacher, dtype=float)
                   + RES_SCALE*np.clip(np.asarray(residual, dtype=float), -1.0, 1.0), -1.0, 1.0)


class NumpyPolicy:
    """Deterministic actor exported from a Stable-Baselines3 MlpPolicy (tanh layers + linear head)."""

    def __init__(self, layers, activation="tanh"):
        self.layers = [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64))
                       for w, b in layers]
        self.activation = activation

    @classmethod
    def load(cls, path):
        data = np.load(path)
        count = int(data["count"])
        return cls([(data[f"w{i}"], data[f"b{i}"]) for i in range(count)], str(data["activation"]))

    def save(self, path):
        arrays = {"count": len(self.layers), "activation": self.activation}
        for i, (w, b) in enumerate(self.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, **arrays)

    def __call__(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        act = np.tanh if self.activation == "tanh" else (lambda z: np.maximum(z, 0.0))
        for i, (w, b) in enumerate(self.layers):
            x = x@w.T + b
            if i < len(self.layers)-1:
                x = act(x)
        return np.clip(x, -1.0, 1.0)


def make_rl_controller(policy, tip_noise=None, residual=False):
    """(controller, reset) in the course interface: controller(reference, obs) -> (4, 5) psi.

    policy: obs -> action (e.g. NumpyPolicy); "teacher" gives the CEM controller through the
    same feature path (a check that the wrapper reproduces the submitted controller).
    tip_noise: {"pos_std_m", "vel_std_m_s", "seed"} added to what the controller sees.
    residual: stage-2 policy; its output is a correction added to the CEM action.
    """
    state = {}

    def reset():
        state["features"] = ResidualFeatures() if residual else Features()
        state["rng"] = np.random.default_rng((tip_noise or {}).get("seed", 0))

    def controller(reference, obs):
        position = np.asarray(obs["tip_pos"], dtype=float)[:2].copy()
        velocity = np.asarray(obs["tip_vel"], dtype=float)[:2].copy()
        if tip_noise:
            position += state["rng"].normal(0.0, tip_noise.get("pos_std_m", 0.0), 2)
            velocity += state["rng"].normal(0.0, tip_noise.get("vel_std_m_s", 0.0), 2)
        features = state["features"]
        observation, teacher = features.observe(reference, float(obs["time"]), position, velocity,
                                                obs["segment_pressures"])
        if policy == "teacher":
            action = teacher
        elif residual:
            action = executed_action(teacher, policy(observation))
        else:
            action = np.asarray(policy(observation), dtype=float)
        action = np.clip(action, -1.0, 1.0)
        features.record(action)
        return np.repeat(command_from_action(action)[:, None], 5, axis=1)

    reset()
    return controller, reset


# Course interface for the trained policy (like studies/final_controller.py).
_DEFAULT = Path(__file__).resolve().parent/"runs"/"final"/"rl_policy.npz"
_controller = None


def reset_controller(policy_path=_DEFAULT, residual=None):
    """residual=None: a policy file whose folder has stage2.json is a residual (stage-2) policy."""
    global _controller
    path = Path(policy_path)
    if residual is None:
        residual = (path.parent/"stage2.json").exists()
    _controller = make_rl_controller(NumpyPolicy.load(path), residual=residual)


def student_controller(reference, obs):
    if _controller is None:
        reset_controller()
    return _controller[0](reference, obs)


def describe():
    return json.dumps({"obs_dim": OBS_DIM, "history": HISTORY, "preview_s": PREVIEW_S,
                       "effort_scale_m": EFFORT_SCALE})
