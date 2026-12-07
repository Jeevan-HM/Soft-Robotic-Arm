"""Identified eight-regulator tip-pose constitutive law, shared by both engines.

This is a reduced-order response model, not identified continuum material
parameters. Native MuJoCo/SOFA mass-spring modes integrate the six pose states.
No motion-capture sample is consumed after an optional initial registration.
"""
from __future__ import annotations

from collections import deque
import heapq
import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from .robot_data import REGULATORS, rotation_matrix, rotation_vector

DEFAULT_ROBOT_RESPONSE = files("soft_robotic_arm").joinpath("data", "robot_response.json")


def regulators_to_pouches(values):
    p = np.asarray(values, dtype=float)
    if p.shape != (8,) or not np.isfinite(p).all():
        raise ValueError("expected eight finite pressures: A1 A2 A3 A4 A5 B C D")
    return np.vstack([p[:5], np.repeat(p[5:, None], 5, axis=1)])


def normalise_regulators(values):
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("pressure values must be finite")
    if p.shape == (8,):
        return p.copy()
    if p.shape == (4,):
        return np.r_[np.repeat(p[0], 5), p[1:]]
    if p.shape == (4, 5):
        if not np.allclose(p[1:], p[1:, :1], atol=1e-10, rtol=0):
            raise ValueError("B, C and D each share one regulator across five pouches")
        return np.r_[p[0], p[1:, 0]]
    raise ValueError("commands must have shape (8,), (4,), or (4, 5)")


class ResponseCalibration:
    def __init__(self, payload):
        self.payload = payload
        self.schema = payload.get("schema_version")
        if self.schema not in (1, 2, 3) or payload.get("regulators") != list(REGULATORS):
            raise ValueError("unsupported response calibration or regulator order")
        self.compliance = self._array("compliance", (8 if self.schema == 1 else 22, 6))
        self.power = self._array("pressure_power", (8,))
        self.zero = self._array("pressure_zero_psi", (8,))
        self.gain = self._array("pressure_gain", (8,))
        self.delay = self._array("pressure_delay_s", (8,))
        self.tau_fill = self._array("pressure_tau_fill_s", (8,))
        self.tau_vent = self._array("pressure_tau_vent_s", (8,))
        self.rest_tip = self._array("rest_tip_m", (3,))
        self.omega = float(payload["modal_omega_rad_s"])
        self.dt = float(payload["timestep_s"])
        self.command_max = float(payload["command_max_psi"])
        self.soft = float(payload["pressure_softening_psi"])
        self.deadband = float(payload["pressure_deadband_psi"])
        for name in ("omega", "dt", "command_max", "soft"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"invalid calibration {name}")
        if (self.gain <= 0).any() or (self.power <= 0).any() or (self.delay < 0).any():
            raise ValueError("invalid pressure gain, power or delay")
        if (self.tau_fill <= 0).any() or (self.tau_vent <= 0).any():
            raise ValueError("pressure time constants must be positive")
        if not np.isfinite(self.deadband) or self.deadband < 0:
            raise ValueError("pressure deadband must be finite and nonnegative")
        self.rest_rotation = np.eye(3)
        if self.schema in (2, 3):
            self.delay_vent = self._array("pressure_delay_vent_s", (8,))
            self.feature_scale = self._array("feature_pressure_scale_psi", (8,))
            self.shape_rise = self._array("deformation_tau_rise_s", (8,))
            self.shape_fall = self._array("deformation_tau_fall_s", (8,))
            self.creep_tau = float(payload["creep_tau_s"])
            self.initial_tau = float(payload["initial_relaxation_tau_s"])
            self.contexts = np.asarray(payload["mount_contexts_m"], dtype=float)
            if self.contexts.ndim != 2 or self.contexts.shape[1] != 3 or not len(self.contexts) or not np.isfinite(self.contexts).all():
                raise ValueError("mount_contexts_m must be a finite N by 3 array")
            n = len(self.contexts)
            self.context_pose = self._array("context_rest_pose", (n, 6))
            self.context_gain = self._array("context_pressure_gain", (n, 8))
            self.default_context = int(payload["default_context"])
            self.context_radius = float(payload["mount_context_radius_m"])
            if not 0 <= self.default_context < n:
                raise ValueError("invalid default recording setup")
            for value in (self.feature_scale, self.shape_rise, self.shape_fall, self.context_gain,
                          np.array([self.creep_tau, self.initial_tau, self.context_radius])):
                if not np.isfinite(value).all() or (value <= 0).any():
                    raise ValueError("response scales and time constants must be positive")
            if (self.delay_vent < 0).any():
                raise ValueError("vent delays must be nonnegative")
            self.rest_rotation = rotation_matrix(self.context_pose[self.default_context, 3:])
            self.fallback = None
            if "fallback_calibration" in payload:
                if payload["fallback_calibration"].get("schema_version") != 1:
                    raise ValueError("the unsupported-setup fallback must be the prior schema-1 model")
                self.fallback = ResponseCalibration(payload["fallback_calibration"])
                if not np.isclose(self.fallback.omega, self.omega):
                    raise ValueError("fallback and refined native mode frequencies must agree")
            if self.schema == 3:
                command = payload.get("command_response", {})
                if command.get("schema_version") != 2:
                    raise ValueError("command_response must contain a schema-2 latent activation model")
                self.command_response = ResponseCalibration(command)
                if not np.isclose(self.command_response.omega, self.omega):
                    raise ValueError("command and sensor models must share native mode frequencies")
                if self.contexts.shape != self.command_response.contexts.shape or not np.allclose(self.contexts, self.command_response.contexts):
                    raise ValueError("command and sensor models must share baseline setup registration")
                self.rest_rotation = self.command_response.rest_rotation.copy()

    def _array(self, name, shape):
        result = np.asarray(self.payload[name], dtype=float)
        if result.shape != shape or not np.isfinite(result).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
        return result

    @classmethod
    def load(cls, path=None):
        resource = DEFAULT_ROBOT_RESPONSE if path is None else Path(path)
        return cls(json.loads(resource.read_text(encoding="utf-8")))

    def transform(self, pressure):
        return (np.maximum(pressure, 0.)+self.soft)**self.power


class PressureResponse:
    """Regulator delay/lag and pressure-dependent pose equilibrium."""
    def __init__(self, calibration):
        self.calibration = calibration
        self.reset()

    def reset(self, pressure=None, initial_tip=None, initial_rotation=None, mount_geometry=None):
        c = self.calibration
        self.initial_pressure = c.zero.copy() if pressure is None else normalise_regulators(pressure)
        self.pressure = self.initial_pressure.copy()
        self.time = 0.
        self.history = deque([(-1e6, np.zeros(8))])
        if c.schema in (2, 3):
            self.context = c.default_context
            self.context_supported = True
            if mount_geometry is not None:
                geometry = np.asarray(mount_geometry, dtype=float)
                if geometry.shape != (3,) or not np.isfinite(geometry).all():
                    raise ValueError("mount_geometry must be a finite three-vector")
                distances = np.linalg.norm(c.contexts-geometry, axis=1)
                self.context = int(np.argmin(distances))
                self.context_supported = bool(distances[self.context] <= c.context_radius)
            initial_tip = c.rest_tip if initial_tip is None else np.asarray(initial_tip, dtype=float)
            initial_rotation = c.rest_rotation if initial_rotation is None else np.asarray(initial_rotation, dtype=float)
            self.initial_offset = c.context_pose[self.context]-np.r_[initial_tip, rotation_vector(initial_rotation)]
            if not self.context_supported:
                # A new static marker/mount setup has no identified passive
                # pose. Do not impose a training setup's rest pose on it.
                self.initial_offset[:] = 0.
            self.active_gain = c.context_gain[self.context] if self.context_supported else c.gain
            self.last_command = np.zeros(8)
            self.delayed_command = np.zeros(8)
            self.event_queue = []
            self.event_sequence = 0
            self.applied_sequence = np.full(8, -1)
            self.deformation = np.zeros(8)
            self.creep = np.zeros(8)
            self._fallback = None
            if not self.context_supported and c.fallback is not None:
                prior = dict(c.fallback.payload)
                # Register sensor offsets once from the baseline, just as in
                # the refined pressure model. No test motion is consumed.
                prior["pressure_zero_psi"] = self.initial_pressure.tolist()
                self._fallback = PressureResponse(ResponseCalibration(prior))
                self._fallback.reset(self.initial_pressure)
            if c.schema == 3:
                self._command_response = PressureResponse(c.command_response)
                self._command_response.reset(np.zeros(8), initial_tip, initial_rotation, mount_geometry)
                self._input_mode = None

    def drive_state(self):
        """Latent activation that currently drives motion (copy)."""
        chain = getattr(self, "_command_response", None)
        if (chain is not None and getattr(self, "_input_mode", None) != "measured"
                and self._fallback is None):
            return chain.pressure.copy()
        return self.pressure.copy()

    def target(self, command, dt, measured=False):
        c = self.calibration
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("response timestep must be positive and finite")
        if c.schema == 3:
            values = normalise_regulators(command)
            if not measured and ((values < 0).any() or (values > c.command_max).any()):
                raise ValueError(f"commands must be in [0, {c.command_max:g}] psi")
            mode = "measured" if measured else "command"
            if self._input_mode is not None and self._input_mode != mode:
                raise ValueError("reset before switching between command and measured-pressure replay")
            self._input_mode = mode
            sensor_target = self._target_v2(values, dt, measured)
            if measured or self._fallback is not None:
                return sensor_target
            return self._command_response.target(values, dt)
        if c.schema == 2:
            return self._target_v2(command, dt, measured)
        if measured:
            # Physical chamber readings bypass regulator dynamics exactly once.
            self.pressure = np.maximum(normalise_regulators(command), 0.)
        else:
            cmd = normalise_regulators(command)
            if (cmd < 0).any() or (cmd > c.command_max).any():
                raise ValueError(f"commands must be in [0, {c.command_max:g}] psi")
            self.history.append((self.time, cmd))
            delayed = np.empty(8)
            for j in range(8):
                cutoff = self.time-c.delay[j]+1e-12
                for stamp, old in reversed(self.history):
                    if stamp <= cutoff:
                        delayed[j] = old[j]
                        break
            while len(self.history) > 2 and self.history[1][0] < self.time-max(c.delay)-dt:
                self.history.popleft()
            goal = c.zero+c.gain*delayed
            tau = np.where(goal > self.pressure, c.tau_fill, c.tau_vent)
            self.pressure += -np.expm1(-dt/tau)*(goal-self.pressure)
        self.time += dt
        change = self.pressure-self.initial_pressure
        features = c.transform(self.pressure)-c.transform(self.initial_pressure)
        features[np.abs(change) < c.deadband] = 0.
        return features @ c.compliance

    def _target_v2(self, values, dt, measured):
        c = self.calibration
        if self._fallback is not None:
            target = self._fallback.target(values, dt, measured)
            self.pressure = self._fallback.pressure.copy()
            self.time = self._fallback.time
            return target
        values = normalise_regulators(values)
        if measured:
            self.pressure = np.maximum(values, 0.)
        else:
            if (values < 0).any() or (values > c.command_max).any():
                raise ValueError(f"commands must be in [0, {c.command_max:g}] psi")
            for j in np.flatnonzero(values != self.last_command):
                delay = c.delay[j] if values[j] > self.last_command[j] else c.delay_vent[j]
                heapq.heappush(self.event_queue, (self.time+delay, self.event_sequence, int(j), float(values[j])))
                self.event_sequence += 1
            self.last_command[:] = values
            while self.event_queue and self.event_queue[0][0] <= self.time+1e-12:
                _, sequence, j, value = heapq.heappop(self.event_queue)
                # An old fill request cannot reopen a channel after a newer,
                # faster exhaust request has already arrived.
                if sequence > self.applied_sequence[j]:
                    self.delayed_command[j] = value
                    self.applied_sequence[j] = sequence
            goal = self.initial_pressure+self.active_gain*self.delayed_command
            tau = np.where(goal > self.pressure, c.tau_fill, c.tau_vent)
            self.pressure += -np.expm1(-dt/tau)*(goal-self.pressure)
        change = np.maximum(self.pressure-self.initial_pressure, 0.)
        u = (change/c.feature_scale+c.soft)**c.power-c.soft**c.power
        tau = np.where(u > self.deformation, c.shape_rise, c.shape_fall)
        self.deformation += -np.expm1(-dt/tau)*(u-self.deformation)
        self.creep += -np.expm1(-dt/c.creep_tau)*(self.deformation-self.creep)
        columns = np.r_[self.deformation[:5].mean(), self.deformation[5:]]
        pairs = np.array([columns[i]*columns[j] for i in range(4) for j in range(i+1, 4)])
        features = np.r_[self.deformation, self.creep, pairs]
        self.time += dt
        offset = -np.expm1(-self.time/c.initial_tau)*self.initial_offset
        return features @ c.compliance+offset


def backbone(pose, rest_tip, samples=41):
    """Hermite shape estimate constrained by predicted tip pose.

    Interior marker data are unavailable. This is a display interpolation,
    never an FEM prediction or an input to validation of the tip position.
    """
    pose = np.asarray(pose)
    rest_tip = np.asarray(rest_tip)
    end = rest_tip+pose[:3]
    length = np.linalg.norm(rest_tip)
    start_tangent = np.array([0., 0., -length])
    end_tangent = rotation_matrix(pose[3:]) @ (rest_tip / length) * length
    s = np.linspace(0., 1., samples)[:, None]
    return ((s**3-2*s*s+s)*start_tangent
            + (-2*s**3+3*s*s)*end + (s**3-s*s)*end_tangent)
