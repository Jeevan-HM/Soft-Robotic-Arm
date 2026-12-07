"""MuJoCo arm with two-way pouch gas / body coupling.

STATUS: UNFITTED. Use ``make_calibrated_sim`` or ``make_robot_sim`` for the
fitted (but kinematically limited) models. This one exists to be identified
against data: pouch pressure moves the body, and body motion changes pouch
pressure, through the same pouch-volume function.

One physics step is::

    volume(q) -> gas exchange -> pressure -> virtual-work force -> mj_step

Both sealed Segment 1 and all-eight-driven plumbing are supported.
"""
from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np

from .calibration import RobotCalibration
from .model import build_arm_xml
from .pouch_gas import SHAPE, PouchGas, initial_estimate
from .robot_response import ResponseCalibration, normalise_regulators, regulators_to_pouches


def regulator_pneumatics():
    """Per-pouch pneumatics from the fitted command-to-measured-pressure model.

    Source: ``robot_response.json`` top-level (sensor) parameters. They were
    fitted to 0/10 psi commands with a 10 Hz pressure feed, so intermediate
    levels and fast transients are not established. Sensor zero offsets are
    deliberately not used as physical pressure.
    """
    r = ResponseCalibration.load()
    return {name: regulators_to_pouches(value) for name, value in (
        ("tau_fill_s", r.tau_fill), ("tau_vent_s", r.tau_vent),
        ("delay_fill_s", r.delay), ("delay_vent_s", r.delay_vent),
        ("gain", r.gain))}


class DynamicArmSim:
    """Five-level articulated arm driven by 20 pouch gas states.

    Parameters
    ----------
    bend_sign:
        +1 keeps the repository's historical convention (the tip moves toward
        the pressurised column's azimuth); -1 moves it away. Confirm with a
        single-column bench test before trusting directions.
    pouch_one_at_tip:
        Set True if regulator/sensor index 1 is the pouch nearest the end
        effector (as arXiv 2609.02157 states for its sensing column). The
        default follows the repository's historical index 0 = nearest mount.
    damping_scale:
        Multiplies joint damping. 1 keeps the historical damping/stiffness
        time constant, which makes the body heavily overdamped. Slow 0.1 Hz
        data cannot identify damping; fit this from a free-response test.
    stiffness_scale:
        Multiplies the estimated bending stiffness.
    payload_kg:
        Extra mass at the tip marker frame.
    """

    def __init__(self, control_hz=100.0, bend_sign=1.0, pouch_one_at_tip=False,
                 damping_scale=1.0, stiffness_scale=1.0, payload_kg=0.0,
                 kappa=1.0, leak_tau_s=3000.0, sensor_noise_psi=0.0, seed=0,
                 pneumatics=None):
        for name, value in (("control_hz", control_hz), ("damping_scale", damping_scale),
                            ("stiffness_scale", stiffness_scale)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not np.isfinite(payload_kg) or payload_kg < 0:
            raise ValueError("payload_kg must be nonnegative")
        if not np.isfinite(sensor_noise_psi) or sensor_noise_psi < 0:
            raise ValueError("sensor_noise_psi must be nonnegative")
        calibration = RobotCalibration.load()
        base_cfg = calibration.make_arm_config()
        self.geometry, stiffness, ratio = initial_estimate(
            calibration, bend_sign=bend_sign, kappa=kappa)
        # The payload changes inertia and gravity but not the fabric estimate.
        self.cfg = replace(base_cfg, tip_mass=base_cfg.tip_mass + payload_kg)
        self.substeps = max(1, int(round(1.0 / control_hz / self.cfg.timestep)))
        if not np.isclose(self.substeps * self.cfg.timestep, 1.0 / control_hz):
            raise ValueError("control interval must be a multiple of the physics timestep")
        self.pouch_one_at_tip = bool(pouch_one_at_tip)
        self.sensor_noise = float(sensor_noise_psi)
        self.seed = seed
        pneumatics = regulator_pneumatics() if pneumatics is None else dict(pneumatics)
        self.gas = PouchGas(**{k: self._flip(v) for k, v in pneumatics.items()},
                            leak_tau_s=leak_tau_s, kappa=kappa)

        self.model = mujoco.MjModel.from_xml_string(build_arm_xml(self.cfg))
        self.data = mujoco.MjData(self.model)
        joints = [[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}{k}")
                   for n in ("ext", "bx", "by")] for k in range(self.cfg.n_pouches)]
        self.qpos_ids = np.array([[self.model.jnt_qposadr[j] for j in row] for row in joints])
        self.dof_ids = np.array([[self.model.jnt_dofadr[j] for j in row] for row in joints])
        for level, row in enumerate(joints):
            bend_damping_ratio = (stiffness_scale * stiffness[level]) / base_cfg.base_stiffness
            for joint in row[1:]:
                self.model.jnt_stiffness[joint] = stiffness_scale * stiffness[level]
                self.model.dof_damping[self.model.jnt_dofadr[joint]] = (
                    damping_scale * base_cfg.base_damping * bend_damping_ratio)
            self.model.dof_damping[self.model.jnt_dofadr[row[0]]] *= damping_scale
        self.stiffness_ratio = ratio
        self.tip_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tip_frame")
        self.mount_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "mount")
        if min(self.tip_body, self.mount_body) < 0:
            raise RuntimeError("model is missing the mount or tip_frame body")
        self._renderer = None
        self.reset()

    # -- indexing ---------------------------------------------------------
    def _flip(self, pouch_matrix):
        """Swap between external pouch order and internal mount-first order."""
        matrix = np.asarray(pouch_matrix, dtype=float)
        return matrix[:, ::-1].copy() if self.pouch_one_at_tip else matrix.copy()

    def _expand(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape == SHAPE:
            matrix = command
        else:
            matrix = regulators_to_pouches(normalise_regulators(command))
        if not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > self.cfg.p_max:
            raise ValueError(f"pressures must be in [0, {self.cfg.p_max:g}] psi")
        return self._flip(matrix)

    def _volume(self):
        return self.geometry.volumes(self.data.qpos[self.qpos_ids])

    # -- lifecycle ----------------------------------------------------------
    def reset(self):
        """Unsealed, vented, undeformed. Call ``charge_and_seal`` afterwards."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.gas.reset(self._volume())
        self.rng = np.random.default_rng(self.seed)
        return self.observe()

    def charge_and_seal(self, charge_psi, columns=(0,), topology="parallel", settle_s=5.0):
        """Fill columns to ``charge_psi``, let the body settle, then close them.

        This mirrors the bench procedure: the gas amount is captured at the
        deformed, charged posture. ``charge_psi`` is scalar or 5 values.
        """
        columns = tuple(int(c) for c in columns)
        if not columns or any(not 0 <= c < SHAPE[0] for c in columns):
            raise ValueError("columns must be indices in 0..3")
        if self.gas.sealed.any():
            raise ValueError("reset before charging sealed pouches again")
        charge = np.broadcast_to(np.asarray(charge_psi, float), (SHAPE[1],))
        target = np.zeros(SHAPE)
        target[list(columns)] = charge
        target = self._expand(target)
        # Hold the charge with ideal supplies (gain 1, no transport delay).
        gain, delay = self.gas.gain.copy(), self.gas.delay_fill.copy()
        for c in columns:
            self.gas.gain[c], self.gas.delay_fill[c] = 1.0, 0.0
        try:
            for _ in range(int(round(settle_s / self.cfg.timestep))):
                self._substep(lambda volume: self.gas.step(self.cfg.timestep, target, volume))
        finally:
            self.gas.gain[:], self.gas.delay_fill[:] = gain, delay
        self.gas.seal(columns, self._volume(), topology)
        return self.observe()

    def _substep(self, gas_update):
        q = self.data.qpos[self.qpos_ids]
        pressure = gas_update(self.geometry.volumes(q))
        if pressure is None:
            pressure = self.gas.pressures(self.geometry.volumes(q))
        self.data.qfrc_applied[:] = 0.0
        self.data.qfrc_applied[self.dof_ids] = self.geometry.generalized_forces(q, pressure)
        mujoco.mj_step(self.model, self.data)

    def _check_sealed(self, matrix):
        if np.any(np.nan_to_num(matrix[self.gas.sealed]) > 1e-9):
            raise ValueError("sealed pouches have no supply; command them as 0")

    def step(self, command):
        """Advance one control tick with regulator setpoints.

        ``command`` is (8,) A1..A5,B,C,D, (4,) per column, or (4, 5) per pouch.
        Entries for sealed pouches must be zero.
        """
        matrix = self._expand(command)
        self._check_sealed(matrix)
        dt = self.cfg.timestep
        for _ in range(self.substeps):
            self._substep(lambda volume: self.gas.step(dt, matrix, volume))
        return self.observe()

    def step_measured(self, pressures):
        """Impose *measured* driven-chamber pressures (no regulator model).

        Values for sealed pouches are ignored: those remain predictions, so
        comparing them with their transducers is a real test of the model.
        """
        # Sensor readings may stray slightly outside the command range.
        matrix = self._expand(np.clip(np.asarray(pressures, float), 0.0, self.cfg.p_max))
        dt = self.cfg.timestep

        def update(volume):
            self.gas.set_driven_pressure(matrix, volume)
            self.gas.advance_sealed(dt, volume)

        for _ in range(self.substeps):
            self._substep(update)
        return self.observe()

    # -- disturbances -------------------------------------------------------
    def apply_tip_force(self, force_n):
        """World-frame force [N] at the tip frame body until changed."""
        force = np.asarray(force_n, dtype=float)
        if force.shape != (3,) or not np.isfinite(force).all():
            raise ValueError("force must be a finite three-vector")
        self.data.xfrc_applied[self.tip_body, :3] = force

    # -- outputs --------------------------------------------------------------
    def observe(self):
        """``pouch_pressures`` are sensor readings of the gas driving the body.

        ``tip_*`` quantities come from the state after the latest step.
        """
        mujoco.mj_forward(self.model, self.data)
        volume = self._volume()
        actual = self.gas.pressures(volume)
        sensed = actual + (self.rng.normal(0.0, self.sensor_noise, SHAPE)
                           if self.sensor_noise else 0.0)
        s = self.data.sensordata
        return {
            "time": float(self.data.time),
            "tip_pos": s[0:3].copy(),
            "tip_relative": s[0:3] - self.data.xpos[self.mount_body],
            "tip_quat": s[3:7].copy(),
            "tip_vel": s[7:10].copy(),
            "pouch_pressures": self._flip(sensed),
            "p_actual": self._flip(actual),
            "pouch_volumes": self._flip(volume),
            "sealed": self._flip(self.gas.sealed.astype(float)).astype(bool),
            "q": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
        }

    def render_frame(self, width=640, height=480, azimuth=135.0, elevation=-20.0, distance=0.8):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        camera.lookat[:] = self.data.xpos[self.mount_body] - [0.0, 0.0, self.cfg.length / 2]
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
