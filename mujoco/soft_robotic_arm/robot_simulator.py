"""Native MuJoCo integration of the identified eight-regulator response.

Six mass-spring modes describe tip translation and spatial rotation about a
settled baseline. The mode masses normalise the identified dynamics; they are
not a measurement of fabric inertia or elastic modulus. The displayed arm is
a tip-constrained shape estimate. The original 15-DOF model remains available
as ``SoftArmSim`` for the historical sealed-reservoir experiments.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .robot_data import rotation_matrix
from .robot_response import PressureResponse, ResponseCalibration, backbone, regulators_to_pouches


def _model_xml(c):
    k, d = c.omega**2, 2*c.omega
    modes = ""
    for group in range(2):
        modes += f'<body name="mode{group}" pos="0 0 .6">'
        for axis, vector in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
            modes += (f'<joint name="q{group}_{axis}" type="slide" axis="{vector}" '
                      f'stiffness="{k}" damping="{d}" limited="false"/>')
        modes += '<geom type="sphere" size=".001" mass="1" rgba="0 0 0 0" contype="0" conaffinity="0"/></body>'
    visuals = '<body name="mount" pos="0 0 .6"><geom type="box" size=".10 .10 .008" rgba=".6 .45 .3 1"/></body>'
    colors = (".9 .5 .08 1", ".1 .68 .18 1", ".82 .18 .08 1", ".08 .28 .9 1")
    for col in range(4):
        for level in range(5):
            visuals += (f'<body name="pouch{col}_{level}" mocap="true">'
                        f'<geom type="capsule" size=".014 .023" rgba="{colors[col]}"/></body>')
    visuals += ('<body name="tip_display" mocap="true">'
                '<geom type="capsule" fromto="-.07 0 0 .07 0 0" size=".003" rgba=".7 .7 .7 1"/>'
                '<geom type="capsule" fromto="0 -.07 0 0 .07 0" size=".003" rgba=".7 .7 .7 1"/>'
                '<geom type="sphere" size=".007" rgba=".1 .9 .3 1"/></body>')
    return (f'<mujoco model="identified_eight_regulator_arm">'
            f'<option timestep="{c.dt}" gravity="0 0 0" integrator="implicitfast"/>'
            '<visual><global offwidth="1200" offheight="800"/></visual>'
            '<default><geom contype="0" conaffinity="0"/></default>'
            '<worldbody><light pos="0 -1 2"/>'
            '<geom type="plane" size="2 2 .02" rgba=".15 .17 .2 1"/>'
            f'{modes}{visuals}</worldbody></mujoco>')


class RobotArmSim:
    """Pressure-only tip-pose model for A1--A5, B, C and D.

    ``step`` accepts regulator setpoints; ``step_measured`` is a separate,
    conditional mechanics diagnostic. Initial baseline pose/pressure may be
    supplied once through ``reset``. Subsequent mocap data cannot drive it.
    """
    def __init__(self, calibration_path=None, control_hz=20., visuals=True):
        self.calibration = ResponseCalibration.load(calibration_path)
        c = self.calibration
        if not np.isfinite(control_hz) or control_hz <= 0:
            raise ValueError("control_hz must be positive and finite")
        self.control_dt = 1./control_hz
        self.substeps = int(round(self.control_dt/c.dt))
        if self.substeps < 1 or not np.isclose(self.substeps*c.dt, self.control_dt, atol=1e-10):
            raise ValueError("control interval must be an integer multiple of calibration timestep")
        self.model = mujoco.MjModel.from_xml_string(_model_xml(c))
        self.data = mujoco.MjData(self.model)
        self.response = PressureResponse(c)
        self.mount = np.array([0., 0., .6])
        self.visuals = visuals
        self._renderer = None
        self.reset()

    def reset(self, initial_tip=None, measured_pressures=None, initial_rotation=None, mount_geometry=None):
        self.rest_tip = self.calibration.rest_tip.copy() if initial_tip is None else np.asarray(initial_tip, dtype=float).copy()
        self.rest_rotation = self.calibration.rest_rotation.copy() if initial_rotation is None else np.asarray(initial_rotation, dtype=float).copy()
        if self.rest_tip.shape != (3,) or not np.isfinite(self.rest_tip).all():
            raise ValueError("initial_tip must be a finite three-vector in metres")
        if self.rest_rotation.shape != (3, 3) or not np.allclose(self.rest_rotation.T@self.rest_rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(self.rest_rotation), 1.):
            raise ValueError("initial_rotation must be a proper rotation matrix")
        mujoco.mj_resetData(self.model, self.data)
        self.response.reset(measured_pressures, self.rest_tip, self.rest_rotation, mount_geometry)
        mujoco.mj_forward(self.model, self.data)
        if self.visuals:
            self._update_visuals()
        return self.observe()

    def _step(self, pressures, measured):
        for _ in range(self.substeps):
            target = self.response.target(pressures, self.calibration.dt, measured)
            self.data.qfrc_applied[:] = self.calibration.omega**2*target
            mujoco.mj_step(self.model, self.data)
        if self.visuals:
            self._update_visuals()
        return self.observe()

    def step(self, command):
        return self._step(command, False)

    def step_measured(self, pressures):
        return self._step(pressures, True)

    def observe(self):
        """``regulator_pressures`` come from the pressure-observation model.

        In command mode the motion is normally driven by a separate latent
        chain, returned as ``drive_activation`` (not a physical pressure).
        """
        pose = self.data.qpos.copy()
        return {
            "drive_activation": self.response.drive_state(),
            "time": float(self.data.time), "pose_delta": pose,
            "tip_pos": self.mount+self.rest_tip+pose[:3],
            "tip_relative": self.rest_tip+pose[:3],
            "tip_rotation": rotation_matrix(pose[3:])@self.rest_rotation,
            "regulator_pressures": self.response.pressure.copy(),
            "p_actual": regulators_to_pouches(self.response.pressure),
            "shape_estimate": backbone(pose, self.rest_tip),
        }

    def _update_visuals(self):
        points = backbone(self.data.qpos, self.rest_tip, samples=6)
        for level in range(5):
            tangent = points[level+1]-points[level]
            tangent /= np.linalg.norm(tangent)
            side = np.cross([0., 1., 0.], tangent)
            side /= np.linalg.norm(side)
            normal = np.cross(tangent, side)
            rotation = np.column_stack([side, normal, tangent])
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            for col in range(4):
                phi = col*np.pi/2
                offset = .028*(np.cos(phi)*side+np.sin(phi)*normal)
                bid = self.model.body(f"pouch{col}_{level}").id
                mid = self.model.body_mocapid[bid]
                self.data.mocap_pos[mid] = self.mount+(points[level]+points[level+1])/2+offset
                self.data.mocap_quat[mid] = quat
                gid = self.model.body_geomadr[bid]
                self.model.geom_size[gid, 1] = max(.005, np.linalg.norm(points[level+1]-points[level])/2-.006)
        mid = self.model.body_mocapid[self.model.body("tip_display").id]
        self.data.mocap_pos[mid] = self.mount+self.rest_tip+self.data.qpos[:3]
        mujoco.mju_mat2Quat(self.data.mocap_quat[mid],
                          (rotation_matrix(self.data.qpos[3:])@self.rest_rotation).ravel())
        mujoco.mj_forward(self.model, self.data)

    def render_frame(self, width=1200, height=800):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0., 0., .43]
        camera.distance, camera.azimuth, camera.elevation = .85, 130., -12.
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
