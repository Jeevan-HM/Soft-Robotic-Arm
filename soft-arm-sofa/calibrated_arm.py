"""Native SOFA integration of the shared identified tip-pose response.

The full tetrahedral FEM in soft_arm_sim.py is retained as a separate model.
This model uses SOFA mass-spring modes, not a MuJoCo backend or pose playback.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

# Share one packaged calibration and constitutive law with MuJoCo.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"mujoco"))
from soft_robotic_arm.robot_data import rotation_matrix
from soft_robotic_arm.robot_response import PressureResponse, ResponseCalibration, backbone, regulators_to_pouches


MOUNT = np.array([0., 0., .6])  # same world mount height as the MuJoCo model


class RobotArmSim:
    def __init__(self, calibration_path=None, control_hz=20., root=None, visuals=True):
        import Sofa.Core
        import Sofa.Simulation
        import SofaRuntime

        self.calibration = ResponseCalibration.load(calibration_path)
        c = self.calibration
        if not np.isfinite(control_hz) or control_hz <= 0:
            raise ValueError("control_hz must be positive and finite")
        self.control_dt = 1/control_hz
        self.substeps = int(round(self.control_dt/c.dt))
        if self.substeps < 1 or not np.isclose(self.substeps*c.dt, self.control_dt, atol=1e-10):
            raise ValueError("control interval must be an integer multiple of calibration timestep")
        plugins = ["Sofa.Component.AnimationLoop", "Sofa.Component.ODESolver.Backward",
                   "Sofa.Component.LinearSolver.Iterative", "Sofa.Component.StateContainer",
                   "Sofa.Component.Mass", "Sofa.Component.SolidMechanics.Spring",
                   "Sofa.Component.MechanicalLoad"]
        self.root = root if root is not None else Sofa.Core.Node("CalibratedRobot")
        self._owns_root = root is None
        self.root.addObject("RequiredPlugin", pluginName=plugins)
        self.root.gravity = [0., 0., 0.]
        self.root.dt = c.dt
        self.root.addObject("DefaultAnimationLoop")
        node = self.root.addChild("IdentifiedPoseModes")
        node.addObject("EulerImplicitSolver", rayleighMass=2*c.omega, rayleighStiffness=0.)
        node.addObject("CGLinearSolver", iterations=20, tolerance=1e-12, threshold=1e-12)
        self.dofs = node.addObject("MechanicalObject", name="poseModes", template="Vec3d",
                                   position=[[0., 0., 0.], [0., 0., 0.]])
        node.addObject("UniformMass", totalMass=2.)  # one normalised mass per mode triplet
        node.addObject("RestShapeSpringsForceField", stiffness=c.omega**2, points=[0, 1])
        self.force = node.addObject("ConstantForceField", forces=[[0., 0., 0.], [0., 0., 0.]])
        self.response = PressureResponse(c)
        self._time = 0.
        self._display = None
        if visuals:
            display = self.root.addChild("EstimatedBackbone")
            self._display = display.addObject("MechanicalObject", name="shapeEstimate", template="Vec3d",
                                              position=backbone(np.zeros(6), c.rest_tip).tolist(),
                                              showObject=True, showObjectScale=.006,
                                              showColor=[.15, .65, .95, 1.])
        if self._owns_root:
            Sofa.Simulation.init(self.root)
        self.reset()

    def reset(self, initial_tip=None, measured_pressures=None, initial_rotation=None, mount_geometry=None):
        import Sofa.Simulation
        self.rest_tip = self.calibration.rest_tip.copy() if initial_tip is None else np.asarray(initial_tip, dtype=float).copy()
        self.rest_rotation = self.calibration.rest_rotation.copy() if initial_rotation is None else np.asarray(initial_rotation, dtype=float).copy()
        if self.rest_tip.shape != (3,) or not np.isfinite(self.rest_tip).all():
            raise ValueError("initial_tip must be a finite three-vector in metres")
        if self.rest_rotation.shape != (3, 3) or not np.allclose(self.rest_rotation.T@self.rest_rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(self.rest_rotation), 1.):
            raise ValueError("initial_rotation must be a proper rotation matrix")
        if self._owns_root:
            Sofa.Simulation.reset(self.root)
        self.dofs.position.value = np.zeros((2, 3)).tolist()
        self.dofs.velocity.value = np.zeros((2, 3)).tolist()
        self.force.forces.value = np.zeros((2, 3)).tolist()
        self._time = 0.
        self.response.reset(measured_pressures, self.rest_tip, self.rest_rotation, mount_geometry)
        self.update_display()
        return self.observe()

    def prepare_substep(self, pressures, measured=False):
        target = self.response.target(pressures, self.calibration.dt, measured)
        self.force.forces.value = (self.calibration.omega**2*target).reshape(2, 3).tolist()

    def _step(self, pressures, measured):
        import Sofa.Simulation
        for _ in range(self.substeps):
            self.prepare_substep(pressures, measured)
            Sofa.Simulation.animate(self.root, self.calibration.dt)
            self._time += self.calibration.dt
        self.update_display()
        return self.observe()

    def step(self, command):
        return self._step(command, False)

    def step_measured(self, pressure):
        return self._step(pressure, True)

    def observe(self):
        pose = np.asarray(self.dofs.position.value).reshape(6).copy()
        return {"time": self._time, "pose_delta": pose,
                "drive_activation": self.response.drive_state(),
                "tip_pos": MOUNT+self.rest_tip+pose[:3], "tip_relative": self.rest_tip+pose[:3],
                "tip_rotation": rotation_matrix(pose[3:])@self.rest_rotation,
                "regulator_pressures": self.response.pressure.copy(),
                "p_actual": regulators_to_pouches(self.response.pressure),
                "shape_estimate": backbone(pose, self.rest_tip)}

    def update_display(self):
        if self._display is not None:
            pose = np.asarray(self.dofs.position.value).reshape(6)
            self._display.position.value = backbone(pose, self.rest_tip).tolist()

    def close(self):
        if self._owns_root:
            import Sofa.Simulation
            Sofa.Simulation.unload(self.root)
