"""SOFA GUI for the calibrated active-eight-regulator response model.

The visible backbone is a tip-pose-constrained estimate. Use soft_arm_scene.py
to open the separate, uncalibrated full tetrahedral continuum model.
"""
import json
import os
import socket

import numpy as np
import Sofa.Core

from calibrated_arm import RobotArmSim
from soft_robotic_arm.robot_response import backbone


def _tube_mesh(points, radius=.013, sides=12):
    vertices, triangles = [], []
    for i, point in enumerate(points):
        tangent = points[min(i+1, len(points)-1)]-points[max(i-1, 0)]
        tangent /= np.linalg.norm(tangent)
        side = np.cross([0., 1., 0.], tangent)
        side /= np.linalg.norm(side)
        normal = np.cross(tangent, side)
        for angle in np.arange(sides)*2*np.pi/sides:
            vertices.append((point+radius*(np.cos(angle)*side+np.sin(angle)*normal)).tolist())
        if i:
            for j in range(sides):
                a, b = (i-1)*sides+j, (i-1)*sides+(j+1)%sides
                c, d = i*sides+j, i*sides+(j+1)%sides
                triangles.extend([[a, b, c], [b, d, c]])
    return vertices, triangles


class RobotControls(Sofa.Core.Controller):
    def __init__(self, sim, surfaces, enable_udp=True, **kwargs):
        super().__init__(**kwargs)
        self.sim, self.surfaces = sim, surfaces
        self.addData(name="regulator_setpoints_psi", value=[0.]*8, type="vector<double>",
                     help="A1 A2 A3 A4 A5 B C D; calibrated command range 0–10 psi")
        self.addData(name="measured_pressures_psi", value=[0.]*8, type="vector<double>")
        self.socket = None
        if enable_udp:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setblocking(False)
            self.socket.bind(("127.0.0.1", int(os.environ.get("SOFT_ARM_PRESSURE_PORT", "47631"))))

    def onAnimateBeginEvent(self, event):
        while self.socket is not None:
            try:
                raw, _ = self.socket.recvfrom(65536)
            except BlockingIOError:
                break
            try:
                command = np.asarray(json.loads(raw)["regulators"], dtype=float)
                if command.shape == (8,) and np.isfinite(command).all() and ((0 <= command)&(command <= 10)).all():
                    self.regulator_setpoints_psi.value = command.tolist()
            except (KeyError, ValueError, TypeError):
                continue
        self.sim.prepare_substep(self.regulator_setpoints_psi.value)

    def onAnimateEndEvent(self, event):
        self.sim._time += self.sim.calibration.dt
        self.sim.update_display()
        obs = self.sim.observe()
        self.measured_pressures_psi.value = obs["regulator_pressures"].tolist()
        center = backbone(obs["pose_delta"], self.sim.rest_tip)
        for col, surface in enumerate(self.surfaces):
            angle = col*np.pi/2
            points = center+np.array([.028*np.cos(angle), .028*np.sin(angle), 0.])
            vertices, _ = _tube_mesh(points)
            surface.position.value = vertices

    def cleanup(self):
        if self.socket is not None:
            self.socket.close()


def createScene(root, enable_udp=True):
    root.addObject("RequiredPlugin", pluginName=["Sofa.GL.Component.Rendering3D", "Sofa.Component.Visual",
                                                 "Sofa.Component.Setting"])
    root.addObject("VisualStyle", displayFlags="showVisualModels hideBehaviorModels")
    root.addObject("BackgroundSetting", color=[.08, .10, .14, 1.])
    root.addObject("InteractiveCamera", position=[.45, -.55, -.08], lookAt=[0., 0., -.15],
                   zNear=.001, zFar=10.)
    sim = RobotArmSim(root=root, visuals=False)
    colors = ([.90, .50, .08, 1.], [.10, .68, .18, 1.], [.82, .18, .08, 1.], [.08, .28, .90, 1.])
    surfaces = []
    center = backbone(np.zeros(6), sim.rest_tip)
    for col, color in enumerate(colors):
        phi = col*np.pi/2
        points = center+np.array([.028*np.cos(phi), .028*np.sin(phi), 0.])
        vertices, triangles = _tube_mesh(points)
        node = root.addChild(f"EstimatedColumn{col}")
        surfaces.append(node.addObject("OglModel", name="estimatedSurface", position=vertices,
                                       triangles=triangles, color=color))
    root.addObject(RobotControls(sim, surfaces, enable_udp=enable_udp,
                                 name="EightRegulatorControls", listening=True))
    return root
