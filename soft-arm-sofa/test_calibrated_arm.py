"""Run with the installed SOFA Python 3.12 environment; no GUI or sockets."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrated_arm import RobotArmSim


class NativeSofaTests(unittest.TestCase):
    def test_native_mujoco_and_sofa_reproduce_same_modes(self):
        from soft_robotic_arm.robot_simulator import RobotArmSim as MujocoArm
        sofa, mujoco = RobotArmSim(visuals=False), MujocoArm(visuals=False)
        try:
            for step in range(160):
                command = [0.]*8
                if step < 100:
                    command[5], command[6] = 10., 10.
                a, b = sofa.step(command), mujoco.step(command)
                np.testing.assert_allclose(a["regulator_pressures"], b["regulator_pressures"], atol=1e-12)
                self.assertLess(np.linalg.norm(a["pose_delta"][:3]-b["pose_delta"][:3]), .0005)
                for key in ("tip_pos", "tip_relative"):
                    self.assertLess(np.linalg.norm(a[key]-b[key]), .0005)
            sofa.reset()
            np.testing.assert_array_equal(sofa.observe()["pose_delta"], 0.)
        finally:
            sofa.close(); mujoco.close()

    def test_fem_sealed_column_responds_to_body_motion(self):
        from soft_arm_sim import SoftArmSim
        sim = SoftArmSim(control_hz=100.)
        sim.reset()
        charged = sim.charge_and_seal(2.0, columns=(0,), settle_s=3.0)
        command = np.zeros((4, 5))
        command[1] = 5.0
        for _ in range(200):
            obs = sim.step(command)
        self.assertTrue(obs["sealed"][0].all())
        self.assertTrue(np.isfinite(obs["p_actual"]).all())
        self.assertGreater(np.abs(obs["p_actual"][0]-charged["p_actual"][0]).max(), 1e-4)
        self.assertLess(np.abs(obs["p_actual"][0]-charged["p_actual"][0]).max(), 2.0)

    def test_measured_pressure_is_not_filtered_twice(self):
        sim = RobotArmSim(visuals=False)
        try:
            pressure = np.linspace(.1, 9., 8)
            obs = sim.step_measured(pressure)
            np.testing.assert_array_equal(obs["regulator_pressures"], pressure)
        finally:
            sim.close()

    def test_gui_scene_initializes_and_advances_without_a_panel(self):
        import Sofa.Core
        import Sofa.Simulation
        from calibrated_scene import createScene
        root = Sofa.Core.Node("TestScene")
        createScene(root, enable_udp=False)
        try:
            Sofa.Simulation.init(root)
            controls = root.getObject("EightRegulatorControls")
            controls.regulator_setpoints_psi.value = [0., 0., 0., 0., 0., 10., 0., 0.]
            for _ in range(300):
                Sofa.Simulation.animate(root, .005)
            self.assertGreater(controls.measured_pressures_psi.value[5], 1.)
        finally:
            Sofa.Simulation.unload(root)

    def test_fem_cavities_and_body_use_the_same_measured_length_scale(self):
        from arm_config import ArmConfig
        from soft_arm_scene import _load_pouch_surfaces
        cfg = ArmConfig()
        self.assertEqual(cfg.arm_length, .296)
        surfaces = _load_pouch_surfaces(Path(__file__).parent/cfg.mesh_file, {10, 14},
                                         axial_scale=cfg.arm_length/cfg.mesh_reference_length)
        first, last = np.array(surfaces[10][0]), np.array(surfaces[14][0])
        self.assertLess(first[:, 2].max(), cfg.arm_length/4)
        self.assertGreater(last[:, 2].max(), cfg.arm_length*.9)
        self.assertLessEqual(last[:, 2].max(), cfg.arm_length+1e-9)


if __name__ == "__main__":
    unittest.main()
