"""Physics checks for the pouch gas model. NumPy only; runs without MuJoCo."""
import unittest

import numpy as np

from soft_robotic_arm import RobotCalibration
from soft_robotic_arm.pouch_gas import ATM_PSI, PA_PER_PSI, PouchGas, initial_estimate
from soft_robotic_arm.shadow import MocapFrame, TipObserver, parse_pressures


def geometry(bend_sign=1.0):
    return initial_estimate(RobotCalibration.load(), bend_sign=bend_sign)


class GeometryTests(unittest.TestCase):
    def test_force_is_the_gradient_of_virtual_work(self):
        geo = geometry()[0]
        rng = np.random.default_rng(1)
        q = np.column_stack([rng.uniform(-.004, .02, 5), rng.uniform(-.4, .4, (5, 2))])
        pressure = rng.uniform(0, 10, (4, 5))
        analytic = geo.generalized_forces(q, pressure)
        numeric = np.zeros_like(q)
        for index in np.ndindex(q.shape):
            step = np.zeros_like(q)
            step[index] = 1e-6
            dv = (geo.volumes(q + step) - geo.volumes(q - step)) / 2e-6
            numeric[index] = (pressure * PA_PER_PSI * dv).sum()
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9)

    def test_historical_direction_and_reversed_direction(self):
        pressure = np.zeros((4, 5))
        pressure[0] = 5.0
        forward = geometry(1.0)[0].generalized_forces(np.zeros((5, 3)), pressure)
        reverse = geometry(-1.0)[0].generalized_forces(np.zeros((5, 3)), pressure)
        # Historical SoftArmSim applies a negative y torque for column 0.
        self.assertTrue((forward[:, 2] < 0).all())
        np.testing.assert_allclose(forward[:, 1:], -reverse[:, 1:])
        np.testing.assert_allclose(forward[:, 0], reverse[:, 0])

    def test_estimate_preserves_static_deflection_and_matches_sensing(self):
        calibration = RobotCalibration.load()
        geo, stiffness, ratio = initial_estimate(calibration)
        cfg = calibration.make_arm_config()
        from soft_robotic_arm.pouch_gas import level_gravity_stiffness
        gravity = level_gravity_stiffness(cfg)
        new_torque = PA_PER_PSI * geo.v0 * geo.g_bend
        np.testing.assert_allclose(new_torque / (stiffness + gravity),
                                   cfg.pressure_gain * cfg.moment_arm / (cfg.base_stiffness + gravity))
        coupling = np.median(np.abs(calibration.reservoirs["parallel"]["curvature_coupling_psi_per_rad"]))
        self.assertAlmostEqual((ATM_PSI + 2.0) * geo.g_bend, coupling)
        self.assertGreater(ratio, 1.0)
        self.assertTrue((stiffness > 0).all())


class GasTests(unittest.TestCase):
    def setUp(self):
        self.v = np.full((4, 5), 6e-5)

    def sealed(self, topology="parallel", leak=1e12, kappa=1.0):
        gas = PouchGas(leak_tau_s=leak, kappa=kappa)
        gas.reset(self.v, 2.0)
        gas.seal([0], self.v, topology)
        return gas

    def test_sealed_pressure_obeys_gas_law(self):
        for kappa in (1.0, 1.4):
            gas = self.sealed(kappa=kappa)
            squeezed = self.v.copy()
            squeezed[0] *= .9
            expected = (ATM_PSI + 2.0) / .9 ** kappa - ATM_PSI
            np.testing.assert_allclose(gas.pressures(squeezed)[0], expected)

    def test_parallel_isolates_and_coupled_shares(self):
        squeezed = self.v.copy()
        squeezed[0, 2] *= .8
        separate = self.sealed("parallel")
        separate.step(.001, np.zeros((4, 5)), squeezed)
        p = separate.pressures(squeezed)[0]
        self.assertGreater(p[2], p[0] + 1)
        np.testing.assert_allclose(p[[0, 1, 3, 4]], 2.0, atol=1e-6)
        shared = self.sealed("coupled")
        before = shared.amount[0].sum()
        shared.step(.001, np.zeros((4, 5)), squeezed)
        p = shared.pressures(squeezed)[0]
        np.testing.assert_allclose(p, p[0])
        np.testing.assert_allclose(shared.amount[0].sum(), before, rtol=1e-9)

    def test_leak_and_driven_fill_follow_time_constants(self):
        gas = self.sealed(leak=10.0)
        command = np.full((4, 5), 5.0)
        for _ in range(1000):
            gas.step(.01, command, self.v)
        np.testing.assert_allclose(gas.pressures(self.v)[0], 2 * np.exp(-1), rtol=1e-9)
        np.testing.assert_allclose(gas.pressures(self.v)[1:], 5.0, rtol=1e-6)

    def test_delay_and_newer_vent_overrides_older_fill(self):
        gas = PouchGas(tau_fill_s=.01, tau_vent_s=.01, delay_fill_s=.5, delay_vent_s=.1)
        gas.reset(self.v)
        on, off = np.full((4, 5), 5.0), np.zeros((4, 5))
        for i in range(100):
            command = on if i < 10 else off
            pressure = gas.step(.01, command, self.v)
        np.testing.assert_allclose(pressure, 0.0, atol=1e-6)

    def test_measured_input_never_overwrites_sealed_prediction(self):
        gas = self.sealed()
        gas.set_driven_pressure(np.full((4, 5), 7.0), self.v)
        np.testing.assert_allclose(gas.pressures(self.v)[0], 2.0)
        np.testing.assert_allclose(gas.pressures(self.v)[1:], 7.0)

    def test_rejects_inverted_volume_and_negative_command(self):
        gas = PouchGas()
        gas.reset(self.v)
        with self.assertRaises(ValueError):
            gas.pressures(-self.v)
        with self.assertRaises(ValueError):
            gas.step(.01, np.full((4, 5), -1.0), self.v)


class CouplingTests(unittest.TestCase):
    def test_closed_sealed_system_conserves_energy_and_is_two_way(self):
        """Undamped test oscillator (not the MuJoCo arm) closed by pouch gas."""
        geo = geometry()[0]
        gas = PouchGas(leak_tau_s=1e15)
        mass = np.tile([.1, .002, .002], (5, 1))
        stiffness = np.tile([900., 8., 8.], (5, 1))
        q = np.zeros((5, 3))
        gas.reset(geo.volumes(q), 3.0)
        gas.seal([0, 1, 2, 3], geo.volumes(q))
        q[:, 1] = .15
        v = np.zeros_like(q)

        def energy(q, v):
            volume = geo.volumes(q)
            # Isothermal gas plus atmosphere: -N ln V + P_atm V.
            gas_u = PA_PER_PSI * (-gas.amount * np.log(volume) + ATM_PSI * volume).sum()
            return .5 * (mass * v ** 2 + stiffness * q ** 2).sum() + gas_u

        def force(q):
            return geo.generalized_forces(q, gas.pressures(geo.volumes(q))) - stiffness * q

        dt, start = 2e-5, energy(q, v)
        scale = .5 * (stiffness * q ** 2).sum()
        drift, spread, initial = 0.0, [], gas.pressures(geo.volumes(q)).copy()
        for i in range(20000):
            v += .5 * dt * force(q) / mass
            q += dt * v
            v += .5 * dt * force(q) / mass
            if i % 100 == 0:
                drift = max(drift, abs(energy(q, v) - start))
                spread.append(gas.pressures(geo.volumes(q)) - initial)
        self.assertLess(drift / scale, 1e-4)
        self.assertGreater(np.ptp(spread), .05)  # motion changes sealed pressure


class ShadowTests(unittest.TestCase):
    def test_pressure_packets(self):
        packet = {"sensors": {str(i): i for i in range(1, 9)}}
        np.testing.assert_array_equal(parse_pressures(packet), np.arange(1, 9))
        self.assertIsNone(parse_pressures({"sensors": {"6": 1}}))
        self.assertIsNone(parse_pressures({"pressures": [0] * 7}))

    def test_registration_compares_motion_only_and_respects_yaw(self):
        frame = MocapFrame(yaw_deg=90)
        frame.register([0, 0, 0, 1], [0, 0, 0], [0, -.3, 0], [0, 0, -.3])
        np.testing.assert_allclose(frame.tip_relative([0, 0, 0], [0, -.3, 0]), [0, 0, -.3], atol=1e-12)
        np.testing.assert_allclose(frame.tip_relative([0, 0, 0], [.01, -.3, 0]), [0, .01, -.3], atol=1e-12)

    def test_observer_force_is_bounded(self):
        observer = TipObserver(stiffness=1000, max_force=2)
        force = observer.force([1, 0, 0], 0.0, [0, 0, 0], [0, 0, 0])
        self.assertAlmostEqual(np.linalg.norm(force), 2)


if __name__ == "__main__":
    unittest.main()
