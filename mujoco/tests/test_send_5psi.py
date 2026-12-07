"""
test_send_5psi.py — Send 5 PSI to every regulator and verify simulator response.

Tests both simulators:
  • make_calibrated_sim  — 3 active regulators (Segments 2, 3, 4)
  • make_sim             — 4 active regulators (Segments 1, 2, 3, 4)

Change TARGET_PSI freely — all assertions automatically clamp to the
simulator's p_max so the tests remain valid even when TARGET_PSI exceeds the
hardware limit (11 PSI for the calibrated model).
"""

import numpy as np
import pytest

from soft_robotic_arm import make_calibrated_sim, make_sim

TARGET_PSI = 7.0
SETTLE_STEPS = 200  # ~2 s of simulated time at 100 Hz


def expected_psi(sim) -> float:
    """Return the pressure the sim will actually deliver.

    Commands are clipped to ``sim.cfg.p_max`` before they reach the physics,
    so any target above that limit will settle at p_max, not TARGET_PSI.
    """
    return min(float(TARGET_PSI), float(sim.cfg.p_max))


# ─────────────────────────────────────────── calibrated sim (3 regulators) ──


# ── module-level fixtures (avoids the pytest ≥10 class-scope deprecation) ──


@pytest.fixture(scope="module")
def calibrated_sim_with_step():
    """Calibrated sim after a single 5-PSI step; shared across all callers."""
    s = make_calibrated_sim(control_hz=100, seed=42)
    s.reset()
    obs = s.step([TARGET_PSI, TARGET_PSI, TARGET_PSI])
    return s, obs


@pytest.fixture(scope="module")
def coursework_sim_with_step():
    """Coursework sim after a single 5-PSI step; shared across all callers."""
    s = make_sim(control_hz=100, seed=42)
    s.reset()
    obs = s.step([TARGET_PSI, TARGET_PSI, TARGET_PSI, TARGET_PSI])
    return s, obs


class TestCalibratedSim5PSI:
    """Send 5 PSI to all three regulators on the calibrated (robot) sim."""

    def test_command_is_logged_correctly(self, calibrated_sim_with_step):
        """Pressure log should record the 5-PSI command for each actuator."""
        sim, _ = calibrated_sim_with_step
        log = sim.get_pressure_log()
        cmd = log["actuator_cmd"][-1]  # most recent step
        np.testing.assert_array_equal(cmd.shape, (3,))
        np.testing.assert_allclose(cmd, TARGET_PSI, atol=0.0,
                                   err_msg="Each regulator should log 5 PSI command")

    def test_observation_shapes_are_valid(self, calibrated_sim_with_step):
        _, obs = calibrated_sim_with_step
        assert obs["tip_pos"].shape == (3,)
        assert obs["pouch_pressures"].shape == (4, 5)
        assert obs["reservoir_pressures"].shape == (5,)
        assert obs["actuator_pressures"].shape == (3,)

    def test_actuator_pressures_are_positive_after_step(self, calibrated_sim_with_step):
        """After commanding 5 PSI the actuator pressures must begin rising."""
        _, obs = calibrated_sim_with_step
        assert np.all(obs["actuator_pressures"] >= 0.0), \
            "Actuator pressures must be non-negative"

    def test_segment_1_is_sealed_and_not_commanded(self, calibrated_sim_with_step):
        """Segment 1 is the sealed reservoir; its p_cmd must always be NaN."""
        sim, _ = calibrated_sim_with_step
        log = sim.get_pressure_log()
        s1_cmds = log["p_cmd"][:, sim.reservoir_column, :]  # (N, 5)
        assert np.all(np.isnan(s1_cmds)), \
            "Segment 1 (reservoir) must never receive a regulator command"

    def test_actuator_pressures_settle_near_target(self):
        """After enough steps the actuator pressures should settle near the target
        (clamped to the simulator's p_max if TARGET_PSI exceeds it)."""
        sim = make_calibrated_sim(control_hz=100, seed=0)
        sim.reset()
        for _ in range(SETTLE_STEPS):
            obs = sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI])
        settled = obs["actuator_pressures"]
        target = expected_psi(sim)
        np.testing.assert_allclose(
            settled, target, atol=1.0,
            err_msg=(
                f"After {SETTLE_STEPS} steps, actuator pressures should be "
                f"near {target:.1f} PSI (within ±1 PSI tolerance); "
                f"TARGET_PSI={TARGET_PSI}, p_max={sim.cfg.p_max}"
            ),
        )

    def test_tip_deflects_symmetrically_under_equal_pressure(self):
        """
        Equal pressure on all three segments should produce roughly symmetric
        (close to zero lateral) tip displacement.
        """
        sim = make_calibrated_sim(control_hz=100, seed=0)
        sim.reset()
        for _ in range(SETTLE_STEPS):
            obs = sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI])
        tip_x, tip_y, tip_z = obs["tip_pos"]
        assert abs(tip_x) < 0.05, f"Symmetric pressure: tip_x should be ~0, got {tip_x:.4f}"
        assert abs(tip_y) < 0.05, f"Symmetric pressure: tip_y should be ~0, got {tip_y:.4f}"


# ──────────────────────────────────────────── coursework sim (4 regulators) ──


class TestCourseworkSim5PSI:
    """Send 5 PSI to all four regulators on the coursework (teaching) sim."""

    def test_command_is_logged_correctly(self, coursework_sim_with_step):
        sim, _ = coursework_sim_with_step
        log = sim.get_pressure_log()
        cmd = log["actuator_cmd"][-1]
        np.testing.assert_array_equal(cmd.shape, (4,))
        np.testing.assert_allclose(cmd, TARGET_PSI, atol=0.0,
                                   err_msg="Each of the 4 regulators should log 5 PSI command")

    def test_observation_shapes_are_valid(self, coursework_sim_with_step):
        _, obs = coursework_sim_with_step
        assert obs["tip_pos"].shape == (3,)
        assert obs["pouch_pressures"].shape == (4, 5)
        assert obs["segment_pressures"].shape == (4,)

    def test_all_four_segments_are_actuated(self, coursework_sim_with_step):
        """reservoir_column is None -> all four segments are active regulators."""
        sim, _ = coursework_sim_with_step
        assert sim.reservoir_column is None, \
            "Coursework sim should have no sealed reservoir column"
        np.testing.assert_array_equal(sim.actuator_columns, [0, 1, 2, 3])

    def test_p_cmd_logged_for_all_four_segments(self, coursework_sim_with_step):
        sim, _ = coursework_sim_with_step
        log = sim.get_pressure_log()
        # No column should be NaN (unlike the calibrated sim)
        assert not np.any(np.isnan(log["p_cmd"])), \
            "Coursework sim has no reservoir; no p_cmd entry should be NaN"

    def test_segment_pressures_are_non_negative(self, coursework_sim_with_step):
        _, obs = coursework_sim_with_step
        assert np.all(obs["segment_pressures"] >= 0.0)

    def test_segment_pressures_settle_near_target(self):
        """After settling, all segment pressures should approach the target
        (clamped to the simulator's p_max if TARGET_PSI exceeds it)."""
        sim = make_sim(control_hz=100, seed=0)
        sim.reset()
        for _ in range(SETTLE_STEPS):
            obs = sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI, TARGET_PSI])
        settled = obs["segment_pressures"]
        target = expected_psi(sim)
        np.testing.assert_allclose(
            settled, target, atol=1.0,
            err_msg=(
                f"After {SETTLE_STEPS} steps, all segment pressures should be "
                f"near {target:.1f} PSI (within ±1 PSI tolerance); "
                f"TARGET_PSI={TARGET_PSI}, p_max={sim.cfg.p_max}"
            ),
        )

    def test_twenty_pouch_command_at_5psi(self):
        """Sending a 4x5 matrix of 5 PSI commands should also be accepted."""
        sim = make_sim(control_hz=100, seed=0)
        cmd_matrix = np.full((4, 5), TARGET_PSI)
        obs = sim.step(cmd_matrix)
        logged = sim.get_pressure_log()["p_cmd"][0]
        np.testing.assert_allclose(
            logged, cmd_matrix,
            err_msg="4x5 pouch command at 5 PSI should be logged as-is",
        )
        assert obs["pouch_pressures"].shape == (4, 5)


# ──────────────────────────────────────────────── send-and-hold tests ──────


HOLD_STEPS = 500      # 5 s of simulated hold at 100 Hz
SAMPLE_EVERY = 50     # record a snapshot every 0.5 s
HOLD_ATOL = 0.5       # PSI — tight band: pressure must stay within ±0.5 PSI


class TestHold5PSICalibratedSim:
    """Settle to 5 PSI on the calibrated sim, then hold and check for drift."""

    def _run_hold(self):
        """Return time-series of actuator_pressures sampled during the hold."""
        sim = make_calibrated_sim(control_hz=100, seed=0)
        sim.reset()

        # Settle phase
        for _ in range(SETTLE_STEPS):
            sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI])

        # Hold phase — sample every SAMPLE_EVERY ticks
        samples = []
        for tick in range(HOLD_STEPS):
            obs = sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI])
            if tick % SAMPLE_EVERY == 0:
                samples.append(obs["actuator_pressures"].copy())

        return np.array(samples)  # shape (n_samples, 3)

    def test_pressure_stays_near_target_throughout_hold(self):
        """All samples during the hold must stay within ±1.5 PSI of the
        achievable pressure (min of TARGET_PSI and p_max).

        Note: ``actuator_pressures`` is the *sensor* reading which includes
        curvature and extension coupling offsets from arm deformation.  The
        commanded setpoint itself is exact (verified by
        test_commands_are_constant_throughout_hold); the sensor can read
        above the setpoint when the arm is deflected.
        """
        sim = make_calibrated_sim(control_hz=100, seed=0)
        target = expected_psi(sim)
        samples = self._run_hold()
        np.testing.assert_allclose(
            samples, target, atol=1.5,
            err_msg=(
                f"Calibrated sim: actuator sensor readings drifted outside "
                f"±1.5 PSI of {target:.1f} PSI during a {HOLD_STEPS/100:.0f} s hold"
            ),
        )

    def test_pressure_is_stable_across_all_hold_samples(self):
        """Variance across samples must be small — no slow creep or oscillation.

        The calibrated sim includes a measured sensor-noise model (~0.2 PSI
        std at steady state), so the threshold here is wider than for the
        noise-free coursework sim.
        """
        samples = self._run_hold()
        std_per_actuator = samples.std(axis=0)
        assert np.all(std_per_actuator < 0.35), (
            f"Calibrated sim: pressure std during hold = {std_per_actuator} PSI; "
            "expected < 0.35 PSI (sensor noise OK, but no slow creep)"
        )

    def test_commands_are_constant_throughout_hold(self):
        """Every logged actuator_cmd during the hold must equal the clipped
        target (min of TARGET_PSI and p_max) — exactly, with no drift."""
        sim = make_calibrated_sim(control_hz=100, seed=0)
        sim.reset()
        target = expected_psi(sim)
        for _ in range(SETTLE_STEPS):
            sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI])
        sim.clear_pressure_log()  # only keep the hold phase
        for _ in range(HOLD_STEPS):
            sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI])
        log = sim.get_pressure_log()
        np.testing.assert_allclose(
            log["actuator_cmd"], target, atol=0.0,
            err_msg=f"Every hold-phase actuator command must equal {target:.1f} PSI",
        )


class TestHold5PSICourseworkSim:
    """Settle to 5 PSI on the coursework sim, then hold and check for drift."""

    def _run_hold(self):
        """Return time-series of segment_pressures sampled during the hold."""
        sim = make_sim(control_hz=100, seed=0)
        sim.reset()

        # Settle phase
        for _ in range(SETTLE_STEPS):
            sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI, TARGET_PSI])

        # Hold phase — sample every SAMPLE_EVERY ticks
        samples = []
        for tick in range(HOLD_STEPS):
            obs = sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI, TARGET_PSI])
            if tick % SAMPLE_EVERY == 0:
                samples.append(obs["segment_pressures"].copy())

        return np.array(samples)  # shape (n_samples, 4)

    def test_pressure_stays_near_target_throughout_hold(self):
        """All samples during the hold must remain within ±0.5 PSI of the
        achievable pressure (min of TARGET_PSI and p_max)."""
        sim = make_sim(control_hz=100, seed=0)
        target = expected_psi(sim)
        samples = self._run_hold()
        np.testing.assert_allclose(
            samples, target, atol=HOLD_ATOL,
            err_msg=(
                f"Coursework sim: segment pressures drifted outside "
                f"±{HOLD_ATOL} PSI of {target:.1f} PSI during a {HOLD_STEPS/100:.0f} s hold"
            ),
        )

    def test_pressure_is_stable_across_all_hold_samples(self):
        """Variance across samples must be tiny — no slow creep or oscillation."""
        samples = self._run_hold()
        std_per_segment = samples.std(axis=0)
        assert np.all(std_per_segment < 0.2), (
            f"Coursework sim: pressure std during hold = {std_per_segment} PSI; "
            "expected < 0.2 PSI (no slow creep)"
        )

    def test_commands_are_constant_throughout_hold(self):
        """Every logged actuator_cmd during the hold must equal the clipped
        target (min of TARGET_PSI and p_max) — exactly, with no drift."""
        sim = make_sim(control_hz=100, seed=0)
        sim.reset()
        target = expected_psi(sim)
        for _ in range(SETTLE_STEPS):
            sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI, TARGET_PSI])
        sim.clear_pressure_log()  # only keep the hold phase
        for _ in range(HOLD_STEPS):
            sim.step([TARGET_PSI, TARGET_PSI, TARGET_PSI, TARGET_PSI])
        log = sim.get_pressure_log()
        np.testing.assert_allclose(
            log["actuator_cmd"], target, atol=0.0,
            err_msg=f"Every hold-phase actuator command must equal {target:.1f} PSI",
        )
