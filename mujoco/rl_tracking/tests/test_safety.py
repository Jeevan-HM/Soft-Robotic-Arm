import unittest

import numpy as np

from course_project.safety import SafetyConfig, SafetySupervisor


def make_supervisor() -> SafetySupervisor:
    return SafetySupervisor(
        SafetyConfig(
            max_abs_bend=0.5,
            max_abs_out_of_plane=0.1,
            pressure_lower_bounds=0.0,
            pressure_upper_bounds=9.0,
            fallback_command=np.full((2, 2), 2.0),
            max_timestamp_gap=0.2,
        )
    )


class SafetySupervisorTests(unittest.TestCase):
    def test_safe_command_passes_through(self) -> None:
        supervisor = make_supervisor()
        command = np.full((2, 2), 4.0)

        result = supervisor.apply(
            command,
            timestamp=0.0,
            bend=0.2,
            out_of_plane=0.05,
            pressures=np.full((2, 2), 3.0),
        )

        self.assertTrue(result.status.safe)
        self.assertFalse(result.used_fallback)
        np.testing.assert_array_equal(result.applied_command, command)

    def test_angle_fault_latches_fallback_until_reset(self) -> None:
        supervisor = make_supervisor()
        unsafe = supervisor.apply(
            np.full((2, 2), 4.0),
            timestamp=0.0,
            bend=0.6,
            out_of_plane=0.0,
            pressures=np.full((2, 2), 3.0),
        )
        still_latched = supervisor.apply(
            np.full((2, 2), 4.0),
            timestamp=0.1,
            bend=0.0,
            out_of_plane=0.0,
            pressures=np.full((2, 2), 3.0),
        )

        self.assertIn("bend_limit", unsafe.status.reasons)
        np.testing.assert_array_equal(unsafe.applied_command, 2.0)
        self.assertTrue(still_latched.used_fallback)

        supervisor.reset()
        recovered = supervisor.apply(
            np.full((2, 2), 4.0),
            timestamp=0.0,
            bend=0.0,
            out_of_plane=0.0,
            pressures=np.full((2, 2), 3.0),
        )
        self.assertTrue(recovered.status.safe)

    def test_out_of_plane_pressure_and_finite_faults(self) -> None:
        cases = (
            ({"out_of_plane": 0.2}, "out_of_plane_limit"),
            ({"pressures": np.full((2, 2), 10.0)}, "measured_pressure_limit"),
            ({"bend": np.nan}, "bend_nonfinite"),
            ({"command": np.full((2, 2), np.inf)}, "command_pressure_nonfinite"),
        )
        for changes, reason in cases:
            with self.subTest(reason=reason):
                supervisor = make_supervisor()
                values = {
                    "command": np.full((2, 2), 4.0),
                    "timestamp": 0.0,
                    "bend": 0.0,
                    "out_of_plane": 0.0,
                    "pressures": np.full((2, 2), 3.0),
                }
                values.update(changes)
                result = supervisor.apply(**values)
                self.assertIn(reason, result.status.reasons)
                self.assertTrue(result.used_fallback)

    def test_timestamp_must_increase_without_large_gaps(self) -> None:
        for second_timestamp, reason in (
            (1.0, "timestamp_gap"),
            (0.0, "timestamp_not_increasing"),
        ):
            with self.subTest(reason=reason):
                supervisor = make_supervisor()
                state = {
                    "bend": 0.0,
                    "out_of_plane": 0.0,
                    "pressures": np.full((2, 2), 3.0),
                }
                supervisor.check(timestamp=0.0, **state)
                status = supervisor.check(timestamp=second_timestamp, **state)
                self.assertIn(reason, status.reasons)
                self.assertTrue(status.latched)


if __name__ == "__main__":
    unittest.main()
