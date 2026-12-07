import unittest

import numpy as np

from course_project.projection import PressureProjector


class PressureProjectorTests(unittest.TestCase):
    def test_asymmetric_slew_limits(self) -> None:
        projector = PressureProjector(
            lower_bounds=0.0,
            upper_bounds=9.0,
            fill_rates=2.0,
            vent_rates=1.0,
        )

        result = projector.project([9.0, 0.0], [4.0, 4.0], dt=0.5)

        np.testing.assert_allclose(result.applied, [5.0, 3.5])
        np.testing.assert_allclose(result.delta, [1.0, -0.5])
        np.testing.assert_allclose(result.correction, [-4.0, 3.5])
        np.testing.assert_array_equal(result.activity.fill_slew, [True, False])
        np.testing.assert_array_equal(result.activity.vent_slew, [False, True])
        self.assertTrue(result.activity.any)

    def test_total_pressure_cap_is_euclidean_projection(self) -> None:
        projector = PressureProjector(
            lower_bounds=np.zeros(3),
            upper_bounds=np.full(3, 9.0),
            fill_rates=np.full(3, 100.0),
            vent_rates=np.full(3, 100.0),
            total_pressure_cap=6.0,
        )

        result = projector.project([4.0, 4.0, 4.0], [1.0, 1.0, 1.0], dt=1.0)

        np.testing.assert_allclose(result.applied, [2.0, 2.0, 2.0], atol=1e-12)
        self.assertLessEqual(float(np.sum(result.applied)), 6.0)
        self.assertTrue(result.activity.total_pressure)

    def test_supports_all_pouch_shape_and_per_channel_bounds(self) -> None:
        lower = np.zeros((4, 5))
        upper = np.arange(1.0, 21.0).reshape(4, 5)
        projector = PressureProjector(lower, upper, fill_rates=100.0, vent_rates=100.0)

        result = projector.project(upper + 1.0, upper / 2.0, dt=1.0)

        np.testing.assert_allclose(result.applied, upper)
        self.assertEqual(result.applied.shape, (4, 5))
        self.assertTrue(np.all(result.activity.upper_bound))

    def test_infeasible_sum_cap_under_slew_is_rejected(self) -> None:
        projector = PressureProjector(
            [0.0, 0.0],
            [9.0, 9.0],
            fill_rates=1.0,
            vent_rates=1.0,
            total_pressure_cap=1.0,
        )

        with self.assertRaisesRegex(ValueError, "infeasible"):
            projector.project([0.0, 0.0], [5.0, 5.0], dt=1.0)

    def test_nonfinite_input_is_rejected(self) -> None:
        projector = PressureProjector(0.0, 9.0, 1.0, 1.0)

        with self.assertRaises(ValueError):
            projector.project([np.nan], [0.0], dt=1.0)
        with self.assertRaises(ValueError):
            projector.project([1.0], [0.0], dt=np.inf)


if __name__ == "__main__":
    unittest.main()
