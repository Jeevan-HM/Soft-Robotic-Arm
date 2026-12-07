import math
import unittest

import numpy as np

from course_project.geometry import (
    bend_angles_from_chord,
    bend_angles_from_quaternion,
)


class ChordAngleTests(unittest.TestCase):
    def test_straight_hanging_chord_is_zero(self) -> None:
        result = bend_angles_from_chord([0.0, 0.0, 0.0], [0.0, 0.0, -1.0])

        self.assertAlmostEqual(result.bend, 0.0)
        self.assertAlmostEqual(result.out_of_plane, 0.0)

    def test_yz_bend_is_positive_toward_positive_y(self) -> None:
        result = bend_angles_from_chord([0.0, 0.0, 0.0], [0.0, 1.0, -1.0])

        self.assertAlmostEqual(result.bend, math.pi / 4.0)
        self.assertAlmostEqual(result.out_of_plane, 0.0)

    def test_xz_plane_and_neutral_offsets(self) -> None:
        raw_bend = math.atan2(1.0, 2.0)
        raw_out = math.atan2(0.5, math.hypot(1.0, 2.0))

        result = bend_angles_from_chord(
            [0.0, 0.0, 0.0],
            [1.0, 0.5, -2.0],
            plane="xz",
            neutral_bend=0.1,
            neutral_out_of_plane=0.05,
        )

        self.assertAlmostEqual(result.bend, raw_bend - 0.1)
        self.assertAlmostEqual(result.out_of_plane, raw_out - 0.05)

    def test_zero_length_chord_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bend_angles_from_chord([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])


class QuaternionAngleTests(unittest.TestCase):
    def test_identity_orientation_is_straight_hanging(self) -> None:
        result = bend_angles_from_quaternion([1.0, 0.0, 0.0, 0.0])

        self.assertAlmostEqual(result.bend, 0.0)
        self.assertAlmostEqual(result.out_of_plane, 0.0)

    def test_quaternion_bend_matches_yz_sign_convention(self) -> None:
        angle = 0.3
        # A positive x-axis rotation carries local -z toward world +y.
        quaternion = [math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0]

        result = bend_angles_from_quaternion(quaternion)

        self.assertAlmostEqual(result.bend, angle)
        self.assertAlmostEqual(result.out_of_plane, 0.0)

    def test_xyzw_order_and_reference_orientation(self) -> None:
        angle = 0.2
        reference_angle = 0.1
        distal = [0.0, -math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0)]
        reference = [
            0.0,
            -math.sin(reference_angle / 2.0),
            0.0,
            math.cos(reference_angle / 2.0),
        ]

        result = bend_angles_from_quaternion(
            distal,
            plane="xz",
            quaternion_order="xyzw",
            reference_quaternion=reference,
        )

        self.assertAlmostEqual(result.bend, angle - reference_angle)
        self.assertAlmostEqual(result.out_of_plane, 0.0)

    def test_nonfinite_quaternion_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bend_angles_from_quaternion([1.0, np.nan, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
