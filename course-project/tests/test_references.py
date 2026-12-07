import math
import unittest

import numpy as np

from course_project.references import (
    ComplexWaveformReference,
    ConstantReference,
    QuinticReference,
    SineReference,
    SmoothMultiSineReference,
)


class ReferenceTests(unittest.TestCase):
    def test_constant_preview(self) -> None:
        reference = ConstantReference(0.25)

        preview = reference.preview(2.0, [0.0, 0.1, 0.3])

        np.testing.assert_allclose(preview.times, [2.0, 2.1, 2.3])
        np.testing.assert_allclose(preview.values, 0.25)
        np.testing.assert_allclose(preview.velocities, 0.0)

    def test_sine_derivatives(self) -> None:
        reference = SineReference(amplitude=2.0, frequency_hz=0.5, offset=1.0)

        at_zero = reference.sample(0.0)
        at_quarter_period = reference.sample(0.5)

        self.assertAlmostEqual(at_zero.position, 1.0)
        self.assertAlmostEqual(at_zero.velocity, 2.0 * math.pi)
        self.assertAlmostEqual(at_quarter_period.position, 3.0)
        self.assertAlmostEqual(at_quarter_period.velocity, 0.0, places=14)
        self.assertAlmostEqual(at_quarter_period.acceleration, -2.0 * math.pi**2)

    def test_seeded_multi_sine_is_reproducible(self) -> None:
        first = SmoothMultiSineReference.from_seed([0.2, 0.1], [0.1, 0.25], seed=17)
        second = SmoothMultiSineReference.from_seed([0.2, 0.1], [0.1, 0.25], seed=17)

        self.assertEqual(first.sample(3.4), second.sample(3.4))
        np.testing.assert_array_equal(
            first.preview(1.0, [0.0, 0.2]).values,
            second.preview(1.0, [0.0, 0.2]).values,
        )

    def test_quintic_has_expected_endpoints_and_midpoint(self) -> None:
        reference = QuinticReference(start=-1.0, end=1.0, duration=4.0, start_time=2.0)

        before = reference.sample(1.0)
        middle = reference.sample(4.0)
        after = reference.sample(7.0)

        self.assertEqual(before.position, -1.0)
        self.assertEqual(before.velocity, 0.0)
        self.assertAlmostEqual(middle.position, 0.0)
        self.assertAlmostEqual(middle.velocity, 2.0 * 1.875 / 4.0)
        self.assertAlmostEqual(middle.acceleration, 0.0)
        self.assertEqual(after.position, 1.0)
        self.assertEqual(after.velocity, 0.0)

    def test_negative_preview_offset_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ConstantReference(0.0).preview(0.0, [-0.1])


class ComplexWaveformReferenceTests(unittest.TestCase):
    def test_seeded_waveform_is_reproducible_and_stateless(self) -> None:
        first = ComplexWaveformReference(0.07, seed=17)
        second = ComplexWaveformReference(0.07, seed=17)
        times = [0.0, 2.5, 39.9, 40.0, 45.0, -1.0]
        expected = [second.sample(time) for time in times]

        for time in reversed(times):
            first.sample(time)
        self.assertEqual([first.sample(time) for time in times], expected)
        self.assertNotEqual(first.sample(2.5), ComplexWaveformReference(0.07, seed=18).sample(2.5))

    def test_preview_matches_absolute_samples_beyond_sweep(self) -> None:
        reference = ComplexWaveformReference(0.07, duration=10.0, seed=3)
        preview = reference.preview(9.9, [0.0, 0.1, 0.2, 2.0])
        samples = [reference.sample(time) for time in preview.times]

        np.testing.assert_array_equal(preview.positions, [sample.position for sample in samples])
        np.testing.assert_array_equal(preview.velocities, [sample.velocity for sample in samples])
        np.testing.assert_array_equal(
            preview.accelerations, [sample.acceleration for sample in samples]
        )
        self.assertEqual(reference.preview(0.0, []).positions.shape, (0,))

    def test_amplitude_is_bounded_before_during_and_after_sweep(self) -> None:
        for amplitude in (0.0, 0.07, -0.07):
            with self.subTest(amplitude=amplitude):
                reference = ComplexWaveformReference(amplitude, seed=101)
                positions = [
                    reference.sample(time).position for time in np.linspace(-20.0, 100.0, 10001)
                ]
                self.assertLessEqual(float(np.max(np.abs(positions))), abs(amplitude) + 1e-14)

    def test_analytic_derivatives_match_finite_differences(self) -> None:
        reference = ComplexWaveformReference(
            0.07, frequency_hz=0.13, duration=8.0, start_time=2.0, seed=8
        )
        delta = 1e-4
        for time in (-2.0, 1.9, 2.0, 2.1, 3.5, 6.0, 9.9, 10.0, 10.1, 20.0):
            with self.subTest(time=time):
                left = reference.sample(time - delta)
                sample = reference.sample(time)
                right = reference.sample(time + delta)
                self.assertAlmostEqual(
                    sample.velocity, (right.position - left.position) / (2.0 * delta), delta=1e-8
                )
                self.assertAlmostEqual(
                    sample.acceleration,
                    (right.velocity - left.velocity) / (2.0 * delta),
                    delta=1e-8,
                )
                self.assertAlmostEqual(
                    sample.acceleration,
                    (right.position - 2.0 * sample.position + left.position) / delta**2,
                    delta=1e-7,
                )

    def test_position_velocity_and_acceleration_are_continuous_at_boundaries(self) -> None:
        reference = ComplexWaveformReference(0.07, duration=8.0, start_time=2.0)
        for boundary in (2.0, 10.0):
            with self.subTest(boundary=boundary):
                before = reference.sample(boundary - 1e-6)
                after = reference.sample(boundary + 1e-6)
                self.assertAlmostEqual(before.position, after.position, delta=1e-6)
                self.assertAlmostEqual(before.velocity, after.velocity, delta=1e-6)
                self.assertAlmostEqual(before.acceleration, after.acceleration, delta=1e-6)

    def test_start_time_translates_entire_waveform(self) -> None:
        original = ComplexWaveformReference(0.07, seed=5)
        shifted = ComplexWaveformReference(0.07, seed=5, start_time=3.0)
        for time in (-1.0, 0.0, 12.0, 40.0, 50.0):
            self.assertEqual(original.sample(time), shifted.sample(time + 3.0))

    def test_zero_amplitude_and_zero_frequency(self) -> None:
        zero_amplitude = ComplexWaveformReference(0.0)
        zero_frequency = ComplexWaveformReference(0.07, frequency_hz=0.0)
        for time in (-10.0, 0.0, 10.0, 40.0, 50.0):
            self.assertEqual(zero_amplitude.sample(time).position, 0.0)
            self.assertEqual(zero_amplitude.sample(time).velocity, 0.0)
            self.assertEqual(zero_amplitude.sample(time).acceleration, 0.0)
            self.assertEqual(zero_frequency.sample(time), zero_frequency.sample(0.0))
            self.assertEqual(zero_frequency.sample(time).velocity, 0.0)
            self.assertEqual(zero_frequency.sample(time).acceleration, 0.0)

    def test_invalid_parameters_and_times_are_rejected(self) -> None:
        for name in ("amplitude", "frequency_hz", "duration", "start_time"):
            for value in (math.nan, math.inf, -math.inf):
                with self.subTest(name=name, value=value):
                    arguments = {"amplitude": 0.07, name: value}
                    with self.assertRaisesRegex(ValueError, f"{name} must be finite"):
                        ComplexWaveformReference(**arguments)
        for arguments in (
            {"frequency_hz": -0.1},
            {"duration": 0.0},
            {"duration": -1.0},
            {"seed": -1},
            {"seed": 1.5},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                ComplexWaveformReference(0.07, **arguments)
        reference = ComplexWaveformReference(0.07)
        for time in (math.nan, math.inf, -math.inf):
            with (
                self.subTest(time=time),
                self.assertRaisesRegex(ValueError, "time must be finite"),
            ):
                reference.sample(time)
        with self.assertRaises(ValueError):
            reference.preview(0.0, [-0.1])
        with self.assertRaises(ValueError):
            reference.preview(0.0, [math.nan])


if __name__ == "__main__":
    unittest.main()
