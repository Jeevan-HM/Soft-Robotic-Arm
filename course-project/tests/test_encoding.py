from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from course_project.encoding import PolicyObservationEncoder


def _observation(action_size: int):
    if action_size == 3:
        actuator = np.array([1.0, 2.0, 3.0])
        segments = np.array([2.0, 1.0, 2.0, 3.0])
        pouches = np.repeat(segments[:, None], 5, axis=1)
        reservoir = np.full(5, 2.0)
    elif action_size == 4:
        actuator = None
        segments = np.arange(1.0, 5.0)
        pouches = np.repeat(segments[:, None], 5, axis=1)
        reservoir = None
    else:
        actuator = None
        pouches = np.arange(20.0).reshape(4, 5) / 3.0
        segments = pouches.mean(axis=1)
        reservoir = None
    plant = SimpleNamespace(
        actuator_pressures=actuator,
        segment_pressures=segments,
        pouch_pressures=pouches,
        reservoir_pressures=reservoir,
    )
    return SimpleNamespace(
        plant=plant,
        reference=SimpleNamespace(position=0.02),
        reference_preview=SimpleNamespace(positions=np.array([0.03, 0.04, 0.05])),
        bend_angle=0.01,
        tracking_error=0.01,
        bend_rate=0.02,
        out_of_plane_angle=-0.01,
        previous_action=np.full(action_size, 4.5),
    )


def test_action_round_trip_for_all_layouts() -> None:
    for size in (3, 4, 20):
        encoder = PolicyObservationEncoder(size, 0.0, 9.0, preview_count=3)
        pressure = np.linspace(0.0, 9.0, size)
        normalized = encoder.normalize_action(pressure)
        np.testing.assert_allclose(
            encoder.denormalize_action(normalized), pressure, rtol=2e-7, atol=2e-7
        )


def test_observation_dimensions_follow_action_layout() -> None:
    for size in (3, 4, 20):
        encoder = PolicyObservationEncoder(size, 0.0, 9.0, preview_count=3)
        encoded = encoder.encode(_observation(size))
        assert encoded.shape == (9 + 2 * size,)
        assert np.all(np.isfinite(encoded))
        assert len(encoder.manifest()["observation_names"]) == encoded.size


def test_action_bounds_are_enforced() -> None:
    encoder = PolicyObservationEncoder(3, 0.0, 9.0, preview_count=3)
    try:
        encoder.denormalize_action([0.0, 0.0, 1.1])
    except ValueError as error:
        assert "[-1, 1]" in str(error)
    else:  # pragma: no cover
        raise AssertionError("out-of-range normalized action was accepted")


def test_asymmetric_neutral_maps_to_zero_without_losing_full_action_range() -> None:
    neutral = np.array([4.5, 1.8, 4.5])
    encoder = PolicyObservationEncoder(
        3,
        0.0,
        9.0,
        preview_count=3,
        neutral_pressure_action=neutral,
    )
    np.testing.assert_allclose(encoder.normalize_action(neutral), 0.0)
    np.testing.assert_allclose(encoder.denormalize_action(np.zeros(3)), neutral)
    np.testing.assert_allclose(encoder.denormalize_action(-np.ones(3)), 0.0)
    np.testing.assert_allclose(encoder.denormalize_action(np.ones(3)), 9.0)
    assert encoder.manifest()["neutral_pressure_action_psi"] == neutral.tolist()


def test_neutral_must_be_strictly_inside_pressure_bounds() -> None:
    for neutral in ([0.0, 2.0, 3.0], [1.0, 2.0, 9.0]):
        try:
            PolicyObservationEncoder(
                3,
                0.0,
                9.0,
                preview_count=3,
                neutral_pressure_action=neutral,
            )
        except ValueError as error:
            assert "strictly inside" in str(error)
        else:  # pragma: no cover
            raise AssertionError("boundary neutral pressure was accepted")
