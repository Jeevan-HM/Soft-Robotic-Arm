"""Deterministic scalar reference signals for bend-angle tracking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index
from typing import Protocol

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class ReferenceSample:
    """Reference position and its first two time derivatives."""

    position: float
    velocity: float
    acceleration: float


@dataclass(frozen=True, slots=True)
class ReferencePreview:
    """Samples at absolute ``times`` generated from requested look-ahead offsets."""

    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray

    @property
    def values(self) -> np.ndarray:
        """Alias for ``positions`` useful in policy observations."""

        return self.positions


class Reference(Protocol):
    """Structural type implemented by all reference signals in this module."""

    def sample(self, time: float) -> ReferenceSample: ...

    def preview(self, time: float, offsets: npt.ArrayLike) -> ReferencePreview: ...


class _ReferenceBase:
    def preview(self, time: float, offsets: npt.ArrayLike) -> ReferencePreview:
        time = _finite_scalar(time, "time")
        look_ahead = np.asarray(offsets, dtype=float)
        if look_ahead.ndim != 1:
            raise ValueError("preview offsets must be a one-dimensional array")
        if not np.all(np.isfinite(look_ahead)):
            raise ValueError("preview offsets must contain only finite values")
        if np.any(look_ahead < 0.0):
            raise ValueError("preview offsets must be nonnegative")

        times = time + look_ahead
        samples = [self.sample(float(sample_time)) for sample_time in times]
        return ReferencePreview(
            times=times.copy(),
            positions=np.asarray([sample.position for sample in samples]),
            velocities=np.asarray([sample.velocity for sample in samples]),
            accelerations=np.asarray([sample.acceleration for sample in samples]),
        )


def _finite_scalar(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class ConstantReference(_ReferenceBase):
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite_scalar(self.value, "value"))

    def sample(self, time: float) -> ReferenceSample:
        _finite_scalar(time, "time")
        return ReferenceSample(self.value, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class SineReference(_ReferenceBase):
    amplitude: float
    frequency_hz: float
    offset: float = 0.0
    phase_rad: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        for name in ("amplitude", "offset", "phase_rad", "start_time"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        frequency = _finite_scalar(self.frequency_hz, "frequency_hz")
        if frequency < 0.0:
            raise ValueError("frequency_hz must be nonnegative")
        object.__setattr__(self, "frequency_hz", frequency)

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        omega = 2.0 * np.pi * self.frequency_hz
        phase = omega * (time - self.start_time) + self.phase_rad
        return ReferenceSample(
            position=float(self.offset + self.amplitude * np.sin(phase)),
            velocity=float(self.amplitude * omega * np.cos(phase)),
            acceleration=float(-self.amplitude * omega * omega * np.sin(phase)),
        )


@dataclass(frozen=True, slots=True)
class SmoothMultiSineReference(_ReferenceBase):
    """A continuously differentiable sum of fixed sinusoidal components."""

    amplitudes: Sequence[float]
    frequencies_hz: Sequence[float]
    phases_rad: Sequence[float] = ()
    offset: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        amplitudes = tuple(float(value) for value in self.amplitudes)
        frequencies = tuple(float(value) for value in self.frequencies_hz)
        phases = tuple(float(value) for value in self.phases_rad)
        if not amplitudes:
            raise ValueError("at least one sinusoidal component is required")
        if len(amplitudes) != len(frequencies):
            raise ValueError("amplitudes and frequencies_hz must have equal length")
        if not phases:
            phases = (0.0,) * len(amplitudes)
        if len(phases) != len(amplitudes):
            raise ValueError("phases_rad must be empty or match amplitudes")

        components = np.asarray((amplitudes, frequencies, phases), dtype=float)
        if not np.all(np.isfinite(components)):
            raise ValueError("multi-sine parameters must contain only finite values")
        if np.any(components[1] < 0.0):
            raise ValueError("frequencies_hz must be nonnegative")

        object.__setattr__(self, "amplitudes", amplitudes)
        object.__setattr__(self, "frequencies_hz", frequencies)
        object.__setattr__(self, "phases_rad", phases)
        object.__setattr__(self, "offset", _finite_scalar(self.offset, "offset"))
        object.__setattr__(self, "start_time", _finite_scalar(self.start_time, "start_time"))

    @classmethod
    def from_seed(
        cls,
        amplitudes: Sequence[float],
        frequencies_hz: Sequence[float],
        *,
        seed: int,
        offset: float = 0.0,
        start_time: float = 0.0,
    ) -> SmoothMultiSineReference:
        """Build a reproducible multi-sine with seeded component phases."""

        generator = np.random.default_rng(seed)
        phases = generator.uniform(-np.pi, np.pi, len(tuple(amplitudes)))
        return cls(
            amplitudes=amplitudes,
            frequencies_hz=frequencies_hz,
            phases_rad=phases,
            offset=offset,
            start_time=start_time,
        )

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        amplitudes = np.asarray(self.amplitudes)
        omega = 2.0 * np.pi * np.asarray(self.frequencies_hz)
        phase = omega * (time - self.start_time) + np.asarray(self.phases_rad)
        return ReferenceSample(
            position=float(self.offset + np.sum(amplitudes * np.sin(phase))),
            velocity=float(np.sum(amplitudes * omega * np.cos(phase))),
            acceleration=float(np.sum(-amplitudes * omega**2 * np.sin(phase))),
        )


@dataclass(frozen=True, slots=True)
class ComplexWaveformReference(_ReferenceBase):
    """A bounded, seeded mixture with changing amplitude and frequency.

    The position is ``amplitude * envelope * mixture``. The envelope is
    ``0.8 + 0.2 sin(2 pi * 0.15 * frequency_hz * elapsed + phase)``. The
    mixture combines sine components at 0.5 and 1.5 times ``frequency_hz``
    with weights 0.45 and 0.25, and a chirp with weight 0.30. The chirp
    frequency sweeps from 0.75 to 2 times ``frequency_hz`` over ``duration``
    using a quintic smoothstep; it holds those endpoint frequencies before
    and after the sweep. All four phases are reproducible from ``seed``.

    Since the weights sum to one and the envelope stays in [0.6, 1], the
    position never exceeds ``abs(amplitude)``. Position and both derivatives
    remain continuous at the sweep boundaries, including future previews
    beyond the episode duration. A zero frequency produces a constant
    seeded position. Sampling is stateless and accepts arbitrary times.
    """

    amplitude: float
    frequency_hz: float = 0.08
    duration: float = 40.0
    seed: int = 0
    start_time: float = 0.0
    _phases_rad: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("amplitude", "frequency_hz", "duration", "start_time"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        if self.frequency_hz < 0.0:
            raise ValueError("frequency_hz must be nonnegative")
        if self.duration <= 0.0:
            raise ValueError("duration must be positive")
        try:
            seed = index(self.seed)
        except TypeError as error:
            raise ValueError("seed must be a nonnegative integer") from error
        if seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        object.__setattr__(self, "seed", seed)
        phases = np.random.default_rng(seed).uniform(-np.pi, np.pi, 4)
        object.__setattr__(self, "_phases_rad", tuple(float(value) for value in phases))

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        elapsed = time - self.start_time
        omega = 2.0 * np.pi * self.frequency_hz
        normalized_time = elapsed / self.duration

        # The integral is taken from the start of the sweep. Continuing it
        # linearly after the sweep preserves phase and endpoint frequency.
        if normalized_time <= 0.0:
            blend, blend_rate, integral = 0.0, 0.0, 0.0
        elif normalized_time >= 1.0:
            blend, blend_rate, integral = 1.0, 0.0, normalized_time - 0.5
        else:
            s = normalized_time
            blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            blend_rate = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / self.duration
            integral = 2.5 * s**4 - 3.0 * s**5 + s**6

        chirp_phase = (
            omega * (0.75 * elapsed + 1.25 * self.duration * integral) + self._phases_rad[2]
        )
        chirp_rate = omega * (0.75 + 1.25 * blend)
        chirp_acceleration = omega * 1.25 * blend_rate
        phase = np.asarray(
            (
                0.5 * omega * elapsed + self._phases_rad[0],
                1.5 * omega * elapsed + self._phases_rad[1],
                chirp_phase,
            )
        )
        weights = np.asarray((0.45, 0.25, 0.30))
        phase_rates = np.asarray((0.5 * omega, 1.5 * omega, chirp_rate))
        mixture = float(np.sum(weights * np.sin(phase)))
        mixture_rate = float(np.sum(weights * phase_rates * np.cos(phase)))
        mixture_acceleration = float(
            np.sum(-weights * phase_rates**2 * np.sin(phase))
            + weights[2] * chirp_acceleration * np.cos(chirp_phase)
        )

        envelope_omega = 0.15 * omega
        envelope_phase = envelope_omega * elapsed + self._phases_rad[3]
        envelope = 0.8 + 0.2 * np.sin(envelope_phase)
        envelope_rate = 0.2 * envelope_omega * np.cos(envelope_phase)
        envelope_acceleration = -0.2 * envelope_omega**2 * np.sin(envelope_phase)
        return ReferenceSample(
            position=float(self.amplitude * envelope * mixture),
            velocity=float(self.amplitude * (envelope_rate * mixture + envelope * mixture_rate)),
            acceleration=float(
                self.amplitude
                * (
                    envelope_acceleration * mixture
                    + 2.0 * envelope_rate * mixture_rate
                    + envelope * mixture_acceleration
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class QuinticReference(_ReferenceBase):
    """Minimum-jerk point-to-point reference, held constant outside its move."""

    start: float
    end: float
    duration: float
    start_time: float = 0.0

    def __post_init__(self) -> None:
        for name in ("start", "end", "duration", "start_time"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        if self.duration <= 0.0:
            raise ValueError("duration must be positive")

    def sample(self, time: float) -> ReferenceSample:
        time = _finite_scalar(time, "time")
        normalized_time = (time - self.start_time) / self.duration
        if normalized_time <= 0.0:
            return ReferenceSample(self.start, 0.0, 0.0)
        if normalized_time >= 1.0:
            return ReferenceSample(self.end, 0.0, 0.0)

        s = normalized_time
        blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        blend_rate = (30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4) / self.duration
        blend_acceleration = (60.0 * s - 180.0 * s**2 + 120.0 * s**3) / self.duration**2
        displacement = self.end - self.start
        return ReferenceSample(
            position=float(self.start + displacement * blend),
            velocity=float(displacement * blend_rate),
            acceleration=float(displacement * blend_acceleration),
        )


MultiSineReference = SmoothMultiSineReference


__all__ = [
    "ComplexWaveformReference",
    "ConstantReference",
    "MultiSineReference",
    "QuinticReference",
    "Reference",
    "ReferencePreview",
    "ReferenceSample",
    "SineReference",
    "SmoothMultiSineReference",
]
