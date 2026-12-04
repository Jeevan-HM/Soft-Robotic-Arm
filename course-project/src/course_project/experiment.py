"""Opinionated, simulation-first wiring for the course project.

The lower-level modules are intentionally reusable.  This module supplies one
documented experiment setup that follows the proposal: signed bend tracking at
100 Hz, a recurrent-policy observation contract, deterministic pressure
projection, an independent safety envelope, and a matched PID baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from course_project.controllers import ConstrainedPIDController, PIDConfig
from course_project.encoding import PolicyObservationEncoder
from course_project.env import (
    AngleTrackingConfig,
    AngleTrackingEnv,
    RewardConfig,
    TrackingObservation,
)
from course_project.plants import ActionMode, SoftArmPlant, SoftArmPlantConfig
from course_project.projection import PressureProjector
from course_project.references import (
    ComplexWaveformReference,
    QuinticReference,
    Reference,
    SineReference,
    SmoothMultiSineReference,
)
from course_project.safety import SafetyConfig, SafetySupervisor

ReferenceKind = Literal["sine", "multisine", "quintic", "complex"]


@dataclass(frozen=True, slots=True)
class SimulationExperimentConfig:
    """Reproducible nominal simulation and task settings.

    The pressure slew and safety values are conservative simulation defaults,
    not commissioned hardware limits.  They are deliberately exposed here so
    hardware-specific values can replace them later without changing the
    learned-policy interface.
    """

    action_mode: ActionMode = "calibrated_three"
    control_hz: float = 100.0
    seed: int = 0
    settle_time_s: float = 3.0
    episode_duration_s: float = 20.0
    reference_kind: ReferenceKind = "multisine"
    amplitude_deg: float = 4.0
    frequency_hz: float = 0.08
    fill_rate_psi_s: float = 6.0
    vent_rate_psi_s: float = 8.0
    max_abs_bend_deg: float = 20.0
    max_abs_out_of_plane_deg: float = 12.0

    def __post_init__(self) -> None:
        positive = (
            "control_hz",
            "episode_duration_s",
            "max_abs_bend_deg",
            "max_abs_out_of_plane_deg",
        )
        nonnegative = (
            "settle_time_s",
            "amplitude_deg",
            "frequency_hz",
            "fill_rate_psi_s",
            "vent_rate_psi_s",
        )
        for name in positive:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        for name in nonnegative:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.reference_kind not in ("sine", "multisine", "quintic", "complex"):
            raise ValueError("unknown reference_kind")


def build_reference(config: SimulationExperimentConfig) -> Reference:
    """Create the configured held-out or training reference in radians."""

    amplitude = float(np.deg2rad(config.amplitude_deg))
    if config.reference_kind == "sine":
        return SineReference(amplitude, config.frequency_hz)
    if config.reference_kind == "quintic":
        return QuinticReference(
            start=0.0,
            end=amplitude,
            duration=max(1.0, 0.6 * config.episode_duration_s),
            start_time=0.1 * config.episode_duration_s,
        )
    if config.reference_kind == "complex":
        return ComplexWaveformReference(
            amplitude=amplitude,
            frequency_hz=config.frequency_hz,
            duration=config.episode_duration_s,
            seed=config.seed + 17,
        )

    # The absolute weights sum to one, so ``amplitude_deg`` remains the
    # maximum possible excursion even when all components align.
    weights = np.array([0.45, 0.35, 0.20])
    center_frequency = max(config.frequency_hz, 1e-6)
    frequencies = center_frequency * np.array([0.625, 1.125, 1.75])
    return SmoothMultiSineReference.from_seed(
        amplitudes=amplitude * weights,
        frequencies_hz=frequencies,
        seed=config.seed + 17,
    )


def build_tracking_environment(
    config: SimulationExperimentConfig | None = None,
    *,
    simulator: Any | None = None,
) -> AngleTrackingEnv:
    """Build the proposal-aligned nominal environment."""

    resolved = config or SimulationExperimentConfig()
    plant = SoftArmPlant(
        SoftArmPlantConfig(
            action_mode=resolved.action_mode,
            control_hz=resolved.control_hz,
            seed=resolved.seed,
            settle_time_s=resolved.settle_time_s,
        ),
        simulator=simulator,
    )
    lower, upper = plant.pressure_bounds
    measured_lower, measured_upper = plant.measured_pressure_bounds
    projector = PressureProjector(
        lower_bounds=lower,
        upper_bounds=upper,
        fill_rates=resolved.fill_rate_psi_s,
        vent_rates=resolved.vent_rate_psi_s,
    )
    safety = SafetySupervisor(
        SafetyConfig(
            max_abs_bend=float(np.deg2rad(resolved.max_abs_bend_deg)),
            max_abs_out_of_plane=float(np.deg2rad(resolved.max_abs_out_of_plane_deg)),
            pressure_lower_bounds=measured_lower,
            pressure_upper_bounds=measured_upper,
            command_pressure_lower_bounds=lower,
            command_pressure_upper_bounds=upper,
            fallback_command=plant.neutral_action,
            max_timestamp_gap=2.5 * plant.dt,
            # The calibrated simulator includes 0.002 psi sensor noise, so a
            # measured value infinitesimally below zero is not a hard fault.
            pressure_tolerance=0.05,
        )
    )
    return AngleTrackingEnv(
        plant,
        build_reference(resolved),
        projector=projector,
        safety=safety,
        config=AngleTrackingConfig(
            plane="yz",
            angle_mode="orientation",
            max_duration_s=resolved.episode_duration_s,
            max_abs_out_of_plane=float(np.deg2rad(resolved.max_abs_out_of_plane_deg)),
            reward=RewardConfig(
                angle_error=100.0,
                out_of_plane=25.0,
                pressure_rate=2e-4,
                projection=0.05,
                fault=25.0,
            ),
        ),
    )


def build_policy_encoder(env: AngleTrackingEnv) -> PolicyObservationEncoder:
    """Build the fixed policy contract from a configured environment."""

    lower, upper = env.plant.pressure_bounds
    return PolicyObservationEncoder(
        env.action_size,
        lower,
        upper,
        preview_count=env.config.preview_count,
        neutral_pressure_action=env.plant.neutral_action,
    )


def build_pid_controller(env: AngleTrackingEnv) -> ConstrainedPIDController:
    """Build the matched constrained PID benchmark for ``env``."""

    lower, upper = env.plant.pressure_bounds
    return ConstrainedPIDController(
        PIDConfig(
            action_mode=env.plant.mode,
            plane=env.config.plane,
            neutral_action=env.plant.neutral_action,
            min_pressure_psi=lower,
            max_pressure_psi=upper,
        )
    )


class RecurrentPolicyController:
    """Deterministic evaluation adapter for a trained recurrent actor."""

    def __init__(self, agent: Any, encoder: PolicyObservationEncoder) -> None:
        if agent.config.observation_dim != encoder.observation_dim:
            raise ValueError("agent and encoder observation dimensions differ")
        if agent.config.action_dim != encoder.action_size:
            raise ValueError("agent and encoder action dimensions differ")
        self.agent = agent
        self.encoder = encoder

    def reset(self) -> None:
        self.agent.reset_hidden()

    def compute(self, observation: TrackingObservation) -> NDArray[np.float64]:
        normalized = self.agent.act(self.encoder.encode(observation), deterministic=True)
        return self.encoder.denormalize_action(normalized)


__all__ = [
    "RecurrentPolicyController",
    "ReferenceKind",
    "SimulationExperimentConfig",
    "build_pid_controller",
    "build_policy_encoder",
    "build_reference",
    "build_tracking_environment",
]
