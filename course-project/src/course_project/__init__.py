"""Simulation-first recurrent control for a multisegment soft arm."""

from course_project.experiment import (
    SimulationExperimentConfig,
    build_pid_controller,
    build_policy_encoder,
    build_tracking_environment,
)

__version__ = "0.1.0"

__all__ = [
    "SimulationExperimentConfig",
    "build_pid_controller",
    "build_policy_encoder",
    "build_tracking_environment",
]
