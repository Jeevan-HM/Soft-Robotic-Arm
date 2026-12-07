"""MuJoCo teaching, calibrated and two-way gas/body models of the soft arm."""

from __future__ import annotations

from importlib import import_module

from .calibration import RobotCalibration
from .model import ArmConfig, build_arm_xml


def __getattr__(name):
    # SOFA shares the pure NumPy calibration/data modules. Importing those
    # modules must not import or require the MuJoCo engine.
    modules = {"SoftArmSim": ".simulator", "RobotArmSim": ".robot_simulator",
               "DynamicArmSim": ".dynamic_simulator",
               "CircularTrackingTask": ".evaluation", "TrackingResult": ".evaluation",
               "evaluate_controller": ".evaluation", "make_reference": ".evaluation"}
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value

__version__ = "0.4.2"


def make_sim(
    *,
    control_hz: float = 100.0,
    seed: int | None = 0,
    **overrides,
) -> SoftArmSim:
    """Construct the barebones four-segment coursework simulator.

    ``step([p1, p2, p3, p4])`` commands Segments 1--4, broadcasting each value
    to its five pouches. ``step(pouch_command)`` with shape ``(4, 5)`` commands
    all twenty pouches independently: rows are S1--S4 and columns are P1--P5.
    The mechanics and pouch-sensor response come from the measured calibration.
    """
    from .simulator import SoftArmSim
    calibration = RobotCalibration.load()
    measured = calibration.simulator_kwargs("parallel", 0.0)
    teaching_defaults = {
        "sensor_noise_psi": measured["sensor_noise_psi"],
        "curvature_coupling": measured["curvature_coupling"],
        "extension_coupling": measured["extension_coupling"],
    }
    teaching_defaults.update(overrides)
    return SoftArmSim(
        cfg=calibration.make_arm_config(),
        control_hz=control_hz,
        seed=seed,
        reservoir_column=None,
        strict_segment_commands=True,
        **teaching_defaults,
    )


def make_calibrated_sim(
    *,
    reservoir_pressure_psi=2.0,
    control_hz: float = 100.0,
    topology: str = "parallel",
    seed: int | None = 0,
    **overrides,
) -> SoftArmSim:
    """Construct the measured three-actuator plant with sealed Segment 1."""
    return RobotCalibration.load().make_sim(
        topology=topology,
        reservoir_pressure_psi=reservoir_pressure_psi,
        control_hz=control_hz,
        seed=seed,
        **overrides,
    )


def make_robot_sim(*, control_hz=20., **kwargs):
    """Construct the November active-eight-regulator tip-pose model.

    This is distinct from the historical sealed-S1 PRC calibration returned
    by ``make_calibrated_sim``. See the validation report for measured errors
    and the limits of the estimated interior backbone.
    """
    from .robot_simulator import RobotArmSim
    return RobotArmSim(control_hz=control_hz, **kwargs)


def make_dynamic_sim(**kwargs):
    """Construct the UNFITTED two-way pouch-gas / body model (MuJoCo).

    Seal the PRC column with ``sim.charge_and_seal(2.0, columns=(0,))``, or
    leave every pouch driven for the eight-regulator plumbing.
    """
    from .dynamic_simulator import DynamicArmSim
    return DynamicArmSim(**kwargs)


__all__ = [
    "ArmConfig",
    "CircularTrackingTask",
    "DynamicArmSim",
    "RobotCalibration",
    "RobotArmSim",
    "SoftArmSim",
    "TrackingResult",
    "build_arm_xml",
    "evaluate_controller",
    "make_calibrated_sim",
    "make_dynamic_sim",
    "make_robot_sim",
    "make_reference",
    "make_sim",
]
