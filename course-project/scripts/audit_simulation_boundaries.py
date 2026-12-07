"""Reproduce plant and safety boundary behavior without changing controller code.

Run from the project folder with ``.venv/bin/python
scripts/audit_simulation_boundaries.py``. The JSON preserves both successful
physical-interface checks and the safety shortcomings observed during review.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from course_project.experiment import (
    SimulationExperimentConfig,
    build_tracking_environment,
)
from course_project.geometry import (
    bend_angles_from_chord,
    bend_angles_from_quaternion,
)
from course_project.plants import SoftArmPlant, SoftArmPlantConfig
from course_project.randomization import (
    DomainRandomizationConfig,
    sample_domain_parameters,
)

MODES = ("calibrated_three", "segments_four", "pouches_twenty")


def _angles(home: Any, observation: Any) -> dict[str, Any]:
    orientation = bend_angles_from_quaternion(
        observation.tip_quaternion,
        reference_quaternion=home.tip_quaternion,
    )
    chord_home = bend_angles_from_chord([0.0, 0.0, 0.576], home.tip_position)
    chord = bend_angles_from_chord(
        [0.0, 0.0, 0.576],
        observation.tip_position,
        neutral_bend=chord_home.bend,
        neutral_out_of_plane=chord_home.out_of_plane,
    )
    return {
        "orientation_bend_deg": float(np.rad2deg(orientation.bend)),
        "orientation_out_of_plane_deg": float(np.rad2deg(orientation.out_of_plane)),
        "chord_bend_deg": float(np.rad2deg(chord.bend)),
        "tip_displacement_mm": ((observation.tip_position - home.tip_position) * 1000.0).tolist(),
    }


def audit_neutral_and_signs() -> dict[str, Any]:
    neutral: list[dict[str, Any]] = []
    signs: list[dict[str, Any]] = []
    for mode in MODES:
        with SoftArmPlant(SoftArmPlantConfig(action_mode=mode, settle_time_s=3.0)) as plant:
            home = plant.reset()
            result = {
                "mode": mode,
                "settle_time_s": 3.0,
                "initial_episode_time_s": home.time,
                "neutral_command_psi": plant.neutral_action.tolist(),
                "initial_actual_segment_means_psi": plant.sim.p_actual.mean(axis=1).tolist(),
                "initial_measured_segment_means_psi": home.segment_pressures.tolist(),
                "actuator_transport_delay_s": plant.sim.actuator_delay_s,
            }
            for _ in range(700):
                observation = plant.step(plant.neutral_action)
            result.update(_angles(home, observation))
            result["neutral_hold_duration_s"] = observation.time
            result["final_actual_segment_means_psi"] = plant.sim.p_actual.mean(axis=1).tolist()
            neutral.append(result)

        for segment in (1, 3):
            with SoftArmPlant(SoftArmPlantConfig(action_mode=mode, settle_time_s=5.0)) as plant:
                home = plant.reset()
                command = plant.neutral_action.copy()
                if mode == "calibrated_three":
                    command[segment - 1] += 1.0
                elif mode == "segments_four":
                    command[segment] += 1.0
                else:
                    command.reshape(4, 5)[segment, :] += 1.0
                for _ in range(500):
                    observation = plant.step(command)
                result = {
                    "mode": mode,
                    "segment": f"S{segment + 1}",
                    "command_increment_psi": 1.0,
                    "hold_duration_s": observation.time,
                    **_angles(home, observation),
                }
                result["sign_matches_convention"] = bool(
                    result["orientation_bend_deg"] * (1 if segment == 1 else -1) > 0.0
                )
                signs.append(result)

    pouches: list[dict[str, Any]] = []
    for pouch in (0, 4):
        with SoftArmPlant(
            SoftArmPlantConfig(action_mode="pouches_twenty", settle_time_s=5.0)
        ) as plant:
            home = plant.reset()
            command = plant.neutral_action.copy()
            command.reshape(4, 5)[1, pouch] += 1.0
            for _ in range(500):
                observation = plant.step(command)
            pouches.append(
                {
                    "segment": "S2",
                    "pouch": f"P{pouch + 1}",
                    "command_increment_psi": 1.0,
                    "hold_duration_s": observation.time,
                    **_angles(home, observation),
                }
            )
    return {"neutral_hold": neutral, "signed_actuation": signs, "independent_pouches": pouches}


def audit_control_timing() -> list[dict[str, Any]]:
    results = []
    for hz in (60.0, 90.0, 100.0, 120.0):
        with SoftArmPlant(
            SoftArmPlantConfig(action_mode="segments_four", control_hz=hz, settle_time_s=0.0)
        ) as plant:
            plant.reset()
            observation = plant.step(plant.neutral_action)
            results.append(
                {
                    "requested_control_hz": hz,
                    "adapter_dt_s": plant.dt,
                    "actual_simulated_dt_s": observation.time,
                    "actual_minus_advertised_fraction": observation.time / plant.dt - 1.0,
                    "physics_substeps": plant.sim.n_sub_steps,
                    "timing_matches": bool(np.isclose(observation.time, plant.dt)),
                }
            )
    return results


def _safety_snapshot(env: Any, result: Any, step: int) -> dict[str, Any]:
    return {
        "step": step,
        "time_s": result.observation.time,
        "bend_deg": float(np.rad2deg(result.observation.bend_angle)),
        "out_of_plane_deg": float(np.rad2deg(result.observation.out_of_plane_angle)),
        "faulted": bool(result.info["faulted"]),
        "fault_count": int(result.info["fault_count"]),
        "terminated": bool(result.terminated),
        "reasons": list(result.info["safety"].status.reasons),
        "applied_command_psi": result.info["applied_action"].tolist(),
        "measured_action_pressures_psi": env._measured_action_pressures(
            result.observation.plant
        ).tolist(),
        "actual_segment_mean_pressures_psi": env.plant.sim.p_actual.mean(axis=1).tolist(),
    }


def audit_upper_pressure_command() -> list[dict[str, Any]]:
    results = []
    for mode in MODES:
        with build_tracking_environment(
            SimulationExperimentConfig(action_mode=mode, episode_duration_s=12.0)
        ) as env:
            env.reset()
            requested = np.full(env.action_size, 9.0)
            first_fault = None
            for step in range(1, 1201):
                result = env.step(requested)
                if result.info["faulted"] or result.terminated:
                    first_fault = _safety_snapshot(env, result, step)
                    break
            record = {
                "mode": mode,
                "requested_command_psi": requested.tolist(),
                "configured_command_upper_psi": 9.0,
                "configured_measurement_upper_psi": 9.0,
                "first_fault": first_fault,
                "final_state": _safety_snapshot(env, result, step),
            }
            if mode == "calibrated_three":
                simulator = env.plant.sim
                columns = simulator.actuator_columns
                record["calibrated_steady_state_pressure_targets_psi"] = (
                    simulator.actuator_pressure_gain[columns] * 9.0
                    + simulator.actuator_pressure_bias[columns]
                ).tolist()
            results.append(record)
    return results


def audit_first_state_violation() -> list[dict[str, Any]]:
    results = []
    for axis, limit in (("bend", 0.1), ("out_of_plane", 0.01)):
        config = SimulationExperimentConfig(
            amplitude_deg=0.0,
            episode_duration_s=5.0,
            max_abs_bend_deg=limit if axis == "bend" else 20.0,
            max_abs_out_of_plane_deg=limit if axis == "out_of_plane" else 12.0,
        )
        with build_tracking_environment(config) as env:
            env.reset()
            command = env.plant.neutral_action.copy()
            command[0 if axis == "bend" else 1] += 1.0
            for step in range(1, 501):
                result = env.step(command)
                angle = (
                    result.observation.bend_angle
                    if axis == "bend"
                    else result.observation.out_of_plane_angle
                )
                if abs(float(np.rad2deg(angle))) > limit:
                    results.append(
                        {
                            "axis": axis,
                            "test_limit_deg": limit,
                            "first_violation": _safety_snapshot(env, result, step),
                            # This deliberately probes one more call even if
                            # the prior result terminated, to expose latching.
                            "following_call": _safety_snapshot(env, env.step(command), step + 1),
                        }
                    )
                    break
            else:
                raise RuntimeError(f"failed to reproduce {axis} test boundary")
    return results


def audit_fallback_recovery() -> dict[str, Any]:
    with build_tracking_environment(SimulationExperimentConfig(episode_duration_s=6.0)) as env:
        # Continue after the fault to observe delayed pressure recovery.
        env.config.terminate_on_fault = False
        home = env.reset()
        first_fault = None
        first_recovery = None
        peak_pressure = -np.inf
        peak_time = None
        largest_command_jump = 0.0
        previous_command = home.previous_action.copy()
        for _ in range(600):
            result = env.step(np.full(3, 9.0))
            pressures = env._measured_action_pressures(result.observation.plant)
            command = result.info["applied_action"]
            largest_command_jump = max(
                largest_command_jump, float(np.max(np.abs(command - previous_command)))
            )
            previous_command = command.copy()
            if float(np.max(pressures)) > peak_pressure:
                peak_pressure = float(np.max(pressures))
                peak_time = result.observation.time
            if first_fault is None and result.info["faulted"]:
                first_fault = result.observation.time
            if first_fault is not None and first_recovery is None and np.all(pressures <= 9.05):
                first_recovery = result.observation.time
        return {
            "first_fault_time_s": first_fault,
            "peak_measured_pressure_psi": peak_pressure,
            "peak_time_s": peak_time,
            "first_recovered_below_measurement_limit_time_s": first_recovery,
            "largest_command_jump_psi": largest_command_jump,
            "normal_fill_step_limit_psi": 0.06,
            "normal_vent_step_limit_psi": 0.08,
            "final_measured_action_pressures_psi": pressures.tolist(),
            "final_latched": bool(env.safety.latched),
            "final_fault_count": env.fault_count,
            "final_fault_reasons": list(env.safety.fault_reasons),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/validation-2026-10-07/boundary-audit.json"),
    )
    arguments = parser.parse_args()
    output = {
        "scope": "MuJoCo simulation only; core controller code is unchanged by this script",
        "upstream_version": "soft-robotic-arm 0.4.2",
        "seed": 0,
        "geometry_and_actuation": audit_neutral_and_signs(),
        "control_timing": audit_control_timing(),
        "upper_pressure_commands": audit_upper_pressure_command(),
        "first_state_violations": audit_first_state_violation(),
        "fallback_recovery": audit_fallback_recovery(),
        "randomization_first_domains_same_seed": [
            sample_domain_parameters(
                DomainRandomizationConfig(seed=0), mode, np.random.default_rng(0)
            ).as_dict()
            for mode in MODES
        ],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(output, indent=2) + "\n")
    print(arguments.output.resolve())


if __name__ == "__main__":
    main()
