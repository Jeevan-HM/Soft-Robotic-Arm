"""Physical four-column execution, allocation, scoring, and split checks."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rl_tracking import full_actuation as experiment
from rl_tracking.follow_path import CartesianCSVReference
from rl_tracking.random_evaluation import generate_reference
from rl_tracking.tip_experiment import TipCase
from rl_tracking.tip_policy import TipPolicy

# Independent measured finite-difference result for the declared no-reservoir
# plant. Tests use it to exercise real episodes without repeating 160 s of
# system-identification settling for every check.
JACOBIAN = np.array(
    [
        [0.00181023277, 0.0, -0.00181023277, 0.0],
        [0.0, 0.00181023277, 0.0, -0.00181023277],
        [-0.000491600813] * 4,
    ]
)


def policy_inputs():
    return {
        "position_offset_m": np.zeros(3),
        "velocity_m_s": np.zeros(3),
        "reference_now_m": np.array([0.0003, -0.0002, 0.0001]),
        "preview_positions_m": np.zeros((5, 3)),
        "preview_velocities_m_s": np.zeros((5, 3)),
        "preview_accelerations_m_s2": np.zeros((5, 3)),
        "previous_applied_psi": experiment.NEUTRAL.copy(),
        "dt": 0.01,
    }


def test_four_output_policy_uses_minimum_norm_allocation_and_checkpoint(tmp_path):
    # Suppress feedforward, integral and damping so a Cartesian displacement
    # request can be checked independently of the policy implementation.
    parameters = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0.5])
    policy = TipPolicy(parameters, JACOBIAN, experiment.NEUTRAL)
    values = policy_inputs()
    pressure_delta = policy.compute(**values) - experiment.NEUTRAL
    assert pressure_delta.shape == (4,)
    np.testing.assert_allclose(JACOBIAN @ pressure_delta, values["reference_now_m"], atol=1e-15)
    null_direction = np.array([-0.5, 0.5, -0.5, 0.5])
    np.testing.assert_allclose(JACOBIAN @ null_direction, 0, atol=1e-15)
    np.testing.assert_allclose(pressure_delta @ null_direction, 0, atol=1e-14)
    for null_effort in (-2.0, -0.1, 0.1, 2.0):
        assert np.linalg.norm(pressure_delta) < np.linalg.norm(
            pressure_delta + null_effort * null_direction
        )
    checkpoint = policy.save(tmp_path / "four-output.json", {"reservoir_column": None})
    restored = TipPolicy.load(checkpoint)
    policy.reset()
    assert restored.action_size == 4
    np.testing.assert_array_equal(restored.compute(**values), policy.compute(**values))


def test_rectangular_allocator_rejects_rank_loss_and_wrong_pressure_dimension():
    with pytest.raises(ValueError):
        TipPolicy(experiment.INITIAL, np.zeros((3, 4)), experiment.NEUTRAL)
    values = policy_inputs()
    values["previous_applied_psi"] = np.ones(3)
    with pytest.raises(ValueError):
        TipPolicy(experiment.INITIAL, JACOBIAN, experiment.NEUTRAL).compute(**values)


def test_actual_mujoco_s1_is_active_without_delay_reservoir_or_pressure_offset():
    case = TipCase("physical-four", "constant", 12, 34, duration_s=2.0)
    env, domain = experiment.make_environment(case, noise_override=0.0)
    try:
        sim = env.plant.sim
        assert env.plant.mode == "segments_four"
        assert env.action_size == 4
        assert sim.reservoir_column is None
        assert not sim.uses_robot_calibration
        assert sim.strict_segment_commands
        assert sim.p_pre == 0
        assert sim.actuator_delay_steps == 0
        np.testing.assert_array_equal(sim.actuator_columns, [0, 1, 2, 3])
        np.testing.assert_array_equal(sim.actuator_pressure_gain, np.ones(4))
        np.testing.assert_array_equal(sim.actuator_pressure_bias, np.zeros(4))
        assert domain["reservoir_column"] is None
        sim.reset()
        before = sim.p_actual.copy()
        obs = sim.step(np.array([1.0, 0, 0, 0]))
        # S1 pressure responds on the first tick through first-order lag.
        assert np.all(sim.p_actual[0] > before[0])
        assert np.all(sim.p_actual[0] < 1.0)
        np.testing.assert_array_equal(sim.p_actual[1:], np.zeros((3, 5)))
        assert obs["time"] == pytest.approx(0.01)
        assert "reservoir_pressures" not in obs
        for _ in range(100):
            sim.step(np.array([1.0, 0, 0, 0]))
        assert np.all(sim.p_actual[0] > 0.8)
        np.testing.assert_array_equal(sim.p_actual[1:], np.zeros((3, 5)))
    finally:
        env.close()


def test_real_episode_cartesian_cost_reconstructs_from_named_trace_columns(tmp_path):
    case = TipCase(
        "cost-four",
        "sine",
        105,
        205,
        duration_s=4.0,
        randomized=True,
        amplitude_scale=0.65,
        ramp_s=2.0,
    )
    path = tmp_path / "actual-trace.npz"
    metrics = experiment.run_case(case, experiment.INITIAL, JACOBIAN, trace_path=path)
    saved = np.load(path)
    trace, names = saved["trace"], saved["columns"].tolist()
    assert names == experiment.TRACE_COLUMNS
    assert trace.shape == (400, len(names))
    index = {name: i for i, name in enumerate(names)}
    error = np.column_stack(
        [trace[:, index[f"ref_{axis}_mm"]] - trace[:, index[f"tip_{axis}_mm"]] for axis in "xyz"]
    )
    applied = trace[:, [index[f"applied_s{i}_psi"] for i in range(1, 5)]]
    measured = trace[:, [index[f"measured_s{i}_psi"] for i in range(1, 5)]]
    delta = np.diff(np.vstack([experiment.NEUTRAL, applied]), axis=0)
    pressure_delta_squared = np.sum(delta**2, axis=1)
    np.testing.assert_allclose(
        trace[:, index["command_delta_squared"]], pressure_delta_squared, atol=1e-15
    )
    squared_error = np.sum(error**2, axis=1)
    expected_cost = (
        np.sum(squared_error) / metrics["expected_samples"]
        + 0.002 * np.sum(pressure_delta_squared) / metrics["expected_samples"]
        + 1000 * (metrics["expected_samples"] - len(trace)) / metrics["expected_samples"]
        + 1000 * metrics["faults"]
    )
    assert metrics["cost"] == pytest.approx(expected_cost, abs=1e-15)
    assert metrics["rmse_mm"] == pytest.approx(np.sqrt(np.mean(squared_error)))
    assert metrics["max_measured_pressure_psi"] == pytest.approx(measured.max())
    np.testing.assert_allclose(metrics["command_span_psi"], np.ptp(applied, axis=0))
    assert metrics["completed"]
    assert metrics["faults"] == 0
    assert metrics["command_bound_violations"] == 0
    assert metrics["command_slew_violations"] == 0
    assert np.ptp(applied[:, 0]) > 1e-3  # S1 is part of the tracking actions.


def test_same_reference_and_domain_are_reproducible_and_matched_across_controllers(tmp_path):
    _, manifest = generate_reference("random_multisine", 2026102800, False, duration_s=0.4)
    case = TipCase(
        "matched-four", "random_multisine", 2026102800, 2027102800, duration_s=0.4, randomized=True
    )
    traces, metrics = [], []
    for index, kind in enumerate(("initial", "initial", "neutral")):
        path = tmp_path / f"matched-{index}.npz"
        metrics.append(
            experiment.run_case(
                case,
                experiment.INITIAL,
                JACOBIAN,
                kind=kind,
                reference_manifest=manifest,
                trace_path=path,
            )
        )
        traces.append(np.load(path)["trace"])
    np.testing.assert_array_equal(traces[0], traces[1])
    np.testing.assert_array_equal(traces[0][:, :4], traces[2][:, :4])
    assert metrics[0]["domain"] == metrics[1]["domain"] == metrics[2]["domain"]
    assert metrics[0]["home_m"] == metrics[1]["home_m"] == metrics[2]["home_m"]
    assert not np.array_equal(traces[0][:, 11:15], traces[2][:, 11:15])


def test_early_truncation_receives_missing_horizon_penalty(monkeypatch, tmp_path):
    original_factory = experiment.make_environment

    def early_truncation(case):
        env, domain = original_factory(case)
        original_step = env.step

        def step(command):
            return replace(original_step(command), truncated=True)

        env.step = step
        return env, domain

    monkeypatch.setattr(experiment, "make_environment", early_truncation)
    case = TipCase("early-truncated-four", "constant", 11, 22, duration_s=1.0)
    path = tmp_path / "truncated.npz"
    metrics = experiment.run_case(case, experiment.INITIAL, JACOBIAN, trace_path=path)
    assert metrics["samples"] == 1
    assert not metrics["completed"]
    assert metrics["cost"] >= 990.0


def test_final_tick_fault_is_penalized_even_when_horizon_is_full(monkeypatch):
    original_factory = experiment.make_environment

    def final_fault(case):
        env, domain = original_factory(case)
        original_step = env.step
        calls = 0

        def step(command):
            nonlocal calls
            calls += 1
            result = original_step(command)
            if calls == 10:
                info = dict(result.info, fault_count=1, faulted=True)
                return replace(result, terminated=True, info=info)
            return result

        env.step = step
        return env, domain

    monkeypatch.setattr(experiment, "make_environment", final_fault)
    case = TipCase("final-fault-four", "constant", 11, 22, duration_s=0.1)
    metrics = experiment.run_case(case, experiment.INITIAL, JACOBIAN)
    assert metrics["samples"] == 10
    assert metrics["faults"] == 1
    assert metrics["cost"] >= 1000


def test_training_validation_and_test_reference_and_domain_seeds_are_disjoint():
    training = [
        case
        for generation in range(10)
        for case in experiment.training_cases(1000 + 7 * 100 + generation)
    ]
    validation = experiment.validation_cases()
    held_out = experiment.test_cases()
    for key in ("reference_seed", "domain_seed"):
        groups = [
            {getattr(case, key) for case in cases} for cases in (training, validation, held_out)
        ]
        assert groups[0].isdisjoint(groups[1])
        assert groups[0].isdisjoint(groups[2])
        assert groups[1].isdisjoint(groups[2])
        # Fresh-random evaluation has a separate recorded seed namespace.
        assert max(set.union(*groups)) < 2026102800
    assert {case.family for case in training} == {"sine", "multisine", "constant"}
    assert {case.family for case in held_out} - {case.family for case in training} == {
        "complex",
        "chirp",
        "waypoints",
        "quintic",
        "ellipse",
    }


def test_follow_csv_preserves_exact_reference_and_frozen_four_output_policy(tmp_path):
    checkpoint = TipPolicy(experiment.INITIAL, JACOBIAN, experiment.NEUTRAL).save(
        tmp_path / "four-policy.json", {"action_mode": "segments_four"}
    )
    policy_bytes = checkpoint.read_bytes()
    csv_path = tmp_path / "path.csv"
    csv_path.write_text("time_s,x_mm,y_mm,z_mm\n0,0,0,0\n0.2,0.2,-0.1,0.05\n0.5,0,0.1,-0.03\n")
    reference_bytes = csv_path.read_bytes()
    reference = CartesianCSVReference.from_csv(csv_path)
    output = tmp_path / "csv-run"
    experiment.follow(
        SimpleNamespace(
            policy=str(checkpoint),
            reference=str(csv_path),
            output=str(output),
            seed=101,
            randomized=False,
        )
    )
    metrics = json.loads((output / "results.json").read_text())
    stored = np.load(output / "trace.npz")
    trace = stored["trace"]
    names = stored["columns"].tolist()
    assert trace.shape == (50, len(experiment.TRACE_COLUMNS))
    assert names == metrics["trace_columns"]
    for name in ("requested", "applied", "measured"):
        assert sum(column.startswith(name + "_s") for column in names) == 4
    expected_targets_mm = np.stack([reference.sample(t)[0] * 1000 for t in trace[:, 0]])
    np.testing.assert_allclose(trace[:, 1:4], expected_targets_mm, rtol=0, atol=1e-12)
    assert checkpoint.read_bytes() == policy_bytes
    assert csv_path.read_bytes() == reference_bytes
    assert metrics["policy_sha256"] == hashlib.sha256(policy_bytes).hexdigest()
    assert not metrics["reference_modified_online"]
    assert metrics["completed"]
    assert metrics["faults"] == 0
