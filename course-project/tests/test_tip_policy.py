"""Cartesian policy contract, trajectory, and scoring regression checks."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rl_tracking import tip_experiment as experiment
from rl_tracking.tip_experiment import TipCase, VectorReference
from rl_tracking.tip_policy import (
    INITIAL_PARAMETERS,
    LOWER,
    PREVIEW_OFFSETS,
    UPPER,
    TipPolicy,
)

NEUTRAL = np.array([4.5, 1.8, 4.5])
JACOBIAN = np.diag([0.002, 0.003, 0.001])


def inputs():
    return {
        "position_offset_m": np.array([0.0002, -0.0004, 0.0001]),
        "velocity_m_s": np.array([0.0003, -0.0001, 0.0002]),
        "reference_now_m": np.array([0.0007, 0.0002, -0.0003]),
        "preview_positions_m": np.array(
            [
                [0, 0, 0],
                [0.001, 0.002, 0.0003],
                [0.002, 0.003, -0.0003],
                [0.004, 0.005, 0.0001],
                [0.006, 0.007, -0.0002],
            ]
        ),
        "preview_velocities_m_s": np.tile([0.0002, 0.0003, -0.0002], (5, 1)),
        "preview_accelerations_m_s2": np.tile([0.00004, -0.00003, 0.00002], (5, 1)),
        "previous_applied_psi": NEUTRAL.copy(),
        "dt": 0.01,
    }


def test_policy_uses_only_explicit_cartesian_preview_and_measured_feedback():
    parameters = INITIAL_PARAMETERS.copy()
    parameters[:3] = [1, 1.2, 0.8]
    parameters[-1] = 0.65
    policy = TipPolicy(parameters, JACOBIAN, NEUTRAL)
    # The exposed 0.5 and 0.8 second samples interpolate to this midpoint.
    future = np.array([0.003, 0.004, -0.0001])
    error = np.array([0.0005, 0.0006, -0.0004])
    expected_effort = (
        np.array([1, 1.2, 0.8]) * future
        + 0.9 * np.array([0.0002, 0.0003, -0.0002])
        + 0.12 * np.array([0.00004, -0.00003, 0.00002])
        + 0.3 * error
        + 0.05 * error * 0.01
        - 0.05 * np.array([0.0003, -0.0001, 0.0002])
    )
    # No environment, reference object, clock, or physical state is supplied.
    np.testing.assert_allclose(
        policy.compute(**inputs()), NEUTRAL + expected_effort / np.diag(JACOBIAN)
    )


@pytest.mark.parametrize("horizon,row", [(0.5, 2), (1.2, 4)])
def test_policy_accepts_exact_preview_endpoint(horizon, row):
    parameters = np.array([1, 1, 1, 0, 0, 0, 0, 0, horizon])
    values = inputs()
    actual = TipPolicy(parameters, JACOBIAN, NEUTRAL).compute(**values)
    np.testing.assert_allclose(
        actual, NEUTRAL + values["preview_positions_m"][row] / np.diag(JACOBIAN)
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("position_offset_m", [0, 0]),
        ("velocity_m_s", [0, float("nan"), 0]),
        ("reference_now_m", [float("inf"), 0, 0]),
        ("previous_applied_psi", [1, 2, 3, 4]),
        ("preview_positions_m", np.zeros((4, 3))),
        ("preview_velocities_m_s", np.zeros((6, 3))),
        ("preview_accelerations_m_s2", np.full((5, 3), float("nan"))),
        ("dt", 0),
        ("dt", -0.01),
        ("dt", float("nan")),
    ],
)
def test_policy_rejects_incomplete_or_nonfinite_controller_inputs(key, value):
    values = inputs()
    values[key] = value
    with pytest.raises(ValueError):
        TipPolicy(INITIAL_PARAMETERS, JACOBIAN, NEUTRAL).compute(**values)


def integral_inputs(error):
    return {
        "position_offset_m": np.zeros(3),
        "velocity_m_s": np.zeros(3),
        "reference_now_m": np.full(3, error),
        "preview_positions_m": np.zeros((5, 3)),
        "preview_velocities_m_s": np.zeros((5, 3)),
        "preview_accelerations_m_s2": np.zeros((5, 3)),
        "previous_applied_psi": NEUTRAL.copy(),
        "dt": 1.0,
    }


def test_integrator_clamps_both_directions_and_reset_clears_all_history():
    policy = TipPolicy(INITIAL_PARAMETERS, JACOBIAN, NEUTRAL)
    policy.compute(**integral_inputs(1.0))
    np.testing.assert_array_equal(policy.integral, np.full(3, 0.006))
    policy.reset()
    np.testing.assert_array_equal(policy.integral, 0.0)
    assert policy.previous_effort is None
    policy.compute(**integral_inputs(-1.0))
    np.testing.assert_array_equal(policy.integral, np.full(3, -0.006))


def test_integrator_stops_winding_up_when_projection_cannot_apply_requested_effort():
    policy = TipPolicy(INITIAL_PARAMETERS, JACOBIAN, NEUTRAL)
    values = integral_inputs(0.001)
    policy.compute(**values)
    np.testing.assert_allclose(policy.integral, 0.001)
    policy.compute(**values)  # The preceding request was reduced back to neutral.
    np.testing.assert_allclose(policy.integral, 0.001)
    values["previous_applied_psi"] = NEUTRAL + policy.inverse @ policy.previous_effort
    policy.compute(**values)  # Applying the requested effort permits integration.
    np.testing.assert_allclose(policy.integral, 0.002)
    values["reference_now_m"] = np.full(3, -0.001)
    values["previous_applied_psi"] = NEUTRAL.copy()
    policy.compute(**values)  # Opposite error permits the integral to unwind.
    np.testing.assert_allclose(policy.integral, 0.001)


def test_checkpoint_reload_preserves_custom_contract_and_action_sequence(tmp_path):
    neutral = np.array([4.6, 1.7, 4.4])
    original = TipPolicy(
        INITIAL_PARAMETERS, JACOBIAN, neutral, integral_limit_m_s=0.002
    )
    target = original.save(tmp_path / "policy.json", {"test_used_for_selection": False})
    restored = TipPolicy.load(target)
    assert restored.integral_limit_m_s == 0.002
    np.testing.assert_array_equal(restored.neutral_psi, neutral)
    for error in [0.001, 0.1, -0.001]:
        values = integral_inputs(error)
        values["previous_applied_psi"] = neutral.copy()
        np.testing.assert_array_equal(
            original.compute(**values), restored.compute(**values)
        )
    assert (
        json.loads(target.read_text())["metadata"]["test_used_for_selection"] is False
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", 2),
        ("algorithm", "different_algorithm"),
        ("parameter_names", ["wrong"] * 9),
        ("preview_offsets_s", [0.05, 0.2, 0.5, 0.8, 1.1]),
        ("parameters", [0.5] * 8),
        ("parameters", [float("nan")] * 9),
        ("parameters", (UPPER + 1).tolist()),
        ("parameters", (LOWER - 1).tolist()),
        ("jacobian_m_per_psi", np.zeros((3, 3)).tolist()),
        ("jacobian_m_per_psi", np.diag([1, 1, 0.001]).tolist()),
        ("jacobian_m_per_psi", np.full((3, 3), float("inf")).tolist()),
        ("neutral_psi", [1, 2]),
        ("neutral_psi", [1, float("nan"), 2]),
        ("integral_limit_m_s", 0),
        ("integral_limit_m_s", -1),
        ("integral_limit_m_s", float("nan")),
        ("integral_limit_m_s", float("inf")),
    ],
)
def test_checkpoint_rejects_incompatible_or_corrupt_controller_contract(
    tmp_path, key, value
):
    target = TipPolicy(INITIAL_PARAMETERS, JACOBIAN, NEUTRAL).save(
        tmp_path / "policy.json", {}
    )
    state = json.loads(target.read_text())
    state[key] = value
    target.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        TipPolicy.load(target)


@pytest.mark.parametrize(
    "family",
    [
        "sine",
        "multisine",
        "constant",
        "complex",
        "chirp",
        "waypoints",
        "quintic",
        "ellipse",
    ],
)
@pytest.mark.parametrize("ramp_s", [0, 2])
def test_cartesian_reference_derivatives_are_consistent_at_endpoints_and_interior(
    family, ramp_s
):
    reference = VectorReference(
        TipCase("derivatives", family, 41, 73, duration_s=10.0, ramp_s=ramp_s)
    )
    epsilon = 1e-6
    for time in [-0.1, 0, 0.3, 1, 2, 4, 9.99, 10, 11.2]:
        position, velocity, acceleration = reference.sample(time)
        before, after = (
            reference.sample(time - epsilon),
            reference.sample(time + epsilon),
        )
        np.testing.assert_allclose(
            velocity, (after[0] - before[0]) / (2 * epsilon), atol=1e-9, rtol=1e-5
        )
        np.testing.assert_allclose(
            acceleration, (after[1] - before[1]) / (2 * epsilon), atol=1e-8, rtol=1e-5
        )
        assert np.all(np.abs(position) <= experiment.AXIS_LIMITS_M + 1e-12)


def test_reference_preview_samples_only_the_explicit_fixed_horizons():
    reference = VectorReference(TipCase("preview", "chirp", 13, 19))
    preview = reference.preview(29.99)
    assert all(values.shape == (5, 3) for values in preview)
    for row, offset in enumerate(PREVIEW_OFFSETS):
        expected = reference.sample(29.99 + offset)
        for derivative in range(3):
            np.testing.assert_array_equal(
                preview[derivative][row], expected[derivative]
            )


def test_training_validation_and_held_out_reference_and_domain_seeds_are_disjoint():
    training = [
        case
        for generation in range(10)
        for case in experiment.training_cases(1000 + 7 * 100 + generation)
    ]
    validation, held_out = experiment.validation_cases(), experiment.test_cases()
    for key in ("reference_seed", "domain_seed", "name"):
        groups = [
            {getattr(case, key) for case in cases}
            for cases in (training, validation, held_out)
        ]
        assert groups[0].isdisjoint(groups[1])
        assert groups[0].isdisjoint(groups[2])
        assert groups[1].isdisjoint(groups[2])
    # Each unseen reference has a nominal-domain and randomized-domain pair.
    assert len({case.domain_seed for case in held_out}) == len(held_out) == 42
    assert len({case.reference_seed for case in held_out}) == 21
    assert {case.family for case in training} == {"sine", "multisine", "constant"}
    assert {"complex", "chirp", "waypoints", "quintic", "ellipse"}.issubset(
        {case.family for case in held_out} - {case.family for case in training}
    )


class SyntheticEnvironment:
    def __init__(self, fault_at=None):
        self.dt = 0.01
        self.tick = 0
        self.fault_at = fault_at
        self.fault_count = 0
        self.closed = False
        self.plant = SimpleNamespace(pressure_bounds=(np.zeros(3), np.full(3, 9.0)))

    def observation(self):
        return SimpleNamespace(
            time=self.tick * self.dt,
            previous_action=NEUTRAL.copy(),
            plant=SimpleNamespace(tip_position=np.zeros(3), tip_velocity=np.zeros(3)),
            bend_angle=0.0,
            out_of_plane_angle=0.0,
        )

    def reset(self):
        return self.observation()

    def step(self, command):
        self.tick += 1
        faulted = self.tick == self.fault_at
        self.fault_count += int(faulted)
        return SimpleNamespace(
            observation=self.observation(),
            terminated=faulted,
            info={"applied_action": np.asarray(command), "faulted": faulted},
        )

    def _measured_action_pressures(self, plant):
        return np.full(3, 2.0)

    def close(self):
        self.closed = True


class FixedVectorReference:
    def __init__(self, case):
        pass

    def sample(self, time):
        return np.array([0.003, 0.004, 0.012]), np.zeros(3), np.zeros(3)


def test_cartesian_metrics_use_euclidean_error_in_millimeters(monkeypatch):
    env = SyntheticEnvironment()
    monkeypatch.setattr(experiment, "make_environment", lambda case: (env, {}))
    monkeypatch.setattr(experiment, "VectorReference", FixedVectorReference)
    metrics, trace = experiment.run_case(
        TipCase("metric", "sine", 1, 2, duration_s=1),
        INITIAL_PARAMETERS,
        JACOBIAN,
        "neutral",
        retain=True,
    )
    assert metrics["rmse_mm"] == metrics["max_error_mm"] == 13.0
    assert metrics["mean_error_mm"] == metrics["p95_error_mm"] == 13.0
    np.testing.assert_array_equal(metrics["axis_rmse_mm"], [3, 4, 12])
    np.testing.assert_array_equal(trace[0, 1:4], [3, 4, 12])
    assert metrics["cost"] == 169.0
    assert metrics["completed"] and env.closed


@pytest.mark.parametrize("fault_at", [1, 37, 100])
def test_early_or_final_fault_is_penalized_in_complete_episode_cost(
    monkeypatch, fault_at
):
    case = TipCase("fault-cost", "sine", 1, 2, duration_s=1)
    monkeypatch.setattr(experiment, "VectorReference", FixedVectorReference)
    safe = SyntheticEnvironment()
    monkeypatch.setattr(experiment, "make_environment", lambda case: (safe, {}))
    safe_metrics = experiment.run_case(case, INITIAL_PARAMETERS, JACOBIAN, "neutral")
    faulty = SyntheticEnvironment(fault_at)
    monkeypatch.setattr(experiment, "make_environment", lambda case: (faulty, {}))
    metrics = experiment.run_case(case, INITIAL_PARAMETERS, JACOBIAN, "neutral")
    assert metrics["cost"] >= safe_metrics["cost"] + 1000
    assert metrics["samples"] == fault_at
    assert metrics["faults"] == 1


def test_small_nominal_mujoco_run_is_reproducible_and_respects_pressure_limits():
    case = TipCase("nominal-smoke", "sine", 161, 271, duration_s=0.12, ramp_s=2)
    first, first_trace = experiment.run_case(
        case, INITIAL_PARAMETERS, JACOBIAN, retain=True
    )
    second, second_trace = experiment.run_case(
        case, INITIAL_PARAMETERS, JACOBIAN, retain=True
    )
    np.testing.assert_array_equal(first_trace, second_trace)
    assert first["samples"] == first["expected_samples"] == 12
    assert first["completed"] and second["completed"]
    assert first["faults"] == first["command_slew_violations"] == 0
    assert first["max_measured_pressure_psi"] <= 9.05
    assert np.isfinite(first["rmse_mm"])


@pytest.mark.parametrize("neutral,limit", [([4.6, 1.8, 4.5], 0.006), (NEUTRAL, 0.002)])
def test_fixed_benchmark_rejects_custom_checkpoint_before_evaluation(
    tmp_path, monkeypatch, neutral, limit
):
    target = TipPolicy(INITIAL_PARAMETERS, JACOBIAN, neutral, limit).save(
        tmp_path / "policy.json", {}
    )

    def unexpected(*args):
        pytest.fail("benchmark ran before rejecting an incompatible checkpoint")

    monkeypatch.setattr(experiment, "source_snapshot", unexpected)
    monkeypatch.setattr(experiment, "tune_pid", unexpected)
    with pytest.raises(ValueError, match="neutral/integral"):
        experiment.evaluate(
            SimpleNamespace(policy=str(target), output=str(tmp_path / "evaluation"))
        )


def install_mock_evaluation(monkeypatch, *, mutate_policy=None):
    case = TipCase("mock-held-out", "sine", 80000, 90000, duration_s=30)
    monkeypatch.setattr(
        experiment, "source_snapshot", lambda output: "evaluation-source-hash"
    )
    monkeypatch.setattr(
        experiment, "tune_pid", lambda jacobian: (0.2, (0.7, 0.15, 0.1))
    )
    monkeypatch.setattr(experiment, "test_cases", lambda: [case])
    calls = []

    def run(case, parameters, jacobian, kind, retain, gains):
        calls.append((kind, np.array(parameters), gains))
        if mutate_policy is not None and kind == "learned":
            mutate_policy.write_bytes(mutate_policy.read_bytes() + b" ")
        rmse = {"learned": 0.2, "initial": 0.3, "pid": 0.4, "neutral": 1.0}[kind]
        return {
            "case": {"name": case.name},
            "controller": kind,
            "rmse_mm": rmse,
            "steady_rmse_mm": rmse,
            "max_error_mm": rmse * 2,
            "faults": 0,
            "completed": True,
            "command_slew_violations": 0,
        }, np.zeros((2, 17))

    monkeypatch.setattr(experiment, "run_case", run)
    return calls


def test_evaluation_records_exact_frozen_checkpoint_and_source_contract(
    tmp_path, monkeypatch
):
    parameters = INITIAL_PARAMETERS.copy()
    parameters[0] = 1.1
    target = TipPolicy(parameters, JACOBIAN, NEUTRAL).save(tmp_path / "policy.json", {})
    frozen_bytes = target.read_bytes()
    calls = install_mock_evaluation(monkeypatch)
    output = tmp_path / "evaluation"
    experiment.evaluate(SimpleNamespace(policy=str(target), output=str(output)))
    report = json.loads((output / "results.json").read_text())
    assert report["frozen_policy_sha256"] == hashlib.sha256(frozen_bytes).hexdigest()
    assert report["evaluation_source_manifest_sha256"] == "evaluation-source-hash"
    assert report["passed"] and all(report["acceptance"].values())
    assert [kind for kind, _, _ in calls] == ["learned", "initial", "pid", "neutral"]
    np.testing.assert_array_equal(calls[0][1], parameters)
    np.testing.assert_array_equal(calls[1][1], INITIAL_PARAMETERS)
    assert all(gains == (0.7, 0.15, 0.1) for _, _, gains in calls)
    assert len(list(output.glob("*.npz"))) == 4
    assert target.read_bytes() == frozen_bytes


def test_frozen_evaluation_rejects_checkpoint_mutation_before_report(
    tmp_path, monkeypatch
):
    target = TipPolicy(INITIAL_PARAMETERS, JACOBIAN, NEUTRAL).save(
        tmp_path / "policy.json", {}
    )
    install_mock_evaluation(monkeypatch, mutate_policy=target)
    output = tmp_path / "evaluation"
    with pytest.raises(RuntimeError, match="changed during frozen evaluation"):
        experiment.evaluate(SimpleNamespace(policy=str(target), output=str(output)))
    assert not (output / "results.json").exists()
