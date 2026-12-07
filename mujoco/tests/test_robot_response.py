"""Checks for wiring, registration, causal pressure prediction and native modes."""
import csv
import numpy as np
import pytest

from soft_robotic_arm import make_robot_sim
from soft_robotic_arm.robot_data import load_robot_trial, rotation_matrix, rotation_vector
from soft_robotic_arm.robot_response import (
    PressureResponse, ResponseCalibration, backbone, normalise_regulators,
    regulators_to_pouches,
)


def test_eight_regulators_have_physical_shared_column_wiring():
    values = np.arange(8.)
    matrix = regulators_to_pouches(values)
    np.testing.assert_array_equal(matrix[0], values[:5])
    for column in range(1, 4):
        np.testing.assert_array_equal(matrix[column], np.repeat(values[column+4], 5))
    np.testing.assert_array_equal(normalise_regulators(matrix), values)
    np.testing.assert_array_equal(normalise_regulators([1., 2., 3., 4.]), [1., 1., 1., 1., 1., 2., 3., 4.])
    matrix[2, 3] += 1.
    with pytest.raises(ValueError, match="share one regulator"):
        normalise_regulators(matrix)


def test_pressure_diagnostic_bypasses_regulator_gain_delay_and_lag():
    response = PressureResponse(ResponseCalibration.load())
    pressure = np.arange(8.)*.6
    response.target(pressure, .005, measured=True)
    np.testing.assert_array_equal(response.pressure, pressure)


def test_native_prediction_cannot_anticipate_future_commands_and_reset_clears_state():
    first, second = make_robot_sim(visuals=False), make_robot_sim(visuals=False)
    try:
        prefix = [np.zeros(8) for _ in range(5)]
        for command in prefix:
            a, b = first.step(command), second.step(command)
            np.testing.assert_array_equal(a["pose_delta"], b["pose_delta"])
        future = np.zeros(8); future[5] = 10.
        for _ in range(150):
            a = first.step(future)
            b = second.step(np.zeros(8))
        assert np.linalg.norm(a["pose_delta"][:3]-b["pose_delta"][:3]) > .02
        first.reset()
        np.testing.assert_array_equal(first.observe()["pose_delta"], np.zeros(6))
        for _ in range(30):
            reset = first.step(np.zeros(8))
        np.testing.assert_allclose(reset["pose_delta"], 0., atol=1e-12)
    finally:
        first.close(); second.close()


@pytest.mark.parametrize("bad", [[np.nan]*8, [11.]*8, [-1.]*8, [1.]*3])
def test_invalid_setpoints_do_not_advance_physics(bad):
    sim = make_robot_sim(visuals=False)
    try:
        with pytest.raises(ValueError):
            sim.step(bad)
        assert sim.observe()["time"] == 0.
    finally:
        sim.close()


def test_response_calibration_rejects_wrong_wiring_and_nonfinite_values():
    payload = dict(ResponseCalibration.load().payload)
    payload["regulators"] = list(reversed(payload["regulators"]))
    with pytest.raises(ValueError, match="regulator order"):
        ResponseCalibration(payload)
    payload = dict(ResponseCalibration.load().payload)
    payload["pressure_gain"] = [float("nan")]*8
    with pytest.raises(ValueError, match="pressure_gain"):
        ResponseCalibration(payload)


def test_backbone_exactly_meets_predicted_tip_but_is_only_interpolation():
    rest = np.array([.03, .01, -.30])
    pose = np.array([.02, -.01, -.01, .1, .2, -.1])
    points = backbone(pose, rest)
    np.testing.assert_allclose(points[0], 0., atol=1e-14)
    np.testing.assert_allclose(points[-1], rest+pose[:3], atol=1e-14)


@pytest.mark.parametrize("angle", [0., .2, np.pi-1e-7])
def test_quaternion_rotation_log_handles_small_and_near_pi_changes(angle):
    axis = np.array([1., 2., -3.]); axis /= np.linalg.norm(axis)
    rotation = rotation_matrix(axis*angle)
    np.testing.assert_allclose(rotation_matrix(rotation_vector(rotation)), rotation, atol=3e-7)


def write_recording(path, suffix, coordinate_scale):
    fields = ["timestamp_s", "phase", "pressure_sample_age_s"]
    fields += [f"{kind}_regulator_{i}_psi" for kind in ("desired", "measured") for i in range(1, 9)]
    for rid in (1, 2, 3):
        fields += [f"rigid_body_{rid}_{a}_{suffix}" for a in "xyz"]
        fields += [f"rigid_body_{rid}_q{a}" for a in "xyzw"]
        fields += [f"rigid_body_{rid}_sample_age_s"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for i in range(100):
            t = i*.1
            row = {k: 0. for k in fields}
            row.update(timestamp_s=t, phase="hold" if t >= 3 else "zero", pressure_sample_age_s=.05)
            row["desired_regulator_6_psi"] = 10. if t >= 3 else 0.
            for rid in (1, 2, 3):
                row[f"rigid_body_{rid}_qw"] = 1.
                row[f"rigid_body_{rid}_sample_age_s"] = .01
                row[f"rigid_body_{rid}_y_{suffix}"] = (1.0 if rid < 3 else .7)*coordinate_scale
            row[f"rigid_body_3_x_{suffix}"] = (.01 if t >= 3 else 0.)*coordinate_scale
            if i == 80:
                row["rigid_body_3_sample_age_s"] = 1.
            writer.writerow(row)


def test_loader_corrects_known_holdout_heading_without_rescaling_true_metres(tmp_path):
    paths = [tmp_path/name for name in ("metres.csv", "bad_heading.csv", "millimetres.csv")]
    for path, suffix, scale in zip(paths, ("m", "mm", "mm"), (1., 1., 1000.)):
        write_recording(path, suffix, scale)
    trials = [load_robot_trial(path) for path in paths]
    for trial in trials:
        np.testing.assert_allclose(trial.initial_tip, [0., 0., -.3], atol=1e-12)
        np.testing.assert_allclose(trial.pose[50, :3], [.01, 0., 0.], atol=1e-12)
        assert not trial.valid[80]
    assert trials[1].quality["mislabeled_metres"]
    assert not trials[2].quality["mislabeled_metres"]
    assert trials[2].quality["position_scale_to_m"] == .001


def test_exhaust_retains_deformation_then_recovers_without_pose_feedback():
    sim = make_robot_sim(visuals=False)
    try:
        baseline = sim.calibration.zero.copy()
        pressure = baseline.copy(); pressure[5] += 8.
        for _ in range(100):
            inflated = sim.step_measured(pressure)
        initial = np.linalg.norm(inflated["pose_delta"][:3])
        assert initial > .02
        just_exhausted = sim.step_measured(baseline)
        np.testing.assert_array_equal(just_exhausted["regulator_pressures"], baseline)
        assert np.linalg.norm(just_exhausted["pose_delta"][:3]) > initial*.5
        for _ in range(300):
            recovered = sim.step_measured(baseline)
        assert np.linalg.norm(recovered["pose_delta"][:3]) < initial*.5
    finally:
        sim.close()


def test_late_fill_request_cannot_override_a_newer_exhaust():
    payload = dict(ResponseCalibration.load().payload)
    assert payload["schema_version"] in (2, 3)
    payload["pressure_delay_s"] = [.15]*8
    payload["pressure_delay_vent_s"] = [0.]*8
    response = PressureResponse(ResponseCalibration(payload))
    response.reset(np.zeros(8))
    pulse = np.zeros(8); pulse[5] = 10.
    for _ in range(4):
        response.target(pulse, .005)
    for _ in range(100):
        response.target(np.zeros(8), .005)
        np.testing.assert_array_equal(response.pressure, np.zeros(8))


def test_new_mount_setup_does_not_inherit_another_recordings_rest_pose():
    calibration = ResponseCalibration.load()
    response = PressureResponse(calibration)
    response.reset(calibration.zero, initial_tip=[.12, -.08, -.35],
                   initial_rotation=np.eye(3), mount_geometry=[9., 9., 9.])
    assert not response.context_supported
    for _ in range(40):
        np.testing.assert_allclose(response.target(np.zeros(8), .005), 0., atol=1e-12)


def test_native_result_does_not_depend_on_command_update_rate():
    slow, fast = make_robot_sim(control_hz=20., visuals=False), make_robot_sim(control_hz=40., visuals=False)
    try:
        for i in range(80):
            command = np.zeros(8)
            if i < 50:
                command[5:7] = 10.
            a = slow.step(command)
            fast.step(command); b = fast.step(command)
            np.testing.assert_allclose(a["pose_delta"], b["pose_delta"], atol=1e-12)
            np.testing.assert_allclose(a["regulator_pressures"], b["regulator_pressures"], atol=1e-12)
    finally:
        slow.close(); fast.close()


def test_identification_basis_matches_native_physics_including_initial_state():
    pytest.importorskip("scipy")
    from scripts.refine_robot import feature_trace
    sim = make_robot_sim(visuals=False)
    c = sim.calibration
    assert c.schema in (2, 3)
    initial_tip = c.rest_tip+[.005, 0., -.003]
    initial_rotation = c.rest_rotation.copy()
    pressure = np.tile(c.zero, (16, 1))
    pressure[1:9, 5] += 7.
    pressure[5:12, 6] += 9.
    context = c.default_context
    x, g = feature_trace(pressure, c.zero, c.feature_scale, np.array(c.payload["fit"]["theta"]),
                         .05, 10, context, len(c.contexts))
    coefficients = np.vstack([c.compliance, c.context_pose])
    expected = x@coefficients-g[:, None]*np.r_[initial_tip, rotation_vector(initial_rotation)]
    try:
        sim.reset(initial_tip=initial_tip, measured_pressures=c.zero,
                  initial_rotation=initial_rotation, mount_geometry=c.contexts[context])
        for i in range(len(pressure)-1):
            obs = sim.step_measured(pressure[i])
            np.testing.assert_allclose(obs["pose_delta"], expected[i+1], atol=2e-11)
    finally:
        sim.close()


def test_every_supplied_run_has_calibration_role_and_no_test_split():
    calibration = ResponseCalibration.load()
    source = calibration.payload["source"]
    assert source["data_role"] == "calibration_only"
    assert not source["validation"] and not source["testing"]
    assert len(source["calibration"]) == 25
    assert len(source["baseline_calibration"]) == 3
    assert all(row["data_role"] == "dynamic_calibration" for row in source["calibration"])
    assert sum("Holdout" in row["path"] for row in source["calibration"]) == 9


def test_random_pressure_changes_remain_finite_and_exhaust_all_channels():
    sim = make_robot_sim(visuals=False)
    rng = np.random.default_rng(31)
    try:
        # Stress the event ordering with more frequent changes than the logs.
        # This checks numerical stability, not robot accuracy on new patterns.
        for _ in range(350):
            obs = sim.step(rng.uniform(0., 10., 8))
            assert np.isfinite(obs["pose_delta"]).all()
            assert np.linalg.norm(obs["tip_relative"]) < 1.
        for _ in range(400):
            obs = sim.step(np.zeros(8))
        np.testing.assert_allclose(obs["regulator_pressures"], sim.response.initial_pressure, atol=.02)
    finally:
        sim.close()


def test_command_calibration_basis_matches_native_solver_on_synthetic_steps():
    pytest.importorskip("scipy")
    from scripts.refine_robot import command_feature_trace
    sim = make_robot_sim(visuals=False)
    c = sim.calibration
    assert c.schema == 3
    command = c.command_response
    initial_tip = c.rest_tip+[.003, -.002, -.001]
    initial_rotation = c.rest_rotation.copy()
    inputs = np.zeros((200, 8))
    inputs[5:100, 5] = 10.; inputs[60:150, 6] = 10.
    theta = np.array(c.payload["command_fit"]["theta"])
    x, g = command_feature_trace(inputs, theta, .05, 10, c.default_context, len(c.contexts))
    expected = x@np.vstack([command.compliance, command.context_pose])
    expected -= g[:, None]*np.r_[initial_tip, rotation_vector(initial_rotation)]
    try:
        sim.reset(initial_tip=initial_tip, initial_rotation=initial_rotation,
                  mount_geometry=c.contexts[c.default_context])
        for i in range(len(inputs)-1):
            obs = sim.step(inputs[i])
            np.testing.assert_allclose(obs["pose_delta"], expected[i+1], atol=3e-11)
    finally:
        sim.close()


def test_command_and_sensor_diagnostics_cannot_mix_unrelated_memory_states():
    sim = make_robot_sim(visuals=False)
    try:
        sim.step(np.zeros(8))
        with pytest.raises(ValueError, match="reset before switching"):
            sim.step_measured(sim.calibration.zero)
        sim.reset()
        obs = sim.step_measured(sim.calibration.zero)
        assert np.isfinite(obs["pose_delta"]).all()
    finally:
        sim.close()
