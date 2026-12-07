"""Checks protecting the validity of the real-log comparison."""

import numpy as np

from scripts.evaluate_prc_replay import (
    fit_yaw_translation,
    hold,
    last_unique_indices,
    make_replay_sim,
    motion_metrics,
)


def test_command_replay_cannot_anticipate_later_setpoints():
    # A jittered control log can repeat timestamps; the final record wins.
    t = np.array([0., .013, .013, .029])
    commands = np.array([2., 3., 7., 5.])
    keep = last_unique_indices(t)
    values = hold(t[keep], commands[keep], [.01, .013, .02, .0289, .03])
    np.testing.assert_array_equal(values, [2., 7., 7., 7., 5.])


def test_coordinate_registration_cannot_hide_scale_reflection_or_vertical_error():
    theta = np.arange(100) * 2*np.pi/100
    pred = np.column_stack([np.cos(theta)*.02, np.sin(theta)*.01, theta*.001])
    # This "measurement" is reflected, amplified and vertically tilted.
    actual = pred * [-2., 2., 1.]
    actual[:, 2] += pred[:, 0]
    rotation, translation = fit_yaw_translation(pred, actual)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-12)
    np.testing.assert_array_equal(rotation[:, 2], [0., 0., 1.])
    registered = pred @ rotation + translation
    np.testing.assert_allclose(np.linalg.norm(np.diff(registered,axis=0),axis=1),
                               np.linalg.norm(np.diff(pred,axis=0),axis=1), atol=1e-12)
    assert np.linalg.norm(registered-actual) > .1


def test_motion_error_keeps_bias_separate_from_centered_shape():
    actual = np.array([[0.,0.,0.], [.001,.003,.005], [.002,.001,.004]])
    pred = actual + [.003,.004,0.]
    metrics = motion_metrics(pred, actual)
    np.testing.assert_allclose(metrics["rmse_3d_mm"], 5., atol=1e-12)
    np.testing.assert_allclose(metrics["rmse_lateral_mm"], 5., atol=1e-12)
    np.testing.assert_allclose(metrics["mean_error_xyz_mm"], [3.,4.,0.], atol=1e-12)
    assert metrics["centered_rmse_3d_mm"] < 1e-12


def test_mechanics_diagnostic_uses_absolute_measured_pressures_with_same_stiffness():
    primary = make_replay_sim(2.)
    conditional = make_replay_sim(2., measured=True)
    try:
        primary.reset()
        conditional.reset()
        np.testing.assert_allclose(conditional.model.jnt_stiffness, primary.model.jnt_stiffness)
        np.testing.assert_allclose(conditional.model.dof_damping, primary.model.dof_damping)
        measured = np.arange(20).reshape(4,5) * .4 + .2
        obs = conditional.step(measured)
        np.testing.assert_allclose(obs["p_actual"], measured, atol=1e-12)
    finally:
        primary.close()
        conditional.close()
