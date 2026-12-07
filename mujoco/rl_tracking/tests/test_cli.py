from __future__ import annotations

from types import SimpleNamespace

import pytest

from course_project import cli, visualization
from course_project.cli import build_parser


def test_parser_exposes_complete_controller_workflow() -> None:
    parser = build_parser()
    assert parser.parse_args(["doctor"]).command == "doctor"
    assert parser.parse_args(["pid", "--mode", "segments_four"]).command == "pid"
    training = parser.parse_args(
        [
            "train",
            "--mode",
            "pouches_twenty",
            "--steps",
            "12",
            "--burn-in",
            "2",
            "--unroll",
            "3",
            "--domain-randomization",
        ]
    )
    assert training.steps == 12
    assert training.burn_in == 2
    assert training.unroll == 3
    assert training.domain_randomization
    evaluation = parser.parse_args(["evaluate", "policy.pt"])
    assert evaluation.checkpoint == "policy.pt"


def test_parser_accepts_apple_metal_for_training_and_evaluation() -> None:
    parser = build_parser()
    assert parser.parse_args(["train", "--device", "mps"]).device == "mps"
    assert parser.parse_args(["evaluate", "policy.pt", "--device", "mps"]).device == "mps"
    assert parser.parse_args(["train"]).device == "auto"
    assert parser.parse_args(["evaluate", "policy.pt"]).device == "auto"


def test_parser_accepts_training_progress_and_evaluation_media(tmp_path) -> None:
    parser = build_parser()
    training = parser.parse_args(["train", "--progress-dir", str(tmp_path)])
    assert training.progress_dir == tmp_path
    evaluation = parser.parse_args(
        [
            "evaluate",
            "policy.pt",
            "--plot",
            str(tmp_path / "tracking.png"),
            "--video",
            str(tmp_path / "arm.mp4"),
            "--video-fps",
            "30",
            "--compare-pid",
        ]
    )
    assert evaluation.plot == tmp_path / "tracking.png"
    assert evaluation.video == tmp_path / "arm.mp4"
    assert evaluation.video_fps == 30
    assert evaluation.compare_pid
    saved = parser.parse_args(["plot-training", "policy.pt", "--output-dir", str(tmp_path)])
    assert saved.output_dir == tmp_path


def test_dashboard_cli_opens_local_viewer_without_importing_training(tmp_path, monkeypatch) -> None:
    from course_project import dashboard

    captured = []
    monkeypatch.setattr(
        dashboard,
        "serve_dashboard",
        lambda path, **options: captured.append((path, options)),
    )
    assert cli.main(["dashboard", str(tmp_path), "--port", "8766", "--no-open"]) == 0
    assert captured == [(tmp_path, {"port": 8766, "open_browser": False})]
    arguments = build_parser().parse_args(["dashboard", str(tmp_path)])
    assert arguments.port == 8765
    assert arguments.open_browser


def test_visual_rollout_closes_video_encoder_if_rollout_fails(tmp_path, monkeypatch) -> None:
    events = []

    class FakeRecorder:
        frame_count = 0

        def __init__(self, path, **settings):
            assert path.name == "arm.mp4"
            assert settings == {"control_hz": 100, "fps": 10}

        def __enter__(self):
            events.append("open")
            return self

        def __exit__(self, exception_type, *exception_info):
            assert exception_type is RuntimeError
            events.append("close")

        def on_sample(self, env, sample):
            pass

    def fail_rollout(env, controller, **settings):
        assert settings["duration_s"] == 3
        assert settings["on_sample"].__self__.__class__ is FakeRecorder
        raise RuntimeError("controller failed")

    monkeypatch.setattr(visualization, "RolloutVideoRecorder", FakeRecorder)
    monkeypatch.setattr(cli, "rollout", fail_rollout)
    arguments = SimpleNamespace(video=tmp_path / "arm.mp4", video_fps=10)
    config = SimpleNamespace(control_hz=100, episode_duration_s=3)
    with pytest.raises(RuntimeError, match="controller failed"):
        cli._visual_rollout(object(), object(), config, arguments)
    assert events == ["open", "close"]


@pytest.mark.parametrize("pid_sample_count", [5, 3])
def test_evaluation_matches_actual_sac_horizon_and_closes_environments(
    tmp_path, monkeypatch, pid_sample_count
) -> None:
    environments = []
    captured = {}
    sac_result = SimpleNamespace(
        samples=(None,) * 5,
        total_reward=-1.0,
        terminated=True,
        truncated=False,
        metrics=SimpleNamespace(as_dict=lambda: {"angle_rmse_deg": 1.0}),
    )
    pid_result = SimpleNamespace(samples=(None,) * pid_sample_count)

    class FakeAgent:
        device = "cpu"

        def __init__(self, config):
            assert config.device == "cpu"

        def load_checkpoint(self, path, *, restore_rng):
            assert not restore_rng

    def build_env(config):
        env = SimpleNamespace(closed=False)

        def close():
            env.closed = True

        env.close = close
        environments.append(env)
        return env

    def matched_pid(env, controller, **settings):
        assert env is environments[1]
        assert controller == "pid"
        assert settings == {"steps": len(sac_result.samples)}
        return pid_result

    def save_plot(result, path, *, title, comparison):
        assert result is sac_result
        captured["comparison"] = comparison
        return path

    monkeypatch.setattr(
        cli, "_import_training_stack", lambda: (None, None, FakeAgent, SimpleNamespace, None, None)
    )
    monkeypatch.setattr(cli, "_load_checkpoint_state", lambda *args: {"config": {}})
    monkeypatch.setattr(cli, "build_tracking_environment", build_env)
    monkeypatch.setattr(cli, "build_policy_encoder", lambda env: object())
    monkeypatch.setattr(cli, "RecurrentPolicyController", lambda *args: "sac")
    monkeypatch.setattr(cli, "build_pid_controller", lambda env: "pid")
    monkeypatch.setattr(cli, "_visual_rollout", lambda *args: (sac_result, {}))
    monkeypatch.setattr(cli, "rollout", matched_pid)
    monkeypatch.setattr(visualization, "save_rollout_plot", save_plot)
    monkeypatch.setattr(cli, "_print_json", lambda value: captured.update(output=value))
    arguments = build_parser().parse_args(
        [
            "evaluate",
            "fake.pt",
            "--device",
            "cpu",
            "--duration",
            "40",
            "--plot",
            str(tmp_path / "plot.png"),
            "--compare-pid",
        ]
    )
    assert cli._evaluate(arguments) == 0
    assert len(environments) == 2
    assert all(env.closed for env in environments)
    if pid_sample_count == len(sac_result.samples):
        assert captured["comparison"] is pid_result
        assert "pid_comparison_note" not in captured["output"]["artifacts"]
    else:
        assert captured["comparison"] is None
        assert "omitted" in captured["output"]["artifacts"]["pid_comparison_note"]
