from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

from course_project import progress
from course_project.progress import TrainingProgressLogger, plot_checkpoint_progress


class Clock:
    def __init__(self) -> None:
        self.value = 1700000000.0

    def __call__(self) -> float:
        return self.value


def observation(time_s: float, target_deg: float, actual_deg: float = 0.0):
    return SimpleNamespace(
        time=time_s,
        reference=SimpleNamespace(position=math.radians(target_deg)),
        bend_angle=math.radians(actual_deg),
    )


def live_state(logger: TrainingProgressLogger):
    return json.loads(logger.live_path.read_text())


@dataclass
class Result:
    total_steps: int = 0
    updates: int = 0
    episode_returns: list[float] = field(default_factory=list)
    episode_lengths: list[int] = field(default_factory=list)
    final_metrics: dict[str, float] = field(default_factory=dict)


@pytest.fixture
def captured_plots(monkeypatch):
    plots = []

    def capture(path, episodes, updates, **kwargs):
        plots.append((path, [dict(item) for item in episodes], list(updates), kwargs))

    monkeypatch.setattr(progress, "_plot_progress", capture)
    return plots


def test_callback_events_are_immediately_saved_and_episode_refreshes_plot(
    tmp_path, captured_plots
) -> None:
    logger = TrainingProgressLogger(tmp_path, {"control_hz": 100, "device": "mps"})
    logger("reset", {"episode": 0, "info": {"action": np.array([1.0, 2.0])}})
    logger("update", {"step": 16, "metrics": {"actor_loss": -0.5, "alpha": 0.2}})
    assert len(captured_plots) == 0
    logger("episode", {"step": 20, "return": -4.0, "length": 20})
    lines = [json.loads(line) for line in logger.events_path.read_text().splitlines()]
    assert [item["event"] for item in lines] == ["metadata", "reset", "update", "episode"]
    assert lines[1]["payload"]["info"]["action"] == [1.0, 2.0]
    assert len(captured_plots) == 1
    _, episodes, updates, _ = captured_plots[-1]
    assert episodes == [{"step": 20, "return": -4.0, "length": 20, "partial": False}]
    assert updates == [{"step": 16, "metrics": {"actor_loss": -0.5, "alpha": 0.2}}]


def test_finish_adds_budget_boundary_episode_without_duplicates(tmp_path, captured_plots) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    logger("episode", {"step": 20, "return": -4.0, "length": 20})
    result = Result(30, 0, [-4.0, -3.0], [20, 10])
    assert logger.finish(result) == tmp_path / "training-progress.png"
    event_count = len(logger.events_path.read_text().splitlines())
    logger.finish(result)
    assert len(logger.events_path.read_text().splitlines()) == event_count
    assert len(logger.episodes) == 2
    assert logger.episodes[-1] == {"step": 30, "return": -3.0, "length": 10, "partial": True}
    summary = json.loads(logger.summary_path.read_text())
    assert summary["training_result"]["total_steps"] == 30
    assert summary["recorded_update_count"] == 0
    assert captured_plots[-1][2] == []
    with pytest.raises(RuntimeError, match="after finish"):
        logger("reset", {})


def test_finish_does_not_duplicate_full_episode_callbacks(tmp_path, captured_plots) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    logger("episode", {"step": 10, "return": -1.0, "length": 10})
    logger.finish(Result(10, 0, [-1.0], [10], {"critic1_loss": 0.25}))
    assert len(logger.episodes) == 1
    assert not logger.episodes[0]["partial"]
    # A final metric is a scalar snapshot, not a fabricated time series.
    assert captured_plots[-1][2] == []


def test_finish_checks_recorded_episode_consistency(tmp_path, captured_plots) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    logger("episode", {"step": 10, "return": -1.0, "length": 10})
    with pytest.raises(ValueError, match="do not match"):
        logger.finish(Result(10, 0, [-2.0], [10]))


def test_existing_nonempty_progress_is_not_silently_overwritten(tmp_path) -> None:
    first = TrainingProgressLogger(tmp_path, {"seed": 1})
    initial_contents = first.events_path.read_text()
    with pytest.raises(FileExistsError, match="fresh output directory"):
        TrainingProgressLogger(tmp_path, {"seed": 2})
    assert first.events_path.read_text() == initial_contents


def test_empty_metrics_and_no_completed_episodes_render_real_png(tmp_path) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    logger("update", {"step": 1})
    logger.finish(Result(0, 1))
    assert logger.plot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert logger.plot_path.stat().st_size > 1000


def test_real_plot_labels_normalized_reward_and_partial_boundary(tmp_path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    captured = []
    original_save = Figure.savefig

    def save(figure, *args, **kwargs):
        captured.append(
            {
                "reward_y": list(figure.axes[0].lines[0].get_ydata()),
                "reward_x": list(figure.axes[0].lines[0].get_xdata()),
                "ylabel": figure.axes[0].get_ylabel(),
                "title": figure._suptitle.get_text(),
            }
        )
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    logger = TrainingProgressLogger(tmp_path, {})
    logger("episode", {"step": 10, "return": -2.0, "length": 10})
    logger.finish(Result(15, 0, [-2.0, -2.0], [10, 5]))
    assert captured[-1]["reward_y"] == [-0.2, -0.4]
    assert captured[-1]["reward_x"] == [10, 15]
    assert "reward / control step" in captured[-1]["ylabel"]
    assert "not held-out tracking accuracy" in captured[-1]["title"]


def test_checkpoint_plot_uses_recorded_episodes_not_final_metrics(tmp_path, captured_plots) -> None:
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "legacy.pt"
    result = Result(30, 2, [-2.0, -8.0], [10, 20], {"actor_loss": -0.5})
    torch.save({"extra": {"training_result": progress._result_dict(result)}}, checkpoint)
    path = plot_checkpoint_progress(checkpoint, tmp_path / "plots")
    assert path == tmp_path / "plots" / "training-progress.png"
    _, episodes, updates, options = captured_plots[-1]
    assert [item["return"] for item in episodes] == [-2.0, -8.0]
    assert [item["length"] for item in episodes] == [10, 20]
    assert updates == []
    assert options["checkpoint_only"]
    summary = json.loads((tmp_path / "plots" / "training-summary.json").read_text())
    assert summary["recorded_update_history_available"] is False
    assert summary["partial_episode_status_available"] is False


def test_checkpoint_without_episode_history_fails_explicitly(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "empty.pt"
    torch.save({"extra": {}}, checkpoint)
    with pytest.raises(TypeError, match="no extra.training_result"):
        plot_checkpoint_progress(checkpoint, tmp_path / "plots")


def test_legacy_checkpoint_renders_two_data_panels_with_history_note(tmp_path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    captured = []
    original_save = Figure.savefig

    def save(figure, *args, **kwargs):
        captured.append(
            {
                "axis_count": len(figure.axes),
                "axis_titles": [axis.get_title() for axis in figure.axes],
                "note": figure._supxlabel.get_text(),
            }
        )
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    progress._plot_progress(
        tmp_path / "legacy.png",
        [{"return": -2.0, "length": 10}, {"return": -8.0, "length": 20}],
        [],
        checkpoint_only=True,
    )
    assert captured[0]["axis_count"] == 2
    assert captured[0]["axis_titles"] == [
        "Episode reward, normalized for episode length",
        "Collected episode lengths",
    ]
    assert "history was not recorded" in captured[0]["note"]
    assert (tmp_path / "legacy.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(
    "result",
    [
        {"episode_returns": [-1.0], "episode_lengths": []},
        {"episode_returns": [-1.0], "episode_lengths": [0]},
        {"episode_returns": [float("nan")], "episode_lengths": [10]},
    ],
)
def test_bad_episode_history_is_rejected(result) -> None:
    with pytest.raises(ValueError):
        progress._episode_arrays(result)


def test_live_snapshot_is_initialized_before_the_first_training_step(tmp_path) -> None:
    clock = Clock()
    logger = TrainingProgressLogger(
        tmp_path,
        {"training_config": {"total_steps": 100, "random_steps": 20}},
        clock=clock,
        wall_clock=clock,
    )
    assert live_state(logger) == {
        "schema_version": 1,
        "status": "training",
        "updated_at": clock.value,
        "step": 0,
        "total_steps": 100,
        "episode": 1,
        "algorithm": "sac",
        "phase": "random exploration",
        "episode_rmse_deg": None,
        "tracking": [],
        "episodes": [],
    }
    clock.value += 0.1
    logger.on_step(1, observation(0.01, 2.0, 0.5))
    state = live_state(logger)
    assert state["step"] == 1
    assert state["updated_at"] == clock.value
    assert state["episode_rmse_deg"] == pytest.approx(1.5)
    assert state["tracking"] == [{"time_s": 0.01, "target_deg": 2.0, "actual_deg": 0.5}]
    assert len(logger.events_path.read_text().splitlines()) == 1


def test_live_writes_are_throttled_but_rmse_uses_unsampled_control_steps(tmp_path) -> None:
    clock = Clock()
    logger = TrainingProgressLogger(
        tmp_path,
        {"training_config": {"random_steps": 2}},
        clock=clock,
        wall_clock=clock,
    )
    logger.on_step(1, observation(0.01, 1.0))
    first_snapshot = logger.live_path.read_bytes()
    clock.value += 0.5
    logger.on_step(2, observation(0.02, 3.0))
    assert logger.live_path.read_bytes() == first_snapshot
    clock.value += 0.6
    logger.on_step(3, observation(0.12, 5.0))
    state = live_state(logger)
    assert state["step"] == 3
    assert state["phase"] == "policy exploration"
    assert state["episode_rmse_deg"] == pytest.approx(math.sqrt(35 / 3))
    assert [point["time_s"] for point in state["tracking"]] == [0.01, 0.12]
    assert len(logger.events_path.read_text().splitlines()) == 1


def test_live_tracking_keeps_only_recent_thirty_seconds(tmp_path) -> None:
    clock = Clock()
    logger = TrainingProgressLogger(tmp_path, {}, clock=clock, wall_clock=clock)
    for step in range(1, 3501):
        logger.on_step(step, observation(step / 100, 1.0))
    clock.value += 1.1
    logger.on_step(3501, observation(35.01, 1.0))
    state = live_state(logger)
    assert 250 <= len(state["tracking"]) <= 301
    assert all(point["time_s"] >= 5.01 for point in state["tracking"])
    assert state["episode_rmse_deg"] == pytest.approx(1.0)


def test_time_reset_discards_previous_episode_errors_and_tracking(tmp_path) -> None:
    clock = Clock()
    logger = TrainingProgressLogger(tmp_path, {}, clock=clock, wall_clock=clock)
    logger.on_step(1, observation(0.8, 10.0))
    logger.on_step(2, observation(1.0, 10.0))
    clock.value += 1.1
    logger.on_step(3, observation(0.01, 2.0))
    state = live_state(logger)
    assert state["episode"] == 2
    assert state["episode_rmse_deg"] == pytest.approx(2.0)
    assert [point["time_s"] for point in state["tracking"]] == [0.01]


def test_episode_callback_defers_tracking_reset_until_next_step(tmp_path, captured_plots) -> None:
    clock = Clock()
    logger = TrainingProgressLogger(tmp_path, {}, clock=clock, wall_clock=clock)
    logger.on_step(1, observation(0.01, 10.0))
    logger("episode", {"step": 1, "return": -1.0, "length": 1})
    # A non-resetting generic environment still starts a new episode on callback.
    clock.value += 1.1
    logger.on_step(2, observation(0.02, 2.0))
    state = live_state(logger)
    assert state["episode"] == 2
    assert state["episode_rmse_deg"] == pytest.approx(2.0)
    assert [point["time_s"] for point in state["tracking"]] == [0.02]
    assert state["episodes"] == [{"step": 1, "return": -1.0, "length": 1, "partial": False}]


@pytest.mark.parametrize(
    "invalid_observation",
    [
        np.array([1.0, 2.0]),
        None,
        observation(float("nan"), 1.0),
        observation(0.1, float("inf")),
        observation(0.1, 1.0, float("nan")),
    ],
)
def test_generic_and_nonfinite_observations_do_not_invent_tracking(
    tmp_path, invalid_observation
) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    logger.on_step(1, invalid_observation)
    state = live_state(logger)
    assert state["step"] == 1
    assert state["episode_rmse_deg"] is None
    assert state["tracking"] == []


def test_live_snapshot_replacement_is_atomic_and_cleans_temporary_files(
    tmp_path, monkeypatch
) -> None:
    replacements = []
    original_replace = progress.os.replace

    def replace(source, target):
        replacements.append(json.loads(source.read_text()))
        assert source.parent == target.parent == tmp_path
        if target.exists():
            assert live_state(logger)["step"] == 0
        original_replace(source, target)

    logger = TrainingProgressLogger(tmp_path, {})
    monkeypatch.setattr(progress.os, "replace", replace)
    logger.on_step(1, observation(0.1, 4.0))
    assert replacements[0]["step"] == 1
    assert live_state(logger)["step"] == 1
    assert list(tmp_path.glob(".live-*.json.tmp")) == []


def test_failed_atomic_write_preserves_previous_complete_snapshot(tmp_path, monkeypatch) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    previous = logger.live_path.read_bytes()

    def fail_replace(source, target):
        raise OSError("simulated write failure")

    monkeypatch.setattr(progress.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated write failure"):
        logger.on_step(1, observation(0.1, 1.0))
    assert logger.live_path.read_bytes() == previous
    assert list(tmp_path.glob(".live-*.json.tmp")) == []


def test_finish_publishes_partial_episode_and_finished_state_without_waiting(
    tmp_path, captured_plots
) -> None:
    clock = Clock()
    logger = TrainingProgressLogger(
        tmp_path,
        {"training_config": {"total_steps": 3}},
        clock=clock,
        wall_clock=clock,
    )
    logger.on_step(1, observation(0.01, 1.0))
    logger.on_step(2, observation(0.02, 3.0))
    logger("episode", {"step": 2, "return": -2.0, "length": 2})
    logger.on_step(3, observation(0.01, 2.0))
    logger.finish(Result(3, 0, [-2.0, -1.0], [2, 1]))
    state = live_state(logger)
    assert state["status"] == "finished"
    assert state["step"] == 3
    assert state["episode"] == 2
    assert state["episode_rmse_deg"] == pytest.approx(2.0)
    assert [episode["partial"] for episode in state["episodes"]] == [False, True]
    with pytest.raises(RuntimeError, match="after finish"):
        logger.on_step(4, observation(0.02, 2.0))


def test_finish_at_full_episode_boundary_keeps_completed_episode_number(
    tmp_path, captured_plots
) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    logger.on_step(1, observation(0.01, 2.0))
    logger("episode", {"step": 1, "return": -1.0, "length": 1})
    logger.finish(Result(1, 0, [-1.0], [1]))
    state = live_state(logger)
    assert state["episode"] == 1
    assert state["episode_rmse_deg"] == pytest.approx(2.0)


def test_finish_keeps_the_last_observation_even_between_plot_samples(
    tmp_path, captured_plots
) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    logger.on_step(1, observation(0.01, 1.0))
    logger.on_step(2, observation(0.02, 3.0))
    logger.finish(Result(2, 0, [-1.0], [2]))
    state = live_state(logger)
    assert [point["time_s"] for point in state["tracking"]] == [0.01, 0.02]
    assert state["episode_rmse_deg"] == pytest.approx(math.sqrt(5.0))


def test_finite_large_angle_errors_do_not_overflow_live_rmse(tmp_path, captured_plots) -> None:
    logger = TrainingProgressLogger(tmp_path, {})
    for step in range(1, 5):
        logger.on_step(step, observation(step / 100, 1e308))
    logger.finish(Result(4, 0, [-1.0], [4]))
    assert live_state(logger)["episode_rmse_deg"] == pytest.approx(1e308)


def test_ppo_live_snapshot_identifies_policy_exploration_from_the_first_step(tmp_path) -> None:
    logger = TrainingProgressLogger(
        tmp_path,
        {"algorithm": "ppo", "training_config": {"total_steps": 32, "random_steps": 0}},
    )
    initial = live_state(logger)
    assert initial["algorithm"] == "ppo"
    assert initial["phase"] == "policy exploration"
    logger.on_step(1, observation(0.01, 2.0, 0.5))
    assert live_state(logger)["algorithm"] == "ppo"
    assert live_state(logger)["phase"] == "policy exploration"


@pytest.mark.parametrize("metadata", [{"algorithm": "ppo"}, {}])
def test_ppo_plot_uses_recorded_policy_value_and_entropy_losses(
    tmp_path, monkeypatch, metadata
) -> None:
    from matplotlib.figure import Figure

    captured = []
    original_save = Figure.savefig

    def save(figure, *args, **kwargs):
        captured.append(
            {
                "titles": [axis.get_title() for axis in figure.axes],
                "loss_labels": [line.get_label() for line in figure.axes[2].lines],
                "loss_values": [list(line.get_ydata()) for line in figure.axes[2].lines],
                "entropy_values": list(figure.axes[3].lines[0].get_ydata()),
                "entropy_ylabel": figure.axes[3].get_ylabel(),
            }
        )
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    logger = TrainingProgressLogger(tmp_path, metadata)
    for step, policy_loss, value_loss, entropy_loss in (
        (8, -0.2, 0.7, -2.0),
        (16, -0.1, 0.4, -1.9),
    ):
        logger(
            "update",
            {
                "step": step,
                "metrics": {
                    "policy_gradient_loss": policy_loss,
                    "value_loss": value_loss,
                    "entropy_loss": entropy_loss,
                    "alpha": 0.2,
                },
            },
        )
    logger.finish(Result(16, 2, [-2.0], [16]))
    plot = captured[-1]
    assert plot["titles"][2:] == [
        "PPO update losses (not tracking error)",
        "PPO entropy loss",
    ]
    assert plot["loss_labels"] == ["Policy", "Value"]
    assert plot["loss_values"] == [[-0.2, -0.1], [0.7, 0.4]]
    assert plot["entropy_values"] == [-2.0, -1.9]
    assert plot["entropy_ylabel"] == "Entropy loss (dimensionless)"


def test_ppo_metadata_labels_a_plot_before_any_update(tmp_path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    captured = []
    original_save = Figure.savefig

    def save(figure, *args, **kwargs):
        captured.append([axis.get_title() for axis in figure.axes])
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    logger = TrainingProgressLogger(tmp_path, {"algorithm": "ppo"})
    logger.finish(Result())
    assert captured[-1][2:] == [
        "PPO update losses (not tracking error)",
        "PPO entropy loss",
    ]


def test_sac_plot_retains_its_original_actor_critic_and_alpha_labels(tmp_path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    captured = []
    original_save = Figure.savefig

    def save(figure, *args, **kwargs):
        captured.append(
            {
                "titles": [axis.get_title() for axis in figure.axes],
                "labels": [line.get_label() for line in figure.axes[2].lines],
                "alpha": list(figure.axes[3].lines[0].get_ydata()),
            }
        )
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    logger = TrainingProgressLogger(tmp_path, {})
    logger(
        "update",
        {
            "step": 8,
            "metrics": {
                "actor_loss": -0.1,
                "critic1_loss": 0.3,
                "critic2_loss": 0.2,
                "alpha": 0.15,
            },
        },
    )
    logger.finish(Result(8, 1, [-1.0], [8]))
    assert captured[-1]["titles"][2:] == [
        "SAC update losses (not tracking error)",
        "SAC entropy coefficient",
    ]
    assert captured[-1]["labels"] == ["Actor", "Critic 1", "Critic 2"]
    assert captured[-1]["alpha"] == [0.15]


def test_ppo_checkpoint_plot_uses_ppo_metadata_on_cpu_not_torch_load(
    tmp_path, captured_plots, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "ppo.zip"
    with ZipFile(checkpoint, "w") as archive:
        archive.writestr("data", "placeholder metadata for routing test")
        archive.writestr("policy.pth", b"placeholder tensor data")
        archive.writestr("_stable_baselines3_version", "placeholder version")
    result = Result(30, 2, [-2.0, -8.0], [10, 20], {"value_loss": 0.5})
    loader = Mock(
        return_value=(
            object(),
            {"algorithm": "ppo", "training_result": progress._result_dict(result)},
        )
    )
    monkeypatch.setitem(
        sys.modules, "course_project.rl.ppo", SimpleNamespace(load_ppo_checkpoint=loader)
    )
    monkeypatch.setattr(torch, "load", Mock(side_effect=AssertionError("unexpected torch.load")))
    path = plot_checkpoint_progress(checkpoint, tmp_path / "plots")
    loader.assert_called_once_with(checkpoint, device="cpu")
    assert path == tmp_path / "plots" / "training-progress.png"
    _, episodes, updates, options = captured_plots[-1]
    assert [item["return"] for item in episodes] == [-2.0, -8.0]
    assert [item["length"] for item in episodes] == [10, 20]
    assert updates == []
    assert options == {"checkpoint_only": True, "algorithm": "ppo"}
    summary = json.loads((tmp_path / "plots" / "training-summary.json").read_text())
    assert summary["source_checkpoint"] == str(checkpoint)
    assert summary["algorithm"] == "ppo"
    assert summary["training_result"]["final_metrics"] == {"value_loss": 0.5}
    assert summary["recorded_update_history_available"] is False


def test_real_ppo_checkpoint_episode_history_can_be_plotted(tmp_path, captured_plots) -> None:
    torch = pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from course_project.rl.ppo import save_ppo_checkpoint

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model = None
    try:
        model = sb3.PPO(
            "MlpPolicy",
            "Pendulum-v1",
            n_steps=8,
            batch_size=4,
            policy_kwargs={"net_arch": [8]},
            device="cpu",
            seed=0,
        )
        result = Result(20, 2, [-2.0, -4.0], [10, 10], {"entropy_loss": -1.5})
        checkpoint = save_ppo_checkpoint(
            model,
            tmp_path / "real-ppo.zip",
            {"algorithm": "ppo", "training_result": progress._result_dict(result)},
        )
        path = plot_checkpoint_progress(checkpoint, tmp_path / "plots")
        assert path == tmp_path / "plots" / "training-progress.png"
        _, episodes, updates, options = captured_plots[-1]
        assert [item["return"] for item in episodes] == [-2.0, -4.0]
        assert updates == []
        assert options == {"checkpoint_only": True, "algorithm": "ppo"}
    finally:
        if model is not None and model.get_env() is not None:
            model.get_env().close()
        torch.set_num_threads(previous_threads)


def test_ppo_checkpoint_history_note_does_not_invent_alpha(tmp_path, monkeypatch) -> None:
    from matplotlib.figure import Figure

    captured = []
    original_save = Figure.savefig

    def save(figure, *args, **kwargs):
        captured.append((len(figure.axes), figure._supxlabel.get_text()))
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", save)
    progress._plot_progress(
        tmp_path / "ppo-history.png",
        [{"return": -2.0, "length": 10}],
        [],
        checkpoint_only=True,
        algorithm="ppo",
    )
    assert captured[-1][0] == 2
    assert "Per-update loss history was not recorded" in captured[-1][1]
    assert "alpha" not in captured[-1][1].lower()


def test_dashboard_action_label_uses_algorithm_metadata() -> None:
    html = Path(progress.__file__).with_name("dashboard.html").read_text()
    assert 'current.algorithm === "ppo" ? "PPO" : "SAC"' in html
    assert '"policy exploration": algorithm + " + exploration"' in html
