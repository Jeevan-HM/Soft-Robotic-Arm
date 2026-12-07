from types import SimpleNamespace

import numpy as np
import pytest

from course_project.evaluation import RolloutResult, RolloutSample, compute_rollout_metrics
from course_project.visualization import RolloutVideoRecorder, save_rollout_plot


def _sample(time=0.01, channels=3, *, reference=0.1):
    action = np.linspace(1.0, 5.0, channels)
    return RolloutSample(
        time=time,
        bend_angle=0.02,
        reference_angle=reference,
        out_of_plane_angle=-0.001,
        desired_action=action.copy(),
        applied_action=action.copy(),
        projection_activity=0.0,
        faulted=False,
        fault_count=0,
        reward=-0.01,
    )


def _result(channels=3, *, reference=0.1):
    samples = tuple(_sample(index / 100, channels, reference=reference) for index in range(1, 11))
    return RolloutResult(
        samples=samples,
        metrics=compute_rollout_metrics(samples),
        total_reward=-0.1,
        terminated=False,
        truncated=True,
        final_observation=None,
    )


@pytest.mark.parametrize(
    ("channels", "expected_labels", "pressure_rows"),
    [
        (3, ["S2", "S3", "S4"], 1),
        (4, ["S1", "S2", "S3", "S4"], 1),
        (20, [f"S{segment} P{pouch}" for segment in range(1, 5) for pouch in range(1, 6)], 4),
    ],
)
def test_plot_retains_correctly_labeled_pressure_channels(
    tmp_path, monkeypatch, channels, expected_labels, pressure_rows
):
    from matplotlib.figure import Figure

    captured = {}
    original = Figure.savefig

    def inspect_and_save(figure, path, **kwargs):
        pressure_axes = figure.axes[2:-1]
        captured["labels"] = [line.get_label() for axis in pressure_axes for line in axis.lines]
        captured["rows"] = len(pressure_axes)
        captured["reference"] = figure.axes[0].lines[0].get_ydata().copy()
        captured["rmse"] = figure.axes[0].lines[1].get_label()
        return original(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect_and_save)
    path = save_rollout_plot(_result(channels), tmp_path / "nested" / "tracking.png")
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert captured["labels"] == expected_labels
    assert captured["rows"] == pressure_rows
    assert captured["reference"] == pytest.approx(np.full(10, np.rad2deg(0.1)))
    assert "RMSE" in captured["rmse"]


def test_plot_accepts_matched_pid_and_rejects_unmatched_references(tmp_path):
    path = save_rollout_plot(_result(), tmp_path / "comparison.png", comparison=_result())
    assert path.is_file()
    with pytest.raises(ValueError, match="matching times and references"):
        save_rollout_plot(_result(), tmp_path / "bad.png", comparison=_result(reference=0.2))
    with pytest.raises(ValueError, match="same pressure channel layout"):
        save_rollout_plot(_result(), tmp_path / "bad.png", comparison=_result(4))


class _Writer:
    def __init__(self):
        self.frames = []
        self.close_count = 0

    def append_data(self, frame):
        self.frames.append(frame.copy())

    def close(self):
        self.close_count += 1


@pytest.fixture
def video_writer(monkeypatch):
    import imageio.v2 as imageio

    writer = _Writer()
    options = {}

    def get_writer(path, **kwargs):
        options.update(kwargs)
        options["path"] = path
        return writer

    monkeypatch.setattr(imageio, "get_writer", get_writer)
    return writer, options


def _environment():
    captured = []
    pixels = np.full((480, 640, 3), 123, dtype=np.uint8)
    env = SimpleNamespace(sample_time=0.0)

    def render_frame(**kwargs):
        assert kwargs == {"width": 640, "height": 480}
        captured.append(env.sample_time)
        return pixels

    env.plant = SimpleNamespace(render_frame=render_frame)
    return env, captured, pixels


@pytest.mark.parametrize(("control_hz", "fps"), [(100, 10), (100, 12), (30, 7), (100, 100)])
def test_video_cadence_uses_absolute_simulation_time(tmp_path, video_writer, control_hz, fps):
    writer, options = video_writer
    env, captured, pixels = _environment()
    with RolloutVideoRecorder(tmp_path / "tracking.mp4", control_hz=control_hz, fps=fps) as recorder:
        for index in range(1, control_hz + 1):
            env.sample_time = index / control_hz
            recorder.on_sample(env, _sample(env.sample_time))
            # Repeated callbacks do not duplicate a physical frame.
            recorder.on_sample(env, _sample(env.sample_time))
        assert recorder.frame_count == fps
    assert len(writer.frames) == fps
    assert writer.close_count == 1
    assert options["codec"] == "libx264"
    assert options["fps"] == fps
    expected = 1.0 / control_hz + np.arange(fps) / fps
    delta = np.asarray(captured) - expected
    assert np.all(delta >= -1e-10)
    assert np.all(delta < 1.0 / control_hz + 1e-10)
    # The overlay changes only its top area, not the underlying simulated arm.
    assert np.array_equal(writer.frames[0][150:], pixels[150:])
    assert not np.array_equal(writer.frames[0][:70], pixels[:70])
    assert np.all(pixels == 123)


def test_video_skips_missing_deadlines_without_duplicate_frames(tmp_path, video_writer):
    writer, _ = video_writer
    env, captured, _ = _environment()
    with RolloutVideoRecorder(tmp_path / "tracking.mp4", control_hz=100, fps=10) as recorder:
        for time in (0.01, 0.36, 0.40, 0.41):
            env.sample_time = time
            recorder.on_sample(env, _sample(time))
    assert captured == [0.01, 0.36, 0.41]
    assert len(writer.frames) == 3


def test_video_closes_writer_after_render_failure(tmp_path, video_writer):
    writer, _ = video_writer

    def fail_render(**kwargs):
        raise RuntimeError("renderer failed")

    env = SimpleNamespace(plant=SimpleNamespace(render_frame=fail_render))
    with (
        pytest.raises(RuntimeError, match="renderer failed"),
        RolloutVideoRecorder(tmp_path / "tracking.mp4", control_hz=100) as recorder,
    ):
        recorder.on_sample(env, _sample())
    assert writer.close_count == 1


def test_video_closes_writer_after_rollout_failure(tmp_path, video_writer):
    writer, _ = video_writer
    with (
        pytest.raises(RuntimeError, match="controller failed"),
        RolloutVideoRecorder(tmp_path / "tracking.mp4", control_hz=100),
    ):
        raise RuntimeError("controller failed")
    assert writer.close_count == 1


def test_video_requires_context_and_monotonic_times(tmp_path, video_writer):
    env, _, _ = _environment()
    recorder = RolloutVideoRecorder(tmp_path / "tracking.mp4", control_hz=100)
    with pytest.raises(RuntimeError, match="with block"):
        recorder.on_sample(env, _sample())
    with recorder:
        recorder.on_sample(env, _sample(0.2))
        with pytest.raises(ValueError, match="cannot decrease"):
            recorder.on_sample(env, _sample(0.1))


@pytest.mark.parametrize(
    "settings",
    [
        {"fps": 101},
        {"fps": 0},
        {"fps": np.nan},
        {"control_hz": 0},
        {"width": 641},
        {"height": -2},
    ],
)
def test_video_rejects_invalid_settings(tmp_path, settings):
    kwargs = {"control_hz": 100, **settings}
    with pytest.raises(ValueError):
        RolloutVideoRecorder(tmp_path / "tracking.mp4", **kwargs)
