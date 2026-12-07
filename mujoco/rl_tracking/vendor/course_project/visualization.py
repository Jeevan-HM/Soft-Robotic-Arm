"""Plots and streamed videos of real controller rollouts.

Angles are displayed in degrees and pressure commands in psi.  Video frames
come directly from the simulated plant; the target is a scalar telemetry
label, not a second arm or a fabricated target pose.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    from course_project.env import AngleTrackingEnv
    from course_project.evaluation import RolloutResult, RolloutSample


def _rollout_arrays(result: RolloutResult) -> dict[str, np.ndarray]:
    if not result.samples:
        raise ValueError("a rollout must contain at least one sample")
    arrays = {
        "time": np.asarray([sample.time for sample in result.samples]),
        "reference": np.rad2deg([sample.reference_angle for sample in result.samples]),
        "bend": np.rad2deg([sample.bend_angle for sample in result.samples]),
        "error": np.rad2deg([sample.error for sample in result.samples]),
        "oop": np.rad2deg([sample.out_of_plane_angle for sample in result.samples]),
        "pressure": np.stack([sample.applied_action for sample in result.samples]),
    }
    if not all(np.all(np.isfinite(values)) for values in arrays.values()):
        raise ValueError("rollout plot data must be finite")
    if np.any(np.diff(arrays["time"]) <= 0.0):
        raise ValueError("rollout sample times must be strictly increasing")
    if arrays["pressure"].ndim != 2 or arrays["pressure"].shape[1] not in (3, 4, 20):
        raise ValueError("pressure commands must have 3, 4, or 20 channels")
    return arrays


def save_rollout_plot(
    result: RolloutResult,
    output_path: str | Path,
    *,
    title: str = "Controller evaluation",
    comparison: RolloutResult | None = None,
) -> Path:
    """Save aligned tracking, error, pressure and out-of-plane plots.

    ``comparison`` is a matched PID rollout on the same timestamps and scalar
    reference.  Twenty-pouch plots retain every channel, grouped by segment
    rather than averaging away differences between independently commanded
    pouches.  Pressure traces are applied commands, not measured pressures.
    """

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    data = _rollout_arrays(result)
    baseline = _rollout_arrays(comparison) if comparison is not None else None
    if baseline is not None:
        for key in ("time", "reference"):
            if data[key].shape != baseline[key].shape or not np.allclose(
                data[key], baseline[key], rtol=0.0, atol=1e-9
            ):
                raise ValueError("PID comparison must use matching times and references")
        if baseline["pressure"].shape != data["pressure"].shape:
            raise ValueError("PID comparison must use the same pressure channel layout")

    channel_count = data["pressure"].shape[1]
    pressure_rows = 4 if channel_count == 20 else 1
    figure = Figure(figsize=(12, 6 + 2 * pressure_rows), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3 + pressure_rows, 1, sharex=True, squeeze=False)[:, 0]
    figure.suptitle(title)
    axes[0].plot(data["time"], data["reference"], color="black", linestyle="--", label="Target")
    axes[0].plot(
        data["time"],
        data["bend"],
        label=f"Controller (RMSE {result.metrics.angle_rmse_deg:.3f}°)",
    )
    axes[1].plot(data["time"], data["error"], label="Controller")
    axes[1].axhline(0.0, color="black", linewidth=0.7)
    axes[-1].plot(data["time"], data["oop"], label="Controller")
    if baseline is not None:
        axes[0].plot(
            baseline["time"],
            baseline["bend"],
            label=f"PID (RMSE {comparison.metrics.angle_rmse_deg:.3f}°)",
            linestyle=":",
        )
        axes[1].plot(baseline["time"], baseline["error"], label="PID", linestyle=":")
        axes[-1].plot(baseline["time"], baseline["oop"], label="PID", linestyle=":")
    axes[0].set_ylabel("Bend (°)")
    axes[1].set_ylabel("Target − actual (°)")
    axes[-1].set_ylabel("Out of plane (°)")
    axes[-1].set_xlabel("Simulation time (s)")

    for row in range(pressure_rows):
        axis = axes[2 + row]
        indices = range(row * 5, row * 5 + 5) if channel_count == 20 else range(channel_count)
        for index in indices:
            if channel_count == 20:
                label = f"S{index // 5 + 1} P{index % 5 + 1}"
            else:
                label = f"S{index + (2 if channel_count == 3 else 1)}"
            line = axis.plot(data["time"], data["pressure"][:, index], label=label)[0]
            if baseline is not None:
                axis.plot(
                    baseline["time"],
                    baseline["pressure"][:, index],
                    color=line.get_color(),
                    alpha=0.6,
                    linestyle=":",
                    label=f"PID {label}",
                )
        axis.set_ylabel("Applied command (psi)")
        if channel_count == 20:
            axis.set_title(f"Segment {row + 1}: five independently commanded pouches", fontsize=10)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right", ncols=2 if baseline is not None else 1, fontsize=8)

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output, dpi=150)
    finally:
        figure.clear()
    return output


class RolloutVideoRecorder:
    """Stream annotated MuJoCo frames into an MP4 during a rollout.

    Use as a context manager and pass ``recorder.on_sample`` to ``rollout``.
    The first control observation starts the video clock.  Later frames use
    absolute deadlines separated by ``1 / fps`` seconds, rounded *up* to the
    next observed simulation tick.  This supports non-divisor frame rates
    without early sampling or accumulating timing drift.  At most one real
    frame is written per observation; missed deadlines are skipped, never
    padded with repeated frames.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        control_hz: float,
        fps: float = 10,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.path = Path(path)
        self.control_hz = float(control_hz)
        self.fps = float(fps)
        if not np.isfinite(self.control_hz) or self.control_hz <= 0.0:
            raise ValueError("control_hz must be positive and finite")
        if not np.isfinite(self.fps) or not 0.0 < self.fps <= self.control_hz:
            raise ValueError("fps must be positive, finite, and at most control_hz")
        for name, value in (("width", width), ("height", height)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value % 2:
                raise ValueError(f"{name} must be a positive even integer for H.264")
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("video output must have an .mp4 extension")
        self.width = width
        self.height = height
        self.frame_count = 0
        self._writer: Any = None
        self._origin: float | None = None
        self._next_deadline: float | None = None
        self._last_sample_time: float | None = None
        self._entered = False

    def __enter__(self) -> Self:
        import imageio.v2 as imageio

        if self._entered:
            raise RuntimeError("a video recorder cannot be entered more than once")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(self.path),
            format="FFMPEG",
            mode="I",
            fps=self.fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=None,
        )
        self._entered = True
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the encoder even after a rollout or rendering failure."""

        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.close()

    def on_sample(self, env: AngleTrackingEnv, sample: RolloutSample) -> None:
        if self._writer is None:
            raise RuntimeError("use the video recorder inside a with block")
        time = float(sample.time)
        if not np.isfinite(time):
            raise ValueError("video sample time must be finite")
        if self._last_sample_time is not None:
            if time < self._last_sample_time:
                raise ValueError("video sample times cannot decrease")
            if time == self._last_sample_time:
                return
        self._last_sample_time = time
        if self._origin is None:
            self._origin = time
            self._next_deadline = time
        tolerance = 1e-10 * max(1.0, abs(time))
        if time + tolerance < self._next_deadline:
            return
        try:
            frame = env.plant.render_frame(width=self.width, height=self.height)
            self._writer.append_data(self._annotate(frame, sample))
            self.frame_count += 1
            # Re-anchor to the original clock, not the latest rounded tick.
            next_index = int(np.floor((time - self._origin + tolerance) * self.fps)) + 1
            self._next_deadline = self._origin + next_index / self.fps
        except BaseException:
            self.close()
            raise

    def _annotate(self, frame: np.ndarray, sample: RolloutSample) -> np.ndarray:
        from matplotlib import get_data_path
        from PIL import Image, ImageDraw, ImageFont

        pixels = np.asarray(frame)
        if pixels.shape not in ((self.height, self.width, 3), (self.height, self.width, 4)):
            raise ValueError("rendered frame dimensions do not match the requested video size")
        if pixels.dtype != np.uint8:
            raise ValueError("rendered video frames must be uint8 RGB images")
        image = Image.fromarray(pixels[:, :, :3]).copy()
        draw = ImageDraw.Draw(image)
        font_size = max(10, min(18, self.width // 36))
        font = ImageFont.truetype(
            str(Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), font_size
        )
        line_height = font_size + 7
        draw.rectangle((0, 0, self.width, min(self.height, 3 * line_height + 9)), fill=(15, 23, 42))
        labels = (
            f"Actual simulated arm | time {sample.time:.2f} s",
            (
                f"Target bend {np.rad2deg(sample.reference_angle):+.2f}°   "
                f"Actual bend {np.rad2deg(sample.bend_angle):+.2f}°"
            ),
            (
                f"Error {np.rad2deg(sample.error):+.2f}°   "
                f"Out of plane {np.rad2deg(sample.out_of_plane_angle):+.2f}°"
            ),
        )
        for row, label in enumerate(labels):
            draw.text((8, 5 + row * line_height), label, font=font, fill="white")
        return np.asarray(image)


__all__ = ["RolloutVideoRecorder", "save_rollout_plot"]
