"""Recorded training progress, distinct from held-out controller accuracy.

The callback records observations from the existing training loop. It does not
change learning, replay, the simulated plant, or evaluation. Matplotlib and
PyTorch are imported only by the functions that need them.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _dump_json(value: Any) -> str:
    return json.dumps(value, default=_json_default, allow_nan=False, sort_keys=True)


def _result_dict(result: Any) -> dict[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    if is_dataclass(result) and not isinstance(result, type):
        return asdict(result)
    return {
        key: getattr(result, key)
        for key in (
            "total_steps",
            "updates",
            "episode_returns",
            "episode_lengths",
            "final_metrics",
        )
    }


def _episode_arrays(result: Mapping[str, Any]) -> tuple[list[float], list[int]]:
    returns = [float(value) for value in result.get("episode_returns", [])]
    lengths = [int(value) for value in result.get("episode_lengths", [])]
    if len(returns) != len(lengths):
        raise ValueError("episode returns and lengths must have the same length")
    if any(length <= 0 for length in lengths):
        raise ValueError("episode lengths must be positive")
    if not np.all(np.isfinite(returns)):
        raise ValueError("episode returns must be finite")
    return returns, lengths


def _plot_progress(
    path: Path,
    episodes: list[dict[str, Any]],
    updates: list[dict[str, Any]],
    *,
    checkpoint_only: bool = False,
    algorithm: str = "sac",
) -> None:
    # Use an explicit Agg canvas without changing another application's backend.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ppo_keys = {"policy_gradient_loss", "value_loss", "entropy_loss", "approx_kl"}
    is_ppo = algorithm == "ppo" or any(
        ppo_keys.intersection(record["metrics"]) for record in updates
    )
    figure = Figure(figsize=(12, 4.8 if checkpoint_only else 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    if checkpoint_only:
        reward_axis, length_axis = figure.subplots(1, 2)
    else:
        axes = figure.subplots(2, 2)
        reward_axis, length_axis, loss_axis, alpha_axis = axes.flat
    figure.suptitle(
        "Training progress — training reward is not held-out tracking accuracy",
        fontsize=13,
    )
    reward_axis.set_title("Episode reward, normalized for episode length")
    reward_axis.set_ylabel("Training reward / control step")
    length_axis.set_title("Collected episode lengths")
    length_axis.set_ylabel("Episode length (control steps)")
    for axis in (reward_axis, length_axis):
        axis.set_xlabel("Cumulative collected environment steps")
        axis.grid(alpha=0.25)
    if episodes:
        steps = np.cumsum([episode["length"] for episode in episodes])
        normalized = [episode["return"] / episode["length"] for episode in episodes]
        reward_axis.plot(steps, normalized, "o-", color="#2464a5", label="Recorded episodes")
        length_axis.plot(
            steps,
            [episode["length"] for episode in episodes],
            "o-",
            color="#7950a2",
        )
        partial = [index for index, episode in enumerate(episodes) if episode.get("partial")]
        if partial:
            reward_axis.scatter(
                steps[partial],
                np.asarray(normalized)[partial],
                marker="s",
                s=65,
                color="#d87924",
                label="Training-budget boundary (partial episode)",
                zorder=3,
            )
        reward_axis.legend(fontsize=8)
    else:
        for axis in (reward_axis, length_axis):
            axis.text(
                0.5, 0.5, "No completed episode recorded yet", ha="center", transform=axis.transAxes
            )

    if checkpoint_only:
        figure.supxlabel(
            (
                "Per-update loss history was not recorded in this checkpoint."
                if is_ppo
                else "Per-update loss and alpha history was not recorded in this checkpoint."
            ),
            fontsize=9,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
        figure.clear()
        return

    loss_axis.set_title(f"{'PPO' if is_ppo else 'SAC'} update losses (not tracking error)")
    loss_axis.set_ylabel("Training loss (dimensionless)")
    alpha_axis.set_title("PPO entropy loss" if is_ppo else "SAC entropy coefficient")
    alpha_axis.set_ylabel("Entropy loss (dimensionless)" if is_ppo else "Alpha (dimensionless)")
    for axis in (loss_axis, alpha_axis):
        axis.set_xlabel("Environment step at learning update")
        axis.grid(alpha=0.25)
    loss_keys = (
        (("policy_gradient_loss", "Policy"), ("value_loss", "Value"))
        if is_ppo
        else (
            ("actor_loss", "Actor"),
            ("critic1_loss", "Critic 1"),
            ("critic2_loss", "Critic 2"),
        )
    )
    for key, label in loss_keys:
        values = [(record["step"], record["metrics"].get(key)) for record in updates]
        values = [
            (step, float(value))
            for step, value in values
            if value is not None and np.isfinite(value)
        ]
        if values:
            loss_axis.plot(*zip(*values, strict=True), marker=".", label=label)
    entropy_key = "entropy_loss" if is_ppo else "alpha"
    alpha_values = [
        (record["step"], float(record["metrics"][entropy_key]))
        for record in updates
        if record["metrics"].get(entropy_key) is not None
        and np.isfinite(record["metrics"][entropy_key])
    ]
    if alpha_values:
        alpha_axis.plot(*zip(*alpha_values, strict=True), marker=".", color="#248652")
    if loss_axis.lines:
        loss_axis.legend(fontsize=8)
    missing_message = "No learning-update metrics recorded yet"
    for axis in (loss_axis, alpha_axis):
        if not axis.lines:
            axis.text(0.5, 0.5, missing_message, ha="center", transform=axis.transAxes)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    figure.clear()


class TrainingProgressLogger:
    """Flush actual callback events and refresh a plot after every episode.

    ``finish(result)`` adds a final partial episode that the training loop records
    in ``TrainingResult`` but does not emit as an episode callback. Repeated
    finish calls do not duplicate it. Use a fresh output directory per run.
    """

    def __init__(
        self,
        output_dir: str | Path,
        metadata: Mapping[str, Any],
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "events.jsonl"
        self.plot_path = self.output_dir / "training-progress.png"
        self.summary_path = self.output_dir / "training-summary.json"
        self.live_path = self.output_dir / "live.json"
        if self.events_path.exists() and self.events_path.stat().st_size:
            raise FileExistsError(
                f"Progress already exists at {self.events_path}; choose a fresh output directory"
            )
        self.metadata = dict(metadata)
        self.algorithm = str(self.metadata.get("algorithm", "sac")).lower()
        self.episodes: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self._finished = False
        self._clock = clock
        self._wall_clock = wall_clock
        self._last_publish_clock: float | None = None
        self._step = 0
        self._episode_number = 1
        self._next_episode_pending = False
        self._tracking: deque[dict[str, float]] = deque(maxlen=600)
        self._last_tracking_point: dict[str, float] | None = None
        self._last_observation_time: float | None = None
        self._last_sample_time: float | None = None
        self._error_rms_deg = 0.0
        self._error_count = 0
        config = self.metadata.get("training_config")
        config = config if isinstance(config, Mapping) else {}
        self._total_steps = config.get("total_steps")
        self._random_steps = int(config.get("random_steps", 0))
        self._append("metadata", self.metadata)
        self._publish_live(force=True)

    def _publish_live(self, *, force: bool = False) -> None:
        """Replace the snapshot atomically; readers never see half-written JSON."""
        now = self._clock()
        if (
            not force
            and self._last_publish_clock is not None
            and now - self._last_publish_clock < 1.0
        ):
            return
        rmse = self._error_rms_deg if self._error_count else None
        state = {
            "schema_version": 1,
            "status": "finished" if self._finished else "training",
            "updated_at": self._wall_clock(),
            "step": self._step,
            "total_steps": self._total_steps,
            "episode": self._episode_number,
            "algorithm": self.algorithm,
            "phase": (
                "random exploration"
                if self._random_steps > 0 and self._step <= self._random_steps
                else "policy exploration"
            ),
            "episode_rmse_deg": rmse,
            "tracking": list(self._tracking),
            "episodes": self.episodes,
        }
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.output_dir,
                prefix=".live-",
                suffix=".json.tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(_dump_json(state) + "\n")
            os.replace(temporary_path, self.live_path)
            self._last_publish_clock = now
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def on_step(self, step: int, observation: Any) -> None:
        """Observe raw simulator state without changing the environment or learner.

        The live trace samples about 10 Hz and keeps the latest 30 simulated
        seconds. RMSE uses every valid control step, not just plotted samples.
        Generic environments without angle-tracking observations still report
        step progress, but do not fabricate an angle trace.
        """
        if self._finished:
            raise RuntimeError("Cannot append training steps after finish")
        first_step = self._step == 0 and int(step) > 0
        self._step = int(step)
        try:
            time_s = float(observation.time)
            actual_deg = math.degrees(float(observation.bend_angle))
            reference = getattr(observation, "reference", None)
            target = getattr(reference, "position", None)
            if target is None:
                target = getattr(reference, "target", getattr(observation, "target", None))
            target_deg = math.degrees(float(target))
            error_deg = target_deg - actual_deg
        except (AttributeError, TypeError, ValueError, OverflowError):
            self._publish_live(force=first_step)
            return
        if not all(math.isfinite(value) for value in (time_s, target_deg, actual_deg, error_deg)):
            self._publish_live(force=first_step)
            return
        if self._next_episode_pending or (
            self._last_observation_time is not None and time_s < self._last_observation_time
        ):
            self._tracking.clear()
            self._last_sample_time = None
            self._last_tracking_point = None
            self._error_rms_deg = 0.0
            self._error_count = 0
            self._episode_number = max(self._episode_number + 1, len(self.episodes) + 1)
            self._next_episode_pending = False
        self._last_observation_time = time_s
        self._error_count += 1
        # Weighted hypot computes the RMS without overflowing error squares.
        self._error_rms_deg = math.hypot(
            self._error_rms_deg * math.sqrt((self._error_count - 1) / self._error_count),
            error_deg / math.sqrt(self._error_count),
        )
        self._last_tracking_point = {
            "time_s": time_s,
            "target_deg": target_deg,
            "actual_deg": actual_deg,
        }
        if self._last_sample_time is None or time_s - self._last_sample_time >= 0.1 - 1e-9:
            self._tracking.append(self._last_tracking_point)
            self._last_sample_time = time_s
        while self._tracking and self._tracking[0]["time_s"] < time_s - 30.0:
            self._tracking.popleft()
        self._publish_live(force=first_step)

    def _append(self, event: str, payload: Mapping[str, Any]) -> None:
        line = _dump_json({"event": event, "payload": dict(payload)})
        # Closing each append flushes the record, preserving it after interruption.
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def __call__(self, event: str, payload: Mapping[str, Any]) -> None:
        if self._finished:
            raise RuntimeError("Cannot append training events after finish")
        payload = dict(payload)
        self._append(event, payload)
        if event == "update":
            self.updates.append(
                {"step": int(payload["step"]), "metrics": dict(payload.get("metrics") or {})}
            )
        elif event == "episode":
            episode = {
                "step": int(payload["step"]),
                "return": float(payload["return"]),
                "length": int(payload["length"]),
                "partial": False,
            }
            _episode_arrays(
                {"episode_returns": [episode["return"]], "episode_lengths": [episode["length"]]}
            )
            self.episodes.append(episode)
            self._step = episode["step"]
            self._episode_number = max(self._episode_number, len(self.episodes))
            self._next_episode_pending = True
            _plot_progress(self.plot_path, self.episodes, self.updates, algorithm=self.algorithm)
        self._publish_live()

    def finish(self, result: Any) -> Path:
        """Save the training result and render its complete, recorded history."""
        result_dict = _result_dict(result)
        returns, lengths = _episode_arrays(result_dict)
        if len(self.episodes) > len(returns):
            raise ValueError(
                "More episode callbacks were recorded than the training result contains"
            )
        for episode, value, length in zip(self.episodes, returns, lengths, strict=False):
            if episode["length"] != length or not np.isclose(episode["return"], value):
                raise ValueError("Episode callbacks do not match the training result")
        for index in range(len(self.episodes), len(returns)):
            episode = {
                "step": int(sum(lengths[: index + 1])),
                "return": returns[index],
                "length": lengths[index],
                "partial": True,
            }
            self.episodes.append(episode)
            self._append("episode", {**episode, "source": "training_result_budget_boundary"})
        summary = {
            "metadata": self.metadata,
            "training_result": result_dict,
            "episodes": self.episodes,
            "recorded_update_count": len(self.updates),
            "interpretation": "Training reward is not held-out tracking accuracy.",
        }
        if not self._finished:
            self._append("finish", {"total_steps": result_dict.get("total_steps", 0)})
        self.summary_path.write_text(_dump_json(summary) + "\n", encoding="utf-8")
        _plot_progress(self.plot_path, self.episodes, self.updates, algorithm=self.algorithm)
        self._step = int(result_dict.get("total_steps", self._step))
        if self.episodes:
            self._episode_number = len(self.episodes)
        if self._last_tracking_point is not None and (
            not self._tracking or self._tracking[-1] != self._last_tracking_point
        ):
            self._tracking.append(self._last_tracking_point)
        self._finished = True
        self._publish_live(force=True)
        return self.plot_path


def plot_checkpoint_progress(checkpoint_path: str | Path, output_dir: str | Path) -> Path:
    """Plot episode history from a trusted local checkpoint, not invented losses.

    Checkpoints can contain Python serialization: only load files you trust.
    Saved checkpoints contain final update metrics but no metric time series;
    their two-panel plot explicitly notes that limitation.
    """
    from zipfile import ZipFile, is_zipfile

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    is_ppo = False
    if is_zipfile(checkpoint_path):
        with ZipFile(checkpoint_path) as archive:
            is_ppo = {"data", "policy.pth", "_stable_baselines3_version"}.issubset(
                archive.namelist()
            )
    if is_ppo:
        from .rl.ppo import load_ppo_checkpoint

        _, metadata = load_ppo_checkpoint(checkpoint_path, device="cpu")
        result = metadata.get("training_result")
    else:
        import torch

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        result = checkpoint.get("extra", {}).get("training_result")
    if not isinstance(result, Mapping):
        history_name = "training_result" if is_ppo else "extra.training_result"
        raise TypeError(f"Checkpoint has no {history_name} episode history")
    returns, lengths = _episode_arrays(result)
    episodes = [
        {"return": value, "length": length, "partial": False}
        for value, length in zip(returns, lengths, strict=True)
    ]
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "training-progress.png"
    algorithm = "ppo" if is_ppo else "sac"
    _plot_progress(path, episodes, [], checkpoint_only=True, algorithm=algorithm)
    summary = {
        "source_checkpoint": str(checkpoint_path),
        "algorithm": algorithm,
        "training_result": dict(result),
        "recorded_update_history_available": False,
        "partial_episode_status_available": False,
        "interpretation": "Training reward is not held-out tracking accuracy.",
    }
    (output_dir / "training-summary.json").write_text(_dump_json(summary) + "\n", encoding="utf-8")
    return path


__all__ = ["TrainingProgressLogger", "plot_checkpoint_progress"]
