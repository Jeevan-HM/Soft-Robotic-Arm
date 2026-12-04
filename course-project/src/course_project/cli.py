"""Command-line entry points for simulation, training, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

from course_project.evaluation import rollout
from course_project.experiment import (
    RecurrentPolicyController,
    SimulationExperimentConfig,
    build_pid_controller,
    build_policy_encoder,
    build_tracking_environment,
)

_MODES = ("calibrated_three", "segments_four", "pouches_twenty")
_REFERENCES = ("sine", "multisine", "quintic", "complex")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=_json_default))


def _add_simulation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=_MODES, default="calibrated_three")
    parser.add_argument("--control-hz", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-time", type=float, default=3.0)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--reference", choices=_REFERENCES, default="multisine")
    parser.add_argument("--amplitude-deg", type=float, default=4.0)
    parser.add_argument("--frequency-hz", type=float, default=0.08)
    parser.add_argument("--fill-rate", type=float, default=6.0)
    parser.add_argument("--vent-rate", type=float, default=8.0)


def _simulation_config(arguments: argparse.Namespace) -> SimulationExperimentConfig:
    return SimulationExperimentConfig(
        action_mode=arguments.mode,
        control_hz=arguments.control_hz,
        seed=arguments.seed,
        settle_time_s=arguments.settle_time,
        episode_duration_s=arguments.duration,
        reference_kind=arguments.reference,
        amplitude_deg=arguments.amplitude_deg,
        frequency_hz=arguments.frequency_hz,
        fill_rate_psi_s=arguments.fill_rate,
        vent_rate_psi_s=arguments.vent_rate,
    )


def _add_visual_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plot", type=Path, help="save tracking, error and pressure plots")
    parser.add_argument("--video", type=Path, help="save an actual arm-evaluation MP4")
    parser.add_argument("--video-fps", type=float, default=10.0)


def _visual_rollout(env, controller, config, arguments):
    artifacts: dict[str, Any] = {}
    with ExitStack() as resources:
        recorder = None
        if arguments.video is not None:
            from course_project.visualization import RolloutVideoRecorder

            recorder = resources.enter_context(
                RolloutVideoRecorder(
                    arguments.video,
                    control_hz=config.control_hz,
                    fps=arguments.video_fps,
                )
            )
        result = rollout(
            env,
            controller,
            duration_s=config.episode_duration_s,
            on_sample=None if recorder is None else recorder.on_sample,
        )
        if recorder is not None:
            artifacts["video"] = arguments.video.expanduser().resolve()
            artifacts["video_frames"] = recorder.frame_count
            artifacts["video_fps"] = arguments.video_fps
    return result, artifacts


def _doctor(arguments: argparse.Namespace) -> int:
    config = _simulation_config(arguments)
    env = build_tracking_environment(config)
    try:
        observation = env.reset()
        encoder = build_policy_encoder(env)
        result = env.step(env.plant.neutral_action)
        _print_json(
            {
                "status": "ok",
                "soft_robotic_arm_version": version("soft-robotic-arm"),
                "action_mode": env.plant.mode,
                "action_size": env.action_size,
                "policy_observation_size": encoder.observation_dim,
                "neutral_action_psi": env.plant.neutral_action,
                "reset_bend_deg": np.rad2deg(observation.bend_angle),
                "one_step_bend_deg": np.rad2deg(result.observation.bend_angle),
                "control_hz": config.control_hz,
                "preview_times_s": result.observation.reference_preview.times
                - result.observation.time,
            }
        )
    finally:
        env.close()
    return 0


def _pid(arguments: argparse.Namespace) -> int:
    config = _simulation_config(arguments)
    env = build_tracking_environment(config)
    try:
        controller = build_pid_controller(env)
        result, artifacts = _visual_rollout(env, controller, config, arguments)
        if arguments.plot is not None:
            from course_project.visualization import save_rollout_plot

            artifacts["plot"] = save_rollout_plot(
                result, arguments.plot, title="PID benchmark evaluation"
            )
        _print_json(
            {
                "controller": "constrained_pid",
                "action_mode": config.action_mode,
                "reference": config.reference_kind,
                "total_reward": result.total_reward,
                "terminated": result.terminated,
                "truncated": result.truncated,
                "metrics": result.metrics.as_dict(),
                "artifacts": artifacts,
            }
        )
    finally:
        env.close()
    return 0


def _import_training_stack():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on installation.
        raise RuntimeError(
            "Training requires the optional dependency: uv sync --extra train"
        ) from error

    from course_project.rl import (
        EpisodicSequenceReplay,
        RecurrentSAC,
        RecurrentSACConfig,
        TrainConfig,
        train,
    )

    return (
        torch,
        EpisodicSequenceReplay,
        RecurrentSAC,
        RecurrentSACConfig,
        TrainConfig,
        train,
    )


def _train(arguments: argparse.Namespace) -> int:
    if arguments.algorithm == "ppo":
        return _train_ppo(arguments)
    (
        torch,
        replay_type,
        agent_type,
        agent_config_type,
        train_config_type,
        train_function,
    ) = _import_training_stack()
    from course_project.rl.devices import resolve_device

    device = resolve_device(arguments.device)
    simulation_config = _simulation_config(arguments)
    nominal_env = build_tracking_environment(simulation_config)
    encoder = build_policy_encoder(nominal_env)
    randomization_metadata: dict[str, Any] | None = None
    if arguments.domain_randomization:
        from course_project.randomization import (
            DomainRandomizationConfig,
            build_randomized_tracking_environment,
        )

        nominal_env.close()
        randomization_config = DomainRandomizationConfig(seed=arguments.seed)
        env = build_randomized_tracking_environment(simulation_config, randomization_config)
        randomization_metadata = asdict(randomization_config)
    else:
        env = nominal_env
    torch.manual_seed(arguments.seed)
    replay = replay_type(
        encoder.observation_dim,
        encoder.action_size,
        capacity=arguments.replay_capacity,
        seed=arguments.seed,
    )
    agent_config = agent_config_type(
        observation_dim=encoder.observation_dim,
        action_dim=encoder.action_size,
        hidden_dim=arguments.hidden_dim,
        gamma=arguments.gamma,
        burn_in=arguments.burn_in,
        unroll_length=arguments.unroll,
        device=device,
    )
    agent = agent_type(agent_config)
    max_episode_steps = int(
        np.ceil(simulation_config.episode_duration_s * simulation_config.control_hz)
    )
    training_config = train_config_type(
        total_steps=arguments.steps,
        batch_size=32 if arguments.batch_size is None else arguments.batch_size,
        random_steps=arguments.random_steps,
        update_after=arguments.update_after,
        updates_per_step=arguments.updates_per_step,
        update_every=arguments.update_every,
        max_episode_steps=max_episode_steps,
        seed=arguments.seed,
    )
    episode_number = 0
    progress = None

    def report(event: str, payload: dict[str, Any]) -> None:
        nonlocal episode_number
        if progress is not None:
            progress(event, payload)
        if event != "episode":
            return
        episode_number += 1
        print(
            f"episode={episode_number} step={payload['step']} "
            f"length={payload['length']} return={payload['return']:.4f}",
            file=sys.stderr,
        )

    try:
        print(f"algorithm=sac device={device}", file=sys.stderr)
        if arguments.progress_dir is not None:
            from course_project.progress import TrainingProgressLogger

            progress = TrainingProgressLogger(
                arguments.progress_dir,
                metadata={
                    "algorithm": "sac",
                    "simulation_config": asdict(simulation_config),
                    "training_config": asdict(training_config),
                    "device": str(agent.device),
                },
            )
        result = train_function(
            agent,
            env,
            replay,
            training_config,
            observation_encoder=encoder.encode,
            action_adapter=encoder.denormalize_action,
            callback=report,
            on_step=None if progress is None else progress.on_step,
        )
        if progress is not None:
            progress.finish(result)
        checkpoint = Path(arguments.checkpoint or "runs/recurrent_sac.pt").expanduser().resolve()
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        extra = {
            "algorithm": "sac",
            "simulation_config": asdict(simulation_config),
            "domain_randomization": randomization_metadata,
            "encoding_manifest": encoder.manifest(),
            "training_config": asdict(training_config),
            "progress_dir": (
                None
                if arguments.progress_dir is None
                else str(arguments.progress_dir.expanduser().resolve())
            ),
            "training_result": {
                "total_steps": result.total_steps,
                "updates": result.updates,
                "episode_returns": result.episode_returns,
                "episode_lengths": result.episode_lengths,
                "final_metrics": result.final_metrics,
            },
        }
        agent.save_checkpoint(
            checkpoint,
            replay=replay if arguments.save_replay else None,
            extra=extra,
        )
        _print_json(
            {
                "algorithm": "sac",
                "checkpoint": checkpoint,
                "device": str(agent.device),
                "progress_dir": extra["progress_dir"],
                "environment_steps": agent.environment_steps,
                "updates": result.updates,
                "episodes": len(result.episode_lengths),
                "last_episode_return": (
                    None if not result.episode_returns else result.episode_returns[-1]
                ),
                "final_metrics": result.final_metrics,
            }
        )
        if result.updates == 0:
            print(
                "No gradient update occurred. Increase --steps or shorten --duration "
                "so at least one complete episode enters replay.",
                file=sys.stderr,
            )
    finally:
        env.close()
    return 0


def _train_ppo(arguments: argparse.Namespace) -> int:
    from course_project.rl.devices import resolve_device

    try:
        from course_project.rl.ppo import (
            ObservationHistory,
            PPOConfig,
            save_ppo_checkpoint,
            train_ppo,
        )
    except ImportError as error:
        raise RuntimeError(
            "PPO requires the training dependencies: uv sync --extra train"
        ) from error

    checkpoint = Path(arguments.checkpoint or "runs/ppo.zip").expanduser().resolve()
    if checkpoint.suffix.lower() != ".zip":
        raise ValueError("PPO checkpoints use .zip; choose a new path such as runs/ppo.zip")
    device = resolve_device(arguments.device)
    config = PPOConfig(
        rollout_steps=arguments.rollout_steps,
        batch_size=64 if arguments.batch_size is None else arguments.batch_size,
        epochs=arguments.ppo_epochs,
        learning_rate=arguments.learning_rate,
        gamma=arguments.gamma,
        gae_lambda=arguments.gae_lambda,
        entropy_coef=arguments.entropy_coef,
        hidden_dim=arguments.hidden_dim,
        history_steps=arguments.history_steps,
        history_stride=arguments.history_stride,
        sde_sample_freq=arguments.sde_sample_freq,
        log_std_init=arguments.initial_log_std,
        device=device,
        seed=arguments.seed,
    )
    simulation_config = _simulation_config(arguments)
    env = build_tracking_environment(simulation_config)
    randomization_metadata = None
    progress = None
    try:
        encoder = build_policy_encoder(env)
        if arguments.domain_randomization:
            from course_project.randomization import (
                DomainRandomizationConfig,
                build_randomized_tracking_environment,
            )

            env.close()
            randomization_config = DomainRandomizationConfig(seed=arguments.seed)
            env = build_randomized_tracking_environment(simulation_config, randomization_config)
            randomization_metadata = asdict(randomization_config)
        training_config = {**asdict(config), "total_steps": arguments.steps, "random_steps": 0}
        if arguments.progress_dir is not None:
            from course_project.progress import TrainingProgressLogger

            progress = TrainingProgressLogger(
                arguments.progress_dir,
                metadata={
                    "algorithm": "ppo",
                    "simulation_config": asdict(simulation_config),
                    "training_config": training_config,
                    "device": device,
                },
            )
        episode_number = 0

        def report(event: str, payload: dict[str, Any]) -> None:
            nonlocal episode_number
            if progress is not None:
                progress(event, payload)
            if event == "episode":
                episode_number += 1
                print(
                    f"episode={episode_number} step={payload['step']} "
                    f"length={payload['length']} return={payload['return']:.4f}",
                    file=sys.stderr,
                )

        print(f"algorithm=ppo device={device}", file=sys.stderr)
        model, result = train_ppo(
            env,
            encoder,
            arguments.steps,
            config,
            callback=report,
            on_step=None if progress is None else progress.on_step,
        )
        if progress is not None:
            progress.finish(result)
        metadata = {
            "algorithm": "ppo",
            "simulation_config": asdict(simulation_config),
            "domain_randomization": randomization_metadata,
            "encoding_manifest": encoder.manifest(),
            "history_manifest": ObservationHistory(
                encoder, config.history_steps, config.history_stride
            ).manifest(),
            "ppo_config": asdict(config),
            "training_config": training_config,
            "progress_dir": None if progress is None else str(progress.output_dir),
            "training_result": asdict(result),
        }
        saved_path = save_ppo_checkpoint(model, checkpoint, metadata)
        _print_json(
            {
                "algorithm": "ppo",
                "checkpoint": saved_path,
                "device": str(model.device),
                "requested_steps": arguments.steps,
                "environment_steps": result.total_steps,
                "updates": result.updates,
                "episodes": len(result.episode_lengths),
                "last_episode_return": None
                if not result.episode_returns
                else result.episode_returns[-1],
                "progress_dir": metadata["progress_dir"],
                "final_metrics": result.final_metrics,
            }
        )
    finally:
        env.close()
    return 0


def _is_ppo_checkpoint(path: Path) -> bool:
    # Native PyTorch SAC checkpoints also use ZIP; the suffix alone is unsafe.
    try:
        with ZipFile(path) as archive:
            return {"data", "policy.pth", "_stable_baselines3_version"}.issubset(archive.namelist())
    except (BadZipFile, OSError):
        return False


def _load_checkpoint_state(path: Path, device: str):
    torch, *_ = _import_training_stack()
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # pragma: no cover - older supported PyTorch.
        return torch.load(path, map_location=device)


def _evaluate(arguments: argparse.Namespace) -> int:
    from course_project.rl.devices import resolve_device

    checkpoint = Path(arguments.checkpoint).expanduser().resolve()
    device = resolve_device(arguments.device)
    ppo_model = None
    if _is_ppo_checkpoint(checkpoint):
        try:
            from course_project.rl.ppo import PPOConfig, PPOPolicyController, load_ppo_checkpoint
        except ImportError as error:
            raise RuntimeError("PPO requires: uv sync --extra train") from error

        ppo_model, extra = load_ppo_checkpoint(checkpoint, device=device)
        algorithm = "ppo"
    else:
        _, _, agent_type, agent_config_type, _, _ = _import_training_stack()
        state = _load_checkpoint_state(checkpoint, "cpu")
        extra = dict(state.get("extra", {}))
        algorithm = "sac"
    saved_simulation = dict(extra.get("simulation_config", {}))
    if saved_simulation:
        simulation_config = SimulationExperimentConfig(**saved_simulation)
    else:
        simulation_config = SimulationExperimentConfig()
    overrides: dict[str, Any] = {}
    if arguments.mode is not None:
        overrides["action_mode"] = arguments.mode
    if arguments.seed is not None:
        overrides["seed"] = arguments.seed
    if arguments.duration is not None:
        overrides["episode_duration_s"] = arguments.duration
    if arguments.reference is not None:
        overrides["reference_kind"] = arguments.reference
    if arguments.amplitude_deg is not None:
        overrides["amplitude_deg"] = arguments.amplitude_deg
    if arguments.frequency_hz is not None:
        overrides["frequency_hz"] = arguments.frequency_hz
    simulation_config = replace(simulation_config, **overrides)
    if arguments.compare_pid and arguments.plot is None:
        raise ValueError("--compare-pid requires --plot")

    env = build_tracking_environment(simulation_config)
    try:
        encoder = build_policy_encoder(env)
        expected_manifest = extra.get("encoding_manifest")
        if expected_manifest is not None and expected_manifest != encoder.manifest():
            raise ValueError("evaluation environment does not match the checkpoint policy contract")
        if ppo_model is not None:
            ppo_config = PPOConfig(**{**extra["ppo_config"], "device": device})
            controller = PPOPolicyController(ppo_model, encoder, ppo_config)
            neural_device = str(ppo_model.device)
        else:
            saved_agent_config = dict(state["config"])
            saved_agent_config["device"] = device
            agent = agent_type(agent_config_type(**saved_agent_config))
            agent.load_checkpoint(checkpoint, restore_rng=False)
            controller = RecurrentPolicyController(agent, encoder)
            neural_device = str(agent.device)
        result, artifacts = _visual_rollout(env, controller, simulation_config, arguments)
        if arguments.plot is not None:
            from course_project.visualization import save_rollout_plot

            comparison = None
            if arguments.compare_pid:
                comparison_env = build_tracking_environment(simulation_config)
                try:
                    comparison = rollout(
                        comparison_env,
                        build_pid_controller(comparison_env),
                        steps=len(result.samples),
                    )
                finally:
                    comparison_env.close()
                if len(comparison.samples) != len(result.samples):
                    artifacts["pid_comparison_note"] = (
                        "PID ended before the matched horizon; its comparison was omitted"
                    )
                    comparison = None
            artifacts["plot"] = save_rollout_plot(
                result,
                arguments.plot,
                title=f"Frozen {algorithm.upper()} checkpoint evaluation",
                comparison=comparison,
            )
        _print_json(
            {
                "algorithm": algorithm,
                "controller": "ppo" if algorithm == "ppo" else "recurrent_sac",
                "checkpoint": checkpoint,
                "device": neural_device,
                "action_mode": simulation_config.action_mode,
                "reference": simulation_config.reference_kind,
                "total_reward": result.total_reward,
                "terminated": result.terminated,
                "truncated": result.truncated,
                "metrics": result.metrics.as_dict(),
                "artifacts": artifacts,
            }
        )
    finally:
        env.close()
    return 0


def _plot_training(arguments: argparse.Namespace) -> int:
    from course_project.progress import plot_checkpoint_progress

    path = plot_checkpoint_progress(arguments.checkpoint, arguments.output_dir)
    _print_json({"training_plot": path})
    return 0


def _dashboard(arguments: argparse.Namespace) -> int:
    from course_project.dashboard import serve_dashboard

    serve_dashboard(
        arguments.progress_dir, port=arguments.port, open_browser=arguments.open_browser
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="course-project",
        description="Simulation-first recurrent control of the pneumatic soft arm.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check the simulator wiring")
    _add_simulation_arguments(doctor)
    doctor.set_defaults(handler=_doctor)

    pid = subparsers.add_parser("pid", help="run the constrained PID baseline")
    _add_simulation_arguments(pid)
    _add_visual_arguments(pid)
    pid.set_defaults(handler=_pid)

    train_parser = subparsers.add_parser("train", help="train PPO or recurrent SAC")
    _add_simulation_arguments(train_parser)
    train_parser.add_argument("--algorithm", choices=("sac", "ppo"), default="sac")
    train_parser.add_argument("--steps", type=int, default=50_000)
    train_parser.add_argument(
        "--batch-size", type=int, help="minibatch size: PPO 64, SAC 32 by default"
    )
    train_parser.add_argument("--random-steps", type=int, default=5_000)
    train_parser.add_argument("--update-after", type=int, default=2_000)
    train_parser.add_argument("--updates-per-step", type=int, default=1)
    train_parser.add_argument(
        "--update-every",
        type=int,
        default=4,
        help="perform learner updates every N simulator steps",
    )
    train_parser.add_argument("--replay-capacity", type=int, default=100_000)
    train_parser.add_argument("--hidden-dim", type=int, default=128)
    train_parser.add_argument("--gamma", type=float, default=0.997)
    train_parser.add_argument("--burn-in", type=int, default=128)
    train_parser.add_argument("--unroll", type=int, default=128)
    train_parser.add_argument(
        "--rollout-steps", type=int, default=2048, help="PPO samples per update"
    )
    train_parser.add_argument("--ppo-epochs", type=int, default=10)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4, help="PPO learning rate")
    train_parser.add_argument("--gae-lambda", type=float, default=0.995, help="PPO advantage trace")
    train_parser.add_argument("--entropy-coef", type=float, default=0.0, help="PPO entropy weight")
    train_parser.add_argument(
        "--history-steps", type=int, default=16, help="PPO observation history"
    )
    train_parser.add_argument(
        "--history-stride", type=int, default=10, help="PPO history tick spacing"
    )
    train_parser.add_argument(
        "--sde-sample-freq", type=int, default=50, help="PPO exploration refresh ticks"
    )
    train_parser.add_argument(
        "--initial-log-std", type=float, default=-1.0, help="PPO initial exploration"
    )
    train_parser.add_argument(
        "--device",
        default="auto",
        help="auto (default): CUDA, then Metal, then CPU; or cpu/mps/cuda",
    )
    train_parser.add_argument("--checkpoint", help="PPO: runs/ppo.zip; SAC: runs/recurrent_sac.pt")
    train_parser.add_argument(
        "--progress-dir", type=Path, help="save fresh logs, episode plots and live dashboard data"
    )
    train_parser.add_argument(
        "--domain-randomization",
        action="store_true",
        help="rebuild the simulator with a modest randomized domain each episode",
    )
    train_parser.add_argument(
        "--no-save-replay",
        dest="save_replay",
        action="store_false",
        help="omit replay contents from the checkpoint",
    )
    train_parser.set_defaults(handler=_train, save_replay=True)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a frozen PPO or SAC policy")
    evaluate.add_argument("checkpoint")
    evaluate.add_argument("--mode", choices=_MODES)
    evaluate.add_argument("--seed", type=int)
    evaluate.add_argument("--duration", type=float)
    evaluate.add_argument("--reference", choices=_REFERENCES)
    evaluate.add_argument("--amplitude-deg", type=float)
    evaluate.add_argument("--frequency-hz", type=float)
    evaluate.add_argument(
        "--device",
        default="auto",
        help="auto (default): CUDA, then Metal, then CPU; or cpu/mps/cuda",
    )
    _add_visual_arguments(evaluate)
    evaluate.add_argument("--compare-pid", action="store_true", help="add matched PID to --plot")
    evaluate.set_defaults(handler=_evaluate)
    plot_training = subparsers.add_parser(
        "plot-training", help="plot recorded episode history from an existing checkpoint"
    )
    plot_training.add_argument("checkpoint", type=Path)
    plot_training.add_argument("--output-dir", type=Path, required=True)
    plot_training.set_defaults(handler=_plot_training)
    dashboard = subparsers.add_parser("dashboard", help="watch training in a local browser")
    dashboard.add_argument("progress_dir", type=Path)
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument("--no-open", dest="open_browser", action="store_false")
    dashboard.set_defaults(handler=_dashboard, open_browser=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return int(arguments.handler(arguments))
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
