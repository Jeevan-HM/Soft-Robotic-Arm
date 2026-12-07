from __future__ import annotations

import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from rl_tracking.full_actuation import NEUTRAL, make_environment
from rl_tracking.random_evaluation import generate_reference, reference_from_manifest
from rl_tracking.tip_experiment import TipCase
from rl_tracking.tip_policy import TipPolicy


ROOT = Path("/Users/g1/Developer/Soft-Robot-Arm/course-project")
POLICY_PATH = ROOT / "rl_tracking/policies/tip-four-cem-seed7.json"
OUTPUT = ROOT / "docs/RL_vs_PID_Very_Large_Range_Four_Chamber_Simulation.mp4"
POSTER = ROOT / "docs/RL_vs_PID_Very_Large_Range_Four_Chamber_Simulation_Poster.png"
SUMMARY = ROOT / "docs/RL_vs_PID_Very_Large_Range_Four_Chamber_Simulation.json"

WIDTH, HEIGHT = 1920, 1080
FPS = 15
CONTROL_HZ = 100
ROBOT_W, ROBOT_H = 900, 460
PANEL_X = (20, 1000)
ROBOT_Y = 82
PLOT_Y0, PLOT_Y1 = 610, 1018
AXIS_LIMITS_MM = np.array([17.0, 22.0, 6.0])
AXIS_COLORS = ((239, 68, 68), (34, 197, 94), (59, 130, 246))
BG = (15, 23, 42)
PANEL = (248, 250, 252)
INK = (15, 23, 42)
MUTED = (100, 116, 139)
GOLD = (255, 198, 39)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)


FONT_34 = load_font(34, True)
FONT_25 = load_font(25, True)
FONT_21 = load_font(21)
FONT_18 = load_font(18)
FONT_16 = load_font(16)


def map_points(times: np.ndarray, values: np.ndarray, x0: int, x1: int, y0: int, y1: int,
               duration: float, limit: float) -> list[tuple[int, int]]:
    if times.size == 0:
        return []
    xs = x0 + np.clip(times / duration, 0.0, 1.0) * (x1 - x0)
    ys = (y0 + y1) / 2 - np.clip(values / limit, -1.0, 1.0) * (y1 - y0) * 0.42
    return [(int(x), int(y)) for x, y in zip(xs, ys)]


def dashed(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], fill, width=3, dash=8) -> None:
    for i in range(len(points) - 1):
        if (i // dash) % 2 == 0:
            draw.line((points[i], points[i + 1]), fill=fill, width=width)


def draw_tracking_panel(
    canvas: Image.Image,
    left: int,
    title: str,
    times: np.ndarray,
    reference_mm: np.ndarray,
    actual_mm: np.ndarray,
    duration: float,
    rmse_mm: float,
    current_error_mm: float,
) -> None:
    draw = ImageDraw.Draw(canvas)
    right = left + 900
    draw.rounded_rectangle((left, PLOT_Y0, right, PLOT_Y1), radius=18, fill=PANEL)
    draw.text((left + 24, PLOT_Y0 + 16), title, font=FONT_25, fill=INK)
    draw.text(
        (right - 360, PLOT_Y0 + 18),
        f"running RMSE {rmse_mm:.3f} mm   current error {current_error_mm:.3f} mm",
        font=FONT_16,
        fill=MUTED,
    )
    labels = ("x", "y", "z")
    chart_left, chart_right = left + 72, right - 24
    row_top = PLOT_Y0 + 66
    row_h = 98
    for axis, label in enumerate(labels):
        y0 = row_top + axis * row_h
        y1 = y0 + 76
        draw.line((chart_left, (y0 + y1) // 2, chart_right, (y0 + y1) // 2), fill=(203, 213, 225), width=1)
        draw.line((chart_left, y0, chart_left, y1), fill=(148, 163, 184), width=1)
        draw.text((left + 25, y0 + 25), f"{label} (mm)", font=FONT_16, fill=AXIS_COLORS[axis])
        target_points = map_points(
            times, reference_mm[:, axis], chart_left, chart_right, y0, y1, duration, AXIS_LIMITS_MM[axis]
        )
        actual_points = map_points(
            times, actual_mm[:, axis], chart_left, chart_right, y0, y1, duration, AXIS_LIMITS_MM[axis]
        )
        dashed(draw, target_points, fill=(71, 85, 105), width=3, dash=6)
        if len(actual_points) > 1:
            draw.line(actual_points, fill=AXIS_COLORS[axis], width=4, joint="curve")
    draw.text((left + 72, PLOT_Y1 - 33), "reference: gray dashed", font=FONT_16, fill=MUTED)
    draw.text((right - 290, PLOT_Y1 - 33), "actual tip: colored", font=FONT_16, fill=MUTED)


def add_robot_panel(canvas: Image.Image, frame: np.ndarray, left: int, label: str, color) -> None:
    draw = ImageDraw.Draw(canvas)
    image = Image.fromarray(frame).resize((ROBOT_W, ROBOT_H), Image.Resampling.LANCZOS)
    canvas.paste(image, (left, ROBOT_Y))
    # Fixed camera crop around the free end makes centimeter-scale tip motion visible.
    # tip_zoom = image.crop((250, 255, 650, 455)).resize((360, 180), Image.Resampling.LANCZOS)
    # zoom_x, zoom_y = left + 520, ROBOT_Y + 260
    # draw.rounded_rectangle((zoom_x - 5, zoom_y - 28, zoom_x + 365, zoom_y + 185), radius=10, fill=(15, 23, 42))
    # canvas.paste(tip_zoom, (zoom_x, zoom_y))
    # draw.text((zoom_x + 10, zoom_y - 25), "tip zoom", font=FONT_16, fill="white")
    draw.rounded_rectangle((left + 18, ROBOT_Y + 16, left + 350, ROBOT_Y + 64), radius=12, fill=(15, 23, 42))
    draw.ellipse((left + 31, ROBOT_Y + 30, left + 45, ROBOT_Y + 44), fill=color)
    draw.text((left + 58, ROBOT_Y + 23), label, font=FONT_25, fill="white")


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    policy_doc = json.loads(POLICY_PATH.read_text())
    parameters = np.asarray(policy_doc["parameters"], dtype=float)
    jacobian = np.asarray(policy_doc["jacobian_m_per_psi"], dtype=float)
    policy = TipPolicy(parameters, jacobian, NEUTRAL)
    inverse = np.linalg.pinv(jacobian)
    pid_gains = (1.5, 0.5, 0.5)

    case = TipCase(
        name="video_unseen_long_random_multisine_seed_31013",
        family="random_multisine",
        reference_seed=31013,
        domain_seed=8421,
        duration_s=30.0,
        randomized=True,
        amplitude_scale=12.0,
        ramp_s=2.0,
    )
    _, reference_manifest = generate_reference(
        "random_multisine", case.reference_seed, True, duration_s=case.duration_s
    )
    reference_manifest["amplitudes_m"] = (
        np.asarray(reference_manifest["amplitudes_m"], dtype=float) * case.amplitude_scale
    ).tolist()
    reference_manifest["axis_envelope_mm"] = (
        np.asarray(reference_manifest["axis_envelope_mm"], dtype=float) * case.amplitude_scale
    ).tolist()
    reference_manifest["large_motion_scale"] = case.amplitude_scale
    for stale_key in (
        "raw_axis_max_or_guaranteed_bound_mm", "axis_max_or_guaranteed_bound_mm",
        "initial_reference_mm", "sampled_max_axis_offsets_mm",
        "sampled_max_radius_mm", "sampled_max_speed_mm_s",
        "sampled_max_acceleration_mm_s2", "bound_verified",
    ):
        reference_manifest.pop(stale_key, None)
    reference = reference_from_manifest(reference_manifest)
    env_rl, domain_rl = make_environment(case, noise_override=0.0)
    env_pid, domain_pid = make_environment(case, noise_override=0.0)
    obs_rl = env_rl.reset()
    obs_pid = env_pid.reset()
    home_rl = obs_rl.plant.tip_position.copy()
    home_pid = obs_pid.plant.tip_position.copy()
    integral_pid = np.zeros(3)
    times: list[float] = []
    targets: list[np.ndarray] = []
    actual_rl: list[np.ndarray] = []
    actual_pid: list[np.ndarray] = []
    last_frame: Image.Image | None = None
    next_frame_time = 0.0

    writer = imageio.get_writer(
        str(OUTPUT), format="FFMPEG", mode="I", fps=FPS, codec="libx264",
        quality=8, pixelformat="yuv420p", macro_block_size=None,
    )
    try:
        for step in range(round(case.duration_s * CONTROL_HZ)):
            now = reference.sample(obs_rl.time)
            pos_rl = obs_rl.plant.tip_position - home_rl
            pos_pid = obs_pid.plant.tip_position - home_pid
            preview = reference.preview(obs_rl.time)
            command_rl = policy.compute(
                position_offset_m=pos_rl,
                velocity_m_s=obs_rl.plant.tip_velocity,
                reference_now_m=now[0],
                preview_positions_m=preview[0],
                preview_velocities_m_s=preview[1],
                preview_accelerations_m_s2=preview[2],
                previous_applied_psi=obs_rl.previous_action.copy(),
                dt=env_rl.dt,
            )
            error_pid = now[0] - pos_pid
            integral_pid = np.clip(integral_pid + error_pid * env_pid.dt, -0.006, 0.006)
            kp, ki, kd = pid_gains
            command_pid = NEUTRAL + inverse @ (
                kp * error_pid + ki * integral_pid + kd * (now[1] - obs_pid.plant.tip_velocity)
            )
            obs_rl = env_rl.step(command_rl).observation
            obs_pid = env_pid.step(command_pid).observation
            target = reference.sample(obs_rl.time)[0]
            pos_rl = obs_rl.plant.tip_position - home_rl
            pos_pid = obs_pid.plant.tip_position - home_pid
            times.append(float(obs_rl.time))
            targets.append(target.copy())
            actual_rl.append(pos_rl.copy())
            actual_pid.append(pos_pid.copy())

            if obs_rl.time + 1e-9 < next_frame_time and step != round(case.duration_s * CONTROL_HZ) - 1:
                continue
            next_frame_time += 1.0 / FPS
            robot_rl = env_rl.plant.render_frame(cam_azimuth=125, cam_elevation=-12, cam_distance=0.55, width=ROBOT_W, height=ROBOT_H)
            robot_pid = env_pid.plant.render_frame(cam_azimuth=125, cam_elevation=-12, cam_distance=0.55, width=ROBOT_W, height=ROBOT_H)
            canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 18), "Four-chamber MuJoCo control: 30 s large-range random reference", font=FONT_34, fill="white")
            draw.text((1370, 27), f"simulation time {obs_rl.time:05.2f} s", font=FONT_21, fill=GOLD)
            add_robot_panel(canvas, robot_rl, PANEL_X[0], "RL policy (CEM-trained)", (47, 102, 144))
            add_robot_panel(canvas, robot_pid, PANEL_X[1], "PID baseline", (183, 125, 85))
            time_arr = np.asarray(times)
            target_mm = np.asarray(targets) * 1000.0
            rl_mm = np.asarray(actual_rl) * 1000.0
            pid_mm = np.asarray(actual_pid) * 1000.0
            rl_err = np.linalg.norm(target_mm - rl_mm, axis=1)
            pid_err = np.linalg.norm(target_mm - pid_mm, axis=1)
            draw_tracking_panel(canvas, PANEL_X[0], "RL tracking", time_arr, target_mm, rl_mm,
                                case.duration_s, float(np.sqrt(np.mean(rl_err**2))), float(rl_err[-1]))
            draw_tracking_panel(canvas, PANEL_X[1], "PID tracking", time_arr, target_mm, pid_mm,
                                case.duration_s, float(np.sqrt(np.mean(pid_err**2))), float(pid_err[-1]))
            writer.append_data(np.asarray(canvas))
            last_frame = canvas
    finally:
        writer.close()
        env_rl.close()
        env_pid.close()

    if last_frame is not None:
        last_frame.save(POSTER)
    target_mm = np.asarray(targets) * 1000.0
    rl_mm = np.asarray(actual_rl) * 1000.0
    pid_mm = np.asarray(actual_pid) * 1000.0
    summary = {
        "video": OUTPUT.name,
        "actual_simulation": True,
        "plant": "MuJoCo four-active-chamber soft arm",
        "reference": case.__dict__,
        "reference_manifest": reference_manifest,
        "domain": domain_rl,
        "same_domain_for_both": domain_rl == domain_pid,
        "control_hz": CONTROL_HZ,
        "video_fps": FPS,
        "samples": len(times),
        "rl_rmse_mm": float(np.sqrt(np.mean(np.sum((target_mm - rl_mm) ** 2, axis=1)))),
        "pid_rmse_mm": float(np.sqrt(np.mean(np.sum((target_mm - pid_mm) ** 2, axis=1)))),
        "policy_sha256": hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest(),
        "pid_gains": list(pid_gains),
        "reference_axis_span_mm": np.ptp(target_mm, axis=0).tolist(),
        "rl_actual_axis_span_mm": np.ptp(rl_mm, axis=0).tolist(),
        "pid_actual_axis_span_mm": np.ptp(pid_mm, axis=0).tolist(),
        "reference_peak_norm_mm": float(np.linalg.norm(target_mm, axis=1).max()),
        "rl_actual_peak_norm_mm": float(np.linalg.norm(rl_mm, axis=1).max()),
        "pid_actual_peak_norm_mm": float(np.linalg.norm(pid_mm, axis=1).max()),
        "note": "Thirty-second pressure-limited large-range unseen 3D path made from 15 independently randomized sinusoidal components. Both controllers were executed live on separate deterministic copies of the same randomized plant and reference. Frames came from MuJoCo render_frame; plots use measured simulated tip positions.",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
