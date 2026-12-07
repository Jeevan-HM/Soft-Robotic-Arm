"""Offline robot recordings, with explicit units, wiring and quality masks.

Acquisition programs are evidence about the log format; they are never run.
The November holdout logger writes raw NatNet metres under ``*_mm`` headings.
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path

import numpy as np

OPTI_TO_SIM = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
REGULATORS = ("A1", "A2", "A3", "A4", "A5", "B", "C", "D")


def quat_matrix(q):
    """Rotation matrix from an xyzw quaternion; reject invalid tracking."""
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("invalid motion-capture quaternion")
    x, y, z, w = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def mean_quaternion(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=1)[:, None]
    _, vectors = np.linalg.eigh(q.T @ q)
    result = vectors[:, -1]
    return result if result[3] >= 0 else -result


def rotation_vector(matrix):
    """SO(3) logarithm, including rotations near pi (no SciPy at runtime)."""
    m = np.asarray(matrix, dtype=float)
    angle = np.arccos(np.clip((np.trace(m)-1)/2, -1., 1.))
    v = np.array([m[2, 1]-m[1, 2], m[0, 2]-m[2, 0], m[1, 0]-m[0, 1]])
    if angle < 1e-7:
        return v / 2
    if np.pi-angle < 1e-5:
        _, vectors = np.linalg.eigh((m+np.eye(3))/2)
        axis = vectors[:, -1]
        if axis @ v < 0:
            axis = -axis
        return angle * axis
    return v * angle / (2*np.sin(angle))


def rotation_matrix(vector):
    v = np.asarray(vector, dtype=float)
    angle = np.linalg.norm(v)
    if angle < 1e-10:
        return np.eye(3)
    x, y, z = v / angle
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)


def hold(t, values, target):
    """Causal zero-order hold. Repeated timestamps use the last value."""
    indices = np.searchsorted(t, target, side="right")-1
    return np.asarray(values)[np.clip(indices, 0, len(t)-1)]


@dataclass
class RobotTrial:
    path: Path
    time: np.ndarray
    command: np.ndarray
    pressure: np.ndarray
    pose: np.ndarray  # displacement [m], spatial rotation vector [rad]
    valid: np.ndarray
    pressure_valid: np.ndarray
    phase: np.ndarray
    onset: float
    initial_tip: np.ndarray
    initial_pressure: np.ndarray
    initial_rotation: np.ndarray
    quality: dict

    @property
    def complete(self):
        return bool(np.any(self.command > 1.) and self.time[-1] > self.onset+15.)


def load_robot_trial(path: str | Path) -> RobotTrial:
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty recording: {path}")

    def columns(names):
        return np.array([[float(row.get(k, "") or "nan") for k in names]
                         for row in rows])

    t = columns(["timestamp_s"])[:, 0]
    if not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError(f"nonfinite or decreasing timestamps: {path}")
    command = columns([f"desired_regulator_{i}_psi" for i in range(1, 9)])
    pressure = columns([f"measured_regulator_{i}_psi" for i in range(1, 9)])
    if not np.isfinite(command).all():
        raise ValueError(f"missing commands: {path}")
    suffix = "m" if "rigid_body_1_x_m" in rows[0] else "mm"
    positions = [columns([f"rigid_body_{j}_{a}_{suffix}" for a in "xyz"])
                 for j in (1, 2, 3)]
    # The distinction is decisive (roughly 0.3 versus 300), not an optimised
    # scale fit. Record the correction and reject implausible body separation.
    separation = np.nanmedian(np.linalg.norm(positions[2]-positions[1], axis=1))
    scale = .001 if suffix == "mm" and separation > 10 else 1.
    if not .1 <= separation*scale <= .8:
        raise ValueError(f"implausible base-to-tip separation in {path}")
    quats = [columns([f"rigid_body_{j}_q{a}" for a in "xyzw"])
             for j in (1, 2, 3)]
    ages = columns([f"rigid_body_{j}_sample_age_s" for j in (1, 2, 3)])
    pressure_age = columns(["pressure_sample_age_s"])[:, 0]
    valid = (np.isfinite(np.column_stack(positions+quats)).all(axis=1)
             & np.isfinite(ages).all(axis=1) & (ages <= .15).all(axis=1)
             & (ages >= 0.).all(axis=1))
    valid &= np.column_stack([np.linalg.norm(q, axis=1) > .5 for q in quats]).all(axis=1)
    pvalid = (np.isfinite(pressure).all(axis=1) & np.isfinite(pressure_age)
              & (pressure_age >= 0.) & (pressure_age <= .25))
    positive = np.flatnonzero((command > 1.).any(axis=1))
    onset = float(t[positive[0]]) if len(positive) else float("inf")
    end_base = onset if len(positive) else t[-1]
    baseline = (t >= end_base-2.) & (t < end_base) & valid & pvalid
    if baseline.sum() < 10:
        raise ValueError(f"fewer than ten fresh pre-actuation baseline samples: {path}")
    mount = quat_matrix(mean_quaternion(quats[0][baseline]))
    to_sim = OPTI_TO_SIM @ mount.T
    tip = (positions[2]-positions[1]) @ to_sim.T * scale
    initial_tip = np.median(tip[baseline], axis=0)
    r0 = to_sim @ quat_matrix(mean_quaternion(quats[2][baseline])) @ OPTI_TO_SIM.T
    angles = np.full_like(tip, np.nan)
    for i in np.flatnonzero(valid):
        r = to_sim @ quat_matrix(quats[2][i]) @ OPTI_TO_SIM.T
        angles[i] = rotation_vector(r @ r0.T)
    quality = {
        "rows": len(t), "stale_or_invalid_pose_rows": int((~valid).sum()),
        "stale_or_invalid_pressure_rows": int((~pvalid).sum()),
        "duplicate_log_timestamps": int((np.diff(t) == 0).sum()),
        "position_heading": suffix, "position_scale_to_m": scale,
        "mislabeled_metres": bool(suffix == "mm" and scale == 1.),
        "baseline_window_s": [end_base-2., end_base],
        "base_mount_vector_m": (np.median(positions[1][baseline]-positions[0][baseline], axis=0)
                                @ to_sim.T * scale).tolist(),
        "base_to_tip_distance_m": float(separation*scale),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return RobotTrial(path, t, command, pressure,
                      np.column_stack([tip-initial_tip, angles]), valid, pvalid,
                      np.array([r.get("phase", "") for r in rows]), onset,
                      initial_tip, np.median(pressure[baseline], axis=0), r0, quality)
