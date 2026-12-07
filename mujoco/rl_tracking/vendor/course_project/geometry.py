"""Geometry helpers for reducing arm pose to signed bending angles.

The default convention matches the simulated hanging arm: the arm is
nominally aligned with ``-z`` and bending toward ``+y`` (segment S2) is
positive.  All angles are returned in radians.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

Plane = Literal["yz", "xz"]
QuaternionOrder = Literal["wxyz", "xyzw"]


@dataclass(frozen=True, slots=True)
class BendAngles:
    """Signed in-plane and out-of-plane angles for a unit direction vector."""

    bend: float
    out_of_plane: float
    direction: tuple[float, float, float]


def _vector3(value: npt.ArrayLike, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _unit_vector(value: npt.ArrayLike, name: str) -> np.ndarray:
    vector = _vector3(value, name)
    norm = float(np.linalg.norm(vector))
    if norm <= np.finfo(float).eps:
        raise ValueError(f"{name} must have nonzero length")
    return vector / norm


def _rotation_matrix(
    quaternion: npt.ArrayLike,
    quaternion_order: QuaternionOrder,
) -> np.ndarray:
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("quaternion must contain only finite values")
    norm = float(np.linalg.norm(q))
    if norm <= np.finfo(float).eps:
        raise ValueError("quaternion must have nonzero norm")
    q = q / norm

    if quaternion_order == "wxyz":
        w, x, y, z = q
    elif quaternion_order == "xyzw":
        x, y, z, w = q
    else:
        raise ValueError("quaternion_order must be 'wxyz' or 'xyzw'")

    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _wrap_to_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _angles_from_direction(
    direction: npt.ArrayLike,
    *,
    plane: Plane,
    neutral_bend: float,
    neutral_out_of_plane: float,
) -> BendAngles:
    if plane not in ("yz", "xz"):
        raise ValueError("plane must be 'yz' or 'xz'")
    if not np.isfinite(neutral_bend) or not np.isfinite(neutral_out_of_plane):
        raise ValueError("neutral angle offsets must be finite")

    unit = _unit_vector(direction, "direction")
    if plane == "yz":
        lateral, orthogonal = unit[1], unit[0]
    else:
        lateral, orthogonal = unit[0], unit[1]

    # The simulated arm hangs along -z, so -direction_z is the positive axial
    # component.  This maps a straight hanging arm to zero rather than pi.
    bend = _wrap_to_pi(float(np.arctan2(lateral, -unit[2])) - neutral_bend)
    out_of_plane = float(
        np.arctan2(orthogonal, np.hypot(lateral, unit[2]))
        - neutral_out_of_plane
    )
    return BendAngles(
        bend=bend,
        out_of_plane=out_of_plane,
        direction=(float(unit[0]), float(unit[1]), float(unit[2])),
    )


def bend_angles_from_quaternion(
    quaternion: npt.ArrayLike,
    *,
    plane: Plane = "yz",
    neutral_bend: float = 0.0,
    neutral_out_of_plane: float = 0.0,
    quaternion_order: QuaternionOrder = "wxyz",
    longitudinal_axis: npt.ArrayLike = (0.0, 0.0, -1.0),
    reference_quaternion: npt.ArrayLike | None = None,
) -> BendAngles:
    """Estimate bend from the orientation of the arm's longitudinal axis.

    ``quaternion`` describes the distal frame.  If ``reference_quaternion`` is
    supplied, the distal orientation is first expressed in that reference
    frame (normally the arm-base frame).  MuJoCo uses the default ``wxyz``
    quaternion order.
    """

    distal_rotation = _rotation_matrix(quaternion, quaternion_order)
    if reference_quaternion is None:
        relative_rotation = distal_rotation
    else:
        reference_rotation = _rotation_matrix(
            reference_quaternion, quaternion_order
        )
        relative_rotation = reference_rotation.T @ distal_rotation

    axis = _unit_vector(longitudinal_axis, "longitudinal_axis")
    direction = relative_rotation @ axis
    return _angles_from_direction(
        direction,
        plane=plane,
        neutral_bend=neutral_bend,
        neutral_out_of_plane=neutral_out_of_plane,
    )


def bend_angles_from_chord(
    base_position: npt.ArrayLike,
    tip_position: npt.ArrayLike,
    *,
    plane: Plane = "yz",
    neutral_bend: float = 0.0,
    neutral_out_of_plane: float = 0.0,
) -> BendAngles:
    """Estimate bend from the base-to-tip chord direction."""

    base = _vector3(base_position, "base_position")
    tip = _vector3(tip_position, "tip_position")
    return _angles_from_direction(
        tip - base,
        plane=plane,
        neutral_bend=neutral_bend,
        neutral_out_of_plane=neutral_out_of_plane,
    )


# Readable aliases for callers that prefer the quantity before the source.
quaternion_bend_angles = bend_angles_from_quaternion
chord_bend_angles = bend_angles_from_chord


__all__ = [
    "BendAngles",
    "Plane",
    "QuaternionOrder",
    "bend_angles_from_chord",
    "bend_angles_from_quaternion",
    "chord_bend_angles",
    "quaternion_bend_angles",
]
