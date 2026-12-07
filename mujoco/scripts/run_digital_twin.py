"""
run_digital_twin.py — read-only live digital *shadow* of the arm.

Subscribes to the Pi pressure feed and OptiTrack; it never sends commands.
Two copies of the unfitted two-way gas/body model run side by side:

  open loop   driven only by measured driven-chamber pressures
  corrected   same inputs, plus a bounded virtual force toward the mocap tip

Joint positions are never overwritten. The log keeps the open-loop tip error
and, for sealed pouches, predicted vs measured pressure. Sealed pressures are
never fed back, so that comparison is a genuine test. This is not yet a
digital twin: nothing flows back to the robot.

Usage (from mujoco/):
    .venv/bin/mjpython scripts/run_digital_twin.py --sealed A --yaw-deg 0
    .venv/bin/mjpython scripts/run_digital_twin.py --sealed none
"""

import argparse
import csv
import json
import re
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

try:
    import zmq
except ImportError:
    sys.exit("zmq not installed.  Run:  uv add pyzmq")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soft_robotic_arm import make_dynamic_sim
from soft_robotic_arm.shadow import MocapFrame, TipObserver, parse_pressures

# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_HOST = "100.82.152.108"
DEFAULT_PORT = 5556   # Pi pressure PUB socket
DEFAULT_MOCAP_HOST = "100.124.65.8"
DEFAULT_MOCAP_PORT = 5556


class PressureSubscriber(threading.Thread):
    """Latest complete eight-channel pressure packet; never invents zeros."""

    def __init__(self, host: str, port: int):
        super().__init__(daemon=True, name="sub-pressure")
        self.host, self.port = host, port
        self._latest = None
        self._lock = threading.Lock()

    def get(self):
        """Return ``(pressures, received_monotonic)`` or ``None``."""
        with self._lock:
            return None if self._latest is None else (self._latest[0].copy(), self._latest[1])

    def run(self) -> None:
        sock = zmq.Context().socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 500)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{self.port}")
        while True:
            try:
                message = json.loads(sock.recv_multipart()[-1].decode("utf-8", "replace"))
                values = parse_pressures(message)
            except (zmq.error.Again, json.JSONDecodeError):
                continue
            if values is not None:
                with self._lock:
                    self._latest = (values, time.monotonic())


# ── Live OptiTrack subscriber ────────────────────────────────────────────────

class MocapSubscriber(threading.Thread):
    """Collect synchronized poses for Rigid Body 001, 002, and 003.

    RB001 is the fixed mount, RB002 is the arm base, and RB003 is the end
    effector.  The publisher sends one JSON message per rigid body per frame,
    so the latest observations are assembled here into a single snapshot.
    """

    _NAME_TO_ID = {
        "rigidbody001": 1,
        "rigidbody002": 2,
        "rigidbody003": 3,
        "rigidbody1": 1,
        "rigidbody2": 2,
        "rigidbody3": 3,
        "rb001": 1,
        "rb002": 2,
        "rb003": 3,
        "rb1": 1,
        "rb2": 2,
        "rb3": 3,
    }

    def __init__(self, host: str, port: int):
        super().__init__(daemon=True, name="sub-mocap")
        self.host = host
        self.port = port
        self._poses: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
        self._lock = threading.Lock()
        self._connected = False

    @classmethod
    def _body_id(cls, msg: dict) -> int | None:
        # Names are authoritative.  Some NatNet bridges publish zero-based or
        # asset-specific numeric IDs that do not match the visible RB number.
        name = re.sub(r"[^a-z0-9]", "", str(msg.get("name", "")).lower())
        if name in cls._NAME_TO_ID:
            return cls._NAME_TO_ID[name]
        for suffix, rb_id in (("001", 1), ("002", 2), ("003", 3)):
            if name.endswith(suffix):
                return rb_id
        try:
            rb_id = int(msg.get("id", -1))
        except (TypeError, ValueError):
            return None
        return rb_id if rb_id in (1, 2, 3) else None

    @classmethod
    def _parse(cls, msg: dict):
        rb_id = cls._body_id(msg)
        pos = msg.get("position")
        quat = msg.get("quaternion")
        if rb_id is None or pos is None or quat is None:
            return None
        try:
            pos_arr = np.asarray(pos, dtype=float).reshape(3)
            quat_arr = np.asarray(quat, dtype=float).reshape(4)
        except (TypeError, ValueError):
            return None
        if not np.all(np.isfinite(pos_arr)) or not np.all(np.isfinite(quat_arr)):
            return None
        norm = np.linalg.norm(quat_arr)
        if norm < 1e-8:
            return None
        return rb_id, pos_arr, quat_arr / norm

    def get_frame(self, max_age_s: float = 0.30):
        """Return a fresh {1: pose, 2: pose, 3: pose} snapshot or ``None``."""
        now = time.monotonic()
        with self._lock:
            if not all(rb_id in self._poses for rb_id in (1, 2, 3)):
                return None
            selected = {rb_id: self._poses[rb_id] for rb_id in (1, 2, 3)}
            stamps = [pose[2] for pose in selected.values()]
            if now - max(stamps) > max_age_s or max(stamps) - min(stamps) > max_age_s:
                return None
            return {
                rb_id: (pose[0].copy(), pose[1].copy(), pose[2])
                for rb_id, pose in selected.items()
            }

    def run(self) -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 500)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{self.port}")
        print(f"   📡  MocapSubscriber connected to tcp://{self.host}:{self.port}")

        while True:
            try:
                parts = sock.recv_multipart()
                raw = parts[-1]
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                parsed = self._parse(json.loads(raw))
                if parsed is None:
                    continue
                rb_id, pos, quat = parsed
                with self._lock:
                    self._poses[rb_id] = (pos, quat, time.monotonic())
                if not self._connected and self.get_frame() is not None:
                    self._connected = True
                    print("   ✅  Receiving RB001/RB002/RB003 — pose feedback is live.")
            except zmq.error.Again:
                pass
            except Exception:
                pass


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only live digital shadow.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Pi IP address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--mocap-host", default=DEFAULT_MOCAP_HOST)
    parser.add_argument("--mocap-port", type=int, default=DEFAULT_MOCAP_PORT)
    parser.add_argument("--sealed", choices=("A", "none"), default="A",
                        help="A: Segment 1 pouches sealed and predicted; none: all driven")
    parser.add_argument("--topology", choices=("parallel", "coupled"), default="parallel")
    parser.add_argument("--yaw-deg", type=float, default=0.0,
                        help="mocap-to-model yaw from a single-column bench test")
    parser.add_argument("--bend-sign", type=float, choices=(1.0, -1.0), default=1.0)
    parser.add_argument("--pouch-one-at-tip", action="store_true")
    parser.add_argument("--observer-stiffness", type=float, default=100.0)
    parser.add_argument("--pressure-timeout", type=float, default=0.5)
    parser.add_argument("--mocap-timeout", type=float, default=0.3)
    parser.add_argument("--log", type=Path, default=Path("output") /
                        f"shadow_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    args = parser.parse_args()

    pressures = PressureSubscriber(args.host, args.port)
    mocap = MocapSubscriber(args.mocap_host, args.mocap_port)
    pressures.start()
    mocap.start()

    print("Waiting for all eight pressures and RB001/RB002/RB003...")
    while pressures.get() is None or mocap.get_frame(args.mocap_timeout) is None:
        time.sleep(0.05)

    kwargs = dict(control_hz=100.0, bend_sign=args.bend_sign,
                  pouch_one_at_tip=args.pouch_one_at_tip)
    corrected, open_loop = make_dynamic_sim(**kwargs), make_dynamic_sim(**kwargs)
    start_pressure = np.clip(pressures.get()[0], 0.0, corrected.cfg.p_max)
    if args.sealed == "A":
        # Start with the arm at rest: the measured sealed charge sets the gas.
        for sim in (corrected, open_loop):
            sim.charge_and_seal(start_pressure[:5], columns=(0,), topology=args.topology)
    frame = mocap.get_frame(args.mocap_timeout)
    if frame is None:
        sys.exit("Motion capture was lost during initialisation.")
    registration = MocapFrame(args.yaw_deg)
    registration.register(frame[1][1], frame[2][0], frame[3][0],
                          corrected.observe()["tip_relative"])
    observer = TipObserver(stiffness=args.observer_stiffness)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    names = ["A1", "A2", "A3", "A4", "A5", "B", "C", "D"]
    with args.log.open("w", newline="") as stream, \
            mujoco.viewer.launch_passive(corrected.model, corrected.data) as viewer:
        writer = csv.writer(stream)
        writer.writerow(["wall_s", "pressure_age_s", "mocap_valid",
                         "open_loop_tip_error_m", "corrected_tip_error_m"]
                        + [f"measured_{n}_psi" for n in names]
                        + [f"open_loop_A{i}_psi" for i in range(1, 6)])
        origin = next_tick = time.monotonic()
        while viewer.is_running():
            values, received = pressures.get()
            age = time.monotonic() - received
            if age > args.pressure_timeout:
                print(f"Pressure feed stale ({age:.2f} s); model paused.")
                observer.reset()
                time.sleep(0.2)
                next_tick = time.monotonic()
                continue
            frame = mocap.get_frame(args.mocap_timeout)
            force = np.zeros(3)
            measured_tip = None
            if frame is not None:
                measured_tip = registration.tip_relative(frame[2][0], frame[3][0])
                current = corrected.observe()
                force = observer.force(measured_tip, frame[3][2],
                                       current["tip_relative"], current["tip_vel"])
            else:
                observer.reset()
            corrected.apply_tip_force(force)
            a = corrected.step_measured(values)
            b = open_loop.step_measured(values)
            errors = ["", ""] if measured_tip is None else [
                np.linalg.norm(b["tip_relative"] - measured_tip),
                np.linalg.norm(a["tip_relative"] - measured_tip)]
            writer.writerow([time.monotonic() - origin, age, frame is not None, *errors,
                             *values, *b["p_actual"][0]])
            viewer.sync()
            next_tick += 0.01
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()  # overrun: do not burst to catch up
    print(f"Log written to {args.log}")


if __name__ == "__main__":
    main()
