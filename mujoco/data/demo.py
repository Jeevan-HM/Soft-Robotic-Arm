"""Run the four-stage soft-arm pressure experiment and save synchronized CSV.

Stages: (1) zero, then fill Segment 1 in regulator order 5,4,3,2,1 with a
three-second interval and hold all five pouches for twenty seconds; (2-4) zero,
then actuate the corresponding segment to 10 PSI and hold for twenty seconds.
The zero phase lasts ten seconds so the previous segment can fully deflate.
All regulator commands, measured pressures, and raw OptiTrack poses for rigid
bodies 1-3 are streamed to one CSV per stage. Each CSV's timestamp starts at
zero when that stage begins. A live desired-versus-measured pressure dashboard
updates throughout the run but is not saved. The script always zeros on exit.

Usage:
    uv run scripts/demo.py
    uv run scripts/demo.py --stage 1
    uv run scripts/demo.py --dry-run --pouch-interval .01 --hold-time .01
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import zmq
except ImportError:
    sys.exit("pyzmq is not installed. Run: uv add pyzmq")


DEFAULT_HOST = "100.82.152.108"
DEFAULT_PORT = 5555
DEFAULT_MOCAP_HOST = "100.124.65.8"
DEFAULT_MOCAP_PORT = 5556
DEFAULT_TARGET_PSI = 10.0
DEFAULT_POUCH_INTERVAL_S = 3.0
DEFAULT_HOLD_S = 20.0
DEFAULT_ZERO_SETTLE_S = 10.0
DEFAULT_TELEMETRY_WARMUP_S = 1.0
DEFAULT_LOG_HZ = 20.0
MAX_PRESSURE_PSI = 10.0

# Physical Regulator 1 maps to DAC Channel "0", etc.
REGULATOR_CHANNELS = {regulator: str(regulator - 1) for regulator in range(1, 9)}
ALL_CHANNELS = list(REGULATOR_CHANNELS.values())
SEGMENT_REGULATORS = {1: (1, 2, 3, 4, 5), 2: (6,), 3: (7,), 4: (8,)}
SEGMENT_1_FILL_ORDER = (5, 4, 3, 2, 1)


def _send(sock: "zmq.Socket", payload: dict[str, Any], timeout_ms: int = 5000) -> dict:
    sock.send_json(payload)
    if not sock.poll(timeout_ms, zmq.POLLIN):
        raise TimeoutError(f"No regulator-server response after {timeout_ms} ms")
    response = sock.recv_json()
    status = response.get("status", "unknown")
    if status not in ("ok", "partial"):
        raise RuntimeError(f"Regulator server rejected {payload.get('cmd')}: {response}")
    if status == "partial":
        print(f"   Warning: partial regulator response: {response}")
    return response


class TelemetryStore:
    """Thread-safe latest pressure and rigid-body observations."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pressures: list[float] | None = None
        self.pressure_received_at: float | None = None
        self.rigid_bodies: dict[int, tuple[list[float], list[float], float]] = {}

    def update_pressures(self, values: list[float], received_at: float) -> None:
        with self._lock:
            self.pressures = values[:8]
            self.pressure_received_at = received_at

    def update_rigid_body(
        self, rb_id: int, position: list[float], quaternion: list[float], received_at: float
    ) -> None:
        with self._lock:
            self.rigid_bodies[rb_id] = (position[:3], quaternion[:4], received_at)

    def snapshot(self):
        with self._lock:
            pressures = None if self.pressures is None else list(self.pressures)
            bodies = {
                rb_id: (list(pos), list(quat), received_at)
                for rb_id, (pos, quat, received_at) in self.rigid_bodies.items()
            }
            return pressures, self.pressure_received_at, bodies


def parse_pressure_message(msg: dict[str, Any]) -> list[float] | None:
    """Return measured pressures for Regulators 1-8 from supported Pi formats."""
    try:
        if "sensors" in msg:
            sensors = msg["sensors"]
            return [float(sensors.get(str(index), 0.0)) for index in range(1, 9)]
        if "pressures" in msg:
            values = [float(value) for value in msg["pressures"]]
            return values[:8] if len(values) >= 8 else None
        if "channels" in msg:
            channels = msg["channels"]
            return [float(channels.get(str(index), 0.0)) for index in range(8)]
        if "s1" in msg:
            s1 = [float(value) for value in msg["s1"]]
            s1.extend([0.0] * max(0, 5 - len(s1)))
            return s1[:5] + [float(msg.get(key, 0.0)) for key in ("s2", "s3", "s4")]
    except (TypeError, ValueError):
        return None
    return None


class PressureSubscriber(threading.Thread):
    def __init__(self, host: str, port: int, telemetry: TelemetryStore, stop_event: threading.Event) -> None:
        super().__init__(daemon=True, name="pressure-subscriber")
        self.host, self.port = host, port
        self.telemetry, self.stop_event = telemetry, stop_event
        self._announced = False

    def run(self) -> None:
        context = zmq.Context()
        sock = context.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 250)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{self.port}")
        print(f"   Pressure telemetry: tcp://{self.host}:{self.port}")
        try:
            while not self.stop_event.is_set():
                try:
                    parts = sock.recv_multipart()
                    raw = parts[-1]
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    values = parse_pressure_message(json.loads(raw))
                    if values is None:
                        continue
                    self.telemetry.update_pressures(values, time.monotonic())
                    if not self._announced:
                        self._announced = True
                        print("   Receiving measured pressure telemetry (8 regulators).")
                except zmq.error.Again:
                    continue
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
        finally:
            sock.close()
            context.term()


class MocapSubscriber(threading.Thread):
    """Collect latest raw OptiTrack poses for rigid bodies 1, 2, and 3."""

    _NAME_TO_ID = {
        "rigidbody001": 1, "rigidbody002": 2, "rigidbody003": 3,
        "rigidbody1": 1, "rigidbody2": 2, "rigidbody3": 3,
        "rb001": 1, "rb002": 2, "rb003": 3,
        "rb1": 1, "rb2": 2, "rb3": 3,
    }

    def __init__(self, host: str, port: int, telemetry: TelemetryStore, stop_event: threading.Event) -> None:
        super().__init__(daemon=True, name="mocap-subscriber")
        self.host, self.port = host, port
        self.telemetry, self.stop_event = telemetry, stop_event
        self._seen: set[int] = set()
        self._announced = False

    @classmethod
    def body_id(cls, msg: dict[str, Any]) -> int | None:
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
    def parse(cls, msg: dict[str, Any]) -> tuple[int, list[float], list[float]] | None:
        rb_id = cls.body_id(msg)
        position, quaternion = msg.get("position"), msg.get("quaternion")
        if rb_id is None or not isinstance(position, (list, tuple)) or not isinstance(quaternion, (list, tuple)):
            return None
        if len(position) < 3 or len(quaternion) < 4:
            return None
        try:
            return rb_id, [float(v) for v in position[:3]], [float(v) for v in quaternion[:4]]
        except (TypeError, ValueError):
            return None

    def run(self) -> None:
        context = zmq.Context()
        sock = context.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 250)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{self.port}")
        print(f"   Motion capture: tcp://{self.host}:{self.port}")
        try:
            while not self.stop_event.is_set():
                try:
                    parts = sock.recv_multipart()
                    raw = parts[-1]
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    parsed = self.parse(json.loads(raw))
                    if parsed is None:
                        continue
                    rb_id, position, quaternion = parsed
                    self.telemetry.update_rigid_body(rb_id, position, quaternion, time.monotonic())
                    self._seen.add(rb_id)
                    if self._seen == {1, 2, 3} and not self._announced:
                        self._announced = True
                        print("   Receiving motion-capture data for rigid bodies 1, 2, and 3.")
                except zmq.error.Again:
                    continue
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
        finally:
            sock.close()
            context.term()


def csv_fieldnames() -> list[str]:
    fields = ["sample_id", "timestamp_s", "stage", "phase"]
    fields.extend(f"desired_regulator_{reg}_psi" for reg in range(1, 9))
    fields.extend(f"measured_regulator_{reg}_psi" for reg in range(1, 9))
    fields.append("pressure_sample_age_s")
    for rb_id in (1, 2, 3):
        fields.extend(
            f"rigid_body_{rb_id}_{name}"
            for name in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw", "sample_age_s")
        )
    return fields


class LivePressurePlot:
    """Interactive four-stage desired-versus-measured pressure dashboard."""

    COLORS = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c")

    def __init__(self) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError("matplotlib is required for the live pressure plot") from exc

        self.plt = plt
        self.plt.ion()
        self.figure, axes = self.plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
        self.axes = {stage: axes.flat[stage - 1] for stage in range(1, 5)}
        self.lines: dict[int, dict[int, tuple[Any, Any]]] = {}
        self.times: dict[int, list[float]] = {}
        self.desired: dict[int, dict[int, list[float]]] = {}
        self.measured: dict[int, dict[int, list[float]]] = {}
        self._last_refresh = 0.0
        for stage, axis in self.axes.items():
            axis.set_title(f"Stage {stage} — waiting")
            axis.set_xlabel("Experiment time (s)")
            axis.set_ylabel("Pressure (PSI)")
            axis.set_ylim(-0.5, 12.5)
            axis.grid(True, color="#d1d5db", linewidth=0.7, alpha=0.8)
        self.figure.suptitle("Soft-arm live pressure: desired (dashed) vs measured (solid)")
        self.figure.show()
        self._refresh(force=True)

    def start_stage(self, stage: int) -> None:
        axis = self.axes[stage]
        axis.clear()
        axis.set_title(f"Stage {stage}")
        axis.set_xlabel("Experiment time (s)")
        axis.set_ylabel("Pressure (PSI)")
        axis.set_ylim(-0.5, 12.5)
        axis.grid(True, color="#d1d5db", linewidth=0.7, alpha=0.8)
        self.times[stage] = []
        self.desired[stage] = {}
        self.measured[stage] = {}
        self.lines[stage] = {}
        for index, regulator in enumerate(SEGMENT_REGULATORS[stage]):
            color = self.COLORS[index % len(self.COLORS)]
            desired_line = axis.plot(
                [], [], color=color, linestyle="--", linewidth=1.5,
                alpha=0.8, label=f"R{regulator} desired",
            )[0]
            measured_line = axis.plot(
                [], [], color=color, linewidth=2.0, label=f"R{regulator} measured",
            )[0]
            self.lines[stage][regulator] = (desired_line, measured_line)
            self.desired[stage][regulator] = []
            self.measured[stage][regulator] = []
        axis.legend(ncol=2, fontsize=8, frameon=False)
        self._refresh(force=True)

    def update(
        self,
        stage: int,
        timestamp_s: float,
        desired: list[float],
        measured: list[float] | None,
    ) -> None:
        if not self.plt.fignum_exists(self.figure.number):
            return
        if stage not in self.lines:
            self.start_stage(stage)
        self.times[stage].append(timestamp_s)
        for regulator, (desired_line, measured_line) in self.lines[stage].items():
            self.desired[stage][regulator].append(desired[regulator - 1])
            value = float("nan") if measured is None else measured[regulator - 1]
            self.measured[stage][regulator].append(value)
            desired_line.set_data(self.times[stage], self.desired[stage][regulator])
            measured_line.set_data(self.times[stage], self.measured[stage][regulator])
        axis = self.axes[stage]
        axis.set_xlim(0.0, max(1.0, timestamp_s + 0.5))
        self._refresh()

    def _refresh(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_refresh < 0.10:
            return
        self._last_refresh = now
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        self.plt.pause(0.001)

    def finish(self) -> None:
        if not self.plt.fignum_exists(self.figure.number):
            return
        self._refresh(force=True)
        self.plt.ioff()
        print("Close the live pressure window to exit.")
        self.plt.show()


class CsvLogger:
    def __init__(
        self,
        path: Path,
        telemetry: TelemetryStore,
        live_plot: LivePressurePlot | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.telemetry, self.live_plot = path, telemetry, live_plot
        self._started_at, self._sample_id = time.monotonic(), 0
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=csv_fieldnames())
        self._writer.writeheader()
        self._file.flush()

    def write(self, stage: int, phase: str, desired: list[float]) -> None:
        now = time.monotonic()
        pressures, pressure_time, bodies = self.telemetry.snapshot()
        row: dict[str, Any] = {
            "sample_id": self._sample_id,
            "timestamp_s": f"{now - self._started_at:.6f}",
            "stage": stage,
            "phase": phase,
            "pressure_sample_age_s": "" if pressure_time is None else f"{now - pressure_time:.6f}",
        }
        for reg in range(1, 9):
            row[f"desired_regulator_{reg}_psi"] = f"{desired[reg - 1]:.6f}"
            row[f"measured_regulator_{reg}_psi"] = (
                "" if pressures is None else f"{pressures[reg - 1]:.6f}"
            )
        for rb_id in (1, 2, 3):
            pose = bodies.get(rb_id)
            values = [""] * 7 if pose is None else [f"{v:.9f}" for v in pose[0] + pose[1]]
            for name, value in zip(("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"), values):
                row[f"rigid_body_{rb_id}_{name}"] = value
            row[f"rigid_body_{rb_id}_sample_age_s"] = (
                "" if pose is None else f"{now - pose[2]:.6f}"
            )
        self._writer.writerow(row)
        self._file.flush()
        if self.live_plot is not None:
            self.live_plot.update(stage, now - self._started_at, desired, pressures)
        self._sample_id += 1

    def close(self) -> None:
        self._file.close()


class RegulatorController:
    def __init__(self, host: str, port: int, dry_run: bool) -> None:
        self.desired = [0.0] * 8
        self.dry_run = dry_run
        self._address = f"tcp://{host}:{port}"
        self._context: "zmq.Context | None" = None
        self._sock: "zmq.Socket | None" = None
        if not dry_run:
            self._context = zmq.Context()
            self._connect()

    def _connect(self) -> None:
        assert self._context is not None
        self._sock = self._context.socket(zmq.REQ)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self._address)

    def _reconnect(self) -> None:
        """Replace a REQ socket that may be unusable after a timeout."""
        if self._sock is not None:
            self._sock.close()
        self._connect()

    def zero_all(self) -> None:
        self.desired = [0.0] * 8
        if self.dry_run:
            return
        assert self._sock is not None
        try:
            _send(self._sock, {"cmd": "zero_all"})
        except (TimeoutError, RuntimeError, zmq.ZMQError) as exc:
            # A timed-out ZMQ REQ socket cannot send another request until it
            # receives a reply. Reconnect so the explicit eight-channel zero
            # still has a chance to put the robot in a safe state.
            print(f"   Warning: zero_all failed ({exc}); retrying with explicit 0 PSI commands.")
            self._reconnect()
            assert self._sock is not None
        _send(self._sock, {"cmd": "set_many", "values": {ch: 0.0 for ch in ALL_CHANNELS}})

    def set_regulator(self, regulator: int, psi: float) -> None:
        self.desired[regulator - 1] = psi
        self.reassert()

    def reassert(self) -> None:
        if self.dry_run:
            return
        assert self._sock is not None
        values = {REGULATOR_CHANNELS[reg]: self.desired[reg - 1] for reg in range(1, 9)}
        _send(self._sock, {"cmd": "set_many", "values": values})

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
        if self._context is not None:
            self._context.term()


def record_for(
    duration_s: float,
    stage: int,
    phase: str,
    controller: RegulatorController,
    logger: CsvLogger,
    stop_event: threading.Event,
    log_hz: float,
) -> None:
    """Record at a fixed rate and reassert all desired pressures once per second."""
    interval = 1.0 / log_hz
    deadline = time.monotonic() + duration_s
    next_sample = time.monotonic()
    next_reassert = next_sample + 1.0
    while not stop_event.is_set() and time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_sample:
            logger.write(stage, phase, controller.desired)
            next_sample += interval
        if now >= next_reassert:
            controller.reassert()
            next_reassert += 1.0
        delay = min(next_sample, next_reassert, deadline) - time.monotonic()
        if delay > 0:
            stop_event.wait(delay)


def zero_and_record(stage: int, controller: RegulatorController, logger: CsvLogger,
                    stop_event: threading.Event, args: argparse.Namespace) -> None:
    print(f"Stage {stage}: setting all regulators to 0 PSI.")
    controller.zero_all()
    record_for(args.zero_settle, stage, "zero_all", controller, logger, stop_event, args.log_hz)


def run_stage_1(controller: RegulatorController, logger: CsvLogger,
                stop_event: threading.Event, args: argparse.Namespace) -> None:
    zero_and_record(1, controller, logger, stop_event, args)
    for regulator in SEGMENT_1_FILL_ORDER:
        if stop_event.is_set():
            return
        controller.set_regulator(regulator, args.target_psi)
        phase = f"fill_segment_1_regulator_{regulator}"
        logger.write(1, phase, controller.desired)
        if regulator != SEGMENT_1_FILL_ORDER[-1]:
            print(f"   Segment 1: Regulator {regulator} -> {args.target_psi:.1f} PSI; "
                  f"waiting {args.pouch_interval:.1f} s before the next pouch.")
            record_for(args.pouch_interval, 1, phase,
                       controller, logger, stop_event, args.log_hz)
        else:
            print(f"   Segment 1: Regulator {regulator} -> {args.target_psi:.1f} PSI.")
    if not stop_event.is_set():
        print(f"   Segment 1: all five pouches filled; holding {args.hold_time:.1f} s.")
        record_for(args.hold_time, 1, "hold_segment_1_all_pouches",
                   controller, logger, stop_event, args.log_hz)


def run_single_regulator_stage(stage: int, controller: RegulatorController, logger: CsvLogger,
                               stop_event: threading.Event, args: argparse.Namespace) -> None:
    zero_and_record(stage, controller, logger, stop_event, args)
    if stop_event.is_set():
        return
    regulator = SEGMENT_REGULATORS[stage][0]
    print(f"   Segment {stage}: Regulator {regulator} -> {args.target_psi:.1f} PSI; "
          f"holding {args.hold_time:.1f} s.")
    controller.set_regulator(regulator, args.target_psi)
    record_for(args.hold_time, stage, f"hold_segment_{stage}",
               controller, logger, stop_event, args.log_hz)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run four finite soft-arm pressure stages and log pressure/mocap CSV data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Regulator Pi address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Regulator command port")
    parser.add_argument("--pressure-port", type=int, default=5556, help="Pressure telemetry port")
    parser.add_argument("--mocap-host", default=DEFAULT_MOCAP_HOST, help="OptiTrack publisher address")
    parser.add_argument("--mocap-port", type=int, default=DEFAULT_MOCAP_PORT, help="OptiTrack port")
    parser.add_argument("--target-psi", type=float, default=DEFAULT_TARGET_PSI)
    parser.add_argument("--pouch-interval", type=float, default=DEFAULT_POUCH_INTERVAL_S)
    parser.add_argument("--hold-time", type=float, default=DEFAULT_HOLD_S)
    parser.add_argument("--zero-settle", type=float, default=DEFAULT_ZERO_SETTLE_S)
    parser.add_argument("--telemetry-warmup", type=float, default=DEFAULT_TELEMETRY_WARMUP_S)
    parser.add_argument("--log-hz", type=float, default=DEFAULT_LOG_HZ)
    parser.add_argument("--stage", choices=("all", "1", "2", "3", "4"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo_experiments"))
    parser.add_argument("--no-live-plot", action="store_true", help="Disable live pressure plotting")
    parser.add_argument("--dry-run", action="store_true", help="Skip hardware connections")
    args = parser.parse_args(argv)
    if not 0.0 <= args.target_psi <= MAX_PRESSURE_PSI:
        parser.error(f"--target-psi must be between 0 and {MAX_PRESSURE_PSI} PSI")
    for name in ("pouch_interval", "hold_time", "zero_settle", "telemetry_warmup"):
        if getattr(args, name) < 0.0:
            parser.error(f"--{name.replace('_', '-')} cannot be negative")
    if args.log_hz <= 0.0:
        parser.error("--log-hz must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stop_event = threading.Event()

    def request_stop(_signum: int, _frame: Any) -> None:
        print("\nStop requested; zeroing all regulators before exit.")
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    telemetry = TelemetryStore()
    subscribers: list[threading.Thread] = []
    if not args.dry_run:
        subscribers = [
            PressureSubscriber(args.host, args.pressure_port, telemetry, stop_event),
            MocapSubscriber(args.mocap_host, args.mocap_port, telemetry, stop_event),
        ]
        for subscriber in subscribers:
            subscriber.start()

    controller = RegulatorController(args.host, args.port, args.dry_run)
    live_plot: LivePressurePlot | None = None
    if not args.no_live_plot:
        try:
            live_plot = LivePressurePlot()
        except RuntimeError as exc:
            print(f"WARNING: live pressure plot disabled: {exc}", file=sys.stderr)
    print(f"\nCSV output directory: {args.output_dir.resolve()}")
    print(f"Target: {args.target_psi:.1f} PSI | Logging: {args.log_hz:.1f} Hz")
    exit_code = 0
    output_paths: list[Path] = []
    try:
        # Connect the telemetry streams while the arm is safely held at zero.
        # This warmup is intentionally outside every experiment CSV so each
        # file starts at the beginning of its own stage.
        controller.zero_all()
        stop_event.wait(args.telemetry_warmup)
        stages = (1, 2, 3, 4) if args.stage == "all" else (int(args.stage),)
        for stage in stages:
            if stop_event.is_set():
                break
            output_path = args.output_dir / f"soft_arm_stage_{stage}_{run_id}.csv"
            if live_plot is not None:
                live_plot.start_stage(stage)
            logger = CsvLogger(output_path, telemetry, live_plot)
            output_paths.append(output_path)
            print(f"\nStarting Stage {stage}; timestamp_s reset to 0.0.")
            print(f"CSV: {output_path.resolve()}")
            try:
                if stage == 1:
                    run_stage_1(controller, logger, stop_event, args)
                else:
                    run_single_regulator_stage(stage, controller, logger, stop_event, args)
            finally:
                # End each stage as an independent experiment at zero pressure
                # and preserve that final state in the corresponding CSV.
                try:
                    controller.zero_all()
                    logger.write(stage, "final_zero_all", controller.desired)
                finally:
                    logger.close()
                print(f"Saved Stage {stage}: {output_path.resolve()}")
    except (TimeoutError, RuntimeError, zmq.ZMQError) as exc:
        exit_code = 1
        print(f"\nExperiment stopped because of a control error: {exc}", file=sys.stderr)
    finally:
        try:
            print("Final safety zero: setting every regulator to 0 PSI.")
            controller.zero_all()
        except Exception as exc:
            exit_code = 1
            print(f"WARNING: final zero command failed: {exc}", file=sys.stderr)
        stop_event.set()
        controller.close()
        for subscriber in subscribers:
            subscriber.join(timeout=1.0)

    if output_paths:
        print(f"Saved {len(output_paths)} experiment CSV file(s).")
    if live_plot is not None:
        live_plot.finish()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
