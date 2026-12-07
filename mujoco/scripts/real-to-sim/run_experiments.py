#!/usr/bin/env python3
"""Collect four-column real-to-sim calibration experiments.

Defaults to an offline preview. Add --run to operate the arm. The approved
command ceiling is 10 psi; S1's five pouches are commanded together. Only the
live mode needs pyzmq. See the adjacent README.md for wiring and output details.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import signal
import sys
import threading
import time
from typing import Any


MAX_COMMAND_PSI = 10.0
ZERO = (0.0, 0.0, 0.0, 0.0)
# Zero-based DAC channels, verified against scripts/demo.py and the recent CSVs.
DEFAULT_COLUMN_MAP = ((0, 1, 2, 3, 4), (5,), (6,), (7,))
FAMILIES = ("individual", "common", "opposing", "dynamic", "drift", "random", "validation")
RANDOM_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)  # of the selected ceiling


def finite_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("A boolean is not a pressure or coordinate")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Values must be finite")
    return result


def column_map(value: str) -> tuple[tuple[int, ...], ...]:
    try:
        groups = tuple(tuple(int(ch) for ch in group.split(",")) for group in value.split(";"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use zero-based channels, e.g. '0,1,2,3,4;5;6;7'") from exc
    channels = [ch for group in groups for ch in group]
    if (len(groups) != 4 or any(not group for group in groups)
            or len(channels) != len(set(channels)) or any(ch not in range(8) for ch in channels)):
        raise argparse.ArgumentTypeError("Map four nonempty columns to distinct channels in 0..7")
    return groups


@dataclass(frozen=True)
class Phase:
    family: str
    trial: str
    name: str
    repeat: int
    split: str
    duration_s: float
    base_psi: tuple[float, ...] = ZERO
    amplitude_psi: tuple[float, ...] = ZERO
    frequency_hz: tuple[float, ...] = ZERO
    chirp_end_hz: float | None = None
    verify_zero: bool = False

    def __post_init__(self) -> None:
        if finite_float(self.duration_s) <= 0:
            raise ValueError("Phase duration must be positive")
        for values in (self.base_psi, self.amplitude_psi, self.frequency_hz):
            if len(values) != 4:
                raise ValueError("Each phase must describe all four columns")
            for value in values:
                finite_float(value)
        if any(f < 0 for f in self.frequency_hz):
            raise ValueError("Frequencies cannot be negative")
        if self.chirp_end_hz is not None and finite_float(self.chirp_end_hz) < 0:
            raise ValueError("Chirp frequency cannot be negative")
        if any(b - abs(a) < -1e-12 or b + abs(a) > MAX_COMMAND_PSI + 1e-12
               for b, a in zip(self.base_psi, self.amplitude_psi)):
            raise ValueError("The entire waveform must remain within 0..10 psi")
        if self.verify_zero and (self.base_psi != ZERO or self.amplitude_psi != ZERO):
            raise ValueError("A zero-verification phase must command zero")

    def command(self, elapsed_s: float) -> tuple[float, ...]:
        t = min(self.duration_s, max(0.0, finite_float(elapsed_s)))
        result = []
        for base, amplitude, frequency in zip(self.base_psi, self.amplitude_psi, self.frequency_hz):
            cycles = frequency * t
            if self.chirp_end_hz is not None:
                cycles += 0.5 * (self.chirp_end_hz - frequency) * t * t / self.duration_s
            result.append(base + amplitude * math.sin(2 * math.pi * cycles))
        return tuple(result)


def build_protocol(args: argparse.Namespace) -> list[Phase]:
    """Deterministic plan, with whole repeats and unseen trajectories reserved."""
    phases = [Phase("baseline", "baseline", "zero_baseline", 0, "setup",
                    args.baseline, verify_zero=True)]
    families = args.tests or ({"pilot": ("individual",), "full": FAMILIES,
                              "validation": ("validation",)}[args.protocol])
    rng = random.Random(args.seed)
    maximum = args.max_psi

    def recovery(trial: str, repeat: int, split: str) -> None:
        phases.append(Phase("recovery", trial, "zero_recovery", repeat, split,
                            args.recovery, verify_zero=True))

    for repeat in range(1, args.repeats + 1):
        split = ("pilot" if args.protocol == "pilot" else
                 "test_repeat" if args.repeats > 1 and repeat == args.repeats else "calibration")
        columns = list(range(4))
        rng.shuffle(columns)
        if "individual" in families:
            levels = (0, 2, 4, 6, 8, 10, 8, 6, 4, 2, 0)
            for col in columns:
                trial = f"r{repeat}_individual_S{col + 1}"
                for index, level in enumerate(levels):
                    command = [0.0] * 4
                    command[col] = maximum * level / 10
                    phases.append(Phase("individual", trial, f"step_{index:02d}_{command[col]:g}psi",
                                        repeat, split, args.dwell, tuple(command)))
                recovery(trial, repeat, split)
        if "common" in families:
            trial = f"r{repeat}_common"
            for fraction in (0.2, 0.5, 0.8):
                phases.append(Phase("common", trial, f"all_{fraction * maximum:g}psi", repeat,
                                    split, 2 * args.dwell, (fraction * maximum,) * 4))
            recovery(trial, repeat, split)
        if "opposing" in families:
            for pair in ((0, 2), (1, 3)):
                for fraction in (0.2, 0.5, 0.8):
                    trial = f"r{repeat}_opposing_S{pair[0]+1}_S{pair[1]+1}_bias{fraction * maximum:g}"
                    base = (fraction * maximum,) * 4
                    phases.append(Phase("opposing", trial, "baseline", repeat, split, args.dwell, base))
                    amplitude = [0.0] * 4
                    amplitude[pair[0]], amplitude[pair[1]] = 0.2 * maximum, -0.2 * maximum
                    phases.append(Phase("opposing", trial, "differential_sine", repeat, split,
                                        40.0, base, tuple(amplitude), (0.1,) * 4))
                    recovery(trial, repeat, split)
        if "dynamic" in families:
            for col in columns:
                trial = f"r{repeat}_dynamic_S{col+1}"
                base, amplitude = (0.5 * maximum,) * 4, [0.0] * 4
                amplitude[col] = 0.2 * maximum
                phases.append(Phase("dynamic", trial, "baseline", repeat, split, args.dwell, base))
                phases.append(Phase("dynamic", trial, "chirp_0.05_to_0.3Hz", repeat, split,
                                    args.dynamic_seconds, base, tuple(amplitude), (0.05,) * 4, 0.3))
                recovery(trial, repeat, split)
        if "drift" in families:
            for fraction in (0.4, 0.8):
                trial = f"r{repeat}_drift_{fraction * maximum:g}psi"
                phases.append(Phase("drift", trial, "long_hold", repeat, split, args.drift_seconds,
                                    (fraction * maximum,) * 4))
                recovery(trial, repeat, split)
        if "random" in families:
            # Independent multi-column levels for identification (including zero and
            # the ceiling). Each column visits every level equally often. A separate
            # generator leaves the other families' order and test inputs unchanged.
            fit_rng = random.Random(args.seed + 200000 + repeat)
            sequences = []
            for _ in range(4):
                levels = list(RANDOM_FRACTIONS) * 5
                fit_rng.shuffle(levels)
                sequences.append(levels)
            trial = f"r{repeat}_random"
            for index, fractions in enumerate(zip(*sequences)):
                phases.append(Phase("random", trial, f"random_fit_{index:02d}", repeat, split, 6.0,
                                    tuple(maximum * fraction for fraction in fractions)))
            recovery(trial, repeat, split)
        if "validation" in families:
            # A separate random generator keeps test inputs independent of fitting-trial order.
            test_rng = random.Random(args.seed + 100000 + repeat)
            trial = f"r{repeat}_validation"
            phases.append(Phase("validation", trial, "independent_sines", repeat, "test_trajectory",
                                120.0, (0.5 * maximum,) * 4, (0.3 * maximum,) * 4,
                                (0.075, 0.125, 0.175, 0.225)))
            for index in range(20):
                command = tuple(maximum * test_rng.choice((0.1, 0.3, 0.5, 0.7, 0.9)) for _ in range(4))
                phases.append(Phase("validation", trial, f"random_step_{index:02d}", repeat,
                                    "test_trajectory", 6.0, command))
            recovery(trial, repeat, "test_trajectory")
    return phases


def json_write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_plan(directory: Path, args: argparse.Namespace, phases: list[Phase]) -> None:
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    plan = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "live" if args.run else "dry_run", "settings": settings,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "units": {"pressure": "psi", "raw_mocap_position": "m", "quaternion_order": "xyzw"},
        "raw_mocap_frame": "OptiTrack Y-up; positions and orientations are not fitted or transformed",
        "clock": "All relative log times use the same local monotonic clock; source times are preserved separately",
        "column_channels_zero_based": args.column_map,
        "planned_duration_s": sum(p.duration_s for p in phases),
        "phases": [asdict(p) for p in phases],
    }
    json_write(directory / "protocol.json", plan)
    with (directory / "schedule.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["phase_index", "start_s", "end_s", "family", "trial", "phase", "repeat", "split", "verify_zero"]
        fields += [f"S{col}_{kind}_psi" for col in range(1, 5) for kind in ("min", "max")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        start = 0.0
        for index, phase in enumerate(phases):
            row = dict(phase_index=index, start_s=start, end_s=start + phase.duration_s,
                       family=phase.family, trial=phase.trial, phase=phase.name,
                       repeat=phase.repeat, split=phase.split, verify_zero=phase.verify_zero)
            for col, (base, amplitude) in enumerate(zip(phase.base_psi, phase.amplitude_psi), 1):
                row[f"S{col}_min_psi"], row[f"S{col}_max_psi"] = base - abs(amplitude), base + abs(amplitude)
            writer.writerow(row)
            start += phase.duration_s
    if args.export_commands:
        with (directory / "commands_preview.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["planned_time_s", "phase_index", "split", "S1_psi", "S2_psi", "S3_psi", "S4_psi"])
            start = 0.0
            for index, phase in enumerate(phases):
                for tick in range(math.ceil(phase.duration_s * args.command_hz)):
                    t = tick / args.command_hz
                    if t < phase.duration_s:
                        writer.writerow([f"{start+t:.6f}", index, phase.split, *phase.command(t)])
                start += phase.duration_s


def parse_pressures(msg: dict[str, Any]) -> tuple[float, ...] | None:
    """Reject incomplete/nonfinite packets instead of inventing zero readings."""
    try:
        if "sensors" in msg:
            values = [msg["sensors"][str(i)] for i in range(1, 9)]
        elif "pressures" in msg:
            values = msg["pressures"][:8]
        elif "channels" in msg:
            values = [msg["channels"][str(i)] for i in range(8)]
        elif "s1" in msg:
            if len(msg["s1"]) != 5:
                return None
            values = list(msg["s1"]) + [msg[key] for key in ("s2", "s3", "s4")]
        else:
            return None
        return tuple(finite_float(v) for v in values) if len(values) == 8 else None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def body_id(msg: dict[str, Any]) -> int | None:
    name = re.sub(r"[^a-z0-9]", "", str(msg.get("name", "")).lower())
    match = re.fullmatch(r"(?:rb|rigidbody)0*([123])", name)
    if match:
        return int(match.group(1))
    try:
        rid = int(msg.get("id", -1))
        return rid if rid in (1, 2, 3) else None
    except (TypeError, ValueError, OverflowError):
        return None


def source_metadata(msg: dict[str, Any]) -> tuple[Any, Any]:
    def first(keys: tuple[str, ...]) -> Any:
        for key in keys:
            value = msg.get(key)
            if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                if not isinstance(value, float) or math.isfinite(value):
                    return value
        return None
    return (first(("timestamp_s", "timestamp", "time_s", "time", "mocap_time_rel_s")),
            first(("frame_id", "frame_number", "frame", "sequence")))


@dataclass(frozen=True)
class Observation:
    values: tuple[float, ...]
    received_at: float
    sequence: int
    source_time: Any = None
    source_frame: Any = None
    valid: bool = True


class Telemetry:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pressure: Observation | None = None
        self.bodies: dict[int, Observation] = {}
        self.error: str | None = None
        self.sequence = 0
        self.pressure_count = 0
        self.pressure_first_at: float | None = None
        self.pressure_last_at: float | None = None

    def update(self, kind: str, msg: dict[str, Any], received_at: float) -> None:
        source_time, source_frame = source_metadata(msg)
        valid = True
        rid = None
        if kind == "pressure":
            values = parse_pressures(msg)
            if values is None:
                return
        else:
            rid = body_id(msg)
            if rid is None:
                return
            valid = all(msg.get(key, True) not in (False, 0, "false", "invalid")
                        for key in ("valid", "tracking_valid", "tracked"))
            values = ()
            if valid:
                try:
                    values = tuple(finite_float(v) for v in (*msg["position"], *msg["quaternion"]))
                    if len(msg["position"]) != 3 or len(msg["quaternion"]) != 4:
                        return
                    norm = math.sqrt(sum(v * v for v in values[3:]))
                    if not 0.5 <= norm <= 1.5:
                        return
                except (KeyError, TypeError, ValueError, OverflowError):
                    return
        with self.lock:
            old = self.pressure if rid is None else self.bodies.get(rid)
            if old is not None and valid and old.valid:
                if ((source_time is not None or source_frame is not None)
                        and (source_time, source_frame) == (old.source_time, old.source_frame)):
                    return  # Republished source frames do not renew freshness.
                for new, previous in ((source_time, old.source_time), (source_frame, old.source_frame)):
                    if isinstance(new, (int, float)) and isinstance(previous, (int, float)) and new < previous:
                        return
            self.sequence += 1
            observation = Observation(values, received_at, self.sequence, source_time, source_frame, valid)
            if rid is None:
                self.pressure = observation
                self.pressure_count += 1
                if self.pressure_first_at is None:
                    self.pressure_first_at = received_at
                self.pressure_last_at = received_at
            else:
                self.bodies[rid] = observation

    def pressure_update_hz(self) -> float | None:
        """Mean arrival rate of accepted pressure packets (not sensor bandwidth)."""
        with self.lock:
            if self.pressure_count < 2 or self.pressure_last_at <= self.pressure_first_at:
                return None
            return (self.pressure_count - 1) / (self.pressure_last_at - self.pressure_first_at)

    def snapshot(self) -> tuple[Observation | None, dict[int, Observation], str | None]:
        with self.lock:
            return self.pressure, dict(self.bodies), self.error


def check_feedback(snapshot: tuple, now: float, timeout: float) -> None:
    pressure, bodies, error = snapshot
    if error:
        raise RuntimeError(f"Telemetry collector failed: {error}")
    for label, sample in [("pressure", pressure)] + [(f"rigid body {rid}", bodies.get(rid)) for rid in (1, 2, 3)]:
        if sample is None or not sample.valid:
            raise RuntimeError(f"Missing or invalid {label} feedback")
        if now - sample.received_at > timeout:
            raise RuntimeError(f"Stale {label} feedback ({now - sample.received_at:.3f} s)")


class JsonLines:
    def __init__(self, path: Path) -> None:
        self.stream = path.open("w", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, value: Any) -> None:
        line = json.dumps(value, allow_nan=False)
        with self.lock:
            self.stream.write(line + "\n")
            self.stream.flush()

    def close(self) -> None:
        self.stream.close()


class TelemetryReceiver(threading.Thread):
    def __init__(self, args: argparse.Namespace, telemetry: Telemetry, journal: JsonLines, origin: float) -> None:
        super().__init__(daemon=True, name="real-to-sim-telemetry")
        self.args, self.telemetry, self.journal, self.origin = args, telemetry, journal, origin
        self.stop_event = threading.Event()

    def run(self) -> None:
        import zmq
        context, sockets = zmq.Context(), []
        try:
            poller = zmq.Poller()
            kinds = {}
            for kind, address in (("pressure", f"tcp://{self.args.host}:{self.args.pressure_port}"),
                                  ("mocap", f"tcp://{self.args.mocap_host}:{self.args.mocap_port}")):
                sock = context.socket(zmq.SUB)
                sockets.append(sock)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.RCVHWM, 10000)
                sock.setsockopt_string(zmq.SUBSCRIBE, "")
                sock.connect(address)
                poller.register(sock, zmq.POLLIN)
                kinds[sock] = kind
            while not self.stop_event.is_set():
                for sock, _events in poller.poll(50):
                    for _ in range(128):
                        try:
                            raw = sock.recv_multipart(zmq.NOBLOCK)[-1].decode("utf-8", errors="replace")
                        except zmq.Again:
                            break
                        received = time.monotonic()
                        self.journal.write({"kind": kinds[sock], "received_s": received - self.origin,
                                            "received_utc": datetime.now(timezone.utc).isoformat(), "raw": raw})
                        try:
                            msg = json.loads(raw)
                            if isinstance(msg, dict):
                                self.telemetry.update(kinds[sock], msg, received)
                        except (json.JSONDecodeError, TypeError, ValueError):
                            continue
        except Exception as exc:
            with self.telemetry.lock:
                self.telemetry.error = str(exc)
        finally:
            for sock in sockets:
                sock.close(0)
            context.term()


class RegulatorClient:
    """Strict acknowledgements, bounded commands, and fresh sockets after failure."""
    def __init__(self, args: argparse.Namespace, journal: JsonLines, origin: float, *, context=None) -> None:
        import zmq
        self.zmq, self.args, self.journal, self.origin = zmq, args, journal, origin
        self.context = context if context is not None else zmq.Context()
        self.owns_context = context is None
        self.socket = None
        self.desired = ZERO
        self.sequence = 0
        self.last_sent_at: float | None = None
        self.last_ack_at: float | None = None
        self._connect()

    def _connect(self) -> None:
        if self.socket is not None:
            self.socket.close(0)
        self.socket = self.context.socket(self.zmq.REQ)
        self.socket.setsockopt(self.zmq.LINGER, 0)
        self.socket.setsockopt(self.zmq.IMMEDIATE, 1)
        self.socket.setsockopt(self.zmq.SNDTIMEO, math.ceil(self.args.request_timeout * 1000))
        self.socket.connect(f"tcp://{self.args.host}:{self.args.port}")

    def _request(self, payload: dict, *, emergency: bool = False) -> None:
        self.sequence += 1
        sent = time.monotonic()
        event = {"sequence": self.sequence, "started_s": sent - self.origin, "request": payload}

        def record(value: dict) -> None:
            try:
                self.journal.write(value)
            except Exception:
                if not emergency:
                    raise

        # Persist the attempted setpoint before sending it, including requests with no reply.
        record({**event, "event": "attempt"})
        try:
            self.socket.send_json(payload)
            if not self.socket.poll(math.ceil(self.args.request_timeout * 1000), self.zmq.POLLIN):
                raise TimeoutError("Regulator server did not acknowledge the command")
            response = self.socket.recv_json()
            if not isinstance(response, dict) or response.get("status") != "ok":
                raise RuntimeError(f"Regulator command was not fully acknowledged: {response}")
            acknowledged = time.monotonic()
            record({**event, "event": "acknowledged", "acknowledged_s": acknowledged - self.origin,
                    "response": response})
            self.last_sent_at, self.last_ack_at = sent, acknowledged
        except Exception as exc:
            # A timed-out REQ socket cannot safely be reused for an emergency zero.
            self._connect()
            record({**event, "event": "failed", "error": str(exc), "finished_s": time.monotonic() - self.origin})
            raise

    def set_columns(self, values: tuple[float, ...]) -> None:
        values = tuple(finite_float(v) for v in values)
        ceiling = min(MAX_COMMAND_PSI, self.args.max_psi)
        if len(values) != 4 or any(v < -1e-12 or v > ceiling + 1e-12 for v in values):
            raise ValueError("Every column command must be within the selected 0..10 psi ceiling")
        # Remove arithmetic roundoff at the envelope; never clip an out-of-range request.
        values = tuple(min(ceiling, max(0.0, value)) for value in values)
        channels = {str(ch): 0.0 for ch in range(8)}
        for value, group in zip(values, self.args.column_map):
            for ch in group:
                channels[str(ch)] = value
        self._request({"cmd": "set_many", "values": channels})
        self.desired = values

    def zero_all(self) -> None:
        try:
            self._request({"cmd": "zero_all"}, emergency=True)
        except Exception as exc:
            print(f"Zero command failed ({exc}); trying explicit zeros on a fresh connection.", file=sys.stderr)
        # Explicit zeros are needed on this testbed even when zero_all succeeds.
        self._request({"cmd": "set_many", "values": {str(ch): 0.0 for ch in range(8)}}, emergency=True)
        self.desired = ZERO

    def close(self) -> None:
        self.socket.close(0)
        if self.owns_context:
            self.context.term()


class SampleLogger:
    def __init__(self, path: Path, args: argparse.Namespace, origin: float) -> None:
        self.args, self.origin, self.count = args, origin, 0
        self.last_write_at: float | None = None
        self.max_gap_s = 0.0
        fields = ["sample_id", "timestamp_s", "phase_index", "phase_time_s", "family", "trial", "phase",
                  "repeat", "split", "command_sequence", "command_sent_s", "command_ack_s"]
        fields += [f"desired_column_{i}_psi" for i in range(1, 5)]
        fields += [f"desired_regulator_{i}_psi" for i in range(1, 9)]
        fields += [f"measured_regulator_{i}_psi" for i in range(1, 9)]
        fields += ["pressure_sample_time_s", "pressure_sample_age_s", "pressure_sequence",
                   "pressure_source_time", "pressure_source_frame"]
        for rid in (1, 2, 3):
            fields += [f"rigid_body_{rid}_{name}" for name in
                       ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw", "sample_time_s",
                        "sample_age_s", "sequence", "source_time", "source_frame", "valid")]
        self.stream = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=fields)
        self.writer.writeheader()

    def write(self, index: int, phase: Phase, elapsed: float, client: RegulatorClient, snapshot: tuple) -> None:
        now = time.monotonic()
        pressure, bodies, _ = snapshot
        row = dict(sample_id=self.count, timestamp_s=now - self.origin, phase_index=index,
                   phase_time_s=elapsed, family=phase.family, trial=phase.trial, phase=phase.name,
                   repeat=phase.repeat, split=phase.split, command_sequence=client.sequence,
                   command_sent_s="" if client.last_sent_at is None else client.last_sent_at - self.origin,
                   command_ack_s="" if client.last_ack_at is None else client.last_ack_at - self.origin)
        desired_regulators = [0.0] * 8
        for col, (value, group) in enumerate(zip(client.desired, self.args.column_map), 1):
            row[f"desired_column_{col}_psi"] = value
            for ch in group:
                desired_regulators[ch] = value
        for i, value in enumerate(desired_regulators, 1):
            row[f"desired_regulator_{i}_psi"] = value
        if pressure is not None:
            for i, value in enumerate(pressure.values, 1):
                row[f"measured_regulator_{i}_psi"] = value
            self._observation_fields(row, "pressure", pressure, now)
        for rid, sample in bodies.items():
            prefix = f"rigid_body_{rid}"
            for name, value in zip(("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"), sample.values):
                row[f"{prefix}_{name}"] = value
            self._observation_fields(row, prefix, sample, now)
            row[f"{prefix}_valid"] = sample.valid
        self.writer.writerow(row)
        self.stream.flush()
        if self.last_write_at is not None:
            self.max_gap_s = max(self.max_gap_s, now - self.last_write_at)
        self.last_write_at, self.count = now, self.count + 1

    def _observation_fields(self, row: dict, prefix: str, sample: Observation, now: float) -> None:
        row[f"{prefix}_sample_time_s"] = sample.received_at - self.origin
        row[f"{prefix}_sample_age_s"] = now - sample.received_at
        row[f"{prefix}_sequence"] = sample.sequence
        row[f"{prefix}_source_time"] = "" if sample.source_time is None else sample.source_time
        row[f"{prefix}_source_frame"] = "" if sample.source_frame is None else sample.source_frame

    def close(self) -> None:
        self.stream.close()


def above_zero(values: tuple[float, ...], threshold: float) -> str:
    """Name the regulators whose readings are not within the zero band."""
    return ", ".join(f"R{i}={value:.2f} psi" for i, value in enumerate(values, 1)
                     if abs(value) > threshold)


def run_phase(index: int, phase: Phase, args: argparse.Namespace, client: RegulatorClient,
              telemetry: Telemetry, logger: SampleLogger, abort: threading.Event) -> None:
    if phase.verify_zero:
        client.zero_all()  # Never gate a zero command on healthy feedback.
    started = next_command = next_sample = time.monotonic()
    zero_since = None
    while True:
        if abort.is_set():
            raise InterruptedError("Stop requested")
        snapshot, now = telemetry.snapshot(), time.monotonic()
        check_feedback(snapshot, now, args.telemetry_timeout)
        if phase.verify_zero:
            if max(abs(value) for value in snapshot[0].values) <= args.zero_threshold:
                zero_since = now if zero_since is None else zero_since
            else:
                zero_since = None
        elapsed = now - started
        if elapsed >= phase.duration_s:
            if not phase.verify_zero or (zero_since is not None and now - zero_since >= args.zero_stable):
                return
            if elapsed >= phase.duration_s + args.recovery_timeout:
                raise RuntimeError(
                    "Measured pressures did not return to zero; stopping before the next trial"
                    f" (outside +/-{args.zero_threshold:g} psi: "
                    f"{above_zero(snapshot[0].values, args.zero_threshold) or 'none now, but not stable'})")
        if now >= next_command:
            command = phase.command(elapsed)
            if command != client.desired or client.last_sent_at is None or now - client.last_sent_at >= 1.0:
                client.set_columns(command)
            next_command = now + 1 / args.command_hz
        if time.monotonic() >= next_sample:
            # Blocking acknowledgements can create gaps; log actual time instead of backfilling samples.
            snapshot, now = telemetry.snapshot(), time.monotonic()
            check_feedback(snapshot, now, args.telemetry_timeout)
            logger.write(index, phase, now - started, client, snapshot)
            next_sample = now + 1 / args.log_hz
        abort.wait(max(0.0, min(next_command, next_sample, started + phase.duration_s
                              if elapsed < phase.duration_s else now + 0.02) - time.monotonic()))


def verify_exhaust(args: argparse.Namespace, client: RegulatorClient, telemetry: Telemetry,
                   logger: SampleLogger) -> bool:
    """Keep logging after the final zero, even following Ctrl-C or lost mocap."""
    started, zero_since = time.monotonic(), None
    phase = Phase("shutdown", "shutdown", "verify_exhaust", 0, "setup", args.recovery_timeout)
    while time.monotonic() - started < args.recovery_timeout:
        snapshot, now = telemetry.snapshot(), time.monotonic()
        pressure = snapshot[0]
        if pressure is None or now - pressure.received_at > args.telemetry_timeout or snapshot[2]:
            return False
        if pressure.received_at >= started and max(abs(value) for value in pressure.values) <= args.zero_threshold:
            zero_since = now if zero_since is None else zero_since
        else:
            zero_since = None
        logger.write(-1, phase, now - started, client, snapshot)
        if zero_since is not None and now - zero_since >= args.zero_stable:
            return True
        time.sleep(min(0.02, 1 / args.log_hz))
    return False


def run_live(args: argparse.Namespace, phases: list[Phase], directory: Path) -> int:
    origin, abort = time.monotonic(), threading.Event()
    telemetry = Telemetry()
    commands = raw = logger = client = receiver = None
    summary: dict[str, Any] = {"status": "starting", "hardware_contacted": True,
                               "started_utc": datetime.now(timezone.utc).isoformat(), "completed_phases": 0}
    previous_handlers = {}

    def stop(_signum, _frame) -> None:
        abort.set()

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, stop)
        commands = JsonLines(directory / "commands.jsonl")
        raw = JsonLines(directory / "telemetry.jsonl")
        logger = SampleLogger(directory / "samples.csv", args, origin)
        client = RegulatorClient(args, commands, origin)
        client.zero_all()
        receiver = TelemetryReceiver(args, telemetry, raw, origin)
        receiver.start()
        print("Waiting for fresh pressure readings and all three motion-capture bodies...")
        deadline = time.monotonic() + args.warmup_timeout
        while True:
            if abort.is_set():
                raise InterruptedError("Stop requested during warmup")
            try:
                check_feedback(telemetry.snapshot(), time.monotonic(), args.telemetry_timeout)
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
            abort.wait(0.02)
        offending = above_zero(telemetry.snapshot()[0].values, args.zero_threshold)
        if offending:
            print(f"Warning: before the zero baseline, {offending}. The run will stop unless these "
                  "fall. If a vented regulator stays high, check it with an independent gauge; "
                  "do not just raise --zero-threshold.", file=sys.stderr)
        last_trial = None
        for index, phase in enumerate(phases):
            if phase.trial != last_trial:
                print(f"[{index + 1}/{len(phases)}] {phase.trial} ({phase.split})", flush=True)
                last_trial = phase.trial
            commands.write({"event": "phase_started", "phase_index": index, "time_s": time.monotonic() - origin})
            run_phase(index, phase, args, client, telemetry, logger, abort)
            summary["completed_phases"] += 1
        summary["status"] = "completed"
    except (InterruptedError, KeyboardInterrupt) as exc:
        summary.update(status="interrupted", error=str(exc))
        print("Stopped; sending zero commands and recording exhaust.", file=sys.stderr)
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        print(f"Experiment stopped: {exc}", file=sys.stderr)
    finally:
        summary["final_zero_acknowledged"] = False
        summary["exhaust_verified"] = False
        if client is not None:
            try:
                client.zero_all()
                summary["final_zero_acknowledged"] = True
                if logger is not None and receiver is not None:
                    summary["exhaust_verified"] = verify_exhaust(args, client, telemetry, logger)
            except Exception as exc:
                summary["shutdown_error"] = str(exc)
                print(f"Final zero/exhaust could not be verified: {exc}", file=sys.stderr)
        if receiver is not None:
            receiver.stop_event.set()
            receiver.join(timeout=2.0)
        rate = telemetry.pressure_update_hz()
        summary["pressure_update_hz"] = rate
        if rate is not None and rate < 50:
            print(f"Warning: pressure packets arrived at {rate:.1f} Hz. Sealed-pouch PRC data "
                  "meant to match a 100 Hz study needs a faster Pi publisher.", file=sys.stderr)
        if client is not None:
            client.close()
        if logger is not None:
            summary.update(samples=logger.count, maximum_sample_gap_s=logger.max_gap_s)
            logger.close()
        for journal in (commands, raw):
            if journal is not None:
                journal.close()
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)
        summary.update(elapsed_s=time.monotonic() - origin, finished_utc=datetime.now(timezone.utc).isoformat())
        if summary["status"] == "completed" and not summary["exhaust_verified"]:
            summary.update(status="failed", error="Final measured exhaust could not be verified")
        json_write(directory / "summary.json", summary)
    if not summary["exhaust_verified"]:
        print("Exhaust was not verified. Check the arm and use the physical exhaust if needed.", file=sys.stderr)
    print(f"Session {summary['status']}. Data: {directory}")
    return 0 if summary["status"] == "completed" else 130 if summary["status"] == "interrupted" else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Send commands to the physical arm")
    mode.add_argument("--dry-run", action="store_true", help="Save the plan without connecting to hardware (default)")
    parser.add_argument("--protocol", choices=("pilot", "full", "validation"), default="pilot")
    parser.add_argument("--tests", nargs="+", choices=FAMILIES, help="Run only these test families")
    parser.add_argument("--repeats", type=int, help="Default: 1 for pilot, 3 otherwise")
    parser.add_argument("--max-psi", type=float, default=10.0, help="Command ceiling; may be lowered, never above 10")
    parser.add_argument("--dwell", type=float, default=10.0, help="Seconds per staircase level")
    parser.add_argument("--baseline", type=float, default=30.0, help="Minimum initial zero recording, seconds")
    parser.add_argument("--recovery", type=float, default=30.0, help="Minimum zero recording between trials, seconds")
    parser.add_argument("--dynamic-seconds", type=float, default=120.0)
    parser.add_argument("--drift-seconds", type=float, default=90.0)
    parser.add_argument("--command-hz", type=float, default=20.0, help="Waveform update rate; holds are reasserted at 1 Hz")
    parser.add_argument("--log-hz", type=float, default=100.0, help="Snapshot rate; native packets are also saved separately")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host", default="100.82.152.108", help="Regulator Pi")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--pressure-port", type=int, default=5556)
    parser.add_argument("--mocap-host", default="100.124.65.8")
    parser.add_argument("--mocap-port", type=int, default=5556)
    parser.add_argument("--column-map", type=column_map, default=DEFAULT_COLUMN_MAP,
                        help="Four groups of zero-based DAC channels, separated by semicolons")
    parser.add_argument("--warmup-timeout", type=float, default=10.0)
    parser.add_argument("--telemetry-timeout", type=float, default=0.5, help="Stop if any required feed is older, seconds")
    parser.add_argument("--request-timeout", type=float, default=0.5, help="Command acknowledgement timeout, seconds")
    parser.add_argument("--zero-threshold", type=float, default=0.5, help="Maximum measured pressure considered exhausted, psi")
    parser.add_argument("--zero-stable", type=float, default=1.0, help="Seconds of continuous exhausted feedback required")
    parser.add_argument("--recovery-timeout", type=float, default=30.0, help="Extra time allowed to verify exhaust, seconds")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "real_to_sim")
    parser.add_argument("--export-commands", action="store_true", help="Also export sampled planned commands to CSV")
    parser.add_argument("--notes", default="", help="Record arm, tubing, payload or setup notes in protocol.json")
    args = parser.parse_args(argv)
    if args.repeats is None:
        args.repeats = 1 if args.protocol == "pilot" else 3
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    for name in ("max_psi", "dwell", "baseline", "recovery", "dynamic_seconds", "drift_seconds", "command_hz",
                 "log_hz", "warmup_timeout", "telemetry_timeout", "request_timeout", "zero_threshold",
                 "zero_stable", "recovery_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.max_psi > MAX_COMMAND_PSI:
        parser.error("--max-psi cannot exceed the approved 10 psi command ceiling")
    if args.zero_threshold >= args.max_psi:
        parser.error("--zero-threshold must be below --max-psi")
    if args.command_hz > 100 or args.log_hz > 1000:
        parser.error("Command/log rates cannot exceed 100/1000 Hz")
    if args.zero_stable > args.recovery_timeout:
        parser.error("--recovery-timeout must allow --zero-stable seconds of exhaust feedback")
    for name in ("port", "pressure_port", "mocap_port"):
        if not 1 <= getattr(args, name) <= 65535:
            parser.error(f"--{name.replace('_', '-')} must be in 1..65535")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    phases = build_protocol(args)
    mode = "live" if args.run else "dry_run"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = args.output_dir.expanduser().resolve() / f"{args.protocol}_{mode}_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    save_plan(directory, args, phases)
    print(f"Four active columns, command ceiling {args.max_psi:g} psi.")
    for col, channels in enumerate(args.column_map, 1):
        print(f"  S{col}: physical regulator(s) {', '.join(str(ch + 1) for ch in channels)}")
    print(f"{args.protocol}: {len(phases)} phases, {sum(p.duration_s for p in phases) / 60:.1f} planned minutes.")
    print(f"Plan: {directory}")
    if not args.run:
        json_write(directory / "summary.json", {"status": "dry_run", "hardware_contacted": False})
        print("Offline preview complete. Add --run to collect the experiment on hardware.")
        return 0
    return run_live(args, phases, directory)


if __name__ == "__main__":
    raise SystemExit(main())
