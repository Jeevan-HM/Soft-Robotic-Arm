"""Offline protocol and failure-path checks; no testbed connections are made."""

from collections import deque
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict
import importlib.util
import io
import json
import math
from pathlib import Path
import signal
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import run_experiments as runner


def settings(*extra):
    return runner.parse_args(list(extra))


def pose(rid, **extra):
    return {"id": rid, "position": [0.0, 1.0, 0.0], "quaternion": [0.0, 0.0, 0.0, 1.0], **extra}


def complete_feedback(telemetry, when=10.0, **metadata):
    telemetry.update("pressure", {"pressures": [0.0] * 8, **metadata}, when)
    for rid in (1, 2, 3):
        telemetry.update("mocap", pose(rid, **metadata), when)


class ProtocolTests(unittest.TestCase):
    def test_pilot_exercises_every_column_through_ten_and_records_recovery(self):
        phases = runner.build_protocol(settings())
        self.assertEqual(len(phases), 49)
        self.assertEqual(sum(p.duration_s for p in phases), 590)
        self.assertTrue(phases[0].verify_zero)
        for column in range(4):
            steps = [p for p in phases if p.family == "individual" and p.trial.endswith(f"S{column+1}")]
            self.assertEqual([p.base_psi[column] for p in steps], [0, 2, 4, 6, 8, 10, 8, 6, 4, 2, 0])
            self.assertTrue(all(all(value == 0 for i, value in enumerate(p.base_psi) if i != column) for p in steps))
        self.assertEqual(sum(p.verify_zero for p in phases), 5)
        self.assertTrue(phases[-1].verify_zero)

    def test_full_is_reproducible_has_test_splits_and_bounded_waveforms(self):
        args = settings("--protocol", "full")
        phases = runner.build_protocol(args)
        self.assertEqual([asdict(p) for p in phases], [asdict(p) for p in runner.build_protocol(args)])
        self.assertEqual(set(p.family for p in phases), set(runner.FAMILIES) | {"baseline", "recovery"})
        for phase in phases:
            if phase.family in runner.FAMILIES and phase.family != "validation":
                self.assertEqual(phase.split, "test_repeat" if phase.repeat == 3 else "calibration")
            if phase.family == "validation":
                self.assertEqual(phase.split, "test_trajectory")
            for sample in range(81):
                values = phase.command(phase.duration_s * sample / 80)
                self.assertTrue(all(-1e-12 <= value <= 10 + 1e-12 for value in values))

    def test_random_family_is_balanced_independent_and_leaves_other_inputs_alone(self):
        phases = runner.build_protocol(settings("--tests", "random", "--repeats", "1"))
        steps = [p for p in phases if p.family == "random"]
        self.assertEqual(len(steps), 30)
        for column in range(4):
            levels = [p.base_psi[column] for p in steps]
            self.assertEqual({v: levels.count(v) for v in set(levels)},
                             {10 * f: 5 for f in runner.RANDOM_FRACTIONS})
        self.assertTrue(any(p.base_psi[2] > 0 and p.base_psi[3] > 0 for p in steps))
        self.assertTrue(phases[-1].verify_zero)

        def without_random(items):
            return [asdict(p) for p in items if p.family != "random" and p.trial != "r1_random"
                    and not p.trial.endswith("_random")]
        full = runner.build_protocol(settings("--protocol", "full"))
        others = runner.build_protocol(settings(
            "--protocol", "full", "--tests", *[f for f in runner.FAMILIES if f != "random"]))
        self.assertEqual(without_random(full), without_random(others))

    def test_zero_report_names_only_offending_regulators(self):
        self.assertEqual(runner.above_zero((0, 0, 0, 1.31, -0.6, 0, 0, 0), 0.5),
                         "R4=1.31 psi, R5=-0.60 psi")

    def test_pressure_rate_uses_packet_arrivals(self):
        telemetry = runner.Telemetry()
        self.assertIsNone(telemetry.pressure_update_hz())
        for i in range(11):
            telemetry.update("pressure", {"pressures": [0.0] * 8}, 10 + i / 10)
        self.assertAlmostEqual(telemetry.pressure_update_hz(), 10.0)

    def test_opposing_pairs_preserve_total_pressure_and_only_vary_two_columns(self):
        phases = runner.build_protocol(settings("--protocol", "full", "--tests", "opposing"))
        for phase in phases:
            if phase.name == "differential_sine":
                self.assertEqual(sum(a != 0 for a in phase.amplitude_psi), 2)
                for t in (0, 0.3, 1.2, 2.5, 8.1):
                    self.assertAlmostEqual(sum(phase.command(t)), sum(phase.base_psi))

    def test_lower_ceiling_scales_every_test_family(self):
        phases = runner.build_protocol(settings("--protocol", "full", "--max-psi", "3"))
        for phase in phases:
            for index in range(21):
                self.assertTrue(all(-1e-12 <= value <= 3 + 1e-12 for value in phase.command(index / 20 * phase.duration_s)))

    def test_bad_limits_timing_and_mapping_are_rejected(self):
        invalid = [("--max-psi", "10.1"), ("--max-psi", "nan"), ("--dwell", "inf"),
                   ("--log-hz", "0"), ("--repeats", "0"), ("--port", "-1"),
                   ("--column-map", "0;1;2;2"), ("--column-map", "0;1;2;8"),
                   ("--column-map", "0;1;2"), ("--zero-stable", "31")]
        for argv in invalid:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                settings(*argv)
        with self.assertRaises(ValueError):
            runner.Phase("test", "test", "invalid", 1, "calibration", 1, (10, 0, 0, 0), (1, 0, 0, 0))

    def test_preview_writes_plan_without_instantiating_hardware(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(runner, "RegulatorClient", side_effect=AssertionError("Hardware accessed")), \
                    patch.object(runner, "TelemetryReceiver", side_effect=AssertionError("Hardware accessed")), \
                    redirect_stdout(io.StringIO()):
                result = runner.main(["--output-dir", temp, "--export-commands", "--command-hz", "1"])
            self.assertEqual(result, 0)
            folder = next(Path(temp).iterdir())
            self.assertEqual(json.loads((folder / "summary.json").read_text())["hardware_contacted"], False)
            self.assertFalse((folder / "samples.csv").exists())
            with (folder / "commands_preview.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 590)
            self.assertTrue(all(0 <= float(row[f"S{i}_psi"]) <= 10 for row in rows for i in range(1, 5)))


class TelemetryTests(unittest.TestCase):
    def test_pressure_formats_and_missing_values(self):
        expected = tuple(float(i) for i in range(8))
        packets = [{"sensors": {str(i+1): i for i in range(8)}},
                   {"channels": {str(i): i for i in range(8)}},
                   {"pressures": list(range(8))}, {"s1": list(range(5)), "s2": 5, "s3": 6, "s4": 7}]
        for packet in packets:
            self.assertEqual(runner.parse_pressures(packet), expected)
        for packet in ({"sensors": {"6": 1}}, {"pressures": [0] * 7},
                       {"pressures": [0] * 7 + [math.nan]}, {"s1": [0, 0], "s2": 0, "s3": 0, "s4": 0}):
            self.assertIsNone(runner.parse_pressures(packet))

    def test_names_override_inconsistent_numeric_ids(self):
        self.assertEqual(runner.body_id({"id": 0, "name": "RB 001"}), 1)
        self.assertEqual(runner.body_id({"id": 1, "name": "Rigid Body 003"}), 3)
        self.assertIsNone(runner.body_id({"id": 99, "name": "unrelated"}))

    def test_duplicate_and_out_of_order_source_frames_do_not_renew_freshness(self):
        telemetry = runner.Telemetry()
        complete_feedback(telemetry, frame_id=15, timestamp=123.4)
        complete_feedback(telemetry, when=10.4, frame_id=15, timestamp=123.4)
        complete_feedback(telemetry, when=10.5, frame_id=14, timestamp=123.3)
        self.assertEqual(telemetry.snapshot()[0].received_at, 10.0)
        with self.assertRaisesRegex(RuntimeError, "Stale pressure"):
            runner.check_feedback(telemetry.snapshot(), 10.6, 0.5)

    def test_invalid_tracking_with_missing_pose_invalidates_immediately(self):
        telemetry = runner.Telemetry()
        complete_feedback(telemetry)
        telemetry.update("mocap", {"id": 3, "tracking_valid": False}, 10.1)
        with self.assertRaisesRegex(RuntimeError, "invalid rigid body 3"):
            runner.check_feedback(telemetry.snapshot(), 10.1, 0.5)

    def test_invalid_numeric_samples_do_not_replace_good_data(self):
        telemetry = runner.Telemetry()
        complete_feedback(telemetry)
        telemetry.update("mocap", pose(3, position=[math.nan, 1, 0]), 10.4)
        telemetry.update("pressure", {"pressures": [math.inf] * 8}, 10.4)
        self.assertEqual(telemetry.snapshot()[0].received_at, 10)
        self.assertEqual(telemetry.snapshot()[1][3].received_at, 10)


TIMEOUT = object()


class FakeSocket:
    def __init__(self, context):
        self.context, self.response, self.closed = context, None, False

    def setsockopt(self, *_args):
        pass

    def connect(self, address):
        self.context.addresses.append(address)  # Record only. No network I/O.

    def send_json(self, payload):
        self.context.sent.append(payload)
        self.response = self.context.responses.popleft() if self.context.responses else {"status": "ok"}
        if self.context.on_send is not None:
            replacement = self.context.on_send(payload)
            if replacement is not None:
                self.response = replacement

    def poll(self, *_args):
        return self.response is not TIMEOUT

    def recv_json(self):
        return self.response

    def close(self, *_args):
        self.closed = True


class FakeContext:
    def __init__(self, responses=(), on_send=None):
        self.responses = deque(responses)
        self.sent, self.sockets, self.addresses = [], [], []
        self.on_send = on_send

    def socket(self, _kind):
        sock = FakeSocket(self)
        self.sockets.append(sock)
        return sock


class MemoryJournal:
    def __init__(self):
        self.events = []

    def write(self, event):
        self.events.append(event)


@unittest.skipUnless(importlib.util.find_spec("zmq"), "Live-transport checks need the project's pyzmq dependency")
class CommandTests(unittest.TestCase):
    def client(self, context=None, journal=None, *options):
        context = context or FakeContext()
        client = runner.RegulatorClient(settings(*options), journal or MemoryJournal(), 0.0, context=context)
        self.addCleanup(client.close)
        return client, context

    def test_all_five_s1_pouches_share_command_and_other_channels_remain_zero(self):
        client, context = self.client()
        client.set_columns((7, 0, 0, 0))
        self.assertEqual(context.sent[-1]["values"], {str(i): 7 if i < 5 else 0 for i in range(8)})
        client.set_columns((0, 2, 4, 10))
        self.assertEqual(context.sent[-1]["values"], {str(i): value for i, value in enumerate([0]*5 + [2, 4, 10])})

    def test_custom_map_does_not_leave_unused_channels_pressurized(self):
        client, context = self.client(None, None, "--column-map", "0;1;2;3")
        client.set_columns((1, 2, 3, 4))
        self.assertEqual(context.sent[-1]["values"], {str(i): value for i, value in enumerate([1, 2, 3, 4, 0, 0, 0, 0])})

    def test_out_of_range_and_nonfinite_commands_never_reach_transport(self):
        client, context = self.client()
        for values in ((11, 0, 0, 0), (-1, 0, 0, 0), (math.nan, 0, 0, 0), (math.inf, 0, 0, 0), (0, 0, 0)):
            with self.assertRaises(ValueError):
                client.set_columns(values)
        self.assertEqual(context.sent, [])

    def test_roundoff_at_a_lower_ceiling_is_normalized_without_allowing_overpressure(self):
        client, context = self.client(None, None, "--max-psi", "3")
        client.set_columns((3.0000000000000004, 0, 0, 0))
        self.assertEqual(context.sent[-1]["values"]["0"], 3.0)
        with self.assertRaises(ValueError):
            client.set_columns((3.001, 0, 0, 0))

    def test_partial_ack_is_a_failure_and_zero_uses_fresh_socket(self):
        context = FakeContext([{"status": "partial"}])
        client, _ = self.client(context)
        with self.assertRaisesRegex(RuntimeError, "not fully acknowledged"):
            client.set_columns((1, 2, 3, 4))
        self.assertEqual(client.desired, runner.ZERO)
        self.assertTrue(context.sockets[0].closed)
        client.zero_all()
        self.assertEqual(context.sent[-2]["cmd"], "zero_all")
        self.assertTrue(all(value == 0 for value in context.sent[-1]["values"].values()))

    def test_timeout_on_zero_still_attempts_explicit_zeros_on_fresh_socket(self):
        context = FakeContext([TIMEOUT])
        client, _ = self.client(context)
        with redirect_stderr(io.StringIO()):
            client.zero_all()
        self.assertEqual(len(context.sockets), 2)
        self.assertEqual(context.sent[-1]["cmd"], "set_many")
        self.assertEqual(client.desired, runner.ZERO)

    def test_disk_failure_blocks_positive_commands_but_not_emergency_zeros(self):
        class BrokenJournal:
            def write(self, _event):
                raise OSError("Disk full")
        client, context = self.client(None, BrokenJournal())
        with self.assertRaises(OSError):
            client.set_columns((3, 3, 3, 3))
        self.assertEqual(context.sent, [])
        client.zero_all()
        self.assertEqual(len(context.sent), 2)


@unittest.skipUnless(importlib.util.find_spec("zmq"), "Live-transport checks need the project's pyzmq dependency")
class SessionTests(unittest.TestCase):
    """Exercise the real session/cleanup loops with fake transport and native-style packets."""

    def run_session(self, *, dropout=False, interrupt=False, partial=False, residual_pressure=0.0):
        args = settings("--run", "--baseline", "0.02", "--recovery", "0.02", "--zero-stable", "0.005",
                        "--recovery-timeout", "0.10", "--warmup-timeout", "0.2", "--telemetry-timeout", "0.04",
                        "--command-hz", "100", "--log-hz", "1000")
        context, holder = FakeContext(), {}
        real_client = runner.RegulatorClient

        def make_client(*arguments):
            client = real_client(*arguments, context=context)
            holder["client"] = client
            return client

        def on_send(payload):
            if any(payload.get("values", {}).values()):
                holder["positive_sent"] = True
                if interrupt:
                    signal.raise_signal(signal.SIGINT)
                if partial:
                    return {"status": "partial"}
            return None
        context.on_send = on_send

        class GeneratedReceiver(threading.Thread):
            def __init__(self, _args, telemetry, _journal, _origin):
                super().__init__(daemon=True)
                self.telemetry = telemetry
                self.stop_event = threading.Event()

            def run(self):
                frame = 0
                while not self.stop_event.is_set():
                    frame += 1
                    when = time.monotonic()
                    desired = holder["client"].desired
                    values = [desired[0]] * 5 + list(desired[1:])
                    values = ([value + residual_pressure for value in values] if residual_pressure < 0 else
                              [max(value, residual_pressure) for value in values])
                    self.telemetry.update("pressure", {"pressures": values, "frame_id": frame}, when)
                    if not dropout or not holder.get("positive_sent"):
                        for rid in (1, 2, 3):
                            self.telemetry.update("mocap", pose(rid, frame_id=frame), when)
                    self.stop_event.wait(0.002)

        phases = [runner.Phase("baseline", "baseline", "zero", 0, "setup", 0.02, verify_zero=True),
                  runner.Phase("individual", "individual", "hold", 1, "calibration", 0.10, (2, 0, 0, 0)),
                  runner.Phase("recovery", "individual", "exhaust", 1, "calibration", 0.02, verify_zero=True)]
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch.object(runner, "RegulatorClient", side_effect=make_client), \
                    patch.object(runner, "TelemetryReceiver", GeneratedReceiver), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = runner.run_live(args, phases, directory)
            summary = json.loads((directory / "summary.json").read_text())
            with (directory / "samples.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            events = [json.loads(line) for line in (directory / "commands.jsonl").read_text().splitlines()]
        return code, summary, rows, context.sent, events

    def test_success_saves_measurements_and_verifies_exhaust(self):
        code, summary, rows, sent, _ = self.run_session()
        self.assertEqual(code, 0)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["completed_phases"], 3)
        self.assertTrue(summary["final_zero_acknowledged"])
        self.assertTrue(summary["exhaust_verified"])
        self.assertTrue(any(float(row["measured_regulator_1_psi"]) == 2 for row in rows))
        self.assertTrue(all(value == 0 for value in sent[-1]["values"].values()))
        self.assertEqual(rows[-1]["family"], "shutdown")

    def test_lost_mocap_aborts_but_still_records_pressure_exhaust(self):
        code, summary, rows, sent, _ = self.run_session(dropout=True)
        self.assertEqual(code, 1)
        self.assertIn("Stale rigid body", summary["error"])
        self.assertTrue(summary["exhaust_verified"])
        self.assertLess(summary["completed_phases"], 3)
        self.assertTrue(all(value == 0 for value in sent[-1]["values"].values()))
        self.assertEqual(rows[-1]["family"], "shutdown")

    def test_partial_command_aborts_and_preserves_failed_attempt(self):
        code, summary, _rows, sent, events = self.run_session(partial=True)
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "failed")
        self.assertTrue(summary["final_zero_acknowledged"])
        self.assertTrue(any(event["event"] == "failed" for event in events))
        self.assertEqual(sum(any(packet.get("values", {}).values()) for packet in sent), 1)
        self.assertTrue(all(value == 0 for value in sent[-1]["values"].values()))

    def test_sigint_stops_commands_and_runs_verified_cleanup(self):
        code, summary, _rows, sent, _events = self.run_session(interrupt=True)
        self.assertEqual(code, 130)
        self.assertEqual(summary["status"], "interrupted")
        self.assertTrue(summary["exhaust_verified"])
        self.assertTrue(all(value == 0 for value in sent[-1]["values"].values()))

    def test_failed_zero_verification_prevents_inflation(self):
        code, summary, _rows, sent, _events = self.run_session(residual_pressure=1.2)
        self.assertEqual(code, 1)
        self.assertIn("did not return to zero", summary["error"])
        self.assertFalse(summary["exhaust_verified"])
        self.assertFalse(any(any(packet.get("values", {}).values()) for packet in sent))

    def test_large_negative_sensor_offsets_are_not_treated_as_exhausted(self):
        code, summary, _rows, sent, _events = self.run_session(residual_pressure=-1.2)
        self.assertEqual(code, 1)
        self.assertIn("did not return to zero", summary["error"])
        self.assertFalse(summary["exhaust_verified"])
        self.assertFalse(any(any(packet.get("values", {}).values()) for packet in sent))


if __name__ == "__main__":
    unittest.main()
