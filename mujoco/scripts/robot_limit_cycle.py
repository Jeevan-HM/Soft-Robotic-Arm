"""
robot_limit_cycle.py: drive the whole arm periodically and record whether it
settles onto a repeatable closed orbit (a driven limit cycle).

Rig (8 regulators, 8 pressure sensors; channel = regulator - 1):
  regulators 1-5  Segment 1, pouches 1-5, one regulator and sensor each   channels 0-4
  regulator 6     Segment 2, one supply and one sensor for its 5 pouches  channel 5
  regulator 7     Segment 3                                                channel 6
  regulator 8     Segment 4                                                channel 7

Every channel is driven with
    s(t) = envelope(t) * [p_min + (p_max - p_min)/2 * (1 + wave(m 2 pi f t + phi))]
where each pattern sets, per channel, the phase phi and frequency multiple m
(or leaves the channel at 0 psi). Patterns (column azimuths assumed
S1 East, S2 North, S3 West, S4 South; the wiring check shows the real ones):

  line_S1 .. line_S4  one column alone (S1: all five pouches together)
  circle              S1 0, S2 90, S3 180, S4 270 deg: tip should circle
  circle_reverse      same, opposite direction (hysteresis check)
  figure_eight        S1/S3 push-pull at f, S2/S4 push-pull at 2f
  s1_wave             Segment 1 only, pouches 72 deg apart (travelling wave)
  all_in_phase        all 8 channels together

Optional perturbation (--perturb-at-cycle N): during cycle N, add
--perturb-psi to one segment for --perturb-s seconds ("pulse"), or freeze
every setpoint for --perturb-s seconds ("freeze"). A limit cycle should
return to the same orbit afterwards; the analysis measures how fast.

Steps:
  1  zero all, wait for live pressure and motion-capture data
  2  record 5 s at rest
  3  drive for --cycles cycles (amplitude ramps in over --ramp-s)
  4  ramp down, zero all, record 10 s of return to rest; then analyse

Tip-only (--tip-only): only rigid body 3 (the tip) must be tracked. The
motion-capture watchdog and the tip limit then use the tip's own position,
and the rigid_body_1/2 columns stay empty. Use it when the mount and base
markers are not tracked; any movement of the frame then counts as tip motion.

Log: one CSV per run in the November 8-regulator format (sample_id,
timestamp_s, stage, phase, desired/measured_regulator_1..8_psi, ...,
rigid_body_1..3), readable by soft_robotic_arm.robot_data.load_robot_trial,
plus a JSON with the settings.

Safety
  * Commands are clamped to 0..9 psi (hardware limit).
  * zero_all on connect, normal exit, Ctrl-C and any error.
  * Aborts (and zeroes) if the pressure feed is older than --max-pressure-age-s
    (default 1.5 s: on this rig messages sent every 0.1 s sometimes arrive up
    to 0.9 s late over Wi-Fi/Tailscale), motion
    capture is missing for more than 1 s, any sensor reads more than 1.5 psi
    above its command ceiling, or the tip moves more than --max-tip-mm from rest.
    The over-pressure check corrects each sensor's gain and offset first
    (--sensor-cal, default soft_robotic_arm/data/sensor_calibration_2026-12-04.json,
    fitted against the regulators); the log keeps the raw readings.
  * The Pi has no watchdog. If this script is SIGKILLed or the network drops
    for good, the arm stays pressurised: be ready to cut the air.

Usage (from mujoco/):
    .venv/bin/python scripts/robot_limit_cycle.py --wiring-check
    .venv/bin/python scripts/robot_limit_cycle.py --pattern circle --p-max 5
    .venv/bin/python scripts/robot_limit_cycle.py --pattern circle --p-max 5 --perturb-at-cycle 10
    .venv/bin/python scripts/robot_limit_cycle.py --pattern circle --p-max 5 --tip-only
    .venv/bin/python scripts/robot_limit_cycle.py --pattern figure_eight --dry-run    # print the plan only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

HARD_MAX_PSI = 9.0
DEFAULT_SENSOR_CAL = HERE.parent / "soft_robotic_arm" / "data" / "sensor_calibration_2026-12-04.json"
DEFAULT_HOST = "100.82.152.108"      # Pi regulator server
DEFAULT_CMD_PORT = 5555
DEFAULT_PRESSURE_PORT = 5556
DEFAULT_MOCAP_HOST = "100.124.65.8"  # OptiTrack publisher
DEFAULT_MOCAP_PORT = 5556
BASELINE_S, RAMP_DOWN_S, REST_S = 5.0, 3.0, 10.0   # phase durations, s

CHANNEL_NAMES = ("S1 pouch 1", "S1 pouch 2", "S1 pouch 3", "S1 pouch 4", "S1 pouch 5", "S2", "S3", "S4")
SEGMENT_CHANNELS = {1: [0, 1, 2, 3, 4], 2: [5], 3: [6], 4: [7]}   # logical channel indices
EXPECTED_BEND = {1: "East, +X", 2: "North, +Y", 3: "West, -X", 4: "South, -Y"}


def _segments(**phase):
    """Per logical channel (phase_deg, freq_multiple) or None; keys s1..s4, values (phi, m)."""
    out = [None] * 8
    for key, spec in phase.items():
        for ch in SEGMENT_CHANNELS[int(key[1])]:
            out[ch] = spec
    return out


PATTERNS = {
    "line_S1": _segments(s1=(0, 1)),
    "line_S2": _segments(s2=(0, 1)),
    "line_S3": _segments(s3=(0, 1)),
    "line_S4": _segments(s4=(0, 1)),
    "circle": _segments(s1=(0, 1), s2=(90, 1), s3=(180, 1), s4=(270, 1)),
    "circle_reverse": _segments(s1=(0, 1), s2=(270, 1), s3=(180, 1), s4=(90, 1)),
    "figure_eight": _segments(s1=(0, 1), s3=(180, 1), s2=(0, 2), s4=(180, 2)),
    "s1_wave": [(72 * i, 1) for i in range(5)] + [None, None, None],
    "all_in_phase": [(0, 1)] * 8,
}

HEADER = (["sample_id", "timestamp_s", "stage", "phase"]
          + [f"desired_regulator_{i}_psi" for i in range(1, 9)]
          + [f"measured_regulator_{i}_psi" for i in range(1, 9)]
          + ["pressure_sample_age_s"]
          + [f"rigid_body_{j}_{a}" for j in (1, 2, 3)
             for a in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw", "sample_age_s")])


class Abort(RuntimeError):
    pass


def load_sensor_cal(path):
    """(gain, offset) arrays for the 8 sensors; identity where missing or marked invalid."""
    gain, offset = np.ones(8), np.zeros(8)
    if path is None:
        return gain, offset
    for c in json.loads(Path(path).read_text())["channels"]:
        if c.get("valid", True):
            gain[c["regulator"] - 1], offset[c["regulator"] - 1] = c["gain"], c["offset_psi"]
    return gain, offset


def tip_frame(mocap, max_age_s=0.3):
    """{3: (pos, quat, stamp)} from a MocapSubscriber when only the tip is needed, else None."""
    with mocap._lock:
        pose = mocap._poses.get(3)
    if pose is None or time.monotonic() - pose[2] > max_age_s:
        return None
    return {3: (pose[0].copy(), pose[1].copy(), pose[2])}


def waveform(pattern, p_max, t, frequency, ramp_s, p_min=0.0, wave="sine"):
    """Setpoints (psi) for the 8 logical channels [S1 pouch 1-5, S2, S3, S4] at time t."""
    envelope = min(1.0, t / ramp_s) if ramp_s > 0 else 1.0
    out = []
    for spec in PATTERNS[pattern]:
        if spec is None:
            out.append(0.0)
            continue
        phi, m = spec
        y = 2 * math.pi * frequency * m * t + math.radians(phi)
        w = 2 / math.pi * math.asin(math.sin(y)) if wave == "triangle" else math.sin(y)
        out.append(envelope * (p_min + (p_max - p_min) / 2 * (1 + w)))
    return [min(max(v, 0.0), p_max, HARD_MAX_PSI) for v in out]


def load_trajectory(path):
    """Setpoint file for --trajectory: CSV with header t_s,reg1..reg8 (psi, regulator order
    S1 pouch 1-5, S2, S3, S4), t_s starting at 0 and strictly increasing. Played back with
    linear interpolation at the run rate."""
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape[1] != 9:
        raise ValueError(f"{path}: expected 9 columns (t_s, reg1..reg8), got {rows.shape[1]}")
    t, sp = rows[:, 0], rows[:, 1:]
    if not np.isfinite(rows).all():
        raise ValueError(f"{path}: non-finite values")
    if abs(t[0]) > 1e-9 or np.any(np.diff(t) <= 0):
        raise ValueError(f"{path}: t_s must start at 0 and increase strictly")
    if sp.min() < 0 or sp.max() > HARD_MAX_PSI:
        raise ValueError(f"{path}: setpoints must be within 0..{HARD_MAX_PSI:g} psi")
    return t, sp


def trajectory_at(traj, t):
    tt, sp = traj
    return [float(np.interp(t, tt, sp[:, j])) for j in range(8)]


class Regulators:
    """REQ/REP client that survives a timeout by reopening its socket."""

    def __init__(self, address, timeout_ms=1000, retries=3):
        import zmq
        self.zmq, self.address, self.timeout_ms, self.max_retries = zmq, address, timeout_ms, retries
        self.ctx = zmq.Context.instance()
        self.sent = []          # (monotonic, payload) for the record and tests
        self._open()

    def _open(self):
        self.sock = self.ctx.socket(self.zmq.REQ)
        self.sock.setsockopt(self.zmq.LINGER, 0)
        self.sock.connect(self.address)

    def send(self, payload, timeout_ms=None):
        """Send; on no reply, reopen the socket and resend up to max_retries times, 2 s each.

        Resending is safe: every command sets absolute pressures."""
        waits = [timeout_ms or self.timeout_ms] + [max(2000, timeout_ms or 0)] * self.max_retries
        for attempt, wait in enumerate(waits):
            self.sent.append((time.monotonic(), payload))
            self.sock.send_json(payload)
            if self.sock.poll(wait, self.zmq.POLLIN):
                break
            self.sock.close()
            self._open()
            if attempt == len(waits) - 1:
                raise Abort(f"regulator server did not answer {payload.get('cmd')} after {len(waits)} tries "
                            "(network or Pi down?)")
            self.retries = getattr(self, "retries", 0) + 1
        reply = self.sock.recv_json()
        if reply.get("status") not in ("ok", "partial"):
            raise Abort(f"regulator server error: {reply}")
        return reply

    def set_channels(self, values):
        for ch, v in values.items():
            if not 0.0 <= v <= HARD_MAX_PSI:
                raise Abort(f"refusing {v:.2f} psi on channel {ch}")
        return self.send({"cmd": "set_many", "values": {str(ch): round(float(v), 3) for ch, v in values.items()}})

    def zero_all(self, attempts=3):
        for _ in range(attempts):
            try:
                self.send({"cmd": "zero_all"}, timeout_ms=3000)
                return True
            except Abort:
                continue
        return False

    def close(self):
        self.sock.close()


class Recorder:
    def __init__(self, path, stage):
        self.path, self.stage = path, stage
        self.stream = path.open("w", newline="")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(HEADER)
        self.sample = 0
        self.t0 = time.monotonic()

    def row(self, phase, desired, pressures, pressure_age, frame):
        now = time.monotonic()
        p = list(pressures) if pressures is not None else [float("nan")] * 8
        bodies = []
        for j in (1, 2, 3):
            if frame is None or j not in frame:
                bodies += [""] * 8
            else:
                pos, quat, stamp = frame[j]
                bodies += [f"{v:.9f}" for v in pos] + [f"{v:.9f}" for v in quat] + [f"{now - stamp:.6f}"]
        self.writer.writerow([self.sample, f"{now - self.t0:.6f}", self.stage, phase]
                             + [f"{v:.6f}" for v in desired] + [f"{v:.6f}" for v in p]
                             + [f"{pressure_age:.6f}"] + bodies)
        self.sample += 1

    def close(self):
        self.stream.close()


class Session:
    """Holds the live feeds and runs every phase with the safety checks."""

    def __init__(self, args, regulators, pressures, mocap, recorder):
        self.a, self.reg, self.pressures, self.mocap, self.rec = args, regulators, pressures, mocap, recorder
        self.rest_tip = None
        self.mocap_missing_since = None
        self.last_tip_raw, self.tip_changed_at = None, time.monotonic()
        self.desired = [0.0] * 8
        self.overruns = 0
        self.cal_gain, self.cal_offset = load_sensor_cal(args.sensor_cal)

    # -- feeds and watchdogs ------------------------------------------------
    def read(self):
        packet = self.pressures.get()
        if packet is None:
            raise Abort("no pressure data")
        values, stamp = packet
        return np.asarray(values, float)[:8], time.monotonic() - stamp, self.frame()

    def frame(self):
        return tip_frame(self.mocap) if self.a.tip_only else self.mocap.get_frame(0.3)

    def tip_mm(self, frame):
        tip = np.asarray(frame[3][0])
        if not self.a.tip_only:
            tip = tip - np.asarray(frame[2][0])
        return tip * self.a.mocap_scale_to_mm

    def check(self, values, p_age, frame):
        a = self.a
        if p_age > a.max_pressure_age_s:
            raise Abort(f"pressure feed stale for {p_age:.2f} s (limit {a.max_pressure_age_s:g} s)")
        now = time.monotonic()
        if frame is None:
            self.mocap_missing_since = self.mocap_missing_since or now
            if now - self.mocap_missing_since > 1.0:
                raise Abort("motion capture missing for more than 1 s")
        else:
            self.mocap_missing_since = None
            raw = np.asarray(frame[3][0])
            if self.last_tip_raw is None or not np.array_equal(raw, self.last_tip_raw):
                self.last_tip_raw, self.tip_changed_at = raw.copy(), now
            elif now - self.tip_changed_at > 1.0:
                raise Abort("motion capture frozen: tip position identical for over 1 s "
                            "(Motive lost the tip? check the cameras and markers)")
            if self.rest_tip is not None:
                excursion = float(np.linalg.norm(self.tip_mm(frame) - self.rest_tip))
                if excursion > a.max_tip_mm:
                    raise Abort(f"tip moved {excursion:.0f} mm from rest (limit {a.max_tip_mm:g} mm)")
        true = (values - self.cal_offset) / self.cal_gain
        if np.nanmax(true) > a.p_max + 1.5:
            ch = int(np.nanargmax(true))
            raise Abort(f"{CHANNEL_NAMES[ch]} at {true[ch]:.2f} psi (sensor {values[ch]:.2f}) > p_max + 1.5")

    def send(self, setpoints):
        self.reg.set_channels({ch: v for ch, v in zip(self.a.channels, setpoints)})
        self.desired = list(setpoints)

    def step(self, phase):
        values, p_age, frame = self.read()
        self.check(values, p_age, frame)
        self.rec.row(phase, self.desired, values, p_age, frame)
        return values

    def log_for(self, seconds, phase):
        """Hold the current setpoints and log at the run rate."""
        period = 1.0 / self.a.rate
        start = time.monotonic()
        k = 0
        values = None
        while time.monotonic() - start < seconds:
            values = self.step(phase)
            k += 1
            delay = start + k * period - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        return values

    # -- phases -------------------------------------------------------------
    def wait_for_feeds(self, timeout_s=10.0):
        start = time.monotonic()
        while time.monotonic() - start < timeout_s:
            if self.pressures.get() is not None and self.frame() is not None:
                return
            time.sleep(0.1)
        what = "the tip (rigid body 3)" if self.a.tip_only else "all three rigid bodies"
        raise Abort(f"no pressure data and/or no motion capture of {what} within 10 s")

    def perturbed(self, t, setpoints, frozen):
        """Apply the optional perturbation. Returns (setpoints, phase, frozen)."""
        a = self.a
        if a.perturb_at_cycle is None:
            return setpoints, "drive", None
        t0 = (a.perturb_at_cycle - 1) / a.frequency + a.perturb_offset * (1 / a.frequency)
        if not t0 <= t < t0 + a.perturb_s:
            return setpoints, "drive", None
        if a.perturb == "freeze":
            frozen = frozen or list(setpoints)
            return frozen, "perturb", frozen
        bumped = list(setpoints)
        for ch in SEGMENT_CHANNELS[a.perturb_segment]:
            bumped[ch] = min(bumped[ch] + a.perturb_psi, a.p_max)
        return bumped, "perturb", None

    def run(self):
        a = self.a
        print("1  zero_all, waiting for live data ...")
        self.reg.zero_all()
        self.wait_for_feeds()
        values, _, _ = self.read()
        print(f"   first pressure packet (S1 pouches 1-5, S2, S3, S4): {np.round(values, 2)}")
        print(f"2  recording {BASELINE_S:g} s at rest")
        self.log_for(BASELINE_S, "baseline")
        frames = [self.frame() for _ in range(5)]
        self.rest_tip = np.median([self.tip_mm(f) for f in frames if f is not None], axis=0)

        duration = a.duration
        if a.traj is not None:
            print(f"3  playing trajectory {a.trajectory.name}, 0..{a.p_max:g} psi ({duration:.0f} s)")
        else:
            print(f"3  driving {a.pattern} at {a.frequency:g} Hz, {a.p_min:g}..{a.p_max:g} psi, "
                  f"{a.cycles} cycles ({duration:.0f} s)")
        period = 1.0 / a.rate
        start = time.monotonic()
        k, frozen, last_print = 0, None, -1
        while True:
            t = time.monotonic() - start
            if t >= duration:
                break
            if a.traj is not None:
                target = [min(max(v, 0.0), a.p_max, HARD_MAX_PSI) for v in trajectory_at(a.traj, t)]
            else:
                target = waveform(a.pattern, a.p_max, t, a.frequency, a.ramp_s, a.p_min, a.wave)
            target, phase, frozen = self.perturbed(t, target, frozen)
            self.send(target)
            values = self.step(phase)
            k += 1
            if int(t) % 10 == 0 and int(t) != last_print:
                last_print = int(t)
                print(f"   t={t:5.0f} s  cmd={np.round(self.desired, 1)}  meas={np.round(values, 1)}  {phase}")
            delay = start + k * period - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:
                self.overruns += 1

        print(f"4  ramping down, then {REST_S:g} s at rest")
        last = list(self.desired)
        steps = max(1, int(RAMP_DOWN_S * a.rate))
        for i in range(steps, -1, -1):
            self.send([v * i / steps for v in last])
            self.step("ramp_down")
            time.sleep(period)
        self.reg.zero_all()
        self.desired = [0.0] * 8
        self.log_for(REST_S, "rest")


def confirm(args, question):
    if args.assume_yes:
        print(f"   {question} [assumed yes]")
        return
    answer = input(f"   {question} [y/N] ").strip().lower()
    if answer not in ("y", "yes"):
        raise Abort("stopped by operator")


def parse_channels(text):
    return [int(c) for c in text.split(",") if c.strip()]


def wiring_check(args, reg, pressures=None, pulse_psi=2.0, hold_s=3.0, vent_s=3.0):
    """Pulse each regulator alone and report which pressure sensor rose.

    Watch the arm too: it tells you each column's real bend direction.
    """
    print(f"Wiring check: {pulse_psi:g} psi on one channel at a time for {hold_s:g} s.")
    reg.zero_all()
    time.sleep(vent_s)
    rows = []
    for logical, ch in enumerate(args.channels):
        seg = 1 if logical < 5 else logical - 3
        confirm(args, f"pulse channel {ch} = regulator {logical + 1}, {CHANNEL_NAMES[logical]} "
                      f"(assumed bend {EXPECTED_BEND[seg]})?")
        before = pressures.get()[0] if pressures and pressures.get() else None
        reg.set_channels({ch: pulse_psi})
        time.sleep(hold_s)
        after = pressures.get()[0] if pressures and pressures.get() else None
        reg.zero_all()
        if before is not None and after is not None:
            rise = np.asarray(after)[:8] - np.asarray(before)[:8]
            top = int(np.nanargmax(rise))
            ok = top == logical and rise[top] > 0.5 * pulse_psi
            rows.append((ch, CHANNEL_NAMES[logical], CHANNEL_NAMES[top], float(rise[top]), ok))
            print(f"   channel {ch}: largest rise on {CHANNEL_NAMES[top]} (+{rise[top]:.2f} psi)  "
                  + ("OK" if ok else f"MISMATCH: expected {CHANNEL_NAMES[logical]}"))
        else:
            print(f"   channel {ch}: no pressure feed, check by eye")
        time.sleep(vent_s)
    bad = [r for r in rows if not r[4]]
    if rows and not bad:
        print("All channels and sensors match the expected layout. Note the bend direction of each column.")
    elif bad:
        print("Fix the mapping (--channels) or the sensor order before a run.")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pattern", choices=list(PATTERNS), default="circle")
    p.add_argument("--p-min", type=float, default=0.0, help="trough pressure, psi")
    p.add_argument("--p-max", type=float, default=5.0, help=f"peak pressure, psi (max {HARD_MAX_PSI:g})")
    p.add_argument("--wave", choices=("sine", "triangle"), default="sine")
    p.add_argument("--trajectory", type=Path,
                   help="play this setpoint CSV (t_s,reg1..reg8 psi) instead of a periodic pattern")
    p.add_argument("--frequency", type=float, default=0.1, help="base drive frequency, Hz")
    p.add_argument("--cycles", type=int, default=20)
    p.add_argument("--ramp-s", type=float, default=10.0, help="amplitude ramp-in, s")
    p.add_argument("--perturb-at-cycle", type=int, help="perturb during this cycle (1-based); off by default")
    p.add_argument("--perturb", choices=("pulse", "freeze"), default="pulse")
    p.add_argument("--perturb-segment", type=int, choices=(1, 2, 3, 4), default=3, help="segment the pulse hits")
    p.add_argument("--perturb-psi", type=float, default=2.0)
    p.add_argument("--perturb-s", type=float, default=2.0, help="perturbation length, s")
    p.add_argument("--perturb-offset", type=float, default=0.25, help="start, as a fraction into the cycle")
    p.add_argument("--channels", type=parse_channels, default=list(range(8)),
                   help="hardware channel for regulators 1..8 (S1 pouches 1-5, S2, S3, S4)")
    p.add_argument("--rate", type=float, default=50.0, help="command and log rate, Hz")
    p.add_argument("--max-tip-mm", type=float, default=100.0)
    p.add_argument("--cmd-retries", type=int, default=3,
                   help="resends (2 s each) of an unanswered regulator command before aborting")
    p.add_argument("--max-pressure-age-s", type=float, default=1.5,
                   help="abort if the newest pressure reading is older than this")
    p.add_argument("--sensor-cal", type=Path, default=DEFAULT_SENSOR_CAL if DEFAULT_SENSOR_CAL.exists() else None,
                   help="per-sensor gain/offset JSON for the over-pressure check")
    p.add_argument("--no-sensor-cal", dest="sensor_cal", action="store_const", const=None,
                   help="check raw sensor readings instead")
    p.add_argument("--tip-only", action="store_true",
                   help="track only rigid body 3 (tip); mount and base markers not needed")
    p.add_argument("--mocap-scale-to-mm", type=float, default=1000.0, help="1000 if OptiTrack sends metres")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--cmd-port", type=int, default=DEFAULT_CMD_PORT)
    p.add_argument("--pressure-port", type=int, default=DEFAULT_PRESSURE_PORT)
    p.add_argument("--mocap-host", default=DEFAULT_MOCAP_HOST)
    p.add_argument("--mocap-port", type=int, default=DEFAULT_MOCAP_PORT)
    p.add_argument("--output-dir", type=Path, default=HERE.parent / "data" / "limit_cycle_runs")
    p.add_argument("--wiring-check", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the plan and command preview; no network")
    p.add_argument("--assume-yes", action="store_true", help="answer yes to prompts (tests only)")
    p.add_argument("--no-analysis", action="store_true")
    a = p.parse_args(argv)
    a.traj = None
    if a.trajectory is not None:
        try:
            a.traj = load_trajectory(a.trajectory)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        if a.perturb_at_cycle is not None:
            p.error("--perturb-at-cycle cannot be combined with --trajectory")
        a.pattern, a.p_min, a.p_max = f"traj_{a.trajectory.stem}", 0.0, float(max(a.traj[1].max(), 0.5))
        a.duration = float(a.traj[0][-1])
    else:
        a.duration = a.cycles / a.frequency

    if not 0 < a.p_max <= HARD_MAX_PSI:
        p.error(f"--p-max must be in (0, {HARD_MAX_PSI:g}] psi")
    if not 0 <= a.p_min < a.p_max:
        p.error("--p-min must be in [0, p_max)")
    if len(a.channels) != 8 or len(set(a.channels)) != 8:
        p.error("--channels needs eight distinct channels")
    if a.frequency <= 0 or a.frequency > 1.0:
        p.error("--frequency must be in (0, 1] Hz")
    if a.perturb_at_cycle is not None and not 2 <= a.perturb_at_cycle <= a.cycles - 2:
        p.error("--perturb-at-cycle must leave at least one cycle before and two after")
    if a.perturb_at_cycle is not None and a.perturb_s >= 1 / a.frequency:
        p.error("--perturb-s must be shorter than one cycle")

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    name = (a.pattern if a.traj is not None else f"{a.pattern}_{a.p_min:g}-{a.p_max:g}psi_{a.frequency:g}Hz")
    if a.perturb_at_cycle:
        name += f"_{a.perturb}{a.perturb_at_cycle}"
    name += f"_{stamp}"
    duration = a.duration
    print(f"\nPlan  {name}")
    for logical, spec in enumerate(PATTERNS.get(a.pattern, [])):
        what = "0 psi" if spec is None else f"phase {spec[0]:g} deg" + (f", {spec[1]}x frequency" if spec[1] != 1 else "")
        print(f"  regulator {logical + 1} (channel {a.channels[logical]}, {CHANNEL_NAMES[logical]}): {what}")
    if a.traj is not None:
        print(f"  trajectory {a.trajectory}: {len(a.traj[0])} setpoints, peak {a.p_max:g} psi, {duration:.0f} s, "
              f"logging at {a.rate:g} Hz")
    else:
        print(f"  {a.wave}, {a.frequency:g} Hz, {a.p_min:g}..{a.p_max:g} psi, {a.cycles} cycles = {duration:.0f} s, "
              f"ramp-in {a.ramp_s:g} s, logging at {a.rate:g} Hz")
    if a.perturb_at_cycle:
        what = (f"+{a.perturb_psi:g} psi on Segment {a.perturb_segment}" if a.perturb == "pulse"
                else "all setpoints frozen")
        print(f"  Perturbation in cycle {a.perturb_at_cycle}: {what} for {a.perturb_s:g} s")
        if a.perturb == "pulse":
            t0 = (a.perturb_at_cycle - 1 + a.perturb_offset) / a.frequency
            chs = SEGMENT_CHANNELS[a.perturb_segment]
            added = [np.mean([min(base + a.perturb_psi, a.p_max) - base for base in
                              (waveform(a.pattern, a.p_max, t, a.frequency, a.ramp_s, a.p_min, a.wave)[c] for c in chs)])
                     for t in np.linspace(t0, t0 + a.perturb_s, 21)]
            print(f"    the pulse adds {np.mean(added):.2f} psi on average (capped at p_max {a.p_max:g})")
            if np.mean(added) < 0.5 * a.perturb_psi:
                print("    WARNING: most of the pulse is cut off by p_max; change --perturb-offset "
                      "to a point where this segment is low, or lower --perturb-psi")
    print("  Motion capture: " + ("tip only (rigid body 3)" if a.tip_only else "mount, base and tip (rigid bodies 1-3)"))
    print(f"  Aborts: pressure feed > {a.max_pressure_age_s:g} s old, mocap lost > 1 s, any sensor > {a.p_max + 1.5:g} psi" + (" (calibrated)" if a.sensor_cal else " (raw)") + ", "
          f"tip > {a.max_tip_mm:g} mm from rest")
    if a.dry_run:
        if a.traj is not None:
            for t in np.linspace(0, duration, 9):
                print(f"    t={t:5.1f} s  {np.round(trajectory_at(a.traj, t), 2)}")
            return 0
        for t in np.arange(0, min(duration, 2 / a.frequency) + 1e-9, 1 / a.frequency / 8):
            print(f"    t={t:5.1f} s  {np.round(waveform(a.pattern, a.p_max, t, a.frequency, a.ramp_s, a.p_min, a.wave), 2)}")
        return 0

    from run_digital_twin import MocapSubscriber, PressureSubscriber
    reg = Regulators(f"tcp://{a.host}:{a.cmd_port}", retries=a.cmd_retries)
    if a.wiring_check:
        pressures = PressureSubscriber(a.host, a.pressure_port)
        pressures.start()
        time.sleep(1.0)
        if pressures.get() is None:
            print("   no pressure feed: the check will be by eye only")
        try:
            wiring_check(a, reg, pressures)
        finally:
            reg.zero_all()
            reg.close()
        return 0

    confirm(a, "Air supply on, area clear, someone ready to cut air?")
    pressures = PressureSubscriber(a.host, a.pressure_port)
    mocap = MocapSubscriber(a.mocap_host, a.mocap_port)
    pressures.start()
    mocap.start()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = a.output_dir / f"{name}.csv"
    rec = Recorder(csv_path, a.pattern)
    session = Session(a, reg, pressures, mocap, rec)

    def on_signal(signum, frame):
        raise Abort(f"signal {signum}")
    previous = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGINT, signal.SIGTERM)}

    status = "completed"
    try:
        session.run()
    except Abort as exc:
        status = f"aborted: {exc}"
        print(f"\n!! ABORT: {exc}")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # a second Ctrl-C must not interrupt zeroing
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        zeroed = reg.zero_all()
        print("   all channels zeroed" if zeroed else "!! COULD NOT ZERO: cut the air supply now")
        rec.close()
        reg.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    meta = {"name": name, "status": status, "csv": csv_path.name, "pattern": a.pattern,
            "pattern_channels": PATTERNS.get(a.pattern),
            "trajectory": None if a.trajectory is None else str(a.trajectory), "channel_names": CHANNEL_NAMES, "hardware_channels": a.channels,
            "p_min_psi": a.p_min, "p_max_psi": a.p_max, "wave": a.wave, "frequency_hz": a.frequency,
            "cycles": a.cycles, "ramp_s": a.ramp_s, "rate_hz": a.rate, "loop_overruns": session.overruns, "command_retries": getattr(reg, "retries", 0),
            "perturbation": None if a.perturb_at_cycle is None else {
                "cycle": a.perturb_at_cycle, "kind": a.perturb, "segment": a.perturb_segment,
                "psi": a.perturb_psi, "duration_s": a.perturb_s, "offset_frac": a.perturb_offset},
            "tip_only": a.tip_only, "max_pressure_age_s": a.max_pressure_age_s, "sensor_cal": None if a.sensor_cal is None else str(a.sensor_cal),
            "commands_sent": len(reg.sent)}
    csv_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nLog: {csv_path}\nStatus: {status}")
    if status == "completed" and not a.no_analysis and a.traj is None:
        from analyze_limit_cycle import analyze
        analyze(csv_path, frequency=a.frequency)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
