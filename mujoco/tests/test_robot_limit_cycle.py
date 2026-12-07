"""Offline tests of scripts/robot_limit_cycle.py against a fake robot.

Three local ZMQ servers stand in for the Pi command server (REQ/REP), the
Pi pressure feed (PUB) and the OptiTrack publisher (PUB). No hardware.
"""
import csv
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

zmq = pytest.importorskip("zmq")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import robot_limit_cycle as rlc  # noqa: E402
import analyze_limit_cycle as alc  # noqa: E402
from soft_robotic_arm.robot_data import load_robot_trial  # noqa: E402


class FakeRobot:
    """8 regulators and 8 sensors: channels 0-4 = Segment 1 pouches, 5-7 = Segments 2-4.

    Each sensor follows its line's setpoint with a first-order lag. The tip
    bends East with Segment 1, North with 2, West with 3, South with 4.
    ``swap`` exchanges two channels' plumbing, to test the wiring check.
    """

    def __init__(self, base_port, feed_dies_after_s=None, swap=None, bodies=(1, 2, 3), mocap_freezes_after_s=None):
        self.bodies = bodies
        self.mocap_freezes_after_s, self.frozen_tip = mocap_freezes_after_s, None
        self.cmd_port, self.p_port, self.m_port = base_port, base_port + 1, base_port + 2
        self.feed_dies_after_s = feed_dies_after_s
        self.plumb = list(range(8))                  # channel -> physical line
        if swap:
            a, b = swap
            self.plumb[a], self.plumb[b] = self.plumb[b], self.plumb[a]
        self.line = np.zeros(8)                      # setpoint on each physical line
        self.p = np.zeros(8)                         # pressure in each line
        self.commands = []
        self.stop = threading.Event()
        self.started = time.monotonic()
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._rep, self._pressure, self._mocap)]

    def __enter__(self):
        for t in self.threads:
            t.start()
        time.sleep(0.3)
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for t in self.threads:
            t.join(2)

    def _rep(self):
        sock = zmq.Context.instance().socket(zmq.REP)
        sock.bind(f"tcp://127.0.0.1:{self.cmd_port}")
        while not self.stop.is_set():
            if not sock.poll(50):
                continue
            msg = sock.recv_json()
            self.commands.append(msg)
            if msg["cmd"] == "zero_all":
                self.line[:] = 0.0
            elif msg["cmd"] == "set_many":
                for ch, v in msg["values"].items():
                    if int(ch) < 8:
                        self.line[self.plumb[int(ch)]] = float(v)
            sock.send_json({"status": "ok"})
        sock.close()

    def _pressure(self):
        sock = zmq.Context.instance().socket(zmq.PUB)
        sock.bind(f"tcp://127.0.0.1:{self.p_port}")
        while not self.stop.is_set():
            self.p += 0.3 * (self.line - self.p)
            if self.feed_dies_after_s and time.monotonic() - self.started > self.feed_dies_after_s:
                time.sleep(0.05)
                continue
            values = self.p + 0.002 * np.random.randn(8)
            sock.send_string(json.dumps({"sensors": {str(i + 1): float(v) for i, v in enumerate(values)}}))
            time.sleep(0.01)
        sock.close()

    def _mocap(self):
        sock = zmq.Context.instance().socket(zmq.PUB)
        sock.bind(f"tcp://127.0.0.1:{self.m_port}")
        while not self.stop.is_set():
            east, north, west, south = self.p[:5].mean(), self.p[5], self.p[6], self.p[7]
            # OptiTrack is Y-up: sim x = opti x, sim y = -opti z
            tip = np.array([0.0, 0.70, 0.0]) + 0.002 * np.array([east - west, 0.0, south - north])
            tip = tip + 2e-5 * np.random.randn(3)                     # marker jitter
            if self.mocap_freezes_after_s and time.monotonic() - self.started > self.mocap_freezes_after_s:
                self.frozen_tip = tip if self.frozen_tip is None else self.frozen_tip
                tip = self.frozen_tip                                  # publisher repeats one stale pose
            for rb, pos in ((1, [0, 1.2, 0]), (2, [0, 1.0, 0]), (3, tip)):
                if rb not in self.bodies:
                    continue
                sock.send_string(json.dumps({"id": rb, "name": f"RB {rb}", "position": list(map(float, pos)),
                                             "quaternion": [0, 0, 0, 1]}))
            time.sleep(0.02)
        sock.close()


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(rlc, "BASELINE_S", 2.5)
    monkeypatch.setattr(rlc, "RAMP_DOWN_S", 0.5)
    monkeypatch.setattr(rlc, "REST_S", 1.0)


def run(robot, tmp_path, *extra, cycles="4"):
    return rlc.main(["--p-max", "5", "--frequency", "0.5", "--cycles", cycles, "--ramp-s", "1", "--rate", "50",
                     "--host", "127.0.0.1", "--cmd-port", str(robot.cmd_port), "--pressure-port", str(robot.p_port),
                     "--mocap-host", "127.0.0.1", "--mocap-port", str(robot.m_port),
                     "--output-dir", str(tmp_path), "--assume-yes", "--no-analysis", *extra])


def rows_of(path):
    with path.open() as s:
        return list(csv.DictReader(s))


def test_waveforms():
    # circle at t=0: S1 at mid, S2 at peak (90 deg), S3 at mid, S4 at trough
    assert np.allclose(rlc.waveform("circle", 8, 0.0, 0.1, 0), [4] * 5 + [8, 4, 0], atol=1e-9)
    assert np.allclose(rlc.waveform("circle_reverse", 8, 0.0, 0.1, 0), [4] * 5 + [0, 4, 8], atol=1e-9)
    assert max(rlc.waveform("all_in_phase", 10, 2.5, 0.1, 0)) == 9.0          # hardware cap wins
    assert rlc.waveform("line_S3", 8, 2.5, 0.1, 0) == [0] * 6 + [8, 0]
    assert rlc.waveform("circle", 8, 0.0, 0.1, 10)[5] == 0.0                   # ramp starts at zero
    # p_min raises the trough
    assert min(rlc.waveform("circle", 8, 0.0, 0.1, 0, p_min=2)[5:]) == pytest.approx(2.0)
    # figure-eight: S2/S4 at twice the frequency, so they repeat after half a period
    a, b = rlc.waveform("figure_eight", 8, 1.0, 0.1, 0), rlc.waveform("figure_eight", 8, 6.0, 0.1, 0)
    assert a[5:8:2] == pytest.approx(b[5:8:2]) and a[0] != pytest.approx(b[0])
    # s1_wave: five distinct pouch pressures, other segments idle
    w = rlc.waveform("s1_wave", 8, 0.3, 0.1, 0)
    assert len(set(np.round(w[:5], 6))) == 5 and w[5:] == [0, 0, 0]
    tri = [rlc.waveform("circle", 9, t, 0.1, 0, wave="triangle")[5] for t in np.linspace(0, 10, 101)]
    assert max(tri) <= 9.0 and min(tri) >= 0.0


def test_rejects_bad_arguments():
    for bad in (["--p-max", "10"], ["--p-min", "5", "--p-max", "5"], ["--channels", "0,1,2"],
                ["--perturb-at-cycle", "1"], ["--perturb-at-cycle", "5", "--perturb-s", "20"]):
        with pytest.raises(SystemExit):
            rlc.main([*bad, "--dry-run"])


def test_full_run_drives_all_eight_channels(tmp_path, quick):
    with FakeRobot(47300) as robot:
        assert run(robot, tmp_path, "--pattern", "circle") == 0
        commands = list(robot.commands)
    assert commands[0]["cmd"] == "zero_all" and commands[-1]["cmd"] == "zero_all"
    sent = [c["values"] for c in commands if c["cmd"] == "set_many"]
    assert max(float(v) for c in sent for v in c.values()) <= 5.0 + 1e-9
    peak = {ch: max(float(c[ch]) for c in sent) for ch in sent[0]}
    assert sorted(peak) == [str(i) for i in range(8)] and min(peak.values()) > 4.0     # every regulator used
    log = next(tmp_path.glob("circle_0-5psi_0.5Hz_*.csv"))
    rows = rows_of(log)
    assert list(rows[0]) == rlc.HEADER
    assert {"baseline", "drive", "ramp_down", "rest"} <= {r["phase"] for r in rows}
    assert len([r for r in rows if r["phase"] == "drive"]) > 0.8 * 50 * 8         # 8 s at 50 Hz
    assert json.loads(log.with_suffix(".json").read_text())["status"] == "completed"
    trial = load_robot_trial(log)                                                   # November format loader
    assert trial is not None
    result = alc.analyze(log, frequency=0.5, plot=False)
    assert result["complete_cycles"] >= 3
    assert result["tip_orbit_mm"]["major_pp"] > 5
    assert result["tip_orbit_mm"]["axis_ratio"] > 0.7                               # a circle, not a line


def test_perturbation_is_logged_and_recovered(tmp_path, quick):
    with FakeRobot(47310) as robot:
        assert run(robot, tmp_path, "--pattern", "circle", "--perturb-at-cycle", "3", "--perturb-s", "0.5",
                   cycles="6") == 0
    log = next(tmp_path.glob("circle_*_pulse3_*.csv"))
    rows = rows_of(log)
    perturb = [r for r in rows if r["phase"] == "perturb"]
    assert 15 <= len(perturb) <= 35                                                 # 0.5 s at 50 Hz
    t0 = float(next(r for r in rows if r["phase"] == "drive")["timestamp_s"])
    assert 4.0 < float(perturb[0]["timestamp_s"]) - t0 < 5.0                        # cycle 3 (4-6 s), 1/4 in
    result = alc.analyze(log, frequency=0.5, plot=False)
    rec = result["perturbation"]
    assert rec["perturbed_cycle"] == 3
    assert rec["peak_distance_mm"] > result["thresholds"]["tip_mm"]
    assert rec["recovery_cycles"] is not None and rec["recovery_cycles"] <= 2


def test_tip_only_mode(tmp_path, quick):
    with FakeRobot(47340, bodies=(3,)) as robot:                       # mount and base not tracked
        assert run(robot, tmp_path, "--pattern", "circle", "--tip-only") == 0
        assert robot.commands[-1]["cmd"] == "zero_all"
    log = next(tmp_path.glob("circle_*.csv"))
    rows = rows_of(log)
    drive = [r for r in rows if r["phase"] == "drive"]
    assert all(r["rigid_body_1_x_m"] == "" and r["rigid_body_2_x_m"] == "" for r in drive)
    assert all(r["rigid_body_3_x_m"] != "" for r in drive)
    assert json.loads(log.with_suffix(".json").read_text())["tip_only"] is True
    result = alc.analyze(log, frequency=0.5, plot=False)
    assert result["complete_cycles"] >= 3
    assert result["tip_orbit_mm"]["major_pp"] > 5 and result["tip_orbit_mm"]["axis_ratio"] > 0.7


def test_frozen_motion_capture_aborts(tmp_path, quick):
    with FakeRobot(47370, mocap_freezes_after_s=6.0) as robot:
        assert run(robot, tmp_path, "--tip-only") == 1
        assert robot.commands[-1]["cmd"] == "zero_all"
    assert "frozen" in json.loads(next(tmp_path.glob("*.json")).read_text())["status"]


def test_lost_pressure_feed_aborts_and_zeroes(tmp_path, quick):
    with FakeRobot(47320, feed_dies_after_s=6.0) as robot:
        assert run(robot, tmp_path) == 1
        assert robot.commands[-1]["cmd"] == "zero_all"
    meta = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert "stale" in meta["status"] or "no pressure" in meta["status"]


def test_tip_limit_aborts(tmp_path, quick):
    with FakeRobot(47330) as robot:
        assert run(robot, tmp_path, "--max-tip-mm", "3") == 1
        assert robot.commands[-1]["cmd"] == "zero_all"
    assert "tip moved" in json.loads(next(tmp_path.glob("*.json")).read_text())["status"]


def wiring(robot):
    reg = rlc.Regulators(f"tcp://127.0.0.1:{robot.cmd_port}")
    from run_digital_twin import PressureSubscriber
    feed = PressureSubscriber("127.0.0.1", robot.p_port)
    feed.start()
    time.sleep(0.5)
    args = rlc.main.__globals__["argparse"].Namespace(channels=list(range(8)), assume_yes=True)
    try:
        return rlc.wiring_check(args, reg, feed, hold_s=0.6, vent_s=0.6)
    finally:
        reg.zero_all()
        reg.close()


def test_wiring_check_confirms_layout():
    with FakeRobot(47350) as robot:
        rows = wiring(robot)
    assert len(rows) == 8 and all(r[4] for r in rows)


def test_wiring_check_finds_swapped_lines():
    with FakeRobot(47360, swap=(2, 6)) as robot:          # S1 pouch 3 and Segment 3 lines swapped
        rows = wiring(robot)
    assert {r[0] for r in rows if not r[4]} == {2, 6}


def test_sensor_calibration_corrects_the_overpressure_check():
    gain, offset = rlc.load_sensor_cal(rlc.DEFAULT_SENSOR_CAL)
    assert gain[3] == 1.0 and offset[3] == 0.0                  # regulator 4 marked invalid: raw reading used
    raw = offset + gain * 5.0                                    # every sensor at a true 5 psi
    assert np.allclose((raw - offset) / gain, 5.0)
    assert raw[1] > 6.4                                          # S1 pouch 2 reads ~6.5 raw: near the old raw limit
    assert np.array_equal(rlc.load_sensor_cal(None)[0], np.ones(8))


def write_traj(path, rows):
    path.write_text("t_s," + ",".join(f"reg{i + 1}" for i in range(8)) + "\n"
                    + "\n".join(",".join(f"{v:g}" for v in r) for r in rows) + "\n")
    return path


def test_trajectory_playback(tmp_path, quick):
    traj = write_traj(tmp_path / "ramp_S3.csv", [[0] + [0] * 8, [2, 0, 0, 0, 0, 0, 0, 4, 0], [3, 0, 0, 0, 0, 0, 0, 4, 0]])
    with FakeRobot(47360) as robot:
        assert run(robot, tmp_path, "--trajectory", str(traj)) == 0
        sent = [c["values"] for c in robot.commands if c["cmd"] == "set_many"]
    assert max(float(c["6"]) for c in sent) == pytest.approx(4.0)                 # S3 = channel 6
    assert max(float(v) for c in sent for k, v in c.items() if k != "6") == 0.0
    log = next(tmp_path.glob("traj_ramp_S3_*.csv"))
    drive = [r for r in rows_of(log) if r["phase"] == "drive"]
    assert 0.8 * 3 * 50 < len(drive) < 1.2 * 3 * 50                                # 3 s at 50 Hz
    assert json.loads(log.with_suffix(".json").read_text())["trajectory"] == str(traj)


def test_rejects_bad_trajectories(tmp_path):
    bad = {"over": [[0] + [0] * 8, [1] + [10] + [0] * 7],
           "backwards": [[0] + [0] * 8, [2] + [1] * 8, [1] + [1] * 8],
           "late_start": [[1] + [0] * 8, [2] + [1] * 8],
           "short": [[0] + [0] * 7, [1] + [1] * 7]}
    for name, rows in bad.items():
        with pytest.raises(SystemExit):
            rlc.main(["--trajectory", str(write_traj(tmp_path / f"{name}.csv", rows)), "--dry-run"])
    ok = write_traj(tmp_path / "ok.csv", [[0] + [0] * 8, [1] + [1] * 8])
    with pytest.raises(SystemExit):
        rlc.main(["--trajectory", str(ok), "--perturb-at-cycle", "5", "--dry-run"])
