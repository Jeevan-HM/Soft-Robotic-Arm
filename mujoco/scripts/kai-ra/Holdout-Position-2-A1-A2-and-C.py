"""Holdout Position 2: activate A1, A2, and column C at 10 psi for 30 s, then exhaust.

Regulators 1 and 2 are pouches A1 and A2; Regulator 7 is column C. All other
channels remain commanded at 0 psi. This script records commanded/measured
pressure and mocap telemetry. Run only with the lab tech present.
Requires pyzmq. The network endpoints and channel mapping follow the calibration
Experiment Run 2/demo.py script.
"""
from __future__ import annotations
import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
import zmq

TEST_ID = "Holdout Position 2 - A1 A2 and C"
ACTIVE_REGULATORS = (1, 2, 7)  # Reg 1-5 = A1-A5; Reg 6/7/8 = columns B/C/D
TARGET_PSI = 10.0
HOLD_S = 30.0
ZERO_SETTLE_S = 10.0
WARMUP_S = 1.0
LOG_HZ = 20.0
HOST, COMMAND_PORT = "100.82.152.108", 5555
PRESSURE_PORT = 5556
MOCAP_HOST, MOCAP_PORT = "100.124.65.8", 5556
CHANNELS = {reg: str(reg - 1) for reg in range(1, 9)}
ALL_CHANNELS = tuple(CHANNELS.values())

class Telemetry:
    def __init__(self):
        self.lock = threading.Lock()
        self.pressures = None
        self.pressure_time = None
        self.bodies = {}
    def pressure(self, values):
        with self.lock:
            self.pressures = list(values[:8]); self.pressure_time = time.monotonic()
    def body(self, rid, pos, quat):
        with self.lock:
            self.bodies[rid] = (list(pos[:3]), list(quat[:4]), time.monotonic())
    def snapshot(self):
        with self.lock:
            return (None if self.pressures is None else list(self.pressures), self.pressure_time,
                    {k: (list(v[0]), list(v[1]), v[2]) for k, v in self.bodies.items()})

def parse_pressures(msg: dict[str, Any]):
    try:
        if "sensors" in msg:
            return [float(msg["sensors"].get(str(i), 0.0)) for i in range(1, 9)]
        if "pressures" in msg:
            vals = [float(v) for v in msg["pressures"]]
            return vals[:8] if len(vals) >= 8 else None
        if "channels" in msg:
            return [float(msg["channels"].get(str(i), 0.0)) for i in range(8)]
        if "s1" in msg:
            vals = [float(v) for v in msg["s1"]]
            vals = (vals + [0.0] * 5)[:5]
            return vals + [float(msg.get(k, 0.0)) for k in ("s2", "s3", "s4")]
    except (TypeError, ValueError):
        return None
    return None

def body_id(msg):
    name = "".join(c for c in str(msg.get("name", "")).lower() if c.isalnum())
    names = {"rigidbody001": 1, "rigidbody002": 2, "rigidbody003": 3,
             "rigidbody1": 1, "rigidbody2": 2, "rigidbody3": 3,
             "rb001": 1, "rb002": 2, "rb003": 3, "rb1": 1, "rb2": 2, "rb3": 3}
    if name in names: return names[name]
    for suffix, rid in (("001", 1), ("002", 2), ("003", 3)):
        if name.endswith(suffix): return rid
    try:
        rid = int(msg.get("id", -1))
        return rid if rid in (1, 2, 3) else None
    except (TypeError, ValueError):
        return None

def subscriber(kind, telemetry, stop):
    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt_string(zmq.SUBSCRIBE, "")
    sock.setsockopt(zmq.RCVTIMEO, 250)
    sock.setsockopt(zmq.LINGER, 0)
    address = f"tcp://{HOST if kind == 'pressure' else MOCAP_HOST}:{PRESSURE_PORT if kind == 'pressure' else MOCAP_PORT}"
    sock.connect(address)
    print(f"Receiving {kind} telemetry from {address}")
    try:
        while not stop.is_set():
            try:
                parts = sock.recv_multipart()
                raw = parts[-1].decode("utf-8", errors="replace") if isinstance(parts[-1], bytes) else parts[-1]
                msg = json.loads(raw)
                if kind == "pressure":
                    vals = parse_pressures(msg)
                    if vals is not None: telemetry.pressure(vals)
                else:
                    rid = body_id(msg); pos = msg.get("position"); quat = msg.get("quaternion")
                    if rid and isinstance(pos, (list, tuple)) and len(pos) >= 3 and isinstance(quat, (list, tuple)) and len(quat) >= 4:
                        telemetry.body(rid, [float(v) for v in pos[:3]], [float(v) for v in quat[:4]])
            except zmq.error.Again:
                continue
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    finally:
        sock.close(); ctx.term()

def request(sock, payload):
    sock.send_json(payload)
    if not sock.poll(5000, zmq.POLLIN): raise TimeoutError(f"No regulator response for {payload.get('cmd')}")
    response = sock.recv_json()
    if response.get("status") not in ("ok", "partial"):
        raise RuntimeError(f"Regulator command rejected: {response}")
    if response.get("status") == "partial": print(f"WARNING: partial response: {response}")
    return response

def reconnect(context, sock):
    try: sock.close(0)
    except Exception: pass
    new = context.socket(zmq.REQ); new.setsockopt(zmq.LINGER, 0); new.connect(f"tcp://{HOST}:{COMMAND_PORT}")
    return new

def zero_all(context, sock):
    try:
        request(sock, {"cmd": "zero_all"})
    except Exception as exc:
        print(f"WARNING: zero_all response failed ({exc}); reconnecting and sending explicit zeros")
        sock = reconnect(context, sock)
    request(sock, {"cmd": "set_many", "values": {ch: 0.0 for ch in ALL_CHANNELS}})
    return sock

def fields():
    f = ["sample_id", "timestamp_s", "test_id", "phase"]
    f += [f"desired_regulator_{i}_psi" for i in range(1, 9)]
    f += [f"measured_regulator_{i}_psi" for i in range(1, 9)] + ["pressure_sample_age_s"]
    for rid in (1, 2, 3):
        f += [f"rigid_body_{rid}_{v}" for v in ("x_mm", "y_mm", "z_mm", "qx", "qy", "qz", "qw", "sample_age_s")]
    return f

def write_sample(writer, telemetry, start, sample_id, phase, desired):
    now = time.monotonic(); pressures, ptime, bodies = telemetry.snapshot()
    row = {"sample_id": sample_id, "timestamp_s": f"{now-start:.6f}", "test_id": TEST_ID, "phase": phase,
           "pressure_sample_age_s": "" if ptime is None else f"{now-ptime:.6f}"}
    for i in range(1, 9):
        row[f"desired_regulator_{i}_psi"] = f"{desired[i-1]:.6f}"
        row[f"measured_regulator_{i}_psi"] = "" if pressures is None else f"{pressures[i-1]:.6f}"
    for rid in (1, 2, 3):
        pose = bodies.get(rid)
        vals = [""]*7 if pose is None else [f"{v:.9f}" for v in pose[0]+pose[1]]
        for name, value in zip(("x_mm", "y_mm", "z_mm", "qx", "qy", "qz", "qw"), vals): row[f"rigid_body_{rid}_{name}"] = value
        row[f"rigid_body_{rid}_sample_age_s"] = "" if pose is None else f"{now-pose[2]:.6f}"
    writer.writerow(row)

def record_for(writer, telemetry, start, sample_id, duration, phase, desired, sock=None):
    interval = 1.0 / LOG_HZ; deadline = time.monotonic() + duration
    next_sample = time.monotonic(); next_reassert = next_sample + 1.0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_sample:
            write_sample(writer, telemetry, start, sample_id[0], phase, desired); sample_id[0] += 1; next_sample += interval
        if sock is not None and now >= next_reassert:
            request(sock, {"cmd": "set_many", "values": {CHANNELS[i+1]: desired[i] for i in range(8)}}); next_reassert += 1.0
        time.sleep(max(0.0, min(next_sample, next_reassert if sock else deadline, deadline)-time.monotonic()))

def main():
    telemetry = Telemetry(); stop = threading.Event()
    threads = [threading.Thread(target=subscriber, args=(kind, telemetry, stop), daemon=True) for kind in ("pressure", "mocap")]
    for thread in threads: thread.start()
    context = zmq.Context(); sock = context.socket(zmq.REQ); sock.setsockopt(zmq.LINGER, 0); sock.connect(f"tcp://{HOST}:{COMMAND_PORT}")
    desired = [0.0]*8; logger = None; sample_id = [0]; output = None
    try:
        # Immediately command zero before telemetry warmup or data collection.
        sock = zero_all(context, sock)
        time.sleep(WARMUP_S)
        outdir = Path(__file__).resolve().parent / "Holdout Results"
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = outdir / f"Holdout_Position_2_A1_A2_C_{stamp}.csv"
        logger = output.open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(logger, fieldnames=fields()); writer.writeheader(); logger.flush()
        start = time.monotonic()
        print(f"{TEST_ID}: zero all channels, wait {ZERO_SETTLE_S:g}s, fill the specified regulator channels to 10 psi simultaneously, hold {HOLD_S:g}s, then exhaust.")
        record_for(writer, telemetry, start, sample_id, ZERO_SETTLE_S, "zero_baseline", desired)
        desired = [0.0]*8
        for reg in ACTIVE_REGULATORS: desired[reg-1] = TARGET_PSI
        request(sock, {"cmd": "set_many", "values": {CHANNELS[i+1]: desired[i] for i in range(8)}})
        record_for(writer, telemetry, start, sample_id, HOLD_S, "hold_target", desired, sock)
        sock = zero_all(context, sock); desired = [0.0]*8
        record_for(writer, telemetry, start, sample_id, ZERO_SETTLE_S, "exhaust", desired)
        print(f"Saved synchronized telemetry to: {output}")
    except KeyboardInterrupt:
        print("Interrupted; zeroing all channels.")
    finally:
        try: sock = zero_all(context, sock)
        except Exception as exc: print(f"CRITICAL: final zero command failed: {exc}")
        if logger is not None: logger.close()
        stop.set()
        for thread in threads: thread.join(timeout=1.0)
        sock.close(); context.term()

if __name__ == "__main__": main()
