"""
demo.py — Soft-arm single-axis actuation demo  /  professional 3-panel live dashboard.

Sequence
────────
  Phase 1  Safety zero.
  Phase 2  Prefill ALL segments (Regulators 1–8 / Ch 0–7) to PREFILL_PSI (3.0 PSI).
  Phase 3  Actuate Segment 3 (West / Regulator 7 [Ch 6]) between 0.0 and 15.0 PSI,
           while holding Segment 1 (Ch 0–4), Segment 2 (Ch 5), and Segment 4 (Ch 7)
           firmly at 3.0 PSI baseline.

Live Dashboard  (3 panels):
  Left-top    │ Segment 1 — Baseline  (5 pouch setpoints + live measured)
  Left-bottom │ Segments 2/3/4  (S3 actuated 0-15 PSI, S2 & S4 held at 3.0 PSI)
  Right-top   │ RB 3 Tip — X/Y Trajectory  (bird's-eye linear deflection)
  Right-bottom│ RB 3 Tip — Z height vs time

Hardware   tcp://100.82.152.108:5555   ZMQ REQ/REP   (regulator commands)
           tcp://100.82.152.108:5556   ZMQ PUB       (pressure feed)
           tcp://100.124.65.8:5556    ZMQ PUB       (OptiTrack rigid bodies ~50 Hz)

Usage
─────
  uv run scripts/demo.py
  python scripts/demo.py [--prefill-psi 3] [--period 10]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from collections import deque

try:
    import zmq
except ImportError:
    sys.exit("zmq not installed.  Run:  uv add pyzmq")

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("⚠  matplotlib not installed — running without live plot.")

# ── hardware / waveform defaults ──────────────────────────────────────────────
DEFAULT_HOST   = "100.82.152.108"
DEFAULT_PORT   = 5555
DEFAULT_MOCAP  = "100.124.65.8"   # OptiTrack laptop (Tailscale)
MOCAP_PORT     = 5556
PREFILL_PSI    = 3.0     # Prefill baseline for ALL segments (1–4 / Regulators 1–8)
RESERVOIR_PSI  = PREFILL_PSI  # alias for backwards compatibility
CHARGE_TIME_S  = 2.0     # Seconds to prefill all segments before actuating
P_MID          = 7.5     # Segment 3 midpoint (PSI)
P_AMP          = 7.5     # Segment 3 amplitude (PSI, sweeps 0.0 to 15.0 PSI)
PERIOD_S       = 10.0    # Default cycle period (seconds) — longer period gives more dwell at peak/zero
MAX_SAFE_PSI   = 15.0
CONTROL_HZ     = 20.0
PLOT_HISTORY_S = 30.0    # 30s scroll window
TRAIL_S        = 15.0    # 15s tip trajectory trail

DT        = 1.0 / CONTROL_HZ
PLOT_BUF  = int(PLOT_HISTORY_S * CONTROL_HZ)
TRAIL_BUF = int(TRAIL_S * 50)   # OptiTrack ~50 Hz

# ── phase labels ──────────────────────────────────────────────────────────────
PHASE_IDLE      = "IDLE"
PHASE_ZEROING   = "ZEROING"
PHASE_PREFILL   = "PREFILL ALL (3 PSI)"
PHASE_ACTUATING = "ACTUATING S3 (0-10 PSI)"
PHASE_CHARGING  = PHASE_PREFILL
PHASE_CIRCULAR  = PHASE_ACTUATING
PHASE_SEALED    = "SEALED"

# ── design tokens (Light Theme) ───────────────────────────────────────────────
BG       = "#f8fafc"   # slate-50
PANEL    = "#ffffff"   # pure white cards
BORDER   = "#cbd5e1"   # slate-300 borders
GRID_C   = "#e2e8f0"   # slate-200 grid lines
TEXT     = "#0f172a"   # slate-900 high-contrast primary text
DIMTEXT  = "#64748b"   # slate-500 secondary text
ACCENT   = "#2563eb"   # blue-600

# ── Hardware channel mapping (Pi DAC channels 0–7) ───────────────────────────
# Physical Regulators 1–5 (Segment 1, 5 pouches) → Pi DAC Channels "0".."4"
# Physical Regulator 6   (Segment 2, North)      → Pi DAC Channel  "5"
# Physical Regulator 7   (Segment 3, West)       → Pi DAC Channel  "6"
# Physical Regulator 8   (Segment 4, South)      → Pi DAC Channel  "7"
S1_CHANNELS  = ["0", "1", "2", "3", "4"]
S2_CHANNEL   = "5"
S3_CHANNEL   = "6"
S4_CHANNEL   = "7"
ALL_CHANNELS = S1_CHANNELS + [S2_CHANNEL, S3_CHANNEL, S4_CHANNEL]

# Segment 1 — bold distinct palette for white background (5 pouches, Regulators 1–5)
S1_COLORS = ["#d97706", "#dc2626", "#ea580c", "#7c3aed", "#0284c7"]
S1_LABELS = ["Pouch 1 (Reg 1)", "Pouch 2 (Reg 2)", "Pouch 3 (Reg 3)", "Pouch 4 (Reg 4)", "Pouch 5 (Reg 5)"]

# Segments 2-4 (Regulators 6, 7, 8)
S2_COL, S2_LAB = "#0284c7", "S2 North (Reg 6, 3 PSI)"
S3_COL, S3_LAB = "#8b5cf6", "S3 West (Reg 7, 0-10 PSI)"
S4_COL, S4_LAB = "#16a34a", "S4 South (Reg 8, 3 PSI)"

# Phase background shades (RGBA soft light tints)
SHADE_CHARGING = (0.98, 0.75, 0.45, 0.18)   # soft warm amber tint
SHADE_SEALED   = (0.45, 0.85, 0.55, 0.15)   # soft emerald tint
SHADE_CIRCULAR = (0.35, 0.65, 0.98, 0.12)   # soft blue tint


# ── ZMQ helpers ───────────────────────────────────────────────────────────────

def _send(sock, payload: dict, timeout_ms: int = 3000) -> dict:
    sock.send_json(payload)
    if not sock.poll(timeout_ms, zmq.POLLIN):
        raise TimeoutError(
            f"No response after {timeout_ms} ms — is the Pi reachable? (check Tailscale)"
        )
    return sock.recv_json()


def _check(response: dict, context: str) -> None:
    status = response.get("status", "unknown")
    if status not in ("ok", "partial"):
        raise RuntimeError(f"{context} failed — server: {response}")
    if status == "partial":
        print(f"  ⚠  partial response for {context}: {response}")


def _clamp(v: float, lo: float = 0.0, hi: float = MAX_SAFE_PSI) -> float:
    return max(lo, min(hi, v))


# ── Shared state (written by worker threads, read by plot) ────────────────────

class SharedState:
    def __init__(self):
        self._lock  = threading.Lock()
        self._t0: float | None = None

        # commanded: (rel_t, setpoint_psi)  — S1 reservoir setpoint
        self.s1_cmd: deque = deque(maxlen=PLOT_BUF)
        # commanded: (rel_t, p2, p3, p4)
        self.s234_cmd: deque = deque(maxlen=PLOT_BUF)

        # measured pressures from ZMQ PUB on Pi:5556 (optional overlay)
        #   (rel_t, [p1..p5], p2, p3, p4)
        self.measured: deque = deque(maxlen=PLOT_BUF)
        self.has_measured = False

        # OptiTrack tip trajectory — (rel_t, x, y, z) in MuJoCo frame (m)
        self.tip_xyz: deque = deque(maxlen=TRAIL_BUF)
        self.has_mocap = False

        # phase events: list of (rel_t, label)
        self.phase_events: list[tuple[float, str]] = []
        self.phase   = PHASE_IDLE
        self.elapsed = 0.0          # s since circular loop started
        self._run_t0: float | None = None

    # ── internal ──────────────────────────────────────────────────────────────

    def _rel(self, t: float) -> float:
        if self._t0 is None:
            self._t0 = t
        return t - self._t0

    # ── public write API (called from threads) ────────────────────────────────

    def set_phase(self, t: float, label: str) -> None:
        with self._lock:
            rt = self._rel(t)
            self.phase = label
            self.phase_events.append((rt, label))
            if label in (PHASE_ACTUATING, PHASE_CIRCULAR):
                self._run_t0 = rt

    def push_s1(self, t: float, setpoint: float) -> None:
        with self._lock:
            self.s1_cmd.append((self._rel(t), setpoint))

    def push_s234(self, t: float, p2: float, p3: float, p4: float) -> None:
        with self._lock:
            rt = self._rel(t)
            self.s234_cmd.append((rt, p2, p3, p4))
            if self._run_t0 is not None:
                self.elapsed = rt - self._run_t0

    def push_measured(self, t: float,
                      s1_pouches: list[float],
                      p2: float, p3: float, p4: float) -> None:
        with self._lock:
            self.measured.append((self._rel(t), list(s1_pouches), p2, p3, p4))
            self.has_measured = True

    def push_tip(self, t: float, x: float, y: float, z: float) -> None:
        """Store tip position in MuJoCo frame (metres)."""
        with self._lock:
            self.tip_xyz.append((self._rel(t), x, y, z))
            self.has_mocap = True

    # ── public read API (called from plot thread) ─────────────────────────────

    def snapshot(self):
        with self._lock:
            return (
                list(self.s1_cmd),
                list(self.s234_cmd),
                list(self.measured),
                list(self.phase_events),
                self.phase,
                self.elapsed,
                self.has_measured,
                list(self.tip_xyz),
                self.has_mocap,
            )


# ── Optional: ZMQ SUB subscriber for measured pressures (Pi:5556) ────────────

class SensorSubscriber(threading.Thread):
    """
    Subscribes to tcp://<host>:5556 (Pi pressure PUB).
    Receives multipart [b"pressure", json_payload] with {"sensors": {"1": psi, ...}}.
    """

    def __init__(self, host: str, state: SharedState, stop_evt: threading.Event):
        super().__init__(daemon=True, name="sub-pressure")
        self.host      = host
        self.state     = state
        self.stop_evt  = stop_evt
        self._got_data = False

    def run(self) -> None:
        ctx  = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 500)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:5556")
        print(f"   📡  SensorSubscriber connected to tcp://{self.host}:5556")
        while not self.stop_evt.is_set():
            try:
                parts = sock.recv_multipart()
                if not parts:
                    continue
                raw = parts[-1]
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                msg    = json.loads(raw)
                t      = time.monotonic()
                parsed = self._parse(msg)
                if parsed:
                    if not self._got_data:
                        self._got_data = True
                        print("   ✅  Receiving live pressure sensor telemetry (8 channels)")
                    self.state.push_measured(t, *parsed)
            except zmq.error.Again:
                pass
            except Exception:
                pass
        sock.close()
        ctx.term()

    @staticmethod
    def _parse(msg: dict):
        """
        Returns (s1_pouches[5], p2, p3, p4) or None.
        Supports Raspberry Pi testbed {"sensors": {"1": ... "8": ...}}
        as well as legacy formats {"s1": ..., "pressures": ...}.
        """
        try:
            if "sensors" in msg:
                s = msg["sensors"]
                # Sensors 1..5: Segment 1 (5 pouches)
                s1 = [float(s.get(str(i), 0.0)) for i in range(1, 6)]
                # Sensors 6..8: Segments 2, 3, 4
                return (
                    s1,
                    float(s.get("6", 0.0)),
                    float(s.get("7", 0.0)),
                    float(s.get("8", 0.0)),
                )
            if "s1" in msg:
                return (
                    (msg["s1"] + [0.0] * 5)[:5],
                    float(msg.get("s2", 0)),
                    float(msg.get("s3", 0)),
                    float(msg.get("s4", 0)),
                )
            if "pressures" in msg:
                presses = list(msg["pressures"])
                if len(presses) >= 8:
                    return presses[:5], presses[5], presses[6], presses[7]
            if "channels" in msg:
                ch = msg["channels"]
                s1 = [float(ch.get(str(i), 0)) for i in range(5)]
                return s1, float(ch.get("5", 0)), float(ch.get("6", 0)), float(ch.get("7", 0))
        except Exception:
            pass
        return None


# ── OptiTrack subscriber — Rigid Body 3 tip trajectory ───────────────────────

class MocapSubscriber(threading.Thread):
    """
    Subscribes to tcp://<mocap_host>:5556 (OptiTrack laptop ZMQ PUB).
    Filters for Rigid Body 003 (arm tip), converts OptiTrack Y-up → Z-up,
    and pushes (x, y, z) in metres into SharedState.tip_xyz.

    Message format (one JSON per rigid body per frame, ~50 Hz):
      {"id": 2, "name": "Rigid Body 003", "position": [x, y, z], "quaternion": [...] }

    Coordinate conversion (hardware_integration.md):
      mj_x =  opti_x
      mj_y = -opti_z
      mj_z =  opti_y
    """

    def __init__(self, host: str, state: SharedState, stop_evt: threading.Event):
        super().__init__(daemon=True, name="sub-mocap")
        self.host      = host
        self.state     = state
        self.stop_evt  = stop_evt
        self._got_data = False

    def run(self) -> None:
        ctx  = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 500)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{MOCAP_PORT}")
        print(f"   📡  MocapSubscriber connected to tcp://{self.host}:{MOCAP_PORT}")
        while not self.stop_evt.is_set():
            try:
                raw = sock.recv()
                msg = json.loads(raw)
                # Rigid Body 003 represents the tip
                rb_id   = msg.get("id", -1)
                rb_name = str(msg.get("name", ""))
                if rb_id != 3 and "003" not in rb_name and "RB 3" not in rb_name and "Rigid Body 003" not in rb_name:
                    continue
                pos = msg.get("position", None)
                if pos is None or len(pos) < 3:
                    continue
                ox, oy, oz = float(pos[0]), float(pos[1]), float(pos[2])
                # OptiTrack Y-up → MuJoCo Z-up
                mx =  ox
                my = -oz
                mz =  oy
                if not self._got_data:
                    self._got_data = True
                    print("   ✅  Receiving live OptiTrack Rigid Body 003 telemetry (tip)")
                self.state.push_tip(time.monotonic(), mx, my, mz)
            except zmq.error.Again:
                pass   # no data yet
            except Exception:
                pass   # malformed message, ignore
        sock.close()
        ctx.term()



# ── Waveform generator with exhaust dwell at 0 PSI ───────────────────────────

def compute_s3_pressure(t: float,
                        t_ramp: float,
                        t_high: float,
                        t_low: float,
                        p_min: float = 0.0,
                        p_max: float = 10.0,
                        p_init: float = 3.0) -> float:
    """
    Smooth C1-continuous S-curve profile with dedicated exhaust dwell at 0 PSI.

    Stages:
      1. Initial ramp from p_init (3.0 PSI) to p_max (10.0 PSI)
      2. Hold at p_max (10.0 PSI) for t_high seconds (bladder reaches full peak)
      3. Smooth S-curve ramp down from 10.0 to 0.0 PSI over t_ramp seconds
      4. Hold / vent at 0.0 PSI for t_low seconds (allows trapped air to fully exhaust to 0 PSI)
      5. Smooth S-curve ramp up from 0.0 to 10.0 PSI over t_ramp seconds -> repeat
    """
    t_first_ramp = t_ramp * (p_max - p_init) / max(0.1, (p_max - p_min))
    if t < t_first_ramp:
        tau = t / max(1e-4, t_first_ramp)
        return p_init + (p_max - p_init) * (0.5 - 0.5 * math.cos(math.pi * tau))

    t_shifted = t - t_first_ramp
    t_cycle   = t_high + t_ramp + t_low + t_ramp
    if t_cycle <= 0:
        return p_min
    t_mod = t_shifted % t_cycle

    mid = (p_max + p_min) / 2.0
    amp = (p_max - p_min) / 2.0

    if t_mod < t_high:
        # Hold at peak (10 PSI)
        return p_max
    elif t_mod < t_high + t_ramp:
        # Smooth S-curve ramp down to 0 PSI
        tau = (t_mod - t_high) / max(1e-4, t_ramp)
        return mid + amp * math.cos(math.pi * tau)
    elif t_mod < t_high + t_ramp + t_low:
        # Dedicated exhaust dwell at 0.0 PSI so physical pressure drops completely to 0!
        return p_min
    else:
        # Smooth S-curve ramp up to 10 PSI
        tau = (t_mod - (t_high + t_ramp + t_low)) / max(1e-4, t_ramp)
        return mid - amp * math.cos(math.pi * tau)


# ── Control thread ────────────────────────────────────────────────────────────

def control_thread(args: argparse.Namespace,
                   state: SharedState,
                   stop_evt: threading.Event) -> None:
    prefill_psi = _clamp(getattr(args, "prefill_psi", getattr(args, "reservoir_psi", PREFILL_PSI)))
    p_mid       = _clamp(args.mid)
    p_amp       = args.amp
    omega       = 2.0 * math.pi / max(0.1, args.period)
    address     = f"tcp://{args.host}:{args.port}"

    # Calculate timing stages for S3 actuation:
    period = max(1.0, args.period)
    t_low  = args.hold_zero if getattr(args, "hold_zero", None) is not None else max(2.0, period * 0.40)
    t_high = args.hold_high if getattr(args, "hold_high", None) is not None else max(1.5, period * 0.20)
    rem    = max(0.8, period - t_low - t_high)
    t_ramp = args.ramp_time if getattr(args, "ramp_time", None) is not None else rem / 2.0

    p_min = max(0.0, p_mid - p_amp)
    p_max = min(MAX_SAFE_PSI, p_mid + p_amp)

    ctx  = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(address)

    def _zero_all(label: str) -> None:
        try:
            resp = _send(sock, {"cmd": "zero_all"}, timeout_ms=5000)
            _check(resp, label)
            print(f"   ✅  {label} — all channels zeroed.")
        except Exception as exc:
            print(f"   ❌  {label}: {exc}")

    try:
        # Phase 1 ─ safety zero
        # Explicitly write 0.0 PSI (0 V) to every DAC channel first, since the
        # DAC hardware powers on at 2.5 V by default and zero_all may not
        # guarantee the DAC is driven all the way to 0 V.
        state.set_phase(time.monotonic(), PHASE_ZEROING)
        print("▶  Phase 1 — Safety zero …")
        print("   Setting all DAC channels to 0.0 PSI (0 V) …")
        dac_zero_cmd = {ch: 0.0 for ch in ALL_CHANNELS}
        try:
            resp = _send(sock, {"cmd": "set_many", "values": dac_zero_cmd}, timeout_ms=5000)
            _check(resp, "DAC 0V")
            print("   ✅  All DAC channels set to 0.0 PSI (0 V).")
        except Exception as exc:
            print(f"   ❌  DAC 0V command failed: {exc}")
        _zero_all("initial zero_all")
        state.push_s1(time.monotonic(), 0.0)
        state.push_s234(time.monotonic(), 0.0, 0.0, 0.0)
        print()
        time.sleep(0.3)

        # Phase 2 ─ prefill ALL segments (Regulators 1–8 / Ch 0–7) to prefill_psi (3.0 PSI)
        state.set_phase(time.monotonic(), PHASE_PREFILL)
        print(f"▶  Phase 2 — Prefilling ALL segments (Regulators 1–8 / Ch 0–7) to {prefill_psi:.1f} PSI "
              f"for {args.charge_time:.1f} s …")
        all_prefill_cmd = {ch: prefill_psi for ch in ALL_CHANNELS}
        resp = _send(sock, {"cmd": "set_many", "values": all_prefill_cmd})
        _check(resp, "prefill all segments")
        t_start = time.monotonic()
        while not stop_evt.is_set():
            remaining = args.charge_time - (time.monotonic() - t_start)
            if remaining <= 0:
                break
            now = time.monotonic()
            state.push_s1(now, prefill_psi)
            state.push_s234(now, prefill_psi, prefill_psi, prefill_psi)
            print(f"   Prefilling all segments (Reg 1–8 / Ch 0–7) … {remaining:.1f} s remaining   ", end="\r")
            time.sleep(0.1)
        print(f"\n   ✅  All segments prefilled to {prefill_psi:.1f} PSI on Regulators 1–8 (Ch 0–7)\n")

        if stop_evt.is_set():
            return

        # Phase 3 ─ Actuate Segment 3 (Regulator 7 / Ch 6) between 0.0 and 10.0 PSI while holding S1, S2, S4 at prefill_psi
        state.set_phase(time.monotonic(), PHASE_ACTUATING)
        if args.hold_all:
            print(f"🔒  Hold mode — Supplying constant {prefill_psi:.1f} PSI to ALL segments (Regulators 1–8 / Ch 0–7).\n")
        else:
            print(f"🔄  Actuating Segment 3 (West / Regulator 7 [Ch 6]) from 0.0 to 10.0 PSI "
                  f"while holding Segments 1, 2, 4 at {prefill_psi:.1f} PSI …\n")
        print(f"   {'Time':>8s}  {'S1 (R1-5)':>10s}  {'S2 N (R6)':>11s}  {'S3 W (R7)':>11s}  {'S4 S (R8)':>11s}")
        print(f"   {'─'*8}  {'─'*10}  {'─'*11}  {'─'*11}  {'─'*11}")

        t0   = time.monotonic()
        tick = 0

        while not stop_evt.is_set():
            now   = time.monotonic()
            t     = now - t0
            phase = omega * t

            if args.hold_all:
                p2 = prefill_psi
                p3 = prefill_psi
                p4 = prefill_psi
            elif getattr(args, "waveform", "scurve") == "sine":
                p2 = prefill_psi
                p4 = prefill_psi
                p3 = _clamp(p_mid + p_amp * math.sin(omega * t))
            else:
                p2 = prefill_psi
                p4 = prefill_psi
                p3 = _clamp(compute_s3_pressure(t, t_ramp, t_high, t_low, p_min, p_max, prefill_psi))

            cmd_values = {
                S2_CHANNEL: p2,   # Ch 5 -> Regulator 6 (held at 3 PSI)
                S3_CHANNEL: p3,   # Ch 6 -> Regulator 7 (actuated 0–10 PSI)
                S4_CHANNEL: p4,   # Ch 7 -> Regulator 8 (held at 3 PSI)
            }
            # Maintain prefill_psi on Regulators 1–5 (Ch 0–4)
            for ch in S1_CHANNELS:
                cmd_values[ch] = prefill_psi

            resp = _send(sock, {"cmd": "set_many", "values": cmd_values})
            _check(resp, f"tick {tick}")
            state.push_s234(now, p2, p3, p4)
            state.push_s1(now, prefill_psi)

            if tick % int(CONTROL_HZ / 2) == 0:
                print(f"   {t:8.1f}s  {prefill_psi:10.1f}  {p2:11.3f}  {p3:11.3f}  {p4:11.3f}")

            tick += 1
            sleep_for = t0 + tick * DT - time.monotonic()
            if sleep_for > 0 and not stop_evt.is_set():
                time.sleep(sleep_for)

    except (TimeoutError, RuntimeError) as exc:
        print(f"\n❌  Control error: {exc}")
        stop_evt.set()
    finally:
        print("\n▶  Final zero on exit …")
        _zero_all("final zero_all")
        sock.close()
        ctx.term()


# ── 2-panel live plot ─────────────────────────────────────────────────────────

def _apply_ax_style(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=DIMTEXT, labelsize=9)
    ax.set_ylabel(ylabel, color=DIMTEXT, fontsize=10, labelpad=8)
    ax.set_xlabel("")
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.grid(True, color=GRID_C, linewidth=0.7, alpha=0.9)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold",
                 loc="left", pad=32)


def build_figure():
    plt.style.use("default")
    # Wider figure to fit trajectory column
    fig = plt.figure(figsize=(18, 9), facecolor=BG)

    # ── global GridSpec: 2 columns (pressure left, trajectory right) ──────────
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.06, right=0.97,
        top=0.82, bottom=0.07,
        wspace=0.30,
        width_ratios=[1.6, 1],
    )

    # Left column — 2 pressure rows (with hspace to accommodate exterior legends)
    gs_left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0],
        height_ratios=[1, 1.6], hspace=0.62,
    )
    ax_s1   = fig.add_subplot(gs_left[0])
    ax_s234 = fig.add_subplot(gs_left[1])

    # Right column — XY orbit (top) + Z height (bottom)
    gs_right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1],
        height_ratios=[1.4, 1], hspace=0.55,
    )
    ax_xy = fig.add_subplot(gs_right[0])
    ax_z  = fig.add_subplot(gs_right[1])

    # ── header ────────────────────────────────────────────────────────────────
    fig.text(0.06, 0.96,
             "Soft Robotic Arm  —  Live Dashboard",
             color=TEXT, fontsize=14, fontweight="bold", va="bottom")
    status_txt = fig.text(0.06, 0.925,
                          "Connecting …",
                          color=DIMTEXT, fontsize=10, va="bottom")
    source_txt = fig.text(0.97, 0.925,
                          "Setpoint (commanded)",
                          color=DIMTEXT, fontsize=9,
                          ha="right", va="bottom", style="italic")

    # ── Segment 1 panel ───────────────────────────────────────────────────────
    _apply_ax_style(ax_s1,
                    "Segment 1 — Baseline  (Regulators 1–5 [Ch 0–4] · Sensors 1–5)",
                    "Pressure (PSI)")
    ax_s1.set_ylim(-0.2, max(PREFILL_PSI + 1.2, 3.5))
    ax_s1.axhline(0, color=BORDER, lw=0.6)

    s1_lines = [
        ax_s1.plot([], [], color=S1_COLORS[i], lw=1.8,
                   label=S1_LABELS[i], alpha=0.9)[0]
        for i in range(5)
    ]
    target_line = ax_s1.axhline(PREFILL_PSI, color="#b45309", lw=1.2,
                                 linestyle="--", alpha=0.85)
    target_ann  = ax_s1.text(0.01, 0.05, f"Baseline {PREFILL_PSI:.1f} PSI",
                              transform=ax_s1.transAxes,
                              color="#b45309", fontsize=8.5, fontweight="bold")
    # Exterior legend sitting directly above axes — never covers the plot curves
    ax_s1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                 ncol=5, fontsize=8.5,
                 facecolor=PANEL, labelcolor=TEXT,
                 edgecolor=BORDER, framealpha=0.95,
                 handlelength=1.5)

    # ── Segments 2/3/4 panel ─────────────────────────────────────────────────
    _apply_ax_style(ax_s234,
                    "Segments 2, 3, 4  (S3 West Actuated 0–15 PSI · S2 & S4 Held at 3 PSI)",
                    "Pressure (PSI)")
    ax_s234.set_ylim(-0.4, 15.8)
    ax_s234.set_xlabel("Time  (s)", color=DIMTEXT, fontsize=10)
    ax_s234.axhline(0, color=BORDER, lw=0.6)
    ax_s234.axhline(PREFILL_PSI, color="#64748b", lw=0.8,
                    linestyle=":", alpha=0.6)
    ax_s234.axhline(MAX_SAFE_PSI, color="#dc2626", lw=1.0,
                    linestyle="--", alpha=0.7)

    s2_line, = ax_s234.plot([], [], color=S2_COL, lw=1.6, alpha=0.85, label=S2_LAB)
    s3_line, = ax_s234.plot([], [], color=S3_COL, lw=2.4, label=S3_LAB)
    s4_line, = ax_s234.plot([], [], color=S4_COL, lw=1.6, alpha=0.85, label=S4_LAB)
    s2_meas, = ax_s234.plot([], [], color=S2_COL, lw=1.2,
                             linestyle="--", alpha=0.75, label="Measured (Sensors 6-8)")
    s3_meas, = ax_s234.plot([], [], color=S3_COL, lw=1.6,
                             linestyle="--", alpha=0.9)
    s4_meas, = ax_s234.plot([], [], color=S4_COL, lw=1.2,
                             linestyle="--", alpha=0.75)
    # Exterior legend sitting directly above axes — never covers the plot curves
    ax_s234.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                   ncol=4, fontsize=8.5,
                   facecolor=PANEL, labelcolor=TEXT,
                   edgecolor=BORDER, framealpha=0.95,
                   handlelength=1.5)

    # ── RB 3 XY trajectory panel ──────────────────────────────────────────────
    ax_xy.set_facecolor(PANEL)
    ax_xy.set_aspect("equal", adjustable="box")
    for spine in ax_xy.spines.values():
        spine.set_edgecolor(BORDER)
    ax_xy.tick_params(colors=DIMTEXT, labelsize=8)
    ax_xy.grid(True, color=GRID_C, linewidth=0.7, alpha=0.9)
    ax_xy.set_title("RB 3 — Tip Trajectory  (X–Y, bird's-eye)",
                    color=TEXT, fontsize=11, fontweight="bold", loc="left", pad=10)
    ax_xy.set_xlabel("X  (m)", color=DIMTEXT, fontsize=9)
    ax_xy.set_ylabel("Y  (m)", color=DIMTEXT, fontsize=9)
    # Crosshair at origin
    ax_xy.axhline(0, color=BORDER, lw=0.6)
    ax_xy.axvline(0, color=BORDER, lw=0.6)
    # Fading trail + current position dot
    xy_trail, = ax_xy.plot([], [], color="#0284c7", lw=1.4, alpha=0.5,
                            solid_capstyle="round", solid_joinstyle="round")
    xy_dot,   = ax_xy.plot([], [], "o", color="#2563eb", ms=10, zorder=5,
                            markeredgecolor="#0f172a", markeredgewidth=1.2)
    # "No signal" annotation (hidden when data arrives)
    xy_nosig = ax_xy.text(0.5, 0.5, "Waiting for OptiTrack …",
                           transform=ax_xy.transAxes,
                           color=DIMTEXT, fontsize=9,
                           ha="center", va="center", style="italic")

    # ── RB 3 Z-height panel ───────────────────────────────────────────────────
    ax_z.set_facecolor(PANEL)
    for spine in ax_z.spines.values():
        spine.set_edgecolor(BORDER)
    ax_z.tick_params(colors=DIMTEXT, labelsize=8)
    ax_z.grid(True, color=GRID_C, linewidth=0.7, alpha=0.9)
    ax_z.set_title("RB 3 — Z Height vs Time",
                   color=TEXT, fontsize=11, fontweight="bold", loc="left", pad=10)
    ax_z.set_xlabel("Time  (s)", color=DIMTEXT, fontsize=9)
    ax_z.set_ylabel("Z  (m)", color=DIMTEXT, fontsize=9)
    # Trail line + current position dot
    z_line, = ax_z.plot([], [], color="#d97706", lw=1.6, alpha=0.6,
                         solid_capstyle="round")
    z_dot,  = ax_z.plot([], [], "o", color="#d97706", ms=8, zorder=5,
                         markeredgecolor="#0f172a", markeredgewidth=1.2)
    z_nosig = ax_z.text(0.5, 0.5, "Waiting for OptiTrack …",
                         transform=ax_z.transAxes,
                         color=DIMTEXT, fontsize=9,
                         ha="center", va="center", style="italic")

    return (fig, ax_s1, ax_s234, ax_xy, ax_z,
            s1_lines, target_line, target_ann,
            s2_line, s3_line, s4_line,
            s2_meas, s3_meas, s4_meas,
            xy_trail, xy_dot, xy_nosig,
            z_line, z_dot, z_nosig,
            status_txt, source_txt)


_PHASE_SHADE_COLORS = {
    PHASE_PREFILL:   SHADE_CHARGING,
    PHASE_ACTUATING: SHADE_CIRCULAR,
    PHASE_CHARGING:  SHADE_CHARGING,
    PHASE_CIRCULAR:  SHADE_CIRCULAR,
    PHASE_SEALED:    SHADE_SEALED,
}


def _apply_phase_shading(ax, phase_events, x_now, shade_cache):
    """
    Draw phase-shaded background regions.

    Strategy:
      • Completed phases (all but the last) are drawn once and cached by index.
      • The active (last) phase span is removed and redrawn every frame so its
        right edge tracks x_now — no polygon vertex arithmetic needed.
    """
    n = len(phase_events)
    for i, (t_ev, label) in enumerate(phase_events):
        color = _PHASE_SHADE_COLORS.get(label)
        if color is None:
            continue

        is_active = (i == n - 1)

        if is_active:
            # Remove stale active span, redraw up to x_now
            if i in shade_cache:
                try:
                    shade_cache[i].remove()
                except ValueError:
                    pass
            shade_cache[i] = ax.axvspan(t_ev, x_now, color=color)
        elif i not in shade_cache:
            # Completed span: draw once with its known right boundary
            t_end = phase_events[i + 1][0]
            shade_cache[i] = ax.axvspan(t_ev, t_end, color=color)

    return shade_cache


def run_plot(state: SharedState,
             stop_evt: threading.Event,
             reservoir_psi: float,
             s1_max_psi: float | None = None) -> None:

    (fig, ax_s1, ax_s234, ax_xy, ax_z,
     s1_lines, target_line, target_ann,
     s2_line, s3_line, s4_line,
     s2_meas, s3_meas, s4_meas,
     xy_trail, xy_dot, xy_nosig,
     z_line, z_dot, z_nosig,
     status_txt, source_txt) = build_figure()

    shade_s1   = {}
    shade_s234 = {}

    def _update(_frame):
        nonlocal shade_s1, shade_s234

        (s1_cmd, s234_cmd, measured,
         phase_events, phase, elapsed,
         has_measured, tip_xyz, has_mocap) = state.snapshot()

        if not s1_cmd and not s234_cmd and not measured:
            return []

        active_series = [s for s in (s1_cmd, s234_cmd, measured) if s]
        now = active_series[0][-1][0] if active_series else 0.0

        x_lo = now - PLOT_HISTORY_S
        x_hi = now + 1.0
        ax_s1.set_xlim(x_lo, x_hi)
        ax_s234.set_xlim(x_lo, x_hi)

        # ── Segment 1 ─────────────────────────────────────────────────────────
        shade_s1 = _apply_phase_shading(ax_s1, phase_events, now, shade_s1)

        target_line.set_ydata([reservoir_psi, reservoir_psi])
        target_ann.set_text(f"Baseline {reservoir_psi:.1f} PSI")

        if has_measured and measured:
            tm = [r[0] for r in measured]
            for i, line in enumerate(s1_lines):
                pm = [r[1][i] for r in measured]
                line.set_data(tm, pm)

            # Dynamic Y-scaling: fit to visible pouch pressures to clearly show movement
            if s1_max_psi is not None:
                ax_s1.set_ylim(-0.2, s1_max_psi)
            else:
                vis_vals = [
                    val
                    for r in measured
                    if r[0] >= x_lo
                    for val in r[1]
                    if not math.isnan(val)
                ]
                if vis_vals:
                    vmin = min(vis_vals)
                    vmax = max(vis_vals)
                    y_lo = max(-0.2, vmin - 0.25)
                    if phase in (PHASE_ZEROING, PHASE_CHARGING):
                        y_hi = max(vmax, reservoir_psi) + 0.5
                    else:
                        # In sealed/circular phase, focus tightly around pouch levels
                        y_hi = max(vmax + 0.35, min(reservoir_psi + 0.3, vmax + 1.2))
                    if y_hi - y_lo < 1.2:
                        y_hi = y_lo + 1.2
                    ax_s1.set_ylim(y_lo, y_hi)
        elif s1_cmd:
            ts1 = [r[0] for r in s1_cmd]
            sp  = [r[1] for r in s1_cmd]
            offsets = [0.0, 0.02, -0.02, 0.04, -0.04]
            for line, off in zip(s1_lines, offsets):
                line.set_data(ts1, [v + off for v in sp])
            ax_s1.set_ylim(-0.2, s1_max_psi or max(reservoir_psi + 0.6, 3.0))

        # ── Segments 2/3/4 ───────────────────────────────────────────────────
        shade_s234 = _apply_phase_shading(ax_s234, phase_events, now, shade_s234)

        if s234_cmd:
            ts  = [r[0] for r in s234_cmd]
            s2_line.set_data(ts, [r[1] for r in s234_cmd])
            s3_line.set_data(ts, [r[2] for r in s234_cmd])
            s4_line.set_data(ts, [r[3] for r in s234_cmd])

        if has_measured and measured:
            tm = [r[0] for r in measured]
            s2_meas.set_data(tm, [r[2] for r in measured])
            s3_meas.set_data(tm, [r[3] for r in measured])
            s4_meas.set_data(tm, [r[4] for r in measured])
            source_txt.set_text("─── Setpoint    ╌╌╌ Measured (Pi:5556)")
        else:
            s2_meas.set_data([], [])
            s3_meas.set_data([], [])
            s4_meas.set_data([], [])
            source_txt.set_text("Setpoint (commanded) — Waiting for sensors …")

        # ── RB 3 XY trajectory ────────────────────────────────────────────────
        if has_mocap and tip_xyz:
            xy_nosig.set_visible(False)
            xs = [r[1] for r in tip_xyz]
            ys = [r[2] for r in tip_xyz]
            zs = [r[3] for r in tip_xyz]
            ts_m = [r[0] for r in tip_xyz]

            xy_trail.set_data(xs, ys)
            xy_dot.set_data([xs[-1]], [ys[-1]])

            # Auto-range XY with 20 % padding
            xc = (max(xs) + min(xs)) / 2
            yc = (max(ys) + min(ys)) / 2
            r  = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 * 1.3 + 0.01
            ax_xy.set_xlim(xc - r, xc + r)
            ax_xy.set_ylim(yc - r, yc + r)

            # Z vs time — scroll last PLOT_HISTORY_S seconds
            z_nosig.set_visible(False)
            z_line.set_data(ts_m, zs)
            z_dot.set_data([ts_m[-1]], [zs[-1]])
            # X-axis: start from first sample, scroll as data grows
            z_lo = ts_m[0]
            z_hi = max(ts_m[-1] + 1.0, z_lo + 5.0)
            ax_z.set_xlim(z_lo, z_hi)
            z_pad = (max(zs) - min(zs)) * 0.2 + 0.005
            ax_z.set_ylim(min(zs) - z_pad, max(zs) + z_pad)
        else:
            xy_nosig.set_visible(True)
            z_nosig.set_visible(True)

        # ── Status bar ───────────────────────────────────────────────────────
        PHASE_COLOR = {
            PHASE_IDLE:      DIMTEXT,
            PHASE_ZEROING:   "#b45309",
            PHASE_PREFILL:   "#ea580c",
            PHASE_ACTUATING: "#0284c7",
            PHASE_CHARGING:  "#ea580c",
            PHASE_CIRCULAR:  "#0284c7",
            PHASE_SEALED:    "#16a34a",
        }
        sensor_tag = "  ·  ● Sensors: LIVE (8 ch)" if has_measured else "  ·  ○ Sensors: waiting …"
        mocap_tag  = "  ·  ● RB3: LIVE" if has_mocap else "  ·  ○ OptiTrack: waiting …"
        col = PHASE_COLOR.get(phase, DIMTEXT)
        mins, secs = divmod(int(elapsed), 60)
        status_txt.set_text(
            f"Phase: {phase}    "
            f"Elapsed: {mins:02d}:{secs:02d}    "
            f"t = {now:.1f} s"
            f"{sensor_tag}"
            f"{mocap_tag}"
        )
        status_txt.set_color(col)

        if stop_evt.is_set():
            plt.close(fig)

        return []

    _ani = animation.FuncAnimation(   # noqa: F841
        fig, _update,
        interval=67,
        blit=False,
        cache_frame_data=False,
    )

    try:
        plt.show()
    finally:
        stop_evt.set()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse()

    prefill_psi = _clamp(getattr(args, "prefill_psi", getattr(args, "reservoir_psi", PREFILL_PSI)))
    p_mid = _clamp(args.mid)
    if p_mid + args.amp > MAX_SAFE_PSI:
        sys.exit(
            f"ERROR: mid ({p_mid}) + amp ({args.amp}) = {p_mid + args.amp:.1f} PSI "
            f"exceeds MAX_SAFE_PSI ({MAX_SAFE_PSI} PSI).  Lower --amp or --mid."
        )

    print(f"\n{'='*62}")
    print(f"  Robot            : tcp://{args.host}:{args.port}")
    if args.hold_all:
        print(f"  Mode             : CONSTANT {prefill_psi:.1f} PSI ON ALL REGULATORS (Reg 1–8 / Ch 0–7)")
    else:
        print(f"  Prefill (All)    : {prefill_psi:.1f} PSI (Regulators 1–8 / Ch 0–7)")
        print(f"  Held Baselines   : S1 (Ch 0–4), S2 North (Ch 5), S4 South (Ch 7) = {prefill_psi:.1f} PSI")
        print(f"  Actuated Segment : S3 West -> Reg 7 (Ch 6) [0.0 – 10.0 PSI]")
        wf_desc = "Smooth S-curve with 0-PSI exhaust dwell" if args.waveform == "scurve" else "Sine wave"
        print(f"  Waveform         : {wf_desc}")
        print(f"  Period           : {args.period:.1f} s")
    print(f"  Control rate     : {CONTROL_HZ:.0f} Hz")
    print(f"  OptiTrack (RB3)  : tcp://{args.mocap_host}:{MOCAP_PORT}")
    print(f"{'='*62}\n")

    stop_evt = threading.Event()
    state    = SharedState()

    # Control loop thread
    ctrl = threading.Thread(
        target=control_thread,
        args=(args, state, stop_evt),
        daemon=True, name="ctrl",
    )
    ctrl.start()

    # Optional measured-pressure subscriber (Pi:5556)
    sub = SensorSubscriber(args.host, state, stop_evt)
    sub.start()

    # OptiTrack tip trajectory subscriber
    mocap = MocapSubscriber(args.mocap_host, state, stop_evt)
    mocap.start()

    if HAS_MPL:
        try:
            run_plot(state, stop_evt, prefill_psi, args.s1_max_psi)
        except KeyboardInterrupt:
            pass
        finally:
            stop_evt.set()
    else:
        try:
            while not stop_evt.is_set():
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            stop_evt.set()

    print("\n⏳  Waiting for control thread to zero and disconnect …")
    ctrl.join(timeout=10)
    print("👋  Done.")


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Soft-arm demo: Prefill all segments to 3 PSI, actuate Segment 3 to 0-10 PSI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host",          default=DEFAULT_HOST,
                   help="Regulator Pi IP (Tailscale)")
    p.add_argument("--port",          type=int,   default=DEFAULT_PORT,
                   help="Regulator Pi ZMQ port")
    p.add_argument("--mocap-host",    default=DEFAULT_MOCAP,
                   dest="mocap_host",
                   help="OptiTrack laptop IP (Tailscale)")
    p.add_argument("--prefill-psi", "--reservoir-psi", type=float, default=PREFILL_PSI,
                   dest="prefill_psi",
                   help="Prefill pressure for all segments (PSI, default 3.0)")
    p.add_argument("--s1-max-psi",    type=float, default=None,
                   dest="s1_max_psi",
                   help="Fixed max Y scale for Segment 1 (default: auto dynamic scale)")
    p.add_argument("--charge-time",   type=float, default=CHARGE_TIME_S,
                   dest="charge_time",
                   help="Seconds to hold prefill before actuating (default 2.0s)")
    p.add_argument("--hold-all",      action="store_true", default=False,
                   dest="hold_all",
                   help="Hold all segments at prefill pressure with no oscillation")
    p.add_argument("--mid",           type=float, default=P_MID,
                   help="Segment 3 waveform midpoint (PSI, default 7.5)")
    p.add_argument("--amp",           type=float, default=P_AMP,
                   help="Segment 3 waveform amplitude (PSI, default 7.5 for 0-15 PSI)")
    p.add_argument("--waveform",      default="scurve", choices=["scurve", "sine"],
                   help="Waveform type: 'scurve' (with 0-PSI exhaust dwell) or 'sine'")
    p.add_argument("--hold-zero",     type=float, default=None,
                   help="Explicit seconds to hold at 0.0 PSI to fully vent (default: auto 40%% of period, min 1.8s)")
    p.add_argument("--hold-high",     type=float, default=None,
                   help="Explicit seconds to hold at 10.0 PSI peak (default: auto 16%% of period, min 0.6s)")
    p.add_argument("--ramp-time",     type=float, default=None,
                   help="Explicit ramp transition time in seconds (default: auto 22%% of period)")
    p.add_argument("--period",        type=float, default=PERIOD_S,
                   help="Segment 3 actuation period in seconds (default 10.0 — longer gives more dwell at peak/zero)")
    return p.parse_args()


if __name__ == "__main__":
    main()
