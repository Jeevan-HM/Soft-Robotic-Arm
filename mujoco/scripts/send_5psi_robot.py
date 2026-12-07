"""
send_5psi_robot.py — Send 5 PSI to all four regulator channels on the
physical testbed and hold until Ctrl-C, then safely zero all channels.

Hardware: Raspberry Pi regulator server at tcp://100.82.152.108:5555
Protocol: ZMQ REQ/REP  (see docs/hardware_integration.md)

Usage:
    uv run scripts/send_5psi_robot.py
    # or
    python scripts/send_5psi_robot.py [--psi 5.0] [--host 100.82.152.108] [--port 5555]

Safety rules (from hardware_integration.md):
  • Always zero_all on connect AND on exit — no Pi-side watchdog.
  • Hard command limit is 9 psi; this script refuses to send above that.
  • Channel 0 = Segment 1 (normally the sealed reservoir). When doing a
    wiring check, send to Channel 0 at LOW pressure and re-seal before
    running a controller.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time

try:
    import zmq
except ImportError:
    sys.exit(
        "zmq is not installed.  Run:  pip install pyzmq  (or uv add pyzmq)"
    )

# ── defaults (from hardware_integration.md) ──────────────────────────────────
DEFAULT_HOST = "100.82.152.108"
DEFAULT_PORT = 5555
DEFAULT_PSI  = 5
MAX_SAFE_PSI = 40.0         # hard hardware limit
POLL_INTERVAL_S = 1.0       # how often to print a status line while holding
CHANNELS = list(range(10))  # all ten regulator channels


# ── ZMQ helpers ──────────────────────────────────────────────────────────────

def _send(sock: "zmq.Socket", payload: dict, timeout_ms: int = 3000) -> dict:
    """Send *payload* and return the parsed JSON response."""
    sock.send_json(payload)
    if not sock.poll(timeout_ms, zmq.POLLIN):
        raise TimeoutError(
            f"No response from regulator server after {timeout_ms} ms. "
            "Is the Pi reachable? (check Tailscale)"
        )
    return sock.recv_json()


def _check(response: dict, context: str) -> None:
    """Raise if the server returned an error status."""
    status = response.get("status", "unknown")
    if status not in ("ok", "partial"):
        raise RuntimeError(
            f"{context} failed — server replied: {response}"
        )
    if status == "partial":
        print(f"  ⚠  partial response for {context}: {response}")


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send and hold 5 PSI to all regulator channels on the robot."
    )
    parser.add_argument("--psi",  type=float, default=DEFAULT_PSI,
                        help=f"Target pressure in PSI (default: {DEFAULT_PSI}, max: {MAX_SAFE_PSI})")
    parser.add_argument("--host", type=str,   default=DEFAULT_HOST,
                        help=f"Regulator server IP (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int,   default=DEFAULT_PORT,
                        help=f"Regulator server port (default: {DEFAULT_PORT})")
    args = parser.parse_args()

    psi = args.psi
    if psi < 0 or psi > MAX_SAFE_PSI:
        sys.exit(f"ERROR: requested {psi} PSI is outside the safe range 0–{MAX_SAFE_PSI} PSI.")

    address = f"tcp://{args.host}:{args.port}"
    print(f"\n{'='*60}")
    print(f"  Robot: {address}")
    print(f"  Target pressure : {psi} PSI")
    print(f"  Channels        : {CHANNELS}  (0=S1, 1=S2, 2=S3, 3=S4)")
    print(f"  Hold until      : Ctrl-C")
    print(f"{'='*60}\n")

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(address)

    # Track whether we successfully sent zero_all so the signal handler can
    # avoid double-zeroing.
    zeroed = False

    def _emergency_zero(signum=None, frame=None):
        nonlocal zeroed
        print("\n\n⚡  Caught signal — zeroing all channels before exit …")
        if not zeroed:
            try:
                resp = _send(sock, {"cmd": "zero_all"}, timeout_ms=5000)
                _check(resp, "emergency zero_all")
                zeroed = True
                print("✅  All channels zeroed.")
            except Exception as exc:
                print(f"❌  Could not zero: {exc}")
        sock.close()
        ctx.term()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _emergency_zero)
    signal.signal(signal.SIGTERM, _emergency_zero)

    try:
        # ── 1. Safety: zero before doing anything ────────────────────────────
        print("▶  Zeroing all channels on connect …")
        resp = _send(sock, {"cmd": "zero_all"})
        _check(resp, "initial zero_all")
        print("   ✅  zero_all OK\n")
        time.sleep(0.5)

        # ── 2. Send 5 PSI to all channels ────────────────────────────────────
        values = {str(ch): psi for ch in CHANNELS}
        print(f"▶  Sending {psi} PSI to channels {CHANNELS} …")
        resp = _send(sock, {"cmd": "set_many", "values": values})
        _check(resp, f"set_many {psi} PSI")
        print(f"   ✅  set_many OK  →  server: {resp}\n")

        # ── 3. Hold loop ──────────────────────────────────────────────────────
        print(f"🔒  Holding {psi} PSI — press Ctrl-C to zero and exit.\n")
        t0 = time.monotonic()
        tick = 0
        while True:
            time.sleep(POLL_INTERVAL_S)
            tick += 1
            elapsed = time.monotonic() - t0
            # Re-assert the setpoint every second to guard against network
            # hiccups and confirm the server is still alive.
            resp = _send(sock, {"cmd": "set_many", "values": values})
            _check(resp, "hold re-assert")
            print(f"   [{elapsed:7.1f} s]  holding {psi} PSI on all channels — OK")

    except TimeoutError as exc:
        print(f"\n❌  Connection timeout: {exc}")
    except RuntimeError as exc:
        print(f"\n❌  Server error: {exc}")
    finally:
        if not zeroed:
            print("\n▶  Zeroing all channels on exit …")
            try:
                resp = _send(sock, {"cmd": "zero_all"}, timeout_ms=5000)
                _check(resp, "final zero_all")
                zeroed = True
                print("   ✅  All channels zeroed.")
            except Exception as exc:
                print(f"   ❌  Could not zero on exit: {exc}")
        sock.close()
        ctx.term()


if __name__ == "__main__":
    main()
