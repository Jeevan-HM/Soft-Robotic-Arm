"""
send_pressure_gui.py — Live pressure controller for the soft-arm testbed.

A Tkinter GUI with:
  • Master pressure slider  (0 – MAX_SAFE_PSI)
  • Individual per-channel sliders that can override the master
  • Live DAC-count readback from the server
  • Big ZERO ALL emergency button
  • Status bar showing last server response

Hardware: Raspberry Pi regulator server at tcp://100.82.152.108:5555
Protocol: ZMQ REQ/REP  (see docs/hardware_integration.md)

Usage:
    uv run scripts/send_pressure_gui.py
    python scripts/send_pressure_gui.py [--host 100.82.152.108] [--port 5555]
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

try:
    import zmq
except ImportError:
    sys.exit("zmq not installed — run: uv add pyzmq")

# ── hardware constants ────────────────────────────────────────────────────────
DEFAULT_HOST  = "100.82.152.108"
DEFAULT_PORT  = 5555
MAX_SAFE_PSI  = 40.0
CHANNELS      = list(range(10))  # all ten regulator channels
CH_LABELS     = [
    "Ch 0  S1 East",
    "Ch 1  S2 North",
    "Ch 2  S3 West",
    "Ch 3  S4 South",
    "Ch 4",
    "Ch 5",
    "Ch 6",
    "Ch 7",
    "Ch 8",
    "Ch 9",
]
SEND_INTERVAL = 0.1   # seconds between re-asserts while a slider is held

# ── colour palette ────────────────────────────────────────────────────────────
BG        = "#1a1a2e"
PANEL     = "#16213e"
ACCENT    = "#0f3460"
HIGHLIGHT = "#e94560"
TEXT      = "#eaeaea"
SUBTEXT   = "#8892a4"
GREEN     = "#4ecca3"
YELLOW    = "#f5a623"
SLIDER_BG = "#0d2137"


# ══════════════════════════════ ZMQ worker thread ═════════════════════════════

class ZMQWorker(threading.Thread):
    """Sends pressure commands in the background so the GUI stays responsive."""

    def __init__(self, host: str, port: int):
        super().__init__(daemon=True)
        self.host = host
        self.port = port
        self._cmd_q: queue.Queue = queue.Queue(maxsize=4)
        self._reply_q: queue.Queue = queue.Queue()
        self._stop_evt = threading.Event()
        self.connected = False

    # ── public API called from GUI thread ──────────────────────────────────
    def send_command(self, payload: dict) -> None:
        """Non-blocking: drop the oldest command if the queue is full."""
        try:
            self._cmd_q.put_nowait(payload)
        except queue.Full:
            try:
                self._cmd_q.get_nowait()
            except queue.Empty:
                pass
            self._cmd_q.put_nowait(payload)

    def get_reply(self) -> dict | None:
        try:
            return self._reply_q.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop_evt.set()

    # ── background thread ─────────────────────────────────────────────────
    def run(self) -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 3000)
        sock.connect(f"tcp://{self.host}:{self.port}")
        self.connected = True

        # Initial zero
        self._transact(sock, {"cmd": "zero_all"})

        while not self._stop_evt.is_set():
            try:
                payload = self._cmd_q.get(timeout=0.05)
                self._transact(sock, payload)
            except queue.Empty:
                pass

        # Shutdown zero
        self._transact(sock, {"cmd": "zero_all"})
        sock.close()
        ctx.term()
        self.connected = False

    def _transact(self, sock, payload: dict) -> None:
        try:
            sock.send_json(payload)
            reply = sock.recv_json()
            self._reply_q.put(reply)
        except zmq.ZMQError as exc:
            self._reply_q.put({"status": "error", "message": str(exc)})


# ══════════════════════════════════ GUI ═══════════════════════════════════════

class PressureGUI:

    def __init__(self, root: tk.Tk, host: str, port: int):
        self.root = root
        self.root.title("Soft Arm — Pressure Controller")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        # ZMQ worker
        self.worker = ZMQWorker(host, port)
        self.worker.start()

        # Track last sent values so we only push changes
        self._last_sent: dict[int, float] = {ch: -1.0 for ch in CHANNELS}
        self._link_channels = True   # master slider controls all

        self._build_ui()
        self._schedule_heartbeat()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        pad = dict(padx=14, pady=8)
        big_font  = tkfont.Font(family="Helvetica Neue", size=15, weight="bold")
        med_font  = tkfont.Font(family="Helvetica Neue", size=12)
        mono_font = tkfont.Font(family="Menlo", size=11)
        small_font = tkfont.Font(family="Helvetica Neue", size=10)

        # ── title bar ─────────────────────────────────────────────────────
        title_frame = tk.Frame(self.root, bg=ACCENT)
        title_frame.pack(fill="x")
        tk.Label(title_frame, text="🤖  Soft Arm Pressure Controller",
                 bg=ACCENT, fg=TEXT, font=big_font, pady=10).pack()

        # ── master slider section ──────────────────────────────────────────
        master_frame = tk.Frame(self.root, bg=PANEL, bd=0)
        master_frame.pack(fill="x", **pad)

        tk.Label(master_frame, text="MASTER  (all channels)",
                 bg=PANEL, fg=SUBTEXT, font=small_font).grid(row=0, column=0,
                 columnspan=3, sticky="w", padx=10, pady=(8,0))

        self.master_var = tk.DoubleVar(value=0.0)
        self.master_label = tk.Label(master_frame, text="0.0 PSI",
                                     bg=PANEL, fg=GREEN, font=big_font, width=10)
        self.master_label.grid(row=1, column=0, padx=10)

        master_sl = tk.Scale(master_frame,
                             from_=0.0, to=MAX_SAFE_PSI,
                             resolution=0.5, orient="horizontal",
                             length=420,
                             variable=self.master_var,
                             bg=SLIDER_BG, fg=TEXT,
                             troughcolor=ACCENT, highlightthickness=0,
                             activebackground=HIGHLIGHT,
                             showvalue=False,
                             command=self._on_master_change)
        master_sl.grid(row=1, column=1, padx=6)

        tk.Label(master_frame, text=f"0 – {MAX_SAFE_PSI:.0f} PSI",
                 bg=PANEL, fg=SUBTEXT, font=small_font).grid(row=1, column=2, padx=8)

        # Link / Unlink toggle
        self.link_var = tk.BooleanVar(value=True)
        link_cb = tk.Checkbutton(master_frame, text="Link all channels",
                                 variable=self.link_var,
                                 bg=PANEL, fg=TEXT, selectcolor=ACCENT,
                                 activebackground=PANEL,
                                 font=small_font,
                                 command=self._toggle_link)
        link_cb.grid(row=2, column=0, columnspan=3, sticky="w", padx=10, pady=(2, 8))

        # ── per-channel sliders ────────────────────────────────────────────
        ch_frame = tk.Frame(self.root, bg=BG)
        ch_frame.pack(fill="x", padx=14, pady=4)

        self.ch_vars:   list[tk.DoubleVar] = []
        self.ch_labels: list[tk.Label]     = []
        self.ch_sliders: list[tk.Scale]    = []
        self.dac_labels: list[tk.Label]    = []

        for i, ch in enumerate(CHANNELS):
            row_frame = tk.Frame(ch_frame, bg=PANEL)
            row_frame.pack(fill="x", pady=3)

            col_color = [GREEN, YELLOW, "#56cfff", "#cf7aff",
                         "#ff9f6b", "#a0d468", "#f7ca18", "#ec87c0",
                         "#48cfad", "#ac92ec"][i % 10]

            tk.Label(row_frame, text=CH_LABELS[i],
                     bg=PANEL, fg=col_color, font=med_font, width=16,
                     anchor="w").grid(row=0, column=0, padx=10)

            var = tk.DoubleVar(value=0.0)
            self.ch_vars.append(var)

            lbl = tk.Label(row_frame, text="0.0 PSI",
                           bg=PANEL, fg=col_color, font=med_font, width=9)
            lbl.grid(row=0, column=1, padx=6)
            self.ch_labels.append(lbl)

            sl = tk.Scale(row_frame,
                          from_=0.0, to=MAX_SAFE_PSI,
                          resolution=0.5, orient="horizontal",
                          length=340,
                          variable=var,
                          bg=SLIDER_BG, fg=TEXT,
                          troughcolor=ACCENT, highlightthickness=0,
                          activebackground=col_color,
                          showvalue=False,
                          command=lambda v, idx=i: self._on_ch_change(idx, v))
            sl.grid(row=0, column=2, padx=6)
            self.ch_sliders.append(sl)

            dac = tk.Label(row_frame, text="DAC: –",
                           bg=PANEL, fg=SUBTEXT, font=mono_font, width=10)
            dac.grid(row=0, column=3, padx=10)
            self.dac_labels.append(dac)

        # ── bottom buttons ─────────────────────────────────────────────────
        btn_frame = tk.Frame(self.root, bg=BG)
        btn_frame.pack(fill="x", padx=14, pady=10)

        zero_btn = tk.Button(btn_frame, text="⛔  ZERO ALL",
                             bg=HIGHLIGHT, fg="white",
                             font=tkfont.Font(family="Helvetica Neue", size=14, weight="bold"),
                             relief="flat", padx=20, pady=10,
                             activebackground="#c0334d",
                             command=self._zero_all)
        zero_btn.pack(side="left", padx=4)

        send_btn = tk.Button(btn_frame, text="▶  Send Now",
                             bg=GREEN, fg=BG,
                             font=tkfont.Font(family="Helvetica Neue", size=12, weight="bold"),
                             relief="flat", padx=16, pady=10,
                             activebackground="#38a882",
                             command=self._send_all_now)
        send_btn.pack(side="left", padx=4)

        # ── status bar ─────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="Connecting …")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                              bg=ACCENT, fg=SUBTEXT,
                              font=mono_font, anchor="w",
                              padx=12, pady=6)
        status_bar.pack(fill="x", side="bottom")

    # ── event handlers ────────────────────────────────────────────────────────

    def _on_master_change(self, value: str) -> None:
        psi = float(value)
        self.master_label.config(text=f"{psi:.1f} PSI")
        if self.link_var.get():
            for i, var in enumerate(self.ch_vars):
                var.set(psi)
                self.ch_labels[i].config(text=f"{psi:.1f} PSI")
            self._send_all_now()

    def _on_ch_change(self, idx: int, value: str) -> None:
        psi = float(value)
        self.ch_labels[idx].config(text=f"{psi:.1f} PSI")
        if not self.link_var.get():
            self._send_channel(idx, psi)

    def _toggle_link(self) -> None:
        self._link_channels = self.link_var.get()
        state = "normal" if not self._link_channels else "disabled"
        for sl in self.ch_sliders:
            sl.config(state=state)

    def _zero_all(self) -> None:
        self.master_var.set(0.0)
        self.master_label.config(text="0.0 PSI")
        for i, var in enumerate(self.ch_vars):
            var.set(0.0)
            self.ch_labels[i].config(text="0.0 PSI")
        self.worker.send_command({"cmd": "zero_all"})
        self._last_sent = {ch: 0.0 for ch in CHANNELS}
        self.status_var.set("⛔  zero_all sent")

    def _send_all_now(self) -> None:
        values = {str(ch): round(self.ch_vars[ch].get(), 2) for ch in CHANNELS}
        self.worker.send_command({"cmd": "set_many", "values": values})
        for ch in CHANNELS:
            self._last_sent[ch] = self.ch_vars[ch].get()

    def _send_channel(self, idx: int, psi: float) -> None:
        values = {str(ch): round(self.ch_vars[ch].get(), 2) for ch in CHANNELS}
        self.worker.send_command({"cmd": "set_many", "values": values})

    # ── heartbeat / reply polling ─────────────────────────────────────────────

    def _schedule_heartbeat(self) -> None:
        self._heartbeat()

    def _heartbeat(self) -> None:
        # Drain all pending replies and update status
        reply = None
        while True:
            r = self.worker.get_reply()
            if r is None:
                break
            reply = r

        if reply is not None:
            self._update_status(reply)

        # Re-assert current setpoints every SEND_INTERVAL seconds
        self._send_all_now()

        self.root.after(int(SEND_INTERVAL * 1000), self._heartbeat)

    def _update_status(self, reply: dict) -> None:
        status = reply.get("status", "?")
        if status == "ok":
            results = reply.get("results", {})
            dac_str = "  ".join(
                f"ch{ch}:{results.get(str(ch), '–')}"
                for ch in CHANNELS
            )
            self.status_var.set(f"✅  ok  |  DAC counts: {dac_str}")
            for ch in CHANNELS:
                dac_val = results.get(str(ch))
                if dac_val is not None:
                    self.dac_labels[ch].config(text=f"DAC:{dac_val:5d}")
        elif status == "partial":
            errors = reply.get("errors", {})
            self.status_var.set(f"⚠  partial — errors: {errors}")
        else:
            msg = reply.get("message", str(reply))
            self.status_var.set(f"❌  {status}: {msg}")

    # ── shutdown ──────────────────────────────────────────────────────────────

    def _on_close(self) -> None:
        self.worker.stop()
        self.root.after(400, self.root.destroy)  # give worker time to zero


# ══════════════════════════════════ entry point ═══════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Soft arm pressure controller GUI"
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    root = tk.Tk()
    app = PressureGUI(root, host=args.host, port=args.port)
    root.mainloop()


if __name__ == "__main__":
    main()
