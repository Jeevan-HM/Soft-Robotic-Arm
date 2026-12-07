"""Eight-regulator controls for the simulated arm (localhost only)."""
import argparse
import json
import socket
import tkinter as tk
from tkinter import ttk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    root = tk.Tk()
    root.title("Simulated robot · eight regulators")
    root.geometry("390x460")
    frame = ttk.Frame(root, padding=18)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Robot pressure setpoints", font=("Helvetica", 17, "bold")).grid(columnspan=2, sticky="w", pady=(0, 8))
    ttk.Label(frame, text="Simulation only · 0–10 psi").grid(columnspan=2, sticky="w", pady=(0, 12))
    values = []
    for i, name in enumerate(("A1", "A2", "A3", "A4", "A5", "B", "C", "D")):
        ttk.Label(frame, text=f"Regulator {i+1} · {name}").grid(row=i+2, column=0, sticky="w", pady=5)
        variable = tk.StringVar(value="0.0")
        ttk.Spinbox(frame, from_=0., to=10., increment=.5, textvariable=variable, width=9).grid(row=i+2, column=1, padx=14)
        values.append(variable)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    def send(zero=False):
        try:
            command = [0.]*8 if zero else [float(v.get()) for v in values]
            if all(0 <= v <= 10 for v in command):
                sock.sendto(json.dumps({"regulators": command}).encode(), ("127.0.0.1", args.port))
        except ValueError:
            pass
    def clear():
        for v in values:
            v.set("0.0")
        send(True)
    def tick():
        send()
        root.after(50, tick)
    def close():
        send(True)
        sock.close()
        root.destroy()
    ttk.Button(frame, text="Zero all simulated pressures", command=clear).grid(row=10, columnspan=2, sticky="ew", pady=16)
    ttk.Label(frame, text="Arm interior is a tip-constrained shape estimate.", wraplength=340).grid(row=11, columnspan=2, sticky="w")
    root.protocol("WM_DELETE_WINDOW", close)
    tick()
    root.mainloop()


if __name__ == "__main__":
    main()
