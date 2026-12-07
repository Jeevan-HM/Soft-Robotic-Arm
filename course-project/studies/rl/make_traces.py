"""Tracking traces for the report: limaçon test path, 6 mm/s, seed 3, at 0, 50 and 100 ms delay.

Writes, for each condition, xy_<condition>.csv (tip and reference position) and
error_<condition>.csv (distance from tip to reference) after the first 2 s, and prints the
RMS and peak error of each controller.

Run from course-project/:
  .venv/bin/python studies/rl/make_traces.py --out studies/rl/runs/report_traces
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
sys.argv, _ARGS = sys.argv[:1], sys.argv[1:]      # evaluate_rl parses nothing at import

import numpy as np                                     # noqa: E402

import evaluate_rl as E                                # noqa: E402
import study_lib                                       # noqa: E402
from rl_features import CEM_GAINS, NumpyPolicy         # noqa: E402

CONDITIONS = {"nominal": None,
              "delay50ms": {"overrides": {"actuator_delay_s": 0.05}},
              "delay100ms": {"overrides": {"actuator_delay_s": 0.1}}}
PATH = "limacon"
START = 200                                            # 2 s at 100 Hz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE/"runs"/"report_traces"))
    p.add_argument("--stage1", default=str(HERE/"runs"/"final"/"rl_policy.npz"))
    p.add_argument("--stage2", default=str(HERE/"runs"/"stage2"/"rl_policy.npz"))
    p.add_argument("--nodelay", default=str(HERE/"runs"/"nodelay_w01"/"rl_policy.npz"))
    args = p.parse_args(_ARGS)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s1, s2, nd = (NumpyPolicy.load(x) for x in (args.stage1, args.stage2, args.nodelay))
    cem = study_lib.design(CEM_GAINS)
    phase2 = json.loads((HERE.parent/"results"/"study"/"phase2.json").read_text())["searches"]
    pid, pidff = phase2["pid_s20261113"]["design"], phase2["pidff_s20261113"]["design"]
    summary = []
    for cname, plant in CONDITIONS.items():
        runs = {"CEM": study_lib.evaluate(cem, PATH, E.SLOW, None, plant, 3, None),
                "RL stage 1": E.evaluate_policy(s1, PATH, E.SLOW, None, plant, None),
                "RL stage 2": E.evaluate_policy(s2, PATH, E.SLOW, None, plant, None, residual=True),
                "RL no-delay": E.evaluate_policy(nd, PATH, E.SLOW, None, plant, None, residual=True),
                "PID": study_lib.evaluate(pid, PATH, E.SLOW, None, plant, 3, None),
                "PID+FF": study_lib.evaluate(pidff, PATH, E.SLOW, None, plant, 3, None)}
        t = runs["CEM"]["times"]
        with open(out/f"xy_{cname}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["series", "t_s", "x_mm", "y_mm"])
            series = [("Reference", runs["CEM"]["references"])] + \
                [(n, r["tips"]) for n, r in runs.items()]
            for name, pts in series:
                for i in range(START, len(t), 8):
                    w.writerow([name, round(float(t[i]), 2), round(1000*pts[i][0], 3),
                                round(1000*pts[i][1], 3)])
        with open(out/f"error_{cname}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["series", "t_s", "error_mm"])
            for name, r in runs.items():
                e = np.asarray(r["errors_mm"])
                for i in range(START, len(t), 8):
                    w.writerow([name, round(float(t[i]), 2), round(float(e[i]), 3)])
        for name, r in runs.items():
            e = np.asarray(r["errors_mm"])[START:]
            row = (cname, name, float(np.sqrt(np.mean(e**2))), float(e.max()))
            summary.append(row)
            print("%-10s %-12s rms %.3f peak %.3f" % row)
    with open(out/"summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "controller", "rms_mm", "peak_mm"])
        w.writerows([(c, n, round(a, 3), round(b, 3)) for c, n, a, b in summary])


if __name__ == "__main__":
    main()
