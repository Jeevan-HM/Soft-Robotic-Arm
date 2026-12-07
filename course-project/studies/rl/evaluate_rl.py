"""One-time test of the RL controller against the CEM controller and PID+FF on NEW paths.

The test paths, speeds and conditions below were fixed on 2026-12-03, before any RL training.
None of them was used by the CEM study (eight, square, rose, pentagon, fourier seed 20271129)
or by RL training/validation (random training signals). Run it once, after choosing the policy.

  .venv/bin/python studies/rl/evaluate_rl.py --run studies/rl/runs/final
Writes test_results.json and TEST_SUMMARY.md in the run folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np                                        # noqa: E402

import study_lib                                          # noqa: E402
from rl_features import CEM_GAINS, NumpyPolicy, make_rl_controller   # noqa: E402

TEST_FIXED_ON = "2026-12-03"


def lissajous_points(n=200001):
    a = np.linspace(0.0, 2*np.pi, n)
    return np.column_stack([np.sin(3*a), np.sin(2*a)])


def limacon_points(n=200001):
    a = np.linspace(0.0, 2*np.pi, n)
    r = 0.6+np.cos(a)
    points = np.column_stack([r*np.cos(a), r*np.sin(a)])
    return points-points.mean(axis=0)


def fourier_b_points(n=200001):
    c = np.random.default_rng(20271203).standard_normal((2, 3, 2))
    a = np.linspace(0.0, 2*np.pi, n)
    return np.column_stack([sum((c[j, k-1, 0]*np.cos(k*a)+c[j, k-1, 1]*np.sin(k*a))/k
                                for k in (1, 2, 3)) for j in (0, 1)])


study_lib.PATHS.update({"lissajous": lissajous_points, "limacon": limacon_points,
                        "fourier_b": fourier_b_points})
TEST_PATHS = ("lissajous", "limacon", "fourier_b")
SLOW, FAST = 0.006, 0.011
PUSH = (0.05, 135.0)


def test_conditions():
    """{name: (path, speed, push, plant, tip_noise)}"""
    items = {}
    for path in TEST_PATHS:
        items[f"{path}_slow__nominal"] = (path, SLOW, None, None, None)
        items[f"{path}_fast__nominal"] = (path, FAST, None, None, None)
        for d in (0.025, 0.05, 0.075, 0.1):
            items[f"{path}_slow__delay{int(d*1000)}ms"] = (
                path, SLOW, None, {"overrides": {"actuator_delay_s": d}}, None)
        items[f"{path}_fast__delay50ms"] = (
            path, FAST, None, {"overrides": {"actuator_delay_s": 0.05}}, None)
        for k in range(3):
            noise = {"pos_std_m": 1e-4, "vel_std_m_s": 0.0, "seed": 300+k}
            items[f"{path}_slow__tipnoise#{k}"] = (path, SLOW, None, None, noise)
            items[f"{path}_fast__tipnoise#{k}"] = (path, FAST, None, None, noise)
        items[f"{path}_slow__push"] = (path, SLOW, PUSH, None, None)
        items[f"{path}_slow__lag1.0s"] = (path, SLOW, None, {"arm": {"tau_pneumatic": 1.0/0.6}}, None)
        items[f"{path}_slow__gain0.85"] = (
            path, SLOW, None, {"overrides": {"actuator_pressure_gain": 0.85}}, None)
    return items


def evaluate_policy(policy, path, speed, push, plant, tip_noise, seed=3, residual=False):
    """Same evaluator and plant builder as studies/study_lib.evaluate, for an RL controller."""
    space = study_lib.nb()
    controller, reset = make_rl_controller(policy, tip_noise, residual=residual)
    space["make_sim"] = lambda control_hz=100.0, seed=0: study_lib.build_sim(plant, control_hz, seed)
    try:
        force = study_lib.push_force(*push) if push else None
        return space["evaluate_controller"](controller, study_lib.ClosedPath(path, speed),
                                            reset=reset, duration_s=20.0, seed=seed,
                                            disturbance=force)
    finally:
        space["make_sim"] = space["_real_make_sim"]


def job(task):
    name, who, source, (path, speed, push, plant, noise) = task
    if source["type"] == "design":
        force = study_lib.push_force(*push) if push else None
        result = study_lib.evaluate(source["design"], path, speed, force, plant, 3, noise)
    else:
        policy = "teacher" if source["type"] == "teacher" else NumpyPolicy.load(source["path"])
        result = evaluate_policy(policy, path, speed, push, plant, noise,
                                 residual=source.get("residual", False))
    out = study_lib.metrics(result)
    out["tips"] = np.asarray(result["tips"]).tolist()
    out["times"] = np.asarray(result["times"]).tolist()
    return name, who, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=str(HERE/"runs"/"final"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4)-2))
    p.add_argument("--force", action="store_true", help="rerun although results exist")
    p.add_argument("--smoke", action="store_true", help="two conditions, to check the script")
    p.add_argument("--stage1", default=str(HERE/"runs"/"final"/"rl_policy.npz"),
                   help="stage-1 policy, compared when --run holds a stage-2 (residual) policy")
    args = p.parse_args()
    run = Path(args.run)
    target = run/("test_results_smoke.json" if args.smoke else "test_results.json")
    if target.exists() and not args.force:
        sys.exit(f"{target} exists: the test set is meant to be used once (--force to rerun).")
    pid = json.loads((HERE.parent/"results"/"study"/"phase2.json").read_text())
    info = json.loads((run/"stage2.json").read_text()) if (run/"stage2.json").exists() else {}
    if info.get("no_delay"):
        learned = {
            "RL no-delay (residual)": {"type": "npz", "path": str(run/"rl_policy.npz"),
                                       "residual": True},
            "RL stage 2 (residual)": {"type": "npz", "residual": True,
                                      "path": str(HERE/"runs"/"stage2"/"rl_policy.npz")},
            "RL stage 1 (PPO)": {"type": "npz", "path": args.stage1}}
    elif info:
        learned = {
            "RL stage 2 (residual)": {"type": "npz", "path": str(run/"rl_policy.npz"),
                                      "residual": True},
            "RL stage 1 (PPO)": {"type": "npz", "path": args.stage1}}
    else:
        learned = {"RL (PPO)": {"type": "npz", "path": str(run/"rl_policy.npz")},
                   "BC only": {"type": "npz", "path": str(run/"bc_policy.npz")}}
    controllers = {
        **learned,
        "CEM (submitted)": {"type": "design", "design": study_lib.design(CEM_GAINS)},
        "PID+FF": {"type": "design", "design": pid["searches"]["pidff_s20261113"]["design"]},
        "PID": {"type": "design", "design": pid["searches"]["pid_s20261113"]["design"]},
    }
    conditions = test_conditions()
    if args.smoke:
        conditions = dict(list(conditions.items())[:2])
    tasks = [(name, who, source, cond) for name, cond in conditions.items()
             for who, source in controllers.items()]
    # Check: the RL feature wrapper running the CEM law reproduces the submitted controller.
    first = next(iter(conditions.items()))
    tasks.append((first[0], "CEM via RL wrapper (check)", {"type": "teacher"}, first[1]))
    started = time.time()
    results = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for i, (name, who, out) in enumerate(pool.map(job, tasks)):
            results.setdefault(who, {})[name] = out
            if (i+1) % 20 == 0:
                print(f"{i+1}/{len(tasks)} ({(time.time()-started)/60:.1f} min)", flush=True)

    check_a = results["CEM via RL wrapper (check)"][first[0]]["rmse_mm"]
    check_b = results["CEM (submitted)"][first[0]]["rmse_mm"]
    rows, table = {}, []
    for who, runs in results.items():
        if who.endswith("(check)"):
            continue
        groups = {}
        for name, m in runs.items():
            groups.setdefault(name.split("__")[1].split("#")[0], []).append(m)
        stats = {g: {k: float(np.mean([m[k] for m in ms])) for k in
                     ("rmse_mm", "after2s_mm", "slew_psi_s", "limits_pct")}
                 for g, ms in groups.items()}
        peaks = []
        for name, m in runs.items():
            if name.endswith("__push"):
                base = runs[name.replace("__push", "__nominal")]
                sep = 1000*np.linalg.norm(np.asarray(m["tips"])-np.asarray(base["tips"]), axis=1)
                peaks.append(float(sep[np.asarray(m["times"]) > 10.0].max()))
        stats["push_peak_mm"] = float(np.mean(peaks)) if peaks else None
        stats["nonfinite_runs"] = int(sum(not m["finite"] for m in runs.values()))
        rows[who] = stats
    for runs in results.values():
        for m in runs.values():
            m.pop("tips"), m.pop("times")
    data = {"test_fixed_on": TEST_FIXED_ON, "paths": TEST_PATHS, "speeds_m_s": [SLOW, FAST],
            "wrapper_check_rmse_mm": [check_a, check_b], "summary": rows, "runs": results,
            "policy_files": {w: s.get("path") for w, s in controllers.items()},
            "minutes": (time.time()-started)/60}
    target.write_text(json.dumps(data, indent=1))

    order = ["nominal", "delay25ms", "delay50ms", "delay75ms", "delay100ms", "tipnoise",
             "push", "lag1.0s", "gain0.85"]
    lines = [f"# RL test on new paths ({', '.join(TEST_PATHS)}), fixed {TEST_FIXED_ON}", "",
             f"Wrapper check (CEM law through RL features vs submitted controller, RMSE mm): "
             f"{check_a:.4f} vs {check_b:.4f}", "",
             "Error after 2 s (mm), mean over runs in each group; slew in psi/s.", "",
             "| Controller | " + " | ".join(order) + " | slew nominal | slew tip noise "
             "| push peak (mm) | non-finite |",
             "|---" * (len(order)+5) + "|"]
    for who, s in rows.items():
        cells = [f"{s[g]['after2s_mm']:.3f}" if g in s else "-" for g in order]
        lines.append(f"| {who} | " + " | ".join(cells) +
                     f" | {s['nominal']['slew_psi_s']:.1f} | "
                     f"{s.get('tipnoise', {}).get('slew_psi_s', float('nan')):.1f} | "
                     f"{s['push_peak_mm'] if s['push_peak_mm'] is None else round(s['push_peak_mm'], 2)}"
                     f" | {s['nonfinite_runs']} |")
    if not args.smoke:
        (run/"TEST_SUMMARY.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
