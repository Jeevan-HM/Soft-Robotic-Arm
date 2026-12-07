"""Paper-matched limit cycles in the exploratory SOFA FEM (arXiv 2609.02157).

Offline only. Column 0 (Segment 1) is charged to P0 and sealed (parallel or
coupled); columns 1-3 (Segments 2-4) take the paper's circular drive. The FEM
is NOT fitted to the robot: compare each variant with the FEM baseline only.

  E1 subset: circular, P0 = 2 psi, p_max = 10 psi, parallel and coupled
  E3 designs (parallel): tip payload +50/+100 %, P0 1 and 3 psi,
     fabric stiffness x0.5 and x2

    python run_paper_protocol_fem.py --output DIR            # all, parallel processes
    python run_paper_protocol_fem.py --output DIR --summarize-only
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mujoco" / "scripts"))
import paper_protocol as pp  # noqa: E402

CONTROL_HZ = 20
TRIAL_S = 100.0
TRIM_S = 10.0
BASE_TIP_MASS = 0.08
VARIANTS = {
    # name: (axis, ArmConfig overrides, P0 psi, topology)
    "baseline_parallel": ("topology", {}, 2.0, "parallel"),
    "baseline_coupled": ("topology", {}, 2.0, "coupled"),
    "payload_+50pct": ("tip payload", {"tip_mass": 1.5 * BASE_TIP_MASS}, 2.0, "parallel"),
    "payload_+100pct": ("tip payload", {"tip_mass": 2.0 * BASE_TIP_MASS}, 2.0, "parallel"),
    "charge_P0_1psi": ("charge P0", {}, 1.0, "parallel"),
    "charge_P0_3psi": ("charge P0", {}, 3.0, "parallel"),
    "fabric_stiffness_x0.5": ("fabric stiffness", {"young_modulus": 1.5e6}, 2.0, "parallel"),
    "fabric_stiffness_x2": ("fabric stiffness", {"young_modulus": 6.0e6}, 2.0, "parallel"),
}


def run_one(name, output, dt):
    sys.path.insert(0, str(HERE))
    from arm_config import ArmConfig
    from soft_arm_sim import SoftArmSim

    axis, overrides, p0, topology = VARIANTS[name]
    sim = SoftArmSim(ArmConfig(timestep=dt, **overrides), control_hz=CONTROL_HZ)
    sim.reset()
    started = time.time()
    rest = sim.charge_and_seal(p0, columns=(0,), topology=topology, settle_s=5.0)
    rest_dir = rest["tip_pos"] / np.linalg.norm(rest["tip_pos"])
    t = np.arange(int(TRIAL_S * CONTROL_HZ)) / CONTROL_HZ
    U = pp.drive("circular", 10.0, t)
    tip, S = np.empty((len(t), 3)), np.empty((len(t), 5))
    for k, u in enumerate(U):
        command = np.zeros((4, 5))
        command[1:] = u[:, None]          # Segments 2-4 = columns 1-3, all five levels
        o = sim.step(command)
        tip[k], S[k] = o["tip_pos"] * 1000, o["p_actual"][0]
        if k % (10 * CONTROL_HZ) == 0:
            print(f"{name}: {t[k]:.0f}/{TRIAL_S:.0f} s sim, {(time.time() - started) / 60:.1f} min", flush=True)
    theta = pp.tip_vector_angle_deg(tip, np.zeros(3), rest_dir)
    np.savez_compressed(output / f"{name}.npz", t=t, u=U, tip_mm=tip, reservoir_psi=S, theta_deg=theta)
    keep = slice(int(TRIM_S * CONTROL_HZ), len(t))
    period = int(round(CONTROL_HZ / pp.FREQUENCY_HZ))
    row = {"name": name, "design_axis": axis, "p0_psi": p0, "topology": topology, "status": "ok",
           "config_overrides": overrides, "wall_min": (time.time() - started) / 60,
           "theta_sd_deg": float(theta[keep].std()), "pressure_sd_psi": float(S[keep].std(0).mean()),
           **pp.cycle_metrics(tip[keep], S[keep], period, cycles=4)}
    C = np.corrcoef(S[keep].T)
    row["pearson_mean"] = float(C[~np.eye(5, dtype=bool)].mean())
    (output / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n")


def launch(name, args):
    if (args.output / f"{name}.json").exists():
        return name, "already done"
    log = (args.output / f"{name}.log").open("w")
    code = subprocess.run([sys.executable, __file__, "--one", name, "--output", str(args.output),
                           "--dt", str(args.dt)], stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0:
        (args.output / f"{name}.json").write_text(json.dumps({"name": name, "status": "failed", "exit": code}) + "\n")
    return name, code


def summarize(output):
    rows = [json.loads(p.read_text()) for p in sorted(output.glob("*.json")) if p.name != "summary.json"]
    base = next((r for r in rows if r["name"] == "baseline_parallel" and r["status"] == "ok"), None)
    for r in rows:
        if base and r["status"] == "ok":
            for key in ("tip_orbit_major_mm", "tip_orbit_minor_mm", "reservoir_orbit_rms_psi", "theta_sd_deg"):
                r[key + "_vs_baseline"] = r[key] / base[key] if base[key] else None
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(r["name"], r["status"], {k: round(v, 3) for k, v in r.items() if k.endswith("vs_baseline") and v})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt", type=float, default=0.005, help="FEM timestep, s")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.one:
        run_one(args.one, args.output, args.dt)
        return
    if not args.summarize_only:
        with ProcessPoolExecutor(args.workers) as pool:
            for name, result in pool.map(launch, VARIANTS, [args] * len(VARIANTS)):
                print(name, result, flush=True)
    summarize(args.output)


if __name__ == "__main__":
    main()
