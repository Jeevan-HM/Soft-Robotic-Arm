"""Convert a frozen Cartesian evaluation report and saved traces into slide data."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare(report_path: Path, output_path: Path, trace_case: str | None = None):
    report_path = report_path.resolve()
    report = json.loads(report_path.read_text())
    policy_path = Path(report["policy"]).resolve()
    policy = json.loads(policy_path.read_text())
    if hashlib.sha256(policy_path.read_bytes()).hexdigest() != report["frozen_policy_sha256"]:
        raise ValueError("Evaluation policy hash does not match the supplied policy.")
    if report["task"] != "3D Cartesian tip-position tracking":
        raise ValueError("Expected Cartesian tip-position evaluation.")
    rows = report["results"]
    by_kind = defaultdict(list)
    by_family_kind = defaultdict(list)
    matched = defaultdict(set)
    for row in rows:
        by_kind[row["controller"]].append(row)
        by_family_kind[(row["case"]["family"], row["controller"])].append(row["rmse_mm"])
        matched[row["case"]["name"]].add(row["controller"])
    if not matched or any(k != {"learned", "initial", "pid", "neutral"} for k in matched.values()):
        raise ValueError("Evaluation does not contain four matched controllers for every case.")
    if any(not np.isfinite(row["rmse_mm"]) for row in rows):
        raise ValueError("Nonfinite reported error.")
    # Do not compare a short failed rollout with a completed episode through RMSE.
    if any(not row["completed"] for row in rows):
        raise ValueError("Results include incomplete runs. Use a completion-aware comparison before making slides.")
    learned = by_kind["learned"]
    n = len(learned)
    duration = sorted({row["case"]["duration_s"] for row in learned})
    if len(duration) != 1:
        raise ValueError("This deck expects one common evaluation duration.")
    summary = report["summary"]
    mean = lambda k: float(np.mean([r["rmse_mm"] for r in by_kind[k]]))
    for k in ["learned", "initial", "pid", "neutral"]:
        if not np.isclose(mean(k), summary[f"{k}_mean_rmse_mm"]):
            raise ValueError(f"Summary mismatch for {k}.")
    reduction = 100 * (1 - mean("learned") / mean("pid"))
    comparison = f"{abs(reduction):.1f}% {'lower' if reduction >= 0 else 'higher'}"
    initial_reduction=100*(1-mean("learned")/mean("initial"))
    initial_comparison=f"{abs(initial_reduction):.1f}% {'reduction' if initial_reduction>=0 else 'increase'}"
    total_faults = sum(r["faults"] for r in learned)
    total_violations = sum(r["command_slew_violations"] for r in learned)
    families = list(dict.fromkeys(r["case"]["family"] for r in learned))
    labels = {"sine":"Sine", "multisine":"Multisine", "complex":"Complex", "chirp":"Chirp", "waypoints":"Waypoints", "quintic":"Quintic", "ellipse":"3D ellipse"}

    # Fixed by a meaningful unseen family, not the smallest tracking error.
    trace_case = trace_case or "test-ellipse-0"
    trace_result = next(r for r in learned if r["case"]["name"] == trace_case)
    trace_pid_result = next(r for r in by_kind["pid"] if r["case"]["name"] == trace_case)
    trace_path = report_path.parent / f"{trace_case}-learned.npz"
    pid_trace_path = report_path.parent / f"{trace_case}-pid.npz"
    learned_trace = np.load(trace_path)["trace"]
    pid_trace = np.load(pid_trace_path)["trace"]
    if not np.allclose(learned_trace[:, :4], pid_trace[:, :4]):
        raise ValueError("Trace timing or reference differs between matched controllers.")
    error = learned_trace[:, 1:4] - learned_trace[:, 4:7]
    if not np.isclose(np.sqrt(np.mean(np.sum(error ** 2, axis=1))), trace_result["rmse_mm"]):
        raise ValueError("Saved trace does not reproduce its reported 3D RMSE.")
    # Keep the native chart responsive while preserving the complete source NPZ.
    keep = np.unique(np.r_[np.arange(0, len(learned_trace), 5), len(learned_trace) - 1])
    trace = learned_trace[keep]
    pid = pid_trace[keep]
    meta = policy["metadata"]
    scale = meta["amplitude_axis_limits_mm"]
    data = json.loads((Path(__file__).parent / "slide-data.pending.json").read_text())
    data.update({
        "status":"verified",
        "outputFilename":"RAS556_Tip_Position_Update.pptx",
        "overview":[
            "Track 3D tip-position references with the calibrated soft robot in MuJoCo.",
            "Train on sine, multisine, and constant references with varied dynamics.",
            f"Evaluate {n} frozen test scenarios, including path families absent from training."
        ],
        "methodLeft":[
            "CEM learns nine preview and feedback parameters.",
            "A local 3×3 Jacobian converts Cartesian effort to three pressures.",
            "The policy sees 1.2 seconds of reference preview."
        ],
        "methodRight":[
            f"Full-test 3D RMSE\nInitial policy: {mean('initial'):.3f} mm\nAfter CEM: {mean('learned'):.3f} mm",
            f"CEM adds a {initial_comparison} relative to the initial policy.",
            f"Tuned Cartesian PID: {mean('pid'):.3f} mm\nNeutral commands: {mean('neutral'):.3f} mm"
        ],
        "simulation":[
            "MuJoCo simulates the calibrated3 pressure-driven soft arm at 100 Hz.",
            f"Nominal reference offsets: x ±{scale[0]:g} mm, y ±{scale[1]:g} mm, z ±{scale[2]:g} mm from home.",
            "Tests include nominal and varied mass, stiffness, and pneumatic dynamics."
        ],
        "results":{
            "title":"Frozen tip-tracking evaluation",
            "categories":[labels.get(f,f) for f in families],
            "series":[
                {"name":"Cartesian PID","values":[float(np.mean(by_family_kind[(f,"pid")])) for f in families],"color":"#747474"},
                {"name":"Learned policy","values":[float(np.mean(by_family_kind[(f,"learned")])) for f in families],"color":"#8C1D40"}
            ],
            "caption":f"{n} test scenarios × {duration[0]:g} s. Mean 3D RMSE: {mean('learned'):.3f} mm vs PID {mean('pid'):.3f} mm ({comparison}).\n{n}/{n} complete, {total_faults} faults, {total_violations} command/rate violations. Worst instantaneous error: {summary['learned_worst_max_error_mm']:.3f} mm.",
            "notes":f"Each bar is the arithmetic mean of full-episode 3D positional RMSE within a reference family. Nominal and randomized domain pairs share a reference, so {n} scenarios do not mean {n} distinct paths. Seven families include two training family types with new seeds (sine and multisine) and five unseen family types (complex, chirp, waypoints, quintic, ellipse). Every scenario runs with all four controllers, for {len(rows)} rollouts. Startup is included. Initial policy mean: {mean('initial'):.6f} mm. Neutral mean: {mean('neutral'):.6f} mm. Worst learned case RMSE: {summary['learned_worst_rmse_mm']:.6f} mm. Worst instantaneous error: {summary['learned_worst_max_error_mm']:.6f} mm. Worst steady RMSE (from {report['steady_from_s']:g} s): {summary['learned_worst_steady_rmse_mm']:.6f} mm. Acceptance criteria: {json.dumps(report['acceptance'])}. Policy SHA-256: {report['frozen_policy_sha256']}."
        },
        "trace":{
            "title":"Unseen 3D trajectory",
            "time_s":trace[:,0].tolist(),
            "series":[
                {"name":"Reference","values":trace[:,2].tolist(),"color":"#191919"},
                {"name":"Learned policy","values":trace[:,5].tolist(),"color":"#8C1D40"},
                {"name":"Cartesian PID","values":pid[:,5].tolist(),"color":"#747474"}
            ],
            "yAxisTitle":"Tip y deviation from home (mm)",
            "caption":f"{trace_case}: y coordinate shown. Full 3D RMSE: learned {trace_result['rmse_mm']:.3f} mm, PID {trace_pid_result['rmse_mm']:.3f} mm.",
            "notes":f"Fixed illustrative case {trace_case}, an ellipse family absent from training, selected for its path type rather than its measured error. Native plot displays every fifth 100 Hz sample plus the final sample. Metrics use every sample. Full Cartesian reference and measured XYZ traces remain in the source NPZ files."
        },
        "limits":[
            "Simulation-only results use one training seed.",
            "Finite tests cannot prove tracking of every possible reference.",
            "The policy needs 1.2 seconds of preview and a local, feasible workspace.",
            "Physical command replay has 3.34 mm lateral and 1.17 mm axial calibration error.",
            "Next: improve calibration and validate larger motions before hardware trials."
        ],
        "methodNotes":f"Training seed {meta['training_seed']}, {meta['generation']} generations, {meta['training_steps']} transition samples. Local static Jacobian identification uses three ±0.5 psi perturbations. CEM learns the structured Cartesian policy from complete episode returns; training uses sine, multisine, and constant signals. Validation selects checkpoints and Cartesian PID gains. Frozen tests do not select parameters. The policy uses explicit reference preview, observed tip position/velocity, prior pressure commands, and bounded integral state.",
        "simulationNotes":f"Nominal axis offsets in mm: {scale}. Training base frequencies: {meta['base_frequency_hz']}. Randomization: {meta['domain_randomization']}. Each episode starts from its own settled home and scores relative offsets. Pressure and state safety protection remains separate from the policy.",
        "limitNotes":"No finite evaluation proves arbitrary-reference tracking. These experiments use one training seed and cover a local 3D position envelope with smooth reference signals, explicit reference preview, and selected simulation parameter ranges. Hardware transfer, arbitrary jumps, unbounded frequencies, and positions outside the reachable workspace are unverified. The existing project README reports calibration across 36 experiments: desired-command replay has 3.34 mm lateral and 1.17 mm axial error. These physical-model calibration errors differ from simulation tracking RMSE and must not be combined with or substituted for it.",
        "evidencePaths":[str(report_path),str(policy_path),str(trace_path),str(pid_trace_path),str(Path(__file__).resolve().parents[1]/'tip_experiment.py'),str(Path(__file__).resolve().parents[2]/'README.md')]
    })
    output_path.write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps({"slide_data":str(output_path.resolve()),"mean_learned_rmse_mm":mean('learned'),"reduction_vs_pid_percent":reduction,"passed":report['passed']}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--output",type=Path,default=Path(__file__).parent/"slide-data.json")
    parser.add_argument("--trace-case",default="test-ellipse-0")
    args=parser.parse_args()
    prepare(args.report,args.output,args.trace_case)
