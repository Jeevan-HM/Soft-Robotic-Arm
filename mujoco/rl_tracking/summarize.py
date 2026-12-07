"""Build human-readable evidence and slide inputs from frozen evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(folder, training):
    folder = Path(folder)
    training = Path(training)
    report = json.loads((folder / "results.json").read_text())
    history = json.loads((training / "training.json").read_text())
    results = report["results"]
    summary = report["summary"]
    families = list(dict.fromkeys(r["case"]["family"] for r in results))
    kinds = ["learned", "initial", "pid", "neutral"]
    average = lambda family, kind: float(
        np.mean(
            [
                r["rmse_mm"]
                for r in results
                if r["controller"] == kind and r["case"]["family"] == family
            ]
        )
    )
    learned = [r for r in results if r["controller"] == "learned"]
    reduction = 100 * (
        1 - summary["learned_mean_rmse_mm"] / summary["pid_mean_rmse_mm"]
    )
    initial_reduction = 100 * (
        1 - summary["learned_mean_rmse_mm"] / summary["initial_mean_rmse_mm"]
    )
    lines = [
        "# Cartesian tip-position tracking evaluation",
        "",
        "Simulation evidence from a frozen controller. Results use the calibrated three-actuator MuJoCo plant, including its 0.5 s nominal pressure transport delay and 0.6 s pneumatic time constant.",
        "",
        f"Acceptance: **{'passed' if report['passed'] else 'not passed'}**. {len(learned)} held-out 30 s reference/domain scenarios include startup in every full-episode metric. Half use nominal dynamics and half use independently randomized domains. Each nominal/randomized pair shares its reference.",
        "",
        f"Mean 3D Euclidean RMSE: **{summary['learned_mean_rmse_mm']:.3f} mm** learned, {summary['pid_mean_rmse_mm']:.3f} mm Cartesian PID, {summary['initial_mean_rmse_mm']:.3f} mm initial structured policy, {summary['neutral_mean_rmse_mm']:.3f} mm neutral hold.",
        "",
        f"The learned policy reduces mean error by {reduction:.1f}% versus the tuned PID and {initial_reduction:.1f}% versus its initial parameters. Worst full-episode RMSE is {summary['learned_worst_rmse_mm']:.3f} mm. Worst instantaneous error is {summary['learned_worst_max_error_mm']:.3f} mm. Worst steady-window RMSE (t ≥ 3 s) is {summary['learned_worst_steady_rmse_mm']:.3f} mm.",
        "",
        "| Reference family | Learned RMSE (mm) | Initial policy (mm) | PID (mm) | Neutral (mm) |",
        "|---|---:|---:|---:|---:|",
    ]
    for f in families:
        lines.append(
            f"| {f} | " + " | ".join(f"{average(f, k):.3f}" for k in kinds) + " |"
        )
    lines += [
        "",
        "## Scope and method",
        "",
        "CEM learns nine parameters of a compact preview and feedback policy from complete episode returns. This is episode-based RL policy search. A separately identified, fixed 3×3 local Jacobian allocates Cartesian efforts to S2–S4 pressures. The policy receives measured tip position/velocity, previous applied pressures, and five supplied reference samples up to 1.2 s ahead. It receives no waveform identity or MuJoCo generalized state.",
        "",
        f"Training used {history['history'][-1]['training_steps']:,} transitions over {len(history['history'])} generations, one random training seed, and sine/multisine/constant path families. Reference amplitudes, phases, frequencies and plant parameters vary across training episodes. Validation uses separate seeds and selects the frozen checkpoint. Final test seeds and novel path families never select that checkpoint. Cartesian PID gains {report['pid_gains']} also select on validation only.",
        "",
        "The optimized cost is mean squared Euclidean tip error in mm², plus 0.002 times squared pressure-command increments, plus 1,000 times missing-horizon fraction and 1,000 per fault. It does not use the old bend-angle reward. No faulted or incomplete prefix can pass acceptance.",
        "",
        "Tested position offsets relative to the settled home are bounded by ±[1.5, 2.5, 0.6] mm in x/y/z (maximum corner radius 2.98 mm). Sine base frequencies are 0.05/0.09/0.12 Hz, multisine components reach 0.204 Hz, complex components reach 0.24 Hz, and chirps span 0.03–0.18 Hz. Smooth waypoints, signed quintic moves, and 3D ellipses exercise unseen shapes.",
        "",
        "Randomized cases vary mass and stiffness by ±10%, pneumatic lag and transport delay by ±15%, sealed S1 precharge from 1.8 to 2.2 psi, and pressure noise from 0.001 to 0.004 psi. These are simulator perturbations, not measured uncertainty intervals.",
        "",
        f"All learned runs: {sum(r['completed'] for r in learned)}/{len(learned)} full horizons, {sum(r['faults'] for r in learned)} faults, {sum(r['command_slew_violations'] for r in learned)} pressure-command/slew violations. Maximum measured chamber pressure: {max(r['max_measured_pressure_psi'] for r in learned):.3f} psi. Maximum out-of-plane bend: {max(r['max_oop_deg'] for r in learned):.3f}°.",
        "",
        "Calibrated command ceilings invert regulator gain/bias to keep chamber targets within 9 psi: approximately [7.6372, 8.0674, 7.4740] psi. Normal command slew is 6 psi/s fill and 8 psi/s vent. Resulting-state protection checks every returned state. Emergency fallback remains a latched neutral command, not a proven hardware shutdown.",
        "",
        "## Limits",
        "",
        "Finite tests cannot establish tracking of every possible reference. Performance applies to the tested local workspace, smooth motion bandwidth, available reference preview, and simulated conditions. Discontinuous, fast, unreachable, or unpreviewed targets need separate evaluation. The study trains one RL seed. The physical twin's previously reported approximately 3.34 mm lateral replay discrepancy is separate from the submillimetre simulation controller error. No hardware validation or hardware command occurred.",
        "",
        "The initial structured policy is already strong because it includes plant identification and preview. The initial-policy comparison isolates the additional benefit of learned parameters. The prior angle-based PPO checkpoints are historical diagnostics and do not provide a matched Cartesian baseline.",
        "",
        "## Reproduction and evidence",
        "",
        "See `../../README.md` for commands. `results.json` contains every case, acceptance gate, policy hash, metric definition and trace columns. Compressed `.npz` files contain all original traces. Training settings, exact source snapshot, source hashes and the frozen policy are in the training directory.",
        "",
        f"Frozen policy SHA-256: `{report['frozen_policy_sha256']}`.",
        "",
    ]
    (folder / "report.md").write_text("\n".join(lines))

    # Scientific evidence charts. The presentation separately uses native,
    # editable charts from these exact numeric arrays.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    case = "test-complex-4"
    trace = np.load(folder / f"{case}-learned.npz")["trace"]
    pid = np.load(folder / f"{case}-pid.npz")["trace"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = {
        "learned": "#8C1D40",
        "initial": "#FFC627",
        "pid": "#747474",
        "neutral": "#b9b9b9",
    }
    ax = axes[0, 0]
    x = np.arange(len(families))
    for i, k in enumerate(["pid", "initial", "learned"]):
        ax.bar(
            x + (i - 1) * 0.23,
            [average(f, k) for f in families],
            0.23,
            label=k.capitalize(),
            color=colors[k],
        )
    ax.set_xticks(x, families, rotation=25, ha="right")
    ax.set_ylabel("3D Euclidean RMSE (mm)")
    ax.legend(fontsize=9)
    ax.set_title("42 frozen scenarios, matched 30 s trials")
    ax = axes[0, 1]
    ax.plot(trace[:, 0], trace[:, 2], "--", color="#191919", label="Reference")
    ax.plot(pid[:, 0], pid[:, 5], color=colors["pid"], label="PID")
    ax.plot(trace[:, 0], trace[:, 5], color=colors["learned"], label="Learned")
    ax.set(
        xlabel="Time (s)",
        ylabel="y offset from home (mm)",
        title="Unseen complex path in a randomized domain",
    )
    ax.legend(fontsize=9)
    ax = axes[1, 0]
    for k in ["pid", "initial", "learned"]:
        t = np.load(folder / f"{case}-{k}.npz")["trace"]
        ax.plot(
            t[:, 0],
            np.linalg.norm(t[:, 1:4] - t[:, 4:7], axis=1),
            label=k.capitalize(),
            color=colors[k],
        )
    ax.set(
        xlabel="Time (s)",
        ylabel="Euclidean error (mm)",
        title="Full 3D error, including startup",
    )
    ax.legend(fontsize=9)
    ax = axes[1, 1]
    ax.plot(
        [h["generation"] for h in history["history"]],
        [h["validation_cost"] for h in history["history"]],
        "o-",
        color=colors["learned"],
    )
    ax.set(
        xlabel="Training generation",
        ylabel="Validation cost (mm² + penalties)",
        title="Checkpoint selection uses validation only",
    )
    for ax in axes.ravel():
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(folder / "tracking-results.png", dpi=160)
    plt.close(fig)

    pending = Path(__file__).parent / "slides/slide-data.pending.json"
    data = json.loads(pending.read_text())
    data.update(
        {
            "status": "verified",
            "outputFilename": "RAS556_Tip_Tracking_Update.pptx",
            "overviewNotes": "User prioritized tip-position tracking. "
            + str(folder.resolve() / "report.md"),
            "methodNotes": "CEM uses complete Cartesian episode costs. Fixed Jacobian identification and initial policy are separate contributions. One RL training seed. PID gains select on separate validation cases.",
            "simulation": [
                "Calibrated MuJoCo arm at 100 Hz with S1 sealed and S2–S4 active.",
                "Nominal pressure transport delay is 0.5 s. Pneumatic lag is 0.6 s.",
                "Training varies mass, stiffness, pressure dynamics, precharge, and noise.",
                "Calibrated command bounds and slew limits protect every returned state.",
            ],
            "limits": [
                "Tested offsets: ±1.5 mm x, ±2.5 mm y, ±0.6 mm z around home.",
                "The controller requires supplied reference preview up to 1.2 s.",
                "Finite tests and one training seed do not prove tracking of every reference.",
                "Physical calibration error and hardware performance need separate validation.",
            ],
            "evidencePaths": [
                str(folder.resolve() / "results.json"),
                str(training.resolve() / "training.json"),
                str(folder.resolve() / "report.md"),
            ],
        }
    )
    data["results"] = {
        "title": "Unseen tip-position tracking",
        "yAxisTitle": "3D tip RMSE (mm)",
        "categories": [f.capitalize() for f in families],
        "series": [
            {
                "name": "Cartesian PID",
                "values": [average(f, "pid") for f in families],
                "color": "#747474",
            },
            {
                "name": "Initial policy",
                "values": [average(f, "initial") for f in families],
                "color": "#FFC627",
            },
            {
                "name": "Learned policy",
                "values": [average(f, "learned") for f in families],
                "color": "#8C1D40",
            },
        ],
        "caption": f"42 held-out 30 s scenarios. Mean learned RMSE {summary['learned_mean_rmse_mm']:.3f} mm. {reduction:.1f}% lower than PID.\nAll {sum(r['completed'] for r in learned)}/42 complete. {sum(r['faults'] for r in learned)} faults. Startup included.",
        "notes": "Euclidean 3D RMSE, grouped by family across 3 nominal and 3 randomized cases. "
        + str(folder.resolve() / "results.json"),
    }
    chosen = next(r for r in learned if r["case"]["name"] == case)
    stride = 20
    data["trace"] = {
        "title": "Unseen complex trajectory",
        "yAxisTitle": "y offset from home (mm)",
        "time_s": trace[::stride, 0].tolist(),
        "series": [
            {"name": "Reference", "values": trace[::stride, 2].tolist()},
            {"name": "Learned policy", "values": trace[::stride, 5].tolist()},
            {"name": "Cartesian PID", "values": pid[::stride, 5].tolist()},
        ],
        "caption": f"New complex path in a randomized domain. Full 3D RMSE: {chosen['rmse_mm']:.3f} mm.\nThe chart shows the y coordinate. The metric includes x, y, and z.",
        "notes": f"Frozen test {case}. No test data selected the checkpoint. Trace display decimated to5Hz. Full100Hz traces: "
        + str(folder.resolve()),
    }
    target = Path(__file__).parent / "slides/slide-data.json"
    target.write_text(json.dumps(data, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": str(folder / "report.md"),
                "plot": str(folder / "tracking-results.png"),
                "slide_data": str(target),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    p.add_argument("--training", required=True)
    args = p.parse_args()
    summarize(args.results, args.training)
