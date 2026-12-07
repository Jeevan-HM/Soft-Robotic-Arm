# Limit-cycle experiment, redesigned to match the robot in arXiv 2609.02157

Draft, 2026-12-03. Replaces the first limit-cycle runs of the same day, which
used the wrong robot configuration (see "What was wrong").

## The robot, as the paper describes it

| Item | Paper (MECC 2026, arXiv 2609.02157) |
|---|---|
| Arm | Fabric pneumatic arm, 4 segments (columns) of 5 pouches |
| Segment 1 | Passive **sensing column**: charged to a baseline P0 in {1, 2, 3} psi, then closed. Not driven by the waveform |
| Segment 1 topology | **Sealed** (each pouch has its own line, sealed separately; the repo calls this `parallel`) or **coupled** (one shared line, so air redistributes) |
| Segments 2–4 | Driven, one regulator each: input u(t) in R^3 |
| Sensors | 5 pressure transducers on Segment 1 (P1 nearest the tip, P5 nearest the base); OptiTrack with 3 rigid bodies (top reference, arm base, tip) |
| Rate | 100 Hz commands, pressures and mocap |
| Waveform | s(t, φ) = (p_max/2)(1 + sin(2π f t + φ)), f = 0.1 Hz |
| Patterns | **Axial**: Segment 3 alone. **Circular**: Segments 2, 3, 4 at φ = 0, 2π/3, 4π/3. **Triangular**: same phases, piecewise-linear ramps, T = 10 s |
| Amplitude | p_max in {5, 10} psi |
| Trial | 200 s; drop first and last 10 s; chronological 70/30 train/test split |
| Readout | 5 pouch pressures × 20 delay taps (0.2 s) = 100 features, standardised, ridge α = 0.01 |
| Metrics | NMSE of the bending angle; memory capacity (MC), K = 40 lags; mean inter-pouch Pearson r and CCC; participation ratio |
| Key results | Median NMSE 0.842 coupled vs 0.148 sealed; MC 5.1 ± 5.1 vs 22.9 ± 6.5 |

## What was wrong in the first runs

- **Wrong regulator layout.** They used the 8-regulator model fitted to the
  2026-11-13 calibration runs (`data/experiments/Run-01..04`, columns
  `desired_regulator_1..8_psi`). The repo names those regulators
  A1–A5, B, C, D (`soft_robotic_arm/robot_data.py`, `REGULATORS`): A1–A5 are
  the five Segment 1 pouches, each driven on its own, and B, C, D are
  Segments 2, 3, 4. That mapping is the repo's convention; it was never checked
  against the rig's wiring.
- **Segment 1 was driven.** Many cases drove A1–A5 sinusoidally. In the
  paper Segment 1 is passive and sealed, so those cases do not describe the
  paper's robot.
- **No sensing column.** That model only predicts each regulator's own
  pressure from its own command. It has no sealed pouch whose pressure
  responds to the arm bending, so it cannot produce the paper's reservoir
  state.
- **Different drives.** The phases were hand-tuned delays (B 0 s, C 6.8 s,
  D 3.2 s) rather than the paper's 0, 2π/3, 4π/3. The FEM sweep drove two
  columns in quadrature at 0.2 Hz with Segment 1 open.

Kept from the first runs: "B+C+D" is the paper's circular pattern with
different phases, and "C alone" is the paper's axial pattern.

## Models used now

| Engine | Model | Status |
|---|---|---|
| MuJoCo | 15-DOF `SoftArmSim` (`soft_robotic_arm/simulator.py`). Segment 1 is charged and sealed (`reservoir_column=0`, `topology="parallel"` or `"coupled"`); Segments 2–4 take a (3,) command at 100 Hz | Fitted to the real trial `data/prc_parallel/circular_2-10_parallel.csv` (circular, P0 = 2 psi, p_max = 10 psi, sealed). Replay: tip RMSE 5.9 mm, simulated orbit 1.57× too wide; Segment 1 pressure RMSE 0.13–0.17 psi, almost all of it a constant offset. That trial was used for fitting, so this is not independent validation. Fast: about 5 s per 200 s trial |
| SOFA | Exploratory FEM `SoftArmSim` (`soft-arm-sofa/soft_arm_sim.py`) with `charge_and_seal(P0, columns=(0,), topology=...)` | Not fitted to the robot: relative trends only. Slow: roughly 1–2.5 h per 200 s trial |

## Redesigned experiment

### E0. Model check against the paper (MuJoCo, full grid)

Run the paper's full grid: 3 patterns × P0 {1, 2, 3} × p_max {5, 10} × 2
topologies = 36 trials. Apply the paper's own readout and metrics (NMSE,
MC, inter-pouch r, participation ratio). Compare with the paper's Table 2 and
its per-pattern and per-P0 medians. If sealed vs coupled does not separate
as in the paper, the model is not ready for limit-cycle claims about the
reservoir, and we say so.

### E1. Driven limit cycles (MuJoCo full grid; SOFA subset)

For every E0 trial, measure the limit cycle in two spaces:
- **Tip space:** orbit size and shape, and cycle-to-cycle closure over the
  last cycles.
- **Reservoir space:** the closed orbit of the five Segment 1 pressures,
  plotted in its first two principal components. This is the analogue of the
  limit cycles in Wen's canonical machine.

Also measure how long the orbit takes to settle, and whether it returns to
the same orbit after a mechanical kick or a 1 s pressure pulse.

SOFA subset: circular pattern, P0 = 2 psi, p_max = 10 psi, both topologies.

### E2. How the drive shapes the limit cycle (Segments 2–4 only)

Vary only what the hardware can apply:
- Phase sets: 0/120/240° (paper), 0/90/180°, and two segments in quadrature.
- Amplitude ratio between segments.
- Frequency: 0.05, 0.1, 0.2 Hz. The paper used 0.1 Hz only and lists higher
  frequencies as future work.

### E3. Design variations (SOFA FEM, mirrors Wen's mass and chain study)

On the circular pattern, P0 = 2 psi:
- Tip payload +0, +50 %, +100 %, like Wen's added mass.
- P0 = 1, 2, 3 psi (stiffness).
- Sealed vs coupled (a different coupling between sensing elements, loosely
  like Wen's number of chains).
- Fabric stiffness ×0.5 and ×2.

Report each as a change from the FEM baseline.

### E4. Self-sustained limit cycle from Segment 1 sensing only (MuJoCo)

The earlier self-sustained loop read the arm's pose, which only motion
capture can give. Redo it with the paper's sensing: a ridge readout of the
five Segment 1 pressures (20 delay taps) outputs the three Segment 2–4
commands, replacing the sine generator. Test it from rest, after a kick, with
sensor noise, and with ±20 % pneumatic timing.

## Decisions needed before running

1. **p_max = 10 psi.** The paper used it, but `docs/hardware_integration.md`
   caps hardware commands at 9 psi. Run the simulation at 10 to match the
   paper, and plan hardware repeats at ≤ 9?
2. **SOFA FEM scope.** At 1–2.5 h per trial, E1's subset plus E3 is about
   10 trials, half a day to a day of computing. Shorten trials to 100 s for
   the FEM?
3. **Pouch numbering.** The paper puts P1 nearest the tip; the simulator
   assumes pouch 1 nearest the mount (`docs/hardware_integration.md`). This
   only changes labels in plots, but it must be fixed before comparing
   pouches with the paper's best sensor subsets.
