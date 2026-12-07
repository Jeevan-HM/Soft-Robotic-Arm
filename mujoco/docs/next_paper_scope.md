# Next paper: scope, target and timeline (draft for Jeevan + Wenlong)

Status: draft from the 2026-11 VT-ASU meeting action items. Check every venue
deadline on its official page before committing; the dates below are typical
yearly windows, not confirmed ones.

## Working title

**Harmonic reach of a pneumatic soft arm: linking a canonical physical
reservoir to a calibrated soft robot in simulation and hardware**

## Question

Does the harmonic reach (the highest harmonic of a sinusoidal input that a
linear readout can reproduce with held-out R^2 >= 0.95) give a quantitative
bridge between Wen's canonical mass-spring machine and our pneumatic arm?
And which part of the arm — the sensors we read out, the drive, or the
design — sets that reach?

## Claims we can test now (simulation, done or running)

1. MuJoCo and SOFA calibrated models agree on limit cycles and on harmonic
   reach (shown 2026-11-23 for limit cycles, 2026-12-03 for reach).
2. The tip motion contains clear higher harmonics, yet a linear readout of
   the tip alone cannot reproduce them: reach is limited by the number of
   independent state channels, not by harmonic content.
3. Adding sensed pressures (and, as an upper bound, latent states) raises
   the reach. This motivates the dense shape-field readout from SOFA and the
   passive sealed-pouch sensors on the robot.
4. Design changes (stiffness, mass, damping, actuator placement, sealed
   passive column) change limit-cycle shape and harmonic content
   (exploratory FEM sweep; unfitted, so relative trends only).

## What hardware must show (needs Suyi / lab time)

- Same protocol on the robot: single-regulator sinusoid
  u(t) = peak (1 - cos 2 pi f t)/2 at f in {0.05, 0.1, 0.2, 0.5} Hz,
  10 psi, 60 s washout, >= 30 cycles; record mocap tip pose + all pouch
  pressures (including the five passive S1 pouches).
- Compute reach with `mujoco/scripts/run_harmonic_reach.py` logic on the
  recorded data (same targets and 70/30 split; real sensor noise replaces
  the noise the simulation adds).
- This also closes the biggest model caveat: the calibration used only
  0/10 psi steps, so all sinusoidal results are extrapolation until then.

## Out of scope for this paper (keep for later)

Topology optimisation, fault detection, sim-to-real policy training. Per
Wenlong: show the current robot's capability first.

## Proposed timeline (to agree with Wenlong)

| When | Milestone |
|---|---|
| Wk of 2026-12-07 | Read Dr. Lee's harmonic-reach paper (via Wen); align the definition (target phase, threshold, readout) with Wen. Follow-up meeting. |
| Mid-Dec 2026 | Lock the simulation results: reach vs frequency, drive, readout set; FEM design sweep; slides to the group. |
| Jan 2027 | Hardware sinusoid campaign on the robot; compute measured reach. |
| Feb 2027 | Draft, figures, internal review (Wenlong, Suyi, Wen). |
| ~1 Mar 2027 (verify) | Submit: IEEE RA-L with IROS 2027 option, or IROS directly. Fallback: RoboSoft 2028 / Soft Robotics journal (rolling). |

## Open decisions for the scoping call

- Target venue and lead/co-author order (VT and ASU contributions).
- Primary target convention: phase-locked to the input (our default) or
  best-phase; should time-delay taps count as part of the readout?
- Is the R^2 = 0.95 cutoff fixed, or do we report the full R^2-vs-k curve?
- Hardware time and who runs it.
