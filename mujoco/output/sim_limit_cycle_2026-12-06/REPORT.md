# Limit-cycle drives replayed in MuJoCo and SOFA (2026-12-06)

## What was run

- All 30 analysed robot runs from 2026-12-04, replayed in the **calibrated tip-pose model**:
  - MuJoCo: `soft_robotic_arm.robot_simulator.RobotArmSim`
  - SOFA: `soft-arm-sofa/calibrated_arm.RobotArmSim`
  - Both run at 20 Hz with the default calibration `robot_response.json`, fitted on 2026-11-19 data.
- Two input modes per run:
  - **cmd**: the logged regulator setpoints, passed to `sim.step`. This is the honest prediction.
  - **meas**: the logged raw sensor pressures, passed to `sim.step_measured`. This is a mechanics-only diagnostic.
- Robot and sim tips are both in mm, in the sim frame, minus the median over that run's baseline phase.
- Every metric is computed the same way on the robot and on the sim.
- The FEM model (`soft_arm_sim.py`) and the unfitted models were **not** used here.

Files:
- `scripts/sim_limit_cycle_replay.py` replays the runs; output goes to `traces/*.npz`.
- `analyze_sim.py` computes the comparison; output goes to `sim_results.json`, `sim_table.md` and the `fig_sim_*.png` figures.

## Results

1. **MuJoCo and SOFA give the same answer.**
   - The largest tip difference across all 30 runs and both modes is 0.105 mm.
   - Both engines wrap one identical identified response model, so on their own they are not two independent checks.
2. **The sim does form limit cycles.**
   - Excluding flagged runs, consecutive late cycles differ by a median of 0.007 mm (cmd mode).
   - Cycle 3 is within 0.02–0.12 mm of the final loop shape.
   - No half-harmonic (period-doubling) content appears.
3. **The sim's loops are cleaner than the robot's.**
   - The sim has essentially no creep: its loop centre moves 0–0.02 mm between cycles 5 and 18. The robot's moves 0.8–3.2 mm.
   - After the cycle-10 pulse, the sim loop and its centre both return to within 0.01 mm by +2 cycles.
   - The robot's loop shape also recovers in 1–2 cycles, but its centre stays about 0.6–0.7 mm off (medians).
4. **The sim does not match the robot's loops quantitatively** (`fig_sim_1_loops.png`, `sim_table.md`).
   - Shape R², cmd mode: median 0.27 (unflagged runs).
   - Swing, sim/robot: 0.49–2.5×, median 1.34.
   - Loop centre: off by a median of about 16 mm.
   - Bend direction: wrong for S2 (sim moves along x only) and for S4.
   - The 9 psi circles: the sim swings 1.7× the robot. The robot showed segments interacting at 9 psi; the sim does not.
   - meas mode is worse: swing is 1.3–2.6× the robot's, with negative median shape R².
5. **The sim's pressure model is stale.**
   - In cmd mode, the sim's predicted late-cycle peak sensor pressure is too low for S2–S4. At 9 psi:
     - S2: 7.3 psi predicted vs 10.4 measured.
     - S4: 6.2 psi predicted vs 8.8 measured.
   - This fits the calibration having been fitted on November runs, before the Pi psi→volt conversion was fixed. That conversion was correct only at 10 psi.

## Conclusion

- The current simulators reproduce the qualitative limit-cycle behaviour: a stable periodic orbit, fast settling and pulse recovery.
- They cannot yet stand in for the robot:
  - Gain, direction and centre are off.
  - There is no creep and no 9 psi interaction between segments.
- Before varying the design in SOFA, refit the calibration on the December data, which now has a correct pressure range and calibrated sensors.
- SOFA's FEM model is a separate path for design variation, and it is unfitted.

## Caveats

- The default mount context was used (`reset` with no `mount_geometry`). If the December rig is mounted differently, part of the offset and direction error may come from that.
- The robot repeatability numbers here are 3D and not detrended: late closure is 0.06–0.28 mm. They are not the same metric as the earlier report's 0.03–0.09 mm figure.

## Update 2026-12-07: refit on the December runs

The calibration was refitted on the December data, which has fixed regulators and calibrated sensors.
- **Script:** `scripts/calibrate_december.py`.
- **Output:** `output/robot_calibration_2026-12-06/robot_response_dec.json`.

The fit reuses the existing fitting code with two changes:
- **Tip-only tracking.** The December runs logged only the tip marker. Tip motion is measured in the motion-capture frame, and the absolute rest pose is taken from the November model.
- **Delayed commands.** The old motion fit never applied a delayed command when the command changes every sample, as the sine drives do. It now uses an event queue that matches how the simulator handles delays.

Fit setup:
- **Data split.** 19 runs were used for fitting. 7 were held out: the four 7 psi lines, the 9 psi reverse circle, the figure eight and the all-in-phase run. Flagged runs were not used.
- **Optimiser.** Budgets were capped for run time. This is a local fit, not an exhaustive one.
- **Fit error.** Commands to tip: 0.59 mm² per axis on the 19 fitted runs.

Replays and results:
- **Outputs.** The replays (`run_refit_replay.sh`) write their results to `refit/` (figures, `sim_results.json`, `sim_table.md`).
- **Engine gap.** MuJoCo and SOFA still agree to within 0.12 mm.

| Median, simulator driven by commands | November calibration | December refit |
|---|---|---|
| Shape R², held-out runs | 0.22 | **0.91** |
| Shape R², fitted runs | 0.29 | 0.93 |
| Swing ratio range, held out | 0.75–2.14 | 0.92–1.43 (median 1.04) |
| Mean-loop error, held out | 19.0 mm | **6.0 mm** |
| Mean-loop error, fitted | 15.9 mm | 4.7 mm |
| S2 9 psi peak pressure, sim (robot 10.4) | 7.3 psi | 9.6 psi |

**What now matches:**
- Loop shapes, sizes and bend directions, including the circles and the figure eight.
- Swing against pressure, including the fall in swing per psi as pressure rises.
- Settling: cycle 3 is 0.43–0.67 mm from the final loop, against 0.22–0.58 mm on the robot.

**What still doesn't:**
- **Loop-centre offset.** About 6 mm (median). The vertical part is the largest: the simulator sits a median of 4 mm higher.
- **Too little slow memory.** The loop centre drifts 0.1–0.26 mm over cycles 5–18, against 0.8–3.2 mm on the robot. After the pulse, the simulated centre returns within 2–3 cycles (0.24 mm at +2), while the robot's stays about 0.6 mm off.
- **The all-in-phase pattern.** It is the weakest held-out run: R² 0.59, 13 mm error.
