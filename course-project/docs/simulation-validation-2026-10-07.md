# Simulation validation — 7 October 2026

## Verdict

The simulation and PID benchmark are functional. Independent numerical checks support the recurrent SAC implementation, but the short training pilots **do not establish a useful learned tracking controller**: their held-out errors remain close to neutral hold and substantially above PID.

The safety path is not fully validated. Boundary tests reproduced a calibrated pressure-envelope inconsistency and resulting-state violations that are reported late or not counted as faults. These findings need resolution before claiming that the controller satisfies the proposal's protection requirements.

This review added reproducible diagnostic scripts, numerical regression tests, and this report. It did not change the existing controller, simulator adapter, or safety behavior. Hardware and physical reservoir computing remain outside this simulation-only assessment.

## Proposal-to-code review

Source: [project proposal](/Users/g1/Developer/simulation/course-project/Proposal/RAS_556__Project_Proposal.pdf), both pages. The user's later instructions permit all segments/pouches and do not require a PRC.

| Proposal requirement | Implementation and evidence | Assessment |
|---|---|---|
| Signed bending in a commissioned plane | Orientation-based y-z tracking; S2/S4 sign tests on the real simulator | Implemented; tested |
| Recurrent actor with reference preview and available measurements | GRU actor; current reference plus 50/100/200 ms preview, bend/error/rate, out-of-plane angle, measured pressures, supply/reservoir signal, previous applied command | Implemented; tested. Later hardware availability remains unverified |
| Offline SAC and frozen deterministic evaluation | Twin recurrent critics/targets, burn-in, masked episode replay; train/save/load/evaluate pilots and numerical target checks | Implementation supported; learned tracking performance not established |
| Command bounds, slew and optional coupled constraints | Deterministic projector; 58 matched runs with zero applied command-bound/slew violations; existing projector unit tests | Supported for tested runs, not a full-envelope safety guarantee |
| Independent protection and fallback | Latched supervisor and neutral override | Implemented, but boundary reporting and pressure-envelope defects remain |
| Calibrated pressure/motion dynamics | Calibrated three-channel simulator includes regulator gain/bias and 0.5 s transport delay | Integrated; no new physical calibration data assessed |
| Domain randomization | Payload/stiffness ±10%, pneumatic response ±15%, pressure noise 0.001–0.004 psi, calibrated sealed-S1 precharge 1.8–2.2 psi; pneumatic scaling also changes calibrated transport delay | Partial proposal coverage: sealed precharge is not supply-pressure variation, and general timing jitter is not randomized |
| Matched PID comparison and held-out references | Same reference, initial calibration, domain and constraints within each PID/neutral pair; held-out SAC/PID/neutral tests | Tested as described below |
| Recurrent versus feedforward and randomized versus nominal ablations | Two bounded recurrent training pilots; no feedforward comparator or multi-seed convergence study | Not completed |
| Tracking/protection acceptance criteria | RMSE/max error and protection diagnostics recorded; proposal gives no numerical accuracy target | Performance acceptance cannot be declared without agreed thresholds |
| Missed deadlines and fallback rates | Actor-only timing measured; boundary fallback reproduced | Full control-loop deadline handling and deployment timing not established |

The [existing architecture diagram](/Users/g1/Developer/simulation/course-project/README.md:45) describes the intended data flow. Its safety block must be read alongside the defects below; an architecture diagram is not evidence of protection correctness.

## Test environment and scope

- Local CPU, Python project environment; `soft-robotic-arm` 0.4.2, NumPy 2.4.6, PyTorch 2.14.1.
- Default tests: 100 Hz, 3 s neutral settling, 4° reference amplitude, command range 0–9 psi, 6 psi/s fill and 8 psi/s vent.
- The nominal experiment's angle limits are 20° bend and 12° out-of-plane. Tighter limits below were deliberately used to reproduce boundary crossings.
- Fresh complete test suite: **85 passed, 1 expected failure, 6 subtests passed**. The expected failure records the checkpoint configuration defect, not a passing requirement.
- Repository-wide lint: passed.
- Both pilot checkpoints also loaded and evaluated through the normal command-line interface for 10 s/1,000 samples with finite metrics and zero reported faults.

## Matched PID simulation results

There were 29 scenarios, each run once with PID and once with neutral hold: **58 episodes, 174,000 control ticks, 1,740 s of simulated control time**. Each episode lasted 30 s after settling. Nominal scenarios used all three action layouts and included three sine frequencies, positive/negative smooth quintic moves, and three held-out multi-sine seeds. Five additional calibrated domains used randomized mechanics/pneumatics/noise/precharge.

All 58 episodes completed their horizon with finite observations, encoded states, actions and rewards. All matched pairs had the same reference, domain, initialization and horizon. Applied command-bound and slew violations were zero, and reported faults were zero. These are benign-trajectory results, not exhaustive protection tests.

| Calibrated three-channel scenario | PID RMSE | PID maximum error | RMSE reduction versus neutral |
|---|---:|---:|---:|
| 4° sine, 0.05 Hz | 1.667° | 2.574° | 41.1% |
| 4° sine, 0.10 Hz | 1.902° | 2.800° | 32.8% |
| 4° sine, 0.15 Hz | 2.209° | 3.213° | 21.9% |
| Positive/negative quintic, 8 s transition | 1.428–1.430° | 2.160–2.161° | 58.4% |
| Held-out multi-sine seeds 101/202/303 | 1.109–1.227° | 2.067–2.743° | 31.1–32.6% |
| Randomized domains, seeds 401–405 | 1.002–1.236° | 2.247–3.976° | 28.7–33.8% |

Across PID runs, the maximum out-of-plane angle was 0.1174° and the maximum projected-step fraction was 0.6333%. The 3.976° maximum error above occurs at the beginning of randomized seed 401, whose multi-sine reference starts away from zero; it is not a steady-state error measurement.

Four-segment and twenty-pouch PID results were identical within numerical tolerance. Their sine RMSE values were 1.717°, 1.867° and 2.013° at 0.05/0.10/0.15 Hz. The PID allocation applies a uniform correction within each segment, so it does not exploit independent pouch authority. Separate actuation tests confirmed that +1 psi at S2/P1 and S2/P5 produce different distal orientation changes: 0.0379° and 0.3340° respectively.

Interpretation: PID consistently improves on doing nothing, but visibly undershoots and lags the reference. Its calibrated sine accuracy worsens as frequency increases. These measurements do not prove that the PID is optimally tuned or that a chosen accuracy requirement has been met.

![Matched PID tracking, error and applied pressure by action layout](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/nominal_tracking_error_pressure.png)

### Comparison limitations

The calibrated three-channel model and the full four/twenty-channel models do not have identical dynamics. The former includes calibrated regulators and a 0.5 s transport delay; the latter use identity regulators and zero transport delay. Consequently, differences between these modes cannot be attributed solely to extra actuators.

A shared randomization seed also does not guarantee a shared reference across modes: the calibrated-only reservoir draw changes the subsequent simulator seed, which is used to rebuild the reference. The five randomized PID/neutral pairs here were matched within the calibrated mode. A future cross-mode study must fix its reference independently.

## Recurrent SAC validation and tracking results

Two new pilots used the production 128-unit GRU, 128-step burn-in, 128-step learning unroll and discount 0.997. Each trained for 5,000 simulator steps in five 10 s episodes, with seed 41. One used nominal dynamics; the other used episode-level domain randomization.

These were intentionally bounded diagnostics, not the documented long training experiment. They used batch size 8, 1,000 initial random steps, and one update every 64 steps rather than the normal batch size 32/update-every-4 settings. Each performed only **63 learner updates**. Training took about 19 s per pilot locally.

Both pilots had finite losses and parameters, changed actor weights, saved/restored all 5,000 replay transitions, and reproduced deterministic recurrent actions exactly after checkpoint reload. Evaluation did not alter actor weights.

The following are matched **40 s held-out nominal evaluations**, using reference seed 101. They must not be mixed directly with the preceding 30 s benchmark values. Multi-sine uses center frequency 0.08 Hz; its component frequencies are 0.05/0.09/0.14 Hz.

| Reference | Neutral RMSE | PID RMSE | Nominal SAC pilot RMSE | Randomized SAC pilot RMSE |
|---|---:|---:|---:|---:|
| 4° sine, 0.05 Hz | 2.828° | 1.695° | 2.846° | 2.810° |
| 4° sine, 0.10 Hz | 2.828° | 1.903° | 2.843° | 2.819° |
| 4° sine, 0.15 Hz | 2.828° | 2.214° | 2.839° | 2.829° |
| Held-out multi-sine | 1.630° | 1.049° | 1.649° | 1.625° |

The untrained actor's 0.10 Hz sine RMSE was 2.829°. All pilot evaluations completed 4,000 samples with finite metrics, matching 100 Hz timestamps, bounded/slew-limited applied commands and zero reported faults. The fixed rollout sample budget ends these 40 s trials; small floating-point clock error means the environment's `truncated` flag is false in the saved records even though the intended sample horizon is complete.

At 0.10 Hz, PID's maximum error was 2.800°, versus 4.114°/4.076° for nominal/randomized pilots. Summed absolute command variation was 39.016 psi for PID versus 0.969/2.553 psi for the pilots over 40 s. The small pilot variation is consistent with their near-neutral behavior; it should not be interpreted as efficient successful tracking.

Interpretation: the SAC pipeline learns numerically and deploys consistently, but neither pilot learned to follow the target. The randomized pilot's small difference from nominal is not evidence of a generalization benefit. One seed, 63 updates, and evaluation only on nominal held-out dynamics cannot establish convergence, robustness or an ablation result. Recurrent tracking with four or twenty outputs was not trained to convergence in this review.

![Nominal pilot compared with PID, untrained actor and neutral hold](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/rl-nominal/held-out-tracking.png)

### Independent numerical checks

New checks in [test_recurrent_validation.py](/Users/g1/Developer/simulation/course-project/tests/test_recurrent_validation.py) establish:

- Recurrent target values match a separately reconstructed full-history oracle exactly.
- Terminal transitions stop bootstrapping; time-limit truncations retain it.
- Changing masked padding cannot change losses or parameter updates.
- Checkpoint restoration reproduces replay sampling and the next stochastic update exactly.
- The squashed-Gaussian log probability agrees with an independent Normal/Jacobian calculation to approximately 1.2e-5.

Actor-only timing across 1,000 measured calls per pilot was approximately 0.056 ms median and 0.084–0.092 ms p99, with no call over 10 ms. This excludes sensing, encoding, projection, supervisor checks, simulation/actuation and scheduling. It is not a complete 100 Hz deadline guarantee. An independent production-size batch-32 learner update took 0.369 s using one CPU thread, reinforcing the offline-training design.

## Reproduced defects

### P1 — Calibrated command and measured-pressure envelopes disagree

[experiment.py:143](/Users/g1/Developer/simulation/course-project/src/course_project/experiment.py:143) supplies the same 0–9 psi limits to command projection and measured-pressure protection. The calibrated gain/bias map turns a 9 psi setpoint into steady pressure targets of 10.526, 10.023 and 10.776 psi. Thus an allowed command can predictably leave the measured-pressure envelope.

An all-9 psi request in calibrated mode faults at 1.59 s with actual S4 pressure 9.089 psi. The same request in four/twenty modes runs for 12 s without a fault. This is an interface inconsistency, not evidence that higher measured pressures are acceptable.

Recommendation: distinguish command and measured-pressure limits, then choose command limits consistent with the approved physical pressure envelope and calibration. Do not merely raise the protection threshold to suppress the fault.

### P1 — Resulting-state violations are late or absent from fault accounting

[env.py:448](/Users/g1/Developer/simulation/course-project/src/course_project/env.py:448) checks the pre-step observation. The resulting state is then scored and reported using that earlier safety result at [env.py:457](/Users/g1/Developer/simulation/course-project/src/course_project/env.py:457).

Real-simulator reproductions with deliberately tightened limits:

- Bend limit 0.1°: at 0.88 s the resulting angle is 0.10563°, but `terminated=False`, `faulted=False` and fault count is zero. The following call latches the fault.
- Out-of-plane limit 0.01°: at 0.10 s the angle is 0.010268°, and the separate out-of-plane termination check ends the episode with `faulted=False` and fault count zero. A normal evaluator therefore stops before the supervisor records this violation.

Recommendation: check and latch resulting-state violations before reporting reward, termination and fault counts. Keep pre-command checks as well. The command already applied during a physics interval cannot be retroactively changed; recovery must be distinguished from detection.

### P2 — Some selectable control rates have the wrong assumed timestep

[soft_arm.py:199](/Users/g1/Developer/simulation/course-project/src/course_project/plants/soft_arm.py:199) assumes `dt = 1 / control_hz`, while upstream physics rounds to whole 1 ms substeps.

| Requested rate | Assumed interval | Measured simulated interval | Relative difference |
|---|---:|---:|---:|
| 60 Hz | 16.667 ms | 17 ms | +2% |
| 90 Hz | 11.111 ms | 11 ms | −1% |
| 100 Hz | 10 ms | 10 ms | Approximately zero |
| 120 Hz | 8.333 ms | 8 ms | −4% |

Rates with a mismatch distort derivatives, pressure slew, preview timing and horizon assumptions. The 100 Hz performance results in this report are unaffected. Recommendation: derive the actual timestep from the simulator or reject unsupported rate combinations.

### P2 — Direct checkpoint loading accepts incompatible learner settings

[sac.py:518](/Users/g1/Developer/simulation/course-project/src/course_project/rl/sac.py:518) validates observation/action/hidden dimensions but not other learning settings. A checkpoint saved with discount 0.997 and entropy target −3 loads into an agent using discount 0.1 and entropy target 999 without error, leaving the new settings active.

The current evaluation command constructs the learner from saved settings and is not affected. Direct training-resume callers can silently change the algorithm while restoring optimizer state. A strict expected-failure test records the defect. Recommendation: restore or validate all non-device learner settings.

### Emergency fallback semantics need an explicit acceptance rule

Fallback bypasses ordinary slew projection. The pressure-fault test produces a 7.2 psi command jump, whereas normal per-tick limits are 0.06 psi fill and 0.08 psi vent. This may be an intentional emergency override, but it must be documented and assessed separately from normal command compliance.

With continued stepping after the 1.59 s fault, pressure rises through the actuator delay, peaks at 10.031 psi at 2.08 s and returns below the configured 9.05 psi measurement threshold at 2.23 s. Selecting neutral is therefore not immediate physical recovery or a proven safe shutdown. The test retains a latched fault throughout.

## Required next validation gates

1. Correct and retest the pressure-envelope, resulting-state accounting and timestep issues; define fallback behavior and acceptable recovery time.
2. Agree on numerical RMSE, maximum-error, out-of-plane and fault/deadline criteria for a stated amplitude/frequency range.
3. Train longer with recorded settings, multiple independent seeds and retained checkpoints. Select checkpoints on validation data, then evaluate on separate held-out trajectories and randomized domains.
4. Compare recurrent versus feedforward and nominal versus randomized training with identical evaluation tasks. Fix reference seeds independently when comparing action layouts.
5. Report uncertainty across seeds and full-loop timing separately from actor inference. Hardware validation remains a later phase.

## Reproduction and saved evidence

From the project folder, using the existing installed environment:

```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/python scripts/validate_simulation.py
.venv/bin/python scripts/audit_simulation_boundaries.py
.venv/bin/python scripts/validate_recurrent.py --output runs/validation-2026-10-07/rl-nominal
.venv/bin/python scripts/validate_recurrent.py --randomized --output runs/validation-2026-10-07/rl-randomized
```

The scripts save into their stated output folders; use different folders when preserving a prior run.

| Evidence | Saved artifact |
|---|---|
| 58 matched rollouts and per-channel limits/variation | [results.json](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/results.json), with adjacent compressed traces |
| Geometry, timing, pressure and first-crossing diagnostics | [boundary-audit.json](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/boundary-audit.json) |
| Independent recurrent numerical checks | [rl-audit.json](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/rl-audit.json) |
| Nominal learning/evaluation pilot | [results.json](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/rl-nominal/results.json), adjacent pilot checkpoint and traces |
| Randomized learning/evaluation pilot | [results.json](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/rl-randomized/results.json), adjacent pilot checkpoint and traces |
| All benchmark RMSE values | [comparison figure](/Users/g1/Developer/simulation/course-project/runs/validation-2026-10-07/all_scenarios_rmse.png) |

Generated run artifacts remain local and are ignored by version control. The diagnostic scripts, regression tests and this report are the reproducible review deliverables.
