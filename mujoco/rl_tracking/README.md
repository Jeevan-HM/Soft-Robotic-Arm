# Cartesian RL tracking in MuJoCo

This source experiment improves **3D tip-position tracking** on the calibrated three-actuator soft arm. S1 remains sealed, S2–S4 regulate pressure, and the calibrated physics remain in place. The controller runs at 100 Hz.

The frozen evaluation passed all 42 reference/domain scenarios: **0.229 mm mean scenario 3D RMSE**, compared with 0.687 mm for tuned Cartesian PID. Every learned run finished with zero faults and command/slew violations. CEM improves the already strong initial preview policy by another 3.2%. See [the complete results and limits](runs/tip-held-out/report.md) and [the saved policy](runs/tip-cem-seed7/policy.json). These are simulation results within the local tested envelope.

The learned controller is a compact preview and feedback policy trained with cross-entropy episode policy search (CEM), an episode-based RL method. It is not PPO or a neural policy. A fixed local 3×3 Cartesian Jacobian comes from symmetric pressure-step identification. CEM learns nine gains and preview settings from complete episode returns. A matched Cartesian PID and the initial structured policy isolate the benefit from learning and preview.

The [controller design explanation](docs/controller_design.md) includes the control architecture, exact learned law and gains, CEM training diagram and objective, PID comparison, and additional quantitative results. Fresh tests on 24 random paths in nominal/randomized plants produced **0.163 mm mean trial RMSE** for the frozen learned policy versus **0.598 mm for PID**, with 48/48 scenarios complete and zero faults or command-limit violations. See the [random-reference report](runs/random-references-2026-10-27/report.md).

## Run

From the MuJoCo repository root, the existing course-project environment has the exact experiment dependencies:

```sh
../course-project/.venv/bin/python -m rl_tracking.tip_experiment train --seed 7 --generations 10 --population 16 --workers 4 --output rl_tracking/runs/tip-cem-seed7
../course-project/.venv/bin/python -m rl_tracking.tip_experiment evaluate --policy rl_tracking/runs/tip-cem-seed7/policy.json --output rl_tracking/runs/tip-held-out
../course-project/.venv/bin/python -m rl_tracking.summarize --results rl_tracking/runs/tip-held-out --training rl_tracking/runs/tip-cem-seed7
```

Run fresh random-reference evaluation without retraining or changing the saved PID gains:

```sh
../course-project/.venv/bin/python -m rl_tracking.random_evaluation --workers 4 --output rl_tracking/runs/random-references-reproduction
```

New run directories preserve prior evidence. Training writes a source snapshot, source hashes, settings, validation progress and a portable JSON policy. Runtime versions are recorded alongside the run. Only NumPy and MuJoCo are required for the controller and training; Matplotlib generates the report figure. Base package dependencies install with `python -m pip install -e .` when setting up a separate environment. Use the recorded versions for an exact reproduction.

The final test suite reserves reference and domain seeds distinct from training and validation. It compares 42 reference/domain scenarios (7 families × 3 nominal settings × nominal/randomized dynamics), each for 30 s, using the learned policy, its initial parameters, a Cartesian PID selected on validation, and neutral hold. Each nominal/randomized pair shares its reference. Five test path families are absent from training. No test outcome selects the learned checkpoint.

## Own reference

`follow_path.py` accepts CSV columns `time_s,x_mm,y_mm,z_mm`. Positions are offsets from the measured tip position after settling, in millimetres. It interpolates a smooth path and supplies its future samples to the controller. See the module's help and `examples/ellipse.csv`.

```sh
../course-project/.venv/bin/python -m rl_tracking.follow_path --policy rl_tracking/runs/tip-cem-seed7/policy.json --reference rl_tracking/examples/ellipse.csv --output rl_tracking/runs/my-path
```

The tested envelope is local: x ±1.5 mm, y ±2.5 mm, z ±0.6 mm, with smooth low-frequency paths and up to 1.2 s of available reference preview. Arbitrary CSV input is evaluated, not guaranteed feasible. Discontinuous, fast, larger, or unpreviewed motions require new validation. Physical-model calibration discrepancy remains separate from simulation tracking error. This work does not send hardware commands.

## Safety and provenance

`vendor/course_project` is an isolated source snapshot from the neighboring course-project on 27 October 2026. The original project and saved PPO/SAC checkpoints remain unchanged. The private snapshot reuses its plant adapter, reference protocol, geometry, command projection and independent protection. Four files fix calibrated command/measurement limits, immediate resulting-state fault accounting and exact control timing. This avoids silently changing the existing project or root package behavior.

Nominal command ceilings [S2,S3,S4] are approximately [7.6372,8.0674,7.4740] psi, derived from regulator gain/bias and the existing 9 psi measured-pressure ceiling. Normal fill/vent slew limits remain 6/8 psi/s. Faults latch a neutral fallback. This is simulation protection, not a commissioned hardware shutdown.

The original project's angle-based PPO diagnostics are in `baseline_existing.json`. They motivated investigating the controller but are not matched Cartesian performance comparisons. An initial bend-angle pilot stopped when the user prioritized tip position; it did not influence final Cartesian test selection.

## Tests

```sh
PYTHONPATH=rl_tracking/vendor:. ../course-project/.venv/bin/python -m pytest rl_tracking/tests/test_new_safety.py rl_tracking/tests/test_tip_policy.py rl_tracking/tests/test_follow_path.py rl_tracking/tests/test_random_evaluation.py -q
../course-project/.venv/bin/python -m pytest tests -q
```

The slide source uses the supplied ASU PowerPoint template and editable evidence charts. See `slides/README.md` for the local presentation workflow.
