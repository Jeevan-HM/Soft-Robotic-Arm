> **Superseded data roles:** all supplied runs are calibration-only. Earlier holdout/test and cross-validation claims below are historical development results and must not be interpreted as independent robot accuracy. See ../robot_calibration_all_runs/report.md for the current calibration report.

# Robot calibration and validation — 19 November 2026

The active robot now has a shared, identified eight-regulator **tip-pose response model** in native MuJoCo and native SOFA. The original articulated MuJoCo and tetrahedral SOFA FEM models remain available. The new model predicts six effective pose modes; its displayed interior shape is a Hermite estimate, not an identified FEM deformation field.

## Data and validation

- Fit: twelve single-column stages from Run-01, Run-03 and Run-04 (13 November), including sequential fills of the five A pouches.
- Validation: four untouched Run-02 stages and nine complete combined-actuator trials (18 November).
- Three interrupted baseline-only holdout recordings are excluded explicitly.
- The holdout logger's `_mm` fields contain raw metres; the loader records that correction. Genuine millimetre logs are also supported.
- Use RB003−RB002, baseline RB001 orientation, and a proper Y-up→Z-up rotation. Only the two-second initial baseline sets registration; there is no later mocap correction, fitted scale, time shift, per-trial gain or centering of the scored trajectory.
- Drop stale/invalid tracking (>150 ms) and stale pressure (>250 ms) from the relevant diagnostic. Desired commands use causal zero-order hold.
- Validation includes inflation, steady hold and exhaust, from actuation to the final available sample. Errors are baseline-registered 3D tip errors, not absolute world-placement or centered-cycle errors.
- Model structure was developed while inspecting these recordings. These are parameter-held-out replay results, not a preregistered blind experiment.

## Native engine results

| Engine/input | Single-column validation RMSE (mm) | Combined holdout RMSE (mm) | Holdout orientation RMSE (deg) |
|---|---:|---:|---:|
| mujoco command | 6.50 | 11.52 | 5.58 |
| mujoco measured | 3.82 | 13.92 | 5.28 |
| sofa command | 6.51 | 11.52 | 5.58 |
| sofa measured | 3.83 | 13.91 | 5.28 |

The previous MuJoCo unsealed mechanics, wired to the same eight regulators, gives 42.00 mm combined-holdout RMSE. The historical default seals A and cannot execute these active-A trials; it is not silently treated as the same setup.

Desired-command replay is the end-to-end prediction. Measured-pressure replay bypasses the fitted regulator delay/gain/lag and is a conditional diagnostic, not the same accuracy claim.

## What changed

1. Added explicit A1–A5/B/C/D regulator mapping. A's five pouches are independent; B, C and D each share a regulator across their five pouches.
2. Fitted per-regulator zero offsets, gains, delay and fill response from measured pressures. Fitted nonlinear pressure compliance and asymmetric spatial directions from the training robot trajectories.
3. Fitted orientation response from RB003 quaternions after freezing the position-driven pressure features. Both engines integrate the same six mass-spring pose modes using their own native solvers.
4. Added a pressure-driven estimated backbone constrained by predicted tip position and orientation. It supports visual whole-arm motion; intermediate strain and contact are not measured by these logs. Corrected the full SOFA FEM's rest length from 0.220 to 0.296 m, scaling the volume mesh and all cavity surfaces consistently; its 0.6 s lag remains the historical PRC prior.
5. Added repeatable calibration, native-engine replay, per-trial CSVs, metrics, data quality records and plots. The fitted calibration and source hashes are packaged alongside the original PRC calibration.

The calibrated model is selected with `make_robot_sim()` in MuJoCo. SOFA's standard `run.sh` now opens the calibrated scene; `run.sh --fem` retains the full continuum scene.

## PRC experiments

The supplied Data.zip contains 36 historical parallel/coupled conditions. Its data are audited in `prc_archive_audit.json`. Those experiments seal the A column and excite the other three columns at a different operating condition. They remain supported by the existing `make_calibrated_sim(topology=..., reservoir_pressure_psi=...)` model and its packaged PRC calibration. They are not pooled with the November active-A trials or cited as validation of the new model. Existing PRC replay checks still run separately.

## Limits that remain

- Exact matching is not achieved. See phase metrics, especially combined actuation and exhaust. Training contains no exhaust recovery interval, so using fill tau for venting is an explicit assumption.
- Zero and 10 psi command levels identify these actuator fits. Intermediate pressures, loads, faster commands and operating conditions outside these recordings need new validation. Several compliance powers reach the 0.35 regularization bound and the effective modal frequency reaches its upper bound; these parameters are not unique physical material measurements.
- Six effective pose modes do not identify Young's modulus, pressure-dependent material strain, pouch volumes, inter-pouch contact or distributed curvature. The original full FEM is retained as an exploratory model, not relabeled calibrated.
- To calibrate and validate full shape, record intermediate centerline markers or reconstructed pouch surfaces, synchronized with pressure, plus tip load/force data if contact forces matter. The present base/tip poses admit many interior shapes.
- The higher-rate pilot session is incomplete and is not used as successful calibration data.

## Run

From the repository root:

```bash
mujoco/.venv/bin/python mujoco/scripts/validate_robot.py --engine mujoco
soft-arm-sofa/run_calibrated.sh --validate
soft-arm-sofa/run_calibrated.sh
```

The SOFA launcher uses the installed SOFA Python 3.12 runtime. Calibration additionally needs SciPy (`mujoco`'s `calibration` extra). See `calibration.json` for the historical PRC setup and `robot_response.json` for this active-regulator setup.
