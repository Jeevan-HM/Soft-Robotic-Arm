# All-run robot calibration

**Every supplied current-robot run is calibration data. There is no robot test set or holdout in this workflow.** The input filenames containing `Holdout` do not change that role. Earlier development test/holdout claims are superseded.

The calibration uses all 25 complete actuation recordings and three baseline-only recordings for setup/offset registration. Only synthetic inputs are used for software checks. The following numbers are residuals on the data used for fitting, not an independent estimate of physical prediction accuracy.

## Calibration mismatch

| Model | All 25 runs: 3D tip RMSE (mm) | 16 single-column runs (mm) | 9 combined runs (mm) | Orientation RMSE (deg) |
|---|---:|---:|---:|---:|
| MuJoCo | 1.355 | 1.380 | 1.329 | 0.502 |
| SOFA | 1.356 | 1.381 | 1.330 | 0.503 |

MuJoCo's calibration residual has a 95th percentile of 2.36 mm and maximum of 10.27 mm. RMSE is not an upper bound or a guarantee that each point matches exactly.

## Changes

- Removed run-number splits and repeat cross-validation. All complete runs fit the dynamics; no supplied run is withheld or reported as a test.
- Calibrated command-to-motion timing separately from pressure-sensor timing. The latent activation state represents the observed actuator response, not a measured chamber pressure.
- Kept separately identified regulator gain, offset, fill/exhaust delay and pressure time constants for predicted pressure readings. Measured-pressure replay uses its own all-run mechanics fit.
- Calibrated per-pouch response, asymmetric recovery, slow creep, column interactions and relaxing initial deformation. Static setup registration uses pre-actuation marker geometry.
- Minimized a regularized, recording-balanced position residual, then refined on the exact 5 ms native integration clock. No record-index lookup, stored motion playback, future mocap correction, per-run fitted scale or test-trajectory alignment drives the simulation.

## What these results establish

This is the smallest calibration mismatch found by this fit procedure in its model family. It is not proof of a global minimum or of the gap on future physical experiments. Accurate calibration does not by itself establish predictive accuracy. Fresh robot recordings would be required for a separate independent assessment, and none of the supplied runs are assigned that role.

The calibrated models predict six effective tip-pose modes in native MuJoCo and SOFA. Interior shape is estimated from tip position/orientation; full FEM material strain, distributed deformation and contact forces remain unidentified. The original tetrahedral FEM retains its corrected 0.296 m geometry as a separate exploratory model.

A3/A4 have no observed exhaust recovery intervals. New loads, other command levels, faster inputs and new marker/mount setups remain outside the supplied calibration coverage.

## Data provenance

`metrics.json` records every calibration source, source hashes, quality masks, per-run/per-phase fit residuals and numerical agreement between engines. The three baseline-only logs do not invent an actuation response. Stale or invalid tracking is excluded using receipt-age/finite-value checks, with counts retained. The known `_mm` headings containing raw metres are corrected explicitly.

The 36 supplied PRC archive conditions use historical sealed-reservoir plumbing. They remain a separate historical calibration source and are not pooled with the active-eight-regulator dynamics or used as a test set for this model.

## Reproduce

```bash
mujoco/.venv/bin/python mujoco/scripts/calibrate_all_robot.py
soft-arm-sofa/run.sh --calibration-report
```

The fitter writes a candidate. The deployed package calibration is updated after fitting and software/numerical checks; it is byte-matched to the calibration recorded in this report.
