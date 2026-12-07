> **Superseded data roles:** all supplied runs are calibration-only. Earlier holdout/test and cross-validation claims below are historical development results and must not be interpreted as independent robot accuracy. See ../robot_calibration_all_runs/report.md for the current calibration report.

# Refined robot response — 19 November 2026

Desired-command tip RMSE on the same three reserved combined-motion repeats improved from **13.52 to 3.24 mm** (76.1% reduction). Both native simulators use the updated pressure and material-memory law. These remain reduced tip-pose models, not identified full FEM strain/contact models.

## Results on identical reserved trials

| Model/input | Four single-column trials: 3D tip RMSE (mm) | Three combined repeats: 3D tip RMSE (mm) | Combined orientation RMSE (deg) |
|---|---:|---:|---:|
| previous / command | 6.50 | 13.52 | 6.79 |
| previous / measured | 3.82 | 14.75 | 6.42 |
| mujoco / command | 3.08 | 3.24 | 1.16 |
| mujoco / measured | 4.40 | 2.09 | 0.77 |
| sofa / command | 3.09 | 3.25 | 1.17 |
| sofa / measured | 4.40 | 2.10 | 0.78 |

Command predictions use only recorded desired setpoints and pre-actuation registration. Measured-pressure results bypass regulator dynamics and are a separate diagnostic. All errors use the same uncentered 3D displacement, timestamps, stale-data masks, and inflation/hold/exhaust windows as the previous comparison. No per-test scale, time shift or trajectory alignment is fitted.

## What changed

- Separate regulator fill and vent delays/time constants, rather than assuming exhaust equals inflation. Gains and initial sensor offsets are registered to the recorded static setup.
- Separate pressure-driven deformation during inflation and deflation, plus a slow creep state. Pressure can return to zero while the material retains deformation.
- Pair loading between the four pneumatic columns, learned from combined actuation rather than assuming all actuator motions add independently.
- A relaxing initial-deformation state. Baseline RB002−RB001 geometry identifies the recorded marker/mount setup; baseline tip pose supplies the initial condition. A novel setup falls back to the prior response model with initial sensor-offset registration instead of extrapolating a known setup's rest pose.
- Final response coefficients are fitted through the same 5 ms numerical integration used by native MuJoCo, then independently checked in native SOFA.

## Split and limits

The new fit uses the twelve previous calibration stages plus **Run-01 and Run-02 of each combined motion** (eighteen trials). **Run-03 of all three combinations and the four single-column Run-02 stages are excluded from fitting**. The former combined holdouts used for fitting are now explicitly calibration data.

The earlier 11.52 mm figure used all nine combined repeats. It is not directly comparable to an error on just three repeats. The table compares both versions on exactly the same reserved recordings; additional repeat cross-validation is listed below.

These repeat checks cover the same three actuation combinations and known operating conditions. They do not establish accuracy on unseen command patterns, intermediate pressure levels, new loads or new robot setups. All recordings have been inspected during development; this is retrospective validation, not a blinded external experiment. A3/A4 still have no observed exhaust intervals. Full interior shape and contact remain unvalidated.

RMSE is not an upper bound. The three reserved repeats have maximum transient errors of 24.6, 23.1, 9.8 mm. Initial motion and exhaust still differ in places. Pressure acquisition timestamps are unavailable, so receipt ages cannot uniquely separate valve dynamics from telemetry delay.

## Additional repeat cross-validation

Each fold refits the model while leaving out one repeat number across all three combinations. The four single-column validation stages remain excluded in every fold.

| Left-out combined repeat | 3D tip RMSE (mm) | Orientation RMSE (deg) | Unsupported static setups |
|---|---:|---:|---:|
| Run-01 | 9.00 | 3.49 | 1 |
| Run-02 | 2.63 | 0.90 | 0 |
| Run-03 | 3.24 | 1.16 | 0 |

Across all nine repeat-held-out predictions: **5.73 mm 3D tip RMSE**. The first B+C repeat uses a unique static recording setup; when left out, it is flagged unsupported and uses the prior-model fallback. Its error remains a separate generalization limit.

The 8 checks with represented static setups average 2.82 mm; the unique unsupported setup gives 15.22 mm. Both are included in the nine-check overall figure.

## Reproduce

From the repository root:

```bash
# SciPy is required; Numba optionally accelerates repeated fits.
mujoco/.venv/bin/python mujoco/scripts/refine_robot.py
soft-arm-sofa/run.sh --validate-refined
```

`metrics.json` contains per-trial and per-phase errors, the complete source split and native-engine agreement. The previous fitted calibration is preserved in `robot_response_v1.json`; the new calibration is `candidate.json` and is deployed to the package only after validation.
