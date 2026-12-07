# SOFA Simulations — Soft Robotic Arm

The November 2026 active-eight-regulator model is available in
`calibrated_arm.py`, with one calibration shared with MuJoCo. Native SOFA
integrates six effective tip-pose modes; it does not delegate physics to MuJoCo.

```bash
./run_calibrated.sh             # calibrated scene and eight-regulator controls
./run_calibrated.sh --calibration-report  # all-run calibration residuals in both engines
./run.sh                       # same calibrated scene by default
./run.sh --fem                 # separate exploratory tetrahedral FEM
```

In the installed SOFA Python 3.12 environment:

```python
from calibrated_arm import RobotArmSim
sim = RobotArmSim()
obs = sim.step([0, 0, 0, 0, 0, 10, 10, 0])  # A1 A2 A3 A4 A5 B C D
print(obs["tip_relative"])
sim.close()
```

Every supplied run is calibration data: 25 complete actuation recordings
and three baseline-only logs. No run is a robot test or holdout. Across all
25 recordings, SOFA gives **1.356 mm** 3D tip calibration-fit RMSE, versus
2.592 mm for the previous MuJoCo model on the same data. These are fit
residuals, not independently established physical prediction accuracy.

Command-to-motion timing is fitted separately from pressure-sensor timing,
with per-pouch response, recovery, creep and combined-column loading. The
visible surface remains an estimated shape; interior strain and contact
forces remain unidentified. See the
[calibration report](../mujoco/output/robot_calibration_all_runs/report.md).

The tetrahedral FEM below remains a separate exploratory model. Its default
length has been corrected from 0.220 to 0.296 m, scaling the volume mesh and
cavity surfaces together. Material properties and pressure scale have not been
fitted to the November data. Its 0.6 s pneumatic constant is the historical
PRC prior; use the calibrated model above for individual regulator dynamics.

Exploratory FEM model of the fabric pneumatic soft arm using
SoftRobots + SofaPython3. It is not fitted and receives no robot data, so it is
not a digital twin. The physics model uses a tetrahedral FEM
body with continuum-mechanics assumptions for the physical arm.

## Sealed pouches and base clamp (FEM)

`SoftArmSim.charge_and_seal()` closes whole columns. Their pressure follows the
gas law using the volume of the FEM cavity surface, one physics step behind the
solver. This is shared with `mujoco/soft_robotic_arm/pouch_gas.py`.

- The actuator still receives pressure × `sofa_pressure_scale` (0.08), while the
  gas law sees the full volume change. Actuation and sensing are therefore not
  energy consistent, and sealed pressures are not predictions of the robot.
- Stability of the one-step-delayed coupling has not been checked in SOFA.
- The GUI pressure panel does not support sealing.
- The base clamp now holds only the 129 nodes tagged as the base face. The old
  selection box also pinned part of the first level of pouches, so FEM results
  differ from earlier ones.
- A failed tip read now raises an error instead of returning zeros.

The calibrated model's `tip_pos` now includes the same 0.6 m mount height as
MuJoCo. Use `tip_relative` for mount-relative position.

## Full FEM quick start

```bash
./run.sh --fem  # launches the separate tetrahedral FEM scene
```

Or use programmatically:

```python
from soft_arm_sim import SoftArmSim
import numpy as np

sim = SoftArmSim()
sim.set_pre_inflation(0.0)
sim.reset()

pressure = np.zeros((4, 5))   # 4 columns × 5 levels [psi]
pressure[0, 2] = 3.0           # 3 psi on East column, level 2

obs = sim.step(pressure)
print(obs["tip_pos"])          # [x, y, z] in metres
print(obs["p_actual"])         # 4×5 actual pressures [psi]
```

## Files

| File | Purpose |
|------|---------|
| `soft_arm_sim.py` | FEM `SoftArmSim`: `step()`, `observe()`, `reset()`, `charge_and_seal()` |
| `soft_arm_scene.py` | SOFA scene builder — called by SOFA on startup via `createScene()` |
| `arm_config.py` | FEM physical parameters (geometry, E, ν, mass, pneumatic τ) |
| `robot_visual.py` | Procedural visual skin mapped onto the FEM degrees of freedom |
| `mesh/soft_arm.msh` | Pre-generated GMSH tetrahedral FEM mesh |
| `run.sh` | Sets SOFA env vars and launches `runSofa` |

## Docs

| File | Contents |
|------|---------|
| `docs/sofa_integration.md` | UDP pressure protocol, unit conversions, launch env vars, motion primitive reference, mesh notes |

## Dependencies

SOFA framework is installed locally in `SOFA/`, from the SOFA GitHub releases.
`.gitignore` lists that folder, but files under it were already tracked. `run.sh` points `SOFA_ROOT` and `PYTHONPATH`
there automatically.

```bash
uv sync   # install Python dependencies (gmsh, matplotlib, numpy)
```
