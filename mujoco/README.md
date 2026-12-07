# MuJoCo Simulations — Soft Robotic Arm

MuJoCo teaching and calibrated models of the fabric pneumatic soft arm. None is
yet a digital twin. The coursework interface lets students command all twenty pouches
independently and read all twenty pouch pressures.

## Matching the November robot recordings

`make_robot_sim()` selects the identified **eight-regulator tip-pose model**:

Run this example from `mujoco/` in this checkout. These changes have not been
published as a new package release.

```python
from soft_robotic_arm import make_robot_sim

sim = make_robot_sim(control_hz=20)
sim.reset()
obs = sim.step([0, 0, 0, 0, 0, 10, 10, 0])  # A1 A2 A3 A4 A5 B C D [psi]
print(obs["tip_relative"], obs["tip_rotation"])
sim.close()
```

The same fitted pressure law runs through native SOFA mass-spring modes in
`../soft-arm-sofa/calibrated_arm.py`. It is a reduced model of tip position and
orientation. The displayed interior shape is interpolated from the tip pose;
the old articulated model and the separate SOFA FEM are retained.

All 25 complete supplied recordings contribute to calibration. The three
baseline-only recordings calibrate setup/offset registration. No run is a
test or holdout, regardless of its filename; the earlier split and
cross-validation workflow has been removed.

Across all 25 recordings, desired-command 3D tip **calibration-fit RMSE** is
**1.355 mm in MuJoCo and 1.356 mm in SOFA**. These are fit residuals, not
independent physical prediction accuracy. The maximum residual remains about
10.27 mm.

The fit separates command-to-motion dynamics from pressure-observation
timing, with per-pouch response, asymmetric recovery, creep, column-pair
loading and initial deformation. Only baseline measurements register the
setup/initial pose; later mocap samples do not drive the simulator. Interior
shape/contact remains uncalibrated without intermediate markers/load data.

```bash
# Calibration residual report; does not contact the robot
.venv/bin/python scripts/calibration_report.py --engine mujoco

# View pressure-only replay on macOS
.venv/bin/mjpython scripts/replay_robot.py \
  'scripts/kai-ra/Holdout Results/Position-01/Run-02/Holdout_Position_1_BC_20261118_133748.csv'

# Both native engines, using SOFA's installed Python 3.12
../soft-arm-sofa/run_calibrated.sh --calibration-report
```

Reproduce the fit with SciPy (`uv sync --extra calibration`) and
`python scripts/calibrate_all_robot.py`; optional Numba accelerates fitting.
This writes a candidate rather than replacing the deployed calibration.
The initial fit and PRC archive audit can still be reproduced with
`python scripts/calibrate_robot.py --prc-archive /path/to/Data.zip`.
The 36 older PRC conditions have different sealed-A plumbing and are audited
separately; `make_calibrated_sim()` still selects that historical model.
`step_measured()` is a distinct conditional mechanics diagnostic that bypasses
regulator dynamics. It is a separately calibrated sensor-conditioned
diagnostic, not the command-to-motion model. Reset before switching modes.

See [the calibration report](output/robot_calibration_all_runs/report.md),
[per-run fit residuals](output/robot_calibration_all_runs/metrics.json) and
[all-run fit summary](output/robot_calibration_all_runs/calibration_fit_summary.png).
Legacy `--validate` launcher names now report calibration residuals only;
they do not reserve runs or make robot test claims.
The initial calibration is preserved in `output/robot_calibration_refined/robot_response_v1.json`.
`drive_activation` in the observation is the latent state that moves this model.
It is not a pressure; `regulator_pressures` comes from a separate sensor model.

## Two-way pouch gas / body model (unfitted)

`make_dynamic_sim()` couples the articulated body to 20 pouch gas states. Each
5-level, 4-column pouch has a volume that depends on how its level stretches and
bends. Pressure comes from the gas amount and that volume. The same volume
function turns pressure into joint force (virtual work).

```python
from soft_robotic_arm import make_dynamic_sim

sim = make_dynamic_sim()
sim.charge_and_seal(2.0, columns=(0,), topology="parallel")  # sealed Segment 1
obs = sim.step([0, 0, 0, 0, 0, 10, 0, 0])   # sealed A1-A5 must be 0
print(obs["p_actual"][0])                    # sealed pouch pressures [psi]

sim.reset()                                   # all eight regulators driven
obs = sim.step([5, 0, 0, 0, 0, 0, 0, 0])
```

`step()` also accepts four column values or a `(4, 5)` array. `step_measured()`
imposes measured pressures on driven pouches and keeps sealed ones predicted.
`apply_tip_force()` and `payload_kg` add disturbances.

**Status: not fitted or validated, and not yet run in real MuJoCo.** Do not quote
accuracy from it. Known points:

- Using one volume function for force and sensing, the historical actuation
  torque must be about 13 times larger to match the fitted sensing slope. The
  initial estimate keeps the old torque/stiffness ratio and scales stiffness by
  that factor. Motion data fix only the ratio. Measure stiffness (tip load
  against deflection) to resolve this.
- Damping keeps the old damping/stiffness time constant (about 0.87 s) and is
  likely too heavy. Fit `damping_scale` from a release (free decay) test.
- `bend_sign` and `pouch_one_at_tip` need bench checks. arXiv 2609.02157 places
  pouch 1 nearest the end effector; this repository places index 0 nearest the
  mount.
- Fill/vent times and delays come from the pressure-sensor fit on 0/10 psi data
  with an approximately 10 Hz feed.

## Live digital shadow

`scripts/run_digital_twin.py` only reads the pressure and motion-capture feeds.
It runs the unfitted model twice: open loop, and with a limited virtual force
toward the measured tip. It never overwrites joint positions, and it logs the
open-loop tip error and sealed-pouch predictions beside the measurements. The
force observer is untuned and is not a Kalman filter. Mocap yaw (`--yaw-deg`)
must be measured on the bench. With `--sealed A`, start with the arm at rest.

```bash
.venv/bin/mjpython scripts/run_digital_twin.py --sealed A --yaw-deg 0
```

## Quick start

```bash
pip install soft-robotic-arm
```

This installs MuJoCo, NumPy, Matplotlib, and the ImageIO video encoder used by
the coursework notebook to render controller runs as MP4 files.

```python
import numpy as np

from soft_robotic_arm import make_sim

sim = make_sim(control_hz=100.0)
obs = sim.reset()

pouch_command = np.full((4, 5), 2.0)   # rows S1--S4, columns P1--P5
pouch_command[1, 0] = 5.0              # command only S2, P1
obs = sim.step(pouch_command)
print(obs["tip_pos"])             # [x, y, z] in metres
print(obs["pouch_pressures"])     # shape (4 segments, 5 pouches)
```

Rows are `[S1 East, S2 North, S3 West, S4 South]`; columns are pouches P1--P5.
The coursework notebook explains both segment and pouch commands and includes
a PD-control example for smooth random tip-trajectory tracking.

Research replay of the measured configuration remains available through
`make_calibrated_sim()`. That interface charges and seals S1 and commands only
`[S2, S3, S4]`.

## Coursework interface

### Commands

`make_sim()` returns the symmetric teaching plant used by the Colab notebook.
Pass either command form to `sim.step()`:

| Command shape | Meaning |
|---|---|
| `(4,)` | One pressure for each segment S1--S4; broadcast to its five pouches |
| `(4, 5)` | One pressure for every `(segment, pouch)` pair |

Coursework commands are absolute pressures in psi and should remain in the
0--9 psi range. One call to `step()` advances one control interval.

### Observations

`reset()`, `step()`, and `observe()` return an observation dictionary:

| Key | Shape | Meaning |
|---|---:|---|
| `time` | scalar | simulation time in seconds |
| `tip_pos` | `(3,)` | Cartesian tip position `[x, y, z]` in metres |
| `tip_vel` | `(3,)` | Cartesian tip velocity in m/s |
| `tip_quat` | `(4,)` | tip orientation quaternion |
| `pouch_pressures` | `(4, 5)` | measured pressure for every pouch in psi |
| `segment_pressures` | `(4,)` | mean measured pressure for S1--S4 |
| `p_actual` | `(4, 5)` | internal pressure after pneumatic lag |
| `q` | model-dependent | MuJoCo generalized position vector |

The calibrated simulator additionally returns `reservoir_pressures` with shape
`(5,)`, `actuator_pressures` with shape `(3,)`, and `actuator_columns`, the
three zero-based segment indices that remain actively commanded.

### `SoftArmSim` methods

Construct this class through `make_sim()` for coursework or
`make_calibrated_sim()` for measured-plant replay.

| Member | Purpose |
|---|---|
| `reset(clear_log=True)` | reset physics, pneumatics, sensors, and optionally the pressure log |
| `step(command)` | apply a pressure command, advance one control tick, and return an observation |
| `observe()` | read the current observation without advancing time |
| `set_pre_inflation(psi)` | change the symmetric pre-inflation used for stiffness scaling |
| `actuator_columns` | indices of segments that accept runtime pressure commands |
| `set_reservoir_pressure(pressure, column=0)` | charge and seal a reservoir segment; advanced calibrated use |
| `clear_pressure_log()` | discard recorded pressure samples without resetting the plant |
| `get_pressure_log()` | return `time`, `p_cmd`, `actuator_cmd`, and `p_actual` NumPy arrays |
| `save_pressure_log(path, which="p_cmd", relative_time=False)` | export a selected pressure log to CSV |
| `render_frame(cam_azimuth=135, cam_elevation=-20, cam_distance=0.8, width=640, height=480)` | return an RGB image from an offscreen MuJoCo camera |
| `close()` | release the optional renderer |

For `save_pressure_log`, `which` may be `"p_cmd"`, `"actuator_cmd"`, or
`"p_actual"`. The method returns the written `Path`. Call `close()` when a
notebook is finished if rendering was used.

## Public package API

### Main construction functions

| Import | Purpose |
|---|---|
| `make_sim(control_hz=100, seed=0, **overrides)` | create the four-segment, twenty-pouch coursework simulator |
| `make_calibrated_sim(reservoir_pressure_psi=2, control_hz=100, topology="parallel", seed=0, **overrides)` | create the measured plant with sealed S1 and commands for S2--S4 |
| `SoftArmSim` | simulator class returned by both construction functions |

### Shared trajectory evaluation

These helpers reproduce the measured three-actuator evaluation task. They are
separate from the notebook's twenty-pouch controller. An evaluation controller
implements `compute(t, obs, ref)` and returns three pressures for S2--S4.

| Import | Purpose |
|---|---|
| `CircularTrackingTask` | immutable settings for control rate, settling, radius, frequency, baseline, and pressure limit |
| `CircularTrackingTask.baseline_command(max_pressure)` | validate and return the three-pressure baseline |
| `CircularTrackingTask.settle_steps` / `track_steps` | convert task durations into sample counts |
| `make_reference(home, t, task=None)` | return the task's three-dimensional circular position reference |
| `evaluate_controller(controller, task=None, sim=None)` | run settling and tracking, then return metrics and sampled signals |
| `TrackingResult` | result object containing RMSE, maximum error, phase lag, effort, trajectories, and commands |
| `TrackingResult.as_dict()` | return metrics and copies of the sampled arrays in a dictionary |
| `TrackingResult.plot(label="Controller")` | plot path, tracking error, and commanded pressures |

### Model and calibration tools

Most coursework users do not need these lower-level interfaces.

| Import | Purpose |
|---|---|
| `ArmConfig` | dataclass containing geometry, mechanics, pneumatics, and simulation parameters |
| `ArmConfig.n_channels` | total number of pressure channels |
| `ArmConfig.level_height()` | height of one modeled pouch level |
| `ArmConfig.col_azimuths()` / `azimuths()` | segment azimuths in radians |
| `ArmConfig.to_json(path)` / `from_json(path)` | save or load a validated configuration |
| `build_arm_xml(config)` | generate the MuJoCo MJCF XML string for an `ArmConfig` |
| `RobotCalibration.load(path=None)` | load and validate packaged or external calibration JSON |
| `RobotCalibration.make_arm_config()` | construct an `ArmConfig` from measured parameters |
| `RobotCalibration.simulator_kwargs(...)` | obtain calibrated simulator keyword arguments |
| `RobotCalibration.make_sim(...)` | construct a simulator directly from the calibration object |

## Repository files

| File | Purpose |
|------|---------|
| `soft_robotic_arm/model.py` | Generates the MuJoCo MJCF XML for the arm geometry and physics |
| `soft_robotic_arm/simulator.py` | `SoftArmSim` — articulated teaching and sealed-A model |
| `soft_robotic_arm/pouch_gas.py` | Pouch gas law and volume geometry (NumPy; shared with SOFA FEM) |
| `soft_robotic_arm/dynamic_simulator.py` | `DynamicArmSim` — unfitted two-way gas/body model |
| `soft_robotic_arm/shadow.py` | Packet parsing, mocap frame and force observer for the digital shadow |
| `soft_robotic_arm/calibration.py` | Loads the packaged calibration and constructs the simulator |
| `soft_robotic_arm/evaluation.py` | Shared circular trajectory and controller metrics |
| `soft_robotic_arm/data/calibration.json` | Fitted pressure, reservoir, and mechanics parameters |

## Development installation

From a checkout of this repository, install the package in editable mode with:

```bash
python -m pip install -e .
```

Coursework controller code may return four segment pressures or a `(4, 5)`
matrix of individual pouch pressures, limited to the safe 0--9 psi range.

## Docs

The [Cartesian RL tracking experiment](rl_tracking/README.md) trains a compact
preview and feedback policy on varied tip-position references and evaluates a
frozen controller on unseen 3D paths. It includes an isolated controller source
snapshot, calibrated pressure protection, matched PID and initial-policy
comparisons, and a CSV interface for custom references.

| File | Contents |
|------|---------|
| `docs/hardware_integration.md` | Network IPs, ZMQ protocol, OptiTrack data format, CSV format, coordinate frames, safety limits — everything needed to reconnect the twin to real hardware |
| `docs/arm_parameters.md` | Arm geometry and calibrated parameter reference |
| `docs/arm_model_guide.md` | Guide to the MJCF model structure |

## Calibration accuracy

Across 36 experiments, the calibrated mechanics replay achieves:
- **3.03 mm** mean lateral error
- **1.07 mm** mean axial error

Full desired-command replay (including actuator and reservoir dynamics):
- **3.34 mm** lateral, **1.17 mm** axial
- **0.44 psi** active-pressure, **0.09 psi** reservoir-pressure error
