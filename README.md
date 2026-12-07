# Soft Robotic Arm — MuJoCo and SOFA Simulations

Every supplied current-robot run is **calibration data**: all 25 complete
actuation recordings plus three baseline-only logs. No supplied run is held
out or treated as a robot test, including files named `Holdout`.

The eight-regulator model is calibrated in native MuJoCo and native SOFA.
Across all 25 complete recordings, 3D tip calibration-fit RMSE is
**1.355 mm in MuJoCo and 1.356 mm in SOFA**. The 95th-percentile residual is
about 2.36 mm.
These are fit residuals, not independent physical accuracy estimates or a
guarantee of a globally minimal gap on future experiments.

The fit separates command-to-motion timing from pressure-sensor timing and
includes per-pouch response, exhaust recovery, creep, column interactions
and initial-deformation memory.

The visible arm shape is estimated from predicted tip position and orientation.
Interior deformation and contact forces are not identified by the available
base/tip recordings. The full SOFA FEM remains available; its geometry now uses
the same 0.296 m rest length as MuJoCo, with volume and cavity surfaces scaled
consistently.

See the [calibration report](mujoco/output/robot_calibration_all_runs/report.md)
and [motion-task comparison](mujoco/output/robot_calibration_all_runs/robot_vs_sim_task_motion.png).
Use `make_robot_sim()` for the active-A1–A5/B/C/D setup, or launch
`soft-arm-sofa/run_calibrated.sh` for SOFA. The original articulated MuJoCo
model and sealed-A PRC calibration remain available separately below.

The historical sealed-A calibration below is fitted to the 36 public experiments in
[`data/_data_extract`](https://github.com/Jeevan-HM/Soft-Robotic-Arm/tree/main/data/_data_extract).

## Historical PRC quick start

```bash
cd mujoco
uv sync
```

The default constructor is already the calibrated physical robot:

```python
from simulator import SoftArmSim

sim = SoftArmSim()                       # parallel plumbing, 2 psi charge
observation = sim.step([2.0, 5.0, 2.0]) # Segment 2, 3, and 4 pressures

# Reproduce the coupled-plumbing trials when needed.
coupled = SoftArmSim(topology="coupled", reservoir_pressure_psi=3.0)
```

Segment 1 is a charged, sealed five-pouch reservoir. Segments 2–4 are the only
runtime actuators, so commands always contain three absolute pressure
setpoints. The calibrated rest length is 0.296 m and the model pressure limit
is 11 psi; the recorded validation range uses 1–3 psi reservoir charges,
active-command peaks of 5 or 10 psi, and 0.1 Hz excitation.

Across all 36 experiments, the calibrated mechanics replay has 3.03 mm mean
lateral and 1.07 mm mean axial error. Full desired-command replay, including
actuator and reservoir dynamics, has 3.34 mm lateral, 1.17 mm axial,
0.44 psi active-pressure, and 0.09 psi reservoir-pressure error. These are
historical centered calibration/identification figures for motion pattern
and amplitude, not independent accuracy estimates for the active-eight model.

See [`mujoco/README.md`](mujoco/README.md) for calibration details, validation,
controller prototypes, demos, and file-level documentation.

## Which model to use

| Model | Entry point | Status |
|-------|-------------|--------|
| Calibrated eight-regulator tip pose | `make_robot_sim()`; `soft-arm-sofa/run_calibrated.sh` | Fitted; kinematically limited; no holdout |
| Historical sealed-A articulated | `make_calibrated_sim()` | Fitted to older sealed-A data |
| Two-way pouch gas / body | `make_dynamic_sim()` | Unfitted; not yet run in real MuJoCo |
| SOFA tetrahedral FEM | `soft-arm-sofa/soft_arm_sim.py` | Unfitted; sealing is exploratory |
| Live digital shadow | `mujoco/scripts/run_digital_twin.py` | Read-only; uses the unfitted two-way model |

None of these is yet a digital twin.

## Main files

```text
Soft-Robot-Arm/
├── mujoco/
│   ├── soft_robotic_arm/       package
│   │   ├── model.py, simulator.py          articulated model
│   │   ├── robot_response.py, robot_simulator.py   calibrated tip-pose model
│   │   ├── pouch_gas.py, dynamic_simulator.py      two-way gas/body model
│   │   ├── shadow.py                       live shadow helpers
│   │   ├── calibration.py, robot_data.py, evaluation.py
│   │   └── data/                           calibration JSON files
│   ├── scripts/                calibration, replay, hardware and shadow scripts
│   │   └── real-to-sim/        experiment collection
│   ├── tests/                  unit tests
│   ├── docs/                   hardware and parameter notes
│   ├── data/, output/          recordings and generated results
│   └── README.md
├── soft-arm-sofa/              SOFA scenes
│   ├── calibrated_arm.py, calibrated_scene.py   calibrated tip-pose model
│   ├── soft_arm_scene.py, soft_arm_sim.py       tetrahedral FEM
│   ├── mesh/soft_arm.msh
│   ├── docs/
│   └── README.md
├── course-project/             separate coursework project
└── README.md
```
