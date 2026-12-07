# Complete guide to the Cartesian RL controller

The illustrated Word version is now available at
[`Cartesian_RL_Controller_System_and_Results.docx`](../../docs/Cartesian_RL_Controller_System_and_Results.docx).
It includes the newly trained controller with all four columns active and no
sealed S1, along with the matched PRC comparison plot. Four-column learned
tracking achieved 0.1577 mm mean scenario RMSE on 42 held-out scenarios and
0.0961 mm on 48 fresh random scenarios, with zero faults or command violations.
The compact numerical results are in
[`full-actuation/summary.json`](../results/full-actuation/summary.json).

This document explains the complete tip-position control system in the
`course-project` folder. It is written for an intermediate Python programmer
who understands functions, classes, NumPy arrays, and basic feedback control,
but may be new to MuJoCo and reinforcement learning.

The short, precise description is:

> The active controller is a real 100 Hz closed-loop pressure controller for a
> simulated soft arm. It is a **hybrid controller**: engineers chose a
> model-based preview/feedforward/feedback equation, and cross-entropy policy
> search learned nine numerical parameters of that equation from complete
> MuJoCo episodes. At runtime the frozen policy maps the measured tip state and
> planned reference into three pressure setpoints.

It is reasonable to call the training method reinforcement learning because a
policy is improved from episode returns without plant derivatives. More
specifically, it is **structured direct policy search with CEM**. It is not a
neural network, PPO, SAC, a critic-based method, or end-to-end deep RL.

The validated claim is deliberately narrower than “tracks any reference.” The
frozen policy has tracked smooth, previously unseen, planned paths inside the
tested local workspace and bandwidth in simulation. Discontinuous,
unreachable, unpreviewed, or much faster paths have not been validated.

## Contents

1. [The control task](#1-what-control-task-is-being-solved)
2. [System architecture](#2-system-architecture)
3. [Code map](#3-where-each-part-of-the-code-lives)
4. [How the code was built](#4-how-the-code-was-built)
5. [Reference paths](#5-the-reference-path)
6. [Policy equations and parameters](#6-the-policy-in-detail)
7. [One control cycle](#7-one-complete-10-ms-control-cycle)
8. [Plant step and MuJoCo](#8-what-happens-inside-one-plant-step)
9. [CEM/RL training and reward](#9-how-the-rl-policy-is-trained)
10. [Data separation](#10-training-validation-and-test-separation)
11. [PID benchmark](#11-the-pid-benchmark)
12. [Quantitative results](#12-quantitative-simulation-results)
13. [Control and anti-cheating audit](#13-is-it-an-actual-controller-or-is-it-cheating)
14. [Claims and limitations](#14-what-the-current-results-do-and-do-not-prove)
15. [Run instructions](#15-how-to-run-it)
16. [Reading and modifying the code](#16-how-to-read-and-modify-the-implementation)

## 1. What control task is being solved?

The controlled variable is the arm-tip position in three Cartesian axes:

$$
x = [x_{tip},\;y_{tip},\;z_{tip}]^T.
$$

The control input is a vector of three absolute regulator setpoints:

$$
u = [p_{S2},\;p_{S3},\;p_{S4}]^T \quad \text{in psi}.
$$

Segment S1 remains sealed and acts as a precharged reservoir. Segments S2, S3,
and S4 are actively commanded. The neutral regulator command is

$$
u_0=[4.5,\;1.8,\;4.5]^T\;\text{psi}.
$$

Each episode first lets the arm settle at neutral. The measured settled tip
position becomes the local origin. References and observations are therefore
tip **offsets from the measured home position**, not absolute MuJoCo world
coordinates. A desired CSV point of `[0, 1, -0.2]` mm means “stay at the
settled x position, move 1 mm in y, and move -0.2 mm in z.”

The controller runs once every 10 ms:

- outer control rate: 100 Hz;
- control interval: 0.01 s;
- active outputs: three absolute pressures in psi;
- tracked output: three-dimensional tip offset in metres internally and
  millimetres in reports.

The simulator uses smaller internal integration steps while the controller
holds a pressure request for the 10 ms control interval.

## 2. System architecture

The solid arrows below are the runtime causal path. The desired reference is
available to the controller, but it is never sent to MuJoCo. MuJoCo receives
only pressure setpoints.

```mermaid
flowchart LR
    subgraph reference["Planned reference"]
        CSV["CSV or generated path<br/>time, x, y, z"]
        INTERP["Smooth reference provider<br/>position, velocity, acceleration"]
        CSV --> INTERP
    end

    subgraph controller["Controller at 100 Hz"]
        PREVIEW["Current target + five future<br/>reference samples"]
        STATE["Measured tip position/velocity<br/>previous applied pressure"]
        POLICY["Frozen learned policy<br/>preview + feedback + anti-windup"]
        ALLOC["Pressure allocation<br/>u* = u0 + J^-1 q"]
        PREVIEW --> POLICY
        STATE --> POLICY
        POLICY --> ALLOC
    end

    subgraph constraints["Command handling"]
        PROJECT["Pressure and slew projection"]
        SAFE1["Pre-step safety check<br/>neutral fallback if latched"]
        ALLOC --> PROJECT --> SAFE1
    end

    subgraph plant["Dynamic plant"]
        PNEU["Regulator calibration<br/>transport delay + pneumatic lag"]
        WRENCH["Pressure-generated wrench"]
        MJ["MuJoCo mechanics"]
        SENSORS["Tip and pressure observations"]
        SAFE1 -->|"three pressure setpoints"| PNEU --> WRENCH --> MJ --> SENSORS
    end

    SENSORS --> STATE
    INTERP --> PREVIEW
    SENSORS --> SAFE2["Post-step safety check"]
    SENSORS --> METRICS["Tracking error and episode cost"]
    INTERP --> METRICS
    SAFE2 -.->|"latch for next command / terminate"| SAFE1
```

There are two separate phases:

1. **Offline training:** CEM repeatedly changes nine policy parameters, runs
   full simulated episodes, and keeps parameter sets with better returns.
2. **Runtime control:** the selected parameters are frozen. There is no CEM
   search, gradient update, critic, or online learning in the 100 Hz loop.

## 3. Where each part of the code lives

| File | Responsibility |
|---|---|
| [`rl_tracking/tip_policy.py`](../tip_policy.py) | The nine-parameter policy, input checks, anti-windup, pressure allocation, and checkpoint format |
| [`rl_tracking/tip_experiment.py`](../tip_experiment.py) | Jacobian identification, environment creation, episode loop, Cartesian cost, CEM training, PID baseline, and held-out evaluation |
| [`rl_tracking/follow_path.py`](../follow_path.py) | Load a custom CSV, construct a smooth reference, run the frozen controller, and save a trace |
| [`rl_tracking/reference_signals.py`](../reference_signals.py) | Smooth scalar reference families used by generated experiments |
| [`rl_tracking/random_evaluation.py`](../random_evaluation.py) | Generate fresh random paths and compare learned, initial, PID, and neutral controllers |
| [`src/course_project/env.py`](../../src/course_project/env.py) | One safe control step: project command, check safety, step plant, check the resulting state |
| [`src/course_project/projection.py`](../../src/course_project/projection.py) | Static pressure limits, asymmetric fill/vent slew limits, and optional total-pressure projection |
| [`src/course_project/safety.py`](../../src/course_project/safety.py) | Independent latched safety checks and neutral fallback |
| [`src/course_project/plants/soft_arm.py`](../../src/course_project/plants/soft_arm.py) | Adapter between the course controller interface and the calibrated soft-arm simulator |
| [`rl_tracking/policies/tip-cem-seed7.json`](../policies/tip-cem-seed7.json) | Frozen learned parameters, allocation matrix, neutral pressure, preview contract, and training metadata |

The simulator dependency creates a real `mujoco.MjModel` and
`mujoco.MjData`. Its `step()` method applies pneumatic dynamics and a
pressure-generated wrench before calling `mujoco.mj_step`. The plant adapter
then returns the resulting sensor values. The controller code never assigns the
tip position or MuJoCo generalized coordinates.

## 4. How the code was built

The implementation was developed in layers so each layer has a clear contract.

### 4.1 Wrap the dynamic plant

`SoftArmPlant` presents a small interface to the rest of the project:

- `reset()` returns a measured plant observation;
- `step(pressure_vector)` advances the dynamic plant;
- `pressure_bounds` exposes feasible regulator limits;
- `dt` exposes the 0.01 s controller interval.

This prevents the controller from depending on MuJoCo internals. The controller
sees tip position, tip velocity, pressure observations, and the previously
applied command. It does not see `qpos`, `qvel`, constraint forces, the
random seed, or hidden randomized model parameters.

### 4.2 Put command constraints outside the policy

The policy is allowed to request any finite three-vector. The environment then
projects that request into the actuator-feasible set. With the current
calibration:

- lower command limit: 0 psi on each active channel;
- upper limits: approximately `[7.6372, 8.0674, 7.4740]` psi;
- maximum fill rate: 6 psi/s, or +0.06 psi per 10 ms tick;
- maximum vent rate: 8 psi/s, or -0.08 psi per 10 ms tick.

Keeping projection outside the policy guarantees the same command rules for
the learned controller, PID, and neutral baseline. The environment records
three distinct values: desired action, projected action, and applied action.

### 4.3 Add an independent safety supervisor

The safety supervisor checks timestamps, bend, out-of-plane angle, measured
active-segment pressures, and commanded pressures. A fault latches a known
neutral fallback. The environment checks both before and after a physics step,
because a safe current state can move outside the envelope during the next
10 ms interval.

This is useful simulation protection logic. It is not a substitute for a
hardware pressure-relief system or emergency stop.

### 4.4 Identify a local pressure-to-tip map

The soft arm is nonlinear and delayed, but a local static map helps allocate a
desired Cartesian correction among the three pressure channels. The
identification procedure is:

1. settle at neutral for 10 s;
2. command +0.5 psi on one active channel and settle for 10 s;
3. repeat at -0.5 psi;
4. subtract the two settled tip positions;
5. divide by the 1 psi difference;
6. repeat for S2, S3, and S4.

This central difference produces

$$
\Delta x \approx J\Delta u,
$$

with

$$
J =
\begin{bmatrix}
 0.0001594 & -1.9832529 &  0.0001640\\
 2.0247343 & -0.0000165 & -2.1052664\\
-0.5503708 & -0.5394760 & -0.5702199
\end{bmatrix}
\;\text{mm/psi}.
$$

The implementation stores this matrix in metres/psi. Its condition number is
about 3.85, so the inverse is numerically usable at this operating point. This
matrix is a local allocator, not a complete model of delay, hysteresis, or
nonlinear dynamics.

### 4.5 Write a structured policy

The policy class was written as a deterministic control equation with a small
number of interpretable parameters. That choice makes training inexpensive,
keeps runtime behavior inspectable, and embeds known actuator geometry.

### 4.6 Wrap the policy in complete episodes

`run_case()` resets and settles the plant, creates the reference, executes the
100 Hz feedback loop, records the actual response, and calculates a Cartesian
episode cost. This function is the bridge between the controller and CEM.

### 4.7 Optimize the policy parameters

CEM treats the simulator as a black box. It samples parameter vectors, calls
`run_case()`, ranks complete-episode costs, and updates its sampling
distribution. The best validation policy is written to JSON.

### 4.8 Freeze and evaluate

Held-out and fresh-random evaluation load the JSON checkpoint without modifying
it. The evaluation code hashes the checkpoint bytes so an accidental policy
change during testing is detected.

## 5. The reference path

### 5.1 Generated training and test references

`VectorReference` creates independent smooth x, y, and z trajectories. It can
return desired position, velocity, and acceleration at any time:

$$
(r(t),\dot r(t),\ddot r(t)).
$$

Training uses sine, multisine, and constant paths. Held-out evaluation also
contains complex modulated signals, chirps, waypoints, quintic moves, and
ellipses. The validated local position envelope is:

| Axis | Reference offset limit |
|---|---:|
| x | ±1.5 mm |
| y | ±2.5 mm |
| z | ±0.6 mm |

Fresh random multisine tests use component frequencies from 0.025 to 0.20 Hz.
Random waypoint paths use irregular waypoint times and smooth quintic
connections.

### 5.2 Custom CSV references

`follow_path.py` expects:

```text
time_s,x_mm,y_mm,z_mm
0.0,0.0,0.0,0.0
...
```

The loader verifies finite values, strictly increasing timestamps, a start time
of zero, and at least two samples. Positions are converted from millimetres to
metres. The knots are joined with C2 quintic Hermite segments, so position,
velocity, and acceleration are available without finite-difference noise at
runtime.

### 5.3 How the reference reaches the policy

At each controller tick, the reference provider supplies:

- current position `r(t)`;
- five future positions;
- five future velocities;
- five future accelerations.

The fixed preview offsets are

$$
[0.05,\;0.20,\;0.50,\;0.80,\;1.20]\;\text{s}.
$$

The policy contains a learned horizon and linearly interpolates those five
samples at that horizon. The final learned horizon is about 0.5903 s.

This is **planned-reference preview**. It is common when a trajectory is known
in advance, such as a robot following a precomputed path. It is not access to
the future simulated response. If commands arrive unpredictably in real time,
this policy needs a no-preview mode or a reference predictor.

The reference is generated by the experiment runner. Only the resulting
pressure vector is passed into `env.step()` and the simulator. The simulator
does not receive or read the reference.

## 6. The policy in detail

### 6.1 Inputs, state, and output

One `TipPolicy.compute()` call receives:

| Signal | Shape | Units | Source |
|---|---:|---|---|
| measured tip offset, $x$ | 3 | m | MuJoCo sensor minus settled home |
| measured tip velocity, $v$ | 3 | m/s | MuJoCo sensor |
| current reference, $r(t)$ | 3 | m | reference provider |
| preview positions | 5 × 3 | m | reference provider |
| preview velocities | 5 × 3 | m/s | reference provider |
| preview accelerations | 5 × 3 | m/s² | reference provider |
| previous applied command | 3 | psi | environment |
| control interval, $dt$ | 1 | s | environment |

That is 58 numeric inputs including `dt`. The policy's persistent internal
state is:

- a three-axis error integral;
- the previous requested virtual Cartesian displacement.

Both reset at the beginning of an episode.

The output is a three-vector of requested absolute regulator pressures in psi.

### 6.2 Control equation

Let the learned horizon be $h$. Interpolation gives the planned reference
at that horizon:

$$
r_h=r(t+h),\qquad \dot r_h=\dot r(t+h),\qquad
\ddot r_h=\ddot r(t+h).
$$

The current position error is

$$
e=r(t)-x.
$$

The policy calculates a virtual Cartesian displacement:

$$
q =
D_g r_h
+ f_v\dot r_h
+ f_a\ddot r_h
+ k_p e
+ k_i I
- k_d v,
$$

where $D_g=\operatorname{diag}(g_x,g_y,g_z)$. The pressure request is

$$
u^*=u_0+J^{-1}q.
$$

`q` is measured in metres. It is a virtual displacement used for allocation;
it is not a force or torque.

Each term has a clear purpose:

| Term | Purpose |
|---|---|
| $D_g r_h$ | Converts the future target position into a nominal steady pressure offset |
| $f_v\dot r_h$ | Begins moving early for a changing path |
| $f_a\ddot r_h$ | Anticipates changes in reference velocity |
| $k_p(r-x)$ | Corrects current measured position error |
| $k_i I$ | Corrects persistent bias |
| $-k_dv$ | Damps measured tip motion |
| $J^{-1}$ | Allocates the virtual Cartesian request to S2–S4 pressures |

The nominal plant has substantial pressure transport delay and pneumatic lag.
Preview and reference derivatives compensate some of that delay; feedback
corrects what the local model and feedforward terms do not predict.

### 6.3 Learned parameters

| Parameter | Initial | Allowed range | Learned | Units |
|---|---:|---:|---:|---|
| $g_x$ | 1.000 | 0.5 to 1.5 | 1.004150 | dimensionless |
| $g_y$ | 1.000 | 0.5 to 1.5 | 0.995300 | dimensionless |
| $g_z$ | 1.000 | 0.5 to 1.5 | 1.036227 | dimensionless |
| $f_v$ | 0.900 | 0 to 1.8 | 0.899635 | s |
| $f_a$ | 0.120 | -0.3 to 0.8 | 0.070379 | s² |
| $k_p$ | 0.300 | 0 to 2.0 | 0.294399 | dimensionless |
| $k_i$ | 0.050 | 0 to 0.5 | 0.048735 | 1/s |
| $k_d$ | 0.050 | 0 to 0.6 | 0.059489 | s |
| $h$ | 0.600 | 0.5 to 1.2 | 0.590309 | s |

The learned values remain close to the informed initial controller. This is
consistent with the evaluation: CEM improves the structured initial controller
by a modest amount, while the structure itself supplies much of the advantage
over the current PID benchmark.

### 6.4 Integral state and anti-windup

Without protection, the integral can continue growing while pressure or slew
limits prevent the requested command. That stored error can cause a large
overshoot after the constraint clears.

The policy reconstructs the virtual displacement achieved by the previous
**applied setpoint**:

$$
q_{achieved}=J(u_{applied}-u_0).
$$

If the unachieved part $(q_{previous}-q_{achieved})$ and the current error
have the same sign on an axis, integrating more error would worsen windup, so
integration on that axis pauses. Otherwise:

$$
I \leftarrow \operatorname{clip}(I+e\,dt, -0.006, 0.006)
\quad \text{m·s}.
$$

This anti-windup uses the applied regulator setpoint. It does not estimate the
delayed pressure inside each chamber.

## 7. One complete 10 ms control cycle

The essential runtime logic is equivalent to:

```python
observation = environment.reset()
home = observation.plant.tip_position.copy()
policy.reset()

for each 10_ms_tick:
    # Values available before the action
    target_now = reference.sample(observation.time)
    preview = reference.preview(observation.time)
    position = observation.plant.tip_position - home
    velocity = observation.plant.tip_velocity
    previous_applied = observation.previous_action

    # Closed-loop controller
    requested_pressure = policy.compute(
        position_offset_m=position,
        velocity_m_s=velocity,
        reference_now_m=target_now.position,
        preview_positions_m=preview.position,
        preview_velocities_m_s=preview.velocity,
        preview_accelerations_m_s2=preview.acceleration,
        previous_applied_psi=previous_applied,
        dt=0.01,
    )

    # Constraints, safety, pneumatic dynamics, and MuJoCo
    result = environment.step(requested_pressure)
    observation = result.observation

    # Score the state produced by the pressure command
    target_after_step = reference.sample(observation.time).position
    actual_after_step = observation.plant.tip_position - home
    error = target_after_step - actual_after_step
```

The order matters. The error used for scoring comes from the tip position
returned **after** pressure dynamics and MuJoCo advance. The new observation is
then used to calculate the next command. This is sampled-data closed-loop
control.

## 8. What happens inside one plant step?

`environment.step(requested_pressure)` performs these operations in order:

1. validate that the request is a finite three-vector;
2. project it onto static pressure and per-tick slew limits;
3. apply the pre-step safety supervisor and neutral fallback if latched;
4. pass the applied three-pressure command to `SoftArmPlant.step()`;
5. convert regulator setpoints through calibrated gain and bias;
6. apply pressure transport delay;
7. update first-order pneumatic chamber dynamics;
8. convert chamber pressures into a mechanical wrench;
9. advance the MuJoCo model;
10. read the resulting tip position, tip velocity, and pressures;
11. run a post-step safety check;
12. return the new observation and applied-action diagnostics.

The arm therefore cannot “snap” to the target. A target affects motion only by
changing the policy's pressure request, which then passes through actuator and
mechanical dynamics.

## 9. How the RL policy is trained

### 9.1 Why CEM was used

Cross-entropy method policy search works well here because:

- the policy has only nine parameters;
- MuJoCo and safety logic do not need to be differentiable;
- an entire episode can be reduced to one scalar cost;
- parameter bounds are easy to enforce;
- candidates can be evaluated in parallel.

CEM maintains a Gaussian distribution over parameter vectors. It repeatedly
samples controllers, evaluates them, and shifts the distribution toward the
best group.

### 9.2 Training loop

The implemented training loop is:

```python
mean = informed_initial_parameters
std = initial_search_spread
best = mean

for generation in range(10):
    cases = make_six_new_randomized_training_cases()

    population = sample_16_gaussian_candidates(mean, std)
    population[0] = mean
    population[1] = best
    population = clip_to_parameter_bounds(population)

    # Every candidate sees the same cases in this generation.
    training_costs = [
        mean(run_case(case, candidate).cost for case in cases)
        for candidate in population
    ]

    elites = four_candidates_with_lowest_cost(training_costs)
    mean = 0.25 * old_mean + 0.75 * mean(elites)
    std = max(0.25 * old_std + 0.75 * std(elites), minimum_std)

    # Selection uses a separate fixed validation set.
    validation_candidates = [best_training_candidate, mean, best]
    replace_best_only_if_validation_cost_improves(validation_candidates)
    save_best_policy_and_training_history()
```

For the supplied run:

- training seed: 7;
- generations: 10;
- candidates per generation: 16;
- elite candidates: 4;
- training episodes per candidate: 6;
- duration per training episode: 20 s;
- ticks per episode: 2,000;
- recorded training transitions:
  $10\times16\times6\times2000=1{,}920{,}000$;
- recorded training episodes: 960.

Validation episodes and Jacobian identification are additional. The retained
policy first appeared at generation 4 and remained the best validation policy
through generation 10.

### 9.3 Domain randomization

Training rebuilds the simulated plant with randomized parameters:

- mass and stiffness: ±10%;
- pneumatic time constant and transport delay: ±15%;
- sealed S1 precharge: 1.8 to 2.2 psi;
- pressure measurement noise: 0.001 to 0.004 psi.

This asks one policy to work across a family of plants rather than one exact
parameter set. These ranges are chosen simulation perturbations; they are not
measured hardware uncertainty intervals.

### 9.4 The reward, stated exactly

The implementation minimizes an episode cost. For an intended horizon of
$N$ ticks, $n$ recorded ticks, Cartesian error $e_k$ in millimetres,
applied command increment $\Delta u_k$ in psi, and $F$ faults:

$$
C =
\frac{1}{N}\sum_{k=1}^{n}\|e_k\|_2^2
+ \frac{0.002}{N}\sum_{k=1}^{n}\|\Delta u_k\|_2^2
+ 1000\frac{N-n}{N}
+ 1000F.
$$

The reinforcement-learning return is

$$
R=-C.
$$

The four pieces mean:

1. **tracking error:** prefer the actual tip close to the desired tip;
2. **command-change penalty:** mildly discourage rapidly changing pressures;
3. **missing-horizon penalty:** prevent early termination from avoiding later
   tracking error;
4. **fault penalty:** make unsafe/faulted episodes unattractive.

There is no discount factor, critic, TD target, replay buffer, or gradient
through MuJoCo. CEM uses the complete episode return to rank candidates.

The reusable environment also computes an older scalar bend-angle reward for
the earlier angle-control work. `run_case()` deliberately ignores that value.
The Cartesian cost above is the learning signal that selects this policy.

### 9.5 How RL is integrated

RL is integrated at the **parameter-selection layer**, not as another signal
inside the runtime equation:

```mermaid
flowchart LR
    DIST["CEM distribution over 9 parameters"] --> SAMPLE["16 candidate controllers"]
    SAMPLE --> ROLLOUT["Six complete MuJoCo episodes each"]
    ROLLOUT --> RETURN["Cartesian episode returns"]
    RETURN --> ELITE["Keep four elites"]
    ELITE --> UPDATE["Update distribution"]
    UPDATE --> DIST
    ELITE --> VALIDATE["Separate validation selection"]
    VALIDATE --> JSON["Frozen policy JSON"]
    JSON --> RUNTIME["100 Hz deterministic controller"]
```

The learned artifact is the nine-number vector in the JSON checkpoint. Loading
that vector configures the deterministic `TipPolicy` class.

## 10. Training, validation, and test separation

| Split | Purpose | References | Plant cases |
|---|---|---|---|
| Training | Update CEM distribution | 60 generated case definitions across 10 generations; sine, multisine, constant | randomized |
| Validation | Select the retained policy and PID gains | six fixed 24 s cases; sine, multisine, constant | three nominal, three randomized |
| Held-out test | Final structured evaluation | 21 unique paths from seven families, each run nominal and randomized = 42 scenarios | nominal and randomized |
| Fresh random test | Additional unseen-reference check | 24 newly generated multisine/waypoint paths, each run nominal and randomized = 48 scenarios | nominal and randomized |

Held-out families include complex modulation, chirp, waypoint, quintic, and
ellipse references that CEM did not train on. The fixed validation set is reused
each generation and could be overfit by repeated model selection; the two test
sets remain separate.

The random-reference generator fixes each path before controller evaluation and
applies one global scale factor to keep it inside the local envelope. It does
not clip or modify the reference online based on tracking error.

## 11. The PID benchmark

The Cartesian PID controller uses the same neutral pressures, allocation
matrix, plant, projection, and safety system:

$$
u^*_{PID}=u_0+J^{-1}
\left[k_p(r-x)+k_iI+k_d(\dot r-v)\right].
$$

- P reacts to present position error.
- I accumulates error to reduce steady bias.
- D reacts to desired velocity minus measured velocity.

The selected gains are:

$$
k_p=1.5,\qquad k_i=0.5\;\text{s}^{-1},\qquad k_d=0.5\;\text{s}.
$$

They were selected from 12 gain combinations on the validation set. PID uses
current position and velocity-reference information but does not receive the
learned controller's future preview. The learned-versus-PID result therefore
compares complete controller designs. The learned-versus-initial-policy result
is the cleaner measure of what CEM added to the shared structured design.

## 12. Quantitative simulation results

### 12.1 Held-out structured test

The frozen policy was evaluated on 42 plant scenarios: seven reference
families, three unique paths per family, and nominal/randomized plant versions.

| Controller | Mean scenario 3D RMSE | Complete | Faults |
|---|---:|---:|---:|
| Learned structured policy | **0.2287 mm** | 42/42 | 0 |
| Initial structured policy | 0.2362 mm | 42/42 | 0 |
| Cartesian PID | 0.6872 mm | 42/42 | 0 |
| Neutral hold | 1.7900 mm | 42/42 | 0 |

CEM improved mean RMSE by 3.2% relative to its initial structured controller.
The full learned design improved it by 66.7% relative to the current PID
benchmark. Every learned-policy scenario had RMSE below 1 mm; the worst
scenario RMSE was about 0.511 mm.

### 12.2 Fresh random-reference test

Twenty-four new paths were each run on nominal and randomized plants, producing
48 matched scenarios per controller and 192 total controller episodes.

| Metric across 48 scenarios | Learned | Initial structured | PID | Neutral |
|---|---:|---:|---:|---:|
| Mean trial 3D RMSE | **0.1630 mm** | 0.1793 mm | 0.5978 mm | 1.2063 mm |
| Pooled 3D RMSE | **0.1920 mm** | 0.204 mm | 0.6171 mm | 1.247 mm |
| Pooled RMSE after 3 s | **0.0992 mm** | 0.122 mm | 0.605 mm | 1.258 mm |
| Complete episodes | 48/48 | 48/48 | 48/48 | 48/48 |
| Faults | 0 | 0 | 0 | 0 |
| Command-bound/slew violations | 0 | 0 | 0 | 0 |

The learned policy beat PID in all 48 matched scenarios and beat the initial
structured policy in 45 of 48. Mean trial RMSE improved by 72.7% versus PID and
9.1% versus the initial structured policy.

Across learned-policy samples:

- 98.30% of Euclidean errors were below 0.5 mm;
- 99.08% were below 1 mm;
- the worst instantaneous error was 2.133 mm during an offset startup;
- nominal mean trial RMSE was 0.1626 mm;
- randomized mean trial RMSE was 0.1635 mm.

RMS summarizes a complete trajectory. It does not mean every instantaneous
sample stays below the RMS value.

### 12.3 Fully actuated, non-PRC comparison

The simulator also supports a `segments_four` layout in which S1, S2, S3,
and S4 are all commanded. S1 is not sealed, so this layout does not use the
reservoir/PRC configuration. A `pouches_twenty` layout commands every pouch
independently.

The current Cartesian CEM checkpoint is **not** used in this comparison. It was
identified and trained for three active channels with sealed S1, so applying it
to four or twenty outputs would be dimensionally invalid. The verified
full-actuation result below uses the constrained bend-angle PID controller.

Fresh 100 Hz runs used a 4 degree reference, seed 101, 3 seconds of neutral
settling, 0--9 psi command limits, 6 psi/s fill, and 8 psi/s vent:

| Reference | Sealed-S1 calibrated PID RMSE | All-four-segment PID RMSE | All-four maximum error | Faults |
|---|---:|---:|---:|---:|
| 20 s multisine, center 0.08 Hz | 1.0262 degrees | **1.0234 degrees** | 1.9253 degrees | 0 |
| 30 s sine, 0.05 Hz | **1.6673 degrees** | 1.7175 degrees | 2.6480 degrees | 0 |
| 30 s sine, 0.10 Hz | 1.9017 degrees | **1.8667 degrees** | 2.7504 degrees | 0 |
| 30 s sine, 0.15 Hz | 2.2090 degrees | **2.0129 degrees** | 2.9360 degrees | 0 |

Every full-actuation run completed its full horizon with zero faults and
approximately zero out-of-plane motion. The all-four layout improved the
0.10 Hz and 0.15 Hz sine RMSE by about 1.8% and 8.9%, respectively, relative
to the sealed-S1 calibrated run. It was about 3.0% worse at 0.05 Hz and nearly
equal on the multisine.

The twenty-pouch PID produced the same tracking trajectory as the four-segment
PID. This PID deliberately broadcasts each segment correction to all five
pouches in that segment, so it does not exploit independent pouch authority.
Independent twenty-pouch control would require a controller trained or designed
to output twenty distinct values.

This is not a pure PRC ablation. The calibrated sealed-S1 plant also includes
calibrated regulator gain/bias and 0.5 seconds of transport delay, while the
teaching four/twenty-output plant uses identity regulators and zero transport
delay. A new four-output Cartesian Jacobian and a separately trained CEM
checkpoint have now been evaluated. The Word version linked above includes
the learned Cartesian comparison and its model differences.

The detailed protocol and raw numeric summary are in the
[full-actuation report](../../docs/full-actuation-results-2026-10-27.md).

The archived data are in:

- [held-out results](../results/held-out/results.json);
- [fresh-random summary](../results/random-references/summary.json);
- [fresh-random report](../results/random-references/report.md).

## 13. Is it an actual controller, or is it cheating?

### 13.1 Control-theory audit

A closed-loop controller needs five causal elements:

1. a desired output;
2. measurement of the actual output;
3. a control law based on desired and measured values;
4. an actuator input that changes the plant through dynamics;
5. the new measurement fed into the next control calculation.

This implementation has all five. At every tick, measured tip position and
velocity change the pressure request. The pressure request is constrained,
passes through pneumatic delay and lag, generates a mechanical wrench, advances
MuJoCo, and produces the next sensor measurement.

The nonzero learned feedback gains also matter numerically. Changing only the
measured position while holding the reference fixed changes the requested
pressure. The action is therefore not a prerecorded reference-to-pressure
lookup.

### 13.2 Leakage and gaming audit

| Possible shortcut | What the code does |
|---|---|
| Set tip position or `qpos` equal to the target | Never. The controller outputs only three pressures; the simulator advances dynamics. |
| Give the target directly to the plant | Never. The runner gives reference arrays to the policy; the plant receives only pressure setpoints. |
| Read future simulated tip motion | Never. Preview contains desired path values only. The next actual tip is read after stepping physics. |
| Memorize a waveform name or case ID | The policy input has no family name, case name, seed, or trajectory ID. |
| Read randomized plant parameters | The policy does not receive mass, stiffness, lag, delay, precharge, or noise settings. |
| Use absolute episode time to replay a command script | Absolute time is not a policy input. |
| Tune on final test results | CEM and PID selection use training/validation data. Held-out and fresh-random sets are evaluation-only. |
| Modify the policy during random evaluation | The checkpoint bytes are hashed and verified unchanged. |
| Clip the reference online to make error smaller | Random paths are globally scaled once before any controller runs. |
| End a bad episode early to avoid error | Missing-horizon and fault penalties make early termination expensive. |
| Score the requested target as the measured output | Metrics subtract the target from the tip sensor returned after the physics step. |

### 13.3 Preview is an assumption, not hidden leakage

The policy knows up to 1.2 s of the **desired planned trajectory**. This gives it
an advantage over a controller that sees only the current command, especially
because the pneumatic plant is delayed. That preview is explicitly part of the
controller interface, stored in the checkpoint contract, and used on every
training and test path.

It would be misleading to claim performance on unpredictable references that
do not provide future samples. It is accurate to claim planned-path tracking.

### 13.4 Independent checks

The controller, reference, safety, and evaluation tests cover:

- policy input contract and feedback behavior;
- anti-windup and pressure allocation;
- reference derivatives and train/test seed separation;
- failure penalties and reproducibility;
- frozen-checkpoint hash verification;
- CSV interpolation;
- random-reference bounds and metric calculations;
- calibrated pressure and post-step safety behavior.

The focused controller/reference/safety suite currently passes 95 tests. The
neutral baseline is substantially worse than active control, which also
confirms that the reported target motion is not being copied into the plant
state.

The complete course-project suite was also run after this document update:
**344 tests passed, 3 were skipped, 1 known test was expected to fail, and 41
subtests passed**. The expected failure documents an older recurrent-SAC
checkpoint-configuration issue; it is outside this Cartesian controller path.

The evidence supports the conclusion that this is an actual closed-loop
controller in simulation. It does not establish hardware performance or a
formal stability proof.

## 14. What the current results do and do not prove

The results support:

- three-dimensional closed-loop tip-position control in the MuJoCo model;
- pressure actuation through delay, lag, and mechanical dynamics;
- generalization to the tested smooth unseen path families;
- robustness to the stated domain-randomization ranges;
- safe completion under the implemented simulation monitors;
- a modest measurable benefit from CEM over the informed initial policy.

They do not support:

- universal tracking of “any” mathematical reference;
- discontinuous steps, white-noise commands, or unreachable positions;
- performance outside x ±1.5 mm, y ±2.5 mm, z ±0.6 mm;
- the same accuracy at substantially higher frequency;
- operation without future reference samples;
- robustness to realistic vision/state-estimation delay and noise;
- hardware pressure, deformation, leakage, or material uncertainty;
- global optimality of the nine parameters;
- formal closed-loop stability;
- superiority of RL alone over every possible PID design.

Important experimental limitations are:

1. Tip position and velocity are ideal simulator observations. Pressure
   measurement noise is randomized, but Cartesian sensing noise and delay are
   not.
2. The local allocation matrix is identified from the same simulator family
   used for training and testing.
3. Only one CEM training seed is reported.
4. The same six validation episodes are reused across generations.
5. The learned controller receives preview while the current PID benchmark does
   not.
6. Active-segment average pressure is monitored; each pouch and sealed S1 are
   not independently protected by this course-level supervisor.
7. The anti-windup estimate uses applied setpoints, not delayed chamber
   pressures.

## 15. How to run it

Run these commands from the `course-project` folder.

Set up the project:

```bash
uv sync --group dev
```

Run the supplied policy on the example ellipse:

```bash
uv run python -m rl_tracking.follow_path \
  --policy rl_tracking/policies/tip-cem-seed7.json \
  --reference rl_tracking/examples/ellipse.csv \
  --output runs/cartesian-ellipse
```

The output folder contains:

- `results.json`: aggregate metrics and run metadata;
- `trace.csv`: time, target, actual tip, applied/measured pressures, faults,
  bend, and out-of-plane angle.

Train a new controller:

```bash
uv run python -m rl_tracking.tip_experiment train \
  --seed 7 --generations 10 --population 16 --workers 4 \
  --output runs/cartesian-training
```

Evaluate that policy on the held-out suite:

```bash
uv run python -m rl_tracking.tip_experiment evaluate \
  --policy runs/cartesian-training/policy.json \
  --output runs/cartesian-held-out
```

Generate and evaluate fresh random references:

```bash
uv run python -m rl_tracking.random_evaluation \
  --policy rl_tracking/policies/tip-cem-seed7.json \
  --output runs/cartesian-random \
  --workers 4
```

Run the complete automated test suite:

```bash
uv run pytest -q
```

## 16. How to read and modify the implementation

A useful reading order is:

1. read `TipPolicy.compute()` in
   [`tip_policy.py`](../tip_policy.py);
2. read `run_case()` in
   [`tip_experiment.py`](../tip_experiment.py);
3. read `AngleTrackingEnv.step()` in
   [`env.py`](../../src/course_project/env.py);
4. inspect `PressureProjector.project()` in
   [`projection.py`](../../src/course_project/projection.py);
5. return to `train()` in
   [`tip_experiment.py`](../tip_experiment.py);
6. inspect
   [`random_evaluation.py`](../random_evaluation.py) to see how final
   matched evaluation is kept separate from training.

When changing the system, keep these contracts explicit:

- state whether a signal is measured, commanded, or hidden;
- attach units to every array;
- score the state returned after physics, not a desired or intermediate value;
- keep training, validation, and final tests separate;
- freeze and hash the evaluated checkpoint;
- compare controllers on identical references and plant seeds;
- disclose preview and any model information used by one controller;
- retain neutral and initial-policy baselines so learning gains can be
  separated from gains due to controller structure.

That separation is what makes the current result interpretable: the simulator
performs the plant dynamics, the policy performs control, and CEM only selects
the policy's nine parameters offline.
