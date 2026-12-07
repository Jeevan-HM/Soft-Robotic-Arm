# Cartesian controller design and RL training

The controller tracks the soft arm's **three-dimensional tip position**. It commands the three pressure regulators S2, S3, and S4. S1 remains a sealed reservoir. The simulation advances at 100 Hz, so the controller produces one pressure request every 10 ms of simulated time.

The current RL result is a **structured policy trained by cross-entropy policy search (CEM)**. Its structure comes from control design, and learning selects nine numerical parameters. The successful controller uses a fixed local pressure-to-position model and reference preview. It does not use a neural network, PPO, a critic, or a learned value function.

## Runtime control architecture

```mermaid
flowchart LR
    R["Desired tip path and supplied future samples"] --> C["Learned preview and feedback policy"]
    C -->|"virtual displacement q in m"| A["Pressure allocation: p0 + inverse J times q"]
    A --> P["Pressure bounds and slew projection"]
    P --> S["Pre-step safety and neutral override"]
    S -->|"applied S2-S4 pressure setpoints"| M["Pneumatics and MuJoCo mechanics"]
    M -->|"observed tip position and velocity"| C
    S -->|"previous applied setpoints for next tick"| C
    M -->|"S2-S4 segment-average pressures, angles and time"| S
    M -->|"resulting state after the tick"| K["Post-step safety check"]
    K -.->|"latch fault for next command"| S
    K --> T["Report fault and terminate test if needed"]
```

The forward path determines pressure commands. The feedback paths correct motion error and monitor the simulated state. The post-step check detects violations caused by the completed interval. It cannot undo pressure already applied. A latched neutral fallback is a simulation protection action, not a demonstrated hardware shutdown.

### Position coordinates and the fixed allocation model

After five seconds of neutral settling, the tip position defines the local origin. Desired and observed positions are offsets from that home. Neutral regulator commands are

\[
p_0=[4.5,\;1.8,\;4.5]^T\;\text{psi}.
\]

The identified local Jacobian maps a small change in regulator setpoints to a settled tip displacement:

\[
\Delta x\approx J\Delta p,\qquad
J\approx\begin{bmatrix}
0.000159 & -1.983253 & 0.000164\\
2.024734 & -0.000017 & -2.105266\\
-0.550371 & -0.539476 & -0.570220
\end{bmatrix}\;\text{mm/psi}.
\]

Rows represent x, y, and z. Columns represent S2, S3, and S4. The implementation stores J in metres/psi. Its condition number is about 3.845, and it is invertible at this operating point.

Identification runs separate +0.5 psi and -0.5 psi perturbations on each channel. Each trial uses 10 s at neutral followed by 10 s at the perturbed command. A central difference divides the two resulting positions by the 1 psi span. J stays fixed during CEM training and evaluation. It is a local static allocation model, not the entire nonlinear or delayed arm dynamics.

## The learned control law

Let x and v be the observed tip position offset and velocity. Let r, vr, and ar be the desired position, velocity, and acceleration. The error is e = r - x. The reference provider supplies five future samples at offsets 0.05, 0.2, 0.5, 0.8, and 1.2 s. The policy interpolates those samples at its learned horizon h.

\[
q=D_g r_h+f_v v_{r,h}+f_a a_{r,h}
  +k_p(r-x)+k_i I-k_d v,
\qquad p^*=p_0+J^{-1}q.
\]

Here q is a **virtual Cartesian displacement in metres**, not a force or torque. The first three terms anticipate the requested motion. The position-error term corrects deviations, the integral term reduces persistent offsets, and the measured-velocity term damps motion. The allocation converts q into three regulator setpoints in psi.

The nominal plant includes 0.5 s of pressure transport delay and a 0.6 s pneumatic time constant. Preview allows the policy to begin an appropriate pressure change before the target reaches that position. Velocity and acceleration feedforward compensate some of the lag. Generalization therefore means a new supplied path within the tested envelope, with preview available. It does not mean predicting an unpredictable external target.

| Learned parameter | Value | Units | Role |
|---|---:|---|---|
| x reference gain | 1.004150 | dimensionless | x feedforward scale |
| y reference gain | 0.995300 | dimensionless | y feedforward scale |
| z reference gain | 1.036227 | dimensionless | z feedforward scale |
| Velocity feedforward fv | 0.899635 | s | anticipates changing reference position |
| Acceleration feedforward fa | 0.070379 | s² | anticipates changes in reference velocity |
| Position feedback kp | 0.294399 | dimensionless | corrects current position error |
| Integral feedback ki | 0.048735 | 1/s | corrects persistent error |
| Measured-velocity damping kd | 0.059489 | s | damps observed tip motion |
| Preview horizon h | 0.590309 | s | selects the future sample used by the policy |

The integral state accumulates error with a per-axis limit of ±0.006 m·s. Conditional integration checks the previous requested displacement against J times the previous applied regulator command relative to neutral. It pauses integration when the unachieved part of a command would increase windup in the current error direction. This checks command projection, not the delayed measured chamber pressure.

The policy sees observed tip position and velocity, the current target, explicit future reference samples, and previous applied regulator commands. It receives neither the waveform identity nor randomized plant parameters. Tip position and velocity are ideal simulator observations in this study. The randomized sensor noise affects pressure measurements only.

## How the RL controller was built

1. Identify J from symmetric pressure perturbations and fix the neutral operating point.
2. Choose the nine-parameter preview/feedback law and physically meaningful parameter bounds. Initialize it with an informed controller. The structure and initialization are engineering choices, not learned discoveries.
3. Sample candidate parameter vectors from a Gaussian search distribution. Clip candidates to the parameter bounds. Each generation contains 16 candidates, including the current mean and incumbent policy.
4. Run every candidate on the same six training episodes for that generation. Each episode lasts 20 s at 100 Hz. Across generations, vary sine/multisine/constant references, amplitudes, phases, and base frequency, plus simulated plant parameters.
5. Rank candidates by complete-episode cost, retain the best four, and move the search mean and standard deviation 75% toward their statistics. Keep 25% of the previous distribution and enforce minimum standard deviations to retain exploration.
6. Compare the training winner, updated mean, and incumbent on six separate validation episodes. Save a candidate only when its validation cost improves. Freeze the chosen policy before any final test.

```mermaid
flowchart LR
    D["Gaussian distribution over nine parameters"] --> P["16 candidate policies"]
    P --> E["Six 20 s training episodes per policy"]
    E --> L["Tip error, command changes and failure penalties"]
    L --> Q["Rank and retain four elites"]
    Q --> U["Update mean and spread"]
    U --> D
    Q --> V["Separate validation: winner, mean, incumbent"]
    U --> V
    V --> F["Best validation policy frozen for tests"]
```

The completed run used 10 generations and **1,920,000 training transitions**: 16 candidates × 6 episodes × 2,000 ticks × 10 generations. Validation and identification samples are additional. The final retained parameters first appeared at generation 4 and remained best through generation 10. Only one RL training seed has been evaluated.

Training perturbations are mass and stiffness ±10%, pneumatic lag and transport delay ±15%, sealed S1 precharge 1.8–2.2 psi, and pressure sensor noise 0.001–0.004 psi. These ranges are experimental simulator perturbations, not measured uncertainty intervals.

For an episode with N intended ticks, n recorded ticks and F latched faults, CEM minimizes

\[
L=\frac{1}{N}\sum_{k=1}^{n}\left(\|e_k\|_{\mathrm{mm}}^2
   +0.002\|\Delta p_k\|_{\mathrm{psi}}^2\right)
   +1000\left(1-\frac{n}{N}\right)+1000F.
\]

Lower cost means better performance. The negative cost can be viewed as the episodic return. The missing-horizon and fault penalties prevent early failure from avoiding the remainder of the tracking cost. This is the Cartesian learning objective; the reused environment's older bend-angle reward does not select this policy.

CEM belongs to direct policy search: it improves policy parameters from observed returns without differentiating the plant. The underlying method is described by [Mannor, Rubinstein and Gat, ICML 2003](https://cdn.aaai.org/ICML/2003/ICML03-068.pdf). Our finite search does not establish a globally optimal policy.

## Brief PID explanation

The Cartesian PID uses the same J, neutral commands, plant, pressure limits, and slew limits:

\[
p^*_{\mathrm{PID}}=p_0+J^{-1}\left[k_p e+k_i I+k_d(v_r-v)\right].
\]

P responds to present position error. I accumulates error to reduce bias. D uses current desired velocity minus observed velocity, so it damps motion and reacts to how the error is changing. The integral clips at the same ±0.006 m·s bound, but this baseline has no conditional integration. It uses current reference information without future preview.

A grid of 12 gain combinations was scored on the validation set. The selected gains were **kp = 1.5, ki = 0.5/s, kd = 0.5 s**. The test data did not tune these gains. This is a validation-tuned baseline, not a claim of optimal PID tuning.

The previous 42-scenario test gave 0.229 mm mean scenario RMSE for the learned policy, 0.236 mm for its initial parameters, 0.687 mm for PID, and 1.790 mm for neutral hold. The 66.7% reduction versus PID combines structure, preview, and tuning. The additional benefit attributable to CEM within this structure was 3.2% versus the initial policy.

## Fresh random-reference tests

The same frozen checkpoint was tested on **24 newly generated random paths**, each in both a nominal plant and an independently randomized plant. Four controllers ran every scenario, producing **192 complete 30 s episodes and 576,000 recorded control samples**. No new path was used to train, select, or tune a controller.

The paths include five-component random multisines with independent frequencies from 0.025 to 0.20 Hz on each axis, and smooth random waypoints at irregular times connected by C2 quintic curves. Half of each family starts at zero, and half starts at a random position offset. Each path receives one recorded global scale factor before any controller evaluation, using analytic or exact polynomial extrema to remain within the original local axis envelope. The reference is not clipped or adjusted online to hide tracking error.

| Metric, all 48 scenarios | Learned policy | Initial preview policy | Cartesian PID | Neutral hold |
|---|---:|---:|---:|---:|
| Mean trial 3D RMSE (mm) | **0.163** | 0.179 | 0.598 | 1.206 |
| Pooled 3D RMSE (mm) | **0.192** | 0.204 | 0.617 | 1.247 |
| Pooled RMSE after 3 s (mm) | **0.099** | 0.122 | 0.605 | 1.258 |
| Pooled P95 Euclidean error (mm) | **0.219** | 0.267 | 1.114 | 2.164 |
| Pooled P99 Euclidean error (mm) | **0.906** | 0.910 | 1.449 | 2.483 |
| Complete episodes | 48/48 | 48/48 | 48/48 | 48/48 |
| Faults / command-bound / slew violations | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The learned policy reduced mean trial RMSE by **72.7% versus PID** and **9.1% versus its initial parameters**. It beat PID in all 48 scenarios and its initial policy in 45 of 48. The three exceptions remain in the report. Its worst trial RMSE was 0.398 mm, but its worst instantaneous error was **2.133 mm** during offset startup. Low RMS error does not imply the tip stays below that error at every instant.

The pooled x/y/z RMSE was [0.0806, 0.1678, 0.0471] mm. Across all samples, 98.30% of Euclidean errors were below 0.5 mm and 99.08% were below 1 mm. Mean trial RMSE was 0.1626 mm in nominal plants and 0.1635 mm in randomized plants. Random multisines averaged 0.1275 mm, and irregular waypoint paths averaged 0.1986 mm. The generated paths' maximum speeds ranged from 0.685 to 3.675 mm/s.

The learned controller used 0.3759 psi mean trial RMS command deviation from neutral, versus 0.2880 psi for PID. Its mean trial total command variation was 21.13 psi, versus PID's 25.26 psi. This shows a command-usage tradeoff: the learned policy used larger offsets from neutral but less summed command change. These are regulator command measures, not physical air consumption or energy.

Read the [random-reference report](../runs/random-references-2026-10-27/report.md), [full saved metrics](../runs/random-references-2026-10-27/results.json), and [reference/response figure](../runs/random-references-2026-10-27/random-reference-results.png). Fixed example paths were chosen before their results, rather than selected for their smallest tracking error.

## Bounds and interpretation of results

Normal calibrated regulator limits are approximately [7.6372, 8.0674, 7.4740] psi for S2–S4, with lower bounds zero. These invert actuator gain/bias so nominal chamber targets stay within 9 psi. Normal fill/vent limits are 6/8 psi per second. Independent protection checks the three active segments' average measured pressures, bend, out-of-plane angle, and timestamps before applying commands and after advancing the simulator. This protection does not monitor each individual pouch or the sealed S1 reservoir.

The tested reference offsets are local: x ±1.5 mm, y ±2.5 mm, and z ±0.6 mm. Full-episode metrics include startup. Mean scenario RMSE is the arithmetic mean of each trial's 3D Euclidean RMSE. Pooled RMSE first combines squared errors from all samples and then takes a square root; it generally differs from the mean scenario RMSE. Percentiles describe the Euclidean error distribution, not per-axis errors. Steady metrics exclude the first three seconds.

Fresh random-reference results, original traces, exact seeds, and failure counts are saved separately from the prior held-out results. The frozen controller and PID gains remain unchanged during those tests. Smooth random references respect the local position envelope; this does not establish tracking of discontinuities, white noise, larger unreachable targets, or targets without preview. Physical calibration discrepancy and hardware performance remain separate from simulation accuracy.

## Source and reproduction

- [Policy implementation](../tip_policy.py)
- [Training, PID, and original evaluation](../tip_experiment.py)
- [Saved learned parameters](../runs/tip-cem-seed7/policy.json)
- [Original 42-scenario report](../runs/tip-held-out/report.md)
- [Fresh random-reference tests](../runs/random-references-2026-10-27/report.md)
- [Custom CSV path interface](../follow_path.py)
- [Workspace commands](../README.md)
