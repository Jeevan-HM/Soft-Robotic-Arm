# Cartesian tip-position tracking evaluation

Simulation evidence from a frozen controller. Results use the calibrated three-actuator MuJoCo plant, including its 0.5 s nominal pressure transport delay and 0.6 s pneumatic time constant.

Acceptance: **passed**. 42 held-out 30 s reference/domain scenarios include startup in every full-episode metric. Half use nominal dynamics and half use independently randomized domains. Each nominal/randomized pair shares its reference. Some quintic settings also repeat deterministic paths, so these 42 scenarios do not represent 42 independent reference trajectories or a statistical confidence estimate.

Mean 3D Euclidean RMSE: **0.229 mm** learned, 0.687 mm Cartesian PID, 0.236 mm initial structured policy, 1.790 mm neutral hold.

The learned policy reduces mean error by 66.7% versus the tuned PID and 3.2% versus its initial parameters. Worst full-episode RMSE is 0.511 mm. Worst instantaneous error is 2.819 mm. Worst steady-window RMSE (t ≥ 3 s) is 0.264 mm.

| Reference family | Learned RMSE (mm) | Initial policy (mm) | PID (mm) | Neutral (mm) |
|---|---:|---:|---:|---:|
| sine | 0.383 | 0.390 | 0.989 | 2.113 |
| multisine | 0.231 | 0.243 | 0.581 | 1.301 |
| complex | 0.151 | 0.161 | 0.409 | 0.933 |
| chirp | 0.434 | 0.445 | 1.086 | 2.110 |
| waypoints | 0.062 | 0.069 | 0.490 | 1.535 |
| quintic | 0.034 | 0.034 | 0.297 | 2.472 |
| ellipse | 0.305 | 0.311 | 0.959 | 2.066 |

## Scope and method

CEM learns nine parameters of a compact preview and feedback policy from complete episode returns. This is episode-based RL policy search. A separately identified, fixed 3×3 local Jacobian allocates Cartesian efforts to S2–S4 pressures. The policy receives measured tip position/velocity, previous applied pressures, and five supplied reference samples up to 1.2 s ahead. It receives no waveform identity or MuJoCo generalized state.

Training used 1,920,000 transitions over 10 generations, one random training seed, and sine/multisine/constant path families. Reference amplitudes, phases, frequencies and plant parameters vary across training episodes. Validation uses separate seeds and selects the frozen checkpoint. Final test seeds and novel path families never select that checkpoint. Cartesian PID gains [1.5, 0.5, 0.5] also select on validation only.

The optimized cost is mean squared Euclidean tip error in mm², plus 0.002 times squared pressure-command increments, plus 1,000 times missing-horizon fraction and 1,000 per fault. It does not use the old bend-angle reward. No faulted or incomplete prefix can pass acceptance.

Tested position offsets relative to the settled home are bounded by ±[1.5, 2.5, 0.6] mm in x/y/z (maximum corner radius 2.98 mm). Sine base frequencies are 0.05/0.09/0.12 Hz, multisine components reach 0.204 Hz, complex components reach 0.24 Hz, and chirps span 0.03–0.18 Hz. Smooth waypoints, signed quintic moves, and 3D ellipses exercise unseen shapes.

Randomized cases vary mass and stiffness by ±10%, pneumatic lag and transport delay by ±15%, sealed S1 precharge from 1.8 to 2.2 psi, and pressure noise from 0.001 to 0.004 psi. These are simulator perturbations, not measured uncertainty intervals.

All learned runs: 42/42 full horizons, 0 faults, 0 pressure-command/slew violations. Maximum measured chamber pressure: 7.275 psi. Maximum out-of-plane bend: 0.669°.

Calibrated command ceilings invert regulator gain/bias to keep chamber targets within 9 psi: approximately [7.6372, 8.0674, 7.4740] psi. Normal command slew is 6 psi/s fill and 8 psi/s vent. Resulting-state protection checks every returned state. Emergency fallback remains a latched neutral command, not a proven hardware shutdown.

## Limits

Finite tests cannot establish tracking of every possible reference. Performance applies to the tested local workspace, smooth motion bandwidth, available reference preview, and simulated conditions. Discontinuous, fast, unreachable, or unpreviewed targets need separate evaluation. The study trains one RL seed. The physical twin's previously reported approximately 3.34 mm lateral replay discrepancy is separate from the submillimetre simulation controller error. No hardware validation or hardware command occurred.

The initial structured policy is already strong because it includes plant identification and preview. The initial-policy comparison isolates the additional benefit of learned parameters. The prior angle-based PPO checkpoints are historical diagnostics and do not provide a matched Cartesian baseline.

## Reproduction and evidence

See `../../README.md` for commands. `results.json` contains every case, acceptance gate, policy hash, metric definition, and trace-column contract. The course folder keeps the trained policy and compact quantitative evidence; generated raw traces and duplicated source snapshots were omitted because the evaluation commands can reproduce them.

Frozen policy SHA-256: `64a224462f7d67819fa1399ad3bcba59f93312702d86f64ae704230f69e34dd0`.
