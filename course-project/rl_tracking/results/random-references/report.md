# Fresh random-reference evaluation

Simulation evidence in a small relative workspace and stated reference bandwidth; no universal-reference or hardware guarantee. Learned and initial use preview; PID uses current reference position and analytic velocity.

24 unique random 30-second paths × nominal/randomized plant = 48 matched scenarios, each evaluated with four frozen controllers (192 episodes). Half the paths per family start at zero; half start at random reference offsets. Plant starts at its measured settled home.

| Controller | Mean trial RMSE (mm) | Pooled RMSE (mm) | Pooled steady RMSE (mm) | Pooled P95 (mm) | Pooled P99 (mm) | Worst error (mm) | Complete | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| learned | 0.1630 | 0.1920 | 0.0992 | 0.2186 | 0.9061 | 2.1325 | 48/48 | 0 |
| initial | 0.1793 | 0.2043 | 0.1224 | 0.2670 | 0.9105 | 2.1325 | 48/48 | 0 |
| pid | 0.5978 | 0.6171 | 0.6048 | 1.1136 | 1.4488 | 2.1325 | 48/48 | 0 |
| neutral | 1.2063 | 1.2466 | 1.2584 | 2.1643 | 2.4833 | 2.7570 | 48/48 | 0 |

Learned-vs-baseline reductions compare the arithmetic mean of scenario RMSE values:

- Versus initial: 9.05% reduction; lower error in 45/48 scenarios.
- Versus pid: 72.73% reduction; lower error in 48/48 scenarios.
- Versus neutral: 86.48% reduction; lower error in 48/48 scenarios.

The compact archive retains the aggregate metrics, path-generation protocol, policy hash, per-axis errors, bias, and pressure metrics. Generated 100 Hz raw traces were omitted from the course folder; rerunning the random-reference command recreates them.

Policy/PID receive ideal simulator tip position and velocity; randomized sensor noise is applied to pressure measurement only, not Cartesian state.

PID gains were fixed at (1.5, 0.5, 0.5) from the previous validation set. No new test was used for training, tuning, or selecting the policy. Learned and initial controllers receive five future reference samples; PID receives the current reference and its analytic velocity. This is a comparison of complete controller designs, not an isolated proof of RL superiority.

Pressure effort is command RMS deviation from neutral in psi; variation is summed absolute command changes in psi, not physical energy. Metrics include startup; steady metrics begin at 3 s. Pooled RMSE takes the square root only after pooling all squared 3D errors.

Frozen policy SHA-256: `64a224462f7d67819fa1399ad3bcba59f93312702d86f64ae704230f69e34dd0`
