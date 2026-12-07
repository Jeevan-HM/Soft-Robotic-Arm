# Post-submission study results

All values come from the saved job files in this folder. Development conditions are the six report conditions; the final test was run after the selection was frozen.

## Environment and preflight

{"python": "3.11.16", "mujoco": "3.15.0", "numpy": "2.4.6", "soft_robotic_arm": "0.4.2", "platform": "macOS-27.2.1-arm64-arm-64bit"}

- PASS: submitted notebook unchanged
- PASS: training rollout matches submitted code
- PASS: rebuilt simulator matches make_sim
- PASS: worker process matches main process
- PASS: report Table IV reproduced
- Plant settings with no effect on the simulator: none
- Seed 20261113 reproduced the submitted gains: True

## Selection

Rule: slew <= 0.7 x submitted; after-2 s RMSE and push peak <= 1.1 x submitted. Among passing designs: lowest after-2 s RMSE.

**Chosen: no change passed; keep the submitted controller** (frozen 2026-11-29 18:14:28)

Design: `{"gains": [0.9594914757364872, 0.9967148526240908, 0.4768526684561184, 2.401216951686087, 0.5830760863534512, 0.24609695719934505, 5.966712640687534], "anti_windup": true, "rate_limit": null, "blend_s": null, "delay_comp_s": null}`

## Phase 4 design variants (development, sampling seed 20261113)

| design | RMSE mm | after 2 s mm | slew psi/s | Jp | push peak mm | unrecovered pushes | rule | seeds passing |
|---|---|---|---|---|---|---|---|---|
| submitted | 0.812 | 0.193 | 8.66 | 59.11 | 2.087 | 0 | - | - |
| C1_slew_weight_0.006 | 0.831 | 0.252 | 6.32 | 57.25 | 2.622 | 0 | fail: slew, after2s, push_peak | 0/3 |
| C1_slew_weight_0.015 | 0.853 | 0.309 | 5.11 | 56.22 | 3.134 | 0 | fail: after2s, push_peak | 0/3 |
| C1_slew_weight_0.05 | 0.946 | 0.500 | 3.48 | 54.94 | 4.355 | 0 | fail: after2s, push_peak | 0/3 |
| C2_rate_limit_100 | 0.837 | 0.194 | 9.72 | 58.91 | 2.160 | 0 | fail: slew | 0/3 |
| C2_rate_limit_50 | 0.881 | 0.245 | 7.61 | 56.55 | 2.676 | 0 | fail: slew, after2s, push_peak | 0/3 |
| C2_rate_limit_25 | 0.967 | 0.333 | 5.76 | 54.73 | 3.484 | 0 | fail: after2s, push_peak | 0/3 |
| C2_rate_limit_10 | 1.260 | 0.636 | 3.78 | 51.25 | 4.543 | 0 | fail: after2s, push_peak | 0/3 |
| C3_startup_blend_0.25s | 0.813 | 0.190 | 9.13 | 58.80 | 2.062 | 0 | fail: slew | 0/3 |
| C3_startup_blend_0.5s | 0.816 | 0.166 | 11.85 | 60.38 | 1.918 | 0 | fail: slew | 0/3 |
| C3_startup_blend_1s | 0.984 | 0.279 | 8.53 | 60.57 | 2.191 | 0 | fail: slew, after2s | 0/3 |
| C3_startup_blend_2s | 1.395 | 0.256 | 7.40 | 58.01 | 2.431 | 0 | fail: slew, after2s, push_peak | 0/3 |
| C4_delay_comp_0.05s | 0.811 | 0.182 | 9.02 | 56.15 | 1.947 | 0 | fail: slew | - |
| C4_delay_comp_0.1s | 0.847 | 0.286 | 9.56 | 54.05 | 1.898 | 0 | fail: slew, after2s | - |
| C4_delay_comp_0.2s | 1.000 | 0.548 | 11.11 | 50.81 | 1.861 | 0 | fail: slew, after2s | - |

C4 trigger: after-2 s ratio at 0.1 s delay = 14.49; triggered = True

| delay compensation and plant delay | RMSE mm | after 2 s mm | slew psi/s | Jp | push peak mm | unrecovered pushes |
|---|---|---|---|---|---|---|
| c4_C4_delay_comp_0.1s__delay_0.5s | 8.617 | 8.814 | 44.83 | 389.52 | 6.110 | 2 |
| c4_C4_delay_comp_0.05s__delay_0.2s | 4.885 | 4.863 | 54.57 | 376.93 | 7.716 | 2 |
| c4_C4_delay_comp_0.05s__delay_0.1s | 2.646 | 2.531 | 59.68 | 361.63 | 5.084 | 2 |
| c4_C4_delay_comp_0.05s__delay_0.05s | 1.204 | 0.858 | 61.57 | 313.36 | 3.187 | 1 |
| c4_C4_delay_comp_0.1s__delay_0.2s | 4.782 | 4.763 | 59.83 | 380.01 | 5.320 | 0 |
| c4_C4_delay_comp_0.1s__delay_0.1s | 2.582 | 2.461 | 65.49 | 365.88 | 4.264 | 2 |
| c4_C4_delay_comp_0.1s__delay_0.05s | 1.274 | 0.950 | 68.57 | 330.60 | 3.703 | 2 |
| c4_C4_delay_comp_0.05s__delay_0.5s | 8.908 | 9.121 | 41.49 | 388.43 | 6.251 | 2 |
| c4_C4_delay_comp_0.2s__delay_0.05s | 1.463 | 1.168 | 79.55 | 347.63 | 2.876 | 2 |
| c4_C4_delay_comp_0.2s__delay_0.1s | 2.632 | 2.500 | 75.84 | 373.15 | 4.802 | 2 |
| c4_C4_delay_comp_0.2s__delay_0.2s | 4.642 | 4.622 | 69.21 | 385.11 | 6.139 | 2 |
| c4_C4_delay_comp_0.2s__delay_0.5s | 8.500 | 8.694 | 52.13 | 392.75 | 6.767 | 2 |

## Phase 1: sampling-seed spread and ablation (mean (min-max) over seeds)

### Retuned

| variant | seeds | validation cost | RMSE mm | after 2 s mm | slew psi/s | push peak mm |
|---|---|---|---|---|---|---|
| full | 5 | 0.863 | 0.815 (0.812-0.822) | 0.209 (0.193-0.235) | 8.195 (7.514-8.658) | 2.159 (2.068-2.251) |
| no_lead | 3 | 1.053 | 0.958 (0.956-0.959) | 0.529 (0.526-0.533) | 11.240 (10.853-11.904) | 2.265 (2.123-2.344) |
| no_pressure_feedback | 3 | 1.227 | 1.158 (1.114-1.221) | 0.815 (0.751-0.903) | 3.874 (3.562-4.308) | 4.162 (4.044-4.253) |
| no_integral | 3 | 0.864 | 0.816 (0.812-0.822) | 0.210 (0.196-0.235) | 8.024 (7.292-8.702) | 2.206 (2.094-2.314) |
| no_damping | 3 | 0.931 | 0.863 (0.860-0.865) | 0.326 (0.318-0.331) | 6.870 (6.753-6.987) | 3.455 (3.429-3.485) |
| no_feedforward | 3 | 1.372 | 1.430 (1.347-1.493) | 1.204 (1.100-1.281) | 11.677 (10.996-12.894) | 2.291 (2.179-2.378) |
| no_antiwindup | 3 | 0.862 | 0.816 (0.812-0.821) | 0.210 (0.196-0.231) | 8.193 (7.738-8.792) | 2.171 (2.062-2.234) |

### Switched off at the submitted gains (no retuning)

| removed | RMSE mm | after 2 s mm | slew psi/s | Jp | push peak mm | unrecovered pushes |
|---|---|---|---|---|---|---|
| no_lead | 1.249 | 0.962 | 7.01 | 55.89 | 2.078 | 0 |
| no_pressure_feedback | 1.439 | 1.195 | 2.82 | 54.06 | 3.979 | 0 |
| no_integral | 0.811 | 0.189 | 8.71 | 58.87 | 2.091 | 0 |
| no_damping | 1.021 | 0.612 | 12.43 | 80.68 | 3.015 | 0 |
| no_feedforward | 1.990 | 1.851 | 8.46 | 34.50 | 2.156 | 0 |
| no_antiwindup | 0.826 | 0.242 | 8.64 | 59.20 | 2.083 | 0 |

## Phase 2: matched PID

| run | Kp, Ki, Kd | at bound | validation cost | RMSE mm | after 2 s mm | slew psi/s | Jp | push peak mm | unrecovered pushes |
|---|---|---|---|---|---|---|---|---|---|
| pid_s20261113 | [4.277, 0.357, 0.206] | False | 1.648 | 1.729 | 1.553 | 3.58 | 39.35 | 3.972 | 0 |
| pid_s1 | [4.886, 0.377, 0.226] | False | 1.553 | 1.603 | 1.407 | 4.04 | 42.10 | 4.081 | 0 |
| pid_s2 | [4.185, 0.482, 0.231] | False | 1.655 | 1.744 | 1.572 | 3.46 | 38.92 | 3.853 | 0 |
| pid_s3 | [5.384, 0.455, 0.337] | False | 1.459 | 1.497 | 1.284 | 4.18 | 42.88 | 3.731 | 0 |
| pid_s4 | [4.846, 0.398, 0.334] | False | 1.523 | 1.585 | 1.388 | 3.79 | 40.59 | 3.584 | 0 |
| pidff_s20261113 | [4.089, 0.049, 0.414] | False | 1.375 | 1.338 | 1.071 | 3.53 | 53.49 | 3.337 | 0 |
| pidff_s1 | [4.844, 0.004, 0.351] | False | 1.324 | 1.265 | 0.973 | 4.03 | 55.62 | 3.493 | 0 |
| pidff_s2 | [4.065, 0.128, 0.37] | False | 1.392 | 1.354 | 1.090 | 3.53 | 54.10 | 3.413 | 0 |
| pidff_s3 | [5.248, 0.129, 0.473] | False | 1.260 | 1.203 | 0.895 | 4.16 | 55.45 | 3.242 | 0 |
| pidff_s4 | [4.609, 0.0, 0.446] | False | 1.312 | 1.266 | 0.979 | 3.81 | 54.15 | 3.230 | 0 |

Each PID search used the same number of candidates as the 7-gain search.

## Phase 3: robustness (frozen gains; noise rows average 5 seeds)

| test (RMSE mm / after 2 s mm / slew psi/s) | initial | submitted | pid | pidff |
|---|---|---|---|---|
| nominal | 1.066 / 0.711 / 4.2 | 0.812 / 0.193 / 8.7 | 1.729 / 1.553 / 3.6 | 1.338 / 1.071 / 3.5 |
| tip_mass_x0.75 | 1.109 / 0.789 / 4.2 | 0.819 / 0.267 / 8.7 | 1.643 / 1.461 / 3.5 | 1.320 / 1.056 / 3.5 |
| tip_mass_x1.25 | 1.075 / 0.714 / 4.2 | 0.836 / 0.252 / 8.6 | 1.813 / 1.643 / 3.6 | 1.366 / 1.099 / 3.6 |
| tip_mass_x1.5 | 1.125 / 0.782 / 4.2 | 0.884 / 0.363 / 8.6 | 1.896 / 1.731 / 3.7 | 1.403 / 1.138 / 3.6 |
| lag_0.4s | 0.924 / 0.567 / 3.9 | 0.745 / 0.172 / 8.2 | 1.577 / 1.407 / 3.6 | 1.088 / 0.797 / 3.4 |
| lag_0.8s | 1.204 / 0.857 / 4.4 | 0.874 / 0.238 / 9.2 | 1.889 / 1.709 / 3.5 | 1.575 / 1.327 / 3.7 |
| lag_1.0s | 1.338 / 1.001 / 4.7 | 0.938 / 0.302 / 9.7 | 2.058 / 1.878 / 3.5 | 1.803 / 1.570 / 3.8 |
| delay_0.05s | 1.161 / 0.770 / 6.3 | 1.216 / 0.874 / 52.8 | 1.890 / 1.689 / 5.0 | 1.501 / 1.213 / 4.4 |
| delay_0.1s | 1.901 / 1.691 / 25.6 | 2.887 / 2.791 / 54.3 | 2.317 / 2.120 / 8.3 | 1.821 / 1.532 / 6.8 |
| delay_0.2s | 4.694 / 4.678 / 30.1 | 5.218 / 5.218 / 49.8 | 5.019 / 5.081 / 16.9 | 4.043 / 4.025 / 16.2 |
| delay_0.5s | 8.909 / 9.113 / 24.0 | 9.146 / 9.367 / 39.0 | 9.173 / 9.367 / 15.3 | 8.375 / 8.490 / 15.0 |
| gain_all_x0.85 | 1.142 / 0.789 / 4.2 | 0.851 / 0.221 / 8.7 | 1.919 / 1.754 / 3.5 | 1.458 / 1.198 / 3.6 |
| gain_all_x1.15 | 1.016 / 0.667 / 4.1 | 0.785 / 0.187 / 8.7 | 1.582 / 1.395 / 3.7 | 1.268 / 1.002 / 3.5 |
| gain_col1_x0.8 | 1.113 / 0.738 / 4.0 | 0.860 / 0.207 / 8.3 | 1.808 / 1.621 / 3.4 | 1.417 / 1.154 / 3.4 |
| bias_col1_-0.25psi | 1.069 / 0.712 / 4.1 | 0.817 / 0.192 / 8.6 | 1.729 / 1.550 / 3.5 | 1.341 / 1.074 / 3.5 |
| bias_col1_0.25psi | 1.063 / 0.712 / 4.2 | 0.807 / 0.193 / 8.7 | 1.729 / 1.557 / 3.6 | 1.340 / 1.074 / 3.6 |
| stiffness_x0.8 | 1.095 / 0.758 / 4.2 | 0.818 / 0.225 / 8.7 | 1.693 / 1.512 / 3.7 | 1.339 / 1.072 / 3.6 |
| stiffness_x1.2 | 1.055 / 0.693 / 4.1 | 0.816 / 0.210 / 8.6 | 1.765 / 1.594 / 3.5 | 1.342 / 1.076 / 3.5 |
| pouch_noise_0.02psi | 1.066 / 0.711 / 4.2 | 0.812 / 0.193 / 8.8 | 1.729 / 1.553 / 3.6 | 1.338 / 1.071 / 3.5 |
| pouch_noise_0.1psi | 1.066 / 0.712 / 5.2 | 0.812 / 0.193 / 10.8 | 1.729 / 1.553 / 3.6 | 1.338 / 1.071 / 3.5 |
| tip_pos_0.1mm | 1.066 / 0.712 / 22.3 | 0.812 / 0.195 / 66.5 | 1.729 / 1.552 / 17.0 | 1.338 / 1.071 / 16.3 |
| tip_pos_0.5mm | 1.070 / 0.718 / 109.3 | 0.825 / 0.247 / 290.7 | 1.733 / 1.556 / 83.0 | 1.343 / 1.077 / 79.3 |
| tip_vel_1mm_s | 1.066 / 0.712 / 24.0 | 0.812 / 0.195 / 68.6 | 1.729 / 1.553 / 8.9 | 1.339 / 1.071 / 16.6 |
| tip_vel_5mm_s | 1.070 / 0.717 / 117.9 | 0.824 / 0.247 / 297.4 | 1.730 / 1.555 / 40.5 | 1.344 / 1.077 / 80.9 |

| push (mean peak mm / worst mm / unrecovered) | initial | submitted | pid | pidff |
|---|---|---|---|---|
| 0.025 N | 1.61 / 1.61 / 0 of 16 | 1.06 / 1.32 / 0 of 16 | 1.94 / 1.94 / 0 of 16 | 1.67 / 1.68 / 0 of 16 |
| 0.05 N | 3.34 / 3.95 / 0 of 16 | 2.57 / 3.75 / 0 of 16 | 3.88 / 4.05 / 0 of 16 | 3.47 / 4.01 / 0 of 16 |
| 0.1 N | 7.59 / 9.62 / 0 of 16 | 6.98 / 9.43 / 0 of 16 | 8.27 / 9.40 / 0 of 16 | 7.81 / 9.64 / 0 of 16 |
| 0.15 N | 12.68 / 15.59 / 0 of 16 | 12.30 / 15.40 / 0 of 16 | 13.17 / 15.24 / 0 of 16 | 12.88 / 15.60 / 0 of 16 |

## Final test (new paths and speeds, seed 3, run once)

| controller | RMSE mm | after 2 s mm | slew psi/s | Jp | push peak mm | unrecovered pushes |
|---|---|---|---|---|---|---|
| pidff | 1.563 | 1.412 | 6.03 | 56.82 | 3.429 | 0 |
| initial | 1.161 | 0.946 | 7.96 | 60.71 | 3.296 | 0 |
| submitted | 0.768 | 0.365 | 17.34 | 81.41 | 2.550 | 0 |
| pid | 1.781 | 1.663 | 5.73 | 44.68 | 3.890 | 0 |

### pidff

| condition | RMSE mm | after 2 s | max after 2 s | slew | Jp | push peak | recovery s |
|---|---|---|---|---|---|---|---|
| rose_slow | 1.413 | 1.146 | 1.389 | 3.91 | 39.58 | - | - |
| rose_fast | 2.063 | 1.933 | 2.473 | 8.81 | 79.58 | - | - |
| rose_push_minus_y | 1.513 | 1.280 | 4.296 | 5.08 | 43.36 | 3.343 | 0.8499999999999996 |
| rose_push_diagonal | 1.482 | 1.239 | 3.767 | 5.17 | 44.47 | 3.339 | 0.8499999999999996 |
| pentagon_slow | 1.443 | 1.147 | 1.252 | 3.22 | 62.35 | - | - |
| pentagon_fast | 2.066 | 1.907 | 2.261 | 6.83 | 97.08 | - | - |
| pentagon_push_minus_y | 1.523 | 1.257 | 3.719 | 4.35 | 64.35 | 3.336 | 0.8800000000000008 |
| pentagon_push_diagonal | 1.542 | 1.282 | 3.594 | 4.54 | 68.32 | 3.462 | 0.8599999999999994 |
| fourier_slow | 1.160 | 1.163 | 1.610 | 5.62 | 32.68 | - | - |
| fourier_fast | 1.953 | 1.968 | 2.857 | 11.92 | 76.20 | - | - |
| fourier_push_minus_y | 1.340 | 1.361 | 4.666 | 6.43 | 37.48 | 3.729 | 0.8800000000000008 |
| fourier_push_diagonal | 1.253 | 1.265 | 3.482 | 6.44 | 36.39 | 3.366 | 0.8499999999999996 |

### initial

| condition | RMSE mm | after 2 s | max after 2 s | slew | Jp | push peak | recovery s |
|---|---|---|---|---|---|---|---|
| rose_slow | 1.109 | 0.734 | 1.013 | 4.99 | 41.23 | - | - |
| rose_fast | 1.451 | 1.249 | 1.814 | 11.82 | 87.59 | - | - |
| rose_push_minus_y | 1.221 | 0.911 | 3.908 | 5.90 | 43.58 | 3.211 | 0.46000000000000085 |
| rose_push_diagonal | 1.157 | 0.813 | 2.589 | 5.81 | 43.71 | 3.212 | 0.46000000000000085 |
| pentagon_slow | 1.148 | 0.744 | 0.908 | 4.19 | 64.45 | - | - |
| pentagon_fast | 1.469 | 1.229 | 1.524 | 9.62 | 104.95 | - | - |
| pentagon_push_minus_y | 1.210 | 0.845 | 3.110 | 5.13 | 65.69 | 3.210 | 0.5099999999999998 |
| pentagon_push_diagonal | 1.221 | 0.863 | 3.136 | 5.08 | 67.91 | 3.334 | 0.4499999999999993 |
| fourier_slow | 0.765 | 0.760 | 1.209 | 7.86 | 36.12 | - | - |
| fourier_fast | 1.367 | 1.373 | 2.255 | 18.39 | 95.70 | - | - |
| fourier_push_minus_y | 0.945 | 0.959 | 4.092 | 8.27 | 39.31 | 3.586 | 0.4499999999999993 |
| fourier_push_diagonal | 0.871 | 0.877 | 3.266 | 8.44 | 38.29 | 3.223 | 0.46000000000000085 |

### submitted

| condition | RMSE mm | after 2 s | max after 2 s | slew | Jp | push peak | recovery s |
|---|---|---|---|---|---|---|---|
| rose_slow | 0.850 | 0.148 | 0.436 | 10.08 | 46.84 | - | - |
| rose_fast | 0.850 | 0.398 | 1.031 | 25.31 | 129.86 | - | - |
| rose_push_minus_y | 0.915 | 0.384 | 2.740 | 11.85 | 51.11 | 2.734 | 0.11999999999999922 |
| rose_push_diagonal | 0.894 | 0.327 | 2.092 | 12.55 | 52.13 | 2.054 | 0.3000000000000007 |
| pentagon_slow | 0.888 | 0.118 | 0.286 | 8.62 | 67.89 | - | - |
| pentagon_fast | 0.866 | 0.275 | 0.648 | 22.10 | 133.86 | - | - |
| pentagon_push_minus_y | 0.938 | 0.340 | 2.151 | 10.80 | 70.96 | 2.045 | 0.47000000000000064 |
| pentagon_push_diagonal | 0.941 | 0.348 | 2.410 | 10.79 | 73.39 | 2.619 | 0.11999999999999922 |
| fourier_slow | 0.276 | 0.251 | 0.788 | 18.95 | 56.43 | - | - |
| fourier_fast | 0.858 | 0.838 | 2.046 | 37.12 | 172.91 | - | - |
| fourier_push_minus_y | 0.524 | 0.533 | 3.447 | 19.87 | 61.79 | 3.439 | 0.28999999999999915 |
| fourier_push_diagonal | 0.415 | 0.413 | 2.437 | 20.04 | 59.80 | 2.411 | 0.3200000000000003 |

### pid

| condition | RMSE mm | after 2 s | max after 2 s | slew | Jp | push peak | recovery s |
|---|---|---|---|---|---|---|---|
| rose_slow | 1.559 | 1.332 | 2.230 | 3.77 | 29.75 | - | - |
| rose_fast | 2.132 | 2.010 | 2.999 | 8.50 | 65.99 | - | - |
| rose_push_minus_y | 1.662 | 1.463 | 3.827 | 5.02 | 34.74 | 3.842 | 1.67 |
| rose_push_diagonal | 1.701 | 1.512 | 4.806 | 5.37 | 36.58 | 3.886 | 1.6400000000000006 |
| pentagon_slow | 1.872 | 1.668 | 2.106 | 3.10 | 44.26 | - | - |
| pentagon_fast | 2.251 | 2.106 | 2.483 | 6.03 | 70.96 | - | - |
| pentagon_push_minus_y | 1.975 | 1.795 | 5.681 | 4.37 | 47.47 | 4.060 | 1.4000000000000004 |
| pentagon_push_diagonal | 2.007 | 1.834 | 5.022 | 4.70 | 51.69 | 3.830 | 1.6799999999999997 |
| fourier_slow | 1.272 | 1.266 | 2.233 | 5.06 | 25.23 | - | - |
| fourier_fast | 2.047 | 2.053 | 3.377 | 10.58 | 67.51 | - | - |
| fourier_push_minus_y | 1.495 | 1.513 | 5.555 | 6.24 | 31.82 | 3.882 | 1.7100000000000009 |
| fourier_push_diagonal | 1.398 | 1.405 | 4.060 | 6.00 | 30.16 | 3.841 | 1.67 |
