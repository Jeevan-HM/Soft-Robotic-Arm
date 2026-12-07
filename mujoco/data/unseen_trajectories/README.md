# Unseen trajectories

| File | Duration | What it tests |
|---|---|---|
| `staircase_S3.csv` | 110 s | S3 steps 1.5-3-5-7-5-3-1.5 psi, 15 s holds: step response, settling, creep, hysteresis |
| `square_S2.csv` | 105 s | S2 square wave 1.5 <-> 6 psi, 20 s period: sharp fill and vent edges |
| `sawtooth_S4.csv` | 125 s | S4 sawtooth 1.5-6 psi, 10 s: 6 cycles slow-fill/fast-vent, then 6 fast-fill/slow-vent |
| `chirp_S2.csv` | 155 s | S2 sine 1.5-6 psi, frequency swept 0.03 -> 0.4 Hz (log) over 150 s: the frequency response |
| `multisine_all.csv` | 185 s | All four columns, sines at 0.07/0.11/0.13/0.17 Hz, 1.5-5.5 psi: never repeats |
| `random_all.csv` | 185 s | All four columns, independent smooth random pressure (< 0.25 Hz), 1.5-7 psi |
| `random_slow_all.csv` | 185 s | All four columns, independent smooth random pressure (< 0.08 Hz), 1.5-7 psi |
| `s1_pouch_steps.csv` | 105 s | S1 pouches 1-5 one at a time, 6 psi for 10 s then 10 s at 1.5: single-pouch response |

The December refit was trained only on 0.1 Hz sines (1.5 to 5/7/9 psi; some with one 2 s, +2 psi pulse).
None of these is a 0.1 Hz sine, so the robot runs test the model outside what it was fitted on. All stay within 0..7 psi.

Run each on the robot from `mujoco/` (same safety checks and log format as the sine runs; one command
per file, leave a few minutes between runs so creep from the last one dies down):

    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/staircase_S3.csv
    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/square_S2.csv
    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/sawtooth_S4.csv
    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/chirp_S2.csv
    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/multisine_all.csv
    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/random_all.csv
    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/random_slow_all.csv
    .venv/bin/python scripts/robot_limit_cycle.py --tip-only --trajectory data/unseen_trajectories/s1_pouch_steps.csv

Add `--dry-run` first to print the plan without touching the robot. Logs go to
`data/limit_cycle_runs/traj_<name>_<timestamp>.csv`. Simulator predictions are in
`output/unseen_trajectories_2026-12-07/`.
