# RL controller trained from the CEM controller

A neural-network policy (2 × 256 tanh MLP) for planar tip tracking, trained with PPO. It starts
from a behaviour-cloned copy of the submitted seven-gain CEM controller, so RL begins at CEM-level
tracking and spends its effort on the cases where CEM fails: actuator delay, tip noise, plant
changes and pushes.

The submitted controller and `studies/final_controller.py` are not changed.

## Pipeline (`train_rl.py`)

| Stage | What it does |
|---|---|
| 0. Teacher score | CEM controller on the fixed validation set (18 episodes: nominal, 50 ms and 100 ms delay, 0.1 mm tip noise) |
| 1. DAgger BC | Collect states with a CEM/student mix (β = 1, ½, ¼, ⅛), label them with the CEM action, regress the actor onto them |
| 2. Critic warm-up | PPO updates with the actor frozen (200k steps), so the value function fits before the policy moves |
| 3. PPO | Stable-Baselines3 PPO, lr 3e-5, clip 0.1, target KL 0.015, γ 0.98, 3M steps; validation every 100k steps; best checkpoint kept (the BC policy is the starting bar) |

**Reward** = −(per-step CEM training cost): tracking error (mm) + 0.0015 · slew + 0.025 · effort +
0.04 · saturation, with −50 and episode end if the error passes 40 mm. RL and CEM optimise the same
cost; only the training conditions differ.

**Training conditions** (`rl_env.py`), sampled per 8 s episode and never told to the policy:
random multisine, chirp or waypoint signal (the notebook's training generator, new seeds); push in
50 % of episodes; actuator delay 0–120 ms (60 %); tip noise up to 0.2 mm and 2 mm/s (40 %); tip
mass, pressure lag, stiffness, actuator gain and bias, pouch noise (20–30 % each).

**Observation** (36 values, `rl_features.py`): target, target velocity, error, tip position and
velocity, the CEM law's integrator and pressure-filter states (computed from measurements, so the
deployed policy has them too), preview errors 0.05/0.1/0.2 s ahead, and the last 8 actions (to
infer delay). **Action**: planar effort in [−1, 1]², mapped to the four column pressures by the
same fixed allocation as CEM, `clip(4.5 + J⁺u, 0, 9)`.

## Run (from `course-project/`)

```bash
# 1. Check the pipeline (a few minutes)
.venv/bin/python studies/rl/train_rl.py --smoke
.venv/bin/python studies/rl/evaluate_rl.py --run studies/rl/runs/smoke --smoke

# 2. Full training (writes studies/rl/runs/final/)
.venv/bin/python studies/rl/train_rl.py

# 3. Once, after training: test on new paths
.venv/bin/python studies/rl/evaluate_rl.py --run studies/rl/runs/final
```

`progress.jsonl` logs every stage; `summary.json` holds teacher, BC and best-PPO validation scores.
`--skip-ppo` stops after cloning. Training time depends on simulator speed; the smoke run prints
minutes per stage, so you can estimate the full run from it.

## Test set (`evaluate_rl.py`, fixed 2026-12-03 before training)

New closed paths (Lissajous 3:2, centred limaçon, random Fourier seed 20271203) at 6 and 11 mm/s,
8 mm radius, 20 s, evaluation seed 3. Conditions: nominal; delay 25, 50, 75, 100 ms; 0.1 mm tip
noise (3 seeds); 0.05 N push at 135°; pressure lag 1.0 s; actuator gain 0.85. Controllers: RL
(PPO), BC only, CEM (submitted), PID+FF (seed 20261113). It uses the course evaluator and the
study's plant builder. The script refuses to run twice unless `--force` is given.

## Deploy

`rl_features.py` needs only NumPy: `reset_controller()` and `student_controller(reference, obs)`
load `runs/final/rl_policy.npz` and follow the course interface.

## Checks done before handing over

- The RL feature wrapper running the CEM law matched `final_controller.py` to 2e-15 psi over
  30,000 random input steps (including saturation).
- A linear least-squares fit from the observation to the teacher action had residual 6e-8 on
  unsaturated samples: the CEM action is an exact function of the observation, so cloning can be
  exact.
- Environment, DAgger collection and validation episodes ran end to end against a simple stand-in
  plant. The torch/Stable-Baselines3 stages and the MuJoCo plant were **not** run before handing
  over; run the smoke test first.
