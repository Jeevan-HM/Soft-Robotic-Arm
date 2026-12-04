# Soft robot arm control course project

This is the main workspace for the RAS 556 soft-arm control project. The
validated controller tracks the arm's three-dimensional tip position with a
nine-parameter preview/feedback policy trained by cross-entropy policy search
(CEM). A Cartesian PID controller provides the matched benchmark. The earlier
recurrent SAC and PPO bend-angle controllers remain available for comparison.

The work is simulation-only. Hardware integration and the physical reservoir
computer extension are outside the current validation scope.

## Run the Cartesian tip-position controller

Run all commands from this `course-project` directory. Set up the environment:

```bash
uv sync --group dev
```

Run the supplied trained controller on the example ellipse:

```bash
uv run python -m rl_tracking.follow_path \
  --policy rl_tracking/policies/tip-cem-seed7.json \
  --reference rl_tracking/examples/ellipse.csv \
  --output runs/cartesian-ellipse
```

The command writes `results.json` and `trace.csv` to
`runs/cartesian-ellipse`. Reference CSV files use the columns
`time_s,x_mm,y_mm,z_mm`; positions are offsets from the settled home position.

Train a new controller and evaluate it on held-out trajectories:

```bash
uv run python -m rl_tracking.tip_experiment train \
  --seed 7 --generations 10 --population 16 --workers 4 \
  --output runs/cartesian-training

uv run python -m rl_tracking.tip_experiment evaluate \
  --policy runs/cartesian-training/policy.json \
  --output runs/cartesian-held-out
```

Evaluate the supplied trained controller on newly generated random references:

```bash
uv run python -m rl_tracking.random_evaluation \
  --policy rl_tracking/policies/tip-cem-seed7.json \
  --output runs/cartesian-random \
  --workers 4
```

Run the complete course-project test suite:

```bash
uv run pytest -q
```

The controller equations, learning procedure, PID benchmark, architecture
diagram, and quantitative results are in
[`rl_tracking/docs/controller_design.md`](rl_tracking/docs/controller_design.md).
Fresh PID results for the fully actuated, non-PRC four-segment and
twenty-pouch layouts are in
[`docs/full-actuation-results-2026-10-27.md`](docs/full-actuation-results-2026-10-27.md).

## Cartesian RL with all four columns active

The four-column controller actively commands S1--S4 and uses no sealed
reservoir or PRC. Its 3 by 4 allocation matrix uses a minimum-norm
pseudoinverse. This is a separately trained checkpoint for the coursework
plant, with identity regulators, zero transport delay, and pneumatic lag.

Run its frozen policy on a CSV:

```bash
uv run python -m rl_tracking.full_actuation follow \
  --policy rl_tracking/policies/tip-four-cem-seed7.json \
  --reference rl_tracking/examples/ellipse.csv \
  --output runs/cartesian-four-ellipse
```

Train and evaluate a new four-column policy:

```bash
uv run python -m rl_tracking.full_actuation train \
  --seed 7 --generations 10 --population 16 --workers 4 \
  --output runs/cartesian-four-training-new

uv run python -m rl_tracking.full_actuation evaluate \
  --policy runs/cartesian-four-training-new/policy.json \
  --output runs/cartesian-four-evaluation-new --workers 4
```

The Word report in `docs/Cartesian_RL_Controller_System_and_Results.docx`
explains the complete system with rendered equations and flowcharts and gives
the sealed-S1 and fully actuated results. The complete four-column traces,
reference manifests, and source snapshots are saved in
`runs/cartesian-four-evaluation`.

## Earlier bend-angle controllers

The earlier recurrent Soft Actor-Critic (SAC) policy and Stable-Baselines3 PPO
alternative track signed bend angle. A constrained angular PID controller is
their benchmark.

The code is runnable in three actuator layouts:

| Mode | Policy outputs | Simulator | Use case |
|---|---:|---|---|
| `calibrated_three` | 3 | Calibrated plant with sealed S1 | Closest match to the proposal |
| `segments_four` | 4 | All four segment pressures | Fully actuated segment study |
| `pouches_twenty` | 20 | Every pouch pressure | Maximum simulated control authority |

All controller actions are absolute pressures in psi. The default commissioned
plane is y-z, with positive bending toward S2. The arm hangs along -z.

## What is implemented

- A common plant interface for the calibrated 3-channel, 4-segment, and
  20-pouch simulators.
- Orientation- or chord-based signed bending, out-of-plane monitoring, and
  correctly aligned reference preview at 50, 100, and 200 ms.
- Sine, smooth multi-sine, constant, minimum-jerk quintic, and bounded complex
  amplitude/frequency-modulated references.
- Deterministic pressure projection with pressure bounds, asymmetric fill/vent
  slew limits, and an optional coupled total-pressure limit.
- An independent, latched safety supervisor with a known neutral fallback.
- A projection-aware PID controller with anti-windup.
- A GRU actor, twin recurrent critics, automatic entropy tuning, target
  networks, episode-safe sequence replay, burn-in, padding masks, and complete
  checkpointing.
- A fixed policy observation/action manifest suitable for later hardware
  adapters. It contains only signals that can exist on the physical system.
- Rollout metrics for RMSE, maximum error, pressure variation, projection
  activity, out-of-plane motion, and fallback events.

The initial policy action maps to the mode's neutral pressure rather than the
arithmetic midpoint. In calibrated mode that neutral is `[4.5, 1.8, 4.5]` psi
for `[S2, S3, S4]`; in the fully actuated modes it is 4.5 psi on every channel.

## Recurrent SAC architecture

```mermaid
flowchart TB
  subgraph runtime["Runtime and evaluation - 100 Hz"]
    direction LR
    REF["Reference<br/>current + 50/100/200 ms preview"]
    OBS["Measured state<br/>bend, rate, out-of-plane, pressures, supply"]
    PREV["Previous applied<br/>pressure command"]
    ENC["Fixed policy encoder<br/>hardware-available signals only"]
    ACTOR["GRU SAC actor<br/>normalized action"]
    PID["Constrained PID<br/>benchmark only"]
    MAP["Neutral-centered mapping<br/>normalized action to psi"]
    PROJ["Deterministic projection<br/>pressure and slew limits"]
    SAFE["Independent safety supervisor<br/>latched neutral fallback"]
    LAYOUT{"Action layout"}
    THREE["3 actuators<br/>S2, S3, S4"]
    FOUR["4 segments<br/>S1-S4"]
    TWENTY["20 pouches<br/>4 x 5"]
    SIM["Soft-arm simulator<br/>pneumatics + mechanics"]

    REF --> ENC
    OBS --> ENC
    PREV --> ENC
    ENC --> ACTOR --> MAP --> PROJ --> SAFE --> LAYOUT
    REF --> PID
    OBS --> PID
    PID -. matched benchmark .-> PROJ
    LAYOUT --> THREE --> SIM
    LAYOUT --> FOUR --> SIM
    LAYOUT --> TWENTY --> SIM
    SIM --> OBS
    SAFE --> PREV
  end

  subgraph training["Offline recurrent SAC training only"]
    direction LR
    DR["Episode domain randomization<br/>payload, stiffness, lag, noise, supply"]
    TRANS["Transition<br/>encoded state, normalized requested action,<br/>reward, next state, boundary flags"]
    REPLAY["Episode-safe replay"]
    SEQ["Sequence sampler<br/>128 burn-in + 128 learning steps"]
    CRITICS["Twin GRU critics<br/>and target critics"]
    UPDATE["Actor + entropy update<br/>Polyak target update"]
    CKPT["Checkpoint<br/>weights, optimizers, replay, manifest"]

    DR -. rebuild simulator each episode .-> SIM
    OBS --> TRANS
    ACTOR -. store normalized requested action .-> TRANS
    TRANS --> REPLAY --> SEQ
    SEQ --> CRITICS --> UPDATE
    SEQ --> UPDATE
    UPDATE --> CKPT
    UPDATE -. new weights .-> ACTOR
    CKPT -. freeze for evaluation .-> ACTOR
  end
```

## Current verified results

The [7 October 2026 validation report](docs/simulation-validation-2026-10-07.md)
adds 58 matched simulation rollouts, independent recurrent numerical checks,
and two bounded 5,000-step training pilots. PID improves tracking, but the SAC
pilots remain close to neutral hold; learned tracking is not yet validated.
Boundary tests also identify pressure-envelope, fault-accounting and timestep
defects that need resolution before protection requirements can be declared
satisfied. That review's test suite had 85 passing tests and one expected failure
documenting a checkpoint configuration defect. The earlier baseline below is
retained for context, not as a complete safety or performance acceptance test.

The constrained PID baseline was run for 20 seconds at 100 Hz on the same
seeded 4-degree smooth multi-sine reference in every action mode:

| Action mode | Outputs | RMSE | Maximum error | Maximum out-of-plane | Mean pressure change | Projected steps | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|
| `calibrated_three` | 3 | 1.118 deg | 2.294 deg | 0.092 deg | 0.00151 psi/channel/update | 0.15% | 0 |
| `segments_four` | 4 | 1.119 deg | 2.273 deg | approximately 0 deg | 0.00109 psi/channel/update | 0.15% | 0 |
| `pouches_twenty` | 20 | 1.119 deg | 2.273 deg | approximately 0 deg | 0.00109 psi/channel/update | 0.15% | 0 |

All three runs completed their full 2,000 samples without a safety fallback.
The 4- and 20-output PID results are identical because this matched baseline
deliberately sends the same correction to all five pouches in a segment. The
20-pouch interface is therefore validated, but independent pouch authority has
not yet been exploited. A learned policy may use that extra authority, at the
cost of a much larger exploration problem. The small calibrated out-of-plane
motion comes from its asymmetric sealed-S1 plant rather than a safety event.

The recurrent SAC path has completed nominal and domain-randomized
train-save-load-evaluate smoke tests with finite losses. Those short runs prove
that data flow, recurrent replay, optimization, checkpoints, and deterministic
deployment are connected correctly; they are not evidence of a converged
tracking policy. A long training run followed by held-out evaluation is still
required before comparing SAC tracking performance against the table above.

## Setup

The project uses Python 3.11 or newer and `uv`.

```bash
uv sync --extra train --group dev
```

Check the real simulator wiring:

```bash
uv run course-project doctor
```

The result reports the action layout, neutral pressure, policy dimensions,
reference-preview horizons, and a one-step simulation check.

## Run the PID benchmark

```bash
uv run course-project pid \
  --mode calibrated_three \
  --reference multisine \
  --duration 20
```

To use all segments or every pouch, replace the mode with `segments_four` or
`pouches_twenty`. Results are printed as JSON so they can be archived or
compared by a script.

## Train PPO

PPO is available alongside SAC; choose it explicitly with `--algorithm ppo`.
Install the training dependencies with `uv sync --extra train --group dev`.
Training and evaluation now default to `--device auto`: CUDA is selected first,
then Apple Metal/MPS, then CPU. The selected device is printed at startup and
included in the result JSON. You can override it with `--device cpu`,
`--device mps`, or `--device cuda` (including `cuda:1` for a specific GPU).
An explicitly requested unavailable GPU is an error, not a silent CPU fallback.

```bash
uv run --extra train course-project train \
  --algorithm ppo \
  --steps 100000 \
  --duration 40 \
  --checkpoint runs/ppo.zip \
  --progress-dir runs/ppo-live-progress
```

In a second Terminal, view the same live dashboard:

```bash
uv run course-project dashboard runs/ppo-live-progress
```

Use a fresh progress directory for each run. PPO models use `.zip` checkpoints;
the existing SAC `.pt` checkpoints are unchanged and remain evaluable. The
evaluation command identifies the algorithm from the checkpoint automatically:

```bash
uv run --extra train course-project evaluate runs/ppo.zip \
  --seed 101 --reference multisine --duration 40 \
  --plot runs/ppo-evaluation.png --compare-pid
```

This uses the official Stable-Baselines3 PPO optimizer, not a new hand-written
PPO objective. It has a feedforward policy with past-only observation history,
not the GRU used by SAC. The defaults retain 16 observations spaced 10 control
ticks apart: 1.5 seconds of history at 100 Hz. History resets between episodes,
and the same history contract is saved and restored for evaluation. gSDE
exploration refreshes every 50 ticks; this gives temporally consistent noise,
not a literal fixed-command hold. Pressure mapping, physics rate, projection,
reward and safety limits are unchanged, so switching algorithms alone does not
guarantee a better controller. These choices follow the library's
[PPO guidance](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).

PPO defaults are 2,048 samples per rollout, minibatches of 64, ten optimization
epochs, discount 0.997, and GAE lambda 0.995 for delayed control. The shorter
final rollout is also optimized, so the command collects exactly `--steps`
samples. A 100,000-step run has 49 rollout-optimization rounds. Its reported
`updates` count is these rounds, not the individual gradient updates reported
by SAC. The final budget-limited episode is included in the progress summary.
`--rollout-steps`, `--batch-size`, `--ppo-epochs`, `--history-steps`,
`--history-stride`, and `--sde-sample-freq` expose the relevant settings.
SAC's random warm-up, replay and update-cadence options do not apply to PPO.
Checkpoints are saved at the end; the command does not resume an older model.

GPU use is automatic as requested, but an MLP PPO can run slower on a GPU than
on CPU; the simulator itself remains on CPU. If the library prints that warning,
it is a performance caveat, not a failure to use the selected GPU. Use
`--device cpu` when comparing timings. On 14 October 2026, a separate 513-step
Metal integration test completed three PPO optimization rounds, including a
one-sample final rollout, and successfully reloaded for evaluation. That is a
pipeline check, not evidence of converged tracking.

## Track a more complex waveform

Use `--reference complex` with PPO training, PID, or saved-policy evaluation.
The new target mixes two sinusoidal components, a smooth frequency sweep
(chirp), and changing amplitude. It stays within `--amplitude-deg`, with
continuous position, velocity and acceleration, including reference look-ahead
past the episode boundary. Existing reference types and checkpoints are unchanged.

For the default center frequency of 0.08 Hz, the fixed components are 0.04 and
0.12 Hz and the chirp sweeps from 0.06 to 0.16 Hz. This changes temporal
complexity, not necessarily RMS amplitude or difficulty for every controller.

```bash
uv run --extra train course-project train \
  --algorithm ppo --reference complex --device auto \
  --steps 100000 --duration 40 --amplitude-deg 4 \
  --checkpoint runs/ppo-complex.zip \
  --progress-dir runs/ppo-complex-progress
```

Watch it with `uv run course-project dashboard runs/ppo-complex-progress`.
Evaluate the completed checkpoint on different seeded phases:

```bash
uv run --extra train course-project evaluate runs/ppo-complex.zip \
  --reference complex --seed 101 --duration 40 \
  --plot runs/ppo-complex-evaluation.png --compare-pid
```

`--seed` makes phases reproducible; episodes in one nominal run repeat the same
waveform. `--duration` controls both the episode horizon and the chirp sweep
duration, so changing it changes the reference itself. For matched comparisons,
keep duration, amplitude, frequency and seed identical between controllers.

On 14 October 2026, a 40-second PID test with seed 101, a 4-degree bound and
center frequency 0.08 Hz completed all 4,000 samples with 0.756-degree RMSE,
2.141-degree maximum error, and zero reported faults. The
[tracking plot](/Users/g1/Developer/simulation/course-project/runs/complex-waveform-2026-10-14/pid-tracking.png)
shows partial tracking, not perfect following. A new reference option and short
PPO integration test do not establish that a trained PPO policy tracks it well.

## Train recurrent SAC

Start with a short integration run before committing to a long experiment:

```bash
uv run course-project train \
  --mode calibrated_three \
  --steps 5000 \
  --duration 10 \
  --random-steps 1000 \
  --update-after 1000 \
  --checkpoint runs/smoke.pt
```

A longer nominal run can then use the proposal-facing defaults:

```bash
uv run course-project train \
  --mode calibrated_three \
  --steps 200000 \
  --duration 20 \
  --checkpoint runs/calibrated_three.pt
```

Enable modest episode-level domain randomization with:

```bash
uv run course-project train \
  --mode calibrated_three \
  --domain-randomization \
  --steps 200000 \
  --checkpoint runs/calibrated_three_randomized.pt
```

Each episode rebuilds the simulator and samples payload, stiffness, pneumatic
response, sensor noise, and (for calibrated mode) sealed S1 charge. Sampling is
seeded and the resolved parameters are returned in reset metadata. Evaluation
always uses the saved nominal configuration so randomized training and held-out
testing remain separate.

The production recurrent defaults are a 128-step burn-in, 128-step learning
unroll, discount `0.997`, and one learner update every four simulator steps.
At 100 Hz, each sampled sequence covers 2.56 seconds, long enough to include the
calibrated plant's delay and pneumatic lag. Checkpoints include policy and
critic weights, optimizers, entropy temperature, counters, policy manifest,
experiment settings, and (unless `--no-save-replay` is used) replay data.

Training stores the actor's normalized, unprojected action in replay. The
environment converts it to psi, projects it, applies the independent safety
check, and then advances the simulator. This distinction is important for a
correct policy gradient and for later deployment.

## Evaluate a frozen policy

```bash
uv run course-project evaluate runs/calibrated_three.pt
```

Evaluation is deterministic and restores the simulator configuration saved in
the checkpoint. A held-out reference can be selected without retraining:

```bash
uv run course-project evaluate runs/calibrated_three.pt \
  --reference sine \
  --frequency-hz 0.12 \
  --amplitude-deg 5
```

Changing the action layout during evaluation is rejected because it would
violate the checkpoint's policy contract.

## Apple Metal (MPS)

On a Mac with a Metal-capable GPU and an MPS-enabled PyTorch installation, pass
`--device mps` to training or evaluation. This runs the actor, critics and neural
network updates through [PyTorch's MPS backend](https://docs.pytorch.org/docs/2.14/notes/mps.html).
MuJoCo physics, replay storage, pressure projection and safety checks remain on
the CPU. The command's JSON output reports the selected neural-network device.

For a bounded integration run that exercises both learning and actor commands:

```bash
uv run --extra train course-project train \
  --device mps \
  --mode calibrated_three \
  --steps 5000 \
  --duration 10 \
  --random-steps 1000 \
  --update-after 1000 \
  --batch-size 8 \
  --update-every 64 \
  --checkpoint runs/metal.pt

uv run --extra train course-project evaluate runs/metal.pt \
  --device mps --reference sine --duration 20
```

The same device option works with the four-segment and twenty-pouch layouts.
Device selection does not improve policy accuracy by itself, and a short run
does not establish a converged controller. Existing CPU checkpoints can be
evaluated on MPS, and MPS checkpoints can be evaluated on CPU. New checkpoints
include MPS random-generator state for same-backend training continuation when
the backend is available; bitwise CPU/MPS equivalence is not promised.

Check availability with:

```bash
uv run --extra train python -c "import torch; print(torch.backends.mps.is_available())"
```

A restricted sandbox can hide the GPU. If the check is false inside an agent
session but true in Terminal, run Metal commands in Terminal or grant the agent
access to the GPU. Automatic selection chooses the available GPU, while
`--device cpu` remains an explicit override. The current stepwise recurrent
implementation uses many small GPU operations and can be slower on Metal.
Compare the actual workload locally instead of assuming GPU acceleration:

```bash
uv run --extra train python scripts/benchmark_devices.py \
  --output runs/device-benchmark.json
```

The benchmark checks finite actions/losses and times actor inference and
production-size learner updates with GPU synchronization. It does not measure
simulator physics, full-loop deadlines or tracking convergence.

On 8 October 2026, an actual Metal simulation smoke run completed 320 steps
and two learner updates, then reloaded and evaluated successfully on both MPS
and CPU. The GPU-enabled test suite passed 94 tests, with one previously known
checkpoint-configuration expected failure and six passing subtests. Metal
checkpoint tests also confirm GPU random-state restoration and a finite update
after reloading.

An [isolated local benchmark](/Users/g1/Developer/simulation/course-project/runs/metal-validation-2026-10-08/benchmark-isolated.json)
using one CPU thread, batch size 32, hidden size 128 and 128+128 recurrent steps
measured median learner updates of 0.338 s on CPU versus 0.785 s on MPS. Median
single-action inference, including returning the action to CPU, was 0.051 ms
versus 0.574 ms. These are three measured updates and 100 inference calls per
device, not a general hardware ranking. They explain why Metal is available
explicitly but is not the default for this implementation.

## Plots and videos

To see the recorded episode rewards from an existing checkpoint:

```bash
uv run --extra train course-project plot-training runs/metal.pt \
  --output-dir runs/visuals/metal-5000
```

This writes `training-progress.png` and `training-summary.json`. Older
checkpoints contain episode returns and lengths, but not per-update loss or
entropy history. Missing history is not reconstructed from the final losses.

Generate a tracking plot and an actual simulator video from the saved policy:

```bash
uv run --extra train course-project evaluate runs/metal.pt \
  --device mps --seed 101 --reference sine --frequency-hz 0.1 --duration 20 \
  --plot runs/visuals/metal-5000/tracking.png --compare-pid \
  --video runs/visuals/metal-5000/arm.mp4

uv run course-project pid \
  --seed 101 --reference sine --frequency-hz 0.1 --duration 20 \
  --video runs/visuals/metal-5000/pid-arm.mp4
```

The plot shows target and actual bend, tracking error, applied pressures and
out-of-plane motion. `--compare-pid` runs PID separately with the same seeded
configuration and reference. Each video shows the real simulated arm with time,
target, measured bend and error overlaid. It is a **frozen-policy evaluation**,
not a recording of how the policy changed during training. Videos default to
10 frames per simulated second; `--video-fps` changes that rate. On macOS,
rendering needs graphics access, so use Terminal if a restricted agent sandbox
cannot render. Plots alone do not initialize the graphics renderer.

For progress curves during the next training run, enable a fresh progress
directory. For example, a 100,000-step Metal run is:

```bash
uv run --extra train course-project train \
  --device mps --steps 100000 --duration 40 \
  --random-steps 5000 --update-after 4000 \
  --batch-size 32 --update-every 16 \
  --checkpoint runs/metal-long.pt \
  --progress-dir runs/metal-long-progress
```

Open `runs/metal-long-progress/training-progress.png` to see reward per control
step, episode length, learner losses and entropy temperature. The image refreshes
after every completed episode and once at the end. Update and episode records
are flushed to `events.jsonl` as they happen; a final shortened episode is
included in the summary. Reopen the image if the viewer caches it. Use a new
progress directory for each run: nonempty logs are never silently overwritten.

The current 5,000-step checkpoint's 20-second held-out sine evaluation has
2.852-degree SAC RMSE versus 1.900 degrees for the matched PID. The SAC motion
remains close to neutral, so these visuals do not yet demonstrate learned
tracking. Training reward alone is not a substitute for held-out tracking RMSE.

Logging cannot be attached to a training process that is already running.
Let that run finish, then use `plot-training` and `evaluate` on its checkpoint.
The training command still saves its checkpoint only at the end and does not
resume a previous checkpoint.

## Simple live dashboard

The browser dashboard has two charts: target versus actual angle for the latest
30 simulated seconds of the current episode, and completed-episode reward per
control step. It also shows the current episode's tracking RMSE, computed from
every control step rather than only the plotted points. These are exploratory
training measurements, not held-out policy evaluation results.

In one Terminal, start the viewer:

```bash
uv run course-project dashboard runs/metal-live-progress
```

It opens `http://127.0.0.1:8765` and waits for training data. In another Terminal,
start your next training run with that same progress directory:

```bash
uv run --extra train course-project train \
  --device mps --steps 100000 --duration 40 \
  --random-steps 5000 --update-after 4000 \
  --batch-size 32 --update-every 16 \
  --checkpoint runs/metal-live.pt \
  --progress-dir runs/metal-live-progress
```

The page refreshes once per second without manual reloading. It keeps displaying
the final data after training finishes; stop the viewer with Ctrl-C. The viewer
is read-only, uses no external services or extra dependencies, and listens only
on your Mac. Project or screen-share the browser to show other people.

Use a fresh progress directory for each training run. If port 8765 is already
used, add `--port 8766`; use `--no-open` to start without opening a browser. An
already-running training process cannot acquire the new angle logging. The
dashboard does not add video rendering, online evaluation or extra learning
updates, and it does not change the controller's commands.

## Project structure

```text
src/course_project/
  geometry.py          signed bend-angle estimators
  references.py        task reference signals and preview
  projection.py        deterministic command constraints
  safety.py            independent latched fallback logic
  encoding.py          fixed policy observation/action contract
  env.py               sampled-data tracking environment and reward
  evaluation.py        rollouts and proposal-facing metrics
  progress.py          episode/update logs and training-progress plots
  dashboard.py         read-only local live training viewer
  dashboard.html       two-chart browser page (no external assets)
  visualization.py     tracking plots and streamed simulator videos
  experiment.py        nominal proposal-aligned experiment wiring
  randomization.py     opt-in episode-level domain randomization
  controllers/pid.py   constrained PID benchmark
  plants/soft_arm.py   common simulator adapter and action layouts
  rl/networks.py       recurrent actor and twin critics
  rl/replay.py         episode-safe sequence replay
  rl/sac.py            recurrent SAC learner and checkpoints
  rl/ppo.py            standard PPO adapter, observation history and checkpoints
  rl/devices.py        automatic CUDA/Metal/CPU device selection
  rl/train.py          environment-agnostic training loop
  cli.py               doctor, PID, train, evaluate, and plot-training commands
tests/                  deterministic unit and integration tests
example.py             original coursework tutorial/reference notebook
```

## Verification

```bash
uv run pytest -q
uv run ruff check src tests
```

The automated suite covers geometry conventions, reference timing, every action
layout, pressure projection, safety latching, PID anti-windup, observation
encoding, recurrent networks, sequence replay, SAC updates/checkpoints, training
adapters, metrics, and experiment wiring. The CLI has also been smoke-tested
against the real `soft-robotic-arm` simulator through train-save-load-evaluate.

## Current assumptions

The 0-9 psi action range, 6 psi/s fill limit, 8 psi/s vent limit, 20-degree bend
envelope, 12-degree out-of-plane envelope, and reward weights are provisional
simulation settings. They are not hardware safety limits. Before physical tests,
they must be replaced by commissioned limits and validated pressure/sensing,
deadline, emergency-stop, and fallback behavior. The trained actor should then
be frozen together with its normalization manifest and control rate, as stated
in the proposal.
