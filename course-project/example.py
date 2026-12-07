# %% [markdown]
# # Soft Robotic Arm — Pouch Control and Reference Tracking
# 
# This notebook teaches you how to:
# 
# 1. command all twenty pouches independently;
# 2. read the five pouch pressures in every segment;
# 3. observe the arm tip position and velocity;
# 4. use a PD controller to track a smooth random tip trajectory; and
# 5. render the controller's motion as a simulation video.
# 
# The final example is a starting point: tune the gains and pouch distribution,
# then improve or replace the controller.
# 

# %% [markdown]
# ## 1 — Install the arm library
# 
# Run this once in a new Google Colab runtime. It installs `soft-robotic-arm`, a
# ready-to-use MuJoCo simulation of the four-segment pneumatic arm. The package
# includes the configured robot model and its calibration data, so you do not
# need to download the repository, open the model files, or build the robot
# yourself. MuJoCo, NumPy, Matplotlib, and the video tools are installed with it.
# 
# After installation, you use the package through a small public interface:
# 
# ```python
# from soft_robotic_arm import make_sim
# 
# sim = make_sim(control_hz=100, seed=0)
# obs = sim.reset()
# obs = sim.step(command)
# ```
# 
# - `make_sim(...)` creates a correctly configured arm simulation.
# - `reset()` returns the arm to its initial state and gives you its first sensor reading.
# - `step(command)` applies one pressure command and advances the simulation by one
#   control interval.
# - `command` may contain four segment pressures with shape `(4,)`, or twenty
#   individual pouch pressures with shape `(4, 5)`.
# - The returned `obs` dictionary contains the tip position and velocity, simulation
#   time, and measured segment and pouch pressures.
# 
# The install command downloads the published package and all required dependencies
# directly from PyPI. If an older version was already loaded in Colab, the setup
# cell reloads the installed package before creating the simulator.
# 

# %%
# %pip install soft-robotic-arm


# %% [markdown]
# ## 2 — Segment and pouch indexing
# 
# A pouch command has shape `(4, 5)`. Rows select S1–S4 and columns select
# P1–P5. For example, `command[1, 2]` addresses P3 in S2.
# 
# <img src="https://raw.githubusercontent.com/Jeevan-HM/Soft-Robotic-Arm/simulation/mujoco/coursework/assets/soft_arm_hardware_and_layout.png" alt="Soft robotic arm hardware beside its segment and pouch indexing diagram" width="100%"/>
# 
# *Physical arm and indexing diagram. P1 is the bottom pouch and P5 is the top pouch in each segment.*
# 
# | Row | Segment | Tip tendency |
# |---:|---|---|
# | `0` | S1 | +x |
# | `1` | S2 | +y |
# | `2` | S3 | −x |
# | `3` | S4 | −y |
# 

# %%
import os
import sys
from importlib.metadata import version

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import soft_robotic_arm
from soft_robotic_arm import make_sim

installed_version = version("soft-robotic-arm")
CONTROL_HZ = 100.0
MAX_PRESSURE_PSI = 9.0

sim = make_sim(control_hz=CONTROL_HZ, seed=0)
obs = sim.reset()

print(f"soft-robotic-arm version: {installed_version}")
print("Simulator ready")
print("Command rows: S1, S2, S3, S4; columns: P1, P2, P3, P4, P5")
print("Tip position [m]:", np.round(obs["tip_pos"], 4))
print("Pouch-pressure array shape:", obs["pouch_pressures"].shape)


# %% [markdown]
# ### What the simulator setup code does
# 
# - Selects EGL so MuJoCo can render without a physical display in Colab.
# - Clears any older `soft_robotic_arm` import left in the current runtime.
# - Imports NumPy, Matplotlib, ImageIO, and the `make_sim` simulator factory.
# - Reports the installed package version.
# - Creates the arm at a 100 Hz control rate; `seed=0` makes sensor noise repeatable.
# - Calls `sim.reset()` to place the arm in its initial state and return the first
#   sensor observation in `obs`.
# 
# ## 3 — Command every pouch and read its pressure
# 
# Use a `(4, 5)` array to command the twenty pouches independently:
# 
# ```python
# command[segment_index, pouch_index] = pressure_psi
# obs = sim.step(command)
# ```
# 
# Rows are S1–S4; columns are P1–P5. `sim.step()` also accepts a `(4,)` segment
# vector and broadcasts each segment value to its five pouches. Keep every
# command between 0 and 9 psi.
# 
# | Observation | Shape | Meaning |
# |---|---:|---|
# | `obs["tip_pos"]` | `(3,)` | tip `[x, y, z]` position in metres |
# | `obs["tip_vel"]` | `(3,)` | tip velocity in m/s |
# | `obs["pouch_pressures"]` | `(4, 5)` | measured pressure of every pouch |
# | `obs["segment_pressures"]` | `(4,)` | mean measured pressure of each segment |
# | `obs["time"]` | scalar | simulation time in seconds |
# 

# %%
# Commands are absolute pressures in psi. Rows select S1--S4 and
# columns select P1--P5, so the complete command has shape (4, 5).
command = np.full((4, 5), 2.0)  # Hold every pouch at a 2 psi baseline.
command[1, 2] = 6.0             # Raise only S2, P3 to 6 psi.

# One call to step() advances one control interval (1 / CONTROL_HZ seconds).
# Repeating it CONTROL_HZ times therefore applies this command for one second.
for _ in range(int(CONTROL_HZ)):
    obs = sim.step(command)

# The commanded and measured values differ because the plant includes pneumatic
# lag, deformation-dependent sensing, and sensor noise.
print("Commanded pouch pressures [psi]:\n", command)
print("Measured pouch pressures [psi]:\n", np.round(obs["pouch_pressures"], 3))
print("Measured segment means [psi]:", np.round(obs["segment_pressures"], 3))
print("Tip position [m]:", np.round(obs["tip_pos"], 4))


# %% [markdown]
# ### Try any pouch
# 
# Choose `TEST_SEGMENT` from 0–3 and `TEST_POUCH` from 0–4. The cell holds every
# other pouch at 2 psi, raises only the selected pouch, and plots its response.
# 

# %%
# Change these two indices to investigate any of the twenty pouches.
TEST_SEGMENT = 0  # 0=S1, 1=S2, 2=S3, 3=S4
TEST_POUCH = 0    # 0=P1, 1=P2, 2=P3, 3=P4, 4=P5

# Use a fresh simulator so this experiment does not inherit the previous state.
sim = make_sim(control_hz=CONTROL_HZ, seed=1)
obs = sim.reset()
baseline = np.full((4, 5), 2.0)

# Let the pneumatic and mechanical states settle before measuring displacement.
for _ in range(int(3.0 * CONTROL_HZ)):
    obs = sim.step(baseline)
home = obs["tip_pos"].copy()  # Reference position after settling [m].

# Perturb one pouch while leaving the other nineteen at the baseline pressure.
command = baseline.copy()
command[TEST_SEGMENT, TEST_POUCH] = 6.0

# Record four seconds of tip motion and all twenty measured pressures.
times, tips, measured = [], [], []
for _ in range(int(4.0 * CONTROL_HZ)):
    obs = sim.step(command)
    times.append(obs["time"])
    tips.append(obs["tip_pos"].copy())
    measured.append(obs["pouch_pressures"].copy())

# Convert lists to arrays for vectorized analysis and plotting.
times = np.asarray(times) - times[0]  # Start this plot at t = 0 s.
tips = np.asarray(tips)               # Shape: (samples, xyz).
measured = np.asarray(measured)       # Shape: (samples, segment, pouch).

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
# Plot planar displacement relative to the settled position; convert m to mm.
axes[0].plot(times, (tips[:, 0] - home[0]) * 1000, label="Δx")
axes[0].plot(times, (tips[:, 1] - home[1]) * 1000, label="Δy")
axes[0].set(xlabel="Time [s]", ylabel="Tip change [mm]", title="Tip response")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Show all five pressure sensors in the selected segment.
for pouch in range(5):
    axes[1].plot(times, measured[:, TEST_SEGMENT, pouch], label=f"P{pouch + 1}")
axes[1].set(xlabel="Time [s]", ylabel="Measured pressure [psi]", title=f"S{TEST_SEGMENT + 1} pouch pressures")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 4 — Cartesian PD control with pressure allocation
# 
# This example is a closed-loop task-space controller. At each 100 Hz update it
# uses the measured planar tip position and velocity, then follows this architecture:
# 
# `smooth random reference → Cartesian PD → opposing segment pressures → pouch allocation and saturation → arm physics → tip feedback`
# 
# The reference is a reproducible sum of low-frequency sinusoids with random
# amplitudes and phases:
# 
# $\mathbf r_d(t)=\mathbf c+\sum_i \mathbf a_i\sin(2\pi f_i t+\boldsymbol\phi_i)$
# 
# $\mathbf v_d(t)=\sum_i 2\pi f_i\mathbf a_i\cos(2\pi f_i t+\boldsymbol\phi_i)$.
# 
# Using several frequencies produces an irregular path instead of a circle.
# Keeping those frequencies low makes the reference smooth and physically
# trackable. A fixed random seed gives every student the same test trajectory.
# 
# The feedback law produces a planar **pressure correction**:
# 
# $\Delta\mathbf p_{xy}=K_p(\mathbf r_d-\mathbf r)+K_d(\mathbf v_d-\mathbf v)$.
# 
# Thus $K_p$ has units psi/m and $K_d$ has units psi·s/m. The controller applies
# $+\Delta p_x$ to S1 and $-\Delta p_x$ to the opposing S3; similarly, it applies
# $+\Delta p_y$ to S2 and $-\Delta p_y$ to S4. These are only pressure commands.
# They do not prescribe the arm's position or bending: MuJoCo determines the
# resulting motion from pressure-generated forces, stiffness, damping, gravity,
# inertia, and pneumatic lag. A symmetric 4.5 psi bias provides room for both
# signs without creating a lateral preference.
# 
# Finally, `pouch_profile` statically allocates each segment correction across its
# five pouches:
# 
# $p_{s,k}=\operatorname{clip}(p_0+w_k\Delta p_s,0,p_{max})$.
# 
# All twenty pressures are therefore addressed explicitly, although the feedback
# law has two controlled degrees of freedom, x and y—not twenty independent loops.
# `K_p` sets correction strength, while `K_d` adds damping and reduces phase lag.
# Saturation, pneumatic lag, and nonlinear arm mechanics limit performance, so this
# is a defensible baseline controller rather than an inverse-dynamics controller.
# On hardware, the pressure regulators would normally provide a faster inner loop.
# 

# %%
class RandomTrajectoryPDController:
    """Cartesian tip-space PD controller with static pouch allocation.

    Students can tune the constructor parameters, change reference(), or replace
    compute(). Keep the compute(t, obs) interface and return a finite (4, 5)
    array of absolute pouch pressures in psi.
    """

    def __init__(self, span_m=0.015, trajectory_seed=7, kp=500.0, kd=20.0):
        # Build one deterministic, smooth random reference. The three low
        # frequencies exercise different response speeds without commanding
        # discontinuous or physically unrealistic tip motion.
        rng = np.random.default_rng(trajectory_seed)
        self.frequencies_hz = np.array([0.05, 0.09, 0.14])
        raw_amplitudes = rng.normal(size=(2, len(self.frequencies_hz)))
        self.amplitudes = (
            span_m
            * raw_amplitudes
            / np.sum(np.abs(raw_amplitudes), axis=1, keepdims=True)
        )
        self.phases = rng.uniform(0.0, 2.0 * np.pi, size=self.amplitudes.shape)

        # Cartesian feedback gains. Tune these first when studying performance.
        self.kp = kp  # Position gain [psi/m].
        self.kd = kd  # Velocity gain [psi·s/m].

        # A mid-range bias lets the controller increase one segment's pressure
        # while decreasing the opposing segment without requesting negative psi.
        self.baseline_psi = 4.5
        self.center_xy = None  # Set from the measured reset position on first use.

        # Distribute each segment correction across its five pouch commands.
        # The mean is one, so this profile preserves the mean segment correction.
        self.pouch_profile = np.array([0.70, 0.85, 1.00, 1.15, 1.30])

    def reference(self, t):
        """Return desired planar tip position [m] and velocity [m/s]."""
        angular_frequencies = 2.0 * np.pi * self.frequencies_hz
        angles = angular_frequencies[None, :] * t + self.phases

        # Sum the three components independently for x and y. The analytical
        # derivative supplies a smooth desired velocity to the D term.
        offset = np.sum(self.amplitudes * np.sin(angles), axis=1)
        velocity = np.sum(
            self.amplitudes * angular_frequencies[None, :] * np.cos(angles),
            axis=1,
        )
        position = self.center_xy + offset
        return position, velocity

    def compute(self, t: float, obs: dict) -> np.ndarray:
        """Compute one (segment, pouch) pressure command from tip feedback."""
        # Centre the random reference on the measured initial x-y tip position.
        if self.center_xy is None:
            self.center_xy = obs["tip_pos"][:2].copy()

        # Outer-loop task-space PD feedback. Only x and y are controlled here.
        target_pos, target_vel = self.reference(t)
        position_error = target_pos - obs["tip_pos"][:2]
        velocity_error = target_vel - obs["tip_vel"][:2]
        xy_pressure_correction = self.kp * position_error + self.kd * velocity_error

        # Form opposing pressure changes explicitly. S1/S3 are the x pair and
        # S2/S4 are the y pair. This selects pressures; the simulated mechanics
        # determine the bending and resulting tip motion.
        x_pressure_delta, y_pressure_delta = xy_pressure_correction
        segment_pressure_delta = np.array([
            x_pressure_delta,   # Increase S1 for a positive x correction.
            y_pressure_delta,   # Increase S2 for a positive y correction.
            -x_pressure_delta,  # Decrease the opposing S3 pressure.
            -y_pressure_delta,  # Decrease the opposing S4 pressure.
        ])

        # Apply a different share of each segment correction to all five pouches.
        command = (
            self.baseline_psi
            + segment_pressure_delta[:, None] * self.pouch_profile[None, :]
        )

        # Pressure saturation represents the allowed actuator command range.
        return np.clip(command, 0.0, MAX_PRESSURE_PSI)


# %% [markdown]
# ## 5 — Track and plot the random trajectory
# 
# The loop advances the simulator, records the desired and measured paths at the
# same timestamps, and reports planar tracking RMSE. The controller must return a
# finite `(4, 5)` pouch-pressure matrix on every call. The reference is generated
# once from a fixed seed, so controller results remain directly comparable. The
# reported RMSE includes the initial acquisition transient and later tracking.
# 

# %%
# Create a fresh plant and controller for a reproducible closed-loop run.
sim = make_sim(control_hz=CONTROL_HZ, seed=2)
controller = RandomTrajectoryPDController()
obs = sim.reset()

RUN_TIME_S = 20.0
times, references, tips, commands = [], [], [], []

# Standard sampled-data loop: measure -> control -> actuate -> repeat.
for _ in range(int(RUN_TIME_S * CONTROL_HZ)):
    # The controller uses only the current time, current observation, and its
    # internal state. It must not call sim.step() itself.
    command = np.asarray(controller.compute(obs["time"], obs), dtype=float)

    # Fail early if a student controller violates the required output contract.
    if command.shape != (4, 5) or not np.all(np.isfinite(command)):
        raise ValueError("Controller must return a finite (4, 5) pouch-pressure matrix")

    # Apply the command for one 100 Hz control interval.
    obs = sim.step(command)
    # Evaluate the reference at the new observation time for a fair comparison.
    target_pos, _ = controller.reference(obs["time"])

    # copy() prevents later simulator updates from changing stored samples.
    times.append(obs["time"])
    references.append(target_pos.copy())
    tips.append(obs["tip_pos"][:2].copy())
    commands.append(command.copy())

# Stack logged samples into arrays for metrics and plotting.
times = np.asarray(times)                    # (samples,)
references = np.asarray(references)          # (samples, xy)
tips = np.asarray(tips)                      # (samples, xy)
commands = np.asarray(commands)              # (samples, segment, pouch)

# Euclidean planar error at each sample and one scalar summary in millimetres.
errors = np.linalg.norm(references - tips, axis=1)
rmse_mm = 1000.0 * np.sqrt(np.mean(errors**2))
print(f"Planar tracking RMSE: {rmse_mm:.2f} mm")
print("Command history shape:", commands.shape, "= time × segment × pouch")

# Six panels keep the trajectory, error, and all four segment commands visible.
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.ravel()
# Desired and measured paths in the x-y task space.
axes[0].plot(references[:, 0] * 1000, references[:, 1] * 1000, "--", label="reference")
axes[0].plot(tips[:, 0] * 1000, tips[:, 1] * 1000, label="tip")
axes[0].set(xlabel="x [mm]", ylabel="y [mm]", title="Random-trajectory tracking")
axes[0].set_aspect("equal")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Instantaneous tracking-error magnitude.
axes[1].plot(times, errors * 1000)
axes[1].set(xlabel="Time [s]", ylabel="Planar error [mm]", title="Tracking error")
axes[1].grid(True, alpha=0.3)

# Plot all five independent pouch commands for every segment.
for segment in range(4):
    ax = axes[segment + 2]
    for pouch in range(5):
        ax.plot(times, commands[:, segment, pouch], label=f"P{pouch + 1}")
    ax.set(
        xlabel="Time [s]",
        ylabel="Command [psi]",
        title=f"S{segment + 1} pouch commands",
    )
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# %% [markdown]
# ### Student tasks
# 
# - Tune `kp` and `kd` and explain their effect on tracking.
# - Change `trajectory_seed`, `span_m`, or the frequencies and compare the RMSE.
# - Change `pouch_profile` to investigate how P1–P5 affect the motion.
# - Keep every command between 0 and 9 psi.
# - Explain how the `(4, 5)` command maps to the twenty pouches.
# 

# %% [markdown]
# ## 6 — Render the controller simulation video
# 
# This section runs the same controller in a fresh simulator solely to render
# its motion. It does not calculate metrics or create plots. Change the gains,
# reference, or pouch allocation in `RandomTrajectoryPDController`, then rerun this cell
# to generate a new `soft_arm_pd_tracking.mp4`.
# 

# %%
VIDEO_RUN_TIME_S = 20.0
VIDEO_FPS = 10
VIDEO_PATH = "soft_arm_pd_tracking.mp4"
VIDEO_STRIDE = max(1, int(round(CONTROL_HZ / VIDEO_FPS)))

# Use a fresh simulation so video rendering is independent of the plotting run.
video_sim = make_sim(control_hz=CONTROL_HZ, seed=2)
video_controller = RandomTrajectoryPDController()
video_obs = video_sim.reset()

video_writer = imageio.get_writer(
    VIDEO_PATH, fps=VIDEO_FPS, codec="libx264", quality=7
)
print(f"Running {VIDEO_RUN_TIME_S:.0f} s simulation and recording {VIDEO_PATH} ...")

for step_index in range(int(VIDEO_RUN_TIME_S * CONTROL_HZ)):
    # The controller still receives feedback on every 100 Hz control step.
    video_command = np.asarray(
        video_controller.compute(video_obs["time"], video_obs), dtype=float
    )
    if video_command.shape != (4, 5) or not np.all(np.isfinite(video_command)):
        video_writer.close()
        video_sim.close()
        raise ValueError("Controller must return a finite (4, 5) pressure matrix")

    video_obs = video_sim.step(video_command)

    # Render at 10 FPS while the controller itself continues to run at 100 Hz.
    if step_index % VIDEO_STRIDE == 0:
        frame = video_sim.render_frame(width=640, height=480)
        video_writer.append_data(frame)

video_writer.close()
print(f"Video saved to {VIDEO_PATH}")
video_sim.close()  # Release MuJoCo's off-screen renderer.



