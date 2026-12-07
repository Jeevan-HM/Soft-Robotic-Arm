# RAS556 RL Controller — Speaker Notes

**Presentation length:** approximately 10 minutes  
**Topic:** CEM-trained Cartesian preview control for a four-chamber soft robotic arm  
**Presenter:** Jeevan Hebbal Manjunath

## Delivery approach

The main story is simple: the controller receives a desired three-dimensional tip path, measures where the tip actually is, and produces four pressure commands. A compact nine-parameter feedback policy defines that calculation. The Cross-Entropy Method (CEM) tunes those nine parameters offline by running complete MuJoCo episodes. After training, CEM is removed and the frozen policy runs at 100 Hz.

Emphasize three ideas throughout the presentation:

1. The controller performs a real closed-loop control task. It applies only pressure commands and never writes the robot position directly.
2. CEM tunes a structured policy rather than learning a large neural network from scratch.
3. The final policy is evaluated on references and randomized plants that were excluded from training and policy selection.

---

## Slide 1 — Tip Tracking for a Soft Robotic Arm

**Target time:** 25–30 seconds

### Speaker notes

My project investigates three-dimensional tip-position tracking for a pneumatically actuated soft robotic arm. Unlike a rigid robot, this arm is compliant, its chamber motions are coupled, and its pneumatic response has significant lag. That makes accurate Cartesian tracking difficult, especially when the desired path changes continuously.

The controller in this presentation is a structured feedback policy trained using the Cross-Entropy Method, or CEM. I will explain the control architecture, the nine learned parameters, how CEM trains them, and how the final controller compares with a tuned Cartesian PID controller on unseen reference trajectories.

### Transition

To understand why this controller is needed, I will first define the plant, the reference, and the tracking objective.

---

## Slide 2 — Problem Statement

**Target time:** 50–55 seconds

### Speaker notes

The plant is a four-chamber soft robotic arm simulated in MuJoCo. Each chamber receives an independent absolute-pressure command. Pressure differences bend the arm, while coordinated pressure changes also influence axial motion and stiffness. The dynamics include structural compliance, chamber coupling, pneumatic lag, command saturation, and limited filling and venting rates.

The desired Cartesian tip position is

\[
r(t)=
\begin{bmatrix}
x_{\mathrm{ref}}(t) & y_{\mathrm{ref}}(t) & z_{\mathrm{ref}}(t)
\end{bmatrix}^{T}.
\]

The measured tip position is

\[
p(t)=
\begin{bmatrix}
x(t) & y(t) & z(t)
\end{bmatrix}^{T},
\]

and the tracking error is

\[
e(t)=r(t)-p(t).
\]

The objective is to minimize the three-dimensional root-mean-square tracking error, or RMSE, while completing the full trajectory without pressure-limit violations, slew-rate violations, or safety faults.

An important point is that the controller never sets the tip position directly. It only sends four pressure requests. MuJoCo advances the mechanical and pneumatic dynamics, and the measured tip position closes the loop.

### Optional definition

The three-dimensional RMSE is

\[
\operatorname{RMSE}=
\sqrt{\frac{1}{N}\sum_{t=1}^{N}\lVert r_t-p_t\rVert_2^2}.
\]

Lower RMSE is better, and zero would represent perfect tracking.

### Transition

The next design decision was how to train the controller policy.

---

## Slide 3 — Literature Review

**Target time:** 45–55 seconds

### Speaker notes

Prior work suggests three relevant approaches to soft-arm control. Thuruthel and colleagues used a recurrent forward dynamics model, trajectory optimization and supervised policy learning for predictive closed-loop control. Their experiments showed that learned dynamics can support varying control frequencies and unmodeled loads.

Robust nonlinear control provides a second direction. Khan and Li used a PID sliding surface to suppress vibration in a multi-chamber pneumatic soft robot. Kazemipour and colleagues developed adaptive sliding-mode control for task-space tracking under model uncertainty and changing payloads. These approaches provide strong robustness, but they require a dynamic model or identified structure and must address chattering.

Learning-based simulation provides the third direction. Naughton and colleagues coupled the Elastica simulator with TRPO, PPO, DDPG, TD3 and SAC. Their results demonstrate that neural policies can control compliant arms, but the reported training used millions of policy evaluations and produces less interpretable control laws.

This project explores a smaller design point between model-based and deep-learning approaches. It keeps an interpretable preview-feedback structure and a measured Jacobian pressure allocator, then uses CEM to tune only nine gains. The question is whether this compact policy can generalize across unseen paths and randomized plant dynamics.

### References

- Thuruthel et al., *IEEE Transactions on Robotics*, 2019. DOI: 10.1109/TRO.2018.2878318.
- Khan and Li, *IEEE Access*, 2020. DOI: 10.1109/ACCESS.2020.2992997.
- Kazemipour et al., *ICRA*, 2022. DOI: 10.1109/ICRA46639.2022.9811715.
- Naughton et al., *IEEE Robotics and Automation Letters*, 2021. DOI: 10.1109/LRA.2021.3063698.

### Transition

These studies show the tradeoff between interpretable model-based robustness and expressive learning. For the current nine-parameter policy, CEM provides the most direct training method.

---

## Slide 4 — Controller Choice: CEM Instead of SAC

**Target time:** 55–60 seconds

### Speaker notes

For this stage, I chose CEM because the controller structure was already known and contained only nine unknown parameters. CEM is a derivative-free optimizer that can be used for direct policy search. It samples candidate parameter vectors, runs the resulting controllers through complete episodes, scores their trajectory performance, and shifts its sampling distribution toward the successful candidates.

This is different from Soft Actor-Critic, or SAC. SAC normally trains a stochastic actor and one or more critic networks using a replay buffer and gradient updates. That additional machinery is valuable when the policy must learn a high-dimensional nonlinear mapping. Here, the problem is smaller: I already have a meaningful feedback architecture and only need to tune nine interpretable values.

The most precise description is **CEM-based direct policy search**. It fits the broad reinforcement-learning framework because policies interact with an environment and improve from episode return, although it is not an actor-critic algorithm.

SAC can still be added later. One useful extension would be residual SAC, where the current policy provides the baseline pressure command and SAC learns a small bounded correction.

### Key distinction

CEM is the offline training method. The controller running at 100 Hz is the frozen mathematical policy found by CEM.

### Transition

This diagram shows how offline learning and online feedback fit into one system.

---

## Slide 5 — Feedback Control Architecture

**Target time:** 60–65 seconds

### Speaker notes

Reading the solid online path from left to right, the reference supplies the current desired tip position and a preview of future reference motion. The controller also receives the measured tip position and velocity. The nine-parameter policy combines reference feedforward, position-error feedback, integral correction, and velocity damping to produce a desired three-dimensional Cartesian action.

The arm has four pressure inputs but only three Cartesian output directions. A measured pressure-to-tip Jacobian therefore maps chamber-pressure changes to Cartesian displacement:

\[
J\in\mathbb{R}^{3\times4}.
\]

Its pseudoinverse,

\[
J^{+}\in\mathbb{R}^{4\times3},
\]

allocates the requested three-dimensional action across the four chambers.

A neutral pressure of 4.5 psi is added to every chamber. The requested pressures then pass through a safety projection. The clamp keeps each pressure inside its allowable range, and the slew limiter restricts how quickly pressure can change between consecutive 10-millisecond control steps.

MuJoCo receives only the resulting applied pressures. It advances the arm dynamics, and the new tip position and velocity return to the controller for the next step.

The dashed CEM path is used only during training. It changes the nine policy parameters between episodes. It is absent from the online control loop after the final checkpoint is frozen.

### Transition

The next slide opens the policy block and shows what the controller calculates every 10 milliseconds.

---

## Slide 6 — Policy Design

**Target time:** 75–85 seconds

### Speaker notes

The equation displayed on the slide is a conceptual summary:

\[
a(t)=k_{ff}\Delta r_{\mathrm{preview}}+k_pe(t)+k_i\int e\,dt-k_dv_{\mathrm{tip}}(t).
\]

It highlights four roles: preview feedforward anticipates the path, proportional feedback reacts to current position error, integral action removes persistent offset, and velocity damping can reduce overshoot.

The implemented policy is slightly more detailed. Its exact Cartesian action is

\[
a_t=
G r_{t+h}
+f_v\dot r_{t+h}
+f_a\ddot r_{t+h}
+k_p e_t
+k_i I_t
-k_d\dot p_t.
\]

Here, \(r_{t+h}\), \(\dot r_{t+h}\), and \(\ddot r_{t+h}\) are the future reference position, velocity, and acceleration evaluated at the learned preview horizon \(h\). The matrix

\[
G=\operatorname{diag}(g_x,g_y,g_z)
\]

contains separate future-position gains for the three Cartesian axes. The current error is \(e_t=r_t-p_t\), and \(I_t\) is the accumulated position error.

These terms account for the nine learned parameters:

\[
\theta=
\begin{bmatrix}
g_x&g_y&g_z&f_v&f_a&k_p&k_i&k_d&h
\end{bmatrix}.
\]

The Cartesian action is converted into pressure using

\[
u_t^{\mathrm{requested}}=
4.5\mathbf{1}+J^+a_t.
\]

The policy is therefore a compact preview feedback controller rather than a neural network. CEM learns the nine coefficients, while the policy structure, Jacobian allocation, neutral bias, and safety projection remain fixed by design.

### Important clarification if asked about the slide equation

The term \(k_{ff}\Delta r_{\mathrm{preview}}\) is shorthand for the three implemented feedforward components. The code does not explicitly calculate only \(r_{t+h}-r_t\). It directly uses future reference position, velocity, and acceleration. The expanded equation above is the technically exact version.

### Integral and anti-windup detail

The integral state is limited by

\[
I_t=\operatorname{clip}(I_{t-1}+e_t\Delta t,-0.006,+0.006)\;\mathrm{m\,s}.
\]

The symmetric limit allows correction in either direction and prevents integral windup when pressure or slew constraints stop the actuator from delivering the full requested action. The value 0.006 is a fixed design choice, not a parameter learned by CEM.

### Transition

With the policy defined, CEM can treat each nine-number vector as a complete candidate controller.

---

## Slide 7 — CEM Training Process

**Target time:** 75–80 seconds

### Speaker notes

CEM maintains a Gaussian distribution over the nine-dimensional parameter vector. One candidate gain vector contains nine values. The number 16 on this slide means that each generation tests 16 different nine-parameter vectors; it does not mean that the policy has 16 parameters.

In each generation, CEM samples 16 candidate policies. Every candidate is evaluated on the same six newly generated training scenarios: two sine references, two multisine references, and two constant targets. Each episode lasts 20 seconds at 100 Hz, and all training plants include randomized mass, stiffness, pneumatic response, and pressure-measurement noise.

The trajectory cost is

\[
C=
\operatorname{mean}(\lVert r_t-p_t\rVert^2)
+0.002\operatorname{mean}(\lVert\Delta u_t\rVert^2)
+\text{fault and early-termination penalties}.
\]

The first term rewards tracking accuracy. The second discourages unnecessary pressure motion. Large penalties make faults or incomplete episodes unacceptable. CEM minimizes this cost, which is equivalent to maximizing the return \(R=-C\).

The best four of the 16 candidates form the elite set. The Gaussian mean and standard deviation are moved toward those elite vectors, and the next generation samples in that more promising region. This repeats for 10 generations.

The training run therefore contains

\[
10\times16\times6=960
\]

complete training episodes, or

\[
960\times20\times100=1.92\text{ million}
\]

control transitions.

Sixteen is a manually selected population-size and computation tradeoff. It is not an exhaustive search and does not guarantee a global optimum. The search works because it begins near an informed controller, stays inside meaningful parameter bounds, and refines its distribution over multiple generations.

### Transition

After training and validation, the policy is frozen and evaluated against three baselines on unseen references.

---

## Slide 8 — Preliminary Results on Unseen References

**Target time:** 75 seconds

### Speaker notes

This slide compares four controllers. **Learned** is the final CEM-trained policy. **Initial** is the same policy structure before CEM changed its parameters. **PID** is a separately tuned Cartesian PID controller. **Neutral** holds every chamber at 4.5 psi and performs no active tracking.

The held-out suite contains 42 scenarios. It covers seven reference families: sine, multisine, complex waveform, chirp, waypoint, quintic, and ellipse. There are three unique paths per family, and each path is tested on both a nominal and a randomized plant:

\[
7\times3\times2=42.
\]

The learned policy achieves 0.158 mm mean RMSE, compared with 0.237 mm for the initial policy, 0.464 mm for PID, and 1.789 mm for neutral.

The fresh-random suite contains 12 random multisine paths and 12 irregular waypoint paths. Each of the 24 unique paths is tested on nominal and randomized plants:

\[
24\times2=48.
\]

On these cases, the learned policy achieves 0.096 mm mean RMSE, compared with 0.197 mm for the initial policy, 0.358 mm for PID, and 1.148 mm for neutral.

The learned policy therefore reduces fresh-random RMSE by approximately 73 percent relative to PID. All 48 learned-policy episodes complete without faults, pressure-bound violations, or slew violations.

These numbers also separate the contribution of structure from training. The initial structured controller already performs better than PID, and CEM improves it further.

### Transition

To understand how the policy physically creates that motion, the next slide shows the four-chamber pressure allocation.

---

## Slide 9 — Four-Chamber Actuation

**Target time:** 50–55 seconds

### Speaker notes

All four chambers are independently commanded at 100 Hz. Opposing chambers primarily create bending through differential pressure. Coordinated common-mode pressure changes also influence extension and effective stiffness.

The Jacobian describes the local change in tip position caused by a chamber-pressure change:

\[
J=\frac{\partial p}{\partial u}.
\]

Because there are four pressure inputs and three Cartesian directions, the system has actuation redundancy. The pseudoinverse selects a minimum-norm four-pressure adjustment for the requested three-dimensional Cartesian action.

Every command is centered around

\[
u_{\mathrm{neutral}}=
\begin{bmatrix}
4.5&4.5&4.5&4.5
\end{bmatrix}^{T}\mathrm{psi}.
\]

Neutral pressure keeps the arm inflated and gives the controller room to increase or decrease individual chamber pressures. Equal pressure does not intentionally select a bending direction.

After allocation, the pressure clamp and slew-rate projection enforce actuator constraints. The policy receives the previous applied command on the next control step, so it reacts to what the plant was actually allowed to receive rather than assuming every request was accepted exactly.

### Transition

The aggregate results are useful, but this next example shows what the tracking looks like over one complete unseen episode.

---

## Slide 10 — Tracking on One Unseen Random Path

**Target time:** 60–65 seconds

### Speaker notes

This figure shows one 30-second irregular-waypoint reference under randomized plant dynamics. It is one of the fresh-random cases and was not used during CEM training or checkpoint selection.

The first three plots show X, Y, and Z offsets. The reference, learned response, and PID response are evaluated on the same path and plant configuration. The fourth plot shows the Euclidean three-dimensional error magnitude:

\[
\lVert e_t\rVert_2=
\sqrt{e_x^2+e_y^2+e_z^2}.
\]

The learned response stays closer to the reference and produces smaller error peaks. Its full-episode RMSE is 0.112 mm, compared with 0.402 mm for PID.

After excluding the first three seconds, the post-transient RMSE is 0.086 mm for the learned policy and 0.416 mm for PID. The controller is not replaying stored pressures. It receives the reference and measured feedback at every step and calculates new pressure commands through the frozen policy.

The accompanying side-by-side video uses this exact saved trial. Replaying its recorded pressure commands through the matching MuJoCo plant reproduces the plotted tip traces with zero numerical difference.

### Transition

The next slide shows how the training improvement was selected before these test cases were opened.

---

## Slide 11 — CEM Convergence and Test Results

**Target time:** 55–60 seconds

### Speaker notes

The experiment separates training, validation, and testing. Training scenarios determine the elite CEM candidates and update the sampling distribution. Six fixed validation scenarios select the retained checkpoint. The held-out and fresh-random suites are used only after the policy is frozen.

The retained policy reduces validation cost from 0.0441 for the initial controller to 0.0376:

\[
\frac{0.0441-0.0376}{0.0441}\times100\%\approx14.7\%.
\]

The convergence curve does not need to decrease monotonically because every generation uses newly generated training scenarios. Validation provides the consistent checkpoint-selection signal.

The frozen checkpoint then achieves the lowest mean RMSE on both unseen suites. On the fresh-random suite, its 0.096 mm mean RMSE is approximately 73 percent below the PID result.

This separation is essential. If the test trajectories were repeatedly used to choose gains, they would gradually become validation data and the unseen-reference claim would be weakened.

### Transition

I will conclude with the main result and the limits of what this simulation currently demonstrates.

---

## Slide 12 — Takeaway

**Target time:** 35–45 seconds

### Speaker notes

The main result is that a compact, causal, pressure-driven feedback policy trained through CEM can track unseen three-dimensional tip references in MuJoCo. On 48 fresh-random scenarios, it achieves 0.096 mm mean RMSE, compared with 0.358 mm for the tuned PID baseline, with zero reported faults or command-limit violations.

The controller is interpretable: its nine parameters describe preview feedforward, position feedback, integral correction, velocity damping, and the preview horizon. It is also auditable because every action is converted into four bounded pressure commands before entering the plant.

These are simulation results within the evaluated workspace and motion range. They do not prove unrestricted tracking or hardware performance. The next steps are larger-range evaluation, hardware state estimation and testing, Jacobian adaptation, and potentially a residual SAC policy that learns nonlinear corrections on top of the existing controller.

### Closing line

The project now has a working feedback-control foundation with clear training and evaluation separation. I welcome questions about the controller design, CEM training, or simulation results.

---

# Backup Technical Notes and Likely Questions

## Is CEM really reinforcement learning?

CEM is fundamentally a derivative-free optimizer. Here it is used for direct policy-search reinforcement learning: candidate policies interact with the environment, receive an episode-level return, and are improved based on that return. Calling it **CEM-based direct policy search** is more precise than calling it an actor-critic algorithm.

## Why not use SAC immediately?

The current policy has only nine parameters and already includes meaningful control structure. CEM can tune those values directly without learning a critic. SAC becomes more attractive if a neural policy is needed to represent stronger nonlinearities, memory, high-dimensional sensing, or adaptation.

## Can SAC be added later?

Yes. A residual architecture would use

\[
u_t=\operatorname{Project}\left(u_{\mathrm{CEM},t}+\Delta u_{\mathrm{SAC},t}\right).
\]

The CEM policy would remain frozen and provide the baseline command. SAC would learn a small bounded correction. This approach preserves the behavior that already works while allowing a more expressive policy to improve it.

## What are the nine parameters?

The retained vector is

\[
\theta^*=\begin{bmatrix}
0.9832&1.0233&1.0491&0.2102&-0.0920&0.3007&0.0600&0&0.5582
\end{bmatrix}.
\]

These correspond to \(g_x,g_y,g_z,f_v,f_a,k_p,k_i,k_d,h\). The damping gain converged to zero, indicating that explicit measured-velocity damping did not improve validation cost for this tested configuration.

## Why only 16 candidates when the parameter space is large?

The parameter space is continuous and cannot be exhaustively enumerated. CEM samples a small population, retains the best quarter, and moves the next distribution toward that region. Sixteen was chosen as a computational tradeoff and is not proven optimal. A stronger sensitivity study would compare multiple populations and multiple training seeds.

## What was the policy trained on?

Every generation creates six randomized 20-second scenarios: two sine, two multisine, and two constant references. Across 10 generations, this produces 60 unique training scenarios. All 16 candidates within a generation use the same six cases so their scores are directly comparable.

## What do held-out 42 and fresh-random 48 mean?

They are the number of evaluation scenarios per controller. Held-out 42 contains seven families, three unique paths per family, and two plant conditions. Fresh-random 48 contains 24 unique paths, each tested on nominal and randomized plants.

## What is the PID baseline?

The baseline is a Cartesian PID controller:

\[
c_t=K_pe_t+K_iI_t+K_d(\dot r_t-\dot p_t),
\]

with

\[
K_p=1.5,\qquad K_i=0.5,\qquad K_d=0.5.
\]

The gains were selected from 12 combinations using only the validation set. PID uses the same Jacobian allocation, neutral pressure, and safety projection as the learned policy.

## What are \(r_t\), \(p_t\), and \(e_t\)?

- \(r_t\): desired three-dimensional tip position.
- \(p_t\): measured three-dimensional tip position relative to the settled home position.
- \(e_t=r_t-p_t\): current Cartesian tracking error.
- \(\dot r_t\): desired tip velocity.
- \(\dot p_t\): measured tip velocity.
- \(I_t\): accumulated position error.
- \(u_t\): four requested chamber pressures.

## Is reference preview cheating?

No, provided the commanded trajectory is available in advance. Preview control receives future desired positions, not future robot states or correct future pressure commands. If future reference values are unavailable in a real application, the preview must be shortened, predicted, or removed.

## Is the controller manipulating `qpos` or `qvel`?

No. `qpos` and `qvel` are MuJoCo internal generalized coordinates and velocities. The controller does not write them. It sends chamber-pressure commands, and MuJoCo evolves `qpos`, `qvel`, and the resulting tip state through the simulated dynamics.

## What is neutral?

Neutral is

\[
u_{\mathrm{neutral}}=[4.5,4.5,4.5,4.5]^T\;\mathrm{psi}.
\]

It keeps the arm inflated at a symmetric operating point and provides room to increase or decrease individual chamber pressures. The neutral baseline holds these values continuously and performs no active tracking.

## What are clamp and slew?

Clamp limits absolute pressure:

\[
u_{\min}\leq u_{t,i}\leq u_{\max}.
\]

Slew limits pressure change per step:

\[
-\dot u_{\mathrm{vent,max}}\Delta t
\leq u_{t,i}-u_{t-1,i}
\leq\dot u_{\mathrm{fill,max}}\Delta t.
\]

They represent actuator constraints and prevent abrupt or invalid commands.

## Why is the integral limited to \(\pm0.006\)?

The integral has units of metre-seconds and must support positive and negative corrections. The symmetric limit prevents windup during pressure saturation or slew limiting. The value was manually selected as a fixed controller-design bound; the current work does not establish it as the unique optimum.

## What is steady-state error?

For a constant reference, steady-state error is the remaining difference after the transient settles:

\[
e_{\mathrm{ss}}=\lim_{t\rightarrow\infty}(r_t-p_t).
\]

For moving references, the reported **steady RMSE** is more accurately a post-transient RMSE calculated after the first three seconds.

## Was PID compared fairly?

Both controllers use the same reference, plant seed, measurement signals, neutral bias, Jacobian allocator, pressure bounds, and slew-rate projection. PID gains are selected on validation data and frozen before final testing.

## Does this prove tracking of any reference?

No. It demonstrates generalization over the tested reference families, random seeds, plant variations, and workspace. It does not prove tracking of discontinuous, unreachable, arbitrarily fast, or much larger references.

## What are the main limitations?

- Results are simulation-only.
- Cartesian tip sensing is idealized.
- The Jacobian is a local fixed approximation.
- The evaluated motion range is relatively small.
- Only one main CEM training seed is reported.
- Population size and integral limit were design choices rather than fully optimized hyperparameters.

These limitations motivate hardware validation, larger-range tests, multiple training seeds, adaptive allocation, and residual neural control.

---

# Three Sentences to Remember

If time is short or you lose your place, return to these points:

1. **The controller performs real closed-loop control:** it receives a reference and measured tip feedback and outputs only four pressure commands.
2. **CEM tunes nine interpretable policy parameters:** the recorded run executed 960 complete episodes and 1.92 million control transitions.
3. **The frozen policy generalizes better than PID in the evaluated simulation:** 0.096 mm versus 0.358 mm mean RMSE on 48 fresh-random scenarios, with zero reported faults.
