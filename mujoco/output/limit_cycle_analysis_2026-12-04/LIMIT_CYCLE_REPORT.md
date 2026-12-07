# Limit-cycle analysis, robot runs 2026-12-04

**Question:** does a periodic pressure input put the tip onto a stable, unique periodic orbit (a driven limit cycle)? If it does, how fast is the orbit reached, how stable is it, and how clean is it?

**Method.** Each of the 20 drive cycles (0.1 Hz, T = 10 s) is resampled onto 100 phase bins. Distances are measured on the orbit **shape**, with each cycle's centre removed, so the slow fabric creep is kept separate. The reference orbit is the mean of the clean cycles from 12 to 20.

**Files:**
- Script: `limit_cycle_deep.py`
- Numbers: `limit_cycle_deep.json`
- Figures: `fig_6`–`fig_8`
- General system analysis: `REPORT.md`

A × marks the flagged runs (S2 at 5 psi, circle at 5 psi, s1_wave). They are included but not relied on.

## Verdict

**Every condition is a stable, period-1 driven limit cycle.** The tip locks to the drive frequency, its orbit repeats to within the motion-capture noise, there is no period doubling or chaos, and perturbations die out within 1–2 cycles.

The arm reaches its orbit in two stages:

| Stage | Change per cycle | Time constant | What it is |
|---|---|---|---|
| Fast | to 0.17–0.33 of the previous distance | about 6 s | The orbit forms within 2–3 cycles |
| Slow | to 0.80–0.95 of the previous distance | about 50–200 s | Viscoelastic creep of the fabric still reshapes the orbit slightly |

## 1. Convergence onto the orbit (fig 6, left)

![Convergence and spectrum](fig_6_convergence_spectrum.png)
*Fig 6: left, shape distance from the final orbit per cycle; right, tip spectrum with drive harmonics dotted.*


The table gives the distance between each cycle's shape and the final orbit.

| | cycle 1 | fast factor | slow factor | floor (mm) | cycles to floor | floor / swing |
|---|---|---|---|---|---|---|
| S1 5/7/9 | 6.2–7.1 mm | 0.18–0.20 | 0.87–0.95 | 0.05 | 7–12 | 0.6–1.0% |
| S2 7/9 | 8.3 mm | 0.18–0.22 | 0.84 | 0.06–0.08 | 7–10 | 0.6–0.9% |
| S3 5/7/9 | 10–11 mm | 0.17–0.19 | 0.86–0.87 | 0.03–0.05 | 10–12 | 0.6–0.7% |
| S4 5/7/9 | 7.2–8.4 mm | 0.19–0.29 | 0.86–0.90 | 0.05–0.08 | 7–10 | 0.6–0.9% |
| circles 5/9 | 5.7–7.7 mm | 0.30–0.32 | 0.80–0.84 | 0.03–0.06 | 11–12 | 0.2–0.5% |
| figure_eight / all_in_phase | 5.5–5.9 mm | 0.22–0.29 | 0.86–0.93 | 0.04–0.09 | 7–8 | 1–2% |

What the table shows:

- **Cycle 1 is the ramp-up cycle.** It is 6–11 mm off the final orbit.
- **By cycle 3 the orbit is within 0.2–0.4 mm** of its final shape in every run.
- **The remaining 0.3 → 0.05 mm takes about 10 more cycles.** That is the slow mode.
- **The fast factor is almost the same for every segment and pressure** (0.17–0.22 for line runs). That fits a fixed property of the arm: mechanical and pneumatic damping.
- **The slow factor is also nearly constant** (0.84–0.95), and its time constant matches the creep seen in the orbit centre and after the rest phase (`REPORT.md`). The same slow viscoelastic process causes both.
- **For control or modelling, 5 cycles of warm-up are enough** to be within about 3% of the swing. Allow 12 cycles to reach the noise floor.

## 2. Stability: Poincaré return map and pushes (fig 7, bottom; fig 4)

![Phase portraits and Poincaré points](fig_7_phase_portraits_poincare.png)
*Fig 7: top, tip vs velocity for cycles 3–20; bottom, Poincaré points at 4 phases (colour = phase, later cycles darker).*

![Perturbation recovery](fig_4_perturbation_recovery.png)
*Fig 4: distance from the expected orbit around the push (cycle 0).*


**Poincaré return map.** The tip position is sampled at 4 phases in each cycle and the slow linear creep is removed. A 2×2 return map, δₖ₊₁ = M δₖ, is then fitted.

- **All Floquet-multiplier estimates have |μ| < 1:**
  - largest 0.21–0.84 (median about 0.6)
  - second 0.01–0.45
- **The orbit is asymptotically stable in both directions.**
- These multipliers are upper bounds. Creep that is not linear, which is strongest in S1 at 9 psi (0.84) and S2 at 7 psi (0.74), shows up as cycle-to-cycle correlation.
- **The scatter of the section points is 0.05–0.2 mm.** S1 at 9 psi (0.44 mm) and S2 at 7 psi (0.55 mm) are the exceptions: there the section points drift steadily along the orbit (fig 7, S1 panel). This is the orbit sliding slowly, not instability.

**Pushes (a +2 psi pulse for 2 s in cycle 10).** The table gives the shape distance from the orbit, in mm.

| Run | Before | Pushed cycle | +1 | +2 | +3 |
|---|---|---|---|---|---|
| S3 5, push S3 | 0.11 | 1.25 | 0.60 | 0.06 | 0.06 |
| S3 5, push S2 | 0.09 | 0.75 | 0.26 | 0.05 | 0.04 |
| S3 9, push S3 | 0.10 | 0.85 | 0.28 | 0.06 | 0.07 |
| S2 9, push S2 | 0.06 | 1.36 | 0.42 | 0.03 | 0.03 |
| S4 5, push S4 | 0.14 | 1.87 | 0.71 | 0.07 | 0.06 |
| S4 9, push S4 | 0.23 | 1.33 | 0.41 | 0.18 | 0.19 |
| S1 5, push S1 | 0.08 | 1.24 | 0.20 | 0.07 | 0.06 |
| S1 9, push S1 | 0.10 | 1.36 | 0.12 | 0.06 | 0.06 |
| circle 5, push S3 | 0.10 | 0.74 | 0.23 | 0.06 | 0.05 |
| circle 9, push S3 | 0.15 | 0.54 | 0.10 | 0.08 | 0.06 |
| S2 5×, push S2 | 0.44 | 1.80 | 0.75 | 0.38 | 0.33 |

- **The shape is back at its pre-push level two cycles after the push in every clean run.** The cycle after the push keeps 10–40% of the disturbance, which matches the fast factor.
- **The push hardly excites the slow mode.** The lasting offset of the centre is 0.03–0.2 mm.
- **S1 recovers fastest** (only 9–16% left after one cycle). It has one regulator per pouch, so the extra air leaves quickly.
- **The push size depends on direction.** Pushing the segment that is already moving disturbs the orbit 0.85–1.9 mm. Pushing S2 while S3 is driven disturbs it 0.75 mm. In the 9 psi circle, a push on S3 disturbs it only 0.54 mm, because there the arm is stiffer.

## 3. Locking to the drive and harmonic content (fig 6, right)

These figures use runs without a push. In the push runs, removing the pushed cycles leaves gaps that distort the spectrum, so they are left out here.

| | Power at the drive and its harmonics | Power at the half-frequency harmonics (f/2, 3f/2) | Distortion (THD) | 2nd harmonic | Phase jitter per cycle | Phase drift |
|---|---|---|---|---|---|---|
| S1 5/7/9 | 99.90–99.94% | ≤ 2e-5 | 0.14 / 0.16 / 0.22 | 1.7 / 2.5 / 4.2% | 0.3–0.7° | +0.07…+0.18°/cycle |
| S2 7/9 | 99.92–99.98% | ≤ 8e-5 | 0.09 / 0.10 | 0.7 / 1.0% | 0.1–0.15° | +0.06…+0.11° |
| S3 5/7/9 | 99.93–99.96% | ≤ 8e-5 | 0.11 / 0.12 / 0.13 | 1.0 / 1.3 / 1.6% | 0.3–0.6° | +0.05…+0.14° |
| S4 5/7/9 | 99.94–99.97% | ≤ 1e-5 | 0.09 / 0.11 / 0.13 | 0.7 / 1.2 / 1.6% | 0.1–0.3° | +0.03…+0.14° |
| circles 5/9 | 99.97–99.99% | ≤ 6e-5 | 0.05–0.06 | 0.2–0.3% | 0.1–0.15° | +0.02…+0.07° |
| figure_eight | 99.90% | 8e-5 | 0.42 (2f by design) | 15% | 0.3° | +0.06° |

- **The orbit is locked 1:1 to the drive.** Over 99.9% of the motion is at the drive frequency and its harmonics.
- **There is no sign of period doubling or chaos.** Power at f/2 and 3f/2 is under 1e-4 of the total. A direct test agrees: odd cycles differ from even cycles by 0.01–0.04 mm, which is smaller than the 0.06–0.2 mm difference between the first and second halves of the run (slow drift).
- **The timing is very consistent.** The cycle-to-cycle phase jitter is 0.1–0.7°, i.e. 3–20 ms in a 10 s period.
- **The arm slowly falls further behind the drive.** The phase drifts at +0.03 to +0.18° per cycle in every run, 1–3° over 20 cycles. The arm is softening slowly, the same creep process as before.
- **The distortion grows with pressure and is mostly 2nd harmonic.**
  - This is the fill/vent asymmetry (fill is faster than vent), seen as a slanted or teardrop loop in the phase portrait (fig 7).
  - It is strongest in S1 (THD 0.22 at 9 psi), the East column.
  - The circles are the cleanest (THD about 0.05): driving the segments in sequence spreads the asymmetry around the loop.

## 4. Where in the cycle the orbit is least repeatable (fig 8)

![Phase-resolved spread](fig_8_phase_spread.png)
*Fig 8: cycle-to-cycle RMS spread along the cycle, 9 psi runs.*


The cycle-to-cycle spread is mostly 0.06–0.16 mm RMS, and the peak spread is 0.1–0.36 mm.

- **For the line runs, the peak spread falls at a turning point:** phase 0.9–1.0 (lowest pressure) for S1, S2 and S3 at 5 psi, and 0.35–0.4 (peak) for S3 and S4 at 9 psi.
- **At the bottom of the cycle, the segment vents to its trough** and the next fill starts from a slightly different residual pressure each time.
- **For the circles, the spread is spread evenly** along the loop.

## 5. Phase portraits (fig 7, top)

- **The tip–velocity loops are single, closed and nest on top of each other** from cycle 3 onwards: one attracting closed curve and no multiple loops.
- **The loops are asymmetric:** the tip moves faster on the fill side than on the vent side. This matches the 2nd harmonic in section 3.

## 6. What this means

1. **The arm behaves as a strongly stable entrained oscillator.**
   - It has one fast contraction, by 0.2–0.3 per cycle, which forms the orbit and rejects pushes in 1–2 cycles.
   - It has one slow mode, by about 0.87 per cycle, which is creep. That mode shifts the orbit's position, not its stability.
   - A model needs both. A single quasi-static map cannot reproduce the 10-cycle tail or the drift in centre and phase.
2. **Trajectory repeatability (0.03–0.08 mm floor) is about 100× better than position repeatability** (the start offsets of 4–16 mm and the 3–20 mm after rest in `REPORT.md`). Periodic or learned feed-forward control (for example iterative learning control) would work well. Holding a fixed point open-loop would not.
3. **The nonlinearities found are mild and predictable:** the 2nd harmonic from fill/vent asymmetry, a gain that falls with pressure, and segments stiffening each other at 9 psi. None of them changes the qualitative behaviour.

## Limits of this analysis

- All runs are at 0.1 Hz. Locking and stability at other frequencies, and any resonance, are untested; a frequency sweep would be the next run.
- The 5 s gap between runs means each run started from a creeping arm. This inflates cycle-1 distances and the slow-mode estimates, but not the fast factor or the push recovery.
- The Floquet multipliers are estimated from small natural fluctuations (0.05–0.2 mm), close to the noise floor. Treat them as "clearly below 1", not as precise values.
