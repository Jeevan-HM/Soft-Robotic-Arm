# Talking points: limit-cycle experiments on the robot

The deck is "Soft Robot Arm: Limit-Cycle Experiments on the Robot", 14 slides. These are short cues, one block per slide. Fuller notes are in each slide's speaker notes.

## 1. Cover

- Since last meeting: ran the limit-cycle experiment on the physical robot, not the simulators.
- Headline result:
  - Under a slow periodic drive, the tip settles onto a loop that repeats to under 0.1 mm.
  - After a pulse it is back to repeating within 1–2 cycles.

## 2. Since the last meeting

- Last meeting's action item was limit cycles in MuJoCo and SOFA.
- Feedback from the team:
  - Wenlong: show what the current robot can do before new designs.
  - Suyi: try spectral analysis.
- Why the robot first: the simulators only matter if they reproduce the real arm, and we didn't yet know what the real arm does under periodic forcing.
- Simulator runs come next, replaying these exact drives.

## 3. The robot

- S1 has 5 regulators and 5 sensors, one per pouch. S2, S3 and S4 each have 5 pouches on 1 regulator and 1 sensor.
- This matters later: S1 fills and vents much faster.
- Fixed before testing: the Pi's psi-to-volt conversion was wrong at every setpoint except 10 psi, which is what all earlier runs used.
  - Regulators now span 0–20 psi.
  - All sensors are calibrated. S1 pouch 4 is excluded from the S1 average.

## 4. The experiment

- Each driven regulator runs a sine from 1.5 psi up to 5, 7 or 9 psi, at 10 s per cycle, for 20 cycles. Cycle 1 ramps in.
- The phase between segments sets the pattern:
  - one segment gives a line;
  - all four, a quarter cycle apart, give a circle;
  - swapping the order reverses it.
- 11 runs add a +2 psi pulse for 2 s in cycle 10.
- 30 of 36 recordings were used. Four flagged runs are kept but marked: both S2 runs at 5 psi, the 5 psi circle and the S1 wave.

## 5. Each segment has its own direction

- Bend directions: S1 −85°, S2 +30°, S3 +103°, S4 −168°.
- They are 70–130° apart, so together they cover the plane.
- Direction barely changes with pressure.
- The circles sit about 12 mm from rest, because the segments' bends almost cancel.

## 6. More pressure, less per psi

- Swing reaches 7–10 mm at 9 psi.
- Swing per psi falls 25–40% from 5 to 9 psi: fuller pouches are stiffer.
- S2–S4 never vent down to 1.5 psi. They bottom out at 2.2–3.8 psi, because one regulator has to vent 5 pouches.

## 7. The air sets the speed

- Delays:
  - Command → pressure: 0.45 s for S1, 1.1–1.45 s for S2–S4.
  - Pressure → tip: 0.12–0.26 s.
- The pneumatics, not the arm, limit how fast we can drive it.
- The pressure–tip loops are thin (index 0.08–0.14). A delay alone could produce them, so don't call it material hysteresis yet.

## 8. Segments add up only at low pressure

- A linear model fitted on single segments predicts the 5 psi circles with R² 0.95.
- At 9 psi the circles move only 57–61% as far as predicted. Likely cause: segments stiffen each other. The mechanism is not proven.
- Reversed circles have the same area to within 1–3%.

## 9. Loop formation, and the spectrum (Suyi's suggestion)

- By cycle 3 the loop is within about 0.2–0.7 mm of its final shape.
- Late cycles repeat to 0.03–0.09 mm, a median of 0.7% of the swing.
- Two time scales:
  - fast, about 6–9 s, which forms the loop;
  - slow creep, about 45–208 s.
- Spectrum: at least 99.6% of the power is at 0.1 Hz and its harmonics. Nothing at half the drive frequency, so no period doubling.

## 10. Stability

- In position-against-velocity plots, every cycle from cycle 3 on traces one closed curve.
- Tip positions sampled at fixed phases cluster tightly. S1's points slide slowly with creep.
- The fitted cycle-to-cycle map has eigenvalues of 0.18–0.84, all below 1.
- **Caveat to say out loud:** this fit uses the tip only. It is not a full-state Floquet analysis, so it supports stability but does not prove it.

## 11. Pulses

- The pulse knocks the loop about 0.5–2 mm off.
- All 10 unflagged runs repeat again within 1–2 cycles. The flagged S2 run took 8.
- **Caveat:** the shape recovers, but the centre can stay shifted. S1 at 5 psi was still 1.25 mm off two cycles later, partly from creep.
- Fix for next time: pair every pulsed run with an identical unpulsed run.

## 12. What it means

- The arm repeats a trajectory about 100× better than it holds a position: loops repeat to under 0.1 mm, while the rest position wanders 3–20 mm.
- This suits periodic or learned feed-forward control.
- Limits: the pneumatics set the speed, and segments couple at 9 psi.
- Undriven pouch pressures don't sense the bend: their swing is 0.005–0.06 psi and the tip R² is 0.2 at most.
- For the simulators, this gives concrete targets: loop shape, gain against pressure, lags, and the 9 psi coupling.

## 13. Action items

| Item | Status |
|---|---|
| Show what the current robot can do | Done |
| Spectral analysis | Done |
| Limit cycles in MuJoCo and SOFA | Next: replay these 30 drives in both |
| Vary the design in SOFA | Not started; after SOFA matches today's loops |
| Next paper scope | Ask Wenlong today for the target venue and timeline |

## 14. Next steps and questions

1. Replay the 30 drives in the simulators.
2. Cleaner robot runs: a common start pose, plus unpulsed twins for the pulse runs.
3. A frequency sweep, 0.05–0.5 Hz.
4. Rig fixes: calibrate S1 pouch 4, and check S2's slow venting.

Questions for the team:

- Which simulator is the reference?
- Which comparison metric matters most?
- What is the paper target and deadline?

## If asked

- **Why not the simulators first?** Without robot loops there is nothing to judge a simulator against. The robot data now sets the targets.
- **Is it a true limit cycle?** It is a periodic response that repeats and recovers from pulses. A full stability claim would need state beyond the tip, and matched control runs.
- **Why are some runs flagged?** Problems like a large start offset, slow settling, or a pattern that barely moves the tip. They are kept but given less weight.
