# Robot limit-cycle experiment, 2026-12-04: analysis

**Data:** 30 runs, one per condition, from `data/limit_cycle_runs/`. Every run drives at 0.1 Hz for 20 cycles, with a sine between 1.5 psi and p_max, and records the tip only.

- Four runs are flagged and are shown with a × or faded: S2 at 5 psi (both runs), circle at 5 psi, and s1_wave.
- Frozen and aborted runs are excluded.
- Steady-state numbers cover cycles 5–18. The pushed cycle and the two after it are left out.
- Pressures are corrected with `sensor_calibration_2026-12-04.json`. Tip positions are horizontal, in mm, measured from the arm's rest before the first run.

The script is `analyze_all.py`, the numbers are in `results.json`, and the figures are `fig_1`…`fig_5`.

## 1. Headline findings

![Segment response vs pressure](fig_1_segment_response.png)
*Fig 1: swing, mean bend and mm/psi per segment vs p_max (× = flagged run).*

![Workspace map](fig_2_workspace_map.png)
*Fig 2: steady orbits in the horizontal plane from the original rest (+).*


1. **Every condition settles onto a stable periodic orbit.** The tip repeats to 0.07–0.09 mm per cycle, against a 5–14 mm swing (about 1%). Most runs settle within 3–5 cycles.
2. **Each segment bends the arm in its own fixed direction.** The swing direction matches the bend direction within about 5°.

   | Segment | Bend direction |
   |---|---|
   | S1 | −85° |
   | S2 | +30° |
   | S3 | +103° |
   | S4 | −168° |

   These four directions are 70–130° apart, so between them they cover the plane (fig 2).
3. **The pneumatics are the speed limit, not the arm.** The arm itself responds quickly, so faster driving would mostly lose pressure amplitude, not tip motion.

   | Segment | Command → pressure | Pressure → tip |
   |---|---|---|
   | S2, S3, S4 (one regulator fills 5 pouches) | 1.1–1.45 s | 0.12–0.26 s |
   | S1 (one regulator per pouch) | 0.45 s | 0.12–0.26 s |

4. **Gain falls as pressure rises.** Each extra psi moves the tip less: the swing grows from 5 psi to 9 psi, but by less than the pressure does (fig 1).
   - S3: 1.8 → 1.25 mm per psi
   - S4: 2.8 → 1.7 mm per psi
5. **Segments do not add up linearly at high pressure** (fig 5).
   - I fitted a linear model, with lags, on the single-segment runs and used it to predict the whole-arm patterns.
   - At 5 psi it predicts the circles well (R² 0.95).
   - At 9 psi it fails: R² is 0.33 for the circle and 0.50 for the reverse circle.
   - The measured 9 psi circle is about 12×9 mm, while adding up the single segments predicts about 23×16 mm. With several segments pressurised, they stiffen one another and the motion is roughly halved.
6. **Hysteresis is small.** The pressure–tip loop index is 0.08–0.14, where 0 means a single line and 0.79 a full ellipse. It falls with pressure. It is mostly explained by the 0.15–0.25 s mechanical lag, not by friction-like memory.
7. **The perturbations show the orbit is stable.**
   - A +2 psi pulse moved the tip 0.9–2.4 mm off its expected orbit.
   - The orbit returned within 1–2 cycles in every clean run.
   - The lasting offset is under 0.2 mm, apart from two runs:

     | Run | Offset |
     |---|---|
     | S3 driven, S2 pushed | 0.70 mm |
     | S1 at 5 psi | 0.82 mm |

     Both are within the slow drift of those runs.
   - The flagged S2 at 5 psi run took 8 cycles.
8. **The undriven pouches do not sense the bend.**
   - While one segment moves the tip 5–10 mm, the other sensors change by only 0.005–0.06 psi.
   - Predicting the tip from those sensors alone gives a cross-validated R² of −0.3 to 0.2.
   - With the current sensors, passive pouch pressure cannot serve as proprioception. Tip estimates have to come from the driven pressure (R² 0.8–0.97) or from motion capture.

## 2. Per segment (steady cycle)

![Hysteresis loops](fig_3_hysteresis.png)
*Fig 3: tip along the swing vs measured pressure, 5/7/9 psi.*


| Seg | p_max | measured psi | tip swing mm | mm/psi | mean bend mm | direction | settled | after 10 s rest mm |
|---|---|---|---|---|---|---|---|---|
| S1 | 5 / 7 / 9 | 1.5–5.1 / 1.5–7.1 / 1.5–9.1 | 4.9 / 6.2 / 7.8 | 1.36 / 1.11 / 1.02 | 23 / 26 / 29 | −86° / −82° / −86° | 6 / 4 / 10 | 7.6 / 4.4 / 3.3 |
| S2 | 5× / 7 / 9 | 2.7–5.5 / 3.0–7.8 / 3.8–9.6 | 6.7 / 8.6 / 9.9 | 2.39 / 1.99 / 1.73 | 37 / 41 / 44 | 34° / 30° / 29° | – / 15 / 3 | 10.8 / 10.1 / 7.1 |
| S3 | 5 / 7 / 9 | 2.5–5.3 / 2.8–7.1 / 3.2–8.9 | 5.1 / 6.5 / 7.1 | 1.82 / 1.51 / 1.25 | 41 / 44 / 47 | 104° / 103° / 103° | 5 / 4 / 4 | 15.0 / 15.2 / 15.0 |
| S4 | 5 / 7 / 9 | 2.2–4.9 / 2.4–6.7 / 2.7–8.5 | 7.7 / 8.9 / 9.8 | 2.81 / 2.07 / 1.69 | 25 / 31 / 34 | −172° / −168° / −166° | 7 / 4 / 3 | 20.0 / 8.6 / 7.1 |

Notes on the table:

- **The low point never reaches 1.5 psi for S2, S3 and S4.** The trough stays at 2.2–3.8 psi because one regulator vents five pouches in the time available, which is too slow. The real swing is therefore 2.8–5.8 psi, not 3.5–7.5 psi. S1, with one regulator per pouch, does reach 1.5 psi.
- **S2 and S3 bend the arm 40–47 mm on average,** while S1 and S4 bend it 23–34 mm.
- **S4 gives the largest motion per psi.** S1 (the East column) gives the smallest. Note: S1–S4 are the four columns around the arm, each running base to tip; none is a base segment. Why S1 moves least is not established.

## 3. Whole-arm patterns

![Superposition test](fig_5_superposition.png)
*Fig 5: measured whole-arm orbits (grey) vs the sum of single-segment responses (red).*

![Perturbation recovery](fig_4_perturbation_recovery.png)
*Fig 4: distance from the expected orbit around the push (cycle 0).*


| Pattern | Orbit mm | Loop area mm² (+ = counter-clockwise) | Settled | Closure mm |
|---|---|---|---|---|
| circle 5× | 8.9 × 6.7 | −51 | 16 | 0.22 |
| circle_reverse 5 | 10.0 × 6.3 | +51 | 4 | 0.09 |
| circle 9 | 12.4 × 8.6 | −88 | 3 | 0.09 |
| circle_reverse 9 | 14.0 × 8.0 | +90 | 3 | 0.08 |
| figure_eight 5 | 7.7 × 4.3 | +2 (lobes cancel) | 14 | 0.22 |
| all_in_phase 5 | 5.8 × 2.1 | −2 (a line) | 5 | 0.09 |
| s1_wave 5× | 1.4 × 0.2 | ≈0 | – | 0.20 |

- **Reversing the phase order reverses the direction around the loop,** and the area stays the same within 3%. The arm has no preferred direction of travel.
- **Every pattern centres about 12 mm from rest, at (−5, 11) mm.** The four segments' bends mostly cancel, leaving a net bias towards S3.
- **s1_wave barely moves the tip** (1.4 mm).
- **figure_eight needs about 14 cycles to settle,** against 3–5 for the other patterns.

## 4. The system: what the data says about the rig

| Item | Finding | Effect / action |
|---|---|---|
| Pressure conversion (fixed today) | The Pi used `819 + psi/30·3276` while the ITVs were set to −3…20 psi, so measured ≈ 1.8 + 0.68·cmd | Fixed: `MAX_PSI=20, DAC_MIN=0`, ITVs F1=0, F2=20. Any run before today at a pressure other than 10 psi was not at its stated pressure |
| Sensors | Gains 1.04–1.13 and offsets −0.9 to +1.1 psi against the regulators | Calibration file in use. **Regulator 4 now works, but its sensor is still marked invalid:** recalibrate it |
| Sensor floor | Readings below 0.5 V clamp to 0. With S4's offset (−0.88) that shows as about 0.8 psi when the pouch is empty | S4's "0.9 psi after 10 s" is an artefact. S1's −0.19 psi floor is the same effect |
| Venting | S3 empties in about 2.4 s (time constant) to 0.01 psi. **S2 still holds 0.9–1.8 psi after 10 s of rest** | S2 vents slowly; check its line and fitting. This also explains the S2 runs that started bent |
| Fill speed | 1.1–1.45 s lag on the single-regulator segments | To drive faster than about 0.1 Hz, use bigger lines or one regulator per pouch, or command a lead |
| Slow recovery (creep) | 10 s after zero the tip is still 3–20 mm from where the run started. Orbit centres drift 0.06–0.17 mm per cycle | Runs 5 s apart started 4–16 mm from rest. For runs to be comparable, use `--gap-s 180` |
| Network | About 3% packet loss and arrival delays up to 0.9 s between laptop and Pi; this caused the command timeouts | The 1.5 s stale-pressure limit and command retries handle it; a wired link would remove it |
| Motion capture | One run (131702) recorded a frozen pose | The frozen-tip abort now catches this; delete that run |
| Repeatability | At rest the tip jitters by 0.02–0.07 mm RMS, against 0.07–0.09 mm closure | Closure is close to the motion-capture noise floor, so the orbits repeat about as well as can be measured |

## 5. What this means

- **A per-segment linear model is good enough at low pressure** (up to 5 psi; whole-arm R² 0.95). Above that, the model needs to account for segments stiffening one another: a pressure-dependent gain or a coupling term. This is the main modelling result from today.
- **Repeatability is very good** (about 1% of the swing per cycle) and the arm returns to its orbit after a push. The trajectory can be repeated reliably. The arm's position is not, because of the slow fabric creep.
- **For control:**
  - The bandwidth is set by how fast the pouches fill.
  - The four segment directions give full coverage of the plane.
  - Pouch pressure cannot replace motion capture for sensing the tip.

**Suggested next runs**, only if wanted:

- Repeat 2–3 conditions with a 180 s gap to remove the creep confound.
- Run S3 at 0.05 Hz and at 0.2 Hz to measure the frequency response.
- Recalibrate sensor 4.
