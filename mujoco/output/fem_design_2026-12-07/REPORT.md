# SOFA FEM design sweep: limit cycles vs robot design (2026-12-07)

## What was run

- **Model:** the SOFA finite-element arm, `soft-arm-sofa/soft_arm_sim.py`. It is **not fitted to the robot**, so only changes relative to the baseline are meaningful.
- **Script:** `soft-arm-sofa/fem_limit_cycle_design.py`, called through `run_one.sh`, one run per (design, drive).
- **Drives:** the robot's waveform, a 0.1 Hz sine from 1.5 psi, after a 5 s ramp.
  - line S2 at 5 psi and at 9 psi
  - circle at 5 psi
  - figure eight at 5 psi (baseline only)
  - Baseline runs last 4 cycles; the variants last 3.
- **Designs:** one change at a time against the baseline.
  - Young's modulus ×0.5 and ×2
  - arm length ×0.8 and ×1.2
  - tip mass ×3
  - valve time constant τ 0.3 s and 1.2 s (default 0.6 s)
  - Rayleigh damping ×10
  - Poisson's ratio 0.49 (default 0.45)
- **Outputs:**
  - traces: `traces/*.npz`
  - metrics: `fem_results.json` and `fem_table.md`, both from `analyze_fem.py`
  - figures: `fig_fem_1`–`fig_fem_4`

## Timestep finding

- The force from `SurfacePressureConstraint` scales as `sofa_pressure_scale / timestep`. These three settings give the same static tip position:

  | dt (s) | Pressure scale |
  |---|---|
  | 0.02 | 0.16 |
  | 0.01 | 0.08 |
  | 0.005 | 0.04 |

- All runs here use dt = 0.02 s with scale 0.16. That gives about 21 mm of tip bend at 5 psi on one column.
- At the default dt of 1 ms, the FEM runs about 176× slower than real time.
- The scaling should be fixed in `_push_pressures_to_sofa` before the FEM is fitted.

## Results (relative to baseline; full table in `fem_table.md`)

| Change | Swing (line 5 psi / line 9 psi / circle) | Lag change (line / circle) |
|---|---|---|
| Length ×0.8 / ×1.2 | −33% / −35% / −33% ; +39% / +43% / +40% (≈ L²) | ≈0° (circle +8° / −3°) |
| E ×2 | −65% / −70% / −64% | ≈0° |
| Poisson 0.49 | −51% / −52% / −54% | 0° / +9° |
| Tip mass ×3 | −1% | 0° |
| Valve τ 0.3 s | +8% / +22% / +8% | −12° / −12° |
| Valve τ 1.2 s | −20% | +18° / +18° |
| Damping ×10 | −35% / −45% / −41% | +44° / +49° |
| E ×0.5 | **saturated**: the tip sits on a hard stop (pouch volume-growth cap) for 26–52% of the cycle | — |

## What it shows

- **Size.** Length and stiffness set the swing. Length acts roughly as L², as a cantilever would.
- **Lag.** Valve speed and damping set the lag. The baseline circle lags 20°, which matches a first-order valve with τ = 0.6 s at 0.1 Hz (atan(2π·0.1·0.6) = 20.7°).
- **Mass.** Tip mass is irrelevant at 0.1 Hz. The arm is quasi-static at this drive frequency.
- **Settling.** Every design settles onto one repeating loop: the last two cycles are ≤ 0.15 mm apart. Only damping ×10 and τ 1.2 s are still visibly settling after 3 cycles, by 0.15 and 0.03 mm.

## Mismatch with the robot (what to fit)

- **Gain with pressure.** In the FEM, swing per psi rises with pressure: 3.26 → 4.82 mm/psi from 5 to 9 psi. On the robot it falls, for example S3 goes from 1.8 to 1.25 mm/psi.
- **Creep.** At default damping the FEM has no slow creep. Raising damping is the only change here that produced slow settling.
