# Running a limit-cycle test on the robot

Scripts: `scripts/robot_limit_cycle.py` (drives the robot and logs) and
`scripts/analyze_limit_cycle.py` (checks the log). Tested offline against a
fake 8-regulator robot (`tests/test_robot_limit_cycle.py`); the analysis was
also checked on the real recording `data/prc_parallel/circular_2-10_parallel.csv`.
Not yet run on the robot.

## What the test is

Drive the whole arm with a periodic pressure pattern and check whether it
settles onto the same closed path every cycle (a stable driven orbit, or
driven limit cycle). Optionally knock it off that path partway through and
check that it comes back. The analysis measures, per cycle:

- **closure**: how far this cycle's tip path (and the 8 pressures) is from
  the previous cycle's;
- **settled**: the first cycle after which closure stays under 5 % of the
  orbit size;
- **drift**: slow movement of the orbit's centre (creep), mm per cycle;
- **recovery** (perturbed runs): distance of each cycle from the orbit
  before the perturbation, and how many cycles it takes to get back.

## The rig

| Regulator | Channel | Drives | Sensor |
|---|---|---|---|
| 1–5 | 0–4 | Segment 1, pouches 1–5, one regulator each | one per pouch |
| 6 | 5 | Segment 2, all five pouches | one |
| 7 | 6 | Segment 3, all five pouches | one |
| 8 | 7 | Segment 4, all five pouches | one |

All 8 are driven; nothing is sealed. Channel = regulator − 1 is assumed;
the wiring check confirms it (`--channels` remaps it if not).

## Patterns

Each regulator follows `p_min + (p_max − p_min)/2 · (1 + sin(m·2πft + φ))`,
ramped in over the first `--ramp-s` seconds. A pattern sets φ and m per
regulator; unused regulators stay at 0 psi.

| `--pattern` | Regulators used | What the tip should do |
|---|---|---|
| `line_S1` … `line_S4` | one segment (S1: all five pouches together) | swing along one line |
| `circle` | all 8: S1 0°, S2 90°, S3 180°, S4 270° | circle |
| `circle_reverse` | all 8, opposite order | circle the other way; compare with `circle` for hysteresis |
| `figure_eight` | S1/S3 push–pull at f, S2/S4 push–pull at 2f | figure eight |
| `s1_wave` | Segment 1 only, pouches 72° apart | travelling wave along Segment 1 |
| `all_in_phase` | all 8 together | extend/contract, little sideways motion |

The column directions are assumed (S1 East, S2 North, S3 West, S4 South);
note the real ones during the wiring check. If two neighbouring columns are
swapped, `circle` still makes a loop, just in a different shape.

`--wave triangle` swaps the sine for a triangle wave; `--p-min` raises the
trough so the pouches never fully empty.

## Before the first run (once)

1. **Wiring check**, with someone watching the arm:

   ```bash
   .venv/bin/python scripts/robot_limit_cycle.py --wiring-check
   ```

   It pulses each regulator at 2 psi for 3 s and reports which of the 8
   sensors rose. Every line should read OK. Write down which way each
   segment bends.
2. **Dry run** of a pattern, to see the commands without touching the robot:

   ```bash
   .venv/bin/python scripts/robot_limit_cycle.py --pattern circle --p-max 5 --dry-run
   ```

## Each run

```bash
.venv/bin/python scripts/robot_limit_cycle.py --pattern circle --p-max 5
```

| Step | What |
|---|---|
| 0 | you confirm air on, area clear, someone ready to cut air |
| 1 | zero all; wait for pressure and motion-capture data |
| 2 | record 5 s at rest |
| 3 | drive 20 cycles (200 s at 0.1 Hz), amplitude ramping in over 10 s |
| 4 | ramp down over 3 s, zero all, record 10 s at rest |

The log (`.csv`, November 8-regulator format), its settings (`.json`), and
the analysis (`_limit_cycle.json`, `_limit_cycle.png`) go to
`data/limit_cycle_runs/`.

**With a perturbation** (does the arm return to the orbit?):

```bash
.venv/bin/python scripts/robot_limit_cycle.py --pattern circle --p-max 5 --perturb-at-cycle 10
```

By default this adds 2 psi to Segment 3 for 2 s, a quarter of the way into
cycle 10 (`--perturb-psi`, `--perturb-segment`, `--perturb-s`,
`--perturb-offset`). `--perturb freeze` instead holds every regulator at its
current value for `--perturb-s` seconds.

**Tracking only the tip:** add `--tip-only` when only rigid body 3 (the
tip) is tracked. The script then needs only the tip marker; the analysis
uses the tip's position in OptiTrack's axes (top view = the floor plane),
centred on its rest position. Closure, settling, drift and recovery are
unaffected. Two things are lost: any movement of the frame or mount now
counts as tip motion (check that the tip is still during the rest phases),
and the logs can't be read by `load_robot_trial` or the calibration tools,
which need all three bodies.

## Suggested first session

1. Wiring check.
2. `line_S2`, `line_S3`, `line_S4`, `line_S1` at 3 psi, 5 cycles each: one
   column at a time, small, to check direction and size.
3. `circle` at 5 psi, 20 cycles. Then `circle_reverse`.
4. `circle` at 5 psi with `--perturb-at-cycle 10`.
5. `figure_eight` and `s1_wave` at 5 psi.
6. Repeat the ones that work at 7 and then 9 psi.

## Safety

- Commands are clamped to 0–9 psi; the script refuses `--p-max` above 9.
- zero_all on start, finish, Ctrl-C, and any error.
- Aborts if the newest pressure reading is older than 1.5 s
  (`--max-pressure-age-s`; the Pi sends every 0.1 s, but readings arrive up to
  0.9 s late over this network), motion capture is
  missing for more than 1 s, any of the 8 sensors reads over p_max + 1.5 psi,
  or the tip moves more than 100 mm from rest (`--max-tip-mm`).
- **The Pi has no watchdog.** If the laptop crashes or the network drops,
  the arm stays at its last pressure. Keep a hand on the air supply.

## What an earlier recording already shows

`circular_2-10_parallel.csv` (the paper's setup: Segment 1 sealed, Segments
2–4 driven at up to 10 psi): the tip settles onto a 17 × 14 mm loop within
2–3 cycles. After that, consecutive cycles differ by 0.4–0.9 mm (3 % of the
loop; tip jitter at rest is 0.35 mm), with one 1.9 mm departure at cycles
11–12. The analysis puts settling at cycle 13 because of that departure;
drift is 0.06 mm/cycle. So the arm does produce a repeatable driven orbit;
the new runs test this for whole-arm patterns and add the recovery test.
