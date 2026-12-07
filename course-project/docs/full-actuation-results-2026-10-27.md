# Fully actuated soft-arm results without sealed-S1 PRC

The four-column Cartesian RL training and evaluation are now complete.
The illustrated Word report,
[`Cartesian_RL_Controller_System_and_Results.docx`](Cartesian_RL_Controller_System_and_Results.docx),
contains the complete design and a PRC-versus-no-PRC comparison plot.
The separately trained CEM policy achieved 0.1577 mm mean 3D RMSE on 42
held-out cases and 0.0961 mm on 48 fresh random cases, all with zero faults
and pressure/slew violations. The angle-PID results below remain a separate,
earlier benchmark.

## Scope

This report evaluates the simulator layouts in which Segment 1 is actively
commanded instead of sealed as a reservoir:

- `segments_four`: one pressure command for each of S1--S4;
- `pouches_twenty`: one pressure command for each of the twenty pouches.

These are fresh constrained-PID angle-tracking runs. They are not results from
the three-output Cartesian CEM checkpoint. That checkpoint has a 3 by 3
pressure-to-tip allocation matrix and was trained specifically with sealed S1.

## Protocol

- date: 27 October 2026;
- simulator: `soft-robotic-arm` 0.4.2;
- controller rate: 100 Hz;
- reference amplitude: 4 degrees;
- random/reference seed: 101;
- neutral settling: 3 seconds;
- normal pressure command range: 0--9 psi;
- maximum fill rate: 6 psi/s;
- maximum vent rate: 8 psi/s;
- controller: the same constrained bend-angle PID implementation in every
  layout;
- startup is included in every RMSE and maximum-error value.

Commands used:

```bash
.venv/bin/course-project pid --mode segments_four \
  --reference multisine --frequency-hz 0.08 --duration 20 --seed 101

.venv/bin/course-project pid --mode segments_four \
  --reference sine --frequency-hz 0.05 --duration 30 --seed 101

.venv/bin/course-project pid --mode segments_four \
  --reference sine --frequency-hz 0.10 --duration 30 --seed 101

.venv/bin/course-project pid --mode segments_four \
  --reference sine --frequency-hz 0.15 --duration 30 --seed 101
```

The same matched commands were run with `calibrated_three`. Representative
multisine and 0.10 Hz sine cases were also run with `pouches_twenty`.

## Results

| Layout | Reference | Samples | Angle RMSE | Maximum error | Maximum out-of-plane | Projected ticks | Faults |
|---|---|---:|---:|---:|---:|---:|---:|
| Sealed S1, three active | multisine 0.08 Hz, 20 s | 2,000 | 1.0262 deg | 1.9430 deg | 0.0925 deg | 0.15% | 0 |
| All four segments | multisine 0.08 Hz, 20 s | 2,000 | **1.0234 deg** | **1.9253 deg** | approximately 0 deg | 0.15% | 0 |
| All twenty pouches | multisine 0.08 Hz, 20 s | 2,000 | **1.0234 deg** | **1.9253 deg** | approximately 0 deg | 0.15% | 0 |
| Sealed S1, three active | sine 0.05 Hz, 30 s | 3,000 | **1.6673 deg** | **2.5743 deg** | 0.0977 deg | 0% | 0 |
| All four segments | sine 0.05 Hz, 30 s | 3,000 | 1.7175 deg | 2.6480 deg | approximately 0 deg | 0% | 0 |
| Sealed S1, three active | sine 0.10 Hz, 30 s | 3,000 | 1.9017 deg | 2.8001 deg | 0.0978 deg | 0% | 0 |
| All four segments | sine 0.10 Hz, 30 s | 3,000 | **1.8667 deg** | **2.7504 deg** | approximately 0 deg | 0% | 0 |
| All twenty pouches | sine 0.10 Hz, 30 s | 3,000 | **1.8667 deg** | **2.7504 deg** | approximately 0 deg | 0% | 0 |
| Sealed S1, three active | sine 0.15 Hz, 30 s | 3,000 | 2.2090 deg | 3.2128 deg | 0.0977 deg | 0% | 0 |
| All four segments | sine 0.15 Hz, 30 s | 3,000 | **2.0129 deg** | **2.9360 deg** | approximately 0 deg | 0% | 0 |

All runs completed the requested horizon with finite observations and zero
faults.

## Interpretation

Relative to the sealed-S1 calibrated PID:

- the all-four result is 0.28% lower RMSE on the multisine;
- it is 3.01% higher RMSE on the 0.05 Hz sine;
- it is 1.84% lower RMSE on the 0.10 Hz sine;
- it is 8.88% lower RMSE on the 0.15 Hz sine.

The full-actuation model has essentially zero out-of-plane motion in this
commissioned plane because its neutral configuration and segment actuation are
symmetric. The sealed-S1 calibrated plant has about 0.1 degrees of
out-of-plane motion from its asymmetric reservoir configuration.

The four-segment and twenty-pouch tracking values are identical because the
current PID sends the same correction to all five pouches within a segment.
The twenty-output interface is exercised, but independent pouch authority is
not being used.

## Comparison limitation

This experiment changes more than the availability of S1. The calibrated
three-channel model has fitted regulator gains/biases and a 0.5 second
transport delay. The fully actuated teaching model uses identity regulators
and no transport delay. The values therefore describe the two implemented
plant configurations; they cannot isolate the causal effect of removing PRC.

A valid learned-controller comparison requires:

1. identifying a new 3 by 4 Cartesian pressure-to-tip Jacobian;
2. changing the policy allocator to produce four pressures;
3. training a new CEM checkpoint on the fully actuated plant;
4. evaluating both frozen policies on matched references and appropriately
   matched plant dynamics.
