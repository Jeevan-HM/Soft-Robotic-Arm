# Four-column real-to-sim experiments

`run_experiments.py` collects pressure and OptiTrack recordings for matching the
MuJoCo model to the arm. All four columns are active, including S1. The approved
**command ceiling is 10 psi**. This script collects experiments; parameter fitting
is a subsequent step.

Run these commands from the `mujoco` folder. Live collection uses `pyzmq`, already
included in this project's dependencies. The offline preview uses only Python's
standard library.

## Preview the pilot

```bash
.venv/bin/python scripts/real-to-sim/run_experiments.py --dry-run --export-commands
```

Preview is the default, even without `--dry-run`. It opens no network connections
and does not fabricate pressure or motion measurements. It saves a schedule,
the complete protocol, and optionally a CSV of the planned pressure commands.

## Collect the pilot

```bash
.venv/bin/python scripts/real-to-sim/run_experiments.py --run --protocol pilot
```

The pilot records a 30-second zero baseline, then tests each column in a seeded,
shuffled order. Each column follows `0, 2, 4, 6, 8, 10, 8, 6, 4, 2, 0` psi, with
10 seconds per level and a 30-second exhaust recording after its sweep. Other
columns stay at zero. The nominal recording time is 9 minutes 50 seconds, plus
startup, acknowledgements, and any extra wait needed to verify exhaust.

## Collect the full experiment

```bash
.venv/bin/python scripts/real-to-sim/run_experiments.py --dry-run --protocol full
.venv/bin/python scripts/real-to-sim/run_experiments.py --run --protocol full --notes "Arm ID, tubing, payload, setup changes"
```

The full protocol uses three repeats and includes:

| Test | Commands |
| --- | --- |
| Individual columns | The pilot's ascending and descending staircase on every column. |
| Equal pressure | All four columns at 2, 5, then 8 psi. |
| Opposing pairs | S1/S3 and S2/S4 receive opposite 0.1 Hz sine waves, with 2 psi amplitude around 2, 5 and 8 psi baselines. |
| Dynamics | A 120-second sine sweep from 0.05 to 0.3 Hz on each column, with 2 psi amplitude around a 5 psi baseline. |
| Drift | All four columns held at 4 and 8 psi for 90 seconds each. |
| Random | Thirty 6-second steps; each column independently visits 0, 2, 4, 6, 8 and 10 psi five times. For identifying cross-column effects. |
| Validation | Independent sine signals at new frequencies, then independently chosen pressure steps. |

Repeats 1–2 are labelled `calibration`; repeat 3 is labelled `test_repeat`.
Validation trajectories are always labelled `test_trajectory`. Keep both test
labels out of parameter fitting and model selection. Initial baseline and final
shutdown are labelled `setup`; pilot data is labelled `pilot`.

To collect only selected tests or fresh validation recordings:

```bash
.venv/bin/python scripts/real-to-sim/run_experiments.py --run --protocol full --tests individual dynamic --repeats 3
.venv/bin/python scripts/real-to-sim/run_experiments.py --run --protocol validation
```

`--max-psi 5` lowers and proportionally scales the entire pressure protocol.
Values above 10 psi, NaN, infinity, and invalid timing values are rejected.
Use `--help` for timing, rate, endpoint, and output options.

## One Segment 1 pouch at a time

The runner drives four groups of channels. To excite one A pouch, put its channel
alone in the first group and test only that group's column. Repeat for A1–A5
(channels 0–4); for example, A1 and then A4:

```bash
.venv/bin/python scripts/real-to-sim/run_experiments.py --dry-run --tests individual --column-map '0;5;6;7'
.venv/bin/python scripts/real-to-sim/run_experiments.py --dry-run --tests individual --column-map '3;5;6;7'
```

The other A channels are **commanded to zero (vented), not sealed**. This runs the
individual sweep on all four groups, so S2–S4 are repeated each time. The column
labels in the saved files follow the map, not the usual S1 meaning.

## Wiring and readiness

The default mapping matches `scripts/demo.py` and the recent recordings:

| Column | Physical regulator numbers | Zero-based command channels |
| --- | --- | --- |
| S1 | 1–5, commanded together | 0–4 |
| S2 | 6 | 5 |
| S3 | 7 | 6 |
| S4 | 8 | 7 |

Verify this mapping and that S1's pouches can actively fill **and exhaust**.
The historical sealed-S1 setup must be opened for these experiments. All eight
pressure readings and OptiTrack bodies RB001 (mount), RB002 (base), and RB003
(tip) must be present and fresh before any positive command. Body names take
precedence over numeric IDs. Override wiring, if needed, with a quoted argument
such as `--column-map '0,1,2,3,4;5;6;7'`. Channels outside the mapped columns
remain commanded at zero.

The runner sends both `zero_all` and explicit eight-channel zeros at startup
and shutdown. Partial acknowledgements, command timeouts, invalid tracking, or
feedback older than 0.5 seconds stop the experiment and trigger cleanup. Each
baseline/recovery phase must finish with every measured pressure within
0.5 psi of zero continuously for one second; it may extend by up to 30 seconds. The
error names the regulators outside that band. If this fails, compare the vented
regulator with an independent gauge before changing anything: a reading offset and
trapped pressure look the same in the log. `--zero-threshold`, `--zero-stable`, and
`--recovery-timeout` configure these checks.

`summary.json` records `pressure_update_hz`, the mean arrival rate of pressure
packets, and warns below 50 Hz. The 18 November pilot log arrived at about 10 Hz.
The publisher runs on the Pi, whose server code is not in this repository.

Ctrl-C/SIGTERM requests a stop, zero commands, and a final exhaust recording.
The script separately reports whether zeros were acknowledged and whether
measured exhaust was verified. The command ceiling does not guarantee that
measured pressure cannot overshoot a setpoint. The Pi currently has no hardware
watchdog: software cleanup cannot guarantee exhaust after a network/power loss
or force quit. Keep the physical exhaust available.

## Saved data

Each invocation creates a unique UTC-named folder under
`mujoco/data/real_to_sim/`. `--output-dir` changes the parent folder.

| File | Contents |
| --- | --- |
| `protocol.json` | All phases, waveform parameters, random seed, wiring, units, notes, and the runner's source hash. |
| `schedule.csv` | Planned phase times, test labels and each column's pressure envelope. |
| `commands_preview.csv` | Optional planned waveforms; these are not measurements. |
| `samples.csv` | Live snapshots: four column commands, eight regulator commands/readings, raw poses, sample sequences, source metadata and receipt ages. |
| `commands.jsonl` | Every attempted command, its local time, acknowledgement/error, and actual phase start times. |
| `telemetry.jsonl` | Native pressure/mocap packets as received, including raw payloads and receipt timestamps. |
| `summary.json` | Completion/failure state, completed phases, observed logging gaps, and shutdown verification. |

By default waveform updates run at 20 Hz and snapshots target 100 Hz; constant
commands are reasserted at 1 Hz. Actual timestamps are logged, and missed samples
are not backfilled. The native packet log preserves the original measurement
rate. Source timestamps/frame IDs are retained when supplied; otherwise ages
measure **local time since receipt**, not sensor acquisition age. Repeated or
out-of-order source identities do not refresh a valid sample's receipt time.

Raw OptiTrack positions remain in metres in its Y-up frame, with `xyzw`
quaternions. No motion-capture pose is fitted into the simulator during
collection. Use the raw packets or sample sequence fields to deduplicate
observations for fitting and scoring. Requested setpoints with missing or
partial acknowledgements remain in the command journal; they are not presented
as successfully applied commands in the snapshot columns. Failed/interrupted
sessions must be reviewed before using their data.

## Offline verification

```bash
.venv/bin/python -m unittest discover -s scripts/real-to-sim -p 'test_*.py' -v
```

The checks use a fake regulator transport and generated telemetry. They do not
contact the testbed or send commands to the arm.
