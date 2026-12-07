"""
check_regulators.py: step each regulator alone and check its pressure follows.

For each of the 8 regulators: command 2 psi, then 5 psi (5 s each), read its
own sensor (corrected with the sensor calibration), vent, and report:

  OK         within --tol psi of the command at both steps
  LOW/HIGH   reaches pressure, but off by more than --tol
  NO RISE    pressure barely moves: no air, kinked/leaking line, regulator
             unpowered or F1/F2 wrong, or the sensor is disconnected
  SENSOR     the sensor reads exactly 0.0 throughout (cable unplugged)
  CROSSTALK  another sensor rose too: lines or sensors swapped/joined
  SLOW VENT  still above 1 psi 4 s after zero (normal for Segments 2-4,
             which vent five pouches through one regulator)

While a regulator holds 5 psi, glance at its display: it should read about
5.0. If the display says 5.0 but the sensor does not, the problem is between
the regulator and the pouch (tube, fitting, leak) or in the sensor.

Usage (from mujoco/), air on, hand on the supply:
    .venv/bin/python scripts/check_regulators.py
    .venv/bin/python scripts/check_regulators.py --only 4     # just regulator 4
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import robot_limit_cycle as rlc  # noqa: E402
from run_digital_twin import PressureSubscriber  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", type=int, nargs="*", help="regulator numbers 1-8 to test (default all)")
    p.add_argument("--tol", type=float, default=0.6, help="allowed error, psi")
    p.add_argument("--hold-s", type=float, default=5.0)
    p.add_argument("--host", default=rlc.DEFAULT_HOST)
    a = p.parse_args()
    regs = a.only or list(range(1, 9))
    gain, offset = rlc.load_sensor_cal(rlc.DEFAULT_SENSOR_CAL if rlc.DEFAULT_SENSOR_CAL.exists() else None)
    feed = PressureSubscriber(a.host, rlc.DEFAULT_PRESSURE_PORT)
    feed.start()
    time.sleep(1.5)
    reg = rlc.Regulators(f"tcp://{a.host}:{rlc.DEFAULT_CMD_PORT}")

    def watch(secs):
        vals, end = [], time.monotonic() + secs
        while time.monotonic() < end:
            pk = feed.get()
            if pk is not None and time.monotonic() - pk[1] < 1.5:
                v = (np.asarray(pk[0], float)[:8] - offset) / gain
                if v.max() > 8.0:
                    raise rlc.Abort(f"{rlc.CHANNEL_NAMES[int(v.argmax())]} at {v.max():.1f} psi")
                vals.append(v)
            time.sleep(0.05)
        if not vals:
            raise rlc.Abort("no pressure data")
        return np.array(vals)

    if input("Air on, hand on the supply? [y/N] ").strip().lower() not in ("y", "yes"):
        return 1
    report = []
    try:
        reg.zero_all()
        watch(3)
        for n in regs:
            ch = n - 1
            name = rlc.CHANNEL_NAMES[ch]
            rest = watch(1.0).mean(0)
            got, rises, dead = [], [], True
            for psi in (2.0, 5.0):
                reg.set_channels({ch: psi})
                if psi == 5.0:
                    print(f"   regulator {n} ({name}) at 5 psi: check its display now")
                v = watch(a.hold_s)
                hold = v[-20:].mean(0)
                got.append(hold[ch])
                rises.append(np.delete(hold - rest, ch).max())
                dead &= bool(np.all(v[:, ch] * gain[ch] + offset[ch] == 0.0))
            reg.zero_all()
            vent = watch(4.0)[-10:, ch].mean()
            issues = []
            if dead:
                issues.append("SENSOR (reads exactly 0)")
            elif got[1] - rest[ch] < 1.0:
                issues.append("NO RISE")
            else:
                for psi, g in zip((2.0, 5.0), got):
                    if abs(g - psi) > a.tol:
                        issues.append(f"{'LOW' if g < psi else 'HIGH'} at {psi:g} psi")
            if max(rises) > 0.5:
                issues.append(f"CROSSTALK (+{max(rises):.1f} psi on another sensor)")
            if vent > 1.0:
                issues.append(f"SLOW VENT ({vent:.1f} psi after 4 s)")
            status = "OK" if not issues else ", ".join(issues)
            report.append((n, name, got, vent, status))
            print(f"regulator {n} {name:11s}  2 psi -> {got[0]:.2f}   5 psi -> {got[1]:.2f}   "
                  f"4 s after zero {vent:.2f}   {status}", flush=True)
    except rlc.Abort as e:
        print("ABORT:", e)
    finally:
        print("all zeroed" if reg.zero_all() else "!! COULD NOT ZERO: cut the air")
        reg.close()
    bad = [r for r in report if r[4] != "OK" and not r[4].startswith("SLOW VENT")]
    print(f"\n{len(report) - len(bad)} of {len(report)} regulators OK" + (": check " + ", ".join(
        f"regulator {r[0]}" for r in bad) if bad else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
