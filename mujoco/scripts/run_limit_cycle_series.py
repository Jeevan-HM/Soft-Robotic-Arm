"""
run_limit_cycle_series.py: run the whole limit-cycle test list, one run after
another, with a gap between runs.

Steps are numbered as in docs/robot_limit_cycle_runbook.md's run list:
   1-12  Segments 3, 2, 4 (no regulator 4 needed)
  13-15  regulator check and wiring check: interactive, you watch and answer
  16-29  Segment 1 and whole-arm patterns (need regulator 4 working)
  30     summary table of every run

You confirm once at the start (air on, area clear, someone at the supply);
each run then starts without asking. The series STOPS if a run aborts, and
before a perturbation run whose pulse would be cut off by p_max. Ctrl-C stops
the current run (it zeroes all regulators) and the series.

  --gap-s   seconds between runs (default 5). The arm needs about 2-3 minutes
            to creep back to rest after a run; with a short gap each run
            starts from a slightly bent arm, so runs are less comparable.

Usage (from mujoco/):
    .venv/bin/python scripts/run_limit_cycle_series.py                  # steps 1-30
    .venv/bin/python scripts/run_limit_cycle_series.py --from 4         # resume at step 4
    .venv/bin/python scripts/run_limit_cycle_series.py --from 1 --to 12 # Segments 2-4 only
    .venv/bin/python scripts/run_limit_cycle_series.py --dry-run        # print every plan, no robot
"""
import argparse
import glob
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable
RUN = [PY, str(HERE / "robot_limit_cycle.py")]
COMMON = ["--p-min", "1.5", "--tip-only", "--cycles", "20"]


def lc(pattern, p_max, perturb_segment=None, offset="0.65", default_offset=False):
    args = ["--pattern", pattern, "--p-max", str(p_max), *COMMON]
    if perturb_segment is not None or default_offset:
        args += ["--perturb-at-cycle", "10"]
        if perturb_segment is not None:
            args += ["--perturb-segment", str(perturb_segment)]
        if not default_offset:
            args += ["--perturb-offset", offset]
    return ("run", args)


STEPS = {
    1: lc("line_S3", 9, perturb_segment=3),
    2: lc("line_S3", 5, perturb_segment=2),
    3: lc("line_S2", 5),
    4: lc("line_S2", 5, perturb_segment=2),
    5: lc("line_S2", 7),
    6: lc("line_S2", 9),
    7: lc("line_S2", 9, perturb_segment=2),
    8: lc("line_S4", 5),
    9: lc("line_S4", 5, perturb_segment=4),
    10: lc("line_S4", 7),
    11: lc("line_S4", 9),
    12: lc("line_S4", 9, perturb_segment=4),
    13: ("interactive", [PY, str(HERE / "check_regulators.py"), "--only", "4"]),
    14: ("interactive", [PY, str(HERE / "check_regulators.py")]),
    15: ("interactive", [*RUN, "--wiring-check"]),
    16: lc("line_S1", 5),
    17: lc("line_S1", 5, perturb_segment=1),
    18: lc("line_S1", 7),
    19: lc("line_S1", 9),
    20: lc("line_S1", 9, perturb_segment=1),
    21: lc("circle", 5),
    22: lc("circle_reverse", 5),
    23: lc("circle", 5, default_offset=True),
    24: lc("figure_eight", 5),
    25: lc("s1_wave", 5),
    26: lc("all_in_phase", 5),
    27: lc("circle", 9),
    28: lc("circle_reverse", 9),
    29: lc("circle", 9, default_offset=True),
    30: ("summary", []),
}


def summary():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "data" / "limit_cycle_runs" / "*_limit_cycle.json"))):
        r = json.load(open(f))
        pert = r.get("perturbation") or {}
        rows.append(f"{r['log'][:46]:46s} cyc {r['complete_cycles']:2d}  settled {r['tip_settled_after_cycle']}  "
                    f"close {r['last_cycles_tip_closure_mm']:.3f}mm  creep {r['orbit_centre_drift_mm_per_cycle'] or 0:.3f}mm/cyc  "
                    f"swing {r['tip_orbit_mm']['major_pp']:.1f}x{r['tip_orbit_mm']['minor_pp']:.1f}mm  "
                    f"recov {pert.get('recovery_cycles', '-')}  offset {pert.get('lasting_offset_mm', '-')}")
    print("\n".join(rows) if rows else "no analysed runs yet")


def ask(question):
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="first", type=int, default=1)
    p.add_argument("--to", dest="last", type=int, default=30)
    p.add_argument("--gap-s", type=float, default=5.0)
    p.add_argument("--dry-run", action="store_true", help="print each run's plan only; nothing is sent")
    a = p.parse_args()
    todo = [n for n in sorted(STEPS) if a.first <= n <= a.last]
    if a.gap_s < 120 and not a.dry_run:
        print(f"Note: {a.gap_s:g} s between runs. The arm takes about 2-3 min to return to rest; "
              "use --gap-s 180 for runs that start from rest.")
    if not a.dry_run and not ask(f"Run steps {todo[0]}-{todo[-1]} now? Air on, area clear, someone at the supply?"):
        return 1
    log = ROOT / "data" / "limit_cycle_runs" / f"series_{datetime.now():%Y%m%d_%H%M%S}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(text):
        print(text, flush=True)
        if not a.dry_run:
            with log.open("a") as s:
                s.write(f"{datetime.now():%H:%M:%S} {text}\n")

    last_was_run = False
    for n in todo:
        kind, args = STEPS[n]
        if kind == "summary":
            note(f"\n=== step {n}: summary")
            summary()
            continue
        if kind == "interactive":
            if a.dry_run:
                note(f"=== step {n}: interactive check (skipped in dry run): {' '.join(args[1:])}")
                continue
            note(f"\n=== step {n}: interactive check: {' '.join(Path(x).name if x.endswith('.py') else x for x in args[1:])}")
            subprocess.run(args, cwd=ROOT)
            if n == 15 and not ask("Did regulator 4 pass, and did the wiring check show all 8 OK? Continue to Segment 1?"):
                note(f"stopped before step 16 (resume with --from 16 once fixed)")
                return 1
            last_was_run = False
            continue
        if "--perturb-at-cycle" in args:                       # make sure the pulse is not cut off
            plan = subprocess.run([*RUN, *args, "--dry-run"], cwd=ROOT, capture_output=True, text=True).stdout
            if "WARNING" in plan:
                note(f"=== step {n}: STOP, the perturbation pulse is cut off by p_max:\n"
                     + "\n".join(l for l in plan.splitlines() if "adds" in l or "WARNING" in l)
                     + f"\nchange --perturb-offset for step {n} in this script, then resume with --from {n}")
                return 1
        if last_was_run and not a.dry_run:
            print(f"--- waiting {a.gap_s:g} s before step {n}")
            time.sleep(a.gap_s)
        note(f"\n=== step {n}: robot_limit_cycle.py {' '.join(args)}")
        if a.dry_run:
            out = subprocess.run([*RUN, *args, "--dry-run"], cwd=ROOT, capture_output=True, text=True)
            print("\n".join(l for l in out.stdout.splitlines() if not l.startswith("    t=")))
            continue
        try:
            code = subprocess.run([*RUN, *args, "--assume-yes"], cwd=ROOT).returncode
        except KeyboardInterrupt:
            note(f"interrupted during step {n} (resume with --from {n})")
            return 1
        last_was_run = True
        if code != 0:
            note(f"step {n} did not complete (exit {code}); series stopped. Resume with --from {n} "
                 f"(or --from {n + 1} to skip it).")
            return 1
        note(f"step {n} completed")
    note("series finished")
    return 0


if __name__ == "__main__":

    sys.exit(main())