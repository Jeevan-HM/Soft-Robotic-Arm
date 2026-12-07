#!/bin/zsh
# Runs the offline limit-cycle work in the native engines on macOS.
# Simulation only: nothing here connects to the robot.
#
#   zsh mujoco/scripts/run_limit_cycle_study.sh OUTPUT_DIR            # steps 1-3
#   zsh mujoco/scripts/run_limit_cycle_study.sh OUTPUT_DIR --design   # SOFA FEM sweep (long)
set -eu
if [[ $# -lt 1 ]]; then
  echo "usage: zsh $0 OUTPUT_DIR [--design]" >&2
  exit 2
fi
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$1"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
export SOFA_ROOT="$REPO/soft-arm-sofa/SOFA"
export PYTHONPATH="$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages:$REPO/soft-arm-sofa:$REPO/mujoco:${PYTHONPATH:-}"
export DYLD_FRAMEWORK_PATH="/Library/Frameworks:${DYLD_FRAMEWORK_PATH:-}"
PY="${SOFA_PYTHON:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12}"

if [[ "${2:-}" == "--design" ]]; then
  exec "$PY" "$REPO/soft-arm-sofa/run_design_sweep.py" --output "$OUT/fem_design_sweep"
fi

echo "== 1/3 periodic, recovery and equilibrium suite (both engines) =="
if [[ -f "$OUT/suite/metrics.json" ]]; then
  echo "already present, skipped"
else
  "$PY" "$REPO/mujoco/scripts/run_limit_cycle_tests.py" --engine both --output "$OUT/suite" \
    || echo "SUITE REPORTED A FAILURE - see $OUT/suite"
fi

for ENGINE in mujoco sofa; do
  echo "== excitation study: $ENGINE =="
  "$PY" "$REPO/mujoco/scripts/run_excitation_study.py" --engine "$ENGINE" \
    --output "$OUT/excitation_$ENGINE"
done
echo "Done. Results are in $OUT"
echo "Design sweep next: zsh $0 $OUT --design"
