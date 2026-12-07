#!/bin/zsh
# Native calibrated SOFA scene, or all-run calibration residual diagnostics.
set -eu
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export SOFA_ROOT="$SCRIPT_DIR/SOFA"
export PYTHONPATH="$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages:$SCRIPT_DIR:$SCRIPT_DIR/../mujoco:${PYTHONPATH:-}"
export DYLD_FRAMEWORK_PATH="/Library/Frameworks:${DYLD_FRAMEWORK_PATH:-}"
ROBOT_PYTHON="${SOFA_PYTHON:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12}"
if [[ "${1:-}" == "--calibration-report" || "${1:-}" == "--validate" || "${1:-}" == "--validate-refined" || "${1:-}" == "--validate-legacy" ]]; then
  shift
  exec "$ROBOT_PYTHON" "$SCRIPT_DIR/../mujoco/scripts/calibration_report.py" --engine both "$@"
fi
export SOFT_ARM_PRESSURE_PORT=$((47631 + RANDOM % 1000))
"$ROBOT_PYTHON" "$SCRIPT_DIR/robot_pressure_panel.py" --port "$SOFT_ARM_PRESSURE_PORT" &
ROBOT_PANEL_PID=$!
cleanup() { kill "$ROBOT_PANEL_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
"$SOFA_ROOT/bin/runSofa" -l "$SOFA_ROOT/plugins/SofaPython3/lib/libSofaPython3.dylib" -g imgui -a "$SCRIPT_DIR/calibrated_scene.py"
