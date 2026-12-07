#!/usr/bin/env zsh
# run.sh — Launch the SOFA soft arm simulation
#
# Usage:
#   ./run.sh                        # open scene in SOFA GUI
#   ./run.sh my_scene.py            # load any other scene with the SOFA env
#
# This script sets the three environment variables that SOFA needs on macOS:
#   SOFA_ROOT            — path to the SOFA installation
#   PYTHONPATH           — path to SofaPython3 Python bindings
#   DYLD_FRAMEWORK_PATH  — tells dyld where Python.framework lives
#                          (required because SOFA's .dylibs use @rpath lookups)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Default to the calibrated active-eight model; retain FEM and custom scenes.
if [[ $# -eq 0 || "${1:-}" == "--calibrated" ]]; then
  exec "$SCRIPT_DIR/run_calibrated.sh"
fi
if [[ "${1:-}" == "--calibration-report" || "${1:-}" == "--validate" || "${1:-}" == "--validate-refined" || "${1:-}" == "--validate-legacy" ]]; then
  ROBOT_VALIDATION_FLAG="$1"
  shift
  exec "$SCRIPT_DIR/run_calibrated.sh" "$ROBOT_VALIDATION_FLAG" "$@"
fi
if [[ "${1:-}" == "--fem" ]]; then
  shift
fi

export SOFA_ROOT="$SCRIPT_DIR/SOFA"
export PYTHONPATH="$SOFA_ROOT/plugins/SofaPython3/lib/python3/site-packages:$PYTHONPATH"
export DYLD_FRAMEWORK_PATH="/Library/Frameworks:$DYLD_FRAMEWORK_PATH"

SCENE="${1:-soft_arm_scene.py}"

# SofaImGui displays Python-created numbers as read-only text.  Launch a small
# native control window with real text/spin boxes and bridge it to the scene on
# localhost.  A per-run port lets multiple simulations coexist safely.
export SOFT_ARM_PRESSURE_PORT=$((47631 + RANDOM % 1000))
PANEL_PYTHON="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"
[[ -x "$PANEL_PYTHON" ]] || PANEL_PYTHON="$(command -v python3)"
unsetopt BG_NICE

"$PANEL_PYTHON" "$SCRIPT_DIR/pressure_panel_app.py" \
  --port "$SOFT_ARM_PRESSURE_PORT" &
PANEL_PID=$!

cleanup_panel() {
  kill "$PANEL_PID" 2>/dev/null || true
  wait "$PANEL_PID" 2>/dev/null || true
}
trap cleanup_panel EXIT INT TERM

echo "──────────────────────────────────────────────"
echo "  SOFA_ROOT : $SOFA_ROOT"
echo "  Scene     : $SCENE"
echo "──────────────────────────────────────────────"

"$SOFA_ROOT/bin/runSofa" \
  -l "$SOFA_ROOT/plugins/SofaPython3/lib/libSofaPython3.dylib" \
  -g imgui \
  -a \
  "$SCENE"

SOFA_STATUS=$?
cleanup_panel
trap - EXIT INT TERM
exit "$SOFA_STATUS"
