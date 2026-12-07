#!/bin/zsh
# Replay the 30 drives in MuJoCo and SOFA with the December refit, then analyse.
set -eu
R=/Users/g1/Developer/Soft-Robot-Arm
CAL=$R/mujoco/output/robot_calibration_2026-12-06/robot_response_dec.json
OUT=$R/mujoco/output/sim_limit_cycle_2026-12-06/refit
S=$R/soft-arm-sofa
$R/mujoco/.venv/bin/python $R/mujoco/scripts/sim_limit_cycle_replay.py --engine mujoco --calibration $CAL --out $OUT/traces
SOFA_ROOT=$S/SOFA PYTHONPATH=$S/SOFA/plugins/SofaPython3/lib/python3/site-packages:$S:$R/mujoco DYLD_FRAMEWORK_PATH=/Library/Frameworks \
  /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 $R/mujoco/scripts/sim_limit_cycle_replay.py --engine sofa --calibration $CAL --out $OUT/traces 2>&1 | grep -E "steps|Error|Traceback"
$R/mujoco/.venv/bin/python $R/mujoco/output/sim_limit_cycle_2026-12-06/analyze_sim.py $OUT
echo done
