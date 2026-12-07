#!/bin/bash
# usage: run_one.sh DESIGN PATTERN PMAX
cd /Users/g1/Developer/Soft-Robot-Arm/soft-arm-sofa
SOFA_ROOT=/Users/g1/Developer/Soft-Robot-Arm/soft-arm-sofa/SOFA PYTHONPATH=/Users/g1/Developer/Soft-Robot-Arm/soft-arm-sofa/SOFA/plugins/SofaPython3/lib/python3/site-packages:/Users/g1/Developer/Soft-Robot-Arm/soft-arm-sofa DYLD_FRAMEWORK_PATH=/Library/Frameworks /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 fem_limit_cycle_design.py --design $1 --pattern $2 --pmax $3 --cycles 3 --out /Users/g1/Developer/Soft-Robot-Arm/mujoco/output/fem_design_2026-12-07/traces 2>/Users/g1/Developer/Soft-Robot-Arm/mujoco/output/fem_design_2026-12-07/logs/$1_$2_$3.err | grep -v "^\[" >> /Users/g1/Developer/Soft-Robot-Arm/mujoco/output/fem_design_2026-12-07/logs/done.txt
