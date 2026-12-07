"""Watch an eight-regulator recording drive MuJoCo, without pose correction."""
import argparse
from pathlib import Path
import sys
import time

import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soft_robotic_arm import make_robot_sim
from soft_robotic_arm.robot_data import hold, load_robot_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--measured-pressure", action="store_true", help="conditional mechanics diagnostic")
    args = parser.parse_args()
    trial = load_robot_trial(args.recording)
    if not trial.complete:
        raise ValueError("recording has no complete actuation interval")
    sim = make_robot_sim()
    sim.reset(initial_tip=trial.initial_tip, measured_pressures=trial.initial_pressure,
              initial_rotation=trial.initial_rotation, mount_geometry=trial.quality["base_mount_vector_m"])
    method = sim.step_measured if args.measured_pressure else sim.step
    values = trial.pressure if args.measured_pressure else trial.command
    try:
        with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
            viewer.cam.lookat[:] = [0., 0., .43]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = .85, 130., -12.
            for t in np.arange(trial.onset, trial.time[-1], sim.control_dt):
                if not viewer.is_running():
                    break
                start = time.monotonic()
                method(hold(trial.time, values, t))
                viewer.sync()
                time.sleep(max(0., sim.control_dt-(time.monotonic()-start)))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
